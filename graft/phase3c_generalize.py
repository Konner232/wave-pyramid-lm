# -*- coding: utf-8 -*-
"""
Phase 3c: Breites Generalisierungs-Training für WaveQwen3-4B-Hybrid (~3 h, < 8 GB VRAM)
========================================================================================
Bügelt das Overfitting aus Phase 3b (30 wiederholte Prompts) vollständig aus:
- Trainiert auf ~3.400 EINZIGARTIGEN Dialogen (GSM8K Mathe, Deutsch, Python-Code, Alltagsrechnen)
  gemischt mit 30 % langen deutschen Wikipedia-Texten (70/30 Mix)
- Nutzt Top-64 Lehrer-KL-Divergenz + Cross-Entropy gegen den eingefrorenen Qwen3-4B-Lehrer
- Testet regelmäßig an UNGESEHENEN Kontrollfragen (inkl. Konrads 35-Min/45-km-Auto-Aufgabe!)
"""
import json
import logging
import math
import os
import random
import sys
import time

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_marathon import LongTextStream, set_mode
from wave_qwen import QWEN3_WAVE_DILATIONS, QWEN3_WAVE_LAYERS, WaveAttentionAdapter, save_wave_adapters

MODEL_ID = "Qwen/Qwen3-4B"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data_diverse_chat.jsonl")
CKPT_IN = os.path.join(HERE, "checkpoints", "wave_adapters_best.pt")
CKPT_OUT = os.path.join(HERE, "checkpoints", "wave_adapters_best.pt")

UNSEEN_EVAL = [
    "Wie schnell fährt ein Auto, das in 35 Minuten 45 Kilometer zurücklegt im Schnitt?",
    "Schreibe eine kurze Python-Funktion, die die Fakultät einer Zahl berechnet.",
    "Warum ist der Himmel blau? Erkläre es in 2 klaren Sätzen auf Deutsch.",
]


@torch.no_grad()
def eval_unseen(model, tok, tag: str):
    model.eval()
    print(f"\n--- Ungesehene Kontrollfragen [{tag}] ---")
    for p in UNSEEN_EVAL:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = tok(txt, return_tensors="pt").to("cuda")
        out = model.generate(
            **inp, max_new_tokens=160, do_sample=True, temperature=0.55, top_p=0.9,
            repetition_penalty=1.12, use_cache=False, pad_token_id=tok.eos_token_id,
        )
        ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"  Q: {p}\n  A: {ans.replace(chr(10), ' ')[:280]}")
    print("-" * 46 + "\n")


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    steps = 2500
    accum = 4
    lr = 3e-5
    seq_len = 768

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    assert os.path.exists(DATA_FILE), f"Fehlt: {DATA_FILE}"
    chat_seqs = []
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            txt = tok.apply_chat_template(
                [
                    {"role": "user", "content": row["user"]},
                    {"role": "assistant", "content": row["assistant"]},
                ],
                tokenize=False, add_generation_prompt=False, enable_thinking=False,
            )
            ids = tok.encode(txt, add_special_tokens=False)
            if 24 <= len(ids) <= seq_len:
                chat_seqs.append(ids)
            elif len(ids) > seq_len:
                chat_seqs.append(ids[:seq_len])
    print(f"[Phase 3c] {len(chat_seqs)} einzigartige, diverse Chat-Sequenzen geladen!")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_cfg, device_map="cuda:0",
        dtype=torch.bfloat16, local_files_only=True,
    )
    for p in model.parameters():
        p.requires_grad = False

    orig_attns = {i: model.model.layers[i].self_attn for i in QWEN3_WAVE_LAYERS}
    state = torch.load(CKPT_IN, map_location="cpu")
    wave_adapters = {}
    for i in QWEN3_WAVE_LAYERS:
        ad = WaveAttentionAdapter(
            hidden_size=model.config.hidden_size, dilation=QWEN3_WAVE_DILATIONS[i], layer_idx=i
        ).to(device="cuda", dtype=torch.bfloat16)
        ad.load_state_dict(state[str(i)]["state_dict"])
        wave_adapters[i] = ad
    print(f"[Phase 3c] Starte ab {CKPT_IN} (27 Wave-Layer).")

    wiki_stream = LongTextStream(tok, seq_len=seq_len, seed=777)
    rng = random.Random(777)
    order = list(range(len(chat_seqs)))
    rng.shuffle(order)
    cursor = [0]

    def next_chat_seq():
        if cursor[0] >= len(order):
            rng.shuffle(order)
            cursor[0] = 0
        s = chat_seqs[order[cursor[0]]]
        cursor[0] += 1
        return s

    def next_mixed_batch():
        if rng.random() < 0.70:
            buf = []
            while len(buf) < seq_len:
                buf.extend(next_chat_seq())
                buf.append(tok.eos_token_id)
            return torch.tensor([buf[:seq_len]], dtype=torch.long, device="cuda")
        return wiki_stream.next_batch("cuda")

    all_params = [p for a in wave_adapters.values() for p in a.parameters()]
    opt = bnb.optim.AdamW8bit(all_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    ema = None
    best_ema = 1e9
    top_k = 64
    chunk_sz = 256

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        skl, sce = 0.0, 0.0
        for _ in range(accum):
            ids = next_mixed_batch()
            x_in, y_tgt = ids[:, :-1], ids[:, 1:]

            set_mode(model, orig_attns, wave_adapters, use_wave=False)
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_out = model.model(input_ids=x_in, use_cache=False).last_hidden_state
                t_vals, t_idx = [], []
                for s in range(0, t_out.shape[1], chunk_sz):
                    tl = model.lm_head(t_out[:, s:s + chunk_sz]).float()
                    v, ix = torch.topk(tl, k=top_k, dim=-1)
                    t_vals.append(v); t_idx.append(ix)
                del t_out

            set_mode(model, orig_attns, wave_adapters, use_wave=True)
            model.train()
            for a in wave_adapters.values():
                a.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_hid = model.model(input_ids=x_in, use_cache=False).last_hidden_state

            kl_sum, ce_sum = 0.0, 0.0
            n_tok = y_tgt.numel()
            for ci, s in enumerate(range(0, s_hid.shape[1], chunk_sz)):
                sl = model.lm_head(s_hid[:, s:s + chunk_sz]).float()
                yt = y_tgt[:, s:s + chunk_sz]
                ce_sum = ce_sum + F.cross_entropy(sl.view(-1, sl.size(-1)), yt.reshape(-1), reduction="sum")
                ix = t_idx[ci]
                tp = F.softmax(t_vals[ci], dim=-1)
                slog = F.log_softmax(sl, dim=-1).gather(-1, ix)
                tlog = F.log_softmax(t_vals[ci], dim=-1)
                kl_sum = kl_sum + (tp * (tlog - slog)).sum()

            kl_l = kl_sum / n_tok
            ce_l = ce_sum / n_tok
            ((kl_l + 0.25 * ce_l) / accum).backward()
            skl += kl_l.item() / accum
            sce += ce_l.item() / accum
            del s_hid, t_vals, t_idx

        tot = skl + 0.25 * sce
        if (not math.isfinite(tot)) or (ema is not None and step > 20 and tot > 3.5 * ema):
            opt.zero_grad(set_to_none=True)
            continue
        gn = torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        if not math.isfinite(float(gn)):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step(); sched.step()
        ema = tot if ema is None else 0.9 * ema + 0.1 * tot

        if step in (1, 25, 50) or step % 100 == 0 or step == steps:
            el = time.time() - t0
            eta = (steps - step) / max(step / max(el, 1e-6), 1e-6) / 60.0
            print(f"  [P3c] Schritt {step:4d}/{steps} | KL={skl:.4f} | CE={sce:.4f} | PPL={math.exp(min(sce,20)):.2f} | ema={ema:.3f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | {el/60:.1f}m (ETA {eta:.1f}m)")

        if (step % 150 == 0 or step == steps) and ema < best_ema:
            best_ema = ema
            save_wave_adapters(model, CKPT_OUT)
            print(f"  💾 Generalisierungs-Checkpoint gespeichert ({CKPT_OUT}, ema={ema:.4f})")

        if step in (500, 1250, steps):
            model.gradient_checkpointing_disable()
            eval_unseen(model, tok, f"Phase 3c Schritt {step}/{steps}")
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model.gradient_checkpointing_disable()
    print("\n🎉 Phase 3c Generalisierungs-Training komplett fertig!")


if __name__ == "__main__":
    main()
