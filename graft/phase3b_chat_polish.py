# -*- coding: utf-8 -*-
"""
Phase 3b: Chat- & Instruktions-Feinschliff für WaveQwen3-4B-Hybrid (~1,5–2 h, < 8 GB VRAM)
===========================================================================================
Lädt den gespeicherten Best-Checkpoint (`wave_adapters_best.pt`, PPL ~3,5–4,9 auf Prosa)
und feinschleift ihn auf echten Qwen3 `<|im_start|>`-Dialogen (Deutsch, Englisch, Code,
Logik, Zusammenfassung), die der eingefrorene Qwen3-4B-Lehrer selbst frisch erzeugt!
So lernt die 27-Layer-Wellenpyramide, im Chat-Template gestochen scharf ohne Driften zu antworten.
"""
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
from train_marathon import EVAL_PROMPTS, LongTextStream, set_mode
from wave_qwen import QWEN3_WAVE_DILATIONS, QWEN3_WAVE_LAYERS, WaveAttentionAdapter, save_wave_adapters

MODEL_ID = "Qwen/Qwen3-4B"
HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_IN = os.path.join(HERE, "checkpoints", "wave_adapters_best.pt")
CKPT_OUT = os.path.join(HERE, "checkpoints", "wave_adapters_best.pt")

CHAT_SEED_PROMPTS = [
    "Erkläre in 3 klaren Sätzen auf Deutsch, warum der Himmel blau ist.",
    "Schreibe eine kurze Python-Funktion is_prime(n), die prüft, ob n eine Primzahl ist.",
    "Was ist der Unterschied zwischen einem Transistor und einem Kondensator? Antworte kurz auf Deutsch.",
    "Erkläre einfach, wie ein Transformator funktioniert.",
    "Schreibe eine Python-Funktion, die eine Liste von Zahlen mit Quicksort sortiert.",
    "Was ist der Unterschied zwischen RAM und SSD? Erkläre es einem Einsteiger.",
    "Wie funktioniert Photosynthese? Fasse es in 4 Stichpunkten auf Deutsch zusammen.",
    "Explain the difference between TCP and UDP in 3 concise sentences.",
    "Write a Python function to reverse a linked list iteratively.",
    "Ein Zug fährt 240 km in 3 Stunden. Wie hoch ist seine Durchschnittsgeschwindigkeit und wie weit kommt er in 4,5 Stunden?",
    "Erkläre kurz den Unterschied zwischen HTTP GET und POST.",
    "Was sind die wichtigsten Ursachen für den Treibhauseffekt?",
    "Schreibe ein kleines SQL-Beispiel, das alle Kunden aus Berlin sortiert nach Umsatz ausgibt.",
    "Warum friert Wasser von oben nach unten zu? Antworte präzise in 2–3 Sätzen.",
    "Erkläre in einfachen Worten, was eine komplexe Zahl ist.",
    "How does binary search achieve O(log n) time complexity?",
    "Nenne 3 Vorteile und 2 Nachteile von erneuerbaren Energien.",
    "Schreibe ein kurzes Python-Skript, das Wörter in einem Text zählt.",
    "Was macht ein Betriebssystem-Kernel?",
    "Erkläre den Satz des Pythagoras an einem kurzen Rechenbeispiel.",
    "Was ist der Unterschied zwischen einem Prozess und einem Thread?",
    "Schreibe eine freundliche, kurze E-Mail, um einen Termin von Dienstag auf Donnerstag zu verschieben.",
    "Explain gradient descent in simple terms.",
    "Wie funktioniert eine Wärmepumpe? Antworte kurz auf Deutsch.",
    "Schreibe eine Python-Funktion, die prüft, ob ein Wort ein Palindrom ist.",
    "Was ist der Unterschied zwischen Gleichstrom und Wechselstrom?",
    "Erkläre kurz, was ein Git-Commit und ein Git-Branch sind.",
    "Berechne: Ein Produkt kostet 80 Euro und wird um 15 % reduziert. Was ist der neue Preis?",
    "Warum leiten Metalle elektrischen Strom gut, Glas aber nicht?",
    "Write a concise summary of how HTTPS encryption protects web traffic.",
]


@torch.no_grad()
def build_teacher_chat_dataset(model, tok, orig_attns, wave_adapters):
    """Lässt den eingefrorenen Qwen3-4B-Lehrer 30 saubere Chat-Antworten im echten Qwen3-Format erzeugen."""
    set_mode(model, orig_attns, wave_adapters, use_wave=False)
    model.eval()
    seqs = []
    print(f"[Phase 3b] Erzeuge {len(CHAT_SEED_PROMPTS)} saubere Lehrer-Dialoge im Qwen3-Chat-Template...")
    for idx, p in enumerate(CHAT_SEED_PROMPTS, 1):
        prompt_txt = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = tok(prompt_txt, return_tensors="pt").to("cuda")
        out = model.generate(
            **inp, max_new_tokens=160, do_sample=True, temperature=0.6, top_p=0.9,
            repetition_penalty=1.1, use_cache=True, pad_token_id=tok.eos_token_id,
        )
        seqs.append(out[0].cpu().tolist())
        if idx % 10 == 0 or idx == len(CHAT_SEED_PROMPTS):
            print(f"  Lehrer-Dialog {idx}/{len(CHAT_SEED_PROMPTS)} fertig")
    return seqs


@torch.no_grad()
def sampled_eval_chat(model, tok, tag: str):
    model.eval()
    print(f"\n--- Sampled Live-Chat-Check [{tag}] ---")
    for p in EVAL_PROMPTS:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = tok(txt, return_tensors="pt").to("cuda")
        out = model.generate(
            **inp, max_new_tokens=140, do_sample=True, temperature=0.65, top_p=0.9,
            repetition_penalty=1.15, use_cache=False, pad_token_id=tok.eos_token_id,
        )
        ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"  Q: {p}\n  A: {ans.replace(chr(10), ' ')[:260]}")
    print("-" * 44 + "\n")


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    steps = 1200
    accum = 4
    lr = 4e-5
    seq_len = 768

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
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
    print(f"[Phase 3b] Best-Checkpoint geladen ({CKPT_IN}).")

    chat_seqs = build_teacher_chat_dataset(model, tok, orig_attns, wave_adapters)
    wiki_stream = LongTextStream(tok, seq_len=seq_len, seed=2026)
    rng = random.Random(2026)

    def next_mixed_batch():
        # 60 % gepackte Qwen3-Chat-Dialoge + 40 % lange deutsche Wikipedia-Texte
        if rng.random() < 0.60:
            buf = []
            while len(buf) < seq_len:
                buf.extend(rng.choice(chat_seqs))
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
        if (not math.isfinite(tot)) or (ema is not None and step > 15 and tot > 3.5 * ema):
            opt.zero_grad(set_to_none=True)
            continue
        gn = torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        if not math.isfinite(float(gn)):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step(); sched.step()
        ema = tot if ema is None else 0.9 * ema + 0.1 * tot

        if step in (1, 25, 50) or step % 50 == 0 or step == steps:
            el = time.time() - t0
            eta = (steps - step) / max(step / max(el, 1e-6), 1e-6) / 60.0
            print(f"  [P3b] Schritt {step:4d}/{steps} | KL={skl:.4f} | CE={sce:.4f} | PPL={math.exp(min(sce,20)):.2f} | ema={ema:.3f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | {el/60:.1f}m (ETA {eta:.1f}m)")

        if (step % 100 == 0 or step == steps) and ema < best_ema:
            best_ema = ema
            save_wave_adapters(model, CKPT_OUT)
            print(f"  💾 Chat-Polish Checkpoint gespeichert ({CKPT_OUT}, ema={ema:.4f})")

        if step in (200, 600, steps):
            model.gradient_checkpointing_disable()
            sampled_eval_chat(model, tok, f"Phase 3b Schritt {step}/{steps}")
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model.gradient_checkpointing_disable()
    print("\n🎉 Phase 3b Chat-Feinschliff fertig! Starte jetzt `start_ui.bat` für dein lokales Web-Interface!")


if __name__ == "__main__":
    main()
