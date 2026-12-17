# -*- coding: utf-8 -*-
"""
WaveQwen3-4B-Hybrid: Durchgehender Phase-2 + Phase-3 Dauerlauf (RTX 4070, < 9 GB VRAM)
======================================================================================
Ersetzt 27 von 36 Self-Attention-Layern in Qwen3-4B (Apache 2.0) durch Konrads
WaveAttentionAdapter (MERA + Fused Triton `wave_triton.py` + lokaler k=4 Branch).
9 Attention-Layer (Index 3, 7, 11, 15, 19, 23, 27, 31, 35) bleiben erhalten -> 75 % weniger KV-Cache!

Phase 2 (Schichtweise Wellen-Destillation, alle 27 Layer parallel):
  - 1 eingefrorener Lehrer-Forward fängt Eingabe & Ausgabe aller 27 Attention-Layer gleichzeitig ab
  - Alle 27 Wave-Adapter trainieren schichtweise (MSE + Cosine-Loss) mit AdamW8bit (~6,7 GB VRAM!)

Phase 3 (End-to-End Logit-Destillation, Lehrer-KL + Cross-Entropy):
  - Derselbe Qwen3-4B-Body schaltet pro Schritt ohne zweite Kopie zwischen Lehrer (4-Bit Orig-Attn)
    und Schüler (27 bf16 Wave-Adapter) um -> spart 6+ GB VRAM!
  - Chunked KL-Divergenz auf Top-64-Lehrer-Logits + Cross-Entropy (~7,8–8,5 GB VRAM!)
  - Speichert automatisch Checkpoints & erzeugt regelmäßig Live-Chat-Proben im Log.
"""
import argparse
import glob
import logging
import math
import os
import random
import sys
import time

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave_qwen import (
    QWEN3_KEEP_ATTN,
    QWEN3_WAVE_DILATIONS,
    QWEN3_WAVE_LAYERS,
    WaveAttentionAdapter,
    load_wave_adapters,
    save_wave_adapters,
)

MODEL_ID = "Qwen/Qwen3-4B"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_DIR = os.path.join(ROOT, "data", "raw_long")
CKPT_DIR = os.path.join(HERE, "checkpoints")

EVAL_PROMPTS = [
    "Erkläre in 2 kurzen Sätzen, warum der Himmel blau ist.",
    "Schreibe eine kurze Python-Funktion, die prüft, ob eine Zahl eine Primzahl ist.",
    "Was ist der Unterschied zwischen einem Transistor und einem Kondensator? Antworte knapp.",
]

# Diverser Mix aus Chat-, Code-, Englisch- und Logik-Sequenzen (ergänzt die 2,4 GB deutschen Langtexte)
BUILTIN_MIX_TEXTS = [
    "User: Explain how a binary search algorithm works in Python.\nAssistant: Binary search divides a sorted list in half at every step. If the middle element equals the target, return its index; otherwise search only the left or right half in O(log n) time.\n```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    "User: Was sind die wichtigsten Vorteile linearer Sequenzmodelle gegenüber Standard-Transformern?\nAssistant: Bei Standard-Transformern wächst der Rechen- und Speicheraufwand der Self-Attention quadratisch mit der Kontextlänge O(T^2), und der KV-Cache wächst linear mit jedem Token. Lineare Modelle wie Wellen-Pyramiden oder State-Space-Modelle skalieren dagegen linear O(T) und benötigen nur einen festen Speicherzustand.",
    "User: Solve step by step: A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?\nAssistant: First convert 2 hours and 15 minutes into hours: 15 minutes = 15/60 = 0.25 hours, so total time = 2.25 hours. Average speed = distance / time = 180 / 2.25 = 80 km/h.",
    "User: Schreibe ein kurzes Beispiel für einen asynchronen HTTP-Server in Python mit FastAPI.\nAssistant: ```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get('/health')\nasync def health():\n    return {'status': 'ok'}\n```",
]


class LongTextStream:
    """Streamt ohne RAM-Überlastung endlose, zufällig gemischte Sequenzen aus den 2,4 GB Rohtexten + Chat-Mix."""

    def __init__(self, tokenizer, seq_len: int, seed: int = 42):
        self.tok = tokenizer
        self.seq_len = seq_len
        self.rng = random.Random(seed)
        self.files = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
        assert self.files, f"Keine Rohtexte in {RAW_DIR} gefunden!"
        self.buf_chunks = []
        self.file_idx = 0
        self.chat_ids = [
            tokenizer.encode(t, add_special_tokens=False) for t in BUILTIN_MIX_TEXTS
        ]
        self._refill()

    def _refill(self):
        fp = self.files[self.file_idx % len(self.files)]
        self.file_idx += 1
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read(16_000_000)
        parts = [p.strip() for p in raw.split("\n\n") if len(p.strip()) > 1800]
        self.rng.shuffle(parts)
        for p in parts[:450]:
            ids = self.tok.encode(p, add_special_tokens=False)
            if len(ids) >= self.seq_len:
                start = self.rng.randint(0, len(ids) - self.seq_len)
                self.buf_chunks.append(ids[start:start + self.seq_len])
        # Alle 10 Langtext-Chunks einen zusammengesetzten Chat/Code/Englisch-Chunk einstreuen
        mixed = []
        while len(mixed) < self.seq_len:
            mixed.extend(self.rng.choice(self.chat_ids))
            mixed.append(self.tok.eos_token_id)
        for _ in range(max(1, len(self.buf_chunks) // 10)):
            self.buf_chunks.append(mixed[:self.seq_len])
        self.rng.shuffle(self.buf_chunks)

    def next_batch(self, device="cuda") -> torch.Tensor:
        if not self.buf_chunks:
            self._refill()
        ids = self.buf_chunks.pop()
        return torch.tensor([ids], dtype=torch.long, device=device)


def set_mode(model, orig_attns: dict, wave_adapters: dict, use_wave: bool):
    """Schaltet blitzschnell (ohne VRAM-Kopie) zwischen Lehrer-Attention und Wellen-Adaptern um."""
    src = wave_adapters if use_wave else orig_attns
    for idx, mod in src.items():
        model.model.layers[idx].self_attn = mod


@torch.no_grad()
def eval_chat(model, tokenizer, tag: str, max_new_tokens: int = 70):
    model.eval()
    print(f"\n--- Live-Chat-Check [{tag}] ---")
    for p in EVAL_PROMPTS:
        messages = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            use_cache=False, pad_token_id=tokenizer.eos_token_id,
        )
        ans = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ans_clean = ans.replace("\n", " ")[:220]
        print(f"  Q: {p}\n  A: {ans_clean}")
    print("-" * 40 + "\n")


def run_phase2(model, orig_attns, wave_adapters, stream, steps: int, lr: float, ckpt_path: str):
    """Phase 2: Alle 27 Wave-Adapter parallel gegen die exakten Ausgaben der 27 Original-Attention-Layer trainieren."""
    print(f"\n================ PHASE 2: 27-Layer Wellen-Destillation ({steps} Schritte, seq={stream.seq_len}) ================")
    set_mode(model, orig_attns, wave_adapters, use_wave=False)
    model.eval()
    for a in wave_adapters.values():
        a.train()

    # Hooks auf alle 27 Original-Attention-Layer
    cap_in, cap_out = {}, {}
    handles = []
    for idx in QWEN3_WAVE_LAYERS:
        def make_hook(i):
            def fn(mod, args, kwargs, output):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                cap_in[i] = hs.detach()
                cap_out[i] = output[0].detach()
            return fn
        handles.append(orig_attns[idx].register_forward_hook(make_hook(idx), with_kwargs=True))

    all_params = [p for a in wave_adapters.values() for p in a.parameters()]
    opt = bnb.optim.AdamW8bit(all_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(1, steps + 1):
        ids = stream.next_batch("cuda")
        cap_in.clear(); cap_out.clear()
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)

        opt.zero_grad(set_to_none=True)
        tot_mse, tot_cos = 0.0, 0.0
        for idx in QWEN3_WAVE_LAYERS:
            x_in = cap_in[idx]
            y_ref = cap_out[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_pred, _ = wave_adapters[idx](x_in)
                mse = F.mse_loss(y_pred.float(), y_ref.float())
                cos = F.cosine_similarity(y_pred.float(), y_ref.float(), dim=-1).mean()
                loss = mse + (1.0 - cos)
            loss.backward()
            tot_mse += mse.item()
            tot_cos += cos.item()

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        if step in (1, 10, 50) or step % 100 == 0 or step == steps:
            n = len(QWEN3_WAVE_LAYERS)
            elapsed = time.time() - t0
            sps = step / max(elapsed, 1e-6)
            eta_min = (steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"  [P2] Schritt {step:4d}/{steps} | Ø MSE={tot_mse/n:.4f} | Ø Cosine={tot_cos/n:.4f} "
                f"| VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | {elapsed/60:.1f}m (ETA {eta_min:.1f}m)"
            )
        if step % 250 == 0 or step == steps:
            set_mode(model, orig_attns, wave_adapters, use_wave=True)
            save_wave_adapters(model, ckpt_path)
            set_mode(model, orig_attns, wave_adapters, use_wave=False)

    for h in handles:
        h.remove()
    cap_in.clear(); cap_out.clear()
    del opt, sched
    torch.cuda.empty_cache()
    print(f"[Phase 2] Abgeschlossen in {(time.time()-t0)/60:.1f} Min! Checkpoint: {ckpt_path}")


def run_phase3(model, tokenizer, orig_attns, wave_adapters, stream, steps: int, accum: int, lr: float, ckpt_path: str):
    """Phase 3: End-to-End Top-64 KL-Logit-Destillation + Cross-Entropy über alle 36 Layer."""
    print(f"\n================ PHASE 3: End-to-End Logit-Destillation ({steps} Schritte, accum={accum}, seq={stream.seq_len}) ================")
    all_params = [p for a in wave_adapters.values() for p in a.parameters()]
    opt = bnb.optim.AdamW8bit(all_params, lr=lr, weight_decay=0.01)
    warmup = min(100, max(10, steps // 20))

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Gradient Checkpointing auf allen 36 Decoder-Layern für minimalen VRAM (< 8,5 GB!)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    best_ema = 1e9
    ema_tot = None
    skipped = 0
    top_k = 64
    chunk_sz = 256

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_kl, step_ce = 0.0, 0.0

        for _ in range(accum):
            ids = stream.next_batch("cuda")
            x_in = ids[:, :-1]
            y_tgt = ids[:, 1:]

            # 1) Lehrer-Forward (eingefroren, 4-Bit Original-Attention) -> nur Top-64 Logits merken!
            set_mode(model, orig_attns, wave_adapters, use_wave=False)
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_out = model.model(input_ids=x_in, use_cache=False).last_hidden_state
                t_top_vals, t_top_idx = [], []
                for s in range(0, t_out.shape[1], chunk_sz):
                    tl = model.lm_head(t_out[:, s:s + chunk_sz]).float()
                    vals, idx_k = torch.topk(tl, k=top_k, dim=-1)
                    t_top_vals.append(vals)
                    t_top_idx.append(idx_k)
                del t_out

            # 2) Schüler-Forward (27 bf16 Wave-Adapter + 9 Orig-Attention) mit Gradient Checkpointing
            set_mode(model, orig_attns, wave_adapters, use_wave=True)
            model.train()
            for a in wave_adapters.values():
                a.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_hid = model.model(input_ids=x_in, use_cache=False).last_hidden_state

            # 3) Chunked Top-64 KL-Divergenz + Cross-Entropy (vermeidet riesigen 152k-Logit-Tensor!)
            kl_sum, ce_sum = 0.0, 0.0
            n_tok = y_tgt.numel()
            for ci, s in enumerate(range(0, s_hid.shape[1], chunk_sz)):
                sl = model.lm_head(s_hid[:, s:s + chunk_sz]).float()
                yt = y_tgt[:, s:s + chunk_sz]
                ce_c = F.cross_entropy(sl.view(-1, sl.size(-1)), yt.reshape(-1), reduction="sum")

                # KL auf den Top-64 Lehrer-Kandidaten (stabil, exakt und extrem VRAM-sparend)
                idx_k = t_top_idx[ci]
                t_probs = F.softmax(t_top_vals[ci], dim=-1)
                s_logp = F.log_softmax(sl, dim=-1).gather(-1, idx_k)
                t_logp = F.log_softmax(t_top_vals[ci], dim=-1)
                kl_c = (t_probs * (t_logp - s_logp)).sum()

                kl_sum = kl_sum + kl_c
                ce_sum = ce_sum + ce_c

            kl_loss = kl_sum / n_tok
            ce_loss = ce_sum / n_tok
            loss = (kl_loss + 0.25 * ce_loss) / accum
            loss.backward()

            step_kl += kl_loss.item() / accum
            step_ce += ce_loss.item() / accum
            del s_hid, t_top_vals, t_top_idx

        tot = step_kl + 0.25 * step_ce
        # Spike-Guard: niemals ein instabiles Batch die Gewichte zerstören lassen!
        if (not math.isfinite(tot)) or (ema_tot is not None and step > 20 and tot > 3.5 * ema_tot):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            print(f"  ⚠️ [P3] Spike bei Schritt {step} übersprungen (tot={tot:.3f}, ema={ema_tot:.3f}, skipped={skipped})")
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        if not math.isfinite(float(grad_norm)):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            print(f"  ⚠️ [P3] Inf/NaN-Gradient bei Schritt {step} übersprungen (skipped={skipped})")
            continue

        opt.step()
        sched.step()
        ema_tot = tot if ema_tot is None else 0.9 * ema_tot + 0.1 * tot

        if step in (1, 5, 25, 50) or step % 50 == 0 or step == steps:
            elapsed = time.time() - t0
            sps = step / max(elapsed, 1e-6)
            eta_h = (steps - step) / max(sps, 1e-6) / 3600.0
            print(
                f"  [P3] Schritt {step:4d}/{steps} | KL={step_kl:.4f} | CE={step_ce:.4f} | PPL={math.exp(min(step_ce, 20)):.2f} "
                f"| ema={ema_tot:.3f} | gnorm={float(grad_norm):.2f} | lr={sched.get_last_lr()[0]:.2e} "
                f"| VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | {elapsed/60:.1f}m (ETA {eta_h:.2f}h)"
            )

        if (step % 50 == 0 or step == steps) and ema_tot < best_ema:
            best_ema = ema_tot
            save_wave_adapters(model, ckpt_path)
            print(f"  💾 Best-Checkpoint gespeichert ({ckpt_path}, ema={ema_tot:.4f})")

        if step in (100, 250) or step % 400 == 0 or step == steps:
            model.gradient_checkpointing_disable()
            eval_chat(model, tokenizer, f"Phase 3 Schritt {step}/{steps}")
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model.gradient_checkpointing_disable()
    print(f"[Phase 3] Abgeschlossen in {(time.time()-t0)/3600:.2f} h! Best-Checkpoint: {ckpt_path}")


def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)
    logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)
    os.makedirs(CKPT_DIR, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Schneller 1-Minuten-Funktionstest (P2+P3)")
    ap.add_argument("--p2_steps", type=int, default=1500)
    ap.add_argument("--p3_steps", type=int, default=1200)
    ap.add_argument("--p2_seq", type=int, default=2048)
    ap.add_argument("--p3_seq", type=int, default=1024)
    ap.add_argument("--p3_accum", type=int, default=4)
    ap.add_argument("--resume_p2", action="store_true", help="Überspringt P2 und lädt wave_adapters_phase2.pt")
    args = ap.parse_args()

    if args.smoke:
        args.p2_steps, args.p3_steps = 5, 3
        args.p2_seq, args.p3_seq, args.p3_accum = 1024, 512, 2

    print(f"[WaveQwen3-4B] Lade {MODEL_ID} in 4-Bit NF4 (Browser & Discord bleiben flüssig)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    for p in model.parameters():
        p.requires_grad = False

    # 27 Original-Attention-Layer merken & 27 WaveAttentionAdapter anlegen
    orig_attns = {idx: model.model.layers[idx].self_attn for idx in QWEN3_WAVE_LAYERS}
    wave_adapters = {
        idx: WaveAttentionAdapter(
            hidden_size=model.config.hidden_size,
            dilation=QWEN3_WAVE_DILATIONS[idx],
            n_heads=20,
            ctrl_rank=512,
            layer_idx=idx,
        ).to(device="cuda", dtype=torch.bfloat16)
        for idx in QWEN3_WAVE_LAYERS
    }
    n_train = sum(p.numel() for a in wave_adapters.values() for p in a.parameters())
    print(
        f"[WaveQwen3-4B] 27 Wave-Layer (9 Attention behalten: {QWEN3_KEEP_ATTN}) | "
        f"{n_train/1e6:.1f} M trainierbare Wave-Parameter | Basis-VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    p2_ckpt = os.path.join(CKPT_DIR, "wave_adapters_phase2.pt")
    p3_ckpt = os.path.join(CKPT_DIR, "wave_adapters_best.pt")

    if args.resume_p2 and os.path.exists(p2_ckpt):
        print(f"[Phase 2] Lade vorhandenen Checkpoint {p2_ckpt}...")
        state = torch.load(p2_ckpt, map_location="cpu")
        for idx in QWEN3_WAVE_LAYERS:
            wave_adapters[idx].load_state_dict(state[str(idx)]["state_dict"])
    else:
        stream_p2 = LongTextStream(tokenizer, seq_len=args.p2_seq, seed=42)
        run_phase2(model, orig_attns, wave_adapters, stream_p2, steps=args.p2_steps, lr=1.5e-3, ckpt_path=p2_ckpt)

    # Kurzer Chat-Check direkt nach Phase 2 (vor End-to-End-Feinschliff)
    set_mode(model, orig_attns, wave_adapters, use_wave=True)
    eval_chat(model, tokenizer, "Direkt nach Phase 2 (27/36 Layer ersetzt!)")

    # Phase 3: End-to-End Logit-Destillation (stabile LR 8e-5 + Spike-Guard)
    stream_p3 = LongTextStream(tokenizer, seq_len=args.p3_seq, seed=1337)
    run_phase3(
        model, tokenizer, orig_attns, wave_adapters, stream_p3,
        steps=args.p3_steps, accum=args.p3_accum, lr=8e-5, ckpt_path=p3_ckpt,
    )

    print("\n🎉 WaveQwen3-4B-Hybrid Marathon komplett abgeschlossen!")


if __name__ == "__main__":
    main()
