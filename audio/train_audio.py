# -*- coding: utf-8 -*-
"""
Roh-Audio-Vergleich (16.000 Samples = 1 Sekunde echte Schallwelle, 10 Klassen):
  wave             : Reine Wellen-Pyramide (9 Stufen, Reichweite 19.683 Samples, O(T))
  hybrid_rope      : 7 Wellen-Stufen + 2 RoPE-Attention-Schichten
  transformer_rope : Moderner RoPE-Transformer (7 Schichten, O(T^2))

Gleiche Parameterzahl (~1,4 Mio.), gleiches Zeitbudget (Standard 15 Min/Modell),
sprechergetrennte offizielle Google-Aufteilung (Train / Val / Test).
Test wird pro Modell erst ganz am Ende EINMAL ausgewertet.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_transformer import Block, GPTConfig  # noqa: E402
from model_wave import WaveConfig, WavePyramidLM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "sc10_raw.npz")
D = 64  # komplexe Kanäle (reell: 128)


class RawWaveStem(nn.Module):
    """Winziger, identischer 1-ms-Rohwellen-Eingang (16 Samples, Stride 8 -> 1999 Frames, kein Spektrogramm)."""
    def __init__(self, out_dim):
        super().__init__()
        self.proj = nn.Linear(16, out_dim)

    def forward(self, x):
        # x: (B, 16000, 1) -> 16-Sample-Fenster mit Stride 8 -> (B, 1999, out_dim)
        return F.gelu(self.proj(x.squeeze(-1).unfold(1, 16, 8)))


class AudioWave(nn.Module):
    def __init__(self, n_classes=10, hybrid=False):
        super().__init__()
        if hybrid:
            dil = (1, 3, 9, 27, 81, 243, 729)
            attn_after = (3, 6)
        else:
            dil = (1, 3, 9, 27, 81, 243, 729, 1, 3)  # Reichweite 2187 > 1999 Frames
            attn_after = ()
        core = WavePyramidLM(WaveConfig(
            vocab_size=2, d_wave=D, n_heads=4, dilations=dil,
            attn_after=attn_after, attn_heads=4, attn_rope=True, mlp_mult=3.0,
        ))
        self.levels, self.attn, self.norm = core.levels, core.attn, core.final_norm
        self.inp = RawWaveStem(2 * D)
        self.head = nn.Linear(2 * D, n_classes)

    def forward(self, x):
        re, im = self.inp(x).chunk(2, dim=-1)
        for i, lvl in enumerate(self.levels):
            re, im = lvl(re, im)
            if str(i) in self.attn:
                re, im = self.attn[str(i)](torch.cat([re, im], -1)).chunk(2, dim=-1)
        re, im = self.norm(re, im)
        h = torch.cat([re, im], dim=-1).mean(dim=1)
        return self.head(h)


class AudioTransformer(nn.Module):
    def __init__(self, n_classes=10, n_layer=7):
        super().__init__()
        cfg = GPTConfig(n_embd=2 * D, n_head=4, n_layer=n_layer, rope=True)
        self.inp = RawWaveStem(2 * D)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(n_layer))
        self.ln = nn.LayerNorm(2 * D)
        self.head = nn.Linear(2 * D, n_classes)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        h = self.ln(h).mean(dim=1)
        return self.head(h)


def build(name):
    if name == "wave":
        return AudioWave(hybrid=False)
    if name == "hybrid_rope":
        return AudioWave(hybrid=True)
    return AudioTransformer()


@torch.no_grad()
def eval_split(model, x_arr, y_arr, B, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for i in range(0, len(y_arr), B):
        xb = torch.from_numpy(x_arr[i:i + B].astype(np.float32) / 32768.0).unsqueeze(-1).to(device)
        yb = torch.from_numpy(y_arr[i:i + B]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        loss_sum += F.cross_entropy(logits.float(), yb, reduction="sum").item()
        correct += (logits.argmax(-1) == yb).sum().item()
        total += len(yb)
    model.train()
    return correct / total, loss_sum / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["wave", "hybrid_rope", "transformer_rope"], required=True)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=100)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"

    z = np.load(DATA)
    x_tr, y_tr = z["x_train"], z["y_train"]
    x_va, y_va = z["x_val"], z["y_val"]
    x_te, y_te = z["x_test"], z["y_test"]

    raw_model = build(args.model).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model = torch.compile(raw_model)
    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.02, fused=True)

    # Aufwärmen außerhalb des Zeitbudgets (fairer Vergleich)
    torch.cuda.reset_peak_memory_stats()
    xw = torch.randn(args.batch, 16000, 1, device=device)
    yw = torch.zeros(args.batch, dtype=torch.long, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lw = F.cross_entropy(model(xw).float(), yw)
    lw.backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    vram = torch.cuda.max_memory_allocated() / 1e9

    run_dir = os.path.join(HERE, "runs", args.model)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best.pt")

    budget = args.minutes * 60.0
    t0 = time.time()
    step, clips_seen, best_val = 0, 0, -1.0
    print(f"Modell: {args.model} | {n_params / 1e6:.2f} M Param | VRAM {vram:.2f} GB | Budget {args.minutes:.1f} min", flush=True)

    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        lr = args.lr * min(1.0, (step + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        loss_acc = 0.0
        for _ in range(args.accum):
            ix = np.random.randint(0, len(y_tr), args.batch)
            xb = torch.from_numpy(x_tr[ix].astype(np.float32) / 32768.0).unsqueeze(-1).to(device, non_blocking=True)
            yb = torch.from_numpy(y_tr[ix]).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb) / args.accum
            loss.backward()
            loss_acc += loss.item()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        clips_seen += args.batch * args.accum

        if step % args.eval_every == 0:
            va_acc, va_loss = eval_split(raw_model, x_va, y_va, args.batch * 2, device)
            cps = clips_seen / max(time.time() - t0, 1e-6)
            tag = ""
            if va_acc > best_val:
                best_val = va_acc
                torch.save(raw_model.state_dict(), best_path)
                tag = " *bester*"
            print(f"Schritt {step:4d} | {clips_seen:6d} Clips | tr_loss {loss_acc:.3f} | val_acc {va_acc*100:5.2f}%{tag} | {cps:5.1f} Clips/s", flush=True)

    # Einmalige Endbewertung auf Val & ungesehenem Test
    va_acc, _ = eval_split(raw_model, x_va, y_va, args.batch * 2, device)
    if va_acc > best_val:
        best_val = va_acc
        torch.save(raw_model.state_dict(), best_path)
    raw_model.load_state_dict(torch.load(best_path, map_location=device))
    te_acc, te_loss = eval_split(raw_model, x_te, y_te, args.batch * 2, device)
    el = time.time() - t0
    cps = clips_seen / max(el, 1e-6)
    res = {
        "model": args.model, "params_m": round(n_params / 1e6, 2), "vram_gb": round(vram, 2),
        "clips_seen": clips_seen, "clips_per_s": round(cps, 1),
        "best_val_acc": round(best_val * 100, 2), "test_acc": round(te_acc * 100, 2), "test_loss": round(te_loss, 4),
    }
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    print(f"FERTIG {args.model}: Test-Acc {te_acc*100:.2f}% | Best-Val {best_val*100:.2f}% | {cps:.1f} Clips/s | VRAM {vram:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
