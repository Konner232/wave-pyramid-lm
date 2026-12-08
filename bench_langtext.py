# -*- coding: utf-8 -*-
"""
Langtext-Test Teil A: Geschwindigkeit & Speicher bei wachsender Textlänge.
Beide Modelle (~82-85 M Parameter) verarbeiten pro Schritt gleich viele Tokens (16.384),
nur die Länge der einzelnen Texte steigt: 512 -> 16.384 Tokens.
"""
import csv
import os
import time

import torch

from model_transformer import GPT, GPTConfig
from model_wave import WaveConfig, WavePyramidLM

HERE = os.path.dirname(os.path.abspath(__file__))
LONG_DIL = (1, 3, 9, 27, 81, 243, 729, 2187, 6561, 1, 3, 9)  # Reichweite 19.683 Tokens, 12 Stufen
TOKENS_PER_STEP = 16384
LENGTHS = [512, 1024, 2048, 4096, 8192, 16384]


def make(name, T):
    if name == "wave":
        return WavePyramidLM(WaveConfig(vocab_size=32000, block_size=T, dilations=LONG_DIL))
    return GPT(GPTConfig(vocab_size=32000, block_size=T))


def bench(name, T):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    B = max(1, TOKENS_PER_STEP // T)
    m = make(name, T).cuda()
    f = torch.compile(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)

    def step():
        x = torch.randint(0, 32000, (B, T), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = f(x, x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    try:
        step(); step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        n = 5
        for _ in range(n):
            step()
        torch.cuda.synchronize()
        tps = n * B * T / (time.time() - t)
        mem = torch.cuda.max_memory_allocated() / 1e9
        res = (int(tps), round(mem, 2))
    except torch.OutOfMemoryError:
        res = ("OOM", ">12")
    del m, f, opt
    torch.cuda.empty_cache()
    return res


def main():
    rows = []
    print(f"{'Länge':>7s} | {'Wellen Tok/s':>12s} {'VRAM':>6s} | {'Transf. Tok/s':>13s} {'VRAM':>6s} | Wellen/Transf.")
    for T in LENGTHS:
        w = bench("wave", T)
        g = bench("transformer", T)
        ratio = f"{w[0] / g[0]:.2f}x" if isinstance(w[0], int) and isinstance(g[0], int) else "-"
        print(f"{T:7d} | {str(w[0]):>12s} {str(w[1]):>6s} | {str(g[0]):>13s} {str(g[1]):>6s} | {ratio}", flush=True)
        rows.append([T, w[0], w[1], g[0], g[1], ratio])
    with open(os.path.join(HERE, "bench_langtext.csv"), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([["laenge", "wave_tok_s", "wave_vram_gb", "transformer_tok_s", "transformer_vram_gb", "verhaeltnis"]] + rows)


if __name__ == "__main__":
    main()
