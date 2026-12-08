# -*- coding: utf-8 -*-
"""
Neuronale Zeitreihen-Modelle für den Trading-Vergleich (alle kausal: Ausgabe bei t sieht nur Eingaben <= t).
  wave        : Wellen-Pyramide (12 Stufen, Reichweite 19.683 Minuten)
  hybrid      : 9 Wellen-Stufen + 2 Attention-Schichten
  transformer : moderner Transformer mit RoPE
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_transformer import Block, GPTConfig  # noqa: E402
from model_wave import WaveConfig, WavePyramidLM  # noqa: E402

D = 128  # komplexe Kanäle (reell 256)


class SeriesWave(nn.Module):
    def __init__(self, n_feat, hybrid=False):
        super().__init__()
        dil = (1, 3, 9, 27, 81, 243, 729, 2187, 6561) if hybrid else (1, 3, 9, 27, 81, 243, 729, 2187, 6561, 1, 3, 9)
        core = WavePyramidLM(WaveConfig(vocab_size=2, d_wave=D, n_heads=4, dilations=dil,
                                        attn_after=(4, 8) if hybrid else (), attn_heads=8))
        self.levels, self.attn, self.norm = core.levels, core.attn, core.final_norm
        self.inp = nn.Linear(n_feat, 2 * D)
        self.out = nn.Linear(2 * D, 1)

    def forward(self, x):
        re, im = self.inp(x).chunk(2, dim=-1)
        for i, lvl in enumerate(self.levels):
            re, im = lvl(re, im)
            if str(i) in self.attn:
                re, im = self.attn[str(i)](torch.cat([re, im], -1)).chunk(2, dim=-1)
        re, im = self.norm(re, im)
        return self.out(torch.cat([re, im], -1)).squeeze(-1)


class SeriesTransformer(nn.Module):
    def __init__(self, n_feat, n_layer=8):
        super().__init__()
        cfg = GPTConfig(n_embd=2 * D, n_head=8, n_layer=n_layer, rope=True)
        self.inp = nn.Linear(n_feat, 2 * D)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(n_layer))
        self.ln = nn.LayerNorm(2 * D)
        self.out = nn.Linear(2 * D, 1)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(self.ln(h)).squeeze(-1)


def build(name, n_feat):
    if name == "wave":
        return SeriesWave(n_feat)
    if name == "hybrid":
        return SeriesWave(n_feat, hybrid=True)
    return SeriesTransformer(n_feat)


def causality_check(model, n_feat, T=4096, device="cuda"):
    """Verändert die Eingabe an Position p und prüft, dass Ausgaben VOR p unverändert bleiben."""
    model.eval()
    x = torch.randn(1, T, n_feat, device=device)
    p = T // 2
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a = model(x).float()
        x2 = x.clone()
        x2[:, p:] += torch.randn_like(x2[:, p:])
        b = model(x2).float()
    model.train()
    return float((a[:, :p] - b[:, :p]).abs().max())
