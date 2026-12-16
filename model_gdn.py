# -*- coding: utf-8 -*-
"""
Gated DeltaNet Hybrid (Yang et al., ICLR 2025 / Qwen3-Next-Architektur)
=======================================================================
Fairer State-of-the-Art-Gegner aus der Mamba-2 / Linear-Attention-Klasse:
- Nutzt den offiziellen Fused-Triton-Kernel `fla.ops.gated_delta_rule.chunk_gated_delta_rule`
- Exakt gleiches Hybrid-Layout wie WavePyramidLM (`hybrid_mera_triton`):
  9 Gated-DeltaNet-Blöcke + 2 RoPE-FlashAttention-Blöcke nach Index 4 und 8
- Exakt gleiche Parameterzahl (~84,0M), gleicher Tokenizer (32k), gleiches SwiGLU,
  gleiche Daten und gleiches 4h-Zeitbudget bei 16.384 Token Kontextlänge.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

from model_transformer import Block, GPTConfig


@dataclass
class GDNConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_heads: int = 12          # head_dim = 64
    n_layers: int = 9          # exakt 9 Sequenz-Blöcke wie hybrid_mera_triton
    attn_after: tuple = (4, 8) # exakt 2 RoPE-Attention-Blöcke an denselben Stellen
    attn_heads: int = 12
    mlp_hidden: int = 896      # abgestimmt auf ~84,0M Gesamtparameter
    conv_size: int = 4
    block_size: int = 16384


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x * rms * self.weight


class GatedDeltaNetBlock(nn.Module):
    """Standard Gated DeltaNet Block (Yang et al. 2025) mit offiziellem FLA-Triton-Kernel."""

    def __init__(self, cfg: GDNConfig):
        super().__init__()
        D = cfg.d_model
        H = cfg.n_heads
        dh = D // H
        self.H = H
        self.dh = dh
        self.conv_size = cfg.conv_size

        self.norm1 = RMSNorm(D)
        self.qkv_proj = nn.Linear(D, 3 * D, bias=False)
        self.g_proj = nn.Linear(D, D, bias=False)          # SiLU Output-Gate
        self.ab_proj = nn.Linear(D, 2 * H, bias=True)      # Decay a + Update-Rate beta

        # Kurze kausale Tiefen-Faltung (Standard in Mamba-2 & Gated DeltaNet)
        self.conv = nn.Conv1d(
            3 * D, 3 * D, kernel_size=cfg.conv_size,
            groups=3 * D, padding=cfg.conv_size - 1, bias=True
        )

        # Mamba-2 / GDN Log-Decay-Parameterisierung: g = -exp(A_log) * softplus(a + dt_bias)
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1.0, 16.0)))
        self.dt_bias = nn.Parameter(torch.zeros(H))

        self.o_norm = RMSNorm(dh)
        self.o_proj = nn.Linear(D, D, bias=False)

        # SwiGLU-Kanalmischer (wie in hybrid_mera_triton)
        self.norm2 = RMSNorm(D)
        self.fc1_gate = nn.Linear(D, cfg.mlp_hidden, bias=False)
        self.fc1_up = nn.Linear(D, cfg.mlp_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_hidden, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)

        # Kurze kausale Conv1d + SiLU auf Q, K, V
        qkv = self.qkv_proj(h).transpose(1, 2)             # (B, 3D, T)
        qkv = F.silu(self.conv(qkv)[..., :T]).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.H, self.dh)
        k = k.view(B, T, self.H, self.dh)
        v = v.view(B, T, self.H, self.dh)

        ab = self.ab_proj(h)                               # (B, T, 2H)
        a, b = ab.chunk(2, dim=-1)
        g = -torch.exp(self.A_log.float()) * F.softplus(a.float() + self.dt_bias.float())
        beta = torch.sigmoid(b.float()).to(q.dtype)

        # Offizieller Fused-Triton-Kernel (inkl. L2-Norm auf Q & K im Kernel)
        o, _ = chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta,
            use_qk_l2norm_in_kernel=True,
        )
        o = self.o_norm(o).reshape(B, T, D)
        o = o * F.silu(self.g_proj(h))
        x = x + self.o_proj(o)

        # SwiGLU MLP
        m = self.norm2(x)
        x = x + self.fc2(F.silu(self.fc1_gate(m)) * self.fc1_up(m))
        return x


class GatedDeltaNetHybridLM(nn.Module):
    def __init__(self, cfg: GDNConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(GatedDeltaNetBlock(cfg) for _ in range(cfg.n_layers))
        self.attn = nn.ModuleDict({
            str(i): Block(GPTConfig(n_embd=cfg.d_model, n_head=cfg.attn_heads, rope=True))
            for i in cfg.attn_after
        })
        self.final_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight  # Gewichte teilen

        self.apply(self._init)
        for layer in self.layers:
            nn.init.normal_(layer.o_proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(layer.fc2.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            # A_log nach _init wiederherstellen (da _init nur Linear/Embedding anfasst, bleibt A_log erhalten)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets=None):
        x = self.emb(idx)
        for i, layer in enumerate(self.layers):
            if self.training and (i % 2 == 0):
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
            if str(i) in self.attn:
                x = self.attn[str(i)](x)
        x = self.final_norm(x)
        if targets is not None:
            # Exakte Chunked-Cross-Entropy (identische Mathematik & Gradienten, spart ~4 GB VRAM bei 16k)
            loss_sum = 0.0
            for s in range(0, x.shape[1], 4096):
                lc = self.head(x[:, s:s + 4096])
                loss_sum = loss_sum + F.cross_entropy(
                    lc.float().view(-1, lc.size(-1)),
                    targets[:, s:s + 4096].reshape(-1),
                    reduction="sum",
                )
            return None, loss_sum / targets.numel()
        logits = self.head(x)
        return logits, None
