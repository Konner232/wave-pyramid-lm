# -*- coding: utf-8 -*-
"""
WaveQwen3-4B-Hybrid: Drop-in WavePyramid (MERA + Fused Triton) Adapter für Qwen3-4B
====================================================================================
Ersetzt 27 von 36 Self-Attention-Layern in Qwen3-4B (Apache 2.0) durch Konrads
komplexwertige Wellen-Pyramide (`wave_triton.py` + MERA-Entangler + lokalem k=4-Branch).
Jeder 4. Layer (Index 3, 7, 11, 15, 19, 23, 27, 31, 35) bleibt als echte Attention erhalten:
  -> 75 % weniger KV-Cache bei langem Kontext
  -> 100 % der MLP-Wissensgewichte & Embeddings bleiben intakt!
"""
import math
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Zugriff auf wave_triton.py und model_wave.py im übergeordneten Ordner
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model_wave import ComplexRMSNorm, _mera_entangle, shift_right
from wave_triton import fused_wave_triangle

# Standard-Hybrid-Plan für Qwen3-4B (36 Layer -> 9 Attention + 27 Wave)
QWEN3_KEEP_ATTN = (3, 7, 11, 15, 19, 23, 27, 31, 35)
QWEN3_WAVE_LAYERS = tuple(i for i in range(36) if i not in QWEN3_KEEP_ATTN)
_CYCLE_9 = (1, 3, 9, 27, 81, 243, 729, 2187, 6561)
QWEN3_WAVE_DILATIONS = {
    layer_idx: _CYCLE_9[pos % len(_CYCLE_9)]
    for pos, layer_idx in enumerate(QWEN3_WAVE_LAYERS)
}


class WaveAttentionAdapter(nn.Module):
    """
    Drop-in-Ersatz für Qwen3Attention (`(B, T, 2560) -> ((B, T, 2560), None)`).
    Kombiniert:
      1. Lokale kausale k=4 Tiefen-Faltung (damit auch hohe Dilations-Stufen lokale Syntax sehen)
      2. MERA-2-Site unitärer kausaler Entangler über Dreiecksgrenzen
      3. Fused Triton 3-Wege-Wellen-Pyramiden-Kernel (`wave_triton.py`) mit Dreiecks-Kohärenz-Voting & modReLU
      4. Flaschenhals-Steuerung (`rank=512`) -> ~19,0M Parameter (weniger als Original-Attention mit 26,2M!)
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        dilation: int = 1,
        n_heads: int = 20,      # d_wave = 1280 -> head_dim = 64 (exakte 2er-Potenz für Triton!)
        ctrl_rank: int = 512,
        layer_idx: int = 0,
    ):
        super().__init__()
        assert hidden_size % 2 == 0
        self.hidden_size = hidden_size
        self.d_wave = hidden_size // 2
        self.n_heads = n_heads
        assert self.d_wave % n_heads == 0, f"d_wave={self.d_wave} muss durch n_heads={n_heads} teilbar sein"
        self.dh = self.d_wave // n_heads
        self.dilation = dilation
        self.ent_off = max(1, dilation // 3)
        self.layer_idx = layer_idx

        # 1) Eingangs-Projektion in den komplexen Wellenraum [Re, Im]
        self.in_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # 2) Lokaler kausaler k=4 Branch (erfasst unmittelbare Nachbar-Tokens t-1..t-3)
        self.local_conv = nn.Conv1d(
            hidden_size, hidden_size, kernel_size=4,
            groups=hidden_size, padding=3, bias=True,
        )
        self.local_gate = nn.Parameter(torch.full((hidden_size,), 0.25))

        # 3) Komplexe Norm & gelernte statische komplexe Gewichte (wie in WavePyramidLevel)
        self.norm = ComplexRMSNorm(self.d_wave)
        ang = torch.randn(3, self.d_wave) * math.pi
        self.w_re = nn.Parameter(torch.cos(ang) * 0.5)
        self.w_im = nn.Parameter(torch.sin(ang) * 0.5)
        self.vote_temp = nn.Parameter(torch.ones(n_heads))
        self.mod_bias = nn.Parameter(torch.full((self.d_wave,), -0.1))

        # 4) Flaschenhals-Steuerung für selektive 3-Tap-Phasen (theta: 3*D) + Gate (D) & MERA (2*D)
        self.ctrl_down = nn.Linear(hidden_size, ctrl_rank, bias=False)
        self.ctrl_up = nn.Linear(ctrl_rank, 4 * self.d_wave, bias=True)
        self.mera_down = nn.Linear(hidden_size, ctrl_rank, bias=False)
        self.mera_up = nn.Linear(ctrl_rank, 2 * self.d_wave, bias=True)

        # 5) Ausgangs-Projektion zurück in den Qwen3-Residual-Stream
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Saubere Initialisierung
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.ctrl_down.weight, std=0.02)
        nn.init.zeros_(self.ctrl_up.weight)
        nn.init.zeros_(self.ctrl_up.bias)
        nn.init.normal_(self.mera_down.weight, std=0.02)
        nn.init.zeros_(self.mera_up.weight)
        nn.init.zeros_(self.mera_up.bias)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def _wave_core(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, C = hidden_states.shape
        z = self.in_proj(hidden_states)

        # Lokale kausale Mischung (t-3..t)
        loc = self.local_conv(z.transpose(1, 2))[..., :T].transpose(1, 2)
        z = z + self.local_gate * F.silu(loc)

        re, im = z.chunk(2, dim=-1)
        nr, ni = self.norm(re, im)
        n_cat = torch.cat([nr, ni], dim=-1)

        # MERA-2-Site kausaler unitärer Entangler
        m_out = self.mera_up(F.silu(self.mera_down(n_cat)))
        nr_s, ni_s = _mera_entangle(nr, ni, m_out, self.ent_off)

        # Selektive Phasenmodulation (theta: B,T,3D) & Ausgangs-Gate (B,T,D)
        ctrl = self.ctrl_up(F.silu(self.ctrl_down(n_cat)))
        theta = ctrl[..., :3 * self.d_wave]
        gate_out = ctrl[..., 3 * self.d_wave:]

        # Fused Triton GPU-Kernel (Training & Prefill)
        if hidden_states.is_cuda:
            dr, di = fused_wave_triangle(
                nr_s, ni_s, theta, gate_out,
                self.w_re, self.w_im, self.vote_temp, self.mod_bias,
                self.dilation, self.n_heads,
            )
        else:
            dr, di = self._pytorch_triangle(nr_s, ni_s, theta, gate_out)

        out = self.out_proj(torch.cat([re + dr, im + di], dim=-1))
        return out

    def _pytorch_triangle(self, nr_s, ni_s, theta, gate_out):
        B, T, D = nr_s.shape
        H, dh = self.n_heads, self.dh
        s0r, s0i = nr_s, ni_s
        s1r, s1i = shift_right(nr_s, self.dilation), shift_right(ni_s, self.dilation)
        s2r, s2i = shift_right(nr_s, 2 * self.dilation), shift_right(ni_s, 2 * self.dilation)

        th0, th1, th2 = theta.chunk(3, dim=-1)
        c0, sn0 = torch.cos(th0), torch.sin(th0)
        c1, sn1 = torch.cos(th1), torch.sin(th1)
        c2, sn2 = torch.cos(th2), torch.sin(th2)
        tw0r = self.w_re[0] * c0 - self.w_im[0] * sn0
        tw0i = self.w_re[0] * sn0 + self.w_im[0] * c0
        tw1r = self.w_re[1] * c1 - self.w_im[1] * sn1
        tw1i = self.w_re[1] * sn1 + self.w_im[1] * c1
        tw2r = self.w_re[2] * c2 - self.w_im[2] * sn2
        tw2i = self.w_re[2] * sn2 + self.w_im[2] * c2

        u0r, u0i = s0r * tw0r - s0i * tw0i, s0r * tw0i + s0i * tw0r
        u1r, u1i = s1r * tw1r - s1i * tw1i, s1r * tw1i + s1i * tw1r
        u2r, u2i = s2r * tw2r - s2i * tw2i, s2r * tw2i + s2i * tw2r

        Ur = torch.stack([u0r, u1r, u2r]).view(3, B, T, H, dh)
        Ui = torch.stack([u0i, u1i, u2i]).view(3, B, T, H, dh)
        scale = 1.0 / math.sqrt(dh)
        c01 = (Ur[0] * Ur[1] + Ui[0] * Ui[1]).sum(-1) * scale
        c12 = (Ur[1] * Ur[2] + Ui[1] * Ui[2]).sum(-1) * scale
        c02 = (Ur[0] * Ur[2] + Ui[0] * Ui[2]).sum(-1) * scale
        votes = torch.stack([c01 + c02, c01 + c12, c12 + c02])
        gate = F.softmax(votes.float() * self.vote_temp, dim=0).to(nr_s.dtype).unsqueeze(-1)
        yr = (gate * Ur).sum(0).reshape(B, T, D)
        yi = (gate * Ui).sum(0).reshape(B, T, D)
        amp = torch.sqrt(yr * yr + yi * yi + 1e-4)
        s = (F.relu(amp + self.mod_bias) / amp) * (2.0 * torch.sigmoid(gate_out))
        return yr * s, yi * s

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache=None,
        use_cache: Optional[bool] = False,
        **kwargs,
    ):
        # Kompatibel mit Qwen3DecoderLayer.forward: gibt (attn_output, None) zurück
        out = self._wave_core(hidden_states)
        return out, None


def save_wave_adapters(model, path: str, layer_indices=QWEN3_WAVE_LAYERS):
    """Speichert NUR die trainierten Wave-Adapter (~1 GB statt 8 GB Gesamtmodell)."""
    state = {}
    for idx in layer_indices:
        mod = model.model.layers[idx].self_attn
        if isinstance(mod, WaveAttentionAdapter):
            state[str(idx)] = {
                "dilation": mod.dilation,
                "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in mod.state_dict().items()},
            }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_wave_adapters(model, path: str, device="cuda", dtype=torch.bfloat16):
    """Lädt gespeicherte Wave-Adapter in ein geladenes Qwen3-4B-Modell."""
    state = torch.load(path, map_location="cpu")
    hidden_size = model.config.hidden_size
    loaded = []
    for k, entry in state.items():
        idx = int(k)
        adapter = WaveAttentionAdapter(
            hidden_size=hidden_size,
            dilation=entry["dilation"],
            layer_idx=idx,
        ).to(device=device, dtype=dtype)
        adapter.load_state_dict(entry["state_dict"])
        model.model.layers[idx].self_attn = adapter
        loaded.append(idx)
    return sorted(loaded)
