# -*- coding: utf-8 -*-
"""
Wellen-Pyramide (WavePyramidLM)
===============================
Konrads Idee, diesmal mathematisch echt umgesetzt:

* Jedes Token wird zu einer komplexen Welle (Realteil + Imaginärteil = Amplitude + Phase).
* Eine Pyramiden-Stufe k fasst immer DREI Wellen zusammen: die aktuelle Position t sowie
  t - 3^k und t - 2*3^k (kausal: nur Vergangenheit). Stufe 0 schaut 1 Token zurück,
  Stufe 1 drei, Stufe 2 neun ... Nach L Stufen deckt die Spitze 3^L Tokens ab
  (L=7 -> 2187, genau die Basisbreite der ursprünglichen Dreiecks-Pyramide).
* Jede der drei Wellen wird mit einem gelernten komplexen Gewicht phasengedreht.
* Dreiecks-Mehrheitsentscheid: Die Kohärenz (Re<a, conj(b)>) zwischen den drei Wellen
  bestimmt, wer sich durchsetzt (zwei übereinstimmende Wellen überstimmen den Ausreißer).
* Die gewichteten Wellen werden ÜBERLAGERT (Summe komplexer Zahlen -> echte Interferenz:
  gleiche Phase verstärkt, Gegenphase löscht aus).
* modReLU-Nichtlinearität auf der Amplitude, Phase bleibt erhalten.

Rechenaufwand pro Stufe: O(T) statt O(T^2) wie bei Attention.
Komplexe Zahlen werden als (re, im)-Paare reeller Tensoren gerechnet, damit bf16-Autocast
auf der RTX 4070 funktioniert.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


@dataclass
class WaveConfig:
    vocab_size: int = 32000
    d_wave: int = 384          # Anzahl komplexer Kanäle (reell: 2 * d_wave)
    n_heads: int = 8           # Kohärenz wird pro Kopf gemessen
    levels: int = 6            # Pyramiden-Stufen pro Pyramide (Reichweite 3^levels)
    n_pyramids: int = 2        # Wie viele Pyramiden übereinander gestapelt werden
    mlp_mult: float = 3.0      # 3 statt 4, damit die Steuer-Schicht die Parameterzahl nicht aufbläht
    block_size: int = 512
    dropout: float = 0.0
    selective: bool = True     # inhaltsabhängige Phasen/Stärken (False = rein statische Wellen)
    dilations: tuple = None    # optional eigene Stufen-Abstände (z.B. für sehr lange Texte)
    attn_after: tuple = ()     # Hybrid: nach diesen Stufen-Indizes je eine Attention-Schicht einfügen
    attn_heads: int = 12
    attn_rope: bool = False    # RoPE-Positionskodierung in den Hybrid-Attention-Schichten
    use_qkv_resonance: bool = False   # Upgrade 1: gerichtete QKV-Resonanz statt symmetrischem Dreiecks-Voting
    use_swiglu: bool = False          # Upgrade 2: gegateter SwiGLU-Kanalmischer statt GELU-MLP
    use_standing_wave: bool = False   # Upgrade 3: gedämpfte komplexe stehende Welle (O(T log T) Parallel-Scan)
    use_mera_entangler: bool = False  # Quantum 1: kausaler 2-Site unitärer MERA-Entangler über Dreiecksgrenzen
    use_unitary_gate: bool = False    # Quantum 2: exaktes unitäres 3x3 Householder-Quanten-Gatter im Dreieck
    use_born_readout: bool = False    # Quantum 3: Bornsche Mess-Regel log(|<phi_i | psi_t>|^2) am Ausgang
    use_triton: bool = False          # Fused Triton-GPU-Kernel für den Dreiecks-Wellen-Schritt (halber VRAM!)


def _mera_entangle(nr: torch.Tensor, ni: torch.Tensor, m_out: torch.Tensor, ent_off: int):
    """Kausaler 2-Site unitärer MERA-Entangler (ausgelagert für speichersparendes Checkpointing)."""
    m_th, m_ph = m_out.chunk(2, dim=-1)
    m_th = m_th * 0.5
    c_th, s_th = torch.cos(m_th), torch.sin(m_th)
    c_ph, s_ph = torch.cos(m_ph), torch.sin(m_ph)
    pr, pi = shift_right(nr, ent_off), shift_right(ni, ent_off)
    rot_r = pr * c_ph - pi * s_ph
    rot_i = pr * s_ph + pi * c_ph
    return c_th * nr + s_th * rot_r, c_th * ni + s_th * rot_i


def complex_parallel_scan(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor):
    """
    Exakter kausaler Parallel-Scan (Hillis-Steele) für die komplexe stehende Welle:
        h_t = a_t * h_{t-1} + b_t,   mit a_t = ar_t + i*ai_t, b_t = br_t + i*bi_t
    Rechnet in float32 für numerische Stabilität über 8k-16k Schritte, O(log T) Schritte ohne T-Schleife.
    """
    T = ar.shape[1]
    ar, ai, br, bi = ar.float(), ai.float(), br.float(), bi.float()
    step = 1
    while step < T:
        ar_p, ai_p = ar[:, :-step], ai[:, :-step]
        br_p, bi_p = br[:, :-step], bi[:, :-step]
        ar_c, ai_c = ar[:, step:], ai[:, step:]
        br_c, bi_c = br[:, step:], bi[:, step:]
        # b_new = a_c * b_p + b_c
        nbr = ar_c * br_p - ai_c * bi_p + br_c
        nbi = ar_c * bi_p + ai_c * br_p + bi_c
        # a_new = a_c * a_p
        nar = ar_c * ar_p - ai_c * ai_p
        nai = ar_c * ai_p + ai_c * ar_p
        br = torch.cat([br[:, :step], nbr], dim=1)
        bi = torch.cat([bi[:, :step], nbi], dim=1)
        ar = torch.cat([ar[:, :step], nar], dim=1)
        ai = torch.cat([ai[:, :step], nai], dim=1)
        step *= 2
    return br, bi


def shift_right(x: torch.Tensor, d: int) -> torch.Tensor:
    """Verschiebt entlang der Zeitachse um d (kausal, vorne Nullen)."""
    if d <= 0:
        return x
    T = x.shape[1]
    if d >= T:
        return torch.zeros_like(x)
    return F.pad(x, (0, 0, d, 0))[:, :T]


class ComplexRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, re, im):
        p = (re.float() ** 2 + im.float() ** 2).mean(-1, keepdim=True)
        inv = torch.rsqrt(p + self.eps).to(re.dtype)
        return re * inv * self.scale, im * inv * self.scale


class WavePyramidLevel(nn.Module):
    def __init__(self, cfg: WaveConfig, dilation: int):
        super().__init__()
        D, H = cfg.d_wave, cfg.n_heads
        assert D % H == 0
        self.D, self.H, self.dilation = D, H, dilation
        self.norm = ComplexRMSNorm(D)
        # Komplexe Gewichte für die 3 Ecken des Dreiecks (Phasendrehung + Verstärkung)
        ang = torch.randn(3, D) * 0.1
        mag = torch.tensor([0.6, 0.25, 0.15]).unsqueeze(1).expand(3, D).clone()
        self.w_re = nn.Parameter(mag * torch.cos(ang))
        self.w_im = nn.Parameter(mag * torch.sin(ang))
        self.vote_temp = nn.Parameter(torch.ones(H))
        self.mod_bias = nn.Parameter(torch.zeros(D))
        # Kanal-Mischung (wie ein MLP, auf [re, im])
        self.selective = cfg.selective
        self.use_qkv = cfg.use_qkv_resonance
        self.use_swiglu = cfg.use_swiglu
        self.use_standing = cfg.use_standing_wave
        self.use_mera = cfg.use_mera_entangler
        self.use_unitary = cfg.use_unitary_gate
        self.use_triton = cfg.use_triton
        if self.use_mera:
            # Quantum 1: MERA-Entangler verschränkt benachbarte Positionen über Dreiecksgrenzen (unitär!)
            self.mera_proj = nn.Linear(2 * D, 2 * D)
        if self.use_unitary:
            # Quantum 2: Komplexer Householder-Reflexionsvektor v in C^3 pro Kanal -> exaktes U(3)-Gatter
            self.hh_re = nn.Parameter(torch.randn(3, D) * 0.5)
            self.hh_im = nn.Parameter(torch.randn(3, D) * 0.5)
            self.hh_phase = nn.Parameter(torch.zeros(3, D))
        if self.selective:
            # Inhaltsabhängige Wellensteuerung:
            #   theta (3*D): Empfänger-Position t stimmt die Phase für jede der 3 Ecken selbst ab
            #   alpha (D):   Sender-Position bestimmt die eigene Wellenstärke (was wird "gesendet")
            #   gate  (D):   Ausgangs-Tor (wie stark wird das Interferenzergebnis übernommen)
            self.ctrl = nn.Linear(2 * D, 5 * D)
        if self.use_qkv:
            # Upgrade 1: Gerichtete Query- & Key-Wellen (asymmetrische Resonanz statt symmetrischem Voting)
            self.qk_proj = nn.Linear(2 * D, 4 * D, bias=False)
        if self.use_standing:
            # Upgrade 3: Komplexe stehende Welle mit inhaltsabhängigem Vergessens-Tor & Abruf-Welle
            # [decay_logit (D), omega (D), q_re (D), q_im (D)]
            self.sw_proj = nn.Linear(2 * D, 4 * D)
            self.sw_scale = nn.Parameter(torch.full((D,), 0.1))
        self.mlp_norm = ComplexRMSNorm(D)
        if self.use_swiglu:
            # Upgrade 2: Gegatetes SwiGLU (2/3 Hidden-Breite -> identische Parameterzahl!)
            h_dim = int(round((cfg.mlp_mult * 2 * D * 2 / 3) / 64) * 64)
            self.fc1_gate = nn.Linear(2 * D, h_dim, bias=False)
            self.fc1_up = nn.Linear(2 * D, h_dim, bias=False)
            self.fc2 = nn.Linear(h_dim, 2 * D, bias=False)
        else:
            h_dim = int(round((cfg.mlp_mult * 2 * D) / 64) * 64)
            self.fc1 = nn.Linear(2 * D, h_dim)
            self.fc2 = nn.Linear(h_dim, 2 * D)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, re, im):
        B, T, D = re.shape
        H, dh = self.H, D // self.H
        nr, ni = self.norm(re, im)
        n_cat = torch.cat([nr, ni], dim=-1)

        # 1) Drei kausale Wellen: t, t-d, t-2d  -> (3,B,T,D), dann Phasendrehung (komplexe Multiplikation)
        d = self.dilation
        if self.use_mera:
            # Quantum 1: kausaler 2-Site unitärer MERA-Entangler zwischen t und t - max(1, d//2)
            ent_off = max(1, d // 2)
            m_out = self.mera_proj(n_cat)
            if self.training:
                nr, ni = torch.utils.checkpoint.checkpoint(
                    _mera_entangle, nr, ni, m_out, ent_off, use_reentrant=False
                )
            else:
                nr, ni = _mera_entangle(nr, ni, m_out, ent_off)
            n_cat = torch.cat([nr, ni], dim=-1)

        wr, wi = self.w_re.view(3, 1, 1, D), self.w_im.view(3, 1, 1, D)
        if self.selective:
            c = self.ctrl(n_cat)
            theta, alpha, gate_out = c[..., : 3 * D], c[..., 3 * D: 4 * D], c[..., 4 * D:]
            src = 2.0 * torch.sigmoid(alpha)             # Sender-Stärke (Start: 1.0)
            nr_s, ni_s = nr * src, ni * src
        else:
            nr_s, ni_s = nr, ni

        if self.use_triton and self.selective and (not self.use_qkv) and (not self.use_unitary):
            # Fused Triton-GPU-Kernel: 1 einziger SRAM-Durchlauf statt ~15 VRAM-Kopien!
            from wave_triton import fused_wave_triangle
            out_r, out_i = fused_wave_triangle(
                nr_s, ni_s, theta, gate_out, self.w_re, self.w_im, self.vote_temp, self.mod_bias, d, H
            )
            re = re + self.drop(out_r)
            im = im + self.drop(out_i)
        else:
            Sr = torch.stack([nr_s, shift_right(nr_s, d), shift_right(nr_s, 2 * d)])
            Si = torch.stack([ni_s, shift_right(ni_s, d), shift_right(ni_s, 2 * d)])
            if self.selective:
                th = theta.view(B, T, 3, D).permute(2, 0, 1, 3)  # (3,B,T,D)
                cr, ci = torch.cos(th), torch.sin(th)
                wr, wi = wr * cr - wi * ci, wr * ci + wi * cr     # statische * dynamische Phase
            if self.use_unitary:
                # Quantum 2: Exaktes unitäres 3x3 Householder-Quanten-Gatter U = D_phase * (I - 2 v v^H / ||v||^2)
                # Erhält die gesamte Wellen-Energie im Dreieck exakt (||U z||^2 = ||z||^2)!
                vr = self.hh_re.view(3, 1, 1, D)
                vi = self.hh_im.view(3, 1, 1, D)
                v_norm2 = (vr * vr + vi * vi).sum(0, keepdim=True) + 1e-6
                # v^H * S = sum_j conj(v_j) * S_j
                dot_r = (vr * Sr + vi * Si).sum(0, keepdim=True) / v_norm2
                dot_i = (vr * Si - vi * Sr).sum(0, keepdim=True) / v_norm2
                # H * S = S - 2 * v * (v^H S)
                hr = Sr - 2.0 * (vr * dot_r - vi * dot_i)
                hi = Si - 2.0 * (vr * dot_i + vi * dot_r)
                # Phasen-Diagonale e^{i*gamma} (ebenfalls streng unitär)
                ph = self.hh_phase.view(3, 1, 1, D)
                cp, sp = torch.cos(ph), torch.sin(ph)
                Ur = hr * cp - hi * sp
                Ui = hr * sp + hi * cp
            else:
                Ur = Sr * wr - Si * wi
                Ui = Sr * wi + Si * wr

            # 2) Gewichtung der 3 Ecken: entweder gerichtete QKV-Resonanz (Upgrade 1) oder Dreiecks-Voting
            Ur_h = Ur.view(3, B, T, H, dh)
            Ui_h = Ui.view(3, B, T, H, dh)
            scale = 1.0 / math.sqrt(dh)
            if self.use_qkv:
                qr, qi, kr, ki = self.qk_proj(n_cat).chunk(4, dim=-1)
                Kr = torch.stack([kr, shift_right(kr, d), shift_right(kr, 2 * d)]).view(3, B, T, H, dh)
                Ki = torch.stack([ki, shift_right(ki, d), shift_right(ki, 2 * d)]).view(3, B, T, H, dh)
                qr_h = qr.view(1, B, T, H, dh)
                qi_h = qi.view(1, B, T, H, dh)
                # Gerichtete Resonanz: Empfänger-Query fragt die 3 Sender-Keys ab
                votes = ((qr_h * Kr + qi_h * Ki).sum(-1)) * scale            # (3,B,T,H)
            else:
                c01 = ((Ur_h[0] * Ur_h[1] + Ui_h[0] * Ui_h[1]).sum(-1)) * scale
                c12 = ((Ur_h[1] * Ur_h[2] + Ui_h[1] * Ui_h[2]).sum(-1)) * scale
                c02 = ((Ur_h[0] * Ur_h[2] + Ui_h[0] * Ui_h[2]).sum(-1)) * scale
                votes = torch.stack([c01 + c02, c01 + c12, c12 + c02])       # (3,B,T,H)
            gate = F.softmax(votes.float() * self.vote_temp, dim=0).to(re.dtype).unsqueeze(-1)

            # 3) Überlagerung (Interferenz) der gewichteten Wellen
            yr = (gate * Ur_h).sum(0).reshape(B, T, D)
            yi = (gate * Ui_h).sum(0).reshape(B, T, D)

            # 4) modReLU: Amplitude nichtlinear, Phase bleibt
            amp = torch.sqrt(yr * yr + yi * yi + 1e-4)
            s = F.relu(amp + self.mod_bias) / amp
            if self.selective:
                s = s * 2.0 * torch.sigmoid(gate_out)
            re = re + self.drop(yr * s)
            im = im + self.drop(yi * s)

        # 4b) Upgrade 3: Gedämpfte komplexe stehende Welle (lückenlos über den gesamten Text)
        if self.use_standing:
            sw = self.sw_proj(n_cat)
            decay_logit, omega, sqr, sqi = sw.chunk(4, dim=-1)
            lam = torch.sigmoid(decay_logit.float())
            om = omega.float() * 0.25
            ar, ai = lam * torch.cos(om), lam * torch.sin(om)
            one_m = 1.0 - lam
            br, bi = one_m * nr_s.float(), one_m * ni_s.float()
            if self.training:
                hr_sw, hi_sw = torch.utils.checkpoint.checkpoint(
                    complex_parallel_scan, ar, ai, br, bi, use_reentrant=False
                )
            else:
                hr_sw, hi_sw = complex_parallel_scan(ar, ai, br, bi)
            # Auslesen durch Multiplikation mit der Empfänger-Welle (sqr + i*sqi)
            out_r = (hr_sw * sqr.float() - hi_sw * sqi.float()).to(re.dtype) * self.sw_scale
            out_i = (hr_sw * sqi.float() + hi_sw * sqr.float()).to(re.dtype) * self.sw_scale
            re = re + self.drop(out_r)
            im = im + self.drop(out_i)

        # 5) Kanal-Mischung (SwiGLU oder GELU)
        mr, mi = self.mlp_norm(re, im)
        m_cat = torch.cat([mr, mi], dim=-1)
        if self.use_swiglu:
            h = self.fc2(F.silu(self.fc1_gate(m_cat)) * self.fc1_up(m_cat))
        else:
            h = self.fc2(F.gelu(self.fc1(m_cat)))
        hr, hi = h.chunk(2, dim=-1)
        return re + self.drop(hr), im + self.drop(hi)


class WavePyramidLM(nn.Module):
    def __init__(self, cfg: WaveConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, 2 * cfg.d_wave)
        dil = cfg.dilations or tuple(3 ** k for _ in range(cfg.n_pyramids) for k in range(cfg.levels))
        self.levels = nn.ModuleList(WavePyramidLevel(cfg, dilation=d) for d in dil)
        # Hybrid: wenige Attention-Schichten für exaktes Erinnern (arbeiten auf [re, im])
        from model_transformer import Block, GPTConfig
        self.attn = nn.ModuleDict({
            str(i): Block(GPTConfig(n_embd=2 * cfg.d_wave, n_head=cfg.attn_heads, rope=cfg.attn_rope)) for i in cfg.attn_after
        })
        self.final_norm = ComplexRMSNorm(cfg.d_wave)
        self.use_born = cfg.use_born_readout
        if self.use_born:
            self.born_temp = nn.Parameter(torch.tensor(1.5))
        self.head = nn.Linear(2 * cfg.d_wave, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight  # Gewichte teilen
        self.apply(self._init)
        for lvl in self.levels:
            nn.init.normal_(lvl.fc2.weight, std=0.02 / math.sqrt(2 * len(self.levels)))
            if getattr(lvl, "use_standing", False):
                with torch.no_grad():
                    # Dämpfungs-Logit breit verteilt (von kurz- bis langreichweitigem Gedächtnis)
                    lvl.sw_proj.bias[: cfg.d_wave].copy_(torch.linspace(0.5, 4.5, cfg.d_wave))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        re, im = self.emb(idx).chunk(2, dim=-1)
        for i, lvl in enumerate(self.levels):
            re, im = lvl(re, im)
            if str(i) in self.attn:
                re, im = self.attn[str(i)](torch.cat([re, im], dim=-1)).chunk(2, dim=-1)
        re, im = self.final_norm(re, im)
        if self.use_born:
            # Quantum 3: Bornsche Mess-Regel P(i) ~ |<phi_i | psi_t>|^2
            er, ei = self.emb.weight.chunk(2, dim=-1)  # (V, D)
            scale = 1.0 / math.sqrt(self.cfg.d_wave)
            if targets is not None:
                # Chunked über Zeit (1024 Tokens), damit kein (B, 8192, 32000)-Zwischentensor den VRAM sprengt
                loss_sum, count = 0.0, 0
                for s in range(0, re.shape[1], 1024):
                    rc, ic, tc = re[:, s:s + 1024], im[:, s:s + 1024], targets[:, s:s + 1024]
                    ov_r = (F.linear(rc, er) + F.linear(ic, ei)) * scale
                    ov_i = (F.linear(ic, er) - F.linear(rc, ei)) * scale
                    lc = self.born_temp * torch.log(ov_r.float() ** 2 + ov_i.float() ** 2 + 1e-4)
                    loss_sum = loss_sum + F.cross_entropy(lc.view(-1, lc.size(-1)), tc.view(-1), reduction="sum")
                    count += tc.numel()
                return None, loss_sum / count
            ov_r = (F.linear(re, er) + F.linear(im, ei)) * scale
            ov_i = (F.linear(im, er) - F.linear(re, ei)) * scale
            logits = self.born_temp * torch.log(ov_r.float() ** 2 + ov_i.float() ** 2 + 1e-4)
            return logits, None
        logits = self.head(torch.cat([re, im], dim=-1))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
