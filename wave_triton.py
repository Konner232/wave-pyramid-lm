# -*- coding: utf-8 -*-
"""
Fused Triton GPU-Kernel für die Wellen-Pyramide (WavePyramidLM)
===============================================================
Verschmilzt die gesamte Dreiecks-Wellen-Interferenz einer Stufe in EINEN GPU-Kernel
(direkt im schnellen Chip-SRAM / Registern statt ~15 VRAM-Hin-und-Her-Kopien):
  1. Kausales Lesen von t, t-d, t-2d ohne shift_right-Kopien
  2. Statische + dynamische komplexe Phasendrehung (cos/sin)
  3. Dreiecks-Mehrheitsentscheid über paarweise Phasen-Kohärenz pro Kopf
  4. Komplexe Wellen-Interferenz (Überlagerung)
  5. modReLU + Ausgangs-Gating

Backward berechnet Zwischenwerte wie FlashAttention direkt in Registern neu ->
drastisch weniger VRAM (ermöglicht 32.768 Wortteile auf einer 12-GB-RTX-4070!).
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _wave_tri_fwd_kernel(
    NR_ptr, NI_ptr, TH_ptr, GO_ptr,
    WR_ptr, WI_ptr, VT_ptr, MB_ptr,
    OR_ptr, OI_ptr,
    B, T, D, H, DH, DILATION, INV_SQRT_DH,
    BLOCK_DH: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    h = tl.program_id(1)
    b = pid_bt // T
    t = pid_bt % T

    offs = tl.arange(0, BLOCK_DH)
    mask = offs < DH
    d_idx = h * DH + offs

    base_bt = (b * T + t) * D + d_idx
    base_b = b * T * D

    # 1) Kausale 3 Wellen direkt aus VRAM in Register laden (kein shift_right-Tensor!)
    s0r = tl.load(NR_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)
    s0i = tl.load(NI_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)

    m1 = mask & (t >= DILATION)
    idx1 = base_b + (t - DILATION) * D + d_idx
    s1r = tl.load(NR_ptr + idx1, mask=m1, other=0.0).to(tl.float32)
    s1i = tl.load(NI_ptr + idx1, mask=m1, other=0.0).to(tl.float32)

    m2 = mask & (t >= 2 * DILATION)
    idx2 = base_b + (t - 2 * DILATION) * D + d_idx
    s2r = tl.load(NR_ptr + idx2, mask=m2, other=0.0).to(tl.float32)
    s2i = tl.load(NI_ptr + idx2, mask=m2, other=0.0).to(tl.float32)

    # 2) Statische * dynamische komplexe Phasendrehung in Registern
    th_base = (b * T + t) * (3 * D)
    th0 = tl.load(TH_ptr + th_base + d_idx, mask=mask, other=0.0).to(tl.float32)
    th1 = tl.load(TH_ptr + th_base + D + d_idx, mask=mask, other=0.0).to(tl.float32)
    th2 = tl.load(TH_ptr + th_base + 2 * D + d_idx, mask=mask, other=0.0).to(tl.float32)

    w0r = tl.load(WR_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)
    w0i = tl.load(WI_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)
    w1r = tl.load(WR_ptr + D + d_idx, mask=mask, other=0.0).to(tl.float32)
    w1i = tl.load(WI_ptr + D + d_idx, mask=mask, other=0.0).to(tl.float32)
    w2r = tl.load(WR_ptr + 2 * D + d_idx, mask=mask, other=0.0).to(tl.float32)
    w2i = tl.load(WI_ptr + 2 * D + d_idx, mask=mask, other=0.0).to(tl.float32)

    c0, sn0 = tl.cos(th0), tl.sin(th0)
    c1, sn1 = tl.cos(th1), tl.sin(th1)
    c2, sn2 = tl.cos(th2), tl.sin(th2)

    tw0r, tw0i = w0r * c0 - w0i * sn0, w0r * sn0 + w0i * c0
    tw1r, tw1i = w1r * c1 - w1i * sn1, w1r * sn1 + w1i * c1
    tw2r, tw2i = w2r * c2 - w2i * sn2, w2r * sn2 + w2i * c2

    u0r, u0i = s0r * tw0r - s0i * tw0i, s0r * tw0i + s0i * tw0r
    u1r, u1i = s1r * tw1r - s1i * tw1i, s1r * tw1i + s1i * tw1r
    u2r, u2i = s2r * tw2r - s2i * tw2i, s2r * tw2i + s2i * tw2r

    # 3) Dreiecks-Mehrheitsentscheid über Phasen-Kohärenz
    c01 = tl.sum(u0r * u1r + u0i * u1i, axis=0) * INV_SQRT_DH
    c12 = tl.sum(u1r * u2r + u1i * u2i, axis=0) * INV_SQRT_DH
    c02 = tl.sum(u0r * u2r + u0i * u2i, axis=0) * INV_SQRT_DH

    vt = tl.load(VT_ptr + h).to(tl.float32)
    v0 = (c01 + c02) * vt
    v1 = (c01 + c12) * vt
    v2 = (c12 + c02) * vt
    vmax = tl.maximum(tl.maximum(v0, v1), v2)
    e0, e1, e2 = tl.exp(v0 - vmax), tl.exp(v1 - vmax), tl.exp(v2 - vmax)
    esum = e0 + e1 + e2
    g0, g1, g2 = e0 / esum, e1 / esum, e2 / esum

    # 4) Überlagerung (Interferenz)
    yr = g0 * u0r + g1 * u1r + g2 * u2r
    yi = g0 * u0i + g1 * u1i + g2 * u2i

    # 5) modReLU + Ausgangs-Gating
    amp = tl.sqrt(yr * yr + yi * yi + 1e-4)
    mb = tl.load(MB_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(GO_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)
    sig_go = tl.sigmoid(go)
    act = tl.maximum(amp + mb, 0.0)
    scale = (act / amp) * (2.0 * sig_go)

    tl.store(OR_ptr + base_bt, yr * scale, mask=mask)
    tl.store(OI_ptr + base_bt, yi * scale, mask=mask)


@triton.jit
def _wave_tri_bwd_kernel(
    NR_ptr, NI_ptr, TH_ptr, GO_ptr,
    WR_ptr, WI_ptr, VT_ptr, MB_ptr,
    DOR_ptr, DOI_ptr,
    DS0R_ptr, DS0I_ptr, DS1R_ptr, DS1I_ptr, DS2R_ptr, DS2I_ptr,
    DTH_ptr, DGO_ptr,
    DWR_ptr, DWI_ptr, DVT_ptr, DMB_ptr,
    B, T, D, H, DH, DILATION, INV_SQRT_DH,
    BLOCK_DH: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    h = tl.program_id(1)
    b = pid_bt // T
    t = pid_bt % T

    offs = tl.arange(0, BLOCK_DH)
    mask = offs < DH
    d_idx = h * DH + offs

    base_bt = (b * T + t) * D + d_idx
    base_b = b * T * D

    # Recompute Forward in Registern (wie FlashAttention -> 0 gespeicherte Zwischentensoren!)
    s0r = tl.load(NR_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)
    s0i = tl.load(NI_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)

    m1 = mask & (t >= DILATION)
    idx1 = base_b + (t - DILATION) * D + d_idx
    s1r = tl.load(NR_ptr + idx1, mask=m1, other=0.0).to(tl.float32)
    s1i = tl.load(NI_ptr + idx1, mask=m1, other=0.0).to(tl.float32)

    m2 = mask & (t >= 2 * DILATION)
    idx2 = base_b + (t - 2 * DILATION) * D + d_idx
    s2r = tl.load(NR_ptr + idx2, mask=m2, other=0.0).to(tl.float32)
    s2i = tl.load(NI_ptr + idx2, mask=m2, other=0.0).to(tl.float32)

    th_base = (b * T + t) * (3 * D)
    th0 = tl.load(TH_ptr + th_base + d_idx, mask=mask, other=0.0).to(tl.float32)
    th1 = tl.load(TH_ptr + th_base + D + d_idx, mask=mask, other=0.0).to(tl.float32)
    th2 = tl.load(TH_ptr + th_base + 2 * D + d_idx, mask=mask, other=0.0).to(tl.float32)

    w0r = tl.load(WR_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)
    w0i = tl.load(WI_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)
    w1r = tl.load(WR_ptr + D + d_idx, mask=mask, other=0.0).to(tl.float32)
    w1i = tl.load(WI_ptr + D + d_idx, mask=mask, other=0.0).to(tl.float32)
    w2r = tl.load(WR_ptr + 2 * D + d_idx, mask=mask, other=0.0).to(tl.float32)
    w2i = tl.load(WI_ptr + 2 * D + d_idx, mask=mask, other=0.0).to(tl.float32)

    c0, sn0 = tl.cos(th0), tl.sin(th0)
    c1, sn1 = tl.cos(th1), tl.sin(th1)
    c2, sn2 = tl.cos(th2), tl.sin(th2)

    tw0r, tw0i = w0r * c0 - w0i * sn0, w0r * sn0 + w0i * c0
    tw1r, tw1i = w1r * c1 - w1i * sn1, w1r * sn1 + w1i * c1
    tw2r, tw2i = w2r * c2 - w2i * sn2, w2r * sn2 + w2i * c2

    u0r, u0i = s0r * tw0r - s0i * tw0i, s0r * tw0i + s0i * tw0r
    u1r, u1i = s1r * tw1r - s1i * tw1i, s1r * tw1i + s1i * tw1r
    u2r, u2i = s2r * tw2r - s2i * tw2i, s2r * tw2i + s2i * tw2r

    c01 = tl.sum(u0r * u1r + u0i * u1i, axis=0) * INV_SQRT_DH
    c12 = tl.sum(u1r * u2r + u1i * u2i, axis=0) * INV_SQRT_DH
    c02 = tl.sum(u0r * u2r + u0i * u2i, axis=0) * INV_SQRT_DH

    vt = tl.load(VT_ptr + h).to(tl.float32)
    v0_raw, v1_raw, v2_raw = c01 + c02, c01 + c12, c12 + c02
    v0, v1, v2 = v0_raw * vt, v1_raw * vt, v2_raw * vt
    vmax = tl.maximum(tl.maximum(v0, v1), v2)
    e0, e1, e2 = tl.exp(v0 - vmax), tl.exp(v1 - vmax), tl.exp(v2 - vmax)
    esum = e0 + e1 + e2
    g0, g1, g2 = e0 / esum, e1 / esum, e2 / esum

    yr = g0 * u0r + g1 * u1r + g2 * u2r
    yi = g0 * u0i + g1 * u1i + g2 * u2i

    amp = tl.sqrt(yr * yr + yi * yi + 1e-4)
    mb = tl.load(MB_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(GO_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)
    sig_go = tl.sigmoid(go)
    pos_mask = (amp + mb) > 0.0
    act = tl.where(pos_mask, amp + mb, 0.0)
    mod_s = act / amp
    g_out = 2.0 * sig_go
    scale = mod_s * g_out

    # Backward durch modReLU + Ausgangs-Gating
    dor = tl.load(DOR_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)
    doi = tl.load(DOI_ptr + base_bt, mask=mask, other=0.0).to(tl.float32)
    dot_dy = dor * yr + doi * yi

    # d_go & d_mb
    d_gout = dot_dy * mod_s
    d_go = d_gout * g_out * (1.0 - sig_go)
    tl.store(DGO_ptr + base_bt, d_go, mask=mask)

    d_mods = dot_dy * g_out
    d_mb = tl.where(pos_mask, d_mods / amp, 0.0)
    tl.atomic_add(DMB_ptr + d_idx, d_mb, mask=mask)

    # d_yr, d_yi: d(mod_s)/d(amp) = (1*amp - (amp+mb))/amp^2 = -mb / amp^2 (wenn pos_mask)
    d_amp = tl.where(pos_mask, d_mods * (-mb / (amp * amp)), 0.0)
    d_amp_over_amp = d_amp / amp
    dyr = dor * scale + d_amp_over_amp * yr
    dyi = doi * scale + d_amp_over_amp * yi

    # Backward durch Überlagerung y = g0*u0 + g1*u1 + g2*u2
    dg0 = tl.sum(dyr * u0r + dyi * u0i, axis=0)
    dg1 = tl.sum(dyr * u1r + dyi * u1i, axis=0)
    dg2 = tl.sum(dyr * u2r + dyi * u2i, axis=0)

    # Softmax-Backward -> dv0, dv1, dv2
    gdg = g0 * dg0 + g1 * dg1 + g2 * dg2
    dv0 = g0 * (dg0 - gdg)
    dv1 = g1 * (dg1 - gdg)
    dv2 = g2 * (dg2 - gdg)

    dvt = dv0 * v0_raw + dv1 * v1_raw + dv2 * v2_raw
    tl.atomic_add(DVT_ptr + h, dvt)

    # v0_raw = c01 + c02, v1_raw = c01 + c12, v2_raw = c12 + c02
    dc01 = (dv0 + dv1) * vt * INV_SQRT_DH
    dc12 = (dv1 + dv2) * vt * INV_SQRT_DH
    dc02 = (dv0 + dv2) * vt * INV_SQRT_DH

    du0r = g0 * dyr + dc01 * u1r + dc02 * u2r
    du0i = g0 * dyi + dc01 * u1i + dc02 * u2i
    du1r = g1 * dyr + dc01 * u0r + dc12 * u2r
    du1i = g1 * dyi + dc01 * u0i + dc12 * u2i
    du2r = g2 * dyr + dc12 * u1r + dc02 * u0r
    du2i = g2 * dyi + dc12 * u1i + dc02 * u0i

    # Backward durch u = s * tw -> ds = conj(tw) * du, dtw = conj(s) * du
    ds0r = du0r * tw0r + du0i * tw0i
    ds0i = du0i * tw0r - du0r * tw0i
    ds1r = du1r * tw1r + du1i * tw1i
    ds1i = du1i * tw1r - du1r * tw1i
    ds2r = du2r * tw2r + du2i * tw2i
    ds2i = du2i * tw2r - du2r * tw2i

    tl.store(DS0R_ptr + base_bt, ds0r, mask=mask)
    tl.store(DS0I_ptr + base_bt, ds0i, mask=mask)
    tl.store(DS1R_ptr + base_bt, ds1r, mask=mask)
    tl.store(DS1I_ptr + base_bt, ds1i, mask=mask)
    tl.store(DS2R_ptr + base_bt, ds2r, mask=mask)
    tl.store(DS2I_ptr + base_bt, ds2i, mask=mask)

    dtw0r, dtw0i = du0r * s0r + du0i * s0i, du0i * s0r - du0r * s0i
    dtw1r, dtw1i = du1r * s1r + du1i * s1i, du1i * s1r - du1r * s1i
    dtw2r, dtw2i = du2r * s2r + du2i * s2i, du2i * s2r - du2r * s2i

    # Backward durch tw = w * e^{i*th}
    # d(tw)/d(th) = i * tw = (-twi, twr) -> d_th = -dtwr * twi + dtwi * twr
    dth0 = -dtw0r * tw0i + dtw0i * tw0r
    dth1 = -dtw1r * tw1i + dtw1i * tw1r
    dth2 = -dtw2r * tw2i + dtw2i * tw2r
    tl.store(DTH_ptr + th_base + d_idx, dth0, mask=mask)
    tl.store(DTH_ptr + th_base + D + d_idx, dth1, mask=mask)
    tl.store(DTH_ptr + th_base + 2 * D + d_idx, dth2, mask=mask)

    # d_w = conj(e^{i*th}) * dtw
    dw0r, dw0i = dtw0r * c0 + dtw0i * sn0, dtw0i * c0 - dtw0r * sn0
    dw1r, dw1i = dtw1r * c1 + dtw1i * sn1, dtw1i * c1 - dtw1r * sn1
    dw2r, dw2i = dtw2r * c2 + dtw2i * sn2, dtw2i * c2 - dtw2r * sn2
    tl.atomic_add(DWR_ptr + d_idx, dw0r, mask=mask)
    tl.atomic_add(DWI_ptr + d_idx, dw0i, mask=mask)
    tl.atomic_add(DWR_ptr + D + d_idx, dw1r, mask=mask)
    tl.atomic_add(DWI_ptr + D + d_idx, dw1i, mask=mask)
    tl.atomic_add(DWR_ptr + 2 * D + d_idx, dw2r, mask=mask)
    tl.atomic_add(DWI_ptr + 2 * D + d_idx, dw2i, mask=mask)


class _FusedWaveTriangleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nr_s, ni_s, theta, gate_out, w_re, w_im, vote_temp, mod_bias, dilation, n_heads):
        nr_s = nr_s.contiguous()
        ni_s = ni_s.contiguous()
        theta = theta.contiguous()
        gate_out = gate_out.contiguous()
        B, T, D = nr_s.shape
        DH = D // n_heads
        BLOCK_DH = triton.next_power_of_2(DH)

        out_r = torch.empty_like(nr_s)
        out_i = torch.empty_like(ni_s)
        grid = (B * T, n_heads)
        _wave_tri_fwd_kernel[grid](
            nr_s, ni_s, theta, gate_out,
            w_re.contiguous(), w_im.contiguous(), vote_temp.contiguous(), mod_bias.contiguous(),
            out_r, out_i,
            B, T, D, n_heads, DH, dilation, 1.0 / math.sqrt(DH),
            BLOCK_DH=BLOCK_DH,
        )
        ctx.save_for_backward(nr_s, ni_s, theta, gate_out, w_re, w_im, vote_temp, mod_bias)
        ctx.meta = (dilation, n_heads, BLOCK_DH)
        return out_r, out_i

    @staticmethod
    def backward(ctx, dor, doi):
        nr_s, ni_s, theta, gate_out, w_re, w_im, vote_temp, mod_bias = ctx.saved_tensors
        dilation, n_heads, BLOCK_DH = ctx.meta
        B, T, D = nr_s.shape
        DH = D // n_heads

        dor, doi = dor.contiguous(), doi.contiguous()
        ds0r = torch.empty_like(nr_s); ds0i = torch.empty_like(ni_s)
        ds1r = torch.empty_like(nr_s); ds1i = torch.empty_like(ni_s)
        ds2r = torch.empty_like(nr_s); ds2i = torch.empty_like(ni_s)
        dth = torch.empty_like(theta)
        dgo = torch.empty_like(gate_out)

        dwr = torch.zeros_like(w_re, dtype=torch.float32)
        dwi = torch.zeros_like(w_im, dtype=torch.float32)
        dvt = torch.zeros_like(vote_temp, dtype=torch.float32)
        dmb = torch.zeros_like(mod_bias, dtype=torch.float32)

        grid = (B * T, n_heads)
        _wave_tri_bwd_kernel[grid](
            nr_s, ni_s, theta, gate_out,
            w_re.contiguous(), w_im.contiguous(), vote_temp.contiguous(), mod_bias.contiguous(),
            dor, doi,
            ds0r, ds0i, ds1r, ds1i, ds2r, ds2i,
            dth, dgo,
            dwr, dwi, dvt, dmb,
            B, T, D, n_heads, DH, dilation, 1.0 / math.sqrt(DH),
            BLOCK_DH=BLOCK_DH,
        )

        # Deterministischer Shift-Add für d_nr_s / d_ni_s (kein atomic_add auf B*T*D!)
        dnr = ds0r
        dni = ds0i
        if dilation < T:
            dnr[:, :-dilation] = dnr[:, :-dilation] + ds1r[:, dilation:]
            dni[:, :-dilation] = dni[:, :-dilation] + ds1i[:, dilation:]
        if 2 * dilation < T:
            dnr[:, :-2 * dilation] = dnr[:, :-2 * dilation] + ds2r[:, 2 * dilation:]
            dni[:, :-2 * dilation] = dni[:, :-2 * dilation] + ds2i[:, 2 * dilation:]

        return (
            dnr, dni, dth, dgo,
            dwr.to(w_re.dtype), dwi.to(w_im.dtype), dvt.to(vote_temp.dtype), dmb.to(mod_bias.dtype),
            None, None,
        )


def fused_wave_triangle(nr_s, ni_s, theta, gate_out, w_re, w_im, vote_temp, mod_bias, dilation, n_heads):
    return _FusedWaveTriangleFn.apply(nr_s, ni_s, theta, gate_out, w_re, w_im, vote_temp, mod_bias, dilation, n_heads)
