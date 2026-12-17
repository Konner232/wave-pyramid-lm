# WavePyramidLM – Complex-Valued Wave Interference & Triangle Majority Voting for Long Sequences

> 🇬🇧 **English** | 🇩🇪 **[Deutsche Version (README_DE.md)](README_DE.md)**

**Author:** Konrad Schaller  
**Hardware:** Single Consumer GPU (NVIDIA GeForce RTX 4070, 12 GB VRAM)  
**Framework:** PyTorch 2.7 (`bf16` + `torch.compile`) + Custom **Fused Triton GPU Kernel** (`wave_triton.py`)  

![Scaling Crossover and 16k Duel](docs/figures/fig1_scaling_crossover.png)

---

## Development Journey at a Glance

This repository intentionally preserves the **entire iterative research process** — including failed ideas and honest null results:
1. **Stage 1 – Pure Wave Pyramid (`512 → 8k`):** Verified true $O(T)$ throughput scaling; loses at short context (`512–4k`), overtakes Transformers in throughput at `~8k`.
2. **Stage 2 – Hybrid + RoPE (`8k → 16k`):** Adding 2 sparse RoPE attention layers (75% fewer than the baseline) achieves the **first wall-clock quality crossover at 16,384 tokens** (`val_loss 3.246` vs. `3.289`, `+48%` faster).
3. **Stage 3 – 9-Variant Ablation Study (Classical & Quantum-Inspired):** Tested SwiGLU, QKV resonance, parallel complex scan, unitary 3×3 Householder gates, Born-rule readout, and **MERA Entanglers** individually; eliminated slow/weak ideas and identified **MERA + SwiGLU** as the clear #1 (`−0.188` loss in 1h).
4. **Stage 4 – Custom Fused Triton GPU Kernel (`wave_triton.py`):** Fused the entire triangle wave step into a single SRAM/register kernel (verified to `~1e-6` float32 precision), cutting VRAM (`−1.4` to `−2.4 GB`) and boosting 16k throughput to **+58% to +69%** over the modern RoPE Transformer.
5. **Stage 5 – 16k Breakthrough (`hybrid_mera_triton` at 16,384 tokens, 4.0 h):** **`val_loss 3.169` (Perplexity `23.8`) vs. Modern RoPE Transformer `3.289` (`26.8`)** — a decisive **`−0.120` loss (`−3.0` PPL)** win at **+58% higher throughput** on a single RTX 4070.
6. **Stage 6 – Head-to-Head vs. SOTA Linear-Time Hybrid (`Gated DeltaNet` [FLA]):** Tested against a matched 84.2M-param **Gated DeltaNet Hybrid** (Yang et al., ICLR 2025 / Qwen3-Next architecture, official `flash-linear-attention` Triton kernel, identical 9+2 hybrid layout & 4.0 h budget). Result: **`hybrid_mera_triton` wins both speed and wall-clock quality** — **`3.169` vs. `3.191`** (`PPL 23.8` vs. `24.3`) at **+60% higher throughput** (`39.7k` vs. `24.8k tok/s`)!
7. **Stage 7 – Experimental 4B Layer-Grafting PoC (`graft/`):** Verified drop-in compatibility by replacing **27/36 attention layers** in `Qwen3-4B` (Apache 2.0, `−75%` KV-cache) with `WaveAttentionAdapter` (`wave_triton.py`) on a single 12 GB RTX 4070 (`< 8.0 GB` VRAM). Reached avg. layer cosine similarity `0.9034` in 65 min and prose `KL = 0.172` (`PPL 3.43–4.94`) after ~25M tokens, generating runnable Python and German text. *Honest limitation:* Full 4B production chat fidelity requires multi-billion-token budgets (cf. MambaInLlama), so only the reproducible grafting code is published here, not an undertrained 4B chat checkpoint.

---

## 1. Core Idea & Motivation

Compute and memory scaling on long sequences remain major bottlenecks in modern AI: standard Transformer self-attention scales quadratically ($O(T^2)$) with sequence length.

**WavePyramidLM** explores a physically inspired, **linear-time ($O(T)$)** alternative:

1. **Complex-Valued Wave Representation:** Every token (or timestep) is represented as a complex wave with real and imaginary components (**amplitude + phase**).
2. **Hierarchical 3-Way Pyramid:** At level $k$, each position causally combines exactly three waves — $t$, $t - 3^k$, and $t - 2 \cdot 3^k$. Across 9 levels, the pyramid apex spans **19,683 steps** (2,187 at 7 levels) while keeping compute strictly linear in $T$.
3. **Phase Rotation & Triangle Majority Voting:** Each of the three waves undergoes learned (static + content-modulated) complex phase rotation. Pairwise phase coherence $\text{Re}\langle a, \bar{b} \rangle$ lets the three triangle vertices vote: two coherent waves reinforce each other and suppress the outlier.
4. **Wave Interference & `modReLU`:** Weighted complex waves superpose (constructive vs. destructive interference). A `modReLU` nonlinearity acts strictly on amplitude while preserving phase.
5. **Hybrid Architecture (`Hybrid + RoPE`):** 9 linear wave levels handle long-range structure; 2 sparse RoPE attention layers (after levels 4 and 8) provide sharp direct recall — using **75% fewer attention layers** than a standard Transformer.

---

## 2. Main Result: Verified Scaling Crossover at 16,384 Tokens

All language models were evaluated under **strictly fair conditions**:
- **Matched parameter count:** ~81–85M parameters
- **Identical data:** 101,270 long German Wikipedia articles (`>12,000` chars, full unbroken documents, avg. 5,473 tokens/doc, 548.7M train tokens, 5.58M unseen validation tokens, 32k Byte-Level BPE)
- **Identical wall-clock compute budget** on the same RTX 4070 (excluding `torch.compile` warmup)
- **Automated causality check before training:** max output deviation when perturbing future tokens = `0.0`

### A) Throughput Scaling Across Sequence Length (16,384 tokens/step)

| Sequence Length | WavePyramidLM (tok/s) | Transformer (tok/s) | Speedup (Wave ÷ Transformer) |
|---:|---:|---:|---:|
| 512 | 36,005 | 75,749 | 0.48× |
| 1,024 | 36,304 | 62,108 | 0.58× |
| 2,048 | 34,322 | 63,700 | 0.54× |
| 4,096 | 31,580 | 50,397 | 0.63× |
| **8,192** | **44,099** | 39,345 | **1.12× faster** |
| **16,384** | **42,207** | 26,067 | **1.62× faster** |

### B) Language Modeling Quality at 8,192 vs. 16,384 Tokens (Equal Wall-Clock Budget)

| Seq. Length | Budget | Model | Params | Speed (tok/s) | Tokens Seen | `val_loss` ↓ | Perplexity ↓ |
|---:|---:|---|---:|---:|---:|---:|---:|
| 8,192 | 3.9 h | **Modern Transformer (RoPE)** | 81.3M | 36,133 | 507.5M | **3.100** | **22.2** |
| 8,192 | 3.9 h | **Hybrid + MERA Entangler** *(Best 8k Hybrid)* | 84.0M | **41,280** *(+14%)* | **579.6M** | **3.179** | **24.0** |
| 8,192 | 3.9 h | Hybrid + RoPE | 83.9M | 42,176 *(+17%)* | 592.4M | 3.213 | 24.9 |
| 8,192 | 3.9 h | Hybrid (no RoPE) | 83.9M | 43,642 | 613.0M | 3.312 | 27.4 |
| 8,192 | 3.9 h | Pure WavePyramidLM | 84.8M | **45,393** *(+26%)* | 637.6M | 3.693 | 40.1 |
| 8,192 | 3.9 h | Simple Transformer (learned pos.) | 87.6M | 37,293 | 523.8M | 4.133 | 62.4 |
| **16,384** | **4.0 h** | **Hybrid + MERA + SwiGLU + Triton** 🥇 | 83.9M | **39,654** *(+58% vs. TF / +60% vs. GDN)* | **571.4M** | **3.169** | **23.8** |
| **16,384** | **4.0 h** | **Gated DeltaNet Hybrid (`fla` Triton)** 🥈 | 84.2M | 24,843 *(−1% vs. TF)* | 358.1M | **3.191** | **24.3** |
| **16,384** | **4.0 h** | **Hybrid + Triton** 🥉 | 83.9M | **42,320** *(+69% vs. TF / +70% vs. GDN)* | **609.8M** | **3.235** | **25.4** |
| **16,384** | **4.0 h** | Hybrid + RoPE *(PyTorch)* | 83.9M | 37,240 *(+48%)* | 536.7M | 3.246 | 25.7 |
| **16,384** | **4.0 h** | Hybrid + SwiGLU *(PyTorch)* | 83.9M | 35,558 *(+42%)* | 512.5M | 3.262 | 26.1 |
| **16,384** | **4.0 h** | Hybrid + MERA *(PyTorch)* | 84.0M | 35,140 *(+40%)* | 506.4M | 3.271 | 26.3 |
| **16,384** | **4.0 h** | Modern Transformer (RoPE + FlashAttn) | 81.3M | 25,093 | 361.7M | 3.289 | 26.8 |
| **16,384** | **4.0 h** | Hybrid v2 (QKV + SwiGLU) | 83.9M | 22,673 *(VRAM spill)* | 326.8M | 3.417 | 30.5 |

**Key Takeaway (Honest Analysis):** At **16,384 tokens**, **`hybrid_mera_triton` beats BOTH the Modern RoPE Transformer (`3.169` vs. `3.289`, +58% speed) AND a matched SOTA Gated DeltaNet Hybrid (`3.169` vs. `3.191`, +60% speed)** under equal wall-clock compute. *Nuance:* Per token seen, Gated DeltaNet is extraordinarily sample-efficient (reaching `3.191` in only `358.1M` tokens), whereas WavePyramidLM eliminates the $H \times d_h \times d_h$ recurrent state matrix entirely — running **+60% faster** (`39.7k` vs. `24.8k tok/s`) and achieving both lower overall loss (`3.169`) and lower deep-context loss at positions 10k–12k (`3.079` vs. `3.145`).

---

## 3. Systematic Ablation Study (9 Variants, 1.0 h at 8,192 Tokens)

To isolate which classical and quantum-inspired additions genuinely help and which hurt, all variants were tested individually at matched parameter count (~83.9–84.0M) and equal 1-hour compute budget:

![1h Ablation Study](docs/figures/fig2_ablation_study.png)

| Variant (1.0 h, 8,192 tokens) | Params | Speed (tok/s) | `val_loss` ↓ | Δ vs. Baseline | Verdict |
|---|---:|---:|---:|---:|---|
| **MERA + SwiGLU (`hybrid_mera_swiglu`)** 🥇 | 83.9M | 39,639 | **3.635** | **−0.188** | **Overall #1!** Combines both winners cleanly; powers `hybrid_mera_triton` (`3.169` at 16k) |
| **MERA Entangler only (`hybrid_mera`)** 🥈 | 84.0M | 40,168 | **3.647** | **−0.176** | Causal unitary 2-site entanglement across triangle seams; best 8k hybrid (`3.179`) |
| **SwiGLU only (`hybrid_swiglu`)** 🥉 | 83.9M | 43,314 | **3.710** | **−0.113** | Strong gain with zero extra VRAM/params |
| QKV Resonance only (`hybrid_qkv`) | 83.9M | **45,171** | 3.782 | −0.041 | Fast at 8k, but shrinks MLP budget & causes VRAM spill at 16k |
| Combined QKV + SwiGLU (`hybrid_v2`) | 83.9M | 43,951 | 3.784 | −0.039 | Loses to SwiGLU alone & slows sharply at 16k |
| Baseline (`hybrid_rope`) | 83.9M | 43,607 | 3.823 | ±0.000 | Clean starting baseline (`3.246` at 16k; `3.235` with Triton) |
| Unitary 3×3 Householder Gate (`hybrid_unitary`) | 84.0M | 37,666 | 3.826 | +0.003 | Discarded — no quality gain, −14% slower |
| Standing Wave Scan (`hybrid_standing`) | 84.0M | 27,213 *(−38%)* | 3.925 | +0.102 | Discarded — parallel scan too slow without a custom CUDA kernel |
| Born Rule Readout (`hybrid_born`) | 83.9M | 30,868 | 4.444 | +0.621 | Discarded — squaring modulus loses phase sign information |

**Lesson Learned:** Simplicity and memory efficiency beat added complexity. The original triangle majority voting without extra QKV projection matrices remained the fastest and strongest design at 16k context.

---

## 4. Cross-Domain Benchmarks (Raw Audio & Financial Time Series)

To evaluate generalization beyond text, two additional domains were tested under strictly leak-free protocols:

![Cross-Domain Audio Benchmark](docs/figures/fig3_cross_domain.png)

### A) Raw Audio – Google Speech Commands v0.02 (10 Classes, Speaker-Disjoint)
- **16,000 raw samples/clip (1 second of raw 16 kHz waveform, 15 min/model):**
  - **Throughput:** Pure WavePyramidLM **16.9 clips/s (2.41× faster)**, Hybrid + RoPE **10.9 clips/s (1.56× faster)** vs. Modern RoPE Transformer **7.0 clips/s**.
  - *Honest finding:* Without a local frame stem, all 3 models stayed at ~10% accuracy (chance) in 15 min because raw zero-mean oscillations cancel out under global mean pooling across 16,000 raw amplitudes.
- **1,999 raw-wave frames/clip (shared 1-ms `unfold + Linear` stem, no spectrogram, 5 min/model, 4,074 unseen test clips):**
  - Modern RoPE Transformer: **79.19%** test accuracy (294.1 clips/s)
  - Hybrid + RoPE: **72.02%** test accuracy (189.9 clips/s)
  - Pure WavePyramidLM: **64.09%** test accuracy (178.8 clips/s)
  - *Confirms the exact same scaling law:* On shorter sequences (≤ 2k–4k), Transformers win; on very long sequences (≥ 8k–16k), the wave architecture takes over.

### B) Financial Time Series – Crypto Minute Bars (BTC/ETH, 8,192-Minute Context)
- **Setup:** 4.1M 1-minute bars per asset (Binance Spot). Strict chronological split: train 2019–2024, validation 2025, untouched test Jan–Oct 2026 + 60-min embargo + train-only normalization + automated causality check (`leak = 0.0`).
- **Result (honest null result):** All neural models (`wave`, `hybrid`, `transformer_rope`, ~6.6M params) as well as ridge regression and mean-reversion baselines achieve ~`0.01–0.03` test IC (~50% hit rate) and lose money after 0.1% transaction fees. Minute-level crypto returns do not contain exploitable long-range alpha for any tested architecture.

---

## 5. Reproduction

### Requirements
- Python 3.11+, PyTorch 2.x with CUDA (tested on RTX 4070, 12 GB VRAM)
- `pip install torch tokenizers pyarrow pandas numpy matplotlib`

### Quick Start
```powershell
# 1. Download & tokenize long German Wikipedia articles
python download_dewiki.py --shards 20 --min_chars 12000 --out raw_long
python prepare_data.py --raw raw_long --out long

# 2. Measure throughput scaling crossover (512 -> 16,384 tokens)
python bench_langtext.py

# 3. Run the fair 16,384-token comparison (4.0 h each)
python train.py --model hybrid_rope      --long --long_len 16384 --data long --hours 4.0
python train.py --model transformer_rope --long --long_len 16384 --data long --hours 4.0
python compare.py
```

---

## 6. Honest Limitations & Future Work

1. **Scale:** All language runs are ~84M parameters trained for 4 hours on a single GPU. They produce grammatical German prose, not instruction-tuned chat assistants.
2. **Compute-matched vs. token-matched:** At 16,384 tokens, `Hybrid + RoPE` wins clearly **per GPU-hour** (+48% faster, lower `val_loss`). At equal token count (ignoring wall-clock time), the pure RoPE Transformer still retains a small edge.
3. **VRAM:** In pure PyTorch, the wave level currently uses slightly more VRAM than FlashAttention (`10.55 GB` vs. `8.44 GB` at 16k). A fused Triton/CUDA kernel for the triangle interference step would significantly improve both VRAM and throughput.
4. **Next steps:** Scaling to 32k–64k context, writing a custom Triton kernel for the wave step, and testing the lightweight hybrid as a low-energy long-context data filter (perplexity pruning).

---

## License

Released under the [Non-Commercial Research & Evaluation License](LICENSE) — **Copyright © 2026 Konrad Schaller**.  
Personal, academic, and scientific research/evaluation use is freely permitted with attribution. **Commercial use requires written permission and a separate commercial license from Konrad Schaller.**
