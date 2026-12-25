# -*- coding: utf-8 -*-
"""
1-Klick HuggingFace Hub Uploader für WavePyramidLM (`Konner232/WavePyramidLM`)
==============================================================================
Lädt die neue Architektur (`model_wave.py`, `wave_triton.py`, Model-Card `README.md`,
Ergebnis-Grafiken & den besten 16k-Checkpoint `hybrid_mera_triton` falls vorhanden)
sauber auf HuggingFace Hub hoch!

Einmalige Vorbereitung (in PowerShell):
  1. Kostenlosen Account auf https://huggingface.co anlegen & Write-Token unter
     https://huggingface.co/settings/tokens erstellen
  2. Einmalig anmelden:
     C:\Users\Konrad\AppData\Local\Programs\Python\Python311\python.exe -m huggingface_hub.commands.huggingface_cli login
  3. Dieses Skript starten:
     C:\Users\Konrad\AppData\Local\Programs\Python\Python311\python.exe upload_to_huggingface.py
"""
import os
from huggingface_hub import HfApi

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ID = "Konner232/WavePyramidLM"

MODEL_CARD = """---
language:
- de
- en
license: other
license_name: non-commercial-research-evaluation
license_link: LICENSE
tags:
- wave-pyramid
- linear-attention
- long-context
- triton
- mera
- complex-valued-neural-networks
- pytorch
library_name: pytorch
---

# WavePyramidLM (84M Research Prototype + Custom Fused Triton GPU Kernel)

**Author:** Konrad Schaller  
**GitHub Repository:** https://github.com/Konner232/wave-pyramid-lm  
**Companion MoE Compression Repo:** https://github.com/Konner232/grid3x3-moe-codec

## Architecture Overview
**WavePyramidLM** is a linear-time $O(T)$ complex-valued sequence architecture combining:
1. **Complex Wave Representation (Amplitude + Phase)** with `modReLU`
2. **Causal 3-Way Pyramid ($t, t-3^k, t-2\\cdot 3^k$)** spanning 19,683 tokens in 9 levels
3. **Pairwise Triangle Coherence Majority Voting**
4. **MERA-Inspired 2-Site Causal Unitary Entangler** across triangle seams
5. **Custom Fused Triton GPU Kernel (`wave_triton.py`)** verified to $\\le 1.3 \\times 10^{-6}$ relative gradient error

## Verified 16,384-Token Results (4.0 h Equal Wall-Clock, Single RTX 4070 12 GB, ~84M Params)

| Model (16,384-Token Context, 4.0 h) | Params | Speed (tok/s) | Tokens Seen | `val_loss` ↓ | PPL ↓ |
|---|---:|---:|---:|---:|---:|
| **WavePyramidLM (`hybrid_mera_triton`)** 🥇 | 83.9M | **39,654** *(+58% vs TF / +60% vs GDN)* | **571.4M** | **3.169** | **23.8** |
| **Gated DeltaNet Hybrid (`fla` Triton)** 🥈 | 84.2M | 24,843 | 358.1M | 3.191 | 24.3 |
| **WavePyramidLM (`hybrid_triton`)** 🥉 | 83.9M | **42,320** *(+69%)* | **609.8M** | 3.235 | 25.4 |
| Modern RoPE Transformer (FlashAttention-2) | 81.3M | 25,093 | 361.7M | 3.289 | 26.8 |

*(Note: This 84M research checkpoint is trained on 548.7M tokens of long German Wikipedia articles to prove the long-context scaling crossover — it is an architecture research release, not a production chat assistant.)*

## Files Included
- `model_wave.py` — Full PyTorch architecture & ablation switches
- `wave_triton.py` — Custom Fused Triton forward & deterministic backward kernel
- `docs/figures/fig1_scaling_crossover.png` & `fig2_ablation_study.png` — Verified benchmark plots
- `hybrid_mera_triton_16k.pt` — Trained 83.9M `hybrid_mera_triton` checkpoint (if present locally)
"""


def main():
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/WavePyramidLM"
    print(f"Erstelle / aktualisiere HuggingFace Model-Repo: https://huggingface.co/{repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    card_path = os.path.join(HERE, "HF_README.md")
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(MODEL_CARD)

    uploads = [
        (card_path, "README.md"),
        (os.path.join(HERE, "LICENSE"), "LICENSE"),
        (os.path.join(HERE, "llms.txt"), "llms.txt"),
        (os.path.join(HERE, "model_wave.py"), "model_wave.py"),
        (os.path.join(HERE, "model_transformer.py"), "model_transformer.py"),
        (os.path.join(HERE, "wave_triton.py"), "wave_triton.py"),
        (os.path.join(HERE, "docs", "figures", "fig1_scaling_crossover.png"), "docs/figures/fig1_scaling_crossover.png"),
        (os.path.join(HERE, "docs", "figures", "fig2_ablation_study.png"), "docs/figures/fig2_ablation_study.png"),
    ]
    ckpt = os.path.join(HERE, "runs", "hybrid_mera_triton_base_long16384", "ckpt.pt")
    if os.path.exists(ckpt):
        uploads.append((ckpt, "hybrid_mera_triton_16k.pt"))

    for local_p, remote_p in uploads:
        if os.path.exists(local_p):
            print(f"  Lade hoch: {remote_p} ({os.path.getsize(local_p)/1e6:.2f} MB)...")
            api.upload_file(path_or_fileobj=local_p, path_in_repo=remote_p, repo_id=repo_id, repo_type="model")

    print(f"\n🎉 Fertig! Dein Modell ist live auf: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
