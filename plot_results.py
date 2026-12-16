# -*- coding: utf-8 -*-
"""
Erzeugt 3 publikationsreife Ergebnis-Grafiken direkt aus den gemessenen CSV-/JSON-Daten
und speichert sie unter docs/figures/ für die GitHub-Dokumentation.
"""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


def read_pos_csv(run_name):
    p = os.path.join(HERE, "runs", run_name, "position_loss.csv")
    xs, ys = [], []
    with open(p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            xs.append((int(row["von"]) + int(row["bis"])) / 2000.0)
            ys.append(float(row["loss"]))
    return xs, ys


def fig1_scaling_crossover():
    # Links: Durchsatz über Sequenzlänge (bench_langtext.csv)
    lengths, w_tps, t_tps = [], [], []
    with open(os.path.join(HERE, "bench_langtext.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lengths.append(int(r["laenge"]))
            w_tps.append(int(r["wave_tok_s"]) / 1000.0)
            t_tps.append(int(r["transformer_tok_s"]) / 1000.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    ax1.plot(lengths, w_tps, "o-", color="#0284c7", lw=2.5, ms=7, label="Wellen-Pyramide O(T)")
    ax1.plot(lengths, t_tps, "s--", color="#dc2626", lw=2.3, ms=6.5, label="Transformer O(T²)")
    ax1.axvline(8192, color="#64748b", ls=":", lw=1.4)
    ax1.annotate("Kipppunkt (~8k)\nWellen überholen", xy=(8192, 44.1), xytext=(9500, 58),
                 arrowprops=dict(arrowstyle="->", color="#334155"), fontsize=9.5, fontweight="bold")
    ax1.annotate("+62 % schneller\nbei 16.384", xy=(16384, 42.2), xytext=(11400, 48.5),
                 arrowprops=dict(arrowstyle="->", color="#0284c7"), fontsize=9.5, color="#0284c7", fontweight="bold")
    ax1.set_title("A) Durchsatz bei wachsender Textlänge (RTX 4070)")
    ax1.set_xlabel("Sequenzlänge (Wortteile)")
    ax1.set_ylabel("Durchsatz (Tausend Wortteile / Sek.)")
    ax1.set_xticks([512, 2048, 4096, 8192, 16384])
    ax1.set_xticklabels(["512", "2k", "4k", "8k", "16k"])
    ax1.legend(frameon=True)

    # Rechts: Positions-Loss im 16.384-Wortteile-Duell (je 4,0 h)
    xmt, ymt = read_pos_csv("hybrid_mera_triton_base_long16384")
    xgd, ygd = read_pos_csv("hybrid_gdn_base_long16384")
    xtr, ytr = read_pos_csv("hybrid_triton_base_long16384")
    xh, yh = read_pos_csv("hybrid_rope_base_long16384")
    xt, yt = read_pos_csv("transformer_rope_base_long16384")

    ax2.plot(xmt, ymt, "D-", color="#7c3aed", lw=2.8, ms=6.5, label="Wave MERA+SwiGLU+Triton (val 3,169 | 39,7k/s)")
    ax2.plot(xgd, ygd, "v-", color="#ea580c", lw=2.4, ms=6.0, label="Gated DeltaNet Hybrid [FLA] (val 3,191 | 24,8k/s)")
    ax2.plot(xtr, ytr, "o-", color="#0284c7", lw=2.0, ms=5.0, alpha=0.85, label="Wave + Triton (val 3,235 | 42,3k/s)")
    ax2.plot(xh, yh, "^--", color="#059669", lw=1.6, ms=4.5, alpha=0.75, label="Wave + RoPE PyTorch (val 3,246 | 37,2k/s)")
    ax2.plot(xt, yt, "s--", color="#dc2626", lw=2.2, ms=5.5, label="Moderner RoPE-Transf. (val 3,289 | 25,1k/s)")
    ax2.set_title("B) 16.384-Wortteile-Duell: Fehler nach Textposition (4,0 h)")
    ax2.set_xlabel("Position im Dokument (Tausend Wortteile)")
    ax2.set_ylabel("Validierungs-Loss (niedriger = besser)")
    ax2.set_ylim(3.02, 3.55)
    ax2.legend(frameon=True, fontsize=7.6, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_scaling_crossover.png"))
    plt.close(fig)


def fig2_ablation_study():
    labels = [
        "MERA + SwiGLU\n(hybrid_mera_swiglu)",
        "Nur MERA-Entangler\n(hybrid_mera)",
        "Nur SwiGLU\n(hybrid_swiglu)",
        "Nur QKV-Resonanz\n(hybrid_qkv)",
        "QKV + SwiGLU\n(hybrid_v2)",
        "Referenz\n(hybrid_rope)",
        "Unitäres 3x3-Gatter\n(hybrid_unitary)",
        "Stehende Welle\n(hybrid_standing)",
        "Bornsche Messung\n(hybrid_born)",
    ]
    val_loss = [3.635, 3.647, 3.710, 3.782, 3.784, 3.823, 3.826, 3.925, 4.444]
    tps = [39.6, 40.2, 43.3, 45.2, 44.0, 43.6, 37.7, 27.2, 30.9]
    colors = ["#6d28d9", "#7c3aed", "#059669", "#0284c7", "#f59e0b", "#64748b", "#94a3b8", "#ef4444", "#b91c1c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 6.2), dpi=180)
    y = np.arange(len(labels))

    bars1 = ax1.barh(y, val_loss, color=colors, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xlim(3.50, 4.62)
    ax1.axvline(3.823, color="#475569", ls=":", lw=1.4)
    ax1.set_xlabel("Validierungs-Loss nach 1,0 h (niedriger = besser)")
    ax1.set_title("A) Qualität in der 1h-Ablationsstudie (9 Varianten, 8k)")
    for b, v in zip(bars1, val_loss):
        ax1.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontweight="bold", fontsize=9.3)

    bars2 = ax2.barh(y, tps, color=colors, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 53)
    ax2.set_xlabel("Durchsatz (Tausend Wortteile / Sek.)")
    ax2.set_title("B) Trainings-Durchsatz (alle ~83,9–84,0 Mio. Parameter)")
    for b, v in zip(bars2, tps):
        ax2.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}k/s", va="center", fontweight="bold", fontsize=9.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_ablation_study.png"))
    plt.close(fig)


def fig3_cross_domain():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)

    # Links: Audio-Speedup bei 16.000 Roh-Samples vs. Genauigkeit bei 1.999 Frames
    models = ["Reine Wellen-\nPyramide", "Hybrid +\nRoPE", "Moderner\nRoPE-Transf."]
    c = ["#0284c7", "#059669", "#dc2626"]
    cps_16k = [16.9, 10.9, 7.0]
    b1 = ax1.bar(models, cps_16k, color=c, width=0.52)
    ax1.set_title("A) Roh-Audio (16.000 Samples/Clip): Tempo")
    ax1.set_ylabel("Verarbeitete Clips / Sekunde")
    ax1.set_ylim(0, 21)
    for bar, v in zip(b1, cps_16k):
        fac = f" ({v/7.0:.2f}x)" if v > 7.0 else " (1,00x)"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}{fac}", ha="center", fontweight="bold")

    # Rechts: Genauigkeit bei 1.999 Rohwellen-Frames (1-ms-Fenster, 5 Min)
    acc_2k = [64.09, 72.02, 79.19]
    b2 = ax2.bar(models, acc_2k, color=c, width=0.52)
    ax2.set_title("B) Sprachkommandos (1.999 Frames, 10 Klassen, Test)")
    ax2.set_ylabel("Test-Genauigkeit (%)")
    ax2.set_ylim(0, 95)
    for bar, v in zip(b2, acc_2k):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f} %", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cross_domain.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1_scaling_crossover()
    fig2_ablation_study()
    fig3_cross_domain()
    print("Grafiken erstellt in:", OUT)
