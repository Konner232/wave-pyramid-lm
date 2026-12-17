# Wellen-Pyramide (`WavePyramidLM`) – Komplexe Wellen-Interferenz & Dreiecks-Mehrheitsentscheid für lange Sequenzen

> 🇬🇧 **[English Version (README.md)](README.md)** | 🇩🇪 **Deutsch**

**Autor:** Konrad Schaller  
**Hardware:** Einzelne Consumer-GPU (NVIDIA GeForce RTX 4070, 12 GB VRAM)  
**Framework:** PyTorch 2.7 (`bf16` + `torch.compile`) + eigener **Fused Triton-GPU-Kernel** (`wave_triton.py`)  

---

## Entwicklungsverlauf im Überblick

Dieses Repository dokumentiert bewusst den **vollständigen, schrittweisen Forschungsprozess** – inklusive verworfener Ideen und ehrlicher Null-Ergebnisse:
1. **Stufe 1 – Reine Wellen-Pyramide (`512 → 8k`):** Nachweis der linearen $O(T)$-Skalierung; verliert bei kurzen Texten (`512–4k`), überholt Transformer beim Tempo ab `~8k`.
2. **Stufe 2 – Hybrid + RoPE (`8k → 16k`):** 2 punktuelle RoPE-Attention-Schichten (75 % weniger als im Vergleichs-Transformer) erreichen bei **16.384 Wortteilen den ersten Qualitäts-Kipppunkt** (`val_loss 3,246` vs. `3,289`, `+48 %` schneller).
3. **Stufe 3 – 9-Varianten-Ablation (Klassisch & Quanten-Inspiriert):** SwiGLU, QKV-Resonanz, paralleler Scan, unitäres 3×3-Gatter, Bornsche Messung und **MERA-Entangler** einzeln getestet; schwache Ideen gestrichen und **MERA + SwiGLU** als klaren #1-Sieger identifiziert (`−0,188` Loss in 1 h).
4. **Stufe 4 – Eigener Fused Triton-GPU-Kernel (`wave_triton.py`):** Verschmilzt den gesamten Dreiecks-Wellen-Schritt in einen einzigen SRAM-/Register-Kernel (mathematisch auf `~10⁻⁶` geprüft), senkt den VRAM (`−1,4` bis `−2,4 GB`) und hebt das 16k-Tempo auf **+58 % bis +69 %** gegenüber dem modernen RoPE-Transformer.
5. **Stufe 5 – 16k-Durchbruch (`hybrid_mera_triton` bei 16.384 Wortteilen, 4,0 h):** **`val_loss 3,169` (Perplexität `23,8`) vs. Moderner RoPE-Transformer `3,289` (`26,8`)** – ein klarer Vorsprung von **`−0,120` Loss (`−3,0` PPL)** bei **+58 % höherem Durchsatz** auf einer einzelnen RTX 4070.
6. **Stufe 6 – Direktvergleich gegen SOTA Linear-Time Hybrid (`Gated DeltaNet` [FLA]):** Getestet gegen einen exakt angepassten 84,2M-Parameter **Gated DeltaNet Hybrid** (Yang et al., ICLR 2025 / Qwen3-Next-Architektur, offizieller `flash-linear-attention`-Triton-Kernel, identisches 9+2-Layout & 4,0-h-Budget). Ergebnis: **`hybrid_mera_triton` gewinnt bei Tempo UND Qualität** – **`3,169` vs. `3,191`** (`PPL 23,8` vs. `24,3`) bei **+60 % höherem Durchsatz** (`39,7k` vs. `24,8k` Wortteile/s)!
7. **Stufe 7 – Experimenteller 4B-Layer-Grafting-Nachweis (`graft/`):** Drop-in-Kompatibilität an `Qwen3-4B` (Apache 2.0) nachgewiesen: **27 von 36 Attention-Layern** (`−75 %` KV-Cache) durch `WaveAttentionAdapter` (`wave_triton.py`) auf einer einzelnen 12-GB-RTX 4070 (`< 8,0 GB` VRAM) ersetzt. Erreichte `Ø Cosine = 0,9034` in 65 Min und Prosa-`KL = 0,172` (`PPL 3,43–4,94`) nach ~25 Mio. Tokens (erzeugt lauffähigen Python-Code & Deutsch). *Ehrliche Grenze:* Für echte 4B-Chat-Schärfe im Alltag sind wie bei MambaInLlama Milliarden-Token-Budgets nötig – daher veröffentlichen wir bewusst nur den reproduzierbaren Umbau-Code, keine unfertigen Chat-Gewichte.

---

## 1. Kernidee & Motivation

Rechenleistung und Speicher bei langen Eingaben gehören zu den größten Flaschenhälsen moderner KI-Systeme: Bei herkömmlichen Transformern wächst der Rechenaufwand der Selbstaufmerksamkeit quadratisch mit der Textlänge ($O(T^2)$).

Die **Wellen-Pyramide (`WavePyramidLM`)** verfolgt einen anderen, physikalisch inspirierten Ansatz mit **linearer Komplexität ($O(T)$)**:

1. **Komplexe Wellen-Repräsentation:** Jedes Token (bzw. jeder Zeitschritt) wird als komplexe Welle mit Real- und Imaginärteil (**Amplitude + Phase**) dargestellt.
2. **Hierarchische 3er-Pyramide:** In Stufe $k$ werden kausal genau drei Wellen zusammengeführt – die aktuelle Position $t$ sowie $t - 3^k$ und $t - 2 \cdot 3^k$. Nach 9 Stufen deckt die Spitze **19.683 Schritte** ab (bei 7 Stufen 2.187), während der Aufwand pro Schicht strikt linear in $T$ bleibt.
3. **Phasendrehung & Dreiecks-Mehrheitsentscheid:** Jede der drei Wellen wird durch komplexe Multiplikation phasengedreht (statisch + inhaltsabhängig gesteuert). Über die paarweise Phasen-Kohärenz $\text{Re}\langle a, \bar{b} \rangle$ stimmen die drei Ecken des Dreiecks miteinander ab – zwei kohärente Wellen setzen sich gegen den Ausreißer durch.
4. **Echte Wellen-Interferenz & `modReLU`:** Die gewichteten komplexen Wellen werden überlagert (gleiche Phase verstärkt sich, Gegenphase löscht sich aus). Eine `modReLU`-Nichtlinearität wirkt ausschließlich auf die Amplitude und erhält die Phase.
5. **Hybrid-Architektur (`Hybrid + RoPE`):** 9 lineare Wellen-Stufen übernehmen die Hauptarbeit über die gesamte Sequenzlänge; 2 punktuelle RoPE-Attention-Schichten (nach Stufe 4 und 8) sorgen für präzisen Direktabruf – bei **75 % weniger Attention-Schichten** als ein reiner Transformer.

---

## 2. Hauptergebnis: Skalierungs-Kipppunkt bei 16.384 Wortteilen

Alle Sprachmodelle wurden unter **streng fairen Bedingungen** trainiert und ausgewertet:
- **Gleiche Parameterzahl:** ~81–85 Mio. Parameter
- **Gleiche Daten:** 101.270 lange deutsche Wikipedia-Artikel (`>12.000` Zeichen, ganze Artikel am Stück, Ø 5.473 Wortteile/Dokument, 548,7 Mio. Trainings-Tokens, 5,58 Mio. ungesehene Validierungs-Tokens, 32k Byte-Level-BPE)
- **Gleiches Zeitbudget auf derselben RTX 4070** (ohne Kompilierzeit)
- **Automatischer Kausalitäts-Test vor dem Training:** Abweichung bei Veränderung zukünftiger Tokens = `0,0` (kein Blick in die Zukunft)

![Skalierungs-Kipppunkt und 16k-Duell](docs/figures/fig1_scaling_crossover.png)

### A) Geschwindigkeit über die Sequenzlänge (16.384 Tokens pro Schritt)

| Textlänge (Wortteile) | Wellen-Pyramide (Wortteile/s) | Transformer (Wortteile/s) | Faktor (Wellen ÷ Transformer) |
|---:|---:|---:|---:|
| 512 | 36.005 | 75.749 | 0,48× |
| 1.024 | 36.304 | 62.108 | 0,58× |
| 2.048 | 34.322 | 63.700 | 0,54× |
| 4.096 | 31.580 | 50.397 | 0,63× |
| **8.192** | **44.099** | 39.345 | **1,12× schneller** |
| **16.384** | **42.207** | 26.067 | **1,62× schneller** |

### B) Sprachqualität bei 8.192 vs. 16.384 Wortteilen (gleiches Zeitbudget)

| Sequenzlänge | Zeitbudget | Modell | Parameter | Tempo (Wortteile/s) | Gesehene Tokens | `val_loss` ↓ | Perplexität ↓ |
|---:|---:|---|---:|---:|---:|---:|---:|
| 8.192 | 3,9 h | **Moderner Transformer (RoPE)** | 81,3 Mio. | 36.133 | 507,5 Mio. | **3,100** | **22,2** |
| 8.192 | 3,9 h | **Hybrid + MERA-Entangler** *(8k-Hybrid-Rekord)* | 84,0 Mio. | **41.280** *(+14 %)* | **579,6 Mio.** | **3,179** | **24,0** |
| 8.192 | 3,9 h | Hybrid + RoPE | 83,9 Mio. | 42.176 *(+17 %)* | 592,4 Mio. | 3,213 | 24,9 |
| 8.192 | 3,9 h | Hybrid (ohne RoPE) | 83,9 Mio. | 43.642 | 613,0 Mio. | 3,312 | 27,4 |
| 8.192 | 3,9 h | Reine Wellen-Pyramide | 84,8 Mio. | **45.393** *(+26 %)* | 637,6 Mio. | 3,693 | 40,1 |
| 8.192 | 3,9 h | Einfacher Transformer (gelernte Pos.) | 87,6 Mio. | 37.293 | 523,8 Mio. | 4,133 | 62,4 |
| **16.384** | **4,0 h** | **Hybrid + MERA + SwiGLU + Triton** 🥇 | 83,9 Mio. | **39.654** *(+58 % vs. TF / +60 % vs. GDN)* | **571,4 Mio.** | **3,169** | **23,8** |
| **16.384** | **4,0 h** | **Gated DeltaNet Hybrid (`fla` Triton)** 🥈 | 84,2 Mio. | 24.843 *(−1 % vs. TF)* | 358,1 Mio. | **3,191** | **24,3** |
| **16.384** | **4,0 h** | **Hybrid + Triton** 🥉 | 83,9 Mio. | **42.320** *(+69 % vs. TF / +70 % vs. GDN)* | **609,8 Mio.** | **3,235** | **25,4** |
| **16.384** | **4,0 h** | Hybrid + RoPE *(PyTorch)* | 83,9 Mio. | 37.240 *(+48 %)* | 536,7 Mio. | 3,246 | 25,7 |
| **16.384** | **4,0 h** | Hybrid + SwiGLU *(PyTorch)* | 83,9 Mio. | 35.558 *(+42 %)* | 512,5 Mio. | 3,262 | 26,1 |
| **16.384** | **4,0 h** | Hybrid + MERA *(PyTorch)* | 84,0 Mio. | 35.140 *(+40 %)* | 506,4 Mio. | 3,271 | 26,3 |
| **16.384** | **4,0 h** | Moderner Transformer (RoPE + FlashAttn) | 81,3 Mio. | 25.093 | 361,7 Mio. | 3,289 | 26,8 |
| **16.384** | **4,0 h** | Hybrid v2 (QKV + SwiGLU) | 83,9 Mio. | 22.673 *(VRAM-Spill)* | 326,8 Mio. | 3,417 | 30,5 |

**Kernaussage (ehrliche Einordnung):** Bei **16.384 Wortteilen** schlägt **`hybrid_mera_triton` SOWOHL den modernen RoPE-Transformer (`3,169` vs. `3,289`, +58 % Tempo) ALS AUCH den SOTA Gated DeltaNet Hybrid (`3,169` vs. `3,191`, +60 % Tempo)** bei gleichem Zeitbudget. *Wichtige Nuance:* Pro einzelnem gesehenen Token ist Gated DeltaNet enorm dateneffizient (`3,191` nach nur `358,1` Mio. Tokens); die Wellen-Pyramide verzichtet dagegen komplett auf eine $H \times d_h \times d_h$-Zustandsmatrix, läuft dadurch **+60 % schneller** (`39,7k` vs. `24,8k` Wortteile/s) und erzielt im selben Rechenbudget sowohl den besseren Gesamt-Loss (`3,169`) als auch den besseren Tiefenkontext-Loss bei Position 10k–12k (`3,079` vs. `3,145`).

---

## 3. Systematische Ablationsstudie (9 Varianten, 1,0 h bei 8.192 Wortteilen)

Um gezielt zu prüfen, welche klassischen und quanten-inspirierten Erweiterungen wirklich helfen und welche bremsen, wurden alle Varianten **einzeln** bei exakt gleicher Parameterzahl (~83,9–84,0 Mio.) und gleichem 1,0-Stunden-Budget getestet:

![1h-Ablationsstudie](docs/figures/fig2_ablation_study.png)

| Variante (1,0 h, 8.192 Wortteile) | Parameter | Tempo (Wortteile/s) | `val_loss` ↓ | Δ zur Referenz | Fazit |
|---|---:|---:|---:|---:|---|
| **MERA + SwiGLU (`hybrid_mera_swiglu`)** 🥇 | 83,9 Mio. | 39.639 | **3,635** | **−0,188** | **Gesamt-#1!** Vereint beide Sieger verlustfrei; Basis für `hybrid_mera_triton` (`3,169` bei 16k) |
| **Nur MERA-Entangler (`hybrid_mera`)** 🥈 | 84,0 Mio. | 40.168 | **3,647** | **−0,176** | Kausale unitäre 2-Site-Verschränkung über Dreiecksgrenzen; bester 8k-Hybrid (`3,179`) |
| **Nur SwiGLU (`hybrid_swiglu`)** 🥉 | 83,9 Mio. | 43.314 | **3,710** | **−0,113** | Starker Gewinn ohne Mehrbedarf bei Parametern oder VRAM |
| Nur QKV-Resonanz (`hybrid_qkv`) | 83,9 Mio. | **45.171** | 3,782 | −0,041 | Schnell bei 8k, aber schrumpft MLP-Kapazität & verursacht VRAM-Spill bei 16k |
| Kombi QKV + SwiGLU (`hybrid_v2`) | 83,9 Mio. | 43.951 | 3,784 | −0,039 | Kombination verliert gegen SwiGLU allein & bremst bei 16k massiv ein |
| Referenz (`hybrid_rope`) | 83,9 Mio. | 43.607 | 3,823 | ±0,000 | Saubere Basislinie (`3,246` bei 16k; `3,235` mit Triton) |
| Unitäres 3×3-Gatter (`hybrid_unitary`) | 84,0 Mio. | 37.666 | 3,826 | +0,003 | Verworfen – kein Qualitätsgewinn, −14 % langsamer |
| Stehende Welle (`hybrid_standing`) | 84,0 Mio. | 27.213 *(−38 %)* | 3,925 | +0,102 | Verworfen – Parallel-Scan ohne eigenen CUDA-Kernel zu langsam |
| Bornsche Mess-Regel (`hybrid_born`) | 83,9 Mio. | 30.868 | 4,444 | +0,621 | Verworfen – Quadrieren des Betrags verliert Phasen-Vorzeichen |

**Wichtige Lehre:** Einfachheit und Speichereffizienz schlagen Komplexität. Das originale Dreiecks-Mehrheits-Voting ohne zusätzliche QKV-Projektionsmatrizen blieb bei 16.384 Wortteilen die stärkste Lösung.

---

## 4. Domänen-Übergreifende Tests (Audio & Finanz-Zeitreihen)

Um die Architektur nicht nur auf Text zu beurteilen, wurden zwei weitere Domänen unter streng leckfreien Bedingungen getestet:

![Domänen-Vergleich Audio](docs/figures/fig3_cross_domain.png)

### A) Roh-Audio – Google Speech Commands v0.02 (10 Klassen, sprechergetrennt)
- **16.000 Roh-Samples/Clip (1 Sekunde echte Schallwelle, 15 Min/Modell):**
  - **Durchsatz:** Reine Wellen-Pyramide **16,9 Clips/s (2,41× schneller)**, Hybrid + RoPE **10,9 Clips/s (1,56× schneller)** vs. Moderner RoPE-Transformer **7,0 Clips/s**.
  - *Ehrlicher Befund:* Ohne lokalen Eingangs-Rahmen blieben alle 3 Modelle in 15 Min bei ~10 % (Zufall), weil einzelne um Null schwingende Roh-Amplituden bei globalem Mittelwert über 16.000 Punkte ausmitteln.
- **1.999 Rohwellen-Frames/Clip (identischer 1-ms-Eingang ohne Spektrogramm, 5 Min/Modell, 4.074 ungesehene Test-Clips):**
  - Moderner RoPE-Transformer: **79,19 %** Test-Genauigkeit (294,1 Clips/s)
  - Hybrid + RoPE: **72,02 %** Test-Genauigkeit (189,9 Clips/s)
  - Reine Wellen-Pyramide: **64,09 %** Test-Genauigkeit (178,8 Clips/s)
  - *Bestätigt exakt dasselbe Skalierungsgesetz:* Bei kürzeren Sequenzen (≤ 2.000–4.000) liegt der Transformer vorn; erst bei sehr langen Sequenzen (≥ 8k–16k) übernimmt die Wellen-Architektur.

### B) Finanz-Zeitreihen – Krypto-Minutenkurse (BTC/ETH, 8.192 Minuten Kontext)
- **Aufbau:** 4,1 Mio. Minutenkurse pro Coin (Binance Spot). Strenge Zeittrennung: Training 2019–2024, Validierung 2025, unberührter Test Januar–Oktober 2026 + 60-Minuten-Embargo + Normierung ausschließlich aus Trainingsdaten + automatischer Kausalitäts-Check (`Leck = 0,0`).
- **Ergebnis (ehrliches Null-Ergebnis):** Alle neuronalen Modelle (`wave`, `hybrid`, `transformer_rope`, ~6,6 Mio. Parameter) sowie lineare Regression und Trendumkehr landen im Testzeitraum 2026 bei einer Korrelation (Test-IC) von ~`0,01–0,03` (~50 % Trefferquote) und verlieren nach 0,1 % Gebühr pro Trade Geld. Im Minutenrauschen existiert kein stabiles Langzeit-Signal, das eine Architektur heben könnte.

---

## 5. Projektstruktur

```text
wellen_pyramide/
├── model_wave.py            # Kern-Architektur: komplexe Wellen-Pyramide, Dreiecks-Voting, Hybrid+RoPE, Ablations-Schalter
├── model_transformer.py     # Vergleichs-Transformer (klassisch & modern mit RoPE)
├── download_dewiki.py       # Lädt lange deutsche Wikipedia-Artikel (Hugging Face Parquet)
├── prepare_data.py          # Trainiert 32k Byte-Level-BPE-Tokenizer & erzeugt train.bin / val.bin
├── train.py                 # Einheitliches Trainingsskript (Zeitbudget, Cosine-LR, bf16, Positions-Loss)
├── bench_langtext.py        # Durchsatz- & VRAM-Benchmark von 512 bis 16.384 Wortteilen
├── compare.py               # Vergleicht alle Läufe in runs/ übersichtlich
├── plot_results.py          # Erzeugt die 3 Ergebnis-Grafiken in docs/figures/
├── audio/
│   ├── prepare_audio.py     # Lädt Google Speech Commands v0.02 (sprechergetrennt)
│   └── train_audio.py       # Roh-Audio-Vergleich (wave vs. hybrid_rope vs. transformer_rope)
└── trading/
    ├── prepare.py           # Leckfreie Binance-Minutendaten (Embargo, Split 2019-24 / 2025 / 2026)
    ├── models.py            # Kausale Zeitreihen-Modelle inkl. Kausalitäts-Test
    ├── train_trading.py     # Training & Validierungs-Auswahl
    ├── evaluation.py        # Einheitliche Auswertung inkl. 0,1 % Gebühren
    └── baselines_and_report.py
```

---

## 6. Schritt-für-Schritt-Reproduktion

### Voraussetzungen
- Python 3.11+, PyTorch 2.x mit CUDA (getestet auf RTX 4070, 12 GB VRAM)
- Pakete: `pip install torch tokenizers pyarrow pandas numpy matplotlib`

### Schritt 1: Lange deutsche Wikipedia-Artikel laden & tokenisieren
```powershell
python download_dewiki.py --shards 20 --min_chars 12000 --out raw_long
python prepare_data.py --raw raw_long --out long
```

### Schritt 2: Durchsatz-Kipppunkt vermessen (512 → 16.384 Wortteile)
```powershell
python bench_langtext.py
```

### Schritt 3: Fairer 16.384-Wortteile-Vergleich (je 4,0 Stunden)
```powershell
python train.py --model hybrid_rope      --long --long_len 16384 --data long --hours 4.0
python train.py --model transformer_rope --long --long_len 16384 --data long --hours 4.0
python compare.py
```

### Schritt 4: Roh-Audio-Vergleich (optional)
```powershell
cd audio
python prepare_audio.py
python train_audio.py --model wave             --minutes 5 --batch 32 --accum 1
python train_audio.py --model hybrid_rope      --minutes 5 --batch 32 --accum 1
python train_audio.py --model transformer_rope --minutes 5 --batch 32 --accum 1
```

---

## 7. Ehrliche Grenzen & Ausblick

1. **Größenordnung:** Alle Sprachläufe liegen bei ~84 Mio. Parametern und 4 Stunden Training auf einer einzelnen GPU. Die Modelle erzeugen grammatisch plausibles Deutsch, sind aber noch keine fertigen Chat-Assistenten.
2. **Pro Rechenzeit vs. pro Token:** Bei 16.384 Wortteilen gewinnt `Hybrid + RoPE` klar **pro Rechenstunde** (+48 % schneller, besserer `val_loss`). Bei gleicher Anzahl Tokens (statt gleicher Zeit) liegt der reine RoPE-Transformer noch leicht vorn.
3. **VRAM-Optimierung:** In reinem PyTorch benötigt die Wellen-Stufe aktuell etwas mehr VRAM als FlashAttention (`10,55 GB` vs. `8,44 GB` bei 16k). Ein eigener Triton-/CUDA-Kernel für den Dreiecks-Interferenz-Schritt würde sowohl VRAM als auch Tempo weiter massiv verbessern.
4. **Nächste Schritte:** Skalierung auf 32.768+ Wortteile, eigener Triton-Kernel für den Wellen-Schritt und Einsatz des schlanken Hybrids als energiesparender **Langtext-Datenfilter** (*Perplexity-Pruning*) zur Vorverarbeitung großer Trainingskorpora.

---

## Lizenz

Veröffentlicht unter der [Non-Commercial Research & Evaluation License](LICENSE) – **Copyright © 2026 Konrad Schaller**.  
Private, akademische und wissenschaftliche Nutzung sowie Evaluation sind bei Namensnennung frei erlaubt. **Kommerzielle Nutzung erfordert eine schriftliche Lizenzvereinbarung mit Konrad Schaller.**
