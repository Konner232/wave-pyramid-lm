# -*- coding: utf-8 -*-
"""Vergleicht alle Läufe in runs/ (Endwerte + Verlauf) und zeigt Beispieltexte."""
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))

rows = []
for log in sorted(glob.glob(os.path.join(HERE, "runs", "*", "log.csv"))):
    run = os.path.basename(os.path.dirname(log))
    with open(log, encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    if not data:
        continue
    last = data[-1]
    rows.append((run, int(last["params"]) / 1e6, int(last["tokens"]) / 1e6, float(last["hours"]),
                 float(last["val_loss"]), float(last["val_ppl"]), int(last["tok_per_s"])))

print(f"{'Lauf':22s} {'Param(M)':>9s} {'Tokens(M)':>10s} {'Stunden':>8s} {'val_loss':>9s} {'PPL':>8s} {'Tok/s':>8s}")
for r in sorted(rows, key=lambda r: r[4]):
    print(f"{r[0]:22s} {r[1]:9.1f} {r[2]:10.1f} {r[3]:8.2f} {r[4]:9.3f} {r[5]:8.1f} {r[6]:8d}")

for s in sorted(glob.glob(os.path.join(HERE, "runs", "*", "samples.txt"))):
    print(f"\n=== {os.path.basename(os.path.dirname(s))} ===")
    print(open(s, encoding="utf-8").read().strip())

for p in sorted(glob.glob(os.path.join(HERE, "runs", "*", "position_loss.csv"))):
    with open(p, encoding="utf-8") as f:
        vals = list(csv.DictReader(f))
    print(f"\nLoss nach Textposition – {os.path.basename(os.path.dirname(p))}:")
    print("  " + " | ".join(f"{v['von']}+: {float(v['loss']):.3f}" for v in vals))
