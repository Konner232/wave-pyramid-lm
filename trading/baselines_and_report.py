# -*- coding: utf-8 -*-
"""
Klassische Vergleichsmodelle + Gesamtauswertung aller Modelle.
  momentum       : Rendite der letzten 60 Minuten setzt sich fort
  umkehr         : Rendite der letzten 60 Minuten kehrt sich um
  ridge          : lineare Regression auf Rendite-/Volatilitäts-/Volumen-Merkmalen (nur auf Training gefittet,
                   Regularisierung auf Validierung gewählt)
  + alle neuronalen Läufe aus runs/*/preds.npz
"""
import glob
import json
import os

import numpy as np

from evaluation import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SYMBOLS = ["BTCUSDT", "ETHUSDT"]


def past_sum(r, w):
    c = np.cumsum(r, dtype=np.float64)
    out = np.empty_like(c)
    out[:w] = c[:w]
    out[w:] = c[w:] - c[:-w]
    return out


def hand_features(d):
    r = d["r1"].astype(np.float64)
    f = [past_sum(r, w) for w in (1, 5, 15, 60, 240, 1440, 4320)]
    f += [np.sqrt(past_sum(r * r, w)) for w in (60, 1440)]
    f += [past_sum(d["feats"][:, 2].astype(np.float64), 60) / 60]  # Volumen
    f += [past_sum(d["feats"][:, 4].astype(np.float64), 60) / 60]  # Käuferdruck
    X = np.stack(f, 1)
    tr = d["split"] == 0
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-12)               # Normierung nur aus Training
    return np.concatenate([X, np.ones((len(X), 1))], 1)


def main():
    data = {s: dict(np.load(os.path.join(DATA, f"{s}.npz"))) for s in SYMBOLS}
    preds = {"momentum": {}, "umkehr": {}, "ridge": {}}
    feats = {s: hand_features(d) for s, d in data.items()}

    # Ridge: gemeinsam auf beiden Symbolen, nur Trainingszeilen
    Xtr = np.concatenate([feats[s][data[s]["split"] == 0] for s in SYMBOLS])
    ytr = np.concatenate([data[s]["target"][data[s]["split"] == 0] for s in SYMBOLS]).astype(np.float64)
    best = None
    for lam in (1e0, 1e2, 1e4, 1e6):
        w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        vic = np.mean([np.corrcoef((feats[s] @ w)[data[s]["split"] == 1], data[s]["fut"][data[s]["split"] == 1])[0, 1] for s in SYMBOLS])
        if best is None or vic > best[0]:
            best = (vic, w)
    w = best[1]

    for s, d in data.items():
        mom = past_sum(d["r1"].astype(np.float64), 60)
        preds["momentum"][s], preds["umkehr"][s], preds["ridge"][s] = mom, -mom, feats[s] @ w

    for f in sorted(glob.glob(os.path.join(HERE, "runs", "*", "preds.npz"))):
        z = np.load(f)
        preds[os.path.basename(os.path.dirname(f))] = {s: z[s] for s in SYMBOLS}

    results = {}
    print(f"{'Modell':12s} {'Symbol':8s} {'Val-IC':>8s} {'Test-IC':>8s} {'Treffer':>8s} {'Sharpe':>7s} {'Rendite':>8s} {'Trades':>7s} {'Buy&Hold':>9s}")
    for name, pm in preds.items():
        results[name] = {}
        for s, d in data.items():
            sp = d["split"]
            pv = np.where(sp == 1, pm[s], np.nan)
            pt = np.where(sp == 2, pm[s], np.nan)
            fv = np.where(sp == 1, d["fut"], np.nan)
            ft = np.where(sp == 2, d["fut"], np.nan)
            r = evaluate(pv, fv, pt, ft)
            results[name][s] = r
            t = r["test"]
            print(f"{name:12s} {s:8s} {r['val_ic']:+8.4f} {r['test_ic']:+8.4f} {r['test_treffer'] * 100:7.2f}% "
                  f"{t['sharpe']:7.2f} {t['rendite'] * 100:7.1f}% {t['trades']:7d} {t['buy_hold'] * 100:8.1f}%")
    json.dump(results, open(os.path.join(HERE, "ergebnis_trading.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
