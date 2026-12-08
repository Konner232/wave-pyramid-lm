# -*- coding: utf-8 -*-
"""Gemeinsame Auswertung (identisch für alle Modelle). Schwellenwert wird NUR auf Validierung gewählt."""
import numpy as np

H = 60
FEE = 0.001  # 0,1 % pro Seite
PERIODS_PER_YEAR = 525600 / H


def ic(pred, fut):
    m = ~np.isnan(pred) & ~np.isnan(fut)
    return float(np.corrcoef(pred[m], fut[m])[0, 1])


def hit_rate(pred, fut):
    m = ~np.isnan(pred) & ~np.isnan(fut) & (fut != 0)
    return float((np.sign(pred[m]) == np.sign(fut[m])).mean())


def strategy(pred, fut, thr):
    """Handelt alle H Minuten (nicht überlappend): long/short nach Vorzeichen, flat wenn |pred| < thr."""
    idx = np.where(~np.isnan(pred) & ~np.isnan(fut))[0]
    idx = idx[::H]
    pos = np.sign(pred[idx]) * (np.abs(pred[idx]) >= thr)
    cost = FEE * np.abs(np.diff(pos, prepend=0.0))
    pnl = pos * fut[idx] - cost
    bh = fut[idx]
    sharpe = float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(PERIODS_PER_YEAR))
    return {"rendite": float(pnl.sum()), "sharpe": sharpe, "trades": int((np.abs(np.diff(pos, prepend=0.0)) > 0).sum()),
            "buy_hold": float(bh.sum())}


def evaluate(pred_val, fut_val, pred_test, fut_test):
    """Schwellenwert-Wahl auf Validierung, Anwendung unverändert auf Test."""
    a = np.abs(pred_val[~np.isnan(pred_val)])
    best = None
    for q in (0.0, 0.5, 0.7, 0.9, 0.97):
        thr = float(np.quantile(a, q)) if q > 0 else 0.0
        s = strategy(pred_val, fut_val, thr)
        if best is None or s["sharpe"] > best[1]["sharpe"]:
            best = (thr, s, q)
    thr, sv, q = best
    st = strategy(pred_test, fut_test, thr)
    return {"val_ic": ic(pred_val, fut_val), "test_ic": ic(pred_test, fut_test),
            "val_treffer": hit_rate(pred_val, fut_val), "test_treffer": hit_rate(pred_test, fut_test),
            "schwelle_quantil": q, "val_sharpe": sv["sharpe"], "test": st}
