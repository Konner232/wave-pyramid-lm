# -*- coding: utf-8 -*-
"""
Training eines neuronalen Modells (wave / hybrid / transformer) für 60-Minuten-Renditeprognosen.

Leck-Schutz im Training:
  * Trainingsfenster liegen KOMPLETT vor Beginn der Validierung (kein einziger späterer Wert im Fenster).
  * Loss nur auf Positionen mit split==0 (Training, inkl. Embargo).
  * Modellauswahl (bester Checkpoint) ausschließlich über Validierungs-IC.
  * Testdaten werden erst nach dem Training einmalig vorhergesagt.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from evaluation import ic
from models import build, causality_check

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
WARM = 1024  # Mindest-Vorgeschichte, bevor eine Position bewertet wird


def load():
    out = {}
    for s in SYMBOLS:
        z = np.load(os.path.join(DATA, f"{s}.npz"))
        out[s] = {k: z[k] for k in z.files}
    return out


def predict(model, d, T, device, lo, hi):
    """Kausale Vorhersage für Indizes [lo, hi); Fenster dürfen in die VERGANGENHEIT vor lo reichen."""
    feats = d["feats"]
    pred = np.full(len(feats), np.nan, np.float32)
    S = T - WARM
    e = lo + S - 1
    model.eval()
    with torch.no_grad():
        while e - S + 1 < hi:
            e_c = min(e, len(feats) - 1)
            s = max(0, e_c - T + 1)
            x = torch.from_numpy(feats[s:e_c + 1]).unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x).float().cpu().numpy()[0]
            a = max(e_c - S + 1, lo)
            pred[a:min(e_c + 1, hi)] = p[a - s:min(e_c + 1, hi) - s]
            e += S
    model.train()
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["wave", "hybrid", "transformer"], required=True)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=150)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda"
    data = load()
    n_feat = data[SYMBOLS[0]]["feats"].shape[1]

    model = build(args.model, n_feat).to(device)
    leak = causality_check(model, n_feat)
    assert leak == 0.0, f"Kausalitäts-Leck {leak}"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.2f} M Parameter | Kausalität geprüft (Leck = 0)", flush=True)

    # Trainingsfenster nur vor Validierungsbeginn; Validierungs-Teilmenge für Checkpoint-Auswahl
    ranges = {}
    for s, d in data.items():
        tr_idx = np.where(d["split"] == 0)[0]
        va_idx = np.where(d["split"] == 1)[0]
        ranges[s] = (int(tr_idx.max()), int(va_idx.min()), int(va_idx.max()) + 1)
        assert tr_idx.max() < va_idx.min()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    fmodel = torch.compile(model)
    run_dir = os.path.join(HERE, "runs", args.model)
    os.makedirs(run_dir, exist_ok=True)
    best_ic, step, t0 = -1.0, 0, time.time()
    budget = args.hours * 3600

    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        xs, ys, ms = [], [], []
        for _ in range(args.B):
            s = SYMBOLS[np.random.randint(len(SYMBOLS))]
            d = data[s]
            last_train = ranges[s][0]
            e = np.random.randint(args.T - 1, last_train + 1)        # Fensterende <= letzter Trainingsindex
            sl = slice(e - args.T + 1, e + 1)
            m = (d["split"][sl] == 0).astype(np.float32)
            m[:WARM] = 0.0
            xs.append(d["feats"][sl]); ys.append(np.nan_to_num(d["target"][sl])); ms.append(m)
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        m = torch.from_numpy(np.stack(ms)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = fmodel(x).float()
        loss = (((p - y) ** 2) * m).sum() / m.sum().clamp(min=1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1

        if step % args.eval_every == 0:
            ics = []
            for s, d in data.items():
                _, vlo, vhi = ranges[s]
                vhi_sub = min(vhi, vlo + 60 * 24 * 90)  # 90 Tage Validierung für schnelle Auswahl
                pv = predict(model, d, args.T, device, vlo, vhi_sub)
                ics.append(ic(pv[vlo:vhi_sub], d["fut"][vlo:vhi_sub]))
            v = float(np.mean(ics))
            tag = ""
            if v > best_ic:
                best_ic = v
                torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
                tag = " *bester*"
            print(f"Schritt {step} | loss {loss.item():.4f} | Val-IC {v:+.4f}{tag} | {(time.time() - t0) / 60:.0f} min", flush=True)

    # Bester Checkpoint -> einmalige Vorhersage für komplette Validierung + Test
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt")))
    out = {}
    for s, d in data.items():
        split = d["split"]
        idx = np.where(split >= 1)[0]
        pr = predict(model, d, args.T, device, int(idx.min()), int(idx.max()) + 1)
        pr[split < 1] = np.nan
        out[s] = pr
    np.savez(os.path.join(run_dir, "preds.npz"), **out)
    json.dump({"params": n_params, "best_val_ic_subset": best_ic, "steps": step}, open(os.path.join(run_dir, "info.json"), "w"))
    print(f"FERTIG {args.model}: bester Val-IC (90 Tage) {best_ic:+.4f}", flush=True)


if __name__ == "__main__":
    main()
