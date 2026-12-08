# -*- coding: utf-8 -*-
"""
Trading-Vergleich: Daten laden + leckfrei aufbereiten.

Quelle: Binance Public Data (kostenlos), 1-Minuten-Kerzen, Spot.
Zeitliche Aufteilung (strikt, ohne Überlappung):
  Training     : 2019-01-01 .. 2024-12-31
  Validierung  : 2025-01-01 .. 2025-12-31   (nur Modellauswahl / Schwellenwert)
  Test         : 2026-01-01 .. 2026-11-30   (wird erst ganz am Ende EINMAL ausgewertet)

Leck-Schutz:
  * Merkmale zum Zeitpunkt t nutzen nur Kerzen <= t (Vergangenheit).
  * Ziel = Log-Rendite von t bis t+H (Zukunft) – nur als Lernziel, nie als Eingabe.
  * Embargo: Zeitpunkte, deren Zielhorizont t+H in den nächsten Abschnitt reicht, werden verworfen.
  * Normierung (Mittelwert/Std) wird NUR aus Trainingsdaten berechnet.
"""
import io
import json
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
H = 60  # Vorhersagehorizont in Minuten
VAL_START = pd.Timestamp("2025-01-01", tz="UTC")
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "trades", "taker_base", "taker_quote", "ignore"]


def months():
    out, y, m = [], 2019, 1
    while (y, m) <= (2026, 11):
        out.append(f"{y}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def fetch(sym, ym):
    url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1m/{sym}-1m-{ym}.zip"
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)
        if not str(df.iloc[0, 0]).isdigit():  # evtl. Kopfzeile
            df = df.iloc[1:].astype(float)
        return df
    except Exception as e:
        print("  fehlt:", sym, ym, e)
        return None


def load_symbol(sym):
    cache = os.path.join(DATA, f"{sym}_raw.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    with ThreadPoolExecutor(8) as ex:
        parts = [p for p in ex.map(lambda ym: fetch(sym, ym), months()) if p is not None]
    df = pd.concat(parts, ignore_index=True)
    t = df["open_time"].astype("int64")
    t = np.where(t > 1e14, t // 1000, t)  # ab 2025 Mikrosekunden
    df["ts"] = pd.to_datetime(t, unit="ms", utc=True)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df = df[["ts", "open", "high", "low", "close", "quote_volume", "trades", "taker_quote"]]
    df.to_parquet(cache)
    return df


def build(sym):
    df = load_symbol(sym)
    ts = df["ts"]
    close = df["close"].to_numpy(np.float64)
    lc = np.log(close)
    r1 = np.diff(lc, prepend=lc[0])                          # Rendite der aktuellen Minute (Vergangenheit)
    rng = np.log(df["high"].to_numpy() / df["low"].to_numpy())
    qv = np.log1p(df["quote_volume"].to_numpy())
    tr = np.log1p(df["trades"].to_numpy())
    taker = df["taker_quote"].to_numpy() / np.maximum(df["quote_volume"].to_numpy(), 1e-9) - 0.5
    minute = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    tod_s, tod_c = np.sin(2 * np.pi * minute / 1440), np.cos(2 * np.pi * minute / 1440)

    # Zukunftsrendite t -> t+H (Zeitstempel geprüft, Lücken -> ungültig)
    fut = np.full(len(lc), np.nan)
    fut[:-H] = lc[H:] - lc[:-H]
    gap_ok = np.zeros(len(lc), bool)
    tsec = ts.astype("int64").to_numpy() // 10**9
    gap_ok[:-H] = (tsec[H:] - tsec[:-H]) == H * 60
    fut[~gap_ok] = np.nan

    # Aufteilung + Embargo (Zielhorizont darf Grenze nicht überschreiten)
    end_t = ts + pd.Timedelta(minutes=H)
    split = np.full(len(lc), -1, np.int8)
    split[(end_t < VAL_START).to_numpy()] = 0
    split[((ts >= VAL_START) & (end_t < TEST_START)).to_numpy()] = 1
    split[((ts >= TEST_START) & (end_t < END)).to_numpy()] = 2
    split[np.isnan(fut)] = -1

    raw = np.stack([r1, rng, qv, tr, taker], 1)
    tr_mask = split == 0
    mu, sd = raw[tr_mask].mean(0), raw[tr_mask].std(0) + 1e-9       # NUR Trainingsdaten
    feats = np.clip((raw - mu) / sd, -8, 8)
    feats = np.concatenate([feats, tod_s[:, None], tod_c[:, None]], 1).astype(np.float32)

    fsd = np.nanstd(fut[tr_mask])
    target = np.clip(fut / fsd, -5, 5).astype(np.float32)

    np.savez(os.path.join(DATA, f"{sym}.npz"), feats=feats, target=target, fut=fut.astype(np.float32),
             split=split, r1=r1.astype(np.float32))
    info = {s: int((split == i).sum()) for i, s in enumerate(["train", "val", "test"])}
    print(sym, len(lc), "Minuten |", info, "| erste:", ts.iloc[0], "letzte:", ts.iloc[-1], flush=True)
    return info


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    meta = {"H": H, "val_start": str(VAL_START), "test_start": str(TEST_START), "symbols": {}}
    for s in SYMBOLS:
        meta["symbols"][s] = build(s)
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w"), indent=1)
