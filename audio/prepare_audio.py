# -*- coding: utf-8 -*-
"""
Roh-Audio-Benchmark (Google Speech Commands v0.02, 16 kHz = 16.000 Samples pro Clip).
Kein Spektrogramm, keine MFCCs – die Modelle sehen die reine 1D-Schallwelle!

Offizielle, sprechergetrennte Aufteilung von Google (validation_list.txt / testing_list.txt),
sodass kein einziger Sprecher aus Test im Training vorkommt.
"""
import os
import tarfile
import urllib.request
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
SR = 16000


def read_wav_16k(fobj):
    with wave.open(fobj, "rb") as w:
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16)
    if len(x) >= SR:
        return x[:SR]
    out = np.zeros(SR, dtype=np.int16)
    out[:len(x)] = x
    return out


def main():
    os.makedirs(DATA, exist_ok=True)
    out_npz = os.path.join(DATA, "sc10_raw.npz")
    if os.path.exists(out_npz):
        print("Bereits vorhanden:", out_npz)
        return

    tgz = os.path.join(DATA, "speech_commands_v0.02.tar.gz")
    if not os.path.exists(tgz):
        print("Lade Google Speech Commands v0.02 (~2,3 GB) ...", flush=True)
        urllib.request.urlretrieve(URL, tgz)

    print("Entpacke & lese die 10 Standard-Klassen (16.000 Roh-Samples/Clip) ...", flush=True)
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    with tarfile.open(tgz, "r:gz") as tf:
        members = tf.getmembers()
        by_clean = {m.name.lstrip("./"): m for m in members}
        val_set = set(tf.extractfile(by_clean["validation_list.txt"]).read().decode().splitlines())
        test_set = set(tf.extractfile(by_clean["testing_list.txt"]).read().decode().splitlines())

        xs = {"train": [], "val": [], "test": []}
        ys = {"train": [], "val": [], "test": []}
        for m in members:
            clean = m.name.lstrip("./")
            if not m.isfile() or not clean.endswith(".wav"):
                continue
            parts = clean.split("/")
            if len(parts) != 2 or parts[0] not in cls_to_id:
                continue
            split = "val" if clean in val_set else ("test" if clean in test_set else "train")
            xs[split].append(read_wav_16k(tf.extractfile(m)))
            ys[split].append(cls_to_id[parts[0]])

    save = {}
    for sp in ("train", "val", "test"):
        save[f"x_{sp}"] = np.stack(xs[sp]).astype(np.int16)
        save[f"y_{sp}"] = np.array(ys[sp], dtype=np.int64)
        print(f"  {sp:5s}: {len(ys[sp]):6d} Clips x {SR} Samples", flush=True)
    np.savez(out_npz, **save)
    os.remove(tgz)
    print("Fertig gespeichert:", out_npz, flush=True)


if __name__ == "__main__":
    main()
