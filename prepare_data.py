# -*- coding: utf-8 -*-
"""
1. Trainiert (oder lädt) einen Byte-Level-BPE-Tokenizer (data/tokenizer)
2. Kodiert alle Texte aus data/<raw>/*.txt zu data/<out>/train.bin und val.bin (uint16)

  python prepare_data.py                                               # erste Version (Absätze)
  python prepare_data.py --raw raw_long --out long --reuse_tokenizer   # ganze lange Artikel
"""
import argparse
import glob
import os

import numpy as np
from tokenizers import ByteLevelBPETokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEP = "<<<DOC>>>"


def iter_docs(files):
    """Dokumente = ganze Artikel (getrennt durch <<<DOC>>>). Alte Dateien ohne Trennzeile: Leerzeile."""
    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parts = content.split(SEP) if SEP in content else content.split("\n\n")
        for p in parts:
            p = p.strip()
            if p:
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--val_frac", type=float, default=0.01)
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default="")
    ap.add_argument("--reuse_tokenizer", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(DATA, args.raw, "*.txt")))
    assert files, f"Keine Texte in data/{args.raw}/"
    out_dir = os.path.join(DATA, args.out) if args.out else DATA
    os.makedirs(out_dir, exist_ok=True)
    tok_dir = os.path.join(DATA, "tokenizer")
    os.makedirs(tok_dir, exist_ok=True)

    if args.reuse_tokenizer:
        tok = ByteLevelBPETokenizer(os.path.join(tok_dir, "vocab.json"), os.path.join(tok_dir, "merges.txt"))
        tok.add_special_tokens(["<|eot|>"])
    else:
        print("Trainiere BPE-Tokenizer auf", len(files), "Datei(en) ...")
        tok = ByteLevelBPETokenizer()
        tok.train(files=files, vocab_size=args.vocab, min_frequency=2, special_tokens=["<|eot|>"])
        tok.save_model(tok_dir)
    eot = tok.token_to_id("<|eot|>")

    rng = np.random.default_rng(0)
    out = {"train": open(os.path.join(out_dir, "train.bin"), "wb"), "val": open(os.path.join(out_dir, "val.bin"), "wb")}
    counts = {"train": 0, "val": 0}
    batch, n_docs = [], 0

    def flush():
        for enc in tok.encode_batch(batch):
            ids = np.array(enc.ids + [eot], dtype=np.uint16)
            split = "val" if rng.random() < args.val_frac else "train"
            out[split].write(ids.tobytes())
            counts[split] += len(ids)
        batch.clear()

    for doc in iter_docs(files):
        batch.append(doc)
        n_docs += 1
        if len(batch) >= 500:
            flush()
            if n_docs % 20000 == 0:
                print(f"  {n_docs} Dokumente | train {counts['train'] / 1e6:.1f} M Tokens", flush=True)
    if batch:
        flush()
    for f in out.values():
        f.close()
    print(f"Fertig: {n_docs} Dokumente | train {counts['train'] / 1e6:.1f} M Tokens | val {counts['val'] / 1e6:.2f} M Tokens "
          f"| Ø {(counts['train'] + counts['val']) / max(n_docs, 1):.0f} Tokens/Dokument")


if __name__ == "__main__":
    main()
