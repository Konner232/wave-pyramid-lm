# -*- coding: utf-8 -*-
"""
Lädt deutsche Wikipedia (wikimedia/wikipedia, 20231101.de, Parquet) und schreibt reinen Text.
Jeder Artikel endet mit der Trennzeile <<<DOC>>> (ganze Artikel bleiben zusammen).

  python download_dewiki.py --shards 2                                  # normale Daten -> data/raw
  python download_dewiki.py --shards 10 --min_chars 12000 --out raw_long # nur lange Artikel
"""
import argparse
import json
import os
import urllib.request

import pyarrow.parquet as pq

BASE = "https://huggingface.co"
TREE = f"{BASE}/api/datasets/wikimedia/wikipedia/tree/main/20231101.de"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--min_chars", type=int, default=300)
    ap.add_argument("--out", default="raw")
    args = ap.parse_args()
    raw = os.path.join(HERE, "data", args.out)
    os.makedirs(raw, exist_ok=True)

    with urllib.request.urlopen(TREE, timeout=60) as r:
        files = sorted(f["path"] for f in json.loads(r.read()) if f["path"].endswith(".parquet"))
    print(f"{len(files)} Shards verfügbar, lade {args.shards}.", flush=True)

    total = 0
    for path in files[: args.shards]:
        name = os.path.basename(path)
        pq_path = os.path.join(HERE, "data", name)
        txt_path = os.path.join(raw, name.replace(".parquet", ".txt"))
        if os.path.exists(txt_path):
            print("vorhanden:", txt_path)
            continue
        if not os.path.exists(pq_path):
            urllib.request.urlretrieve(f"{BASE}/datasets/wikimedia/wikipedia/resolve/main/{path}", pq_path)
        table = pq.read_table(pq_path, columns=["title", "text"])
        n = 0
        with open(txt_path, "w", encoding="utf-8") as f:
            for title, text in zip(table.column("title").to_pylist(), table.column("text").to_pylist()):
                if text and len(text) > args.min_chars:
                    f.write(f"{title}\n{text.strip()}\n<<<DOC>>>\n")
                    n += 1
        os.remove(pq_path)
        total += n
        print(f"{name}: {n} Artikel (gesamt {total})", flush=True)


if __name__ == "__main__":
    main()
