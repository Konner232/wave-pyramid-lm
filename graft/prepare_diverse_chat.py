# -*- coding: utf-8 -*-
"""
Lädt ~3.000 einzigartige, hochdiverse Trainings-Dialoge (Deutsch, Mathe/GSM8K, Python-Code)
über die schnelle HuggingFace Datasets-API in `data_diverse_chat.jsonl` (~3 MB, < 20 Sek.).
Damit lernt WaveQwen3-4B-Hybrid echtes Rechnen, Coden & Antworten OHNE Auswendiglernen!
"""
import json
import os
import random
import requests

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_diverse_chat.jsonl")


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int = 1000):
    rows = []
    offset = 0
    while offset < max_rows:
        length = min(100, max_rows - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        try:
            r = requests.get(url, timeout=20)
            if r.status_code != 200:
                print(f"  [{dataset}] HTTP {r.status_code} bei offset={offset}, stoppe.")
                break
            batch = r.json().get("rows", [])
            if not batch:
                break
            rows.extend(x["row"] for x in batch)
            offset += len(batch)
        except Exception as e:
            print(f"  [{dataset}] Fehler: {e}")
            break
    print(f"  -> {dataset}: {len(rows)} Beispiele geladen")
    return rows


def main():
    items = []

    # 1) GSM8K: Echte Schritt-für-Schritt-Mathe & Textaufgaben (1.000 einzigartige Aufgaben)
    for r in fetch_hf_rows("openai/gsm8k", "main", "train", max_rows=1000):
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        if q and a:
            items.append({"user": q, "assistant": a, "src": "gsm8k"})

    # 2) Deutsch: Echte deutsche Instruktionen & Antworten (1.000 einzigartige Beispiele)
    de_rows = fetch_hf_rows("FreedomIntelligence/alpaca-gpt4-deutsch", "default", "train", max_rows=1000)
    for r in de_rows:
        conv = r.get("conversations")
        if isinstance(conv, list) and len(conv) >= 2:
            u = (conv[0].get("value") or "").strip()
            a = (conv[1].get("value") or "").strip()
            if u and a:
                items.append({"user": u, "assistant": a, "src": "alpaca_de"})
        else:
            ins = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if ins and out:
                u = f"{ins}\n{inp}".strip() if inp else ins
                items.append({"user": u, "assistant": out, "src": "alpaca_de"})

    # 3) Python-Code: Echte Programmieraufgaben (1.000 einzigartige Beispiele)
    for r in fetch_hf_rows("iamtarun/python_code_instructions_18k_alpaca", "default", "train", max_rows=1000):
        ins = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if ins and out:
            u = f"{ins}\n{inp}".strip() if inp else ins
            items.append({"user": u, "assistant": out, "src": "python_code"})

    # 4) Synthetische deutsche Alltags-Rechenaufgaben (Geschwindigkeit, Prozent, Dreisatz, Zeit)
    rng = random.Random(42)
    for _ in range(400):
        kind = rng.choice(["speed", "percent", "time", "area"])
        if kind == "speed":
            mins = rng.choice([15, 20, 24, 30, 36, 40, 45, 48, 50, 75, 90, 120])
            km = rng.randint(12, 240)
            hrs = mins / 60.0
            v = km / hrs
            items.append({
                "user": f"Wie schnell fährt ein Auto im Schnitt, wenn es in {mins} Minuten {km} Kilometer zurücklegt?",
                "assistant": (
                    f"1. Zeit in Stunden umrechnen: {mins} Minuten / 60 = {hrs:.4g} Stunden.\n"
                    f"2. Durchschnittsgeschwindigkeit = Strecke / Zeit = {km} km / {hrs:.4g} h = {v:.2f} km/h.\n\n"
                    f"Antwort: Das Auto fährt im Schnitt **{v:.2f} km/h**."
                ),
                "src": "de_math",
            })
        elif kind == "percent":
            price = rng.randint(20, 500)
            pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 40])
            disc = price * pct / 100.0
            final = price - disc
            items.append({
                "user": f"Ein Artikel kostet {price} Euro und wird um {pct} % reduziert. Wie hoch ist der neue Preis?",
                "assistant": (
                    f"1. Rabatt berechnen: {pct} % von {price} € = {price} × {pct/100:.2f} = {disc:.2f} €.\n"
                    f"2. Neuer Preis: {price} € − {disc:.2f} € = **{final:.2f} €**."
                ),
                "src": "de_math",
            })
        elif kind == "time":
            km = rng.randint(30, 450)
            v = rng.choice([50, 60, 75, 80, 90, 100, 120, 150])
            hrs = km / v
            mins = hrs * 60
            items.append({
                "user": f"Wie lange braucht ein Zug für {km} km bei einer Durchschnittsgeschwindigkeit von {v} km/h?",
                "assistant": (
                    f"Zeit = Strecke / Geschwindigkeit = {km} km / {v} km/h = {hrs:.2f} Stunden "
                    f"(ca. **{mins:.0f} Minuten**)."
                ),
                "src": "de_math",
            })
        else:
            a, b = rng.randint(3, 50), rng.randint(3, 50)
            items.append({
                "user": f"Berechne Fläche und Umfang eines Rechtecks mit den Seitenlängen {a} m und {b} m.",
                "assistant": (
                    f"- **Fläche:** {a} m × {b} m = **{a * b} m²**\n"
                    f"- **Umfang:** 2 × ({a} m + {b} m) = **{2 * (a + b)} m**"
                ),
                "src": "de_math",
            })

    rng.shuffle(items)
    with open(OUT, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"\nFertig! {len(items)} einzigartige Dialoge gespeichert in: {OUT}")


if __name__ == "__main__":
    main()
