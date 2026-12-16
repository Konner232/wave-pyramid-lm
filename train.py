# -*- coding: utf-8 -*-
"""
Gemeinsames Trainingsskript – beide Modelle bekommen exakt dieselben Daten,
dieselbe Batchgröße und dasselbe ZEIT-Budget (fairer Vergleich pro Rechenleistung).

Beispiele:
  python train.py --model wave        --hours 8
  python train.py --model transformer --hours 8
  python train.py --model wave --smoke          (2-Minuten-Funktionstest)
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
from tokenizers import ByteLevelBPETokenizer

from model_transformer import GPT, GPTConfig
from model_wave import WaveConfig, WavePyramidLM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PROMPTS = [
    "Die Hauptstadt von Frankreich ist",
    "Ein Transistor ist ein",
    "Wenn man Wasser auf 100 Grad erhitzt,",
    "Die Photosynthese ist ein Prozess, bei dem",
    "Der Grund dafür, dass Metalle Strom leiten, ist",
]


def get_batch(data, B, T, device):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, val, B, T, device, iters):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(val, B, T, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def generate(model, tok, prompt, T, device, n=40, temp=0.8, top_k=40):
    model.eval()
    idx = torch.tensor([tok.encode(prompt).ids], device=device)
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(idx[:, -T:])
        logits = logits[:, -1].float() / temp
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        idx = torch.cat([idx, torch.multinomial(torch.softmax(logits, -1), 1)], dim=1)
    model.train()
    return tok.decode(idx[0].tolist())


LONG_DIL = (1, 3, 9, 27, 81, 243, 729, 2187, 6561, 1, 3, 9)


@torch.no_grad()
def position_bins(model, val, B, T, device, iters=30, bins=8):
    """Loss getrennt nach Position im Text: zeigt, ob weit zurückliegender Kontext genutzt wird."""
    model.eval()
    acc = torch.zeros(bins, device=device)
    for _ in range(iters):
        x, y = get_batch(val, B, T, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        l = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")  # (B,T)
        acc += l.view(B, bins, T // bins).mean(dim=(0, 2))
    model.train()
    return (acc / iters).tolist()


def build(name, vocab, T, size, long=False):
    if name == "transformer_rope":
        return GPT(GPTConfig(vocab_size=vocab, block_size=T, rope=True))
    if name == "hybrid_gdn":
        from model_gdn import GDNConfig, GatedDeltaNetHybridLM
        return GatedDeltaNetHybridLM(GDNConfig(vocab_size=vocab, block_size=T))
    if name == "hybrid_triton":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=3.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_triton=True))
    if name == "hybrid_mera_triton":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=2.5,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_mera_entangler=True, use_swiglu=True, use_triton=True))
    if name == "hybrid_mera_swiglu":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=2.5,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_mera_entangler=True, use_swiglu=True))
    if name == "hybrid_mera":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=2.5,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_mera_entangler=True))
    if name == "hybrid_unitary":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=3.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_unitary_gate=True))
    if name == "hybrid_born":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=3.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_born_readout=True))
    if name == "hybrid_v2":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=2.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_qkv_resonance=True, use_swiglu=True))
    if name == "hybrid_qkv":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=2.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_qkv_resonance=True))
    if name == "hybrid_swiglu":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=3.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_swiglu=True))
    if name == "hybrid_standing":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, mlp_mult=2.0,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8),
                                        attn_rope=True, use_standing_wave=True))
    if name == "hybrid_rope":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8), attn_rope=True))
    if name == "hybrid":
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T,
                                        dilations=(1, 3, 9, 27, 81, 243, 729, 2187, 6561), attn_after=(4, 8)))
    if name == "wave" and long:
        return WavePyramidLM(WaveConfig(vocab_size=vocab, block_size=T, dilations=LONG_DIL))
    if name == "wave":
        if size == "small":
            cfg = WaveConfig(vocab_size=vocab, d_wave=192, n_heads=4, levels=6, n_pyramids=1, block_size=T)
        else:
            cfg = WaveConfig(vocab_size=vocab, block_size=T)
        return WavePyramidLM(cfg)
    if size == "small":
        cfg = GPTConfig(vocab_size=vocab, n_embd=384, n_head=6, n_layer=4, block_size=T)
    else:
        cfg = GPTConfig(vocab_size=vocab, block_size=T)
    return GPT(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["wave", "transformer", "hybrid", "transformer_rope", "hybrid_rope",
                                        "hybrid_qkv", "hybrid_swiglu", "hybrid_standing", "hybrid_v2",
                                        "hybrid_mera", "hybrid_unitary", "hybrid_born", "hybrid_mera_swiglu",
                                        "hybrid_triton", "hybrid_mera_triton", "hybrid_gdn"], required=True)
    ap.add_argument("--data", default="", help="Unterordner von data/ mit train.bin/val.bin (z.B. long)")
    ap.add_argument("--long_len", type=int, default=4096)
    ap.add_argument("--tag", default="", help="Zusatz im Laufnamen")
    ap.add_argument("--size", choices=["small", "base"], default="base")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--long", action="store_true", help="Langtext-Modus: 4096 Tokens pro Text")
    args = ap.parse_args()
    if args.smoke:
        args.hours, args.eval_every, args.size = 2 / 60, 25, "small"

    if args.long:
        args.block, args.batch = args.long_len, max(1, 8192 // args.long_len)
        args.accum = max(1, 32768 // (args.block * args.batch))
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    tok = ByteLevelBPETokenizer(os.path.join(DATA, "tokenizer", "vocab.json"), os.path.join(DATA, "tokenizer", "merges.txt"))
    vocab = tok.get_vocab_size()
    ddir = os.path.join(DATA, args.data) if args.data else DATA
    train = np.memmap(os.path.join(ddir, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(ddir, "val.bin"), dtype=np.uint16, mode="r")

    run = f"{args.model}_{args.size}" + (f"_long{args.block}" if args.long else "") + (f"_{args.tag}" if args.tag else "") + ("_smoke" if args.smoke else "")
    run_dir = os.path.join(HERE, "runs", run)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path = os.path.join(run_dir, "ckpt.pt")

    model = build(args.model, vocab, args.block, args.size, args.long).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    raw_model = model

    step, tokens_seen, elapsed_prev = 0, 0, 0.0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        raw_model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, tokens_seen, elapsed_prev = ck["step"], ck["tokens"], ck["elapsed"]
        print(f"Fortgesetzt bei Schritt {step}")
    if not args.no_compile:
        model = torch.compile(model)

    print(f"Modell: {run} | {n_params / 1e6:.1f} M Parameter | Train {len(train) / 1e6:.1f} M Tokens | Budget {args.hours:.2f} h")
    log_path = os.path.join(run_dir, "log.csv")
    new_log = not os.path.exists(log_path) or not args.resume
    logf = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "tokens", "hours", "train_loss", "val_loss", "val_ppl", "tok_per_s", "params"])

    budget = args.hours * 3600
    # Kompilier-Aufwärmschritt NICHT ins Zeitbudget rechnen (fairer Vergleich)
    xw, yw = get_batch(train, args.batch, args.block, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, lw = model(xw, yw)
    lw.backward()
    opt.zero_grad(set_to_none=True)
    evaluate(model, val, args.batch, args.block, device, 1)
    torch.cuda.synchronize()
    t0 = time.time()
    warmup = 200
    tok_per_step = args.batch * args.block * args.accum
    est_steps = None
    train_loss_ema = None

    while True:
        elapsed = elapsed_prev + time.time() - t0
        if elapsed >= budget:
            break
        # Cosine-LR über das Zeitbudget
        frac = elapsed / budget
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        for _ in range(args.accum):
            x, y = get_batch(train, args.batch, args.block, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += tok_per_step
        lv = loss.item()
        train_loss_ema = lv if train_loss_ema is None else 0.95 * train_loss_ema + 0.05 * lv

        if step % args.eval_every == 0:
            el = elapsed_prev + time.time() - t0
            vl = evaluate(model, val, args.batch, args.block, device, 10 if args.smoke else 40)
            tps = tokens_seen / max(el, 1e-6)
            log.writerow([step, tokens_seen, round(el / 3600, 3), round(train_loss_ema, 4), round(vl, 4), round(math.exp(vl), 2), int(tps), n_params])
            logf.flush()
            print(f"Schritt {step} | {tokens_seen / 1e6:.1f} M Tok | train {train_loss_ema:.3f} | val {vl:.3f} (PPL {math.exp(vl):.1f}) | {tps:,.0f} Tok/s")
            torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step, "tokens": tokens_seen,
                        "elapsed": el, "args": vars(args)}, ckpt_path)

    # Abschluss: Bewertung + Beispieltexte
    vl = evaluate(model, val, args.batch, args.block, device, 20 if args.smoke else 100)
    el = elapsed_prev + time.time() - t0
    log.writerow([step, tokens_seen, round(el / 3600, 3), round(train_loss_ema or 0, 4), round(vl, 4), round(math.exp(vl), 2), int(tokens_seen / el), n_params])
    logf.close()
    torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step, "tokens": tokens_seen,
                "elapsed": el, "args": vars(args)}, ckpt_path)
    pb = position_bins(model, val, args.batch, args.block, device, 10 if args.smoke else 40)
    with open(os.path.join(run_dir, "position_loss.csv"), "w", encoding="utf-8") as f:
        w = args.block // len(pb)
        f.write("von,bis,loss\n" + "".join(f"{i*w},{(i+1)*w},{v:.4f}\n" for i, v in enumerate(pb)))
    print("Loss nach Textposition:", " | ".join(f"{i*(args.block//len(pb))}+: {v:.3f}" for i, v in enumerate(pb)))
    with open(os.path.join(run_dir, "samples.txt"), "w", encoding="utf-8") as f:
        for p in PROMPTS:
            s = generate(raw_model, tok, p, args.block, device)
            f.write(s.replace("\n", " ") + "\n\n")
            print("»", s.replace("\n", " "))
    print(f"FERTIG {run}: val_loss {vl:.3f} | PPL {math.exp(vl):.1f} | {tokens_seen / 1e6:.1f} M Tokens")


if __name__ == "__main__":
    main()
