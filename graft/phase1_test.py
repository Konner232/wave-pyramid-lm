# -*- coding: utf-8 -*-
"""
Phase 1: 1-Layer-Machbarkeitstest für WaveQwen3-4B-Hybrid
=========================================================
1. Lädt Qwen/Qwen3-4B (4-Bit NF4 Basis -> nur ~2,6 GB VRAM, Browser & Discord bleiben flüssig!)
2. Ersetzt EINEN Attention-Layer (Layer 1, dilation=3) durch Konrads WaveAttentionAdapter (MERA + Triton)
3. Trainiert diesen einen Wellen-Layer für 250 Schritte auf echten deutschen Langtexten (MSE + Cosine-Loss)
4. Misst Cosine-Similarity, Peak-VRAM, Tempo und testet echte Chat-Antworten vor vs. nach dem Austausch!
"""
import glob
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave_qwen import WaveAttentionAdapter

MODEL_ID = "Qwen/Qwen3-4B"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw_long")
TEST_LAYER = 1
SEQ_LEN = 1024
STEPS = 250


def load_text_chunks(tokenizer, n_chunks=300, seq_len=SEQ_LEN):
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
    assert files, f"Keine Rohtexte in {RAW_DIR} gefunden!"
    chunks = []
    rng = random.Random(42)
    # Schnelles Sampling aus den ersten 3 Dateien (~1,3 GB Text)
    for fp in files[:3]:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            buf = f.read(6_000_000)
        parts = [p.strip() for p in buf.split("\n\n") if len(p.strip()) > 1500]
        rng.shuffle(parts)
        for p in parts:
            ids = tokenizer.encode(p, add_special_tokens=False)
            if len(ids) >= seq_len:
                chunks.append(torch.tensor(ids[:seq_len], dtype=torch.long))
            if len(chunks) >= n_chunks:
                return chunks
    return chunks


@torch.no_grad()
def quick_chat(model, tokenizer, prompt: str, max_new_tokens: int = 80) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        use_cache=False, pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    print(f"[Phase 1] Lade Tokenizer & {MODEL_ID} in 4-Bit NF4 (schont VRAM für Browser/Discord)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"[Phase 1] Modell geladen in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    prompt = "Erkläre in 2 kurzen Sätzen, warum der Himmel blau ist."
    orig_ans = quick_chat(model, tokenizer, prompt)
    print(f"\n[Original Qwen3-4B] Antwort: {orig_ans}\n")

    print("[Phase 1] Tokenisiere 260 deutsche Langtext-Blöcke (1024 Tokens)...")
    chunks = load_text_chunks(tokenizer, n_chunks=260, seq_len=SEQ_LEN)
    print(f"[Phase 1] {len(chunks)} Blöcke bereit.")

    # Original-Attention von Layer TEST_LAYER sichern & WaveAttentionAdapter anlegen
    target_layer = model.model.layers[TEST_LAYER]
    orig_attn = target_layer.self_attn
    wave_attn = WaveAttentionAdapter(
        hidden_size=model.config.hidden_size,
        dilation=3,
        n_heads=20,
        ctrl_rank=512,
        layer_idx=TEST_LAYER,
    ).to(device="cuda", dtype=torch.bfloat16)
    n_wave = sum(p.numel() for p in wave_attn.parameters())
    print(f"[Phase 1] WaveAttentionAdapter (Layer {TEST_LAYER}, dilation=3): {n_wave/1e6:.2f} M Parameter")

    # Hook fängt Eingabe (nach input_layernorm) und Ausgabe des Original-Attention-Layers ab
    captured = {}

    def hook_fn(mod, args, kwargs, output):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        captured["in"] = hs.detach()
        captured["out"] = output[0].detach()

    handle = orig_attn.register_forward_hook(hook_fn, with_kwargs=True)

    opt = torch.optim.AdamW(wave_attn.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-4)

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    wave_attn.train()
    for step in range(1, STEPS + 1):
        ids = chunks[(step - 1) % len(chunks)].unsqueeze(0).to("cuda")
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
        x_in = captured["in"]
        y_ref = captured["out"]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_pred, _ = wave_attn(x_in)
            mse = F.mse_loss(y_pred.float(), y_ref.float())
            cos = F.cosine_similarity(y_pred.float(), y_ref.float(), dim=-1).mean()
            loss = mse + (1.0 - cos)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wave_attn.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, 25, 50, 100, 150, 200, STEPS):
            print(f"  Schritt {step:3d}/{STEPS} | loss={loss.item():.4f} | mse={mse.item():.4f} | cosine={cos.item():.4f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    handle.remove()
    dt = time.time() - t_train
    print(f"\n[Phase 1] 1-Layer-Training fertig in {dt:.1f}s | Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    # Jetzt den echten Austausch testen!
    wave_attn.eval()
    target_layer.self_attn = wave_attn
    grafted_ans = quick_chat(model, tokenizer, prompt)
    print(f"\n[WaveQwen3-4B (Layer {TEST_LAYER} ersetzt)] Antwort: {grafted_ans}\n")


if __name__ == "__main__":
    main()
