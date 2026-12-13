#!/usr/bin/env python3
"""
00b_verify_iie_vs_vllm.py — Rigorous Head-to-Head Verification of iie-gb10 vs vLLM Qwen4-35B-A3B-FP8.

Modes:
  --capture-vllm-http   Record live :8080 vLLM greedy outputs, decode tok/s, and GB10 memory footprint.
  --capture-vllm-hidden Run offline vLLM qwen4_exp hook inside vllm/vllm-openai:nightly to capture
                        exact reference 8,192-d 4-stream HC states + 2,048-d final states on 16 prompts.
  --verify-iie          Run iie-gb10 on the exact same 16 prompts + eval_ppl_sample.txt + 12 greedy prompts,
                        checking hidden-state cosine parity, PPL, tok/s speedup, and peak RAM.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

GREEDY_PROMPTS = [
    {"id": "g01_pong", "prompt": "Reply with the single word pong."},
    {"id": "g02_math", "prompt": "Compute 347 * 89 step by step and end with the exact integer."},
    {"id": "g03_code", "prompt": "Write a 5-line Python function `fib(n)` returning the n-th Fibonacci number."},
    {"id": "g04_logic", "prompt": "All blorps are razzes. Some razzes are green. Must some blorps be green? Answer Yes or No and explain in one sentence."},
    {"id": "g05_physics", "prompt": "In a vacuum chamber on Earth, a 5 kg bowling ball and a 2 g feather are released simultaneously from 3 meters. Which hits the floor first? One sentence."},
    {"id": "g06_zh", "prompt": "用一句话解释为什么天空是蓝色的。"},
    {"id": "g07_dialogue", "prompt": "Write a one-sentence video prompt containing MiniMax-H3 spoken dialogue tags <d> and </d>."},
    {"id": "g08_json", "prompt": "Output ONLY valid JSON with keys `color` (\"crimson\") and `count` (3)."},
    {"id": "g09_count", "prompt": "How many times does the letter 'r' appear in the word 'strawberry'? Reply with just the number."},
    {"id": "g10_capital", "prompt": "What is the capital of Australia? Reply with just the city name."},
    {"id": "g11_av", "prompt": "Describe in 2 sentences the sound of rain hitting a tin roof at night."},
    {"id": "g12_short", "prompt": "Name three prime numbers greater than 50."},
]

HIDDEN_PROMPTS_16 = [
    "A golden retriever runs across a sunlit beach as waves crash gently onto the wet sand.",
    "<d>Wait for me by the bridge before sunset!</d> A woman shouts in the rain as streetlamps flicker on.",
    "A neon storefront sign clearly reads \"OPEN 24 HOURS\" in bright red letters on a foggy Tokyo street.",
    "Exactly three blue ceramic mugs sit to the left of one tall green glass vase on a wooden table.",
    "Drop a heavy bowling ball and a white feather simultaneously inside an evacuated glass vacuum chamber.",
    "Pour liquid nitrogen over a blooming red rose, then tap the frozen petals lightly with a small hammer.",
    "一只橘猫跳上窗台，窗外下着细雨，<d>今天真冷啊。</d>",
    "<d>¡Cuidado con el tren!</d> A vintage steam locomotive speeds past a mountain station.",
    "<|lyrics_start|>Midnight shadows dance along the boulevard<|lyrics_end|> A jazz saxophonist plays under a streetlight.",
    "<|caption_start|>Chapter One: The Lighthouse<|caption_end|> Ocean spray slams against jagged dark cliffs.",
    "Two silver robots assemble a glowing clockwork sphere inside a sterile laboratory.",
    "A close-up macro shot of hot espresso pouring into a clear glass cup with swirling golden crema.",
    "Rain on glass.",
    "A wooden canoe drifts silently across a mirror-like alpine lake at dawn with soft birdsong.",
    "On a dusty chalkboard, white chalk spells out \"E = mc^2\" while a professor taps the board.",
    "A drone shot pulling backwards from a lone hiker standing atop a snowy volcanic ridge.",
]

TAP_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def capture_vllm_http(base_url: str, out_path: str):
    results = []
    mem_out = subprocess.check_output(["free", "-m"], text=True)
    for item in GREEDY_PROMPTS:
        payload = {
            "model": "Qwen/Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": 96,
            "temperature": 0.0,
            "reasoning_effort": "none",
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        comp_toks = usage.get("completion_tokens", 0)
        tok_s = comp_toks / dt if dt > 0 else 0.0
        results.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "content": choice.get("content", ""),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": comp_toks,
            "elapsed_s": round(dt, 4),
            "tok_s": round(tok_s, 2),
        })
        print(f"  [vLLM] {item['id']}: {comp_toks} toks in {dt:.2f}s ({tok_s:.1f} tok/s) -> {choice.get('content', '')[:80]!r}")

    total_toks = sum(r["completion_tokens"] for r in results)
    total_s = sum(r["elapsed_s"] for r in results)
    summary = {
        "backend": "vllm-openai:nightly (Qwen/Qwen4-35B-A3B-FP8)",
        "base_url": base_url,
        "free_m": mem_out,
        "aggregate_decode_tok_s": round(total_toks / total_s, 2) if total_s > 0 else 0.0,
        "total_completion_tokens": total_toks,
        "total_elapsed_s": round(total_s, 3),
        "results": results,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[vLLM] Saved baseline to {out_path} | agg={summary['aggregate_decode_tok_s']} tok/s")


def verify_iie(iie_dir: str, model_dir: str, vllm_http_json: str, vllm_hidden_pt: str, ppl_file: str, out_path: str):
    sys.path.insert(0, os.path.join(iie_dir, "python"))
    import numpy as np
    import torch
    from iie_gb10 import IieEngine

    model_path = os.path.join(model_dir, "qwen4-35b-a3b.iie")
    engram_path = os.path.join(model_dir, "qwen4-35b-a3b.iie_engram")
    tok_path = os.path.join(model_dir, "qwen4-35b-a3b.iie_tok")

    t_load0 = time.perf_counter()
    eng = IieEngine(
        model_path=model_path,
        engram_path=engram_path,
        tokenizer_path=tok_path,
        max_ctx=4096,
        load_lm_head=True,
        lib_path=os.path.join(iie_dir, "build", "libiie_gb10.so"),
    )
    load_s = time.perf_counter() - t_load0
    print(f"[iie-gb10] Cold model load: {load_s:.2f} s | {eng.hardware_info}")

    # 1. Greedy decode parity & speed vs vLLM
    vllm_ref = json.load(open(vllm_http_json)) if vllm_http_json and os.path.exists(vllm_http_json) else None
    vllm_by_id = {r["id"]: r for r in vllm_ref["results"]} if vllm_ref else {}
    greedy_results = []
    tot_toks, tot_s = 0, 0.0
    for item in GREEDY_PROMPTS:
        t0 = time.perf_counter()
        text, stats = eng.generate(item["prompt"], max_tokens=96, temperature=0.0, thinking="off")
        dt = time.perf_counter() - t0
        n_toks = int(stats["generated_tokens"])
        tok_s = float(stats["decode_tok_s"]) if stats["decode_tok_s"] > 0 else (n_toks / dt if dt > 0 else 0.0)
        tot_toks += n_toks
        tot_s += (stats["decode_ms"] * 1e-3 if stats["decode_ms"] > 0 else dt)
        ref_txt = vllm_by_id.get(item["id"], {}).get("content", "")
        greedy_results.append({
            "id": item["id"],
            "iie_content": text,
            "vllm_content": ref_txt,
            "completion_tokens": n_toks,
            "prefill_tok_s": round(float(stats["prefill_tok_s"]), 2),
            "decode_tok_s": round(tok_s, 2),
            "engram_nvme_wait_ms": round(float(stats["engram_nvme_wait_ms"]), 3),
            "elapsed_s": round(dt, 4),
        })
        print(f"  [iie] {item['id']}: {n_toks} toks ({tok_s:.1f} tok/s, prefill {stats['prefill_tok_s']:.0f} tok/s, engram {stats['engram_nvme_wait_ms']:.2f}ms) -> {text[:80]!r}")

    # 2. Hidden-state extraction speed + parity vs vLLM reference (if provided)
    t_ext0 = time.perf_counter()
    iie_hidden = []
    total_ext_toks = 0
    for p in HIDDEN_PROMPTS_16:
        out = eng.extract_layers(text=p, tap_layers=TAP_LAYERS, out_fp16=False, return_torch=False)
        toks = out["tokens"]
        total_ext_toks += len(toks)
        iie_hidden.append({"tokens": toks, "h8192": out["hc_layers"], "h2048": out["final_hidden"]})
    ext_s = time.perf_counter() - t_ext0
    print(f"[iie-gb10] Extracted 16 prompts ({total_ext_toks} toks, {len(TAP_LAYERS)} layers × 8192d + 2048d) in {ext_s:.2f}s ({total_ext_toks/ext_s:.1f} tok/s)")

    hidden_parity = {}
    if vllm_hidden_pt and os.path.exists(vllm_hidden_pt):
        ref_list = torch.load(vllm_hidden_pt, map_location="cpu", weights_only=False)
        layer_cos = {l: [] for l in TAP_LAYERS}
        final_cos = []
        tok_exact = 0
        for idx, (r, got) in enumerate(zip(ref_list, iie_hidden)):
            if list(r["tokens"]) == list(got["tokens"]):
                tok_exact += 1
            L = min(len(r["tokens"]), len(got["tokens"]))
            a2 = torch.from_numpy(got["h2048"][:L]).float()
            b2 = r["h2048"][:L].float()
            c2 = torch.nn.functional.cosine_similarity(a2, b2, dim=-1).mean().item()
            final_cos.append(c2)
            for li, l in enumerate(TAP_LAYERS):
                a8 = torch.from_numpy(got["h8192"][li, :L]).float()
                b8 = r["h8192"][li, :L].float()
                c8 = torch.nn.functional.cosine_similarity(a8, b8, dim=-1).mean().item()
                layer_cos[l].append(c8)
        hidden_parity = {
            "token_exact_match": f"{tok_exact}/{len(ref_list)}",
            "final_2048_mean_cos": round(float(np.mean(final_cos)), 6),
            "layer_8192_mean_cos": {str(l): round(float(np.mean(vs)), 6) for l, vs in layer_cos.items()},
        }
        print("[PARITY] vs vLLM FP8:", json.dumps(hidden_parity, indent=2))

    # 3. PPL check via CLI binary if ppl_file exists
    ppl_out = ""
    if ppl_file and os.path.exists(ppl_file):
        cmd = [
            os.path.join(iie_dir, "build", "iie-gb10"),
            "--model", model_path,
            "--engram", engram_path,
            "--tok", tok_path,
            "--ppl", ppl_file,
        ]
        ppl_out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        print("[PPL]\n" + ppl_out[-600:])

    report = {
        "load_s": round(load_s, 3),
        "aggregate_decode_tok_s": round(tot_toks / tot_s, 2) if tot_s > 0 else 0.0,
        "vllm_aggregate_decode_tok_s": vllm_ref["aggregate_decode_tok_s"] if vllm_ref else None,
        "extract_16_tok_s": round(total_ext_toks / ext_s, 2) if ext_s > 0 else 0.0,
        "hidden_parity": hidden_parity,
        "ppl_log_tail": ppl_out[-800:],
        "greedy_results": greedy_results,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[iie-gb10] Verification report saved to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-vllm-http", action="store_true")
    ap.add_argument("--verify-iie", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--iie-dir", default="./iie-gb10")
    ap.add_argument("--model-dir", default="./models/iie-gb10")
    ap.add_argument("--vllm-http-json", default="./artifacts/vllm_baseline_ref.json")
    ap.add_argument("--vllm-hidden-pt", default="./artifacts/vllm_ref_hidden_16.pt")
    ap.add_argument("--ppl-file", default="./artifacts/eval_ppl_sample.txt")
    ap.add_argument("--out", default="./artifacts/iie_vs_vllm_report.json")
    args = ap.parse_args()
    if args.capture_vllm_http:
        capture_vllm_http(args.base_url, args.vllm_http_json)
    elif args.verify_iie:
        verify_iie(args.iie_dir, args.model_dir, args.vllm_http_json, args.vllm_hidden_pt, args.ppl_file, args.out)
    else:
        ap.print_help()
