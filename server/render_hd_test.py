#!/usr/bin/env python3
"""render_hd_test.py — Submit a single HD/1080p clip to live co-resident `:8092` hyperbridge-h3.service,
verify live `:8080` iie-gb10 co-residency, and save MP4 + filmstrip + JSON telemetry."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent


def _req(url: str, payload: dict | None = None, timeout: int = 60) -> tuple[int, bytes, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    r = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, resp.read(), dict(resp.headers)


def _mem_avail_gib() -> tuple[float, float]:
    out = subprocess.check_output(["free", "-b"], text=True)
    for line in out.splitlines():
        if line.startswith("Mem:"):
            parts = line.split()
            used = int(parts[2]) / (1024**3)
            avail = int(parts[6]) / (1024**3)
            return round(used, 2), round(avail, 2)
    return 0.0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h3-url", default=os.environ.get("HYPERBRIDGE_URL", "http://127.0.0.1:8092"))
    ap.add_argument("--iie-url", default=os.environ.get("IIE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--clip-id", default="gold-01-got-wall-single-5s")
    ap.add_argument("--size", default="1280x704")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--preset", default="fast_lt2pct")
    ap.add_argument("--mode", default="fl2va")
    ap.add_argument("--bridge", default="faithful")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "hd_showcase_live")
    args = ap.parse_args()

    gold = {
        r["id"]: r
        for r in [json.loads(l) for l in (REPO_ROOT / "data" / "gold_eval_6.jsonl").read_text().splitlines() if l.strip()]
    }
    rec = gold[args.clip_id]
    stills = list((REPO_ROOT / "data" / "gold_stills").glob(f"{args.clip_id}.*"))
    assert stills, f"No still found for {args.clip_id}"
    still_path = str(stills[0])

    clip_seed = 2026 + zlib.crc32(args.clip_id.encode("utf-8")) % 100000
    payload = {
        "prompt": rec["prompt"],
        "mode": args.mode,
        "bridge": args.bridge,
        "size": args.size,
        "seconds": args.seconds,
        "quality_preset": args.preset,
        "image_path": still_path,
        "seed": clip_seed,
    }
    used0, avail0 = _mem_avail_gib()
    print(f"[hd] Pre-submit RAM: used={used0} GiB, avail={avail0} GiB | clip={args.clip_id} | size={args.size} | dur={args.seconds}s | seed={clip_seed}", flush=True)

    code, raw, _ = _req(f"{args.h3_url}/v1/videos", payload)
    assert code == 201, f"Expected 201, got {code}: {raw}"
    job = json.loads(raw)
    jid = job["id"]
    print(f"[hd] Submitted job {jid} ({args.tag})...", flush=True)

    min_avail_gib = avail0
    max_used_gib = used0
    t_start = time.perf_counter()
    last_log = 0.0
    while True:
        time.sleep(5.0)
        u, a = _mem_avail_gib()
        max_used_gib = max(max_used_gib, u)
        min_avail_gib = min(min_avail_gib, a)
        _, raw_st, _ = _req(f"{args.h3_url}/v1/videos/{jid}")
        st = json.loads(raw_st)
        el = time.perf_counter() - t_start
        if el - last_log >= 60.0 or st["status"] in ("completed", "failed"):
            print(f"[hd] t={el:6.1f}s | status={st['status']} | stage={st.get('stage')} | RAM used={u:.1f}GiB avail={a:.1f}GiB (min_avail={min_avail_gib:.1f}GiB)", flush=True)
            last_log = el
        if st["status"] in ("completed", "failed"):
            if st["status"] != "completed":
                raise RuntimeError(f"Job {jid} failed: {st.get('error')}")
            break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = args.out_dir / f"{args.tag}.mp4"
    strip_path = args.out_dir / f"{args.tag}_strip.png"
    meta_path = args.out_dir / f"{args.tag}_meta.json"

    _, mp4_bytes, hdrs = _req(f"{args.h3_url}/v1/videos/{jid}/content?variant=video", timeout=180)
    mp4_path.write_bytes(mp4_bytes)
    _, strip_bytes, _ = _req(f"{args.h3_url}/v1/videos/{jid}/content?variant=strip", timeout=60)
    strip_path.write_bytes(strip_bytes)

    # Verify live :8080 Qwen4 chat immediately post-render
    _, chat_raw, _ = _req(
        f"{args.iie_url}/v1/chat/completions",
        {
            "model": "Qwen/Qwen4-35B-A3B",
            "reasoning_effort": "none",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": f"Reply with one word: {args.size}"}],
        },
    )
    chat_obj = json.loads(chat_raw)
    chat_reply = chat_obj["choices"][0]["message"]["content"]
    chat_timings = chat_obj.get("timings", {})

    meta = {
        "tag": args.tag,
        "job_id": jid,
        "clip_id": args.clip_id,
        "size": args.size,
        "seconds": args.seconds,
        "preset": args.preset,
        "mode": args.mode,
        "seed": clip_seed,
        "timings": st.get("timings", {}),
        "mp4_bytes": len(mp4_bytes),
        "sha256": hdrs.get("X-SHA256", ""),
        "peak_ram_used_gib": max_used_gib,
        "min_ram_avail_gib": min_avail_gib,
        "post_render_iie_chat_reply": chat_reply,
        "post_render_iie_chat_timings": chat_timings,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[hd] DONE {args.tag}: {mp4_path} ({len(mp4_bytes)/1e6:.2f} MB) | timings={meta['timings']} | min_avail_ram={min_avail_gib}GiB | :8080 chat='{chat_reply}'", flush=True)


if __name__ == "__main__":
    main()
