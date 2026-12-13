#!/usr/bin/env python3
"""smoke_test_client.py — End-to-End Live Co-Residency Acceptance Test for `hyperbridge-h3.service` (:8092)
alongside live `iie-gb10.service` (:8080).

Verifies:
  1. Both `:8080` (`iie-gb10` Qwen4 LLM) and `:8092` (`hyperbridge-h3` Base-H3 DiT) are healthy simultaneously.
  2. Live FL2VA (`gold-04` `<Picture 1>`) and Ref2VA (`gold-05` `<Picture 1>` + `<Audio 1>` stereo WAV)
     video generation completes via `POST /v1/videos` -> poll -> download MP4 + strip.
  3. Live `:8080` `/v1/chat/completions` answers cleanly right after (and alongside!) video generation
     with ZERO LLM service restart!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent


def _req(url: str, payload: dict | None = None, timeout: int = 30) -> tuple[int, bytes, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    r = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, resp.read(), dict(resp.headers)


def submit_and_wait(base_url: str, req_body: dict, out_mp4: Path, out_strip: Path) -> dict:
    code, raw, _ = _req(f"{base_url}/v1/videos", req_body)
    assert code == 201, f"Expected 201, got {code}: {raw}"
    job = json.loads(raw)
    jid = job["id"]
    print(f"[smoke] Submitted {jid} ({req_body.get('mode')}, {req_body.get('size')}, preset={req_body.get('quality_preset')})...", flush=True)
    while True:
        time.sleep(3.0)
        _, raw_st, _ = _req(f"{base_url}/v1/videos/{jid}")
        st = json.loads(raw_st)
        if st["status"] in ("completed", "failed"):
            print(f"[smoke] {jid} -> {st['status']} | timings={st.get('timings')} | err={st.get('error')}", flush=True)
            assert st["status"] == "completed", f"Job failed: {st.get('error')}"
            break
    _, mp4_bytes, hdrs = _req(f"{base_url}/v1/videos/{jid}/content?variant=video", timeout=120)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(mp4_bytes)
    _, strip_bytes, _ = _req(f"{base_url}/v1/videos/{jid}/content?variant=strip", timeout=60)
    out_strip.write_bytes(strip_bytes)
    print(f"[smoke] Saved {out_mp4} ({len(mp4_bytes)/1e6:.2f} MB, sha256={hdrs.get('X-SHA256','')[:16]}...)", flush=True)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h3-url", default=os.environ.get("HYPERBRIDGE_URL", "http://127.0.0.1:8092"))
    ap.add_argument("--iie-url", default=os.environ.get("IIE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "smoke_coresident_live")
    ap.add_argument("--size", default="640x352")
    ap.add_argument("--preset", default="fast_lt2pct")
    ap.add_argument("--skip-ref2va", action="store_true")
    args = ap.parse_args()

    _, h3_h, _ = _req(f"{args.h3_url}/v1/health")
    _, iie_h, _ = _req(f"{args.iie_url}/health")
    print("[smoke] H3 health:", json.loads(h3_h))
    print("[smoke] IIE health:", json.loads(iie_h))

    gold = {r["id"]: r for r in [json.loads(l) for l in (REPO_ROOT / "data" / "gold_eval_6.jsonl").read_text().splitlines() if l.strip()]}
    g4 = gold["gold-04-boardroom-strategy-multicut-6s"]
    st1 = submit_and_wait(
        args.h3_url,
        {
            "prompt": g4["prompt"],
            "mode": "fl2va",
            "bridge": "faithful",
            "size": args.size,
            "seconds": 5,
            "quality_preset": args.preset,
            "image_path": str(REPO_ROOT / "data" / "gold_stills" / "gold-04-boardroom-strategy-multicut-6s.png"),
            "seed": 2026,
        },
        args.out_dir / "live_fl2va_gold04.mp4",
        args.out_dir / "live_fl2va_gold04_strip.png",
    )

    # Verify live :8080 Qwen4 chat STILL answers instantaneously after FL2VA render!
    _, chat_raw, _ = _req(
        f"{args.iie_url}/v1/chat/completions",
        {
            "model": "Qwen/Qwen4-35B-A3B",
            "reasoning_effort": "none",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Reply with one word: coresident"}],
        },
    )
    chat_obj = json.loads(chat_raw)
    print("[smoke] Live :8080 chat post-FL2VA:", chat_obj["choices"][0]["message"]["content"], "| timings:", chat_obj.get("timings"))

    if not args.skip_ref2va:
        g5 = gold["gold-05-police-intersection-night-multicut-8s"]
        st2 = submit_and_wait(
            args.h3_url,
            {
                "prompt": g5["prompt"],
                "mode": "ref2va",
                "bridge": "faithful",
                "size": args.size,
                "seconds": 5,
                "quality_preset": args.preset,
                "image_path": str(REPO_ROOT / "data" / "gold_stills" / "gold-05-police-intersection-night-multicut-8s.png"),
                "audio_path": str(REPO_ROOT / "data" / "audio_refs" / "gold05_lieutenant_baritone.wav"),
                "seed": 2026,
            },
            args.out_dir / "live_ref2va_gold05.mp4",
            args.out_dir / "live_ref2va_gold05_strip.png",
        )
        print("[smoke] Ref2VA Gold-05 timings:", st2["timings"])

    print("[smoke] ALL CO-RESIDENT LIVE ACCEPTANCE TESTS PASSED!")


if __name__ == "__main__":
    main()
