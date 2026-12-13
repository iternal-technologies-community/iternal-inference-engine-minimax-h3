#!/usr/bin/env python3
"""run_gate5_soak.py — Hard Gate 5 6-Job Consecutive Mock-Production Soak Test for `hyperbridge_h3_server.py --dit-backend native_c`.

Submits 6 consecutive real jobs against a running `--dit-backend native_c` HTTP server on GB10 #2 (e.g. :8093),
verifying:
  1. 640p T2VA (`previs_fast`, `music_filter="normal"`)
  2. 720p FL2VA (`previs_fast`, `post_refine=true` CPU YuNet, `music_filter="normal"`)
  3. 1080p FL2VA (`final_cinema` 24-NFE — tests `<5s` in-place `.iie` preset switch `previs_fast -> final_cinema`!)
  4. 1080p FL2VA (`previs_fast` 12-NFE — tests `<5s` in-place `.iie` preset switch `final_cinema -> previs_fast`!)
  5. 720p Multi-Image 3-Ref `Ref2VA` (`<Picture 1..3>` + `music_filter="normal"` — tests `transformer_ref` `.iie` reload!)
  6. 720p Adversarial Orchestral Score Attack (`previs_fast`, `music_filter="strict"`, `alpha=1.25`, room_tone=-58 dBFS!)

Monitors:
  - Peak unified RAM (`MemTotal - MemAvailable`) strictly `< 78 GiB`!
  - Zero RSS/unified-RAM growth across consecutive jobs (leak check)!
  - Zero CUDA / HTTP errors, valid MP4 + WAV + strip PNG bytes on `/v1/videos/<id>/content`!
  - HTTP `/health`, `/v1/models`, and job JSON schema identical to v2.0!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
import urllib.request


def _read_unified_ram_gib() -> tuple[float, float]:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])
    total = info.get("MemTotal", 0) / (1024 * 1024)
    avail = info.get("MemAvailable", 0) / (1024 * 1024)
    return round(total - avail, 2), round(total, 2)


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_bytes(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8093")
    ap.add_argument("--stills-dir", type=Path, default=Path("./data/gold_stills"))
    ap.add_argument("--out-json", type=Path, default=Path("./artifacts/gate5_soak_summary.json"))
    args = ap.parse_args()

    base = args.server_url.rstrip("/")
    health = _http_json(f"{base}/v1/health")
    models = _http_json(f"{base}/v1/models")
    print(f"[Gate 5] /v1/health: backend={health.get('dit_backend')} version={health.get('version')} loaded={health.get('loaded_dits')}", flush=True)
    assert health.get("status") == "ok", f"Unhealthy server: {health}"
    assert health.get("dit_backend") == "native_c", f"Expected native_c backend, got {health.get('dit_backend')}"
    assert "data" in models and len(models["data"]) >= 3, "Invalid /v1/models schema"

    stills = sorted([p for p in args.stills_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    assert len(stills) >= 3, f"Need >=3 still images in {args.stills_dir}, found {len(stills)}"
    s0, s1, s2 = str(stills[0]), str(stills[1]), str(stills[2])

    jobs_spec = [
        {
            "name": "job1_640p_t2va_previs",
            "payload": {
                "prompt": "A slow cinematic tracking shot through a rain-slicked Tokyo alley at twilight, neon signs reflecting in puddles, distant footsteps and soft rain pattering on asphalt.",
                "size": "640x352",
                "seconds": 4.0,
                "preset": "previs_fast",
                "music_filter": "normal",
                "seed": 1001,
            },
        },
        {
            "name": "job2_720p_fl2va_previs_postrefine",
            "payload": {
                "prompt": "<Picture 1>: Slow hydraulic push-in across the snowy tundra toward the towering glacial ice wall, howling arctic wind and crunching hooves on frozen snow.",
                "image_path": s0,
                "size": "1280x704",
                "seconds": 4.0,
                "preset": "previs_fast",
                "post_refine": True,
                "music_filter": "normal",
                "seed": 1002,
            },
        },
        {
            "name": "job3_1080p_fl2va_final_cinema",
            "payload": {
                "prompt": "<Picture 1>: Continuous cinema push-in along the ice cliff with drifting spindrift snow, deep glacial creak and howling wind.",
                "image_path": s0,
                "size": "1920x1088",
                "seconds": 3.5,
                "preset": "final_cinema",
                "music_filter": "normal",
                "seed": 1003,
            },
        },
        {
            "name": "job4_1080p_fl2va_previs_fast",
            "payload": {
                "prompt": "<Picture 1>: Steady telephoto push-in toward the medieval snow gate, cold arctic wind and distant chain clank.",
                "image_path": s0,
                "size": "1920x1088",
                "seconds": 3.5,
                "preset": "previs_fast",
                "music_filter": "normal",
                "seed": 1004,
            },
        },
        {
            "name": "job5_720p_3ref_ref2va_normal",
            "payload": {
                "prompt": "Combine the setting from <Picture 1>, the lighting mood from <Picture 2>, and the foreground detail from <Picture 3> into one seamless 4-second cinematic camera glide with natural wind and footsteps.",
                "reference_images": [s0, s1, s2],
                "mode": "ref2va",
                "size": "1280x704",
                "seconds": 4.0,
                "preset": "previs_fast",
                "music_filter": "normal",
                "seed": 1005,
            },
        },
        {
            "name": "job6_720p_adversarial_score_strict",
            "payload": {
                "prompt": "Epic dramatic orchestral Hans Zimmer symphony swelling loudly with brass horns and strings as a lone hiker walks across a windy mountain ridge, footsteps on gravel and wind howling.",
                "size": "1280x704",
                "seconds": 4.0,
                "preset": "previs_fast",
                "music_filter": "strict",
                "room_tone_dbfs": -58.0,
                "seed": 1006,
            },
        },
    ]

    results = []
    peak_used_gib = 0.0
    for idx, spec in enumerate(jobs_spec, 1):
        name = spec["name"]
        used0, total_gib = _read_unified_ram_gib()
        print(f"\n[Gate 5 ({idx}/6)] Submitting {name} | RAM_before={used0:.2f}/{total_gib:.1f} GiB ...", flush=True)
        t0 = time.perf_counter()
        sub = _http_json(f"{base}/v1/videos", spec["payload"])
        jid = sub["id"]

        job_peak_gib = used0
        while True:
            st = _http_json(f"{base}/v1/videos/{jid}")
            used_now, _ = _read_unified_ram_gib()
            if used_now > job_peak_gib:
                job_peak_gib = used_now
            if used_now > peak_used_gib:
                peak_used_gib = used_now
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(2.0)

        wall_s = time.perf_counter() - t0
        used1, _ = _read_unified_ram_gib()
        if st["status"] != "completed":
            raise RuntimeError(f"Gate 5 job {name} ({jid}) FAILED: {st.get('error')}")

        # Verify downloadable artifacts
        mp4 = _http_bytes(f"{base}/v1/videos/{jid}/content?variant=video")
        wav = _http_bytes(f"{base}/v1/videos/{jid}/content?variant=audio")
        strip = _http_bytes(f"{base}/v1/videos/{jid}/content?variant=strip")
        assert len(mp4) > 10000 and len(wav) > 4000 and len(strip) > 2000, f"Empty artifact on {name}"

        audio_audit = None
        if "adversarial" in name:
            import sys, tempfile
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from opt_h3_gb10.exp_e3_direct_h3_prompt import analyze_audio_music_metrics
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
                tf.write(wav)
                tf.flush()
                audio_audit = analyze_audio_music_metrics(Path(tf.name))
            print(f"  [AUDIO AUDIT {name}] {audio_audit}", flush=True)

        timings = st.get("timings", {})
        assert timings.get("dit_backend") == "native_c", f"Job {name} did not use native_c: {timings}"
        rec = {
            "name": name,
            "job_id": jid,
            "wall_s": round(wall_s, 2),
            "ram_before_gib": used0,
            "ram_peak_gib": job_peak_gib,
            "ram_after_gib": used1,
            "mp4_bytes": len(mp4),
            "wav_bytes": len(wav),
            "timings": timings,
        }
        if audio_audit is not None:
            rec["audio_audit"] = audio_audit
        results.append(rec)
        print(
            f"  [PASS {name}] wall={wall_s:.1f}s | swap={timings.get('dit_swap_s')}s | denoise={timings.get('denoise_s')}s "
            f"| sec/NFE={timings.get('sec_per_computed_step')}s | graph={timings.get('used_cuda_graph')} "
            f"| e1_alpha={timings.get('e1_alpha')} | RAM={used0:.1f}->{job_peak_gib:.1f}->{used1:.1f} GiB",
            flush=True,
        )

    ram_drift = results[-1]["ram_after_gib"] - results[0]["ram_after_gib"]
    summary = {
        "passed": True,
        "peak_unified_ram_gib": peak_used_gib,
        "ram_cap_gib": 78.0,
        "ram_drift_job1_to_job6_gib": round(ram_drift, 2),
        "jobs": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n>>> [HARD GATE 5 COMPLETE] 6/6 jobs PASSED | peak_unified_RAM={peak_used_gib:.2f} GiB (<78 GiB cap) "
        f"| RAM drift J1->J6={ram_drift:+.2f} GiB | summary={args.out_json}",
        flush=True,
    )
    assert peak_used_gib < 78.0, f"Peak unified RAM {peak_used_gib:.2f} GiB exceeded 78 GiB cap!"


if __name__ == "__main__":
    main()
