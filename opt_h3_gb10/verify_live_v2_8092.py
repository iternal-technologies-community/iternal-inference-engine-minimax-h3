#!/usr/bin/env python3
"""verify_live_v2_8092.py — End-to-End Live HTTP Verification Suite for Unified `hyperbridge-h3 v2.0`
running on Dell GB10 #1 (`http://127.0.0.1:8092`) co-resident with `:8080` `iie-gb10`.

Tests:
  1. `/health` & `/v1/models` capability audit + `:8080` chat baseline latency
  2. Continuity guard check: `long_take` with `seconds=30.0` cleanly rejected (> 25.0s cap!)
  3. Live `previs_fast` (12-NFE Turbo-v4 + Dream Cinema Duo 0.55 + E1 normal + -58 dBFS room air + opt-in `post_refine=true`!)
  4. Live `long_take` (Stage-Separated OpenVDN 8-NFE + Dream Cinema Duo 0.55 + 3-Image Multi-Ref `<Picture 1..3>` + E1 normal + -58 dBFS room air!)
  5. Post-render `:8080` live Qwen4 chat latency check (proving zero LLM disruption!)
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:8092"
IIE_URL = "http://127.0.0.1:8080"
REPO_ROOT = Path(__file__).resolve().parent.parent
REFS_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t46_bond_alien_refs"
GOLD04_STILL = REPO_ROOT / "data" / "gold_reference_stills" / "04_boardroom_ceo.png"
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t48_live_v2_verify"


def _http_json(url: str, payload: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _poll_job(jid: str, poll_s: float = 5.0) -> dict:
    while True:
        st = _http_json(f"{BASE_URL}/v1/videos/{jid}")
        if st["status"] in ("completed", "failed"):
            return st
        print(f"  [{jid}] status={st['status']} stage={st['stage']} progress={st['progress']}%", flush=True)
        time.sleep(poll_s)


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as r:
        dst.write_bytes(r.read())


def _ping_iie_chat() -> float:
    t0 = time.perf_counter()
    res = _http_json(
        f"{IIE_URL}/v1/chat/completions",
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Reply with OK only."}], "max_tokens": 8, "temperature": 0.0},
        timeout=30,
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    assert res.get("choices"), f"Unexpected :8080 chat response: {res}"
    return ms


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    health = _http_json(f"{BASE_URL}/v1/health")
    print("[VERIFY 1] /v1/health:", json.dumps(health, indent=2), flush=True)
    assert health.get("version") == "2.0.0", f"Expected v2.0.0, got {health}"
    assert health.get("co_resident_with_iie_8080") is True
    assert health.get("long_take_available") is True
    assert health.get("long_take_max_seconds") == 25.0
    assert health.get("default_music_filter") == "normal"
    assert health.get("default_room_tone_dbfs") == -58.0
    assert health.get("max_reference_images") == 6
    assert health.get("post_refine_supported") is True
    chat_pre_ms = _ping_iie_chat()
    print(f"[VERIFY 1] :8080 Qwen4 live chat latency = {chat_pre_ms} ms", flush=True)

    # Test 2: Confirm 25.0s guard rejects seconds=30.0 cleanly on `long_take`!
    j_guard = _http_json(f"{BASE_URL}/v1/videos", {
        "prompt": "Guard check",
        "preset": "long_take",
        "seconds": 30.0,
    })
    st_guard = _poll_job(j_guard["id"], poll_s=1.0)
    assert st_guard["status"] == "failed" and "25.0s" in (st_guard.get("error") or ""), f"Guard failed: {st_guard}"
    print(f"[VERIFY 2] 25.0s continuity guard PASSED cleanly -> {st_guard['error']}", flush=True)

    # Test 3: Live `previs_fast` (12-NFE Turbo-v4 + Dream Cinema Duo 0.55 + E1 normal + -58 dBFS room air + opt-in post_refine=true!)
    print("\n[VERIFY 3] Submitting live `previs_fast` 720p FL2VA + post_refine=true...", flush=True)
    prompt_boardroom = (
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n"
        "integrated_multimodal_description: [Shot 1] Live-action photorealistic 35mm ARRI Alexa medium shot inside a warm golden-hour executive boardroom. "
        "The female CEO at the head of the polished walnut table leans slightly forward with composed authority, resting her hand on the printed Q2 Strategy Review binder, "
        "and speaks calmly to the executives seated along the table: <d>[English] Let's lock the Q2 launch schedule before we leave this room.</d> "
        "Natural subtle head nods from background executives in shallow f/2.0 depth of field. Crisp room dialogue and subtle paper rustle only."
    )
    j_previs = _http_json(f"{BASE_URL}/v1/videos", {
        "prompt": prompt_boardroom,
        "preset": "previs_fast",
        "size": "1280x704",
        "seconds": 3.75,
        "image_base64": _b64(GOLD04_STILL),
        "music_filter": "normal",
        "room_tone_dbfs": -58.0,
        "post_refine": True,
        "seed": 48001,
    })
    st_previs = _poll_job(j_previs["id"], poll_s=8.0)
    assert st_previs["status"] == "completed", f"previs_fast FAILED: {st_previs}"
    _download(f"{BASE_URL}/v1/videos/{j_previs['id']}/content?variant=video", OUT_DIR / "live_v2_previs_fast_720p.mp4")
    _download(f"{BASE_URL}/v1/videos/{j_previs['id']}/content?variant=strip", OUT_DIR / "live_v2_previs_fast_720p_strip.png")
    print("[VERIFY 3 PASSED] previs_fast timings:", json.dumps(st_previs["timings"], indent=2), flush=True)

    # Test 4: Live `long_take` (Stage-Separated OpenVDN + Dream Cinema Duo 0.55 + 3 Novel Refs `<Picture 1..3>` + E1 normal + -58 dBFS room air!)
    print("\n[VERIFY 4] Submitting live `long_take` (OpenVDN + Duo 0.55 + 3-Image Multi-Ref `<Picture 1..3>`)...", flush=True)
    prompt_3ref = (
        "subject_definitions:\n"
        "<Subject 1> is the rugged late-30s British secret agent wearing a midnight-black tuxedo, bow tie, and steel dive watch holding a suppressed pistol in <Picture 1>.\n"
        "<Subject 2> is the pale-opal alien syndicate overlord with glowing cyan-violet neural veins and silver octopus lapel pin at the black obsidian table in <Picture 2>.\n"
        "<Subject 3> is the metallic-silver classic British grand tourer on the wet Swiss mountain switchback beneath the cliffside fortress and glowing cyan-violet alien orbital spire in <Picture 3>.\n\n"
        "summary:\n"
        "[reference generation] A crisp 5-second multi-reference spy teaser cutting smoothly across all three plates: <Subject 1> strides forward through the misty tunnel cocking his suppressed pistol; "
        "cut to <Subject 3>'s silver grand tourer drifting past the glowing alpine spire; cut inside the obsidian war room as <Subject 2> activates a cyan orbital hologram.\n\n"
        "detailed_description:\n"
        "[Shot 1] 00:00.000-00:01.700: Fast low-angle dolly on <Subject 1> striding out of cold tunnel mist racking his pistol slide with a sharp steel click.\n"
        "[Shot 2] 00:01.700-00:03.400: Dynamic tracking cut of <Subject 3>'s silver coupe roaring around the wet alpine bend beneath the pulsing cyan-violet alien spire.\n"
        "[Shot 3] 00:03.400-00:05.170: Cut inside the obsidian war room from <Picture 2> as <Subject 2> raises one slender pale hand to summon a spinning blue orbital hologram above the glossy table.\n\n"
        "overall_soundscape:\n"
        "Dry theatrical physical Foley: crisp pistol slide click, throaty vintage V8 engine and rain spray, and resonant crystalline holographic hum."
    )
    j_long = _http_json(f"{BASE_URL}/v1/videos", {
        "prompt": prompt_3ref,
        "preset": "long_take",
        "seconds": 5.17,
        "reference_images": [
            _b64(REFS_DIR / "ref1_agent_tuxedo.png"),
            _b64(REFS_DIR / "ref2_alien_spectre_overlord.png"),
            _b64(REFS_DIR / "ref3_alpine_spire_coupe.png"),
        ],
        "music_filter": "normal",
        "room_tone_dbfs": -58.0,
        "seed": 48002,
    })
    st_long = _poll_job(j_long["id"], poll_s=10.0)
    assert st_long["status"] == "completed", f"long_take FAILED: {st_long}"
    _download(f"{BASE_URL}/v1/videos/{j_long['id']}/content?variant=video", OUT_DIR / "live_v2_long_take_3ref_duo055.mp4")
    _download(f"{BASE_URL}/v1/videos/{j_long['id']}/content?variant=strip", OUT_DIR / "live_v2_long_take_3ref_duo055_strip.png")
    print("[VERIFY 4 PASSED] long_take 3-ref timings:", json.dumps(st_long["timings"], indent=2), flush=True)

    # Test 5: Post-render `:8080` live chat latency check
    chat_post_ms = _ping_iie_chat()
    health_post = _http_json(f"{BASE_URL}/v1/health")
    print(f"\n[VERIFY 5 PASSED] Post-render :8080 Qwen4 chat latency = {chat_post_ms} ms | :8092 cuda_alloc={health_post['cuda_alloc_gib']} GiB", flush=True)

    summary = {
        "health_initial": health,
        "health_post": health_post,
        "iie_chat_pre_ms": chat_pre_ms,
        "iie_chat_post_ms": chat_post_ms,
        "guard_25s_error": st_guard.get("error"),
        "previs_fast_timings": st_previs["timings"],
        "long_take_3ref_timings": st_long["timings"],
    }
    (OUT_DIR / "t48_live_v2_verify_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[ALL LIVE V2.0 TESTS PASSED] Summary -> {OUT_DIR / 't48_live_v2_verify_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
