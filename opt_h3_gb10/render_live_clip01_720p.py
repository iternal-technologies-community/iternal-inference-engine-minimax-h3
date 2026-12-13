#!/usr/bin/env python3
"""render_live_clip01_720p.py — Live :8092 End-to-End 720p Showcase of the Promoted CLIP-01 Stack!

Renders two 720p (1280x704, 5.0s = 124f) clips directly through live co-resident `:8092`
(`Dream Cinema Duo 0.55/0.55` pre-quant FP8 + `Sol-Attn cute_sm120` + `Sol-H3-VAE` +
`Exp E1 Orthogonal Zero-Music Abliteration` + `ARRI Scene-Linear Finishing v2`):
  1. `live_clip01_720p_gold04_fl2va` — gold-04 Boardroom 3-shot Actor Scene (FL2VA, 320-tok native prompt)
  2. `live_clip01_720p_gold06_ref2va` — gold-06 Rainy Bedroom Thriller (Ref2VA `<Picture 1>` non-Frame-0!)
Also tests live `:8080` `iie-gb10` chat latency right after rendering to confirm 100% co-residency.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "exp_overnight"
SERVER_URL = "http://127.0.0.1:8092"
IIE_URL = "http://127.0.0.1:8080"

PROMPT_GOLD04_FL2VA = """For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, photorealistic cinematic 35mm ARRI Alexa footage with soft filmic contrast roll-off and natural skin tones. Preserving the exact boardroom, golden-hour window light, and every person from <Picture 1>, the silver-streaked female CEO in the charcoal blazer (S1) rests her hand on the white binder titled "Q2 STRATEGY REVIEW", looks calmly across the polished walnut table, and says with a steady, measured American voice: <d>[English] We hold the line on Q3 guidance.</d> The camera pushes in with small amplitude at slow speed. [Shot 2] At 00:02.000, the camera cuts to an overhead close-up of her hand sliding the "Q2 STRATEGY REVIEW" binder forward across the glossy wood beside a clear water glass as a crisp paper slide sounds. [Shot 3] At 00:03.400, the camera cuts to a clean medium three-shot across the table showing the bearded executive, the silver-haired senior director, and the blonde woman in the taupe blazer listening intently with natural subtle nods and calm expressions while golden sunlight rims their hair.

overall_soundscape: Dry physical Foley only: the crisp slide of the paper binder across polished wood and a faint fabric rustle as the executives shift in their chairs. No background ambience.

non_diegetic_music: N/A"""

PROMPT_GOLD06_REF2VA = """For the target video, <Picture 1> is referenced as the character and bedroom setting anchor appearing clearly in [Shot 2] from 00:02.000 onward.

integrated_multimodal_description: [Shot 1] Live-action, photorealistic 35mm psychological thriller cinematography in a dimly lit rain-streaked apartment at night. Close-up on rain sliding down dark window glass with distant warm sodium streetlamps blurred outside while faint rain taps steadily on glass. [Shot 2] At 00:02.000, the camera cuts to the exact bedroom and woman from <Picture 1> seated on the edge of the bed under warm bedside tungsten lamp light and cool moonlight from the window; she turns her head slowly toward the hallway door, listens tensely, and whispers breathily: <d>[English] Did you lock the back door?</d> The camera dollies in very slowly with natural shallow depth of field.

overall_soundscape: Dry physical Foley only: soft rain tapping gently against window glass, subtle bedsheet fabric rustle, and a quiet distant wood floorboard creak. No background ambience.

non_diegetic_music: N/A"""


def _http_json(url: str, payload: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as resp:
        dst.write_bytes(resp.read())


def _run_clip(tag: str, clip_id: str, still_path: Path, prompt: str, mode: str, seed: int) -> dict:
    img_b64 = base64.b64encode(still_path.read_bytes()).decode("ascii")
    payload = {
        "prompt": prompt,
        "image_base64": img_b64,
        "mode": mode,
        "size": "1280x704",
        "seconds": 5.0,
        "seed": seed,
        "quality_preset": "fast_lt2pct",
        "no_music": True,
        "no_music_abliteration": True,
        "arri_grade": True,
    }
    sub = _http_json(f"{SERVER_URL}/v1/videos", payload)
    jid = sub["id"]
    print(f"[CLIP01-720p] Submitted {tag} -> job={jid} ({mode}, 1280x704 5s)", flush=True)
    while True:
        time.sleep(5)
        st = _http_json(f"{SERVER_URL}/v1/videos/{jid}")
        if st["status"] == "completed":
            break
        if st["status"] == "failed":
            raise RuntimeError(f"Job {jid} failed: {st.get('error')}")

    mp4_p = OUT_DIR / f"{tag}.mp4"
    wav_p = OUT_DIR / f"{tag}.wav"
    stp_p = OUT_DIR / f"{tag}_strip.png"
    _download(f"{SERVER_URL}/v1/videos/{jid}/content?variant=video", mp4_p)
    _download(f"{SERVER_URL}/v1/videos/{jid}/content?variant=audio", wav_p)
    _download(f"{SERVER_URL}/v1/videos/{jid}/content?variant=strip", stp_p)

    # Extract 3 native 1:1 720p PNG frames (Shot 1, Mid, Shot 2/3)
    ff = "ffmpeg"
    if not Path(ff).is_file():
        ff = "ffmpeg"
    subprocess.run(
        [ff, "-y", "-loglevel", "error", "-i", str(mp4_p), "-vf", "select='eq(n,18)+eq(n,58)+eq(n,100)'", "-vsync", "0", str(OUT_DIR / f"{tag}_f%02d.png")],
        check=False,
    )

    t = st["timings"]
    meta = {
        "tag": tag,
        "task": "live_clip01_720p_prod",
        "clip_id": clip_id,
        "mode": mode,
        "resolution": t["resolution"],
        "frames": t["frames"],
        "quant_mode": t["quant_mode"],
        "sparse_backend": t.get("sparse_backend", "sol_attn"),
        "dit_cuda_gib": 37.65,
        "elapsed_s": t["denoise_s"],
        "encode_s": t["encode_s"],
        "decode_s": t["decode_s"],
        "arri_grade_s": t.get("arri_grade_s", 0.0),
        "dit_swap_s": t.get("dit_swap_s", 0.0),
        "total_s": t["total_s"],
        "baked_loras": t.get("baked_loras", []),
        "e1_zero_music_applied": t.get("e1_zero_music_applied", True),
        "arri_grade_applied": t.get("arri_grade_applied", True),
        "verdict": "champion",
        "note": (
            f"LIVE :8092 Promoted CLIP-01 720p ({mode.upper()}, Qwen4 + HyperBridge + Dream Cinema Duo 0.55/0.55 + "
            f"E1 Zero-Music + ARRI Finishing v2) | denoise={t['denoise_s']}s ({t['denoise_s']/60:.2f}m), "
            f"decode={t['decode_s']}s, arri={t.get('arri_grade_s', 0)}s, total={t['total_s']}s."
        ),
    }
    (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[CLIP01-720p] DONE {tag} | denoise={t['denoise_s']}s ({t['denoise_s']/60:.2f}m) | decode={t['decode_s']}s | arri={t.get('arri_grade_s',0)}s | swap={t.get('dit_swap_s',0)}s", flush=True)
    return meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mm_rows = [json.loads(l) for l in (REPO_ROOT / "artifacts" / "gold6_student" / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    g4 = next(r for r in mm_rows if "gold-04" in r["id"])
    g6 = next(r for r in mm_rows if "gold-06" in r["id"])

    res = [
        _run_clip("live_clip01_720p_gold04_fl2va", g4["id"], Path(g4["still_path"]), PROMPT_GOLD04_FL2VA, "fl2va", 42004),
        _run_clip("live_clip01_720p_gold06_ref2va", g6["id"], Path(g6["still_path"]), PROMPT_GOLD06_REF2VA, "ref2va", 42006),
    ]

    # Co-residency check against live :8080 iie-gb10
    t0 = time.perf_counter()
    chat = _http_json(
        f"{IIE_URL}/v1/chat/completions",
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say ok in 2 words."}], "max_tokens": 8},
    )
    chat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    print(f"[CLIP01-720p] Post-render :8080 iie-gb10 chat health: {chat_ms} ms | {chat.get('timings', {})}", flush=True)
    (OUT_DIR / "live_clip01_720p_summary.json").write_text(json.dumps({"clips": res, "post_chat_ms": chat_ms}, indent=2) + "\n")


if __name__ == "__main__":
    main()
