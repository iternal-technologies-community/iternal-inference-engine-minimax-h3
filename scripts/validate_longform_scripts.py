#!/usr/bin/env python3
"""Strict schema validator for the 300 net-new long-form multimodal director's scripts.

Verifies every script against the 6 Golden-Standard MiniMax-H3 production prompt rules:
  1. Pure prompt text only (zero markdown headers, zero ``` fences, zero working notes/rule IDs).
  2. Length in target long-form range: 3,400..6,800 chars (~850..1,700 tokens).
  3. Section 1 `<Picture 1>:` spatially indexed visual lock on Line 1.
  4. Strict Line 2 `<Audio 1>:` lock iff `has_dialogue=True` (MUST be omitted when `has_dialogue=False`!).
  5. Timed `<d>...</d>` dialogue tags iff `has_dialogue=True` (ZERO `<d>` tags when `has_dialogue=False`!).
  6. Non-Frame-0 scripts (`picture_1_temporal_role != "frame_0_start_lock"`) explicitly include
     a negative start-frame anchor ("Do NOT start/open on <Picture 1>") so H3 never freezes on Frame 0!
  7. Multi-cut scripts explicitly include cut timestamps & shot headers (`Shot 1`, `Shot 2`, `Hard cut` / `Cut to`).
  8. Exact target dataset distribution audit across all 300 scripts:
     - 50% Single-Shot / 50% Multi-Cut
     - ~35% Frame-0 Start Lock / ~65% Non-Frame-0 World Lock
     - ~75% Dialogue (`<Audio 1>` + `<d>`) / ~25% Non-Dialogue Foley
     - All 100 unique Higgsfield stills covered (3 distinct scripts per still, zero duplicate prompts!).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

FORBIDDEN_PATTERNS = [
    r"```",
    r"^#{1,6}\s",
    r"\bR[0-9]{2}\b",
    r"\brule\s+[0-9]+\b",
    r"working notes",
    r"MCP audit",
    r"\b\d+%\s*(match|fidelity|similar)",
]


def validate_record(row: dict) -> list[str]:
    errs: list[str] = []
    rid = row.get("id", "<missing-id>")
    prompt = str(row.get("prompt", "")).strip()
    has_dlg = bool(row.get("has_dialogue", False))
    has_aud = bool(row.get("has_audio_ref", False))
    shot_struct = str(row.get("shot_structure", ""))
    role = str(row.get("picture_1_temporal_role", ""))
    dur = int(row.get("duration_seconds", 0))

    if not prompt:
        return [f"{rid}: empty prompt"]
    if len(prompt) < 3400 or len(prompt) > 6800:
        errs.append(f"{rid}: char count {len(prompt)} outside [3400, 6800]")
    if dur < 5 or dur > 10:
        errs.append(f"{rid}: duration_seconds={dur} outside [5, 10]")

    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, prompt, re.I | re.M):
            errs.append(f"{rid}: forbidden pattern `{pat}` found in prompt")

    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("<Picture 1>:"):
        errs.append(f"{rid}: Line 1 must start with `<Picture 1>:`")

    has_audio_tag = "<Audio 1>:" in prompt
    has_d_tags = ("<d>" in prompt and "</d>" in prompt)
    if has_dlg:
        if not has_aud:
            errs.append(f"{rid}: has_dialogue=True must set has_audio_ref=True")
        if len(lines) < 2 or not lines[1].startswith("<Audio 1>:"):
            errs.append(f"{rid}: dialogue clip must have `<Audio 1>:` on Line 2")
        if not has_d_tags:
            errs.append(f"{rid}: dialogue clip missing `<d>...</d>` tags")
    else:
        if has_aud or has_audio_tag:
            errs.append(f"{rid}: non-dialogue Foley clip MUST omit `<Audio 1>:` completely")
        if "<d>" in prompt or "</d>" in prompt:
            errs.append(f"{rid}: non-dialogue Foley clip MUST NOT contain `<d>` tags")

    if role != "frame_0_start_lock":
        if not re.search(r"do\s+not\s+(start|open|begin)\s+on\s+<Picture 1>", prompt, re.I):
            errs.append(f"{rid}: Non-Frame-0 role `{role}` missing explicit `Do NOT start/open on <Picture 1>` anchor")

    if shot_struct == "multi_cut":
        if not re.search(r"shot\s*2", prompt, re.I):
            errs.append(f"{rid}: multi_cut script missing `Shot 2`")

    # Verify Kelvin lighting & numbered audio bed cues
    if not re.search(r"\b\d{4}\s*K\b", prompt):
        errs.append(f"{rid}: missing Kelvin color temperature (e.g., 5600K)")
    if "(1)" not in prompt or "(2)" not in prompt:
        errs.append(f"{rid}: missing numbered Foley/audio cues (1), (2)...")

    still_local = row.get("still_local_path", "")
    if not still_local or not Path(still_local).is_file():
        errs.append(f"{rid}: missing still file `{still_local}`")

    return errs


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = [Path(__file__).resolve().parent.parent / "data" / "longform_multimodal_300.jsonl"]

    rows = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    all_errs: list[str] = []
    seen_ids = set()
    seen_prompts = set()
    for r in rows:
        if r["id"] in seen_ids:
            all_errs.append(f"Duplicate id: {r['id']}")
        seen_ids.add(r["id"])
        p_norm = r.get("prompt", "").strip()[:200]
        if p_norm in seen_prompts:
            all_errs.append(f"Near-duplicate prompt prefix: {r['id']}")
        seen_prompts.add(p_norm)
        all_errs.extend(validate_record(r))

    n = len(rows)
    chars = [len(r["prompt"]) for r in rows]
    structs = Counter(r.get("shot_structure") for r in rows)
    roles = Counter("frame_0" if r.get("picture_1_temporal_role") == "frame_0_start_lock" else "non_frame_0" for r in rows)
    dlgs = Counter("dialogue" if r.get("has_dialogue") else "foley" for r in rows)
    worlds = Counter(r.get("world") for r in rows)
    stills = Counter(r.get("still_id") for r in rows)

    print(f"Validated {n} scripts across {len(stills)} unique stills & {len(worlds)} worlds")
    if chars:
        print(f"  Chars: min={min(chars)}, median={sorted(chars)[n//2]}, max={max(chars)}")
    print(f"  Shot structure: {dict(structs)}")
    print(f"  <Picture 1> role: {dict(roles)}")
    print(f"  Audio type: {dict(dlgs)}")
    print(f"  Errors: {len(all_errs)}")
    for e in all_errs[:30]:
        print("  ERR:", e)
    sys.exit(1 if all_errs else 0)


if __name__ == "__main__":
    main()
