# Long-Form Multimodal MiniMax-H3 Director's Script Specification (4,200–5,800 Chars)

Every script MUST be a **pure, ready-to-render MiniMax-H3 prompt** (ZERO markdown headers `#`, ZERO ```` ``` ```` code fences, ZERO rule numbers like `R01`, ZERO working notes, ZERO vague percentage phrases like "95% match").

## Mandatory 6-Section Structure (Target Length: 4,200–5,600 characters; hard bounds 3,600–6,400 chars)

1. **Line 1 — `<Picture 1>:` Spatially Indexed Visual Lock (100% Grounded to the Inspected Still)**
   - Must start literally with `<Picture 1>: Complete visual, wardrobe, prop, set-architecture, and lighting lock to the supplied ... still — match the exact ...`
   - Inventory ONLY what you actually observe in the inspected still image: foreground, midground, background, screen-left vs. screen-right positions, exact textures/colors/materials, exact wardrobe/hands/faces/props/head-count, and exact light direction. NEVER invent objects contradicting the still.
2. **Line 2 — `<Audio 1>:` Voice Reference Lock (ONLY IF `has_dialogue=True`)**
   - If `has_dialogue=True`: Line 2 MUST start literally with `<Audio 1>: Match the <adjective, register, delivery timbre> voice timbre of the <speaker> in <Audio 1>.`
   - If `has_dialogue=False` (Pure Foley): **COMPLETELY OMIT `<Audio 1>:` AND NEVER USE `<d>` OR `</d>` ANYWHERE IN THE PROMPT!**
3. **Header Block — Shot Structure, Duration, Optics, Camera Rig & Negative Start Anchor**
   - Single-shot (`cut_count=0`): e.g. `FRAME-0 CONTINUOUS SINGLE TAKE — 7 SECONDS (168 FRAMES @ 24 FPS, ZERO CUTS):` OR for Non-Frame-0: `NON-FRAME-0 CONTINUOUS SINGLE TAKE — 7 SECONDS (168 FRAMES @ 24 FPS, ZERO CUTS) — Do NOT start on <Picture 1>:`
   - Multi-cut (`cut_count=1` or `2`): explicit shot-boundary timestamps (`Shot 1 (0.0s–3.2s)`, `Hard cut at 3.2s to Shot 2 (3.2s–6.5s)`, optional `Hard cut at 6.5s to Shot 3 (6.5s–9.0s)`).
   - **CRITICAL for ALL Non-Frame-0 roles (`non_frame_0_mid_take_arrival`, `non_frame_0_end_beat_lock`, `non_frame_0_shot_2_reveal`, `non_frame_0_shot_2_centerpiece`):** You MUST literally include the exact phrase `Do NOT start on <Picture 1>` (or `Do NOT open on <Picture 1>`) and specify the exact opening frame that leads into `<Picture 1>` at the target mid-take / end-beat / Shot-2 timestamp!
   - Specify exact camera optics & movement: focal length (mm), T-stop, 180° shutter, camera mount (dolly track, Steadicam, tripod locked-off, macro rail, handheld 16mm shoulder rig, aerial gimbal, etc.), exact speed/arc, and for multi-cut shots specify exact 180° axis continuity & reverse-angle key-light screen-side flip!
4. **Second-by-Second Blocking & Micro-Physics Witnesses**
   - Explicit timestamped beats (`0.0s–1.8s`, `1.8s–3.5s`, ..., end timestamp) describing concrete physical motion and **sub-frame micro-physics witnesses** (cloth fold snaps, steam/dust motes drifting through light shafts, specular water/liquid displacement, breath condensation, subtle muscle/finger micro-movements, camera vibration/focus rack, paper/brush/spark physics — tailored organically to the still's actual medium, whether 35mm live-action, stop-motion clay on 2s, 90s cel anime on 2s/3s, watercolor pigment washes, underwater macro, B&W Tri-X, etc.!).
5. **Lighting, Color Science, Catchlights & Photographic/Medium Texture**
   - Explicit **Kelvin color temperature** (e.g., `5600K`, `1950K`, `6500K`, `3000K`, `7500K`), key/fill ratio, practical sources, single-catchlight eye/glass specular discipline, and exact medium surface texture (Kodak Portra 400 grain, 16mm Ektachrome halation, Tri-X 400 silver-gelatin contrast, cold-press watercolor paper tooth, polymer-clay thumbprints, gouache cel-halation, cleanroom 580nm amber lithography, etc.).
6. **Numbered Audiovisual Soundscape `(1)–(6)`, Timed `<d>...</d>` Dialogue (if `has_dialogue=True`), & Continuity/Negative Locks**
   - Numbered concrete acoustic layers `(1)`, `(2)`, `(3)`, `(4)`, `(5)`, `(6)` with exact timestamps, stereo/spatial placement, continuous room-tone/ambience bridging every cut, and explicit score instruction (either `Non-diegetic music: None.` or sparse minimal diegetic/non-diegetic cue).
   - If `has_dialogue=True`: Include **1 to 3 concise, natural spoken lines wrapped in `<d>...</d>`** with exact start/end timestamps (e.g., `At 1.4s–3.6s the artisan says calmly over the room tone: <d>Hold the edge steady before the glaze settles.</d>`), keeping speech concise enough to fit cleanly in the clip's duration!
   - End with a crisp **Continuity & Negative Constraints** paragraph locking exact head count, prop count, wardrobe/material stability, zero morphing/melting, zero unsolicited text/watermarks, and zero jump cuts (or clean motivated cuts only at specified timestamps).

## Output Record Schema (JSONL — one JSON object per line)
Preserve all blueprint fields (`id`, `still_index`, `still_id`, `world`, `still_local_path`, `still_gb10_path`, `duration_seconds`, `frame_count_24fps`, `shot_structure`, `cut_count`, `conditioning_mode`, `picture_1_temporal_role`, `has_dialogue`, `has_audio_ref`) and add:
- `"prompt"`: the pure 4,200–5,600 char string
- `"prompt_chars"`: `len(prompt)`
