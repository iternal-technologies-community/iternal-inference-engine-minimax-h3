#!/usr/bin/env python3
"""exp_p3_t46_multiref_long_title_seq.py — Phase 3 Track 4.6:
Multi-Reference (3 Custom Novel Plates: <Picture 1..3>) 15s / 25s / 30s Spy-Thriller Title Sequence
("SPECTRE OF THE VOID" — Tuxedo Secret Agent vs. Alien-Hijacked Syndicate Overlord)
Benchmarking Single Dell GB10 (128 GB Unified Memory) Long-Horizon Capability!

Tests:
  - True 3-image Ref2VA multi-reference conditioning through:
      Qwen4-35B-A3B (:8080 iie-gb10) + Qwen4VisionEncoder + HyperBridge-AV-Faithful (multi-image DeepStack!)
      -> OpenVDN/vdn-minimax-h3 (`stage-dmd-step-250` 8-NFE Hybrid Video DeltaNet FP8 @ 1344x768)
      -> Cured ARRI Scene-Linear Finishing v2!
  - Exact official MiniMax-H3 multi-ref schema (`subject_definitions`, `summary`, `retention_analysis`,
    `detailed_description`, `overall_soundscape`, `non_diegetic_music: N/A`) with dense, choreographed
    multi-shot story beats spanning every 3-4 seconds so second 7, 15, 22, and 29 show rich progression!
  - Ladder on 1x Dell GB10:
      1. `t46_a_spectre_void_15s_3ref` — 345f (14.38s), 5 distinct choreographed shots
      2. `t46_b_spectre_void_25s_3ref` — 600f (25.00s), 7 distinct choreographed shots
      3. `t46_c_spectre_void_30s_3ref` — 719f (29.96s), 8 distinct choreographed shots (30s stress ceiling!)
"""
from __future__ import annotations

import gc
import json
import struct
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
VDN_REPO = Path("./h3_phase_b/repos/vdn-minimax-h3")
VDN_WEIGHTS = Path("./h3_phase_b/weights/vdn-h3")
REFS_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t46_bond_alien_refs"
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t46_multiref_long_title"
FAITHFUL_CKPT = REPO_ROOT / "outputs" / "faithful_stage1_multimodal" / "bridge_best.pt"
IIE_URL = "http://127.0.0.1:8080"
TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]
TAP_MASK = sum(1 << l for l in TAP_LAYERS)

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(VDN_REPO))

from experiments.lib.bridges import build_bridge
from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.qwen4_vit import (
    H3_DEFAULT_PROCESSOR_DIR,
    QWEN4_DEFAULT_MODEL_DIR,
    Qwen4VisionEncoder,
    load_h3_image_processor,
    prepare_multimodal_image,
)
from experiments.lib.token_alignment import QWEN4_DEFAULT_TOKENIZER_DIR
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.audit_audio_nonspeech_gaps import _load_mono_wav, analyze_nonspeech_music_leakage

SUBJECT_HEADER = """subject_definitions:
<Subject 1> is the rugged late-30s British secret agent wearing a midnight-black peak-lapel tuxedo, white dress shirt, black silk bow tie, and steel dive watch, holding a matte-black compact suppressed pistol in <Picture 1>.
<Subject 2> is the tall, pale-opal extraterrestrial alien overlord with dark reflective obsidian eyes, elongated cranium, faint glowing cyan-violet neural veins beneath its temples, wearing a tailored charcoal double-breasted coat with a silver octopus lapel pin, seated at a glossy black obsidian table flanked by suited human syndicate lieutenants in <Picture 2>.
<Subject 3> is the metallic-silver classic British grand-touring sports coupe speeding up a rain-slicked Swiss Alps switchback road toward the monumental dark-concrete cliffside fortress crowned by a glowing cyan-and-violet crystalline alien orbital spire in <Picture 3>."""

PROMPT_15S = SUBJECT_HEADER + """

summary:
[reference generation] A high-budget 15-second prestige spy-thriller opening title sequence across five rapid choreographed action shots: <Subject 1> strides through a misty alpine tunnel cocking his suppressed pistol; <Subject 3>'s silver coupe drifts up the wet mountain pass toward the pulsing cyan alien orbital spire; inside the obsidian war room, <Subject 2> summons a glowing orbital hologram and announces its hostile takeover of the syndicate; <Subject 1> bursts through frosted alpine glass into the war room to confront <Subject 2>; and in a sharp close-up beneath pulsing cyan light, <Subject 1> delivers a dry quip as metallic title lettering "SPECTRE OF THE VOID" emerges from drifting snow mist.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 4], [Shot 5]): fully_preserved - the exact tuxedoed British secret agent with suppressed pistol and steel dive watch.
<Subject 2> (appears in [Shot 3], [Shot 4]): fully_preserved - the exact pale-opal alien overlord with glowing cyan-violet veins and charcoal octopus-pin coat inside the obsidian alpine war room.
<Subject 3> (appears in [Shot 2], [Shot 5]): fully_preserved - the exact metallic-silver grand-touring coupe, wet Swiss switchback, dark-concrete fortress, and glowing cyan-violet crystalline orbital spire.

detailed_description:
The target video is a live-action, photorealistic 35mm ARRI Alexa anamorphic prestige espionage thriller title sequence with dynamic camera choreography, crisp wet reflections, natural filmic contrast roll-off, and rich physical Foley.

[Shot 1] Opening from 00:00.000 to 00:02.800 in the cold misty Brutalist concrete tunnel from <Picture 1>, a fast low-angle dolly pushes rapidly toward <Subject 1> as he strides briskly forward through swirling alpine mist. He snaps the matte-black slide of his suppressed pistol with a crisp metallic clack, snow crystals drifting across cold blue overhead spotlight shafts as wet leather shoes echo sharply across wet concrete.

[Shot 2] At 00:02.800, hard action cut to a sweeping low-altitude aerial tracking shot of <Subject 3>. The metallic-silver British grand tourer drifts aggressively around the rain-slicked Swiss alpine hairpin at high speed, twin warm headlights slicing mist while rear tires kick up dramatic rooster-tails of cold water spray. Towering behind the cliffside road, the colossal Brutalist fortress's glowing cyan-violet crystalline alien orbital spire surges brighter, firing thin tendrils of electric aurora into churning dark storm clouds as a throaty vintage V8 engine roars and tires hiss on wet asphalt.

[Shot 3] At 00:05.800, crisp cut inside the shadowy glass-and-concrete alpine boardroom from <Picture 2>. The camera glides steadily across the mirror-black circular obsidian table toward <Subject 2>, flanked by tense suited human syndicate lieutenants. Bioluminescent cyan-violet neural veins pulse visibly along <Subject 2>'s translucent pale-opal temples as it raises one slender pale hand above the glossy table, projecting a spinning holographic cyan star-map of Earth's orbit. Looking coldly ahead, <Subject 2> (S2, calm resonant slightly metallic voice) says, <d>[English] Your world's shadow empire belongs to us now.</d>

[Shot 4] At 00:09.200, explosive kinetic cut as <Subject 1> crashes smoothly through a tall frosted glass terrace door into the obsidian war room in crisp slow-motion spray of glittering glass shards, executing a clean athletic shoulder roll across the polished stone floor and rising immediately onto one knee with his suppressed pistol aimed squarely at <Subject 2>. Suited human lieutenants scramble backward out of their chairs as shattering glass cascades across the floor while <Subject 2> watches with eerie stillness.

[Shot 5] At 00:12.000, dramatic macro close-up on <Subject 1> lit half by warm tungsten interior light and half by surging cyan-violet energy glowing through the panoramic snowy mountain windows behind him. Maintaining steely composure, <Subject 1> (S1, dry crisp British voice) says, <d>[English] Not while I'm still on the clock.</d> Fine alpine mist drifts across the foreground as razor-sharp 3D brushed-silver title typography reading "SPECTRE OF THE VOID" materializes cleanly in center frame until the final frame.

overall_soundscape:
Dry high-impact physical cinema Foley and synchronized dialogue only: crisp metallic pistol slide rack, echoing wet footsteps, roaring classic grand-tourer engine and wet tire spray, deep crystalline electrical hum from the spire, dramatic glass shatter, scraping boardroom chairs, and crisp English dialogue. No background ambience.

non_diegetic_music:
N/A"""

PROMPT_25S = SUBJECT_HEADER + """

summary:
[reference generation] An expansive 25-second, seven-shot prestige espionage title sequence showcasing continuous multi-reference narrative progression across every beat: <Subject 1> advances through the alpine tunnel; <Subject 3>'s silver coupe rockets up the snowy switchback beneath the pulsing alien orbital spire; <Subject 2> activates an orbital takeover hologram inside the obsidian syndicate war room; <Subject 1> shatters into the war room to interrupt the meeting; a sharp choreographed close-quarters takedown erupts across the glossy black table while <Subject 2> rises with glowing energy; an exterior aerial pullback reveals a massive cyan-violet shockwave ring blasting skyward from the alpine spire above the parked silver coupe; and <Subject 1> closes with a composed close-up line as "SPECTRE OF THE VOID" resolves in brushed silver over drifting snow.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 4], [Shot 5], [Shot 7]): fully_preserved - the exact tuxedoed British secret agent with suppressed pistol and steel dive watch.
<Subject 2> (appears in [Shot 3], [Shot 4], [Shot 5]): fully_preserved - the exact pale-opal alien overlord with glowing cyan-violet neural veins and charcoal octopus-pin coat in the obsidian war room.
<Subject 3> (appears in [Shot 2], [Shot 6]): fully_preserved - the exact metallic-silver grand-touring sports coupe, rain-slicked Swiss switchback, concrete fortress, and glowing cyan-violet crystalline alien orbital spire.

detailed_description:
The target video is a live-action, photorealistic 35mm ARRI Alexa anamorphic espionage thriller title sequence with bold visual variation across all seven shots, dynamic camera choreography, crisp wet reflections, and dry physical Foley.

[Shot 1] From 00:00.000 to 00:03.500 inside the misty Brutalist concrete tunnel from <Picture 1>, a steady low-angle Steadicam pushes rapidly toward <Subject 1> as he strides decisively out of swirling cold fog. He raises his left wrist to check his silver dive watch, then racks the slide of his matte-black suppressed pistol with a sharp metallic clack as snow mist eddies through overhead blue lights.

[Shot 2] At 00:03.500, dynamic cut to a fast low-slung helicopter tracking shot following <Subject 3>. The metallic-silver classic British grand tourer carves hard around the wet alpine hairpin, golden headlights flaring across wet asphalt and throwing white water spray as it accelerates uphill toward the monumental dark-concrete cliff fortress crowned by the glowing cyan-violet crystalline alien spire arcing energy into thunderclouds.

[Shot 3] At 00:07.000, atmospheric cut inside the circular obsidian war room from <Picture 2>. The camera orbits smoothly around the reflective black table toward <Subject 2>, flanked by silent suited syndicate lieutenants. Cyan-violet bioluminescent veins flare brighter beneath <Subject 2>'s translucent pale temples as it lifts one elongated hand to conjure a rotating cyan holographic planetary grid above the glass surface, declaring calmly (S2, resonant metallic English voice): <d>[English] Your world's shadow empire belongs to us now.</d>

[Shot 4] At 00:10.800, kinetic action cut as <Subject 1> bursts through a frosted alpine glass partition into the boardroom amidst flying crystalline glass shards, landing in a controlled crouch on the dark stone floor and sweeping his suppressed pistol cleanly up toward <Subject 2> while alarmed syndicate lieutenants recoil sharply from the obsidian table.

[Shot 5] At 00:14.500, intense close-quarters stunt choreography across the circular obsidian war room: two dark-suited syndicate guards lunge at <Subject 1>, who sidesteps smoothly, catches the first attacker's wrist, and flips him cleanly across the polished black table, sending crystal water glasses skidding and shattering. At the head of the table, <Subject 2> rises slowly to its full towering height as violet-cyan plasma filaments crackle vividly around its outstretched fingers.

[Shot 6] At 00:18.200, dramatic wide exterior helicopter pullback of <Subject 3> at dusk: a blinding concentric ring of cyan-violet light erupts upward from the crystalline orbital spire atop the concrete alpine fortress, illuminating the jagged snow-covered mountain peaks and casting brilliant teal reflections across wet tarmac puddles beside the idling silver grand tourer below.

[Shot 7] At 00:21.800, prestige close-up finale inside the cyan-backlit panoramic storm window as snow drifts outside: <Subject 1> steps smoothly forward out of dark shadow, adjusts his white shirt cufflink with cool British poise, looks directly toward camera, and remarks (S1, calm dry English voice): <d>[English] Let's cancel the takeover.</d> Bold 3D brushed-silver metallic typography reading "SPECTRE OF THE VOID" resolves sharply in center frame through drifting cold mist until the clip concludes cleanly at 00:25.000.

overall_soundscape:
Dry theatrical physical Foley and clear synchronized dialogue only: crisp pistol slide clack, wet footsteps, roaring grand-tourer V8 engine and rain tire spray, resonant crystalline electrical pulses, glass shatter, crisp hand-to-hand takedown impacts and shattering water glass, deep exterior spire thunderclap shockwave, and clean English dialogue. No background ambience.

non_diegetic_music:
N/A"""

PROMPT_30S = SUBJECT_HEADER + """

summary:
[reference generation] A full 30-second, eight-shot cinematic spy-thriller title sequence pushing continuous multi-reference coherence across thirty seconds: <Subject 1> arms himself in the alpine tunnel; <Subject 3>'s silver coupe races up the snowy mountain pass; a high-speed drone sweeps up the towering alien orbital spire; <Subject 2> commands the hijacked syndicate in the obsidian boardroom; <Subject 1> crashes through glass into the war room; intense table-top hand-to-hand combat erupts; a massive exterior orbital discharge illuminates the Alps above the silver coupe; and <Subject 1> delivers a sharp final close-up line before the brushed-silver title "SPECTRE OF THE VOID" locks into frame.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 5], [Shot 6], [Shot 8]): fully_preserved - exact tuxedoed British secret agent with suppressed pistol and steel dive watch.
<Subject 2> (appears in [Shot 4], [Shot 5], [Shot 6]): fully_preserved - exact pale-opal alien overlord with glowing cyan-violet neural veins and charcoal octopus-pin coat in the obsidian war room.
<Subject 3> (appears in [Shot 2], [Shot 3], [Shot 7]): fully_preserved - exact metallic-silver grand-touring coupe, wet Swiss switchback, concrete fortress, and glowing cyan-violet crystalline alien orbital spire.

detailed_description:
The target video is a live-action, photorealistic 35mm ARRI Alexa anamorphic espionage thriller title sequence across eight richly differentiated timed shots from 00:00.000 to 00:30.000, featuring continuous motion, camera sweeps, sharp physical choreography, and dry cinema Foley.

[Shot 1] From 00:00.000 to 00:03.600 in the misty Brutalist concrete tunnel from <Picture 1>, a rapid low-angle dolly advances on <Subject 1> as he walks forcefully out of swirling fog, glances at his silver dive watch, and racks his suppressed pistol with a crisp steel snap beneath flickering cold blue tunnel lights.

[Shot 2] At 00:03.600, roaring cut to a low-angle chase camera beside <Subject 3>'s metallic-silver grand tourer powering around the wet Swiss mountain switchback, tires carving through standing rainwater spray while warm headlights pierce twilight mist beneath the dark fortress cliffs.

[Shot 3] At 00:07.400, dramatic vertical drone ascent sweeping straight up the sheer Brutalist concrete walls of <Subject 3>'s cliffside fortress toward the massive glowing cyan-violet crystalline alien orbital spire as rotating energy rings spin faster and crackle with icy lightning against dark alpine storm clouds.

[Shot 4] At 00:11.000, cut inside the circular obsidian war room from <Picture 2>: the camera tracks smoothly across the glossy black table toward <Subject 2> flanked by nervous suited syndicate lieutenants. Glowing cyan veins pulse along its elongated temples as it summons a bright cyan holographic satellite constellation above the table and speaks calmly (S2, resonant metallic English voice): <d>[English] Your world's shadow empire belongs to us now.</d>

[Shot 5] At 00:15.000, explosive action cut as <Subject 1> shatters through a frosted alpine glass wall into the war room amidst glittering glass fragments, executing a crisp shoulder roll onto one knee and locking his suppressed pistol onto <Subject 2> while shocked lieutenants leap backward from their chairs.

[Shot 6] At 00:18.600, fluid close-quarters action across the obsidian table: two dark-suited syndicate guards charge <Subject 1>, who pivots cleanly, blocks a strike, and vaults one guard across the glossy black glass surface, smashing crystal goblets while <Subject 2> rises imposingly behind the table with crackling cyan-violet energy flaring around its pale hands.

[Shot 7] At 00:22.400, sweeping exterior aerial pullback over <Subject 3> as an enormous cyan-violet shockwave halo bursts upward from the crystalline spire into the thunderclouds, bathing snowy peaks in electric aurora light and reflecting crisply across wet tarmac beside the silver coupe.

[Shot 8] At 00:26.000, dramatic close-up finale inside the panoramic rain-streaked alpine window as snow swirls outside: <Subject 1> steps cleanly out of shadow, straightens his tuxedo cuff with icy poise, locks eyes with the lens, and says (S1, crisp British voice): <d>[English] Let's cancel the takeover.</d> Razor-sharp 3D brushed-silver title typography "SPECTRE OF THE VOID" glides smoothly into sharp focus through cold mist until 00:30.000.

overall_soundscape:
Dry theatrical physical Foley and clear synchronized dialogue only: metallic pistol slide clack, wet tunnel footsteps, throaty grand-tourer engine and wet tire spray, deep resonant spire electrical crackle, dramatic glass shatter, sharp combat impacts, exterior energy shockwave boom, and crisp English dialogue. No background ambience.

non_diegetic_music:
N/A"""


@torch.no_grad()
def _encode_multiref_qwen4_hyperbridge(
    prompt: str,
    ref_paths: list[Path],
    cache_pt: Path,
    device: torch.device,
) -> Path:
    """Encode 3 custom reference plates (`<Picture 1>`, `<Picture 2>`, `<Picture 3>`) through:
      1. Local `Qwen4VisionEncoder` (extracting visual embeddings + DeepStack [8,16,24] per image)
      2. Live GB10 #1 `:8080` `iie-gb10` (8-layer 4-stream HC states over the full multi-image sequence)
      3. `HyperBridge-AV-Faithful` (`visual_items` multi-image DeepStack injection!)
      4. `AutoencoderKLMiniMaxH3` (`encode_vae_condition` at clean 1344x768, ZERO aspect distortion!)
    Saves an OpenVDN-native Ref2VA prompt cache `.pt` (`keyframe_anchors = ['ref', 'ref', 'ref']`).
    """
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_TEXT_TAG, MINIMAX_H3_VIDEO_TAG
    from src.inference.render import PIXEL_MEAN, PIXEL_STD
    from transformers import AutoTokenizer

    q4_tok = AutoTokenizer.from_pretrained(str(QWEN4_DEFAULT_TOKENIZER_DIR), trust_remote_code=True)
    img_proc = load_h3_image_processor(H3_DEFAULT_PROCESSOR_DIR)
    merge_area = int(img_proc.merge_size) ** 2
    vs_id = int(q4_tok.convert_tokens_to_ids("<|vision_start|>"))
    vp_id = int(q4_tok.convert_tokens_to_ids("<|image_pad|>"))
    ve_id = int(q4_tok.convert_tokens_to_ids("<|vision_end|>"))

    # 1. Extract Qwen4 ViT embeddings + DeepStack for all N reference images
    vit = Qwen4VisionEncoder.from_pretrained(QWEN4_DEFAULT_MODEL_DIR, device=device, dtype=torch.bfloat16).eval()
    per_img_vis: list[tuple[np.ndarray, torch.Tensor, int]] = []
    pil_refs_1344: list[Image.Image] = []
    for rp in ref_paths:
        im_vit = prepare_multimodal_image(rp, 1280, 720)
        pil_refs_1344.append(prepare_multimodal_image(rp, 1344, 768))
        vis_in = img_proc(images=[im_vit], return_tensors="pt")
        pv = vis_in["pixel_values"].to(device=device, dtype=torch.bfloat16)
        grid = vis_in["image_grid_thw"].to(device=device)
        n_vis = int(grid[0].prod().item()) // merge_area
        v_emb, ds = vit(pv, grid)
        per_img_vis.append((
            v_emb.detach().cpu().float().numpy(),
            ds.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
            n_vis,
        ))
    del vit
    torch.cuda.empty_cache()

    # 2. Build exact multi-image token sequence: `<Picture 1>: <vis1> <Picture 2>: <vis2> <Picture 3>: <vis3> <prompt>`
    q4_ids: list[int] = []
    tags_list: list[int] = []
    vis_slices: list[tuple[int, int]] = []
    for idx, (_, _, n_vis) in enumerate(per_img_vis):
        lbl_ids = q4_tok(f"<Picture {idx + 1}>: ", add_special_tokens=False)["input_ids"]
        q4_ids.extend(lbl_ids)
        tags_list.extend([MINIMAX_H3_TEXT_TAG] * len(lbl_ids))

        q4_ids.append(vs_id)
        tags_list.append(MINIMAX_H3_VIDEO_TAG)
        s0 = len(q4_ids)
        q4_ids.extend([vp_id] * n_vis)
        tags_list.extend([MINIMAX_H3_VIDEO_TAG] * n_vis)
        s1 = len(q4_ids)
        q4_ids.append(ve_id)
        tags_list.append(MINIMAX_H3_VIDEO_TAG)
        vis_slices.append((s0, s1))

    body_ids = q4_tok(prompt, add_special_tokens=False)["input_ids"]
    q4_ids.extend(body_ids)
    tags_list.extend([MINIMAX_H3_TEXT_TAG] * len(body_ids))
    L_seq = len(q4_ids)

    # 3. Fetch Qwen4 text token embeddings & splice ALL 3 ViT embeddings via `:8080` iie-gb10
    id_arr = np.asarray(q4_ids, dtype=np.int32)
    req_emb = urllib.request.Request(f"{IIE_URL}/v1/iie/embed_tokens", data=id_arr.tobytes(), method="POST")
    with urllib.request.urlopen(req_emb, timeout=240) as resp:
        custom_emb = np.frombuffer(resp.read(), dtype=np.float32).reshape(L_seq, 2048).copy()
    for (s0, s1), (v_emb_np, _, _) in zip(vis_slices, per_img_vis, strict=True):
        custom_emb[s0:s1, :] = v_emb_np

    # 4. Extract 8-layer 4-stream HC states via `:8080/v1/iie/extract_layers`
    hdr = struct.pack("<IIQ", L_seq, 1, TAP_MASK)
    req_ext = urllib.request.Request(
        f"{IIE_URL}/v1/iie/extract_layers",
        data=hdr + id_arr.tobytes() + custom_emb.astype(np.float32).tobytes(),
        method="POST",
    )
    with urllib.request.urlopen(req_ext, timeout=240) as resp:
        raw_hc = resp.read()
    hc_np = np.frombuffer(raw_hc, dtype=np.float16).reshape(len(TAP_LAYERS), L_seq, 8192)
    hc_t = torch.from_numpy(np.ascontiguousarray(np.transpose(hc_np, (1, 0, 2)))).to(device=device, dtype=torch.bfloat16).unsqueeze(0)

    # 5. Map through HyperBridge-AV-Faithful with multi-image DeepStack!
    ck = torch.load(str(FAITHFUL_CKPT), map_location="cpu", weights_only=False)
    bridge = build_bridge(ck.get("bridge_name", "hyperstream_multidepth"), **dict(ck.get("kwargs", {}))).to(device).eval()
    bridge.load_state_dict(ck["state_dict"], strict=True)
    visual_items = [(slc, ds_t) for slc, (_, ds_t, _) in zip(vis_slices, per_img_vis, strict=True)]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        enc = bridge(hc_t, visual_items=visual_items)[0].detach().cpu().to(torch.bfloat16).contiguous()
    del bridge, hc_t, per_img_vis, visual_items
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Encode all 3 reference images into H3 VAE latents at clean 1344x768 (48x84 latents!)
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="vae").to(device).eval()
    cond_latents = [
        encode_vae_condition(
            vae,
            torch.from_numpy(np.asarray(im).copy()).to(device).permute(2, 0, 1)[None, :, None],
            PIXEL_MEAN, PIXEL_STD, 42,
        ).cpu()
        for im in pil_refs_1344
    ]
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "prompt": prompt,
        "prompt_embeds": enc,
        "text_token_tags": torch.tensor(tags_list, dtype=torch.long),
        "keyframe_anchors": ["ref"] * len(ref_paths),
        "keyframe_files": [str(p) for p in ref_paths],
        "condition_latents": cond_latents,
        "height": 768,
        "width": 1344,
        "reference_size": 768,
    }, cache_pt)
    print(
        f"[T4.6 ENCODE] Built 3-Ref Qwen4+HyperBridge cache -> {cache_pt.name} | "
        f"L={L_seq} (vis_slices={vis_slices}) | cond={[tuple(c.shape) for c in cond_latents]}",
        flush=True,
    )
    return cache_pt


def _render_long_vdn_arm(
    tag: str,
    desc: str,
    prompt: str,
    ref_paths: list[Path],
    num_frames: int,
    seed: int,
) -> dict[str, Any]:
    """Run one OpenVDN 8-NFE multi-ref render with transformer CPU-offload before tiled VAE decode
    so even 25s (600f) and 30s (719f) stay safely inside 128 GB unified memory on 1x Dell GB10!
    """
    from omegaconf import OmegaConf
    from src.config.inference import InferenceConfig
    from src.inference.render import decode_and_save, generate_latents
    from src.inference.utils.assemble import build_inference_model
    from src.inference.utils.prompt_cache import load_prompt

    device = torch.device("cuda:0")
    cache_pt = _encode_multiref_qwen4_hyperbridge(prompt, ref_paths, OUT_DIR / f"{tag}_cache.pt", device)

    base_cfg = OmegaConf.structured(InferenceConfig)
    yaml_cfg = OmegaConf.load(str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"))
    cfg = OmegaConf.merge(base_cfg, yaml_cfg, {
        "checkpoint": str(VDN_WEIGHTS / "stage-dmd-step-250"),
        "base_source": str(H3_DEFAULT_MODEL_DIR),
        "vae_source": str(H3_DEFAULT_MODEL_DIR),
        "render": {
            "prompt_file": str(cache_pt),
            "out": str(OUT_DIR / f"{tag}.mp4"),
            "num_frames": int(num_frames),
            "num_steps": 8,
            "warmup_steps": 1,
            "seed": int(seed),
            "record": True,
        },
    })

    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    try:
        model = build_inference_model(cfg, "cuda:0")
        prompt_embeds, text_token_tags, conditions = load_prompt(str(cache_pt), "cuda:0")

        print(f"\n[T4.6 LAUNCH] {tag} ({num_frames}f = {num_frames/24:.2f}s, 3 refs) — warming up 1 NFE...", flush=True)
        generate_latents(
            model.transformer, prompt_embeds, text_token_tags,
            num_frames, 1, seed, "cuda:0",
            video_shift=12.0, audio_shift=3.0, conditions=conditions,
        )

        step_seconds: list[float] = []
        latents, audio_latents = generate_latents(
            model.transformer, prompt_embeds, text_token_tags,
            num_frames, 8, seed, "cuda:0",
            video_shift=12.0, audio_shift=3.0, step_seconds=step_seconds, conditions=conditions,
        )
        denoise_s = round(float(sum(step_seconds)), 2)
        s_per_nfe = round(denoise_s / max(1, len(step_seconds)), 2)
        peak_dit_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        print(
            f"[T4.6 DENOISE] {tag} | latents={tuple(latents.shape)} | "
            f"{denoise_s}s ({denoise_s/60:.2f}m, {s_per_nfe}s/NFE) | peak_dit={peak_dit_gib} GiB",
            flush=True,
        )

        # Checkpoint latents to disk before VAE decode so 30-45m of denoising can NEVER be lost!
        lat_ckpt = OUT_DIR / f"{tag}.latents.pt"
        torch.save({"latents": latents.cpu(), "audio_latents": audio_latents.cpu()}, lat_ckpt)

        # Free transformer VRAM before long-video VAE decode (crucial for 25s-30s on 128 GB unified RAM!)
        del model.transformer, prompt_embeds, conditions
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(model.vae, "enable_tiling"):
            model.vae.enable_tiling()
        if hasattr(model.vae, "enable_slicing"):
            model.vae.enable_slicing()

        t_dec = time.perf_counter()
        raw_mp4 = OUT_DIR / f"{tag}.mp4"
        decode_and_save(latents, audio_latents, model.vae, model.audio_vae, str(raw_mp4), "cuda:0")
        lat_ckpt.unlink(missing_ok=True)
        decode_s = round(time.perf_counter() - t_dec, 2)
        peak_total_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        del model, latents, audio_latents
        gc.collect()
        torch.cuda.empty_cache()

        # Apply ARRI Scene-Linear Finishing v2 + save 6 evenly spaced timestamps + 6-panel story strip!
        ff = "ffmpeg"
        cap = cv2.VideoCapture(str(raw_mp4))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frames_raw = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        arr_raw = np.stack(frames_raw, axis=0)
        nf, H, W = arr_raw.shape[:3]

        t_g = time.perf_counter()
        arr_arri = apply_arri_filmic_grade_video_array(arr_raw)
        arri_s = round(time.perf_counter() - t_g, 2)

        graded_mp4 = OUT_DIR / f"{tag}_arri.mp4"
        tmp_v = graded_mp4.with_suffix(".noaud.mp4")
        p = subprocess.Popen(
            [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_v)],
            stdin=subprocess.PIPE,
        )
        assert p.stdin is not None
        for fr in arr_arri:
            p.stdin.write(fr.tobytes())
        p.stdin.close(); p.wait()
        subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", str(tmp_v), "-i", str(raw_mp4),
             "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(graded_mp4)],
            check=True,
        )
        tmp_v.unlink(missing_ok=True)

        # Save 6 evenly spaced progression stills & 6-panel story evolution strip (e.g. 2s, 7s, 12s, 17s, 23s, 28s!)
        sample_idxs = [int(round(f * (nf - 1))) for f in (0.06, 0.24, 0.42, 0.60, 0.78, 0.94)]
        panels = []
        for k, fi in enumerate(sample_idxs, 1):
            im = Image.fromarray(arr_arri[fi])
            im.save(OUT_DIR / f"{tag}_f{k:02d}.png")
            panels.append(im.resize((420, int(round(420 * H / W))), Image.Resampling.LANCZOS))
        strip = Image.new("RGB", (420 * 6 + 28, panels[0].height + 8), (18, 20, 24))
        for i, pan in enumerate(panels):
            strip.paste(pan, (4 + i * (420 + 4), 4))
        strip.save(OUT_DIR / f"{tag}_strip.png")

        mono, sr = _load_mono_wav(raw_mp4)
        aud = analyze_nonspeech_music_leakage(mono, sr)
        wall_s = round(time.perf_counter() - t_all, 2)
        meta = {
            "tag": tag, "desc": desc, "status": "ok",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "resolution": f"{W}x{H}", "frames": nf, "duration_s": round(nf / fps, 2),
            "num_refs": len(ref_paths), "nfe_steps": 8,
            "denoise_s": denoise_s, "s_per_nfe": s_per_nfe, "step_seconds": [round(x, 2) for x in step_seconds],
            "decode_s": decode_s, "arri_s": arri_s, "wall_total_s": wall_s,
            "min_per_video_sec": round((denoise_s / 60.0) / max(0.1, nf / fps), 2),
            "peak_dit_cuda_gib": peak_dit_gib, "peak_total_cuda_gib": peak_total_gib,
            "audio_gap_audit": aud, "graded_mp4": str(graded_mp4),
        }
        (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"[T4.6 DONE] {tag:30s} | {W}x{H} {nf}f ({nf/fps:.2f}s) | denoise={denoise_s}s ({denoise_s/60:.2f}m, {s_per_nfe}s/NFE) | "
            f"dec={decode_s}s | peak={peak_total_gib} GiB | leak={aud.get('gap_music_leakage_score')} ({aud.get('verdict')})",
            flush=True,
        )
        return meta
    except Exception as exc:
        gc.collect(); torch.cuda.empty_cache()
        err_meta = {
            "tag": tag, "desc": desc, "status": "failed",
            "num_frames_requested": num_frames,
            "peak_cuda_gib_before_fail": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "error": repr(exc),
        }
        (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(err_meta, indent=2) + "\n")
        print(f"[T4.6 FAILED] {tag} ({num_frames}f): {exc!r}", flush=True)
        return err_meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refs = [
        REFS_DIR / "ref1_agent_tuxedo.png",
        REFS_DIR / "ref2_alien_spectre_overlord.png",
        REFS_DIR / "ref3_alpine_spire_coupe.png",
    ]
    for rp in refs:
        assert rp.is_file(), f"Missing reference plate: {rp}"

    arms = [
        ("t46_a_spectre_void_15s_3ref", "14.38s (345f) 5-Shot Multi-Ref Title Sequence (3 Novel Plates)", PROMPT_15S, 345, 70015),
        ("t46_b_spectre_void_25s_3ref", "25.00s (600f) 7-Shot Extended Multi-Ref Title Sequence (3 Novel Plates)", PROMPT_25S, 600, 70025),
        ("t46_c_spectre_void_30s_3ref", "30.00s (720f) 8-Shot Full 30-Second Single-GB10 Capability Stress Test", PROMPT_30S, 720, 70030),
    ]
    results = []
    for tag, desc, prompt, nf, seed in arms:
        results.append(_render_long_vdn_arm(tag, desc, prompt, refs, nf, seed))
        # Write progressive summary after EVERY arm so live inspection works immediately!
        (OUT_DIR / "t46_summary.json").write_text(json.dumps({"results": results}, indent=2) + "\n")

    print(f"\n[T4.6 ALL COMPLETE] Saved -> {OUT_DIR / 't46_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
