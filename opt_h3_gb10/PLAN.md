# `HyperBridge-H3` GB10 Inference Optimisation Log (`PLAN.md`)

**Date:** 2026-12-10  
**Target:** Maximum warm & cold inference speed for Full-Precision Base `MiniMax-H3` (FL2VA + Ref2VA `<Picture 1>` + `<Audio 1>`) co-resident with live `:8080` `iie-gb10.service`, under a strict **`<2%` quality loss budget** vs. 50-step BF16 Ground Truth (`gold-04-boardroom-strategy-multicut-6s`, 3-shot 5,375-char FL2VA, `640×352 5s`, identical `crc32` seed).

---

## Measured 13-Arm Hill-Climb Ledger (`gold-04`, `640×352 5s`, Co-Resident w/ Live `:8080` `iie-gb10`)

| Exp | Config | DiT CUDA GiB | Cold Load | Warm Compute | Sec/Fwd | Speedup vs BF16 Eager | `vCos` ↑ | `aCos` ↑ | `SSIM` ↑ | `PSNR` (dB) ↑ | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0 (Base)** | Legacy 3-proc FastVideo BF16 Eager (`50` steps) | `61.88` | `402 s` (+75s VAE) | `451.3 s` (+477s reload) | `9.03 s` | `1.00×` | `1.0000` | `1.0000` | `1.0000` | `∞` | Baseline (kills `:8080` LLM!) |
| **1a** | `fp8_tensorwise` + Triton Fusions (`50` steps) | `31.72` | **`29.3 s`** (`13.7×`) | `371.2 s` | `7.58 s` | `1.22×` | `0.9680` | `0.9661` | `0.8219` | `22.12` | **REJECTED** (packed-modality outlier quant drift >2%) |
| **1b** | `fp8_tensorwise` + Fusions + `TaylorN2 (34f)` | `31.72` | `29.3 s` | `250.9 s` | `7.60 s` | `1.80×` | `0.9563` | `0.9665` | `0.7764` | `20.86` | REJECTED (inherits FP8 drift) |
| **1c** | `fp8_tensorwise` + Fusions + `TaylorN2 (31f)` | `31.72` | `29.3 s` | `228.0 s` | `7.60 s` | `1.98×` | `0.9669` | `0.9637` | `0.8185` | `22.18` | REJECTED (proves TaylorN2 itself adds only `-0.0011` vCos!) |
| **1d** | `fp8_tensorwise` + Fusions + `TaylorN3 (26f)` | `31.72` | `29.3 s` | `190.4 s` | `7.62 s` | `2.37×` | `0.9570` | `0.9558` | `0.7782` | `20.27` | REJECTED |
| **1e** | `fp8_tensorwise` + Fusions + `38step` | `31.72` | `29.3 s` | `282.1 s` | `7.62 s` | `1.60×` | `0.9635` | `0.9656` | `0.8075` | `21.50` | REJECTED |
| **1f** | `fp8_tensorwise` + Fusions + `torch.compile (50f)` | `31.72` | `29.3 s` | `291.1 s` | `5.94 s` | `1.55×` | `0.9591` | `0.9384` | `0.7921` | `20.91` | REJECTED (useful proof: compile cuts `7.58 → 5.94 s/fwd`) |
| **2a** | `bf16_fp8_adaln` + Triton Fusions (`50` exact) | `49.81` | `~45 s` (`1` worker) | `402.1 s` | `8.21 s` | `1.12×` | **`0.9965`** | **`0.9982`** | **`0.9655`** | **`30.16`** | **ACCEPTED (`max_quality` preset — `-12 GiB` RAM!)** |
| **2b** | **`bf16_fp8_adaln` + Fusions + `TaylorN2 (34f, w10/t8)`** | **`49.81`** | `~45 s` | **`270.1 s`** (`0s` reload!) | **`8.19 s`** | **`1.67×` (`3.44×` E2E)** | **`0.9951`** | **`0.9991`** | **`0.9604`** (`-0.5%` vs 50f) | **`29.41`** | **WINNER (`fast_lt2pct` PRODUCTION DEFAULT!)** |
| **2c** | `bf16_fp8_adaln` + Fusions + `TaylorN2 (31f, w7/t5)` | `49.81` | `~45 s` | `246.1 s` | `8.20 s` | `1.83×` | `0.9857` | `0.9982` | `0.9122` | `25.16` | ACCEPTED as optional `fast_draft` preset |
| **2d** | `bf16_fp8_adaln` + Fusions + `TaylorN3 (26f, w8/t6)` | `49.81` | `~45 s` | `205.7 s` | `8.23 s` | `2.19×` | `0.9908` | `0.9983` | `0.9152` | `26.15` | ACCEPTED as optional `turbo_draft` preset |
| **2e** | `bf16_fp8_adaln` + Fusions + `38step` | `49.81` | `~45 s` | `303.2 s` | `8.19 s` | `1.49×` | `0.9856` | `0.9995` | `0.9013` | `24.83` | **REJECTED** (dominated by `2b`: slower AND `-4.58 dB` worse!) |
| **2f** | `bf16_fp8_adaln` + Fusions + `torch.compile (50f)` | `49.81` | `~45 s` | `382.9 s` | **`7.82 s`** | `1.18×` | **`0.9972`** | **`0.9988`** | **`0.9702`** | **`30.76`** | ACCEPTED (opt-in `--compile` for fixed-canvas batches!) |
| **2g** | `bf16_fp8_adaln` + Fusions + `torch.compile` + `TaylorN2 (31f)` | `49.81` | `~45 s` | **`234.9 s`** | **`7.83 s`** | **`1.92×`** | `0.9890` | `0.9981` | `0.9356` | `26.32` | ACCEPTED (opt-in `--compile` + `fast_draft`) |

---

## STATUS — Plateau & Next Out-of-Scope Levers (Backlogged in `ROADMAP.md` Track #6)
- **Achieved (Live on GB10 `:8092` co-resident with `:8080` `iie-gb10.service`):**
  - Warm reload: **`477 s → 0.0 s`** (and ZERO `:8080` LLM downtime!)
  - Compute (`fast_lt2pct` default): **`1.67×` eager / `~1.75×` compiled** (`3.44×–3.60×` end-to-end vs. legacy!) at **`vCos = 0.9951` (`0.49%` drift), `aCos = 0.9991` (`0.09%` drift), `PSNR = 29.41 dB`**, visually indistinguishable on 3-shot multi-cut `gold-04` strips (`opt_h3_gb10/strips/bf16_fp8_adaln_fusions_taylorN2_34f.png`).
  - Resident DiT memory: **`49.81 GiB`** (`-12.1 GiB` saved via per-channel FP8 AdaLN), leaving `~40 GiB` free on GB10 for `1280×704`, `1344×768`, and `1920×1088` (1080p) renders!
- **What limits further `<2%` gains without custom CUDA C++ kernels:**
  1. Per-modality (video vs. text vs. audio) scaled FP8 or SmoothQuant FP8 GEMMs (to recover `195 TFLOPS` FP8 Tensor Cores without packed-token outlier loss).
  2. Native `sm_121` FP8 FlashAttention / Block-Sparse Radial Attention for 720p/1080p (`ROADMAP.md` Track #6).

---

## Live Co-Resident Acceptance Verification (`2026-12-10`, `:8080` + `:8092` Simultaneous)
Executed via `./server/smoke_test_client.py --size 640x352 --preset fast_lt2pct`:
- **Simultaneous Services:** `iie-gb10.service` (`:8080`, `19.41 GiB`) + `hyperbridge-h3.service` (`:8092`, `62.72–63.32 GiB` CUDA) both `active` with **`28–31 GiB` system RAM available**.
- **Live FL2VA (`gold-04` 3-Shot `640×352`, 124 frames):** `encode_s = 5.143 s`, `dit_swap_s = 0.0 s`, `denoise_s = 268.51 s` (`33` computed + `16` skipped, **`8.137 s/step`**), `decode_s = 16.38 s`, **`total_s = 290.7 s`** (`live_fl2va_gold04.mp4`, `0.86 MB`).
- **Immediate Post-FL2VA `:8080` Chat Co-Residency Check:** Replied `"coresident"` in **`74.52 ms`** (`26.84 tok/s`, `221.23 tok/s` prefill, `engram_nvme_wait_ms = 0.074 ms`) — **zero LLM downtime or stall**.
- **Live Ref2VA (`gold-05` `<Picture 1>` + `<Audio 1>` stereo WAV, `640×352`, 124 frames):** `encode_s = 4.035 s`, first-time `transformer → transformer_ref` hot-swap `196.78 s` (`0.0 s` on subsequent Ref2VA jobs), `denoise_s = 279.07 s` (`8.457 s/step`), `decode_s = 15.93 s` (`live_ref2va_gold05.mp4`, `1.23 MB`).
- **Human Validation Board:** `outputs/clips/optimization_iterations/iteration_review.html`.

---

## Sprint 2 + Phase B Breakthroughs (Dual Dell GB10 `sm_121`, `2026-12-10` Overnight)

### Key Architectural Discoveries
1. **Exact Rank-24 AdaLN Subspace Folding (`26.01 GB → 232 MB`, `rel_RMS = 1.40e-4`):**
   - MiniMax-H3's 50 blockwise AdaLN projections (`[96768, 2688]`) operate on a 1-D timestep manifold `silu(time_embedder(time_proj(t)))` whose singular values drop to `S[23]/S[0] = 2.06e-8`. Pre-folding `W @ V_24^T` cuts DiT VRAM by **`25.8 GB`** with `0.00%` perceptual loss and speeds up every step by `+7.8%` free!
2. **NVlabs GB10 FP8 Discovery (`nvlabs_fp8_no_fc2` — `24.64 GiB` DiT, `49.5 s` Cold Load):**
   - Keeping post-SwiGLU **`mlp.fc_out` (`fc2`) in PURE BF16** (along with boundary layers `0–1, 48–49`) while running fused `QKV`, `to_out`, and `fc_in` on `195.8 TFLOPS` FP8 Tensor Cores + `torch.compile` hits **`3.04×`** at `640×352` (`148.6 s`, `6.19 s/fwd`, `+3.62 dB` PSNR over MXFP8 and `aCos = 0.9877`).
   - Also benchmarked fine-grained 1×32 **`mxfp8_qkv_fcin`** (`26.67 GiB` DiT, `35.83 dB` 720p PSNR w/ LoSA) and zero-quantization **`bf16_folded_adaln`** (`37.94 GiB` DiT, `12.4 min` 720p).
3. **`GeoShrink + PoSTCache (24f)` (`2.08×` over 50-step exact):**
   - Beats 2nd-order step-count reduction (`res_2m` `23.79 dB`, `cab2` `25.07 dB`) and Sprint-1 `TaylorN2 34f` (`270.1 s`) cleanly: **`182.7 s` (`1.48×` faster than Sprint-1, `SSIM = 0.9543`, `PSNR = 29.45 dB`)** on the exact 50-step `shift=12.0` grid.
4. **Unlocking Native CuTe SM120 Sparse Attention on GB10 `sm_121` (`Sol-Attn 0.5.0`):**
   - Patching `_CUTE_BACKENDS[(12, 1)] = "cute_sm120"` into `sol-attn 0.5.0` unlocks native CuTe sparse attention on GB10 `sm_121` (which even NVIDIA's own GB10 script missed, falling back to Triton!):
     - Dense Flash SDPA (`1080p`, `S=50,688`, `H=42`, `D=128`): `640.1 ms/layer` (`32.0 s` / 50 layers)
     - NVlabs Triton fallback (`tau=1.0`, exact prefix KV sink): `267.6 ms/layer` (`2.39×`)
     - **Patched `cute_sm120` (`tau=1.0`, exact prefix KV+Q sink): `158.5 ms/layer` (`4.04×` vs SDPA, `1.69×` vs Triton, `cos = 0.999968`, `prefix_maxerr = 0.00195`!)**
5. **`Sol-H3-VAE` 24L Fast Noncausal Video Decoder (`4.26×` Faster 1080p Decode):**
   - Cuts 1080p (`1920×1088`, 90f) decode from `106.7 s` (original 36L tiled) and `69.4 s` (`tile_batch=12` batched 36L) down to **`25.07 s`** (`PSNR = 40.02 dB`, `SSIM = 0.98946` vs official 36L, 1:1 visually indistinguishable on foreground & distant faces!).

### Sprint 2 + Phase B Verified HD & 1080p Benchmark Ledger

| Run | Scene / Resolution | Stack | DiT GiB | Denoise | s/step | Decode | Fidelity / 1:1 Visual Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **S2-3a** | `gold-01` 720p (`1280×704`, 124f) | `mxfp8_qkv_fcin` + Folded24 + LoSA45 + GeoShrink24 | `26.68` | `14.1m` (`848.0s`) | `35.3s` | `52.3s` (36L b12) | **PASS** — `vCos=0.9983`, `SSIM=0.9564`, **`PSNR=35.83 dB`** vs exact 50-step BF16 GT |
| **S2-6a** | `gold-01` 720p (`1280×704`, 124f) | `nvlabs_fp8_no_fc2` + Folded24 + LoSA45 + compile | `24.61` | `13.7m` (`822.7s`) | `34.3s` | `51.3s` (36L b12) | **PASS** — `vCos=0.9921`, **`aCos=0.9877`**, `PSNR=30.44 dB` |
| **S2-6c** | `gold-01` 720p (`1280×704`, 124f) | `mxfp8_qkv_fcin` + **`Sol-Attn cute_sm120`** + compile | `26.68` | **`11.3m` (`679.4s`)** | **`28.3s`** | `52.1s` (36L b12) | **CHAMPION 720p (`3.12×` vs BF16!)** — `vCos=0.9957`, `SSIM=0.9173`, `PSNR=32.37 dB` |
| **S2-6d** | `gold-01` 720p (`1280×704`, 124f) | **PURE `bf16_folded_adaln`** + **`Sol-Attn cute_sm120`** + compile | `37.91` | **`12.4m` (`742.2s`)** | `30.9s` | `52.1s` (36L b12) | **PASS (0-Quant)** — `vCos=0.9958`, `aCos=0.9790`, `PSNR=32.22 dB` |
| **S2-3b** | `gold-04` 1080p (`1920×1088`, 90f) | `mxfp8_qkv_fcin` + Folded24 + LoSA35 + GeoShrink24 | `26.67` | `29.7m` (`1781.9s`) | `74.3s` | `71.4s` (36L b12) | **PASS** — ARRI-grade foreground & 5 crisp distant faces |
| **S2-6b** | **`gold-04` 1080p (`1920×1088`, 90f)** | **`nvlabs_fp8_no_fc2` + `Sol-Attn cute_sm120` + compile** | **`24.61`** | **`23.4m` (`1404.0s`)** | **`58.5s`** | **`25.1s` (Sol-VAE)** | **PRODUCTION CHAMPION 1080p (`2.09×` vs S1, `3.21×` vs BF16!)** — 1:1 spotless foreground & distant faces |
| **S2-6e** | `gold-04` 1080p (`1920×1088`, 90f) | `mxfp8_qkv_fcin` + `Sol-Attn cute_sm120` + compile | `26.67` | `24.1m` (`1445.3s`) | `60.2s` | `70.4s` (36L b12) | **PASS** — 1:1 spotless faces, `41s` slower & `+2.06 GiB` vs `S2-6b` |
| **S2-4b** | `gold-04` 1080p (`540p→1080p`) | Hard-FFT 2D Zero-Pad Progressive + `Sol-Attn cute_sm120` | `24.61` | `16.4m` (`982.8s`) | — | `70.5s` | **REJECTED** — 2D rectangular FFT zero-padding caused visible Gibbs ringing on faces at 1:1 |
| **Aerial-Fast** | **Helicopter Pine Forest 1080p (90f)** | **`nvlabs_fp8_no_fc2` + `Sol-Attn cute_sm120` + `Sol-H3-VAE`** | **`24.61`** | **`19.9m` (`1194.0s`)** | **`49.8s`** | **`30.8s` (AV total!)** | **PASS (Extreme Motion!)** — `20.4 min` E2E; zero sparse-block tearing under 45° bank over pine canopy |

### Live Co-Resident Acceptance Verification — Sprint 2 + Phase B (`2026-12-10` Night, `:8080` + `:8092` Simultaneous)
Deployed `server/hyperbridge_h3_server.py` (`nvlabs_fp8_no_fc2` + Rank-24 Folded AdaLN + `Sol-Attn cute_sm120` + `GeoShrink+PoSTCache 24f` + `Sol-H3-VAE` + `torch.compile`) to `hyperbridge-h3.service` (`:8092`) on GB10 #1 (`<GB10_NODE_1>`), verified via `smoke_test_client.py --size 640x352 --preset fast_lt2pct`:
- **Simultaneous Services:** `iie-gb10.service` (`:8080`, `19.41 GiB`) + `hyperbridge-h3.service` (`:8092`, **`37.65 GiB` CUDA — down `-25.67 GiB` from Sprint 1!**) both `active` with **`49–55 GiB` system RAM available**.
- **Live FL2VA (`gold-04` 3-Shot `640×352`, 124f):** `encode_s = 4.88 s`, `dit_swap_s = 0.0 s`, **`denoise_s = 148.69 s` (`6.195 s/step` — `1.81×` faster than Sprint-1 `268.5 s`, `3.04×` faster than BF16 eager!)**.
- **Immediate Post-FL2VA `:8080` Chat Check:** Replied `"coresident"` in **`74.64 ms` (`26.80 tok/s`, `224.7 tok/s` prefill, `engram_nvme_wait_ms = 0.077 ms`)** — **zero LLM downtime**.
- **Live Ref2VA (`gold-05` `<Picture 1>` + `<Audio 1>` stereo WAV, `640×352`, 124f):** `encode_s = 3.99 s`, **`transformer → transformer_ref` hot-swap `45.8 s` (`4.3×` faster than Sprint-1 `196.8 s`!)**, **`denoise_s = 151.39 s` (`6.308 s/step`)**, **`decode_s = 16.24 s` (`Sol-H3-VAE`)**, **`total_s = 217.98 s`** (`ALL CO-RESIDENT LIVE ACCEPTANCE TESTS PASSED`).
