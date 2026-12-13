# Unified High-Fidelity 1080p & Multi-Resolution Acceleration Strategy — Base `MiniMax-H3` on NVIDIA GB10 (`sm_121`)

**Date:** 2026-12-10  
**Target Hardware:** Single Dell Pro Max GB10 / DGX Spark (`sm_121`, 48 SMs, `121.63 GiB` unified LPDDR5X @ `228.0 GB/s`, CUDA 13.0, PyTorch `2.12.0+cu130`, Triton `3.7.0`, co-resident with live `:8080` `iie-gb10.service` Qwen4-35B-A3B `19.41 GiB`).  
**Hard Quality Gate:** Preserve full-precision Base `MiniMax-H3` cinema quality — **especially foreground & small background faces, typography, multi-cut stability, filmic tonal roll-off, and 32 kHz stereo AV lip-sync** (`<2%` visual/audio degradation vs. 50-step BF16 Ground Truth; validated visually on `outputs/clips/optimization_iterations/iteration_review.html`).

---

## 1. Neon Research Fleet Corpus (6 Parallel Reports, 200+ Verified 2024–2026 Papers)

| Agent | Domain | Full Absolute Report Path | Key Direct `MiniMax-H3` / `sm_121` Hits |
| :---: | :--- | :--- | :--- |
| **1** | Sparse & Hybrid Attention | `./opt_h3_gb10/research/01_sparse_attention.md` | `LoSA` (`2608.12032`), `ALLOT` (`2610.29441`), `Spark-H3` (`2611.24256`), `Token2Tile` (`2611.17930`), `StripeAttn` (`2612.12344`), `Sol-H3` (`2609.35110`), `VDN-H3` (`2609.20744`) |
| **2** | Quantization & Low-Precision Attention | `./opt_h3_gb10/research/02_quantization_and_fp8_fp4.md` | `MXFP8` (`2601.09555`), `SageAttn2++ (8+8)` (`2505.21136`), `VC-Attention` (`2609.15810`), `P-Cast` (`2606.06521`), `DeCo-Attn` (`2611.32035`), `TriTile` (`2610.35706`), `HSVDQuant` (`2610.11315`), `Timestep-Aware SVDQuant-GPTQ` (`2605.27003`) |
| **3** | Caching, Forecasting & Token Routing | `./opt_h3_gb10/research/03_caching_and_token_routing.md` | `GeoShrink` (`2609.33723` — MiniMax-H3 Table 2!), `PoSTCache` (`2610.25664`), `D3-Cache` (`2611.25689`), `SpecKCast` (`2610.26837`), `Sol-H3` (`2609.35110`), `RefAdapt-DiT` (`2609.32415`), `HSA` (`2605.06892`) |
| **4** | Multi-Scale Cascades & Latent SR | `./opt_h3_gb10/research/04_multiscale_and_cascades.md` | `Spectral Progressive Diffusion` (`2605.18736`), `Jenga` (`2505.16864`), `TRACE` (`2611.15983`), `AVCache` (`2612.11383`), `SeedVR2` (`2506.05301`), `FlashVSR` (`2510.12747`), `VividFace` (`2509.23584`) |
| **5** | Solvers & Few-Step Distillation | `./opt_h3_gb10/research/05_solvers_and_distillation.md` | `res_2m` (`2308.02157`), `CAB-2` (`2605.16736`), `GITS` (`2405.11326`), `PDMD` (`2609.35768`), `PTD` (`2610.11498`), `DFD` (`2606.18478`), `HiCache` (`2508.16984`) |
| **6** | H3, FastVideo & `sm_121` Kernels / VAE | `./opt_h3_gb10/research/06_h3_fastvideo_and_sm121_kernels.md` | `FastVideo PR #2093/#2103` (`MXFP8`, `Sol-Attn`, `VAE tile-batch`, `NVlabs 24L`), `LiveVAE` (`2611.34912`), `MiniMax-H3-Pruned` Rank-8 AdaLN, `ffpa-attn FP8`, FlashInfer `cudnn` NVFP4 (`336 TF`) |

---

## 2. Five Non-Negotiable Architecture & Hardware Guardrails (What *Not* to Waste Time On)

1. **Enforce the Exact-Prefix Safety Contract (`[text | <Picture 1> | <Audio 1>]` = 100% Dense & Continuous):**
   - Independently proven on Base `MiniMax-H3` by `Sol-H3`, `StripeAttn`, `AVCache`, `HSA`, and `VC-Attention`: sparsifying, over-quantizing, or re-noising prefix/audio tokens causes severe dialogue distortion and lip-sync collapse even when visual metrics look fine. At 1080p, prefix tokens are only **`3–9%`** of sequence length — keeping them 100% exact is nearly free.
2. **Respect the `sm_121` Workstation Blackwell ISA Boundary:**
   - GB10 (`sm_121`) has **no `tcgen05` (UMMA) and no 256 KiB TMEM** (`~99 KiB` SMEM). **Skip** datacenter FA4 (`sm_100a`), Hopper FA3 (`sm_90a`), `FASTVIDEO_VSA_PTX_BLACKWELL=1`, `rowwise` `torch._scaled_mm` FP8 (`53.4 TFLOPS` trap), explicit SDPA masks (silent `2.55×` slowdown to `35.4 TFLOPS`), and Comfy `int8-convrot` VAE (`4.4×` slower on GB10).
   - **Use** `sm_120f` portable builds (or `12.1a`), `int64` Triton offsets for ≥1080p, native `sm_121` **`MXFP8` (`1×32`)** and **`NVFP4` (`1×16` `cudnn` FFN / `cutlass` QKV)**, and **`fastvideo_kernel` Triton 64-tile** / **`Sol-Attn` SM120 CuTe** / **`ffpa-attn` FP8 (`sm_120f`)**.
3. **Never Stack Aggressive Keep-or-Drop Sparse Attention with Feature Caching, and Never Feed Cached Velocities into Multistep ODE Solvers:**
   - `LoSA` (`2608.12032`) proves dynamic keep-or-drop sparse masks (`SVG2`, `SpargeAttn`) compound errors with caching (`-0.61` to `-0.71` VBench). Either freeze the exact `99%`-mass KV mask once after warmup (`LoSA`) or use anchor-compensated sparse attention (`Spark-H3`).
   - Update multistep ODE buffers (`res_2m`/`CAB-2`) **strictly on exact anchor steps** (or run zero-cache `24–28` exact `res_2m`/`CAB-2` steps!).
4. **Reject Naive 4-Bit Attention (`SageAttention3` / `SageAttn2++(4+8)`) & 4-Step `FastH3` Distillation Under `<2%` Cinema Gate:**
   - Directly measured on Base `MiniMax-H3`: `SageAttention3` drops PSNR to `16.3–16.5 dB` (`ffpa_fp4` `16.39 dB`, `SI-SDR 7.69`), and even the strongest 2026 4-step distillation (`PDMD`) loses **`-37.0%` human preference** to 50-step Base H3 (and `FastH3-VSA` loses `-1.26 dB` FL2VA PSNR).
5. **Reject Token-Averaging & UNet-Era Methods on Multi-Cut Faces:**
   - `ToMe`/`VidToMe` (`-2.252` MiniMax-H3 EditQ), `PAB`/`OmniCache` (H3 is joint 3D attn, not factorized), `FasterCache` (no CFG at `guidance_scale=1.0`), `ToCa` (OOMs FlashAttention), `ClusCa`/`Δ-DiT` (`12–13 dB` PSNR), and UNet dilated-conv tiling (`DemoFusion`/`FouriScale`/`FreeScale`) all fail on H3.

---

## 3. Phased High-Fidelity Acceleration Ladder (Every Lever Verified Against `gold-04` 1080p & `gold-01` 720p)

### Phase A — Zero-Training Quick Wins (Days 1–2 · Zero New Weights · Zero Retraining · Target: **`~3.5×–5.0×` Faster 1080p**)

| Step | Lever | Exact Mechanism & Code Target | Expected Speedup & RAM Impact | Quality Risk |
| :---: | :--- | :--- | :--- | :--- |
| **A1** | **Precomputed / Rank-8 AdaLN + Bit-Lossless Fast Video VAE** (`Sol-H3` `2609.35110` + `FastVideo #2093`) | Precompute `(50L × 50t)` AdaLN table (`~1.5 GiB`) & drop `adaln_proj` weights; enable `FASTVIDEO_H3_VAE_TILE_BATCH=12` + `torch.compile` + `FASTVIDEO_H3_VAE_UINT8_PIXELS=1` on H3's 36L ViT VAE decoder. | **`-11.5 GiB` DiT RAM** (`49.8 → 38.3 GiB`!); **VAE decode `107.8s → ~35–42s` (`2.5×`)**; eliminates `13 GB/step` LPDDR5X AdaLN reads. | **`0.00%` loss** (`77.7 dB` VAE PSNR; AdaLN closer to FP64 than BF16!) |
| **A2** | **Upgrade Step-Reduction Engine (`GeoShrink + PoSTCache` vs. `res_2m / CAB-2 + GITS`)** (`2609.33723`, `2610.25664`, `2308.02157`, `2605.16736`) | A/B two `<80 LOC`, `+0.00 GiB` VRAM upgrades in `experiments/lib/fast_h3_loader.py` against `TaylorN2 (33f)`: **(i)** `GeoShrink + PoSTCache` at `22–25` NFEs (directly proven on MiniMax-H3: `33.14 dB` @ `20` NFEs!), **(ii)** `res_2m` / `CAB-2` + 20-min `GITS` exact dual-clock ODE at `24–28` NFEs (zero caching artifacts on faces/text!). | **`1.35×–1.50×` faster** than live `TaylorN2 (33f)` (**`2.0×–2.3×` vs 50-step**). | **Very low** (directly benchmarked on MiniMax-H3; A/B gated on `gold-04` faces & "Q2 STRATEGY REVIEW" text!) |
| **A3** | **Native `sm_121` `MXFP8` (`1×32`) or Modality-Split FP8 + `torch.compile`** (`2601.09555`, `FastVideo #2093`) | Run `torch._scaled_mm` native `sm_121` `MXFP8` (`BlockWise1x32`, or `[text]` BF16 + `[video|audio]` `195.8 TF` tensorwise FP8 + boundary blocks `0–1, 48–49` BF16) + persistent `torch.compile` (`TORCHINDUCTOR_COMPILE_THREADS=1`). | **`1.55×–1.75×` on ALL Linear FLOPs** (all resolutions!) + **`-18 GiB` DiT RAM** (`~22–24 GiB` compute weights → **FL2VA + Ref2VA BOTH resident simultaneously, `0.0s` swap!**). | **Low** (`98.87%–100.1%` MXFP8 recovery; isolates text/Token-0 outliers per 32 elems!) |
| **A4** | **Cache-Safe 1080p Sparse Attention (`LoSA + ALLOT` & `Spark-H3` / `Sol-Attn`)** (`2608.12032`, `2610.29441`, `2611.24256`, `FastVideo #2093`) | Run on already-installed `fastvideo_kernel` Triton 64-tile (keeping `[text | cond | audio]` 100% dense, `L0–L1` dense, warmup steps dense): A/B **LoSA 99%-mass freeze + ALLOT** vs. **Spark-H3** (`30–35%` density + anchor reweighting) vs. **NVlabs `Sol-Attn`** (`_CUTE_BACKENDS[(12,1)] = (12,0)`). | **`1.8×–2.4×` faster Attention** at 1080p (**`~1.35×–1.60×` E2E DiT** at 1080p, `~1.25×` at 720p). | **Low** (`LoSA` gives `0.00` extra loss w/ caching; `Spark-H3` `26.9–31 dB` on Base H3!) |
| **A5** | **Exact Algebraic `540p → 1080p` Spectral Progressive Diffusion + Native 1080p `<Picture 1>` Swap** (`2605.18736`, `2505.16864`, `2611.15983`, `2612.11383`) | Run Stage 1 (`shift_LR=6.0`, `960×544`, `5.5×` faster/step!) down to `t* ∈ [0.30, 0.40]`, apply exact 2D DCT/FFT Spectral Noise Expansion + TRACE one-time VAE offset, **swap `cond_v` to pre-encoded native `1920×1088` `<Picture 1>`**, keep `sched_a` strictly continuous, finish `15–20` full native `1920×1088` steps (`shift_HR=12.0`). | **`~1.8×–2.0×` multiplicative on 1080p!** | **Medium — MUST human-validate** on `gold-04` 1080p foreground + 5 distant faces & lip-sync vs. full-trajectory 1080p! |

### Phase B — Targeted `sm_121` Attention / Quantization Kernels & Drop-In Fast Decoders (Week 1–2 · Zero DiT Retraining)

| Step | Lever | Exact Mechanism | Expected Additional Gain | Quality Gate |
| :---: | :--- | :--- | :--- | :--- |
| **B1** | **Quantized FP8/8+8 Attention (`ffpa-attn FP8` `--arch sm_120f` OR `SageAttn2++ (8+8)` + `VC-Attention` V-Smooth)** (`2505.21136`, `2609.15810`, `cache-dit#1333`) | Replace `90.4 TFLOPS` BF16 Flash SDPA on dense/sparse steps with `sm_120f` FP8/INT8+FP8 attention + `P-Cast` reverse KV / `V-Smooth` (`2.85%` layer error on Base H3 — lowest of all tested kernels!). | **`1.45×–1.85×` on remaining Attention** (stacks with A1–A3 & A5!). | **High fidelity** (`ffpa_fp8 + DBCache` hit `28.18 dB` / `17.56` SI-SDR directly on Base H3!) |
| **B2** | **Ref2VA Depth-Adaptive Reference KV Caching (`RefAdapt-DiT` `2609.32415`)** | Skip redundant reference KV recomputation in deeper layers when `target_Q_drift × target_to_ref_mass < θ` (directly proven on Base MiniMax-H3!). | **`1.56×–2.10×` on Ref2VA** (`<Picture 1>` + `<Audio 1>` + multi-ref). | **`+0.133` EditQ / `0.991` CLIP/DINO** on Base H3! |
| **B3** | **`NVFP4A8` + Rank-4..32 `HSVDQuant` / `SVDQuant` (`305–336 TFLOPS` FlashInfer `cudnn` FFN / `cutlass` QKV)** (`2610.11315`, `2605.27003`, `sfumato-ai/tela`) | Quantize middle-layer compute weights to `NVFP4 (1×16)` + FP16 low-rank SVD outlier branch (`12.8 GiB` DiT), using FlashInfer `cudnn` for FFN (`336 TF`) and `cutlass` for QKV (`272 TF`). | **`~1.4×–1.6×` over `MXFP8`** (`~2.5×` over BF16 Linears!). | Validate strictly on `gold-04` 1080p faces vs. `MXFP8` (`-0.37%` VBench on Wan2.2-I2V). |
| **B4** | **Drop-In Fast H3 Video Decoder (`LiveVAE` `2611.34912` or NVlabs 24L `FastVideo #2093`)** | Swap 36L ViT decoder (`~35s` w/ A1) for `LiveVAE` (distilled directly on MiniMax-H3: `36.76 dB` 1080p PSNR > official VAE!) or NVlabs 24L (`9.36×` at 2K). | **1080p VAE decode `35s → ~10–15s`**! | Higher/equal 1080p PSNR (`36.76 dB`) — verify zero face softening. |

### Phase C — Optional Single-GB10 Cinema Distillation LoRA (1–2 Days Training · Unifies Speed + Track #2 + Track #3!)

- **`10–12` Step `PTD` LoRA (`arXiv:2610.11498`, EPFL+NVIDIA, proven on MiniMax-H3-33B)** + optional 150-step **`DFD` (`2606.18478`) + `PDMD` (`2609.35768`)** real-cinema polish:
  - Trains on **1× 128 GB GB10** in **24–48 hours** (`~68.3 GiB` peak unified RAM with `bf16_fp8_adaln` / `Sol-H3` AdaLN precompute + `r=64` LoRA + grad checkpointing — **`53.3 GiB` RAM FREE**!).
  - Cuts exact steps **`50 → 10–12` (`4.3×–5.0×` vs 50-step; `~2.2×` over Phase A2)** while simultaneously fixing Base-H3 oversharpening (`Saturation 0.520 → 0.357`) and sharpening distant faces!
- **Alternative Open Adapter Check:** Evaluate **`VDN-H3`** (`arXiv:2609.20744`, `github.com/OpenVDN/vdn-minimax-h3`, open H3 weights + 4 fused Triton kernels, frozen Base H3 + exact Softmax text/audio → `2.6–3.2×` per step at `-0.18 dB` FL2VA PSNR!).

---

## 4. Projected Cumulative Wall Times on Single GB10 (`:8080` `iie-gb10` Always Live)

| Stack Configuration | `640×352` (5.1s) | `1280×704` 720p (5.1s) | **`1920×1088` 1080p (3.75s)** | **`1920×1088` 1080p (5.1s)** | Resident DiT RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Current Live `:8092` (`bf16_fp8_adaln` + `TaylorN2 33f`)** | `4.8 min` (`291s`) | `23.0 min` (`1,382s`) | **`50.5 min`** (`3,029s`) | `~81 min` | `49.8 GiB` |
| **Phase A1+A2 (`Sol-H3` AdaLN + Fast VAE + `GeoShrink+PoST` / `res_2m+GITS` `24f`)** | `~3.4 min` | `~16.2 min` | **`~35.5 min`** | `~57 min` | **`38.3 GiB`** (`-11.5 GiB`!) |
| **+ Phase A3 (`MXFP8 1×32` + `torch.compile`)** | **`~2.1 min`** | **`~10.8 min`** | **`~24.5 min`** | `~41 min` | **`~22–25 GiB`** *(FL2VA+Ref2VA BOTH live!)* |
| **+ Phase A4 (`LoSA+ALLOT` / `Spark-H3` / `Sol-Attn` 1080p Sparse Attn)** | `~2.1 min` | **`~8.5 min`** | **`~16.5–18.5 min`** | **`~25–28 min`** | `~22–25 GiB` |
| **+ Phase A5 (`540p → 1080p` Spectral Progressive + 1080p `<Picture 1>` Swap)** | — | `~5.5 min` | **`~9.5–11.5 min`** | **`~14–16 min`** | `~22–25 GiB` |
| **+ Phase B (`ffpa-attn FP8` / `VC-Attn` + `NVFP4A8` + `LiveVAE`)** | **`~1.5 min`** | **`~4.0 min`** | **`~6.0–7.5 min`** | **`~9–11 min`** | **`~13 GiB`** |
| **+ Phase C (10–12 Step `PTD`+`DFD` Cinema LoRA)** | **`~0.8 min`** | **`~2.0 min`** | **`~3.0–4.0 min`** | **`~4.5–6.0 min`** | `~13 GiB` |

---

## 5. Immediate Execution Order (Strict One-Lever-at-a-Time Hill-Climb on `iteration_review.html`)

Every step is benchmarked on **`gold-04` (`640×352` fast gate → `1920×1088` face gate)** & **`gold-01` (`1280×704` exact GT gate)** and appended directly to `outputs/clips/optimization_iterations/iteration_review.html` so the user visually validates foreground & small background faces at every step:

1. **Experiment S2-1 (~30 min):** Implement **A1 (Precomputed AdaLN table + `FASTVIDEO_H3_VAE_TILE_BATCH=12` + `UINT8` streaming)** + **A2 (`GeoShrink + PoSTCache 24f` vs. `res_2m + GITS 26f`)** → measure exact 640p & 720p SSIM/PSNR/audio + 1080p VAE decode speedup.
2. **Experiment S2-2 (~45 min):** Benchmark **A3 (`sm_121` native `torch._scaled_mm` `MXFP8 1×32` vs. Modality-Split FP8 + `torch.compile`)** on GB10 → verify `TFLOPS`, RAM drop (`49.8 → ~24 GiB`), and strict `<2%` face/audio gate!
3. **Experiment S2-3 (~1 hr):** Prototype **A4 (`LoSA` 99%-mass freeze + `Sol-Attn` SM120 CuTe alias / `Spark-H3` on installed `fastvideo_kernel` Triton 64-tile)** at `1280×704` & `1920×1088` → verify zero audio/face degradation when stacked with A1–A3!
4. **Experiment S2-4 (~1 hr):** Prototype **A5 (`540p shift=6.0 → 1080p shift=12.0` Spectral Progressive Diffusion + native 1080p `<Picture 1>` swap + continuous `sched_a`)** on **`gold-04` 1080p** → put directly side-by-side against our full-trajectory `live_1080p_gold04.mp4` (`48.6 min`) so the user inspects all 5 distant background faces & Shot 3 portraits at **`~10–12 min`**!
5. **Deploy Winning Phase A Stack** live to `:8092` `hyperbridge-h3.service` (keeping BOTH `transformer` and `transformer_ref` co-resident if `MXFP8` brings DiT to `~24 GiB`!), then proceed to Phase B (`ffpa-attn FP8` / `VC-Attention` / `LiveVAE` / `RefAdapt-DiT`) and/or Phase C (`10–12` step `PTD`+`DFD` Cinema LoRA).
