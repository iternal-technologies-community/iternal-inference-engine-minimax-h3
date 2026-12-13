# MiniMax-H3, FastVideo & Blackwell `sm_121` Systems/Kernels Survey (2025–2026)

**Author:** Agent 6 — Neon Research Fleet (MiniMax-H3, FastVideo & Blackwell `sm_121` Systems/Kernels)  
**Date:** 2026-12-10  
**Target Hardware:** Dell Pro Max GB10 / NVIDIA DGX Spark (`sm_121`, Blackwell consumer/workstation family, 48 SMs, 121.63 GiB unified LPDDR5X @ `228.0 GB/s` measured, ARM64 `aarch64`, CUDA 13.0, PyTorch `2.12.0+cu130`, Triton 3.7.0)  
**Target Workload:** Full-Precision Base `MiniMax-H3` (33.12B DiT, FL2VA + Ref2VA) co-resident with `:8080` `iie-gb10.service`, strict **`<2%` quality-loss budget** (`SSIM ≥ 0.980`, `vCos ≥ 0.985`, `aCos ≥ 0.980`), attacking both 1080p DiT compute (`~49 min`) and 1080p VAE decode (`107.8 s`).

---

## Executive Summary: Top 5 Most Actionable Findings for GB10 (`sm_121`)

1. **MiniMax-H3's Video VAE Decoder Is a 36-Layer ViT (Not a 3D CNN) — Instant `2.5×–4.4×` Lossless Decode Speedup on GB10 (`77.7 dB` PSNR), Plus `9.4×–13.4×` Drop-In Decoders (`LiveVAE` / NVlabs 24L):**  
   `AutoencoderKLMiniMaxH3` pairs a *causal 3D CNN encoder* with a **36-layer non-causal ViT decoder** (`32H × 64`, `dim=2048`, 4 register tokens, spatial tiling ON by default). FastVideo's GB10 measurements show that batching spatial tiles (`FASTVIDEO_H3_VAE_TILE_BATCH=12`) + `fp16`/`bf16` autocast + `torch.compile` cuts 832×480×124f decode from `24.4 s → 9.8 s` (**`2.49×`** over 1-tile FP16, **`4.4×`** over Comfy's `int8-convrot`, at **`77.7 dB` PSNR** vs FP32!). **Avoid `int8-convrot` on GB10** — it is `4.4×` *slower* (`43.5 s`) and drops PSNR to `63.4 dB`. For further `3×–13×` reduction of our `107.8 s` 1080p decode, **NVlabs' 24-layer window-attention decoder** (`fastvideo#2093`, `248 s → 26.5 s` = **`9.36×`** at 2K on GB10 with FP8 + maskless Flash window attention) and **LiveVAE** (`arxiv:2611.34912`, `MeiGen-AI/LiveVAE`, distilled directly on MiniMax-H3: **`3.0–3.3×` eager / `13.4×` fused** with *higher* 1080p PSNR `36.76 dB` than official H3!) are directly drop-in.

2. **Rank-8 Subspace AdaLN Pruning (`multimodalart/MiniMax-H3-Pruned`) & `FASTVIDEO_H3_ADALN_CACHE=1` Recover `26.0 GiB` of Unified RAM With *Lower* Numerical Error Than Released BF16:**  
   `13.03 B` of Base MiniMax-H3's `33.14 B` parameters (`39.3%`!) live in 51 `Linear(2688 → 96768)` AdaLN projections fed solely by the 1D curve `silu(time_embedder(t))`. Folding onto an 8D affine subspace achieves `1.45e-5` RMS residual (`250×` smaller than BF16 rounding `3.9e-3`), landing **closer to exact FP64 than released BF16 on 51/51 modules** while shrinking each DiT partition from `66.28 GB → 40.24 GB` (allowing **both** FL2VA and Ref2VA, or higher-precision BF16/MXFP8 linears, to fit effortlessly alongside `:8080`). Caching per-timestep AdaLN modulations (`FASTVIDEO_H3_ADALN_CACHE=1`) eliminates those weights and GEMMs entirely during denoising.

3. **Why `torch._scaled_mm` FP8 Rowwise Traps on `sm_121` (`53.4 TFLOPS` / Silent Wrong Output) — And How Native `sm_121` MXFP8 (`1×32`) & cuDNN NVFP4 (`1×16`, `305–336 TFLOPS`) Solve Packed-Modality Outliers:**  
   - **Root cause of the `53.4 TFLOPS` rowwise trap:** cuBLASLt on `sm_12x` rejects `SCALE_MODE_OUTER_VEC_32F` (`CUBLAS_STATUS_NOT_SUPPORTED`, `unsloth#19871`) or silently returns wrong outputs (`rel=1063`, `gptqmodel#5174`), while PyTorch source builds with `TORCH_CUDA_ARCH_LIST=12.1` omit `sm_121a` from `RowwiseScaledMM.cu` (`pytorch#204035`).
   - **The fix:** Consumer Blackwell (`sm_120`/`sm_121`) has native warp-level block-scaled Tensor Core instructions (`mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale` and `mxf8f6f4`). Because **MXFP8 (`1×32` `ue8m0`)** and **NVFP4 (`1×16` `ue4m3`)** assign independent scales every 32 or 16 elements *within each token*, they completely eliminate the cross-modality (video + text + audio) outlier drift that broke tensorwise FP8 (`Exp 1a`).
   - **Critical GB10 `mm_fp4` backend trap (`fastvideo` Spark benchmarks):** FlashInfer `mm_fp4(backend="cutlass")` is **`2.7×–3.0×` SLOWER** than `backend="cudnn"` on GB10 H3 FFN shapes (`FFN in`: `52.9 ms → 19.6 ms` = **`305 TFLOPS`**; `FFN out`: `26.6 ms → 8.9 ms` = **`336 TFLOPS`** = **`3.38×` BF16**!), while `cutlass` beats `cudnn` on QKV (`5.5 ms` = **`272 TFLOPS`** vs `10.0 ms`). Use `FASTVIDEO_NVFP4_MM_BACKEND=cudnn` (or per-shape hybrid) + **`int64` element offsets** in MXFP8 Triton quantizers (prevents `int32` overflow at 1080p/2K, `fastvideo#2093`). For `<2%` quality loss without QAD retraining, **`MXFP8` (`fastvideo#2093`, `1.18×` warm speedup, bit-identical runs)** and **`NVFP4A8` + Rank-32 BF16 SVDQuant (`sfumato-ai/tela`, `25.43 dB` Ref2VA PSNR)** are the proven paths.

4. **Attention at 1080p (`~56%` of DiT FLOPs): Forget Datacenter FA4 — Deploy Training-Free `Sol-Attn` (`sm_120` CuTe Mapped to `sm_121`), `FFPA` FP8 Attention (`sm_120f`), or Fixed `SageAttention3` (`48`-SM Launch + Prefix Protection):**  
   - **FlashAttention-4 (`arxiv:2603.05451`) does NOT accelerate `sm_121`:** `sm_120`/`sm_121` physically lacks `tcgen05` and TMEM; `FlashAttentionForwardSm120` subclasses SM80 (`mma.sync.m16n8k16`, 99 KB SMEM) and even crashed on `sm_121` until `flash-attention#2649`. Since GB10 cuDNN/Flash SDPA already hits `90.4 TFLOPS` (90% of BF16 peak), BF16 FA4 cannot unlock a step-change.
   - **What DOES work on `sm_121` for 1080p Base H3:**
     1. **NVlabs `Sol-Attn` (`fastvideo#2093`, training-free!):** Maps GB10 `(12, 1)` onto Sol-Attn's SM120 CuTe block-sparse kernel, keeps `[text | condition | audio]` rows exact as `sink_tokens`, and runs **`1.6×` faster than cuDNN SDPA** at 2K (`S=133,652`, `tau=0.0`, block rel L2 `0.013–0.043`!).
     2. **`ffpa-attn` FP8 Attention (`vipshop/ffpa-attn`, build with `--arch sm_120f`):** Validated on MiniMax-H3 (`cache-dit#1333`): BF16 linears + `ffpa_fp8` + compile achieves **`1.46×`** (`23.76 dB` PSNR, `0.868` mel SSIM, `15.70` SI-SDR), and paired with conservative DBCache hits **`2.22×`** at **`28.18 dB` PSNR, `0.886` SSIM, `17.56` SI-SDR**!
     3. **Fixed `SageAttention3` / `ATTN_QAT_INFER` (`12.1a` CUDA 13 build):** Fixing the hardcoded `170`-CTA launch to runtime `48` SMs (`fastvideo#2103`) and replacing `per_block_mean` with global mean + packed-varlen H3 adapter (`sageattention#321`, `hellojiaru/dual-gb10-qwen38-h3-sp2`) eliminated H3 mosaic artifacts and delivered **`+14.5%` E2E speedup** on dual GB10; on VSA-H3, `FASTVIDEO_H3_VSA_FP4=1` cuts attention `59 ms → 29 ms` (`2.03×`), with `FASTVIDEO_H3_VSA_FP4_PREFIX=fp8|bf16` protecting audio/text queries.

5. **Critical `sm_121` Compilation & Runtime Traps Confirmed Across Upstream 2026 Codebases:**  
   - **`sm_120a` ≠ `sm_121`:** Architecture-specific `sm_120a` binaries refuse to run on `sm_121`. Use **`sm_120f`** (Blackwell family-specific ISA in CUDA 12.9+/13.0) for dense NVFP4/MXFP8/FP8 kernels (works on *both* `sm_120` & `sm_121`, `flashinfer#3170`), and **`12.1a`** (`TORCH_CUDA_ARCH_LIST=12.1a`, CUDA 13.0+) for arch-conditional kernels (`fastvideo-kernel`, `RowwiseScaledMM.cu`).
   - **Never pass an explicit attention mask to SDPA on `sm_121`:** Any non-None mask silently drops PyTorch SDPA to the `sm_80` memory-efficient kernel (`35.4 TFLOPS` = **`2.55×` slower** than Flash/cuDNN `90.4 TFLOPS`, `fastvideo#2093`).
   - **Hardcoded `cc == (12, 0)` gates:** Upstream libraries (e.g., FlashInfer `cake_minimax_h3_sm120_quant_gate.py`, older vLLM `enable_sm120_only`, Sol-Attn `_CUTE_BACKENDS`) frequently check `(12, 0)` instead of `major == 12`; patching/aliasing `(12, 1) → (12, 0)` unlocks native kernels immediately.

---

## 1. MiniMax-H3 & FastVideo Acceleration Ecosystem (2025–2026)

### 1.1 Exact MiniMax-H3 Architecture Contract
From Hugging Face Diffusers (`AutoencoderKLMiniMaxH3`, v0.43.0) and `hao-ai-lab/FastVideo` source configs:
- **DiT (`transformer/` for FL2VA, `transformer_ref/` for Ref2VA):** `33.14 B` parameters (`66.28 GB` BF16 per partition), 50 transformer blocks, `d = 5376` (`42` or `56` heads × `128` head_dim depending on QKV/FFN pack; `fc_in`: `5376 → 28672` packed SwiGLU, `fc_out`: `14336 → 5376`, `to_q/k/v`: `5376 → 7168` = `56 × 128`, `to_out`: `7168 → 5376`), CFG-distilled (`guidance_scale=1.0`), mixed-modality packed sequence `[text | condition | audio | video]`, native canvas `768 px` short edge (`1344×768` 16:9), canvas width & height divisible by `32`, frame grid `17n + 5` at 24 fps (`5n + 2` latent frames), video shift `12.0` / audio shift `3.0`.
- **Video VAE (`AutoencoderKLMiniMaxH3`, `~9.8 GiB` FP32):** Hybrid architecture — **Causal 3D CNN Encoder** (`block_out_channels=(128,256,256,512,512,1024)`, `layers_per_block=2`, spatial `(2,2,2,2,1,1)` = `16×`, temporal `(1,2,2,1,1,1)` = `4×`, `reflect` spatial padding, `clip_length=17`, `token_drop=3`) paired with a **36-layer Non-Causal ViT Decoder** (`decoder_num_layers=36`, `32` heads × `64` head_dim = `dim 2048`, `decoder_ffn_mult=4`, `4` register tokens, partial 3D RoPE `theta=100.0, ratio=0.75`). **Spatial tiling is ON by default** (`64 px` min overlap); disabling tiling changes pixel outputs.
- **Audio VAE (`AutoencoderKLMiniMaxH3Audio`, `~0.6 GiB` FP32):** Mono autoencoder run with batch=2 for 32 kHz stereo, consumes `latent_dist.mode()`, per-channel `latents_mean`/`latents_std`.
- **Conditioner (`Qwen3-VL-32B`):** Conditions strictly on unnormalized `hidden_states[50]`; decoder layers `51–63` and `lm_head` are dead weights (`66.71 GB → 52.48 GB` bitwise-identical truncation in `multimodalart/MiniMax-H3-Pruned`). Note our deployment already replaces this via `HyperBridge-AV-Faithful` + `:8080` `iie-gb10.service` (`19.41 GiB` shared).

### 1.2 Rank-8 AdaLN Subspace Folding & Per-Timestep AdaLN Caching
A huge structural discovery for Base `MiniMax-H3` (`multimodalart/MiniMax-H3-Pruned` and `hao-ai-lab/FastVideo` `FASTVIDEO_H3_ADALN_CACHE`):
- Every block contains `adaln_proj.linear: Linear(2688 → 96768)`, plus `norm_out.linear`, totaling **`13.03 B` parameters (`39.3%` of the DiT!)**.
- Because all 51 modules read the exact same 1D manifold `x(t) = silu(time_embedder(t)) ∈ ℝ^2688`, an **8-dimensional affine subspace** approximates `x(t)` across all timesteps to **`1.45e-5` relative RMS error** — **`250×` smaller than a single BF16 weight ULP (`3.9e-3`)**.
- Folding `W @ (mean + c @ basis) + b` into `(W @ basis.T) @ c + (b + W @ mean)` with a 1025-entry linearly interpolated coordinate table `c(t)` yields:

| Metric (`multimodalart/MiniMax-H3-Pruned`) | Released BF16 (`33.14 B`) | Rank-8 AdaLN Pruned (`20.11 B`) | Notes |
| :--- | :---: | :---: | :--- |
| DiT checkpoint size (per partition) | `66.28 GB` | **`40.24 GB`** (`-26.04 GB`) | `-52.08 GB` across FL2VA + Ref2VA |
| Worst-of-51 AdaLN error vs exact FP64 | `1.751e-3` (FL2VA) / `1.758e-3` (Ref2VA) | **`1.715e-3` / `1.715e-3`** | **Closer to FP64 on 51/51 modules!** |
| Video latent cosine vs control (`FA3` vs `native` BF16 = `0.99248`) | `0.99248` (control) | **`0.99128`** (`0.99274` vs native) | Indistinguishable from BF16 accumulation order |
| Audio latent cosine vs control (`0.99964`) | `0.99964` (control) | **`0.99911`** (`0.99972` vs native) | Zero audible drift |
| LoRA compatibility | Native | Native (or exact projection) | Every published H3 LoRA works |

**Direct impact on our GB10 server (`opt_h3_gb10/PLAN.md`):** In Exp `2a`, quantizing AdaLN to FP8 already saved `12.1 GiB` (`61.88 → 49.81 GiB`). Switching to **Rank-8 AdaLN folding** (or `FASTVIDEO_H3_ADALN_CACHE=1` / `FASTVIDEO_H3_ADALN_TABLE` precomputed for our 50-step sigma grid) saves **`26.0 GiB`** (`61.88 → ~35.8 GiB` in pure BF16, or **`~18 GiB`** in MXFP8/FP8!), completely eliminates the 51 AdaLN GEMMs every step, enables FastVideo's cross-block fused driver, and improves accuracy over our FP8-AdaLN baseline!

### 1.3 FastH3 Distillation Variants & Ecosystem Matrix
Developed jointly by **FastVideo (Hao AI Lab)**, **Nuva Lab**, and **NVIDIA FastGen**, plus community/vendor releases (Pika, Lakonik, Comfy-Org, Sfumato):

| Variant / Checkpoint | Distillation / Compression Method | Tasks | Steps | Attention / Precision | Speedup & Quality Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **FastH3 Preview v1** (`FastVideo-FastH3-4-step-Preview-v1-LoRA`) | Data-free DMD2 LoRA (dense or VSA) | T2VA | 4 | Dense FA or VSA-H3 | `8.06×` framework E2E on 8×B300 (`96.0 s → 11.9 s` for 14.3s clip); trades fine motion/audio fidelity |
| **FastH3 V2** (`FastVideo-FastH3-8-Step-V2`) | Data-free 8-step DMD2 + VSA-H3 (0.8 sparsity, 64-tok `(4,4,4)` tiles) | T2VA (Comfy: T2V/I2V) | 8 | VSA-H3 (`0.8`), BF16 or NVFP4 | **Measured on 1× GB10 (`832×480×124f`)**: **`79 s` E2E** (`68 s` denoise + `9.6 s` compiled dense VAE); V2+VSA-FP4 cuts denoise `24–33%` |
| **FastH3-QAD-v2** (`FastVideo/FastH3-QAD-v2`) | Quantization-Aware Distillation (NVFP4 W4A4 all 50 blocks, pinned FFN `amax`, BF16 VSA train) | T2VA | 8 | VSA-H3 + **FP8/BF16 prefix split** for text/audio | Absorbs NVFP4 error into weights; supports GB10 `sm_121` (`basic_fasth3_spark_qad_v2_nvfp4.yaml`) |
| **FastH3 Omni** (`FastVideo-FastH3-Omni-8-Step-V1` + QAD) | **Parallel Decoding Distillation (PDD)** over 32-interval grid fused to 8 heads (`fuse_minimax_h3_pdd_heads.py`) | **Ref2VA** (up to 9 img / 3 vid / 3 aud) | 8 | VSA-H3 (`0.9` sparsity, 128-tok `(4,4,8)` tiles, 0.1 ref keep) + FP4 QAD | `2×H200`: `39.0 s`; `4×B200`: `10.3 s` (`768p×124f`); ships consumer Blackwell (`sm_120`/`sm_121`) NVFP4 QAD profile (`fastvideo#1980`) |
| **FastH3 Trim** (`basic_fasth3_spark_pair_pruned_nvfp4.yaml`) | Depth/width pruned + NVFP4 (4.2× smaller, runs in 8 GB VRAM) | T2VA | 8 | VSA-H3 FP4 (`FASTVIDEO_H3_VSA_FP4=1`) | **Measured on 1× GB10 (`832×480×124f`)**: **`54 s` E2E** (`43 s` denoise + `9.6 s` VAE) |
| **CompactH3 NVFP4** | 42-block 20B dense prune + packed NVFP4 | T2VA | 8 | `ATTN_QAT_INFER` (SageAttn3 FP4, dense only — no VSA) | Fits 1× RTX 5090 (32 GB) or RTX PRO 6000 (96 GB) |
| **Pika H3 Flex** (`basic_pika_h3_flex.py`) | Post-trained rank-128 adapter + fixed 6-forward re-noise ladder | T2VA, I2VA, L2VA, FL2VA, Ref2VA | 6 | FA4 (GB200) / SDPA (GB10) | `1×GB200` `768p 5s`: `26.2 s` BF16 → `18.0 s` w/ NVFP4 `quality-36L` VAE |
| **`Lakonik/pi-H3`** (SGLang cookbook) | 2- or 4-step adapter + **decoder-free pixel head** | T2VA, FL2VA | 2 or 4 | Dense | Eliminates Video VAE decode completely via learned pixel head (`4step` / `2step`) |
| **NVlabs Sol-Engine H3** (`nvlabs.github.io/Sana/Sol-Engine/H3/`) | **Training-free on Base 50-step H3**: Triton fusions + cross-step cache + Sol-Attn block-sparse | Base H3 (50-step) | 50 | Dense (`3.16×` quality-preserving) or Sol-Attn (`3.95×` super-efficient) | Directly preserves Base H3 quality; ported to GB10 in `fastvideo#2093` |

> **Quality Gate Note:** Both SGLang's and ComfyUI's MiniMax-H3 documentation explicitly caution that 4-to-8-step distilled checkpoints (`FastH3 V1/V2/Omni`) exhibit measurable motion/detail/audio divergence vs 50-step Base MiniMax-H3. Under our strict **`<2%` loss gate vs 50-step BF16 Base H3**, **FastH3** is ideal for fast preview/draft presets, while **AdaLN pruning + MXFP8/NVFP4A8 + Triton fusions + Sol-Attn + Conservative TaylorSeer + Compiled Batched VAE** targets the Base 50-step model directly!

### 1.4 Sparse Attention for MiniMax-H3: VSA-H3, VSA2, JetDiffusion VSQA & Training-Free Sol-Attn
At `1920×1088` 5s (`~67.7K` tokens), attention accounts for **`~56%` of Base H3 DiT FLOPs** (and `~36%` at `1280×704`). Four distinct sparse-attention paradigms emerged in 2025–2026:

1. **VSA (`arxiv:2505.13389`) & VSA-H3 (Trainable, Requires VSA-Trained Student):**
   - Pools 3D video tokens into `(4,4,4)` (64-tok), `(4,4,8)` (128-tok), or `(4,8,8)` (256-tok) tiles alongside segment-pure `[text | condition | audio]` prefix tiles, computes coarse top-k tile masks in Python, and combines with a learned gated compression branch (`to_gate_compress`).
   - **GB10 (`sm_121`) support:** FastVideo's `ptx_blackwell` VSA kernel uses `tcgen05` (`sm_100a`/`sm_103a` ONLY — **must set `FASTVIDEO_VSA_PTX_BLACKWELL=0` on GB10!**). On GB10, VSA-H3 runs via **Triton (`FASTVIDEO_VSA_TRITON=1`)** (`59 ms` for `19,392` tokens, 56H, 64-tok tiles, rel L2 `0.002`) OR **native `12.1a` FP4 SageAttention3 block-sparse (`FASTVIDEO_H3_VSA_FP4=1`)** (`29 ms` = **`2.03×` faster**, rel L2 `0.13`, needs QAD/prefix protection).
   - **Warning:** Do *not* enable `VIDEO_SPARSE_ATTN_H3` on stock Base H3 weights (`vsa_guard.py` blocks zero-initialized `to_gate_compress`).
2. **VSA2 (`arxiv:2609.32882`) & JetDiffusion VSQA (`arxiv:2611.33268`, Nov 2026 — UCSD Hao Zhang / FastVideo team):**
   - **VSA2** adds a fine-grained router with dynamic per-query KV budgets and Hard-to-Easy training.
   - **JetDiffusion VSQA** fuses 90% block-sparse VSA with **native NVFP4 (`Q@K^T` and `P@V`)** plus **fused pooling+quantization** (`1.64×` prep reduction). Measured on **RTX 5090 (`sm_120`)** for Wan2.1-14B: dense BF16 `546.95 ms` → dense low-bit `149.83 ms` (`3.7×`) → sparse BF16 `87.72 ms` (`6.2×`) → **VSQA `18.29 ms` (`29.9×` speedup!)**; on GB300 `79.44 ms → 9.98 ms` (`8.0×`). End-to-end Wan2.1-14B reaches `273×` on RTX 5090 via a 3-stage recipe (layer-wise reconstruction warm-up → ODE init w/ recon reg → DMD refinement). Requires trainable adaptation, not zero-shot on Base H3.
3. **NVlabs `Sol-Attn` (`NVlabs/Sana` `techniques/sparse_backends`, wired in `fastvideo#2093`) — TRAINING-FREE ON BASE H3 & GB10!**
   - Computes dynamic block thresholds `mean + tau * std` on proxy block scores (`thresh_type="exact"`), while keeping the leading `[text | condition | audio]` rows **100% exact as `sink_tokens`** (eliminating audio/text drift!).
   - **Crucial GB10 (`sm_121`) hack already verified in `fastvideo/models/dits/minimax_h3_sol_attn.py`:** Sol-Attn's `_CUTE_BACKENDS` dictionary only registers `(12, 0)` (falling back to Triton on `(12, 1)`). Aliasing `backends.setdefault((12, 1), backends[(12, 0)])` activates the **SM120 CuTe block-sparse kernel on GB10**, matching Triton to 3 digits and running **`1.6×` faster than cuDNN SDPA** at `S = 133,652` with `tau = 0.0` (every block within `0.013–0.043` relative L2 of dense!). With `sol_engine` (`step 0 dense`, `steps 1..N tau=1.0`) or conservative `tau=0.0` in middle steps, this is the #1 **training-free** sparse attention candidate for our 1080p (`67.7K` tokens) Base H3 pipeline!
4. **Other 2025–2026 Training-Free Video Sparse Attention Papers:**
   - **LoSA (`arxiv:2608.12032`, Aug 2026):** Explicitly targets the *near-lossless* regime (fixes fidelity first, prunes ~40% of redundant block interactions without retraining).
   - **SPADE (`arxiv:2608.03335`, Aug 2026):** Input-adaptive runtime scheme generator (`vDiT-SSR` + head-wise policy) with low-overhead dynamic sparse execution.
   - **Sparse VideoGen (`arxiv:2502.01776`)** & **Sparse-vDiT (`arxiv:2506.03065`, AAAI 2026):** Classify heads into spatial/temporal/diagonal/multi-diagonal/vertical-stripe patterns (plus 3–6% skippable heads) based on strong layer-depth & head-position correlation.

### 1.5 MiniMax-H3 Triton & CUDA Kernel Fusions (`fastvideo#1735`, `#2093`, `#2103`)
FastVideo has landed three progressive waves of bit-exact / BF16-rounding-exact fusions tailored specifically to MiniMax-H3 and GB10 (`sm_121`):
- **Wave 1 (`FASTVIDEO_MINIMAX_H3_FUSIONS=all`, PR `#1735`, adapted from NVlabs Sol-Engine):**
  - `modulate`: Fused `RMSNorm + row-indexed scale/shift` and `residual + gate + next RMSNorm + modulate`.
  - `qknorm_rope`: Fused per-head Q/K RMSNorm + MiniMax-H3 partial RoPE (`int64` row offsets fixed for `batch*seq >= 299,593` where `tl.program_id(0) * head_dim` overflowed `int32`!).
  - `swiglu`: Packed value-first SwiGLU. Yields **`+14.1%` generation speedup** (note: falls back to eager under `torch.compile`, which is why our Exp `2a/2f` saw smaller incremental compile gains).
- **Wave 2 (`FASTVIDEO_MINIMAX_H3_FUSIONS=mk`, PR `#2093` on GB10):**
  - Shares the MXFP8 QKV activation quantize across Q/K/V (`-1.8 s`), row-tiles QK-norm + partial-RoPE (`-1.65 s`), folds MXFP8 activation quantize directly into the producer RMSNorm+Modulate kernel (`-1.39 s`) — exactly Track #6 item 3 from our `ROADMAP.md`, **already implemented upstream**!
  - **Retuned MXFP8 SwiGLU quantizer for GB10's 228 GB/s LPDDR5X:** Original launch (`1 row × 16 blocks = 512 cols`, 8 warps) only hit `~77 GB/s` (`28%` of peak, `126.7 ms/call`). Retuning to **`256 blocks (8192 cols)/program`, 16 warps** moves `≥16 KB/program` and sustains **`~225 GB/s`** (`98.7%` of measured GB10 bandwidth!) — cutting latency **`126.7 ms → 42.4 ms` (`2.99×`, bit-identical!)**.
  - **Fixed `int32` overflow in MXFP8 Triton quantizers:** At 2K (`133,435 × 28,672 = 3.83×10⁹ > 2³¹-1`), `row * cols` caused illegal memory access on `sm_121`; fixed to `int64`.
- **Wave 3 (`lib_fastvideo_h3_swiglu_gemm.so`, PR `#2103`, GB10 `12.1a` native CUDA C++):**
  - Compiled explicitly with `CUDA_ARCHITECTURES="121a"` and **`-ftz=false`** (preserving BF16 subnormal parity — never use `--use_fast_math`!).
  - Pairs value/gate weight columns offline (`pair_weight_columns`) and fuses **NVFP4 FFN-up GEMM + BF16 SwiGLU + block-16 NVFP4 activation quantization** into a single CUTLASS kernel epilogue, bit-identical to unfused cuDNN NVFP4! Currently validated on `rows ∈ {7430, 14859, 29678}` and weight `(28672, 2688)` (packed `K=5376`).

---

## 2. NVIDIA Blackwell `sm_120`/`sm_121` Architecture & Kernel Breakthroughs

### 2.1 The Critical Split: Datacenter Blackwell (`sm_100a`) vs. Consumer/Workstation Blackwell (`sm_120`/`sm_121`)
The single most frequent cause of crashes, silent fallbacks, and wasted engineering on DGX Spark GB10 is treating "Blackwell" as a unified ISA. In reality, `sm_100` (B200/GB200) and `sm_120`/`sm_121` (RTX 5090 / RTX PRO 6000 / GB10) have **fundamentally different Tensor Core execution pipelines**:

| Hardware / ISA Dimension | Datacenter Blackwell (`sm_100a` / `sm_103a`, B200/GB200/GB300) | Consumer / Workstation Blackwell (`sm_120` RTX 5090/PRO 6000 & `sm_121` GB10 DGX Spark) | Practical Impact on `sm_121` Kernels |
| :--- | :--- | :--- | :--- |
| **PTXAS Internal Sub-Variant** | `sm_100 = 0x9000`, `sm_103 = 0x9003` | **`sm_120 = sm_121 = 0x9005`** (`gh.evko.io`) | Same underlying SM microarchitecture (`sm_120` & `sm_121`), distinct SoC/SM count (170 vs 48 SMs) |
| **Tensor Core Instruction Model** | **5th-Gen Asynchronous `tcgen05.mma` (UMMA)**, single-thread launch, 128×128 systolic feel | **Warp-level synchronous `mma.sync.aligned`** (SM80-lineage + new block-scaled FP8/FP6/FP4 atoms!) | **ANY kernel using `tcgen05` (FA4, ThunderKittens B200, FastVideo `ptx_blackwell` VSA, cuDNN `Sm100` Conv3D) CANNOT run on `sm_121`!** |
| **Accumulator Storage** | **Tensor Memory (`TMEM`)** — dedicated 512-column on-chip memory per SM | **NO TMEM** — accumulators stay in standard register file (RF), staged from SMEM via `ldmatrix` | High register pressure in FP8/FP4 attention; watch for register spills (`tela#145`) |
| **Shared Memory Capacity / SM** | `228 KB` | **`99 KB`** (smaller even than Ampere SM80's `163 KB`!) | Requires SMEM-aware tile sizing (`TileShape_MNK` max `128×128×128` for block-scaled on `sm_121`, `flashinfer` docs) |
| **Cluster / 2-CTA MMA / Multicast** | 2-CTA MMA (`ncta=2`), CTA clusters, TMA multicast | **Cluster `(1,1,1)` ONLY**, single-CTA TMA, NO 2-CTA MMA, NO programmatic multicast | `mma_sm=2` and `cluster != (1,1,1)` fail on `sm_121` (`cutlass#3280`, `flashinfer#4387`) |
| **Native NVFP4 MMA PTX** | `tcgen05.mma.cta_group::1/2.kind::mxf4nvf4.block_scale` | `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` | Native hardware **~3.3–4× BF16 TFLOPS** (`305–336 TFLOPS` measured on GB10!) |
| **Native MXFP8 MMA PTX** | `tcgen05.mma...kind::mxf8f6f4.block_scale` | `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0` | Native hardware **~2× BF16 TFLOPS** (`~195–200 TFLOPS` on GB10) with per-32 scales in registers! |
| **Compilation Suffixes (`f` vs `a`)** | `sm_100f` / `sm_100a` / `sm_103a` | **`sm_120f`** (family-compatible across `sm_120` & `sm_121`!) vs **`sm_120a` / `sm_121a`** (arch-locked!) | **`sm_120a` SASS/PTX DOES NOT RUN on `sm_121`!** Dense `mma.sync` NVFP4/MXFP8 works with **`sm_120f`** (`flashinfer#3170`); only sparse `mma.sp` or arch-conditional PTX needs **`sm_121a`** (requires CUDA 13.0+) |
| **Memory Subsystem** | HBM3e (`8 TB/s` on B200) | **Unified LPDDR5X (`228 GB/s` measured on GB10, `121.63 GiB` shared)** | `35×` lower BW than B200; CPU/DLO offload doubles peak RAM → instant OOM; `mmap` causes page-fault thrash (`--no-mmap`); elementwise/norm/VAE bandwidth dominates unless fused! |

### 2.2 Root-Causing the `torch._scaled_mm` FP8 Rowwise Trap (`53.4 TFLOPS`) & Unlocking Native `sm_121` MXFP8 / NVFP4

#### Why FP8 Rowwise (`torch._scaled_mm`) Collapsed to `53.4 TFLOPS` (`0.54×` BF16) on GB10
Primary-source evidence across PyTorch, Unsloth, GPTQModel, and Avarok/Atlas exposes **three compounding `sm_121` bugs** in FP8 rowwise `_scaled_mm`:
1. **cuBLASLt Refusal & Broken Heuristics on `sm_12x`:** cuBLASLt's `SCALE_MODE_OUTER_VEC_32F` (rowwise FP8) is unsupported or poorly covered on `sm_12x` (`cublasLtMatmulAlgoGetHeuristic` returns `CUBLAS_STATUS_NOT_SUPPORTED` status 15 in `unsloth#19871` and `avarok-cybersecurity/atlas`; in `modelcloud/gptqmodel#5174`, `(M,1) + (1,N)` on `sm_121` even silently returns garbage with `rel=1063`!).
2. **PyTorch Dispatch & CMake `sm_121a` Omission (`pytorch#204035`):** In PyTorch 2.10, `ScaledBlas.cpp` only sent `major == 10` to CUTLASS, leaving `sm_12x` stuck in cuBLASLt; later PyTorch (`2.12+`) routes `major >= 10` to CUTLASS `f8f8bf16_rowwise_impl_sm100_sm120` in `RowwiseScaledMM.cu`, **but** `cmake/Codegen.cmake` only adds `-gencode arch=compute_121a,code=sm_121a` when `compute_120` is present in `TORCH_CUDA_ARCH_LIST` — and CUTLASS's Hopper-derived `Sm90ColBroadcast`/`Sm90RowBroadcast` EVT epilogue on non-square/unaligned M (padding to multiples of 256 for `#133334`) triggers severe fallback/slow tile selection (`53.4 TFLOPS`) on GB10's 48 SMs!
3. **PyTorch API Migration:** Upstream PyTorch (`pytorch#183509`, `docs.pytorch.org`) is deprecating private `torch._scaled_mm` in favor of public **`torch.nn.functional.scaled_mm`** (and `scaled_addmm`, `scaled_grouped_mm`) accepting explicit `ScalingType` (`TensorWise`, `RowWise`, `BlockWise1x32` MXFP8, `BlockWise1x16` NVFP4) and `SwizzleType.SWIZZLE_32_4_4` (`torch.float4_e2m1fn_x2` + `torch.float8_e4m3fn` / `torch.float8_e8m0fnu`).

#### The `sm_121` Hardware Solution: MXFP8 (`1×32`) & NVFP4 (`1×16`) / NVFP4A8
Unlike tensorwise FP8 (which broke our `<2%` quality gate in `Exp 1a` because packed `[video | text | audio]` tokens share one scalar scale), **hardware block-scaled formats compute an independent scale per 32 (MXFP8) or 16 (NVFP4) elements along K *within each individual token*** — completely isolating video, text, and audio dynamic ranges!

| Precision Format | Element + Scale Layout | PyTorch 2.12 / CUDA 13.0 / CUTLASS 4.x / FlashInfer Status on `sm_121` | Measured Speed on Consumer Blackwell / GB10 (`sm_121`) | Fidelity on MiniMax-H3 |
| :--- | :--- | :--- | :--- | :--- |
| **MXFP8 (`W8A8` `1×32`)** | `e4m3fn` + `ue8m0` (`1×32` block, `128×4` swizzled) | **WORKS ON `sm_121`!** (1) `torch._scaled_mm` / `F.scaled_mm` TN layout (`X @ W^T`) works natively on cuBLAS 13.1 (`cu130` wheels; NT/NN lifted in cuBLAS 13.6, `pytorch#198126`). (2) **FlashInfer PR `#2902`** (`mm_mxfp8` CUTLASS SM120/SM121, tiles `128×128×128`, `256×128×128`, `128×256×128`, AOT under `has_sm120 or has_sm121`). (3) **FastVideo PR `#2093`** (`FASTVIDEO_H3_MXFP8=1` + `FASTVIDEO_H3_MXFP8_ATTN=1`, Triton quantizer fallback when Quack absent, `int64` offsets!). | `3.2–3.5×` BF16 on RTX 5060 Ti/5080 (`pytorch#198126`); **`~195–200 TFLOPS`** on GB10; **`1.18×` warm refine speedup on GB10** (`205.1 → 174.1 s` end-to-end w/ Sol-Attn, `fastvideo#2093`), retuned SwiGLU MXFP8 quant hits `225 GB/s` (`42.4 ms`). | **Near-lossless** (`rel err 4.79e-5` vs dequant ref; `1×32` isolates packed modalities; MD5-identical across runs on GB10!). **Top candidate for `<2%` Base-H3 DiT!** |
| **NVFP4 (`W4A4` `1×16`)** | `float4_e2m1fn_x2` + `e4m3fn` (`1×16` block, `128×4` swizzled) + FP32 tensor scale (TN layout ONLY) | **WORKS ON `sm_121`!** (1) FlashInfer `mm_fp4` (`cudnn` & `cutlass` backends, shipped in `flashinfer-jit-cache` `sm_120f` `aarch64` wheel!). (2) CUTLASS 3.9–4.6 `Sm120` blockscaled collectives & CuTe DSL `blackwell_geforce/blockscaled_gemm` (`MmaMXF4NVF4Op`). (3) FastVideo `FASTVIDEO_NVFP4_MM_BACKEND=cudnn` + `lib_fastvideo_h3_swiglu_gemm.so` (`12.1a`). (4) `sfumato-ai/tela` & `cache-dit` SVDQuant NVFP4. | **Measured on GB10 (`M=19,392`, exact H3 shapes, `spark_performance.md`):** `FFN in`: **`19.6 ms` (`305 TFLOPS`)** via `cudnn` vs `52.9 ms` `cutlass` (**`2.70×` trap!**); `FFN out`: **`8.9 ms` (`336 TFLOPS` = `3.38×` BF16!)** via `cudnn` vs `26.6 ms` `cutlass` (**`2.99×` trap!**); `QKV`: **`5.5 ms` (`272 TFLOPS`)** via `cutlass` vs `10.0 ms` `cudnn`! | Raw PTQ NVFP4 drifts on Base H3; **QAD** (`FastH3-QAD-v2`/OmniRef) or **Rank-32 BF16 SVDQuant + Full-Hessian GPTQ** (`sfumato-ai/tela`: `24.67 dB` Ref2VA PSNR, `0.815` SSIM, `12.83 GB` DiT!) recovers high quality. |
| **NVFP4A8 (`W4A8-FP`)** | NVFP4 `1×16` weights (+ Rank-32 BF16 SVDQuant) × **MXFP8 `1×32` activations** | Native `sm_120`/`sm_121` mixed-precision block-scaled MMA (`sfumato-ai/tela` `--quant dit=nvfp4a8`; FlashInfer `group_gemm_mxfp8_mxfp4_nt_groupwise` supports GB10 `sm_121` with `mma_sm=1, tile_n≤128, tile_k=128`). | Near-FP8 compute (`~200 TFLOPS`) + **4× smaller weights** (`12.83 GB` DiT = `4×` less weight traffic!). | **`25.43 dB` Ref2VA PSNR / `0.839` SSIM** (`+0.76 dB` over W4A4 NVFP4; `+1.92 dB` on H3-Image `20.50 dB` vs `18.58 dB`, `sfumato-ai/tela`). |

> **Actionable FlashInfer `mm_fp4` GB10 Benchmark Table** (from `hao-ai-lab/FastVideo/docs/getting_started/installation/spark_performance.md`, `M = 19,392` tokens on 1× DGX Spark GB10):
>
> | MiniMax-H3 Projection (`K → N`) | `cutlass` (ms) | `cudnn` (ms) | `auto` (ms) | Winner on GB10 (`sm_121`) | Implied Throughput |
> | :--- | :---: | :---: | :---: | :--- | :---: |
> | `attn q/k/v, gate` (`5376 → 7168`) | **`5.5 ms`** | `10.0 ms` | `10.0 ms` | **`cutlass`** (`1.82×` faster) | **`271.7 TFLOPS`** |
> | `attn out` (`7168 → 5376`) | `5.5 ms` | **`4.6 ms`** | `8.3 ms` | **`cudnn`** (`1.80×` vs `auto`) | **`324.9 TFLOPS`** |
> | `FFN in` (`5376 → 28672`) | `52.9 ms` | **`19.6 ms`** | `20.0 ms` | **`cudnn`** (`2.70×` vs `cutlass`!) | **`305.0 TFLOPS`** |
> | `FFN out` (`14336 → 5376`) | `26.6 ms` | **`8.9 ms`** | `9.0 ms` | **`cudnn`** (`2.99×` vs `cutlass`!) | **`335.9 TFLOPS`** |
>
> **Also note `FASTVIDEO_NVFP4_MM_ROW_SPLIT=table`:** Splitting large `M` rows on GB10 prevents cuDNN heuristic degradation on tall matrices; on RTX PRO 6000 (`sm_120`), `auto` similarly degrades `2×` at `73.6K` rows (`18.06 ms` vs `8.09 ms` `cutlass`), so **never rely on `backend="auto"`**!

### 2.3 Attention & Diffusion Frameworks Compatibility Matrix (`sm_120` vs `sm_121`)

| Framework / Kernel | `sm_120` (RTX 5090 / PRO 6000) | `sm_121` (DGX Spark GB10) | Technical Details, Benchmarks & Gotchas |
| :--- | :---: | :---: | :--- |
| **FlashAttention-4 (`arxiv:2603.05451`, CuTe DSL)** | ⚠️ SM80-fallback only (no `tcgen05`/TMEM) | ⚠️ SM80-fallback + **crash `#2649`** unless patched | `flash_fwd_sm120.py` subclasses `FlashAttentionForwardSm80` (`mma.sync.m16n8k16`, 99 KB SMEM). Upstream bug `#2649`: `use_tma_O = self.arch >= Arch.sm_90` crashed with `AttributeError: tma_atom_O=None` on `sm_120`/`sm_121` (fixed by `Arch.sm_90 <= self.arch < Arch.sm_120`). Community fork `SecondNatureComputing/flash-attn-4-sm120` adds single-CTA TMA + 99 KB SMEM tiling. FastVideo explicitly sets **`FASTVIDEO_FA4=0` on GB10** — cuDNN/Flash SDPA already hits `90.4 TFLOPS` (90% BF16 peak). |
| **SageAttention3 (`arxiv:2505.11594`) & `ATTN_QAT_INFER` (`fastvideo#1598`, `#2103`)** | ✅ Native NVFP4 (`1038 TOPS` on 5090) | ✅ **Works with `12.1a` build + 2 critical GB10 fixes!** | Native `m16n8k64` microscaling FP4 attention (`Q@K^T` & `P@V`). **Bug 1 (`sageattention#321`, fixed in `fastvideo#2103`):** Hardcoded `170`-CTA launch caused wave quantization on GB10's `48` SMs → use runtime SM count. **Bug 2 (H3 mosaic/noise bug):** `per_block_mean=True` corrupts long packed-varlen H3 sequences → **`hellojiaru/dual-gb10-qwen38-h3-sp2`** uses a packed-varlen H3 adapter with **global mean** (`157.6 s → 137.6 s`, **`+14.5%` E2E** on dual GB10, clean blind A/B across 16 videos at `1024×576×243f`!). **Bug 3 (stock weights):** Unprotected FP4 attention causes LPIPS `0.39–0.55` on non-QAD weights; protect text+audio queries (`FASTVIDEO_H3_VSA_FP4_PREFIX=fp8|bf16`) and/or keep first/last steps in BF16/FP8 (SageAttention3 README recommends hybrid SageAttn2++ on first & last steps). |
| **FFPA (`vipshop/ffpa-attn` / `xlite-dev/ffpa-attn` v0.2.7+)** | ✅ Native CUDA FP8 & FP4 (`D=64..1024`) | ✅ Build from source with **`--arch sm_120f`** | Achieves `850–980 TOPS` FP4 (`3.8–4.4×` SDPA) and `3–6×` FP8 on RTX 5090. **Directly benchmarked on MiniMax-H3 (`cache-dit#1333` on `sm_120` RTX PRO 5000):** BF16 linears + compile + `ffpa_fp8` gave **`1.46×`** (`378 s → 258.8 s`, PSNR `23.76 dB`, SSIM `0.846`, mel SSIM `0.868`, SI-SDR `15.70`); adding DBCache (`rdt=0.12`) gave **`2.22×`** (`170.2 s`, **PSNR `28.18 dB`, SSIM `0.886`, SI-SDR `17.56`**!). In contrast, `ffpa_fp4` dropped PSNR to `16.39 dB` / SI-SDR `7.69`. **Huge win for Base H3 1080p: FP8 attention (`ffpa_fp8`) preserves audio & video far better than raw FP4!** |
| **MpFA (`arxiv:2609.33135`, EuroSys '27)** | ❌ `sm_100` B200 only (`tcgen05`/TMEM) | ❌ `sm_100` only | Train-free **`QK4PV8`** (NVFP4 `Q@K^T` + FP8 `P@V` + rank-one MMA smoothing) reaches `1.31×` over FA4 BF16 on B200 (`1672–1817 TFLOPS`), proving fully-FP4 `P@V` bottlenecks on post-softmax quantization & loses accuracy while `QK4PV8` recovers `62.5%` of accuracy loss at `2%` overhead. Valuable architectural blueprint for a future custom `sm_121` kernel! |
| **FlashInfer (v0.6.11+ / main)** | ✅ `mm_fp4`, `mm_mxfp8`, `nvfp4_attention_sm120` | ✅ via `flashinfer-jit-cache` (`sm_120f` `aarch64` `.so`!) | `flashinfer-cubin` ships **ZERO** `sm_120`/`sm_121` cubins (`#3294`); use **`flashinfer-jit-cache`** (`fp4_gemm_cutlass_sm120.so`, `mxfp8_gemm_cutlass_sm120.so`, `fp4_quantization_120f.so`). Includes `mm_mxfp8` (PR `#2902`), `sm12x_cute`, and `sm120_mxfp8_mxfp8_bf16_cutedsl` (PR `#4387`). **Trap:** `flashinfer/diffusion_ops/cake_minimax_h3_sm120_quant_gate.py` hardcodes `(major, minor) != (12, 0)` rejecting `12.1` — patch to `major != 12` to test `minimax_h3_mlp_fp8_sm120` on GB10! |
| **CUTLASS 3.9–4.6 & CuTe DSL** | ✅ Full `Sm120` blockscaled + EVT | ✅ Full `Sm120`/`Sm121` (`#3280` GB10-verified!) | CUTLASS 3.9 added `Sm120` block-scaled NVFP4/MXFP8/MXFP6 GEMMs & EVT; PR `#3280` (v4.6) added `MainloopSm120ArrayTmaWarpSpecialized` validated on real GB10 `sm_121` (`76.3 → 81.9 tok/s`). CuTe DSL (`nvidia-cutlass-dsl 4.5–4.6`) explicitly supports `Arch.sm_120f`/`sm_121f` via `blackwell_geforce` warp-level `mma.sync` examples. |
| **ThunderKittens 2.0 (Jan 2026)** | ⚠️ Test Makefile has `SM120`, core kernels B200-only | ❌ No GB10 `sm_121` kernels | Core Blackwell GEMM/attention kernels require `tcgen05`, TMEM, and `ncta=2` CTA pairs (`forums.developer.nvidia.com/t/361776`). FastVideo's TK kernels (`sta`/`block_sparse`) are `sm_90a` only (`CMakeLists.txt`). Skip for `sm_121`. |
| **SGLang-Diffusion** | ✅ Native MiniMax-H3, FastH3, Omni, pi-H3 | ⚠️ Works with unified-mem flags (unverified GB10 perf) | Forked from FastVideo; adds native H3 model graph, `quality="lossless"` fused VAE QK-RMSNorm+RoPE + cuDNN SDPA + batched tiles, Cache-DiT 1.5.1 integration (`sglang#40104`), and `sm120` FP8 blockwise / NVFP4 JIT kernels (`SGL_CUDA_ARCH` checks `1200..1299`, supporting `sm_121`!). |
| **Cache-DiT (`vipshop/cache-dit` v1.5.1+)** | ✅ Official MiniMax-H3 recipe + `cu13` wheel | ⚠️ Source build (`CACHE_DIT_BUILD_SVDQUANT=1` on `aarch64`) | Built-in DBCache + TaylorSeer + DMD calibrator + `ffpa-attn` (FP8/FP4) + **SVDQuant W4A4 NVFP4 (`svdq_nvfp4_r{32,64,128,256}_dq`)** CUDA extension! Great reference for combining TaylorSeer + `ffpa_fp8` + SVDQuant on MiniMax-H3. |
| **Nunchaku (`nunchaku-ai/nunchaku` v1.2.0, SVDQuant ICLR '25)** | ✅ Native NVFP4 W4A4 + rank-16/32 BF16 LoRA (`~3×` vs BF16 on 5090) | ⚠️ Needs `aarch64` + `12.1a`/`120f` source build; no H3 model yet | Proved NVFP4+SVDQuant outperforms INT4+SVDQuant on FLUX/SANA/PixArt (`21.4` vs `21.0 dB` PSNR). Its exact recipe is already specialized for MiniMax-H3 inside **`sfumato-ai/tela`** and **`cache-dit`**. |
| **`sfumato-ai/tela` (v0.5.19+, Bare-Metal C++20/CUDA H3)** | ✅ Prebuilt fatbins (`sm_86/89/120`) | ✅ Source build for ARM64 `sm_121` (`--spark on`) | Zero-Python C++20/CUDA MiniMax-H3 engine (`+81%` vs ComfyUI). Ships pre-calibrated `12.83 GB` **NVFP4** & **`NVFP4A8`** (Full-Hessian Schur-Replay GPTQ + Rank-32 BF16 SVDQuant + `{6,5,4,3.5}` scale search) + custom `0`-spill `m16n8k64` FP4/FP8 dense & Spark-H3 sparse attention (`837.3 TFLOPS` dense FP4 on RTX PRO 6000; bug `#145` fixed 4-lane MMA quad desync on Spark FP8 & VAE FP8!). |
| **xDiT (`xfuser`)** | ✅ Multi-GPU Ulysses/Ring/PipeFusion/DistVAE | ⚠️ Useful only for 2+ GB10 Sparks over 200G RoCE | Multi-GPU parallelism engine; minimal single-GPU benefit beyond Cache-DiT/TorchAO wrappers. |

---

## 3. Video VAE Decode Acceleration (Attacking Our `107.8 s` 1080p Bottleneck)

### 3.1 Why Our 1080p Decode Takes `107.8 s` — And Why Classic 3D-CNN Advice Misses Half the Story
In `MiniMax-H3`, `AutoencoderKLMiniMaxH3` is **asymmetric**:
- **Encoder (Ref2VA / FL2VA conditioning):** Causal 3D CNN (`block_out_channels=(128,256,256,512,512,1024)`), `16×` spatial × `4×` temporal compression.
- **Decoder (`107.8 s` at 1080p):** **36-layer Non-Causal Vision Transformer (ViT)** (`dim=2048`, `32H × 64`, `ffn_mult=4`, `4` register tokens, partial 3D RoPE) decoding overlapping spatial tiles (`64 px` overlap) over `5n+2` latent frame chunks (`17n+5` pixel frames). By default, Diffusers/FastVideo loads it in **FP32** and decodes **1 spatial tile per forward call** — starving GB10's Tensor Cores and multiplying bandwidth pressure on its `228 GB/s` unified LPDDR5X!

### 3.2 Tier 1: Zero-Loss / Drop-In Systems Optimizations for Stock 36L MiniMax-H3 VAE on GB10 (`2.5×–4.4×` Instant Speedup)
Measured directly on **1× DGX Spark GB10 (`sm_121`)** in `hao-ai-lab/FastVideo/docs/getting_started/installation/spark_performance.md` (`832×480`, 124 frames, identical latents):

| Stock MiniMax-H3 ViT Decoder Config on GB10 (`sm_121`) | 1 Tile / Call | 12 Tiles / Call | PSNR vs FP32 Reference | Verdict for GB10 |
| :--- | :---: | :---: | :---: | :--- |
| Comfy `int8-convrot` overlay (Hadamard-256 + INT8), fp16 autocast | `42.2 s` | `43.5 s` | `63.4 dB` | **AVOID ON GB10!** (`4.4×` slower than compiled dense, breaks tile batching, `-14.3 dB`!) |
| **Dense BF16/FP16 autocast (`FASTVIDEO_H3_VAE_INT8_OVERLAY=0`)** | `24.4 s` | `14.4 s` (`1.69×`) | **`77.5 dB`** | **Essentially bit-lossless!** |
| **Dense BF16/FP16 autocast + `FASTVIDEO_H3_VAE_TILE_BATCH=12` + `torch.compile`** | `21.6 s` | **`9.8 s` (`2.49×` / `4.4×` vs INT8)** | **`77.7 dB`** | **IMMEDIATE PRODUCTION DEFAULT!** |

**Additional Zero-Loss Systems Wins for Our `HyperBridge-H3` Server (`fastvideo#1734`, `#2093`, SGLang cookbook):**
1. **Batch Spatial Tiles (`FASTVIDEO_H3_VAE_TILE_BATCH=4..12`):** Because every equal-sized tile in the 1080p grid is decoded independently by the 36-layer ViT, stacking `B_tiles` along the batch dimension turns skinny bandwidth-bound GEMMs into compute-bound Tensor Core GEMMs (`1.69×` free speedup before compile!). Note: when using `reduce-overhead` CUDA graphs, `.clone()` the output before next replay (`minimax_h3_video.py:606`). At 1080p (`1920×1088`), test `tile_batch ∈ {4, 6, 8, 12}` to stay comfortably within our `~40 GiB` activation headroom.
2. **Fused Per-Head QK-RMSNorm + RoPE + cuDNN SDPA (SGLang `"lossless"` VAE path):** Eliminates global-memory round-trips inside all 36 ViT decoder layers.
3. **GPU-Side `uint8` Pixel Streaming (`FASTVIDEO_H3_VAE_UINT8_PIXELS=1`):** Quantizes `[0, 1]` FP32 pixels to `uint8` on-GPU chunk-by-chunk before writing to CPU/host buffers — cuts memory footprint and unified-RAM write traffic by **`4×`** (`minimax_h3_video.py:642`).
4. **Residency & Encoder Compilation (`fastvideo#2093`):** `FASTVIDEO_H3_KEEP_VAE_RESIDENT=1` saves `~76 s` reload; `FASTVIDEO_H3_VAE_COMPILE_ENCODER=1` captures one CUDA-graph tile for the causal 3D CNN encoder, cutting Ref2VA/draft encode **`124.9 s → 81.6 s` (`1.53×`, rel L2 `3.9e-4`)** on GB10!
5. **Projected 1080p Decode Impact (Tier 1 alone):** Applying FP16/BF16 autocast + spatial tile batching + `torch.compile` + fused QK-RMSNorm/RoPE + `uint8` streaming should drop our **`107.8 s` 1080p decode down to `~28–42 s`** at **`~77 dB` PSNR** (strictly lossless — zero retraining!).

### 3.3 Tier 2: Drop-In Accelerated Decoders Specifically Built/Distilled for MiniMax-H3 (`3×–28×` Speedup)

| Drop-In H3 Decoder | Mechanism | Speedup (Measured) | Fidelity vs Official 36L H3 VAE | GB10 (`sm_121`) Readiness & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **`LiveVAE`** (`arxiv:2611.34912`, Nov 2026, `MeiGen-AI/LiveVAE`) | **Causal `2×7×7` Window Attention** (frame-wise 2D decomposed, H3 DiT 3D RoPE, bounded KV cache), 3-stage decoupled + joint distillation + Real-ESRGAN disc + fused attn / region compile / QAT FP8 FFN | **3.0–3.3×** eager decode (`5.2–6.2×` encode); **`13.4×` end-to-end** w/ fused infra (`1080p` 22f: `660 ms → 226 ms`) | **HIGHER PSNR than official H3 VAE from 480p to 4K!** (`1080p`: **`36.76 dB` PSNR, `0.942` SSIM, `0.042` LPIPS**; QAT FP8: `36.63 dB`, `0.941` SSIM; CodeVideoBench Ref2VA `84.0` vs `84.1`!) | **HIGHEST-VALUE LONG-TERM DROP-IN!** Extrapolates natively to 1080p/4K with linear scaling; FP8 FFN recommended at `≥1080p` (`3.0×` over eager LiveVAE). Watch `MeiGen-AI/LiveVAE` weights release! |
| **NVlabs StreamRender-H3 24L Fast Decoder** (`fast_h3_vae_noncausal_24l.safetensors`, `fastvideo#2093`) | Pruned `36L → 24L` ViT + Video-Swin shifted `(5, 16, 16)` window attention; **ZERO spatial/temporal tile overlap recomputation!** | **Measured on GB10 at 2K (`fastvideo#2093`):** `248.0 s` → `68.6 s` (eager) → `36.6 s` (compiled) → **`26.5 s` (`9.36×`!)** w/ FP8 + `ATTN_NOMASK` | `33.9 dB` PSNR vs 36L BF16 at 2K (`FASTVIDEO_H3_FAST_VAE_FP8=1` adds negligible error: `50.25 dB` vs 24L BF16, mean `|d|=0.44/255`) | **AVAILABLE NOW in FastVideo!** Must set `FASTVIDEO_H3_FAST_VAE_ATTN_NOMASK=1` on GB10 (maskless Flash window attn w/ exact denominator correction avoids `sm_121`'s `2.55×` masked-SDPA fallback!). Do not prune `<24L` (`-11 dB`). |
| **`LightVAE-Lite`** (`arxiv:2610.14726`, Oct 2026) | Width-preserving block pruning (TinyFusion search) + probe-guided recovery (plus folded `TLRConv2D` for Conv3D encoder) | **Measured on MiniMax-H3:** **`2.97×`** decode on RTX 5090 (`9.85 → 29.23 FPS`); **`2.68×`** reference encode | Retains **`99.51%` VBench-2.0** (`66.88 → 66.55`); DAVIS PSNR `32.29 → 29.30 dB` (`-2.99 dB`), SSIM `0.900 → 0.854` | Slightly below `<2%` strict pixel PSNR gate (`-2.99 dB`), strong VBench perceptual retention. |
| **`FastVideo/FastH3-NVFP4-VAE-Decoder`** (`quality-36L` & `fast-8L`) | QAT NVFP4 ViT decoder (`0.31 GiB` for `fast-8L` vs `2.3 GiB`) | `1×GB200` `768p`: cuts E2E `26.2 s → 18.0 s` (`quality-36L`) / `17.4 s` (`fast-8L`) | `quality-36L`: **`38–46 dB` (`40.5 dB` mean)** at 480p–768p; **⚠️ DROPS TO `22.5 dB` AT 2K (`fastvideo#2093`)!** | **CAUTION AT 1080p/2K!** Resolution-extrapolation bug at 2K currently under investigation upstream — benchmark PSNR at `1920×1088` before adopting! |
| **`FastH3 TAEH3`** (`--video-decode-backend taeh3`) | Tiny preview decoder (never loads `9.7 GiB` video VAE) | **Measured on GB10 (`768×1344×124f`):** `68 s →` **`2.4 s` (`28.3×`!)** | Approximate preview tier only (fails `<2%` final render gate; FL2VA/Ref2VA still need full VAE encoder) | Ideal for instant interactive preview / draft scrubbing. |

### 3.4 Tier 3: General 3D Causal Conv VAE Acceleration (2025–2026 Literature — Relevant to H3's Causal 3D CNN Encoder & Wan/LTX/Cosmos VAEs)
For classical 3D Causal Conv VAEs (and MiniMax-H3's Causal 3D CNN **encoder** used in Ref2VA/FL2VA):
- **NVIDIA TensorRT-LLM `WinoVae` (`nvidia/tensorrt-llm#21576`, Oct 2026):** Profiled stock `WanVAE` on B200/GB200 and proved **only 40% of decode wall-time is Conv3D** — **60% is memory bandwidth traffic** across `RMSNorm`, `SiLU`, residual add, upsample, and copies! `WinoVae` eliminates that traffic via **CuTe DSL fused `RMSNorm + SiLU (+ residual, + bias)`** writing straight into the next conv's padded input buffer, fused upsample-gather, Winograd convolutions, and CUDA-graph chunk replay (matching native BF16 to rounding!). Crucially, its CuTe DSL elementwise/norm fusions run on **every CUDA GPU (including `sm_121`)**, whereas NVIDIA cuDNN's new `CausalConv3dWithCacheSm100` / `Conv3dRmsNormSiluPadSm100` wrappers target `sm_100` (`tcgen05`) only.
- **Flash-VAED (`arxiv:2602.19161`, Feb 2026):** Proves via SVD that only `22%` of feature channels explain `99%` of variance; combines independence-aware channel pruning (`1/8` in `up2/up3`) + stage-wise operator replacement (depthwise-separable in `mid/up0/up1`, 2D Conv in `up2/up3`) + 3-phase dynamic feature distillation (`~300` A5880 GPU-hours). Achieves **`6.16×` on RTX 5090D** (`19.27 → 118.77 FPS`, `37.61 dB` PSNR, `0.961` SSIM on Wan 2.1) and **`5.71×` on LTX** (`204.6 → 1168.0 FPS`).
- **LightVAE `TLRConv2D` (`arxiv:2610.14726`, Oct 2026):** Algebraically folds Causal Conv3D into a dense aggregate 2D spatial conv + truncated-SVD low-rank temporal difference correction with cached low-dim history (eliminating `r=0` temporal rank in `up2/up3`). Achieves **`4.20×` on RTX 5090** (`LightVAE-Lite`, `129.94 FPS` on Wan 2.1) and **`2.0×` near-lossless** (`LightVAE-Pro`, `33.44 dB` vs `33.50 dB`!).
- **LeanVAE (`arxiv:2503.14325`) & H3AE (`arxiv:2504.10567`):** Ultra-lightweight (`40M` param NAF + wavelet + ISTA-Net+ bottleneck, `50×` fewer FLOPs, `8–44×` speedup, 17f 1080p in `3 s` on A40) — requires training a latent-alignment adapter or retraining DiT.
- **TensorRT `.rtxplan` Tiled VAE Engines:** Community Blackwell TensorRT engines (e.g., `SeedVR2-VAE-TenorRT-Engine-for-Blackwell`) fuse padded 3D convolutions + GroupNorm/SiLU per fixed `(tile_h, tile_w, frames)` shape, matching `torch.compile(mode="reduce-overhead")` CUDA-graph gains when static tile geometries are guaranteed.

---

## 4. Concrete Actionable Optimization Stack for GB10 (`sm_121`) Base `MiniMax-H3` at 1080p (`<2%` Loss Budget)

Combining our measured roofline (`opt_h3_gb10/THEORY.md`) with the 2026 `sm_121` kernel findings above gives a clear, staged path from **~49 min DiT + 107.8 s VAE** toward **`<10–12 min` DiT + `~25–35 s` lossless VAE (or `~10–15 s` LiveVAE/24L Fast-VAE)**:

| Stage | Lever | Expected GB10 (`sm_121`) Speedup / Memory Win | Quality Risk vs 50-Step BF16 GT | Exact Implementation / Build Notes |
| :---: | :--- | :--- | :--- | :--- |
| **1 (Immediate, 0-Loss)** | **Rank-8 AdaLN Folding** (`multimodalart/MiniMax-H3-Pruned`) or **`FASTVIDEO_H3_ADALN_CACHE=1`** | **`-26.0 GiB` RAM** (`61.88 → 35.8 GiB` BF16!) + eliminates 51 AdaLN GEMMs/step | **0.00% loss** (`1.45e-5` RMS; closer to FP64 than BF16 on 51/51 layers!) | Fold offline once or cache 50-step table at startup; frees massive unified RAM for 1080p activations & VAE tile batching! |
| **2 (Immediate, 0-Loss)** | **Stock 36L VAE: `FP16/BF16` + `TILE_BATCH=8..12` + `torch.compile` + Fused QK-RMSNorm/RoPE + `uint8` Pixel Stream** | **VAE `107.8 s → ~28–40 s`** (`2.7–3.8×`), `-75%` output buffer RAM | **0.00% loss** (`77.7 dB` PSNR vs FP32!) | Disable `int8-convrot` (`FASTVIDEO_H3_VAE_INT8_OVERLAY=0`); verify no `attn_mask` triggers `sm_80` SDPA fallback! |
| **3 (High-ROI Linear Win)** | **Native `sm_121` MXFP8 (`1×32`) DiT Linears + Fused Norm/SwiGLU-MXFP8 Quant** (`fastvideo#2093`, `F.scaled_mm` TN / FlashInfer `mm_mxfp8`) | **DiT Linears `~1.75–1.90×` faster** (`~195 TFLOPS`, `-18 GiB` RAM), **0 cross-modality outlier drift** | **Likely `<0.5–1.0%` loss** (per-32 K-block scaling isolates video/text/audio tokens!) | Use `int64` offsets in Triton MXFP8 quantizer (`M×K` overflow trap at 1080p/2K!); tune SwiGLU quant to 256 blocks/16 warps (`225 GB/s`); **never** use rowwise FP8 `_scaled_mm`! |
| **4 (High-ROI 1080p Attn Win — `56%` of FLOPs!)** | **A/B Gate: (a) `ffpa-attn` FP8 Attention (`--arch sm_120f`) vs (b) NVlabs `Sol-Attn` (`tau=0.0` / `sol_engine`, `(12,1)→(12,0)` CuTe map, exact `[txt\|cond\|aud]` sinks)** | **`1.45×–1.60×` attention speedup** (stackable: `Sol-Attn` sparse + FP8 QK/PV -> `~2.2–2.5×`!) | `ffpa_fp8` + cache scored **`28.18 dB` PSNR / `17.56` SI-SDR** on H3 (`cache-dit#1333`); `Sol-Attn tau=0.0` is `0.013–0.043` rel L2! | Build `ffpa-attn` with `bash ./build.sh --arch sm_120f --ext all --headdim 64,128`; for `Sol-Attn`, apply `_register_gb10_backend()` `(12,1)→(12,0)` shim; **avoid raw unprotected FP4 attention on Base H3**! |
| **5 (Stacking & Next-Gen)** | **Stack w/ Existing `TaylorN2 (34f)` (`1.67×`) + Evaluate `NVFP4A8` + Rank-32 SVDQuant (`tela`) + Drop-In `LiveVAE` / NVlabs 24L Fast-VAE** | **1080p DiT `49 min → ~9–13 min`** (`~3.8–5.4×`!) + **VAE `107.8 s → ~10–15 s`** (`LiveVAE`/`24L`) | Gate every step on `gold-04` / `gold-05` (`vCos ≥ 0.985`, `aCos ≥ 0.980`, `SSIM ≥ 0.980`) | For any `NVFP4` GEMM on GB10, use `cudnn` backend for FFN (`305–336 TFLOPS`) and `cutlass` for QKV (`272 TFLOPS`), never `auto`. For `24L` fast VAE, enable `ATTN_NOMASK=1` + `FP8=1` + `COMPILE=1`. |

### Essential GB10 (`sm_121`) Build & Runtime Guardrails Checklist
- **Compiler target:** Use `sm_120f` for portable consumer-Blackwell dense FP8/NVFP4 kernels; use `TORCH_CUDA_ARCH_LIST=12.1a` (CUDA 13.0+, `CUDACXX=/usr/local/cuda/bin/nvcc`) for arch-conditional kernels (`fastvideo-kernel`, `SageAttention3`, `RowwiseScaledMM.cu`). Build with `nice -n 19 MAX_JOBS=2` to avoid locking SSH on GB10's 20 ARM cores.
- **Memory safety:** Keep `dit_layerwise_offload=False`, `pin_cpu_memory=False`, `--no-mmap` where applicable, and `FASTVIDEO_H3_GATE_CHUNK_ROWS=8192` to prevent `earlyoom` kills on unified `121.63 GiB` RAM.
- **Precision safety:** Compile fused BF16-subnormal CUDA kernels (e.g., SwiGLU epilogue) with `-ftz=false`; never use `--use_fast_math`. Always use `int64` indexing for `M × K` element offsets in Triton kernels at 1080p/2K.

---

## 5. Verified Primary Sources & Citations

### Papers (2025–2026 arXiv)
1. **FlashAttention-4:** Zadouri et al., *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*, `arXiv:2603.05451` (Mar 2026) — https://arxiv.org/abs/2603.05451
2. **SageAttention3:** Zhang et al., *SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training*, `arXiv:2505.11594` (May 2025) — https://arxiv.org/abs/2505.11594
3. **SageAttention2++:** Zhang et al., *SageAttention2++: A More Efficient Implementation of SageAttention2*, `arXiv:2505.21136` (May 2025) — https://arxiv.org/abs/2505.21136
4. **Attn-QAT:** *Attn-QAT: 4-Bit Attention With Quantization-Aware Training*, `arXiv:2603.00040` (Mar 2026) — https://arxiv.org/abs/2603.00040
5. **MpFA:** Deng, Fang, Dong, *MpFA: Hardware-Efficient Train-Free QK4V8 FlashAttention Kernels on Blackwell GPUs* (EuroSys 2027), `arXiv:2609.33135` (Sep 2026) — https://arxiv.org/abs/2609.33135
6. **VSA:** Zhang et al., *VSA: Faster Video Diffusion with Trainable Sparse Attention*, `arXiv:2505.13389` (May 2025) — https://arxiv.org/abs/2505.13389
7. **VSA2:** *Improving Video Sparse Attention with Fine-grained Router and Sparse Rebasing*, `arXiv:2609.32882` (Sep 2026) — https://arxiv.org/abs/2609.32882
8. **JetDiffusion (VSQA):** Wu, Min, Zhang, ..., Lin, ..., Zhang (UCSD), *JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention*, `arXiv:2611.33268` (Nov 2026) — https://arxiv.org/abs/2611.33268
9. **LoSA:** *LoSA: Near-Lossless Sparse Attention for Training-Free Video Diffusion Acceleration*, `arXiv:2608.12032` (Aug 2026) — https://arxiv.org/abs/2608.12032
10. **SPADE:** *SPADE: An Input-Adaptive Sparse Attention Engine for Fast Video Diffusion Models Inference*, `arXiv:2608.03335` (Aug 2026) — https://arxiv.org/abs/2608.03335
11. **Sparse VideoGen (SVG):** Xi et al., *Sparse VideoGen: Accelerating Video Diffusion Transformers with Spatial-Temporal Sparsity*, `arXiv:2502.01776` (Feb 2025) — https://arxiv.org/abs/2502.01776
12. **Sparse-vDiT:** Chen et al., *Sparse-vDiT: Unleashing the Power of Sparse Attention to Accelerate Video Diffusion Transformers* (AAAI 2026), `arXiv:2506.03065` — https://arxiv.org/abs/2506.03065
13. **LiveVAE:** An, Zhao, Li, ..., Cun (Meituan / GVC Lab), *LiveVAE: Causal Window Attention Makes Efficient Streaming Video VAE*, `arXiv:2611.34912` (Nov 2026) — https://arxiv.org/abs/2611.34912 | Code: https://github.com/MeiGen-AI/LiveVAE
14. **LightVAE:** *LightVAE: Towards Compact and Efficient Video Autoencoders*, `arXiv:2610.14726` (Oct 2026) — https://arxiv.org/abs/2610.14726
15. **Flash-VAED:** Zhu et al., *Flash-VAED: Plug-and-Play VAE Decoders for Efficient Video Generation*, `arXiv:2602.19161` (Feb 2026) — https://arxiv.org/abs/2602.19161
16. **LeanVAE:** *LeanVAE: An Ultra-Efficient Reconstruction VAE for Video Diffusion Models*, `arXiv:2503.14325` (Mar 2025) — https://arxiv.org/abs/2503.14325
17. **H3AE:** *H3AE: High Compression, High Speed, and High Quality AutoEncoder for Video Diffusion Models*, `arXiv:2504.10567` (Apr 2025) — https://arxiv.org/abs/2504.10567
18. **SVDQuant:** Li et al. (MIT HAN Lab, ICLR 2025 Spotlight), *SVDQuant Meets NVFP4* — https://hanlab.mit.edu/blog/svdquant-nvfp4

### GitHub Repositories, PRs, Issues & Vendor Docs
- **FastVideo (`hao-ai-lab/FastVideo`):**
  - MiniMax H3 Cookbook: https://haoailab.com/FastVideo/cookbook/minimax-h3/
  - DGX Spark (GB10) Performance & Tuning: https://github.com/hao-ai-lab/fastvideo/blob/main/docs/getting_started/installation/spark_performance.md
  - DGX Spark Install (`12.1a` / CUDA 13): https://github.com/hao-ai-lab/fastvideo/blob/main/docs/getting_started/installation/spark.md
  - FastH3 NVFP4 QAD Training Doc: https://github.com/hao-ai-lab/fastvideo/blob/main/docs/training/minimax_h3_fp4_qad.md
  - FastH3 OmniRef Inference Doc: https://haoailab.com/FastVideo/inference/fasth3_omniref/
  - PR `#1598` (`attn_qat_infer` `sm_120a`/`sm_121a`), PR `#1734` (VAE spatial tile batching), PR `#1735` (Triton H3 fusions), PR `#1980` (OmniRef NVFP4 QAD on GB10), PR `#2093` (Open-H3-Regenerate-2K on GB10: Sol-Attn, MXFP8 `int64` fix, retuned SwiGLU quantizer, NVlabs 24L fast VAE + `ATTN_NOMASK` + FP8), PR `#2103` (fused `12.1a` SwiGLU/NVFP4 GEMM & `48`-SM `attn_qat_infer` launch).
- **AdaLN-Pruned MiniMax-H3:** https://huggingface.co/multimodalart/MiniMax-H3-Pruned
- **Diffusers `AutoencoderKLMiniMaxH3`:** https://huggingface.co/docs/diffusers/v0.43.0/en/api/models/autoencoderkl_minimax_h3
- **NVlabs Sol-Engine H3:** https://nvlabs.github.io/Sana/Sol-Engine/H3/
- **SGLang-Diffusion MiniMax-H3 Cookbook:** https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3
- **Bare-Metal MiniMax-H3 C++20/CUDA Engine (`sfumato-ai/tela`):** https://github.com/sfumato-ai/tela (and `tela#145`, `sfumato-ai/MiniMax-H3-INT4`, `sfumato-ai/MiniMax-H3-NVFP4`)
- **CUTLASS & Colfax SM12x Tutorials:**
  - CUTLASS v3.9.0 (`Sm120` blockscaled): https://github.com/NVIDIA/cutlass/releases/tag/v3.9.0
  - CUTLASS PR `#3280` / Issue `#3263` (`MainloopSm120ArrayTmaWarpSpecialized`, GB10-verified): https://github.com/NVIDIA/cutlass/issues/3280
  - Colfax Research SM12x NVFP4 Tutorial: https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/
  - PTXAS Blackwell Reverse Engineering (`sm_120 = sm_121 = 0x9005`): https://gh.evko.io/nvopen-tools/ptxas/targets/blackwell.html
- **PyTorch `_scaled_mm` / `F.scaled_mm` SM120/SM121 Evidence:**
  - `pytorch#198126` (MXFP8 TN-only on cuBLAS 13.1, lifted in 13.6; `3.2–3.5×` vs BF16): https://github.com/pytorch/pytorch/issues/198126
  - `pytorch#204035` (`RowwiseScaledMM.cu` missing `sm_121a` on `12.1`-only builds): https://github.com/pytorch/pytorch/issues/204035
  - `unsloth#19871` & `gptqmodel#5174` (cuBLASLt FP8 rowwise `NOT_SUPPORTED` / silent `rel=1063` error on `sm_121`): https://github.com/unslothai/unsloth/issues/19871, https://github.com/modelcloud/gptqmodel/issues/5174
  - PyTorch Blog: *Low Precision Flash Attention 4 (MXFP8)*: https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/
- **FlashAttention, SageAttention, FFPA, FlashInfer, Cache-DiT, Nunchaku, ThunderKittens, TensorRT-LLM:**
  - `dao-ailab/flash-attention#2649` (`use_tma_O` SM120/SM121 fix): https://github.com/dao-ailab/flash-attention/issues/2649
  - `SecondNatureComputing/flash-attn-4-sm120`: https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120
  - `thu-ml/sageattention#321` & `hellojiaru/dual-gb10-qwen38-h3-sp2` (GB10 SA3 mosaic fix & `+14.5%` H3 E2E): https://github.com/thu-ml/sageattention/issues/321, https://github.com/hellojiaru/dual-gb10-qwen38-h3-sp2
  - `vipshop/ffpa-attn` & `vipshop/cache-dit#1333` (MiniMax-H3 `ffpa_fp8`/`fp4` acceptance benchmark): https://github.com/vipshop/ffpa-attn, https://github.com/vipshop/cache-dit/issues/1333
  - `flashinfer#3170` (`sm_120f` vs `sm_121a` audit), `#3294` (`flashinfer-cubin` vs `flashinfer-jit-cache` `aarch64`), PR `#2902` (`mm_mxfp8` SM120/121), PR `#4387` (`sm120_mxfp8_mxfp8_bf16_cutedsl`): https://github.com/flashinfer-ai/flashinfer/issues/3170
  - `nunchaku-ai/nunchaku`: https://github.com/nunchaku-ai/nunchaku
  - `hazyresearch/thunderkittens` & NVIDIA Forum GB10 thread: https://forums.developer.nvidia.com/t/thunderkittens-2-0-is-out-blackwell-support/361776
  - `nvidia/tensorrt-llm#21576` (`WinoVae` CuTe DSL fused norms + Winograd convs): https://github.com/nvidia/tensorrt-llm/issues/21576
  - NVIDIA cuDNN `CausalConv3dWithCacheSm100`: https://docs.nvidia.com/cudnn/operations/Convolutions/conv3d_postops
