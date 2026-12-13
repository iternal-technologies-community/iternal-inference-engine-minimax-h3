# Open-Source MiniMax-H3 Ecosystem: Verified LoRAs, Fast VAEs, Kernels & Acceleration Repos

**Author:** Agent 7 — Open-Source MiniMax-H3 Ecosystem & LoRA/Kernel Scout  
**Date:** 2026-12-11  
**Verification Method:** Live programmatic verification against Hugging Face Hub API (`huggingface.co/api/models`), GitHub REST API (`api.github.com`), Civitai REST API (`civitai.com/api/v1/models` + anonymous `HEAD` download checks), and ModelScope API (`modelscope.cn/api/v1/models`) on **2026-12-11**.  
**Target Hardware:** Dell Pro Max GB10 / NVIDIA DGX Spark (`sm_121`, Blackwell consumer/workstation family, 48 SMs, 121.63 GiB unified LPDDR5X, ARM64 `aarch64`, CUDA 13.0, PyTorch `2.12.0+cu130`, Triton 3.7.0).  
**Target Workload:** Base `MiniMax-H3` (33.14B DiT, FL2VA + Ref2VA) under strict quality-preservation gates, plus visual quality / filmic grading / distant-face / detail-rendering improvements and minimal-loss acceleration.

> **License & Territorial Gate Notice:** Pure-code inference/kernel repositories (`NVlabs/Sana`, `hao-ai-lab/FastVideo`, `zechengtang/Spark-H3`, `vipshop/ffpa-attn`, `OpenVDN/vdn-minimax-h3` code, `Carasibana/ComfyUI-H3-FaceRefine`, `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler`) are permissively licensed (**Apache-2.0 / MIT / BSD-3-Clause**). However, the official `MiniMaxAI/MiniMax-H3` weights and almost all distilled/quantized/adapted checkpoints (`FastVideo/*`, `OpenVDN/vdn-minimax-h3` weights, `Efficient-Large-Model/Sol-H3-VAE`, `Efficient-Large-Model/Open-H3-Regenerate-2K`, `multimodalart/MiniMax-H3-Pruned`, `VideoRebirthAI/hyperflow-h3-flash`, `fal/MiniMax-H3-Realism-People-LoRA`, etc.) inherit the **MiniMax H3 Community License Agreement**, which excludes the **United States, EU, UK, and South Korea** without prior written authorization from MiniMax (`nvidia/MiniMax-H3-NVFP4` carries NVIDIA's Open Model Agreement plus third-party MiniMax-H3 license notice). Community Apache-2.0 LoRAs/upscalers (`LBH-123-AI`, `larryvrh`, `vpakarinen`, `LiconStudio`, `Jojocodex`, `Kijai`) are permissively licensed for the adapter weights themselves, but still depend on base MiniMax-H3 weights at runtime. All HF repos marked **Public / Ungated** below require **no** Hugging Face login or gate approval (`gated: false`, HTTP `200`).

---

## Executive Top-10 Ranked Summary (Best Verified Downloads for GB10 `sm_121`)

| Rank | Artifact / Repo ID | Category | Verified Access & License | Why It Ranks Here (GB10 `sm_121` Impact) |
|---:|---|---|---|---|
| **1** | [`NVlabs/Sana`](https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3) (**`sol-engine` branch**, `models/minimax_h3/GB10/` & `Sol-H3-Spark/`) | Training-Free Engine + Kernels | **Public GitHub** · `10,020★` · **Apache-2.0** | **Dedicated DGX Spark GB10 runtime (`gb10_fullopt.toml`):** **`3.92×` speedup on base 50-step MiniMax-H3** (`710.6s → 181.3s` 480p@5s) via Triton Sol-Attn (`tau=1.0`, exact 951-token prefix sink, dense steps 0–9 & blocks 0–1) + FirstBlockCache + batched VAE tiles + fused kernels. **Zero distillation, zero LoRA.** Also ships `Sol-H3-Spark` (`64.3s` 768p two-stage; LTX-2.5 refiner is HF-gated). |
| **2** | [`Efficient-Large-Model/Sol-H3-VAE`](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) (`sol_h3_vae.safetensors`, 6.47 GB) | Fast Drop-In VAE Decoder (**NVlabs 24L**) | **Public / Ungated HF** · `10.0k↓` · Apache-2.0 code / H3-Community weights | **The real downloadable NVlabs 24L decoder** (1.62B non-causal ViT replacing the 36L H3 VAE decoder): **`45.4 dB` PSNR** on held-out 720p–2K latents (`38.2 dB` on generated 768p), `12.5s → 5.0s` (2.5× eager) on RTX 5090 and `14.5s → 0.89s` (16.3×) at 2K on GB200. Explicitly notes GB10/SM120 FA4 varlen guard (`fa4_sm120.py`) or plain PyTorch `engine="ref"`. |
| **3** | [`multimodalart/MiniMax-H3-Pruned`](https://huggingface.co/multimodalart/MiniMax-H3-Pruned) | Lossless AdaLN-Pruned Base H3 | **Public / Ungated HF** · `26.7k↓` · H3-Community | Rank-reduces dead AdaLN projections in Diffusers format: **`66.28 GB → 40.24 GB`** per DiT partition (`33.14B → 20.11B`, `-52 GB` across FL2VA+Ref2VA) and truncates unused Qwen3-VL layers 51–63 (`66.71 GB → 52.48 GB`). **Zero visible output change**; loads all H3 LoRAs. Huge RAM win on 121 GiB GB10 co-resident with `:8080`. |
| **4** | [`FastVideo/FastH3-NVFP4-VAE-Decoder`](https://huggingface.co/FastVideo/FastH3-NVFP4-VAE-Decoder) (`quality-36L` 1.39 GB / `fast-8L` 328 MB) | Blackwell NVFP4 VAE Decoders | **Public / Ungated HF** · `3.7k↓` · H3-Community | Drop-in Blackwell NVFP4 video decoders retaining H3's exact encoder, audio VAE, and latent space. `quality-36L/decoder-nvfp4.safetensors` shrinks 36L decoder weights to **1.29 GiB** (full layer depth); `fast-8L/decoder-nvfp4.safetensors` is **0.31 GiB** for preview/draft speed. Includes BF16 weights + `convert_to_fastvideo_pt.py`. |
| **5** | [`OpenVDN/vdn-minimax-h3`](https://huggingface.co/OpenVDN/vdn-minimax-h3) ([GitHub](https://github.com/OpenVDN/vdn-minimax-h3) `705★`, [HF](https://huggingface.co/OpenVDN/vdn-minimax-h3) `332♥`, [Edge FP8](https://huggingface.co/OpenVDN/vdn-minimax-h3-edge)) | Hybrid Linear+Softmax Attention + 8-Step DMD | **Public / Ungated HF & GH** · Apache-2.0 code / H3-Community weights | **Highest-fidelity learned acceleration for H3** (`arXiv:2609.20744`): preserves prefix/audio/FL2VA endpoints (`-0.18 dB` FL2VA PSNR vs `-1.26 dB` for FastH3-VSA). **Plug-and-play:** download ONLY `stage-b-step-2000/` (4.28 GB linear branch + 334 MB LoRA, 50-step `2.6–3.2×`) or `stage-dmd-step-250/` (+852 MB turbo LoRA, 8-step `16–20×`). Supports T2VA/I2VA/FL2VA/Ref2VA-like. |
| **6** | [`zechengtang/Spark-H3`](https://github.com/zechengtang/Spark-H3) ([HF code mirror `Aazeus/Spark-H3`](https://huggingface.co/Aazeus/Spark-H3)) | Training-Free Adaptive Block-Sparse Attn | **Public GitHub & HF** · `230★` · **Apache-2.0** | `Spark-Reblock + Spark-Reweight` (`arXiv:2611.24256`): **`2.19×` Fidelity** / **`3.12×` Speed** on native 1344×768 14.4s H3 with `sparse_scope="joint-video"` for Ref2VA. **GB10 `sm_121` Caveat:** Diffusers arch-dispatch whitelists SM80/86/89/90/100/120 and raises on `(12, 1)` unless patched (`(12, 1) → SM120` or Triton fallback). |
| **7** | [`vipshop/ffpa-attn`](https://github.com/vipshop/ffpa-attn) (PyPI `ffpa-attn==0.2.7`) | Blackwell FP8/FP4 Attention Kernels | **Public GitHub & PyPI** · `352★` · **Apache-2.0** | Exact/quantized attention supporting `D=64..1024` + `attn_mask`: `CUDA FP8` (`3–6×` vs SDPA) and `CUDA FP4` (`4–7×`, up to ~1000 TOPS at `D=128` on SM120 Blackwell). Validated on H3 (`1.46×`–`2.22×` E2E with Cache-DiT). **ARM64 GB10 Note:** prebuilt wheels are `x86_64`-only; build from source with `bash ./build.sh --arch sm_120f --ext all --headdim 64,128`. |
| **8** | [`Efficient-Large-Model/Open-H3-Regenerate-2K`](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K) + [`LBH-123-AI/Minimax_h3_latent_Upscaler`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | 2K Detail/Text Refiner + Neural Latent Upscaler | **Public / Ungated HF** · `3.40M↓` (H3-Comm) / `483.5k↓` (**Apache-2.0**) | **Best open-source path for crisp small text, fine textures & 1080p/2K fidelity:** `LBH-123-AI` upscales 24-ch H3 latents directly (`2D` 182M 364 MB cuts MSE 84.7% vs trilinear; `3D` 345M 691 MB), skipping VAE decode/encode; `Open-H3-Regenerate-2K` performs 3-step 768p→2560×1440 refinement (also as 155 MB rank-16 ComfyUI LoRA in `Kijai/MiniMax-H3-experimental`). |
| **9** | [`fal/MiniMax-H3-Realism-People-LoRA`](https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA) + [`Carasibana/ComfyUI-H3-FaceRefine`](https://github.com/Carasibana/ComfyUI-H3-FaceRefine) | Human/Face Fidelity & Distant-Face Fix | **Public / Ungated HF & GH** · `134.7k↓` / `683★` (MIT) | **Best verified pair for faces & distant faces:** `fal` LoRA (131 MB, trigger `r34l1sm`, T2V/I2V/R2V, trained on 176 24fps clips) elevates close-up skin texture, expressions, and filmic lighting; `ComfyUI-H3-FaceRefine` directly fixes H3's small/distant-face breakdown via per-frame detect → crop → H3 re-gen → composite. Pair with `prithivMLmods/MiniMax-H3-Facial-Realism-CloseUp` (74.6 MB) or `vpakarinen/natural-face-speech-h3-lora` (Apache-2.0). |
| **10** | [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) (specifically `cinemagrade`, `minimax-h3-cinematic-version-official-release-no-tensor-erro`, `polyhedron-perfect-eyes-perfect-skin`, `minimaxh3-enhancers`, `mmh3-detail-slider`) + [`Imagineer13/H3-Anti-Burn-LoRA`](https://huggingface.co/Imagineer13/H3-Anti-Burn-LoRA) | Filmic Color Grade, Detail Enhancers & Anti-Burn | **Public / Ungated HF** · No Civitai Login Required | Most Civitai H3 LoRAs now require login (`HTTP 307 → /login`), **but `Alex995647/loras-minimax-h3` mirrors 417 Civitai LoRAs cleanly on HF** with `info.txt` metadata — including `CinemaGrade` (71.6 MB), `Cinematic Version V1.0` (310 MB, strips AI plastic sheen), `Polyhedron Perfect Eyes/Skin/Hands` (310 MB), `MiniMaxH3_Enhancers` (310 MB, also at `Zakyrie/minimax-h3-beauty-clarity-enhancer`), and `DetailSlider` (5.6 MB). `Imagineer13/H3-Anti-Burn-LoRA` (310 MB) cuts multi-clip face burn from `+61% → +4%`. |

*(Runner-up #11 for fast 8-step Blackwell/Spark inference when distillation is acceptable: [`FastVideo/FastVideo-FastH3-8-Step-V2`](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2) + [`FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer`](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer) + [`FastVideo/FastH3-Omni-NVFP4-QAD`](https://huggingface.co/FastVideo/FastH3-Omni-NVFP4-QAD) — ships explicit DGX Spark `spark` profile and 155 MB precomputed `adaln_tables.pt`, plus [`VideoRebirthAI/hyperflow-h3-flash`](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) `1.02M↓` 6-step CFG-free FL2VA+Ref2VA.)*

---

## 1. Live Verification Matrix for Prompt-Specified Targets (Audited 2026-12-11)

Every single target requested in the scouting brief was checked directly against GitHub, Hugging Face, and ModelScope APIs:

| Requested Target | Exact Verified URL / Repo ID | Live Status | Gated? | License | GB10 (`sm_121` ARM64) Verdict & Crucial Notes |
|---|---|---|---|---|---|
| **`LiveVAE`** (`MeiGen-AI/LiveVAE` / HF weights) | GH: `https://github.com/MeiGen-AI/LiveVAE` (`31★`)<br>HF `MeiGen-AI/LiveVAE`: **HTTP 401 (Not Published)**<br>ModelScope `MeiGen-AI/LiveVAE`: **HTTP 404** | **CODE SHELL ONLY — WEIGHTS NOT RELEASED YET** | N/A | None yet | **NOT DOWNLOADABLE TODAY.** README (pushed `2026-11-24`) explicitly states *"Paper (coming soon) · Models (coming soon) ... inference code and model weights will be added in a later update."* None of `MeiGen-AI`'s 7 public HF repos contain LiveVAE. Use **`Efficient-Large-Model/Sol-H3-VAE`** or **`FastVideo/FastH3-NVFP4-VAE-Decoder`** today instead. |
| **`NVlabs 24L` VAE Decoder** | HF (Non-Causal): `Efficient-Large-Model/Sol-H3-VAE` (`https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE`)<br>HF (Causal Streaming): `Efficient-Large-Model/StreamRender-H3` (`causal_decoder/causal_vit24_step6000.safetensors`) | **EXISTS (HTTP 200)**<br>`10,001↓` / `20,819↓` | **No** (`gated=False`) | Apache-2.0 code / H3-Community weights | **READY FOR GB10.** `sol_h3_vae.safetensors` (6.47 GB, 24L 1.62B non-causal ViT, `45.4 dB` PSNR). For `engine="fast"` on DGX Spark/SM120 with FA4 `4.0.0b19–b22`, apply `fa4_sm120.py` varlen guard from `NVlabs/Sana@sol-engine`, or run `engine="ref"` in plain PyTorch. |
| **`FastVideo/FastH3-NVFP4-VAE-Decoder`** | HF: `FastVideo/FastH3-NVFP4-VAE-Decoder` (`https://huggingface.co/FastVideo/FastH3-NVFP4-VAE-Decoder`) | **EXISTS (HTTP 200)**<br>`3,692↓ · 8♥` | **No** (`gated=False`) | H3-Community | **READY FOR GB10 (Blackwell FP4).** Ships `quality-36L/decoder-nvfp4.safetensors` (1.39 GB), `quality-36L/decoder.safetensors` (4.86 GB), `fast-8L/decoder-nvfp4.safetensors` (328 MB), `fast-8L/decoder.safetensors` (1.10 GB), and `convert_to_fastvideo_pt.py`. |
| **`VDN-H3`** (`OpenVDN/vdn-minimax-h3`) | GH: `https://github.com/OpenVDN/vdn-minimax-h3` (`705★`)<br>HF: `OpenVDN/vdn-minimax-h3` (`2,021↓ · 332♥`)<br>HF Edge FP8: `OpenVDN/vdn-minimax-h3-edge`<br>ModelScope: `https://modelscope.cn/models/OpenVDN/vdn-minimax-h3` (`53.6k↓`) | **EXISTS (HTTP 200)** on GH, HF & ModelScope | **No** (`gated=False`) | Apache-2.0 (GH code) / H3-Community (weights) | **READY FOR GB10.** Triton VDA kernels + small Gauss-Jordan CUDA inverse. Plug-and-play subdirs: `stage-b-step-2000/` (4.6 GB total, 50-step hybrid) and `stage-dmd-step-250/` (5.5 GB total, 8-step hybrid+DMD) — no need to re-download `h3-base/`. `vdn-minimax-h3-edge` adds pre-quantized per-tensor FP8 (`cache/`, 22.9 GB) for Blackwell. |
| **`FastVideo/FastVideo-FastH3-8-Step-V2`** | HF: `FastVideo/FastVideo-FastH3-8-Step-V2` (`1,164↓ · 145♥`)<br>HF Spark/Consumer NVFP4: `FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer` (`677↓`)<br>HF Omni Ref2VA: `FastVideo/FastVideo-FastH3-Omni-8-Step-V1` (`1,547↓`) & `FastVideo/FastH3-Omni-NVFP4-QAD` (`1,284↓`)<br>GH: `https://github.com/hao-ai-lab/FastVideo` (`4,884★`) | **EXISTS (HTTP 200)** *(Note: old names `FastVideo/FastH3-Diffusers` & `FastVideo/FastVideo-FastH3-4-Step` return HTTP 401)* | **No** (`gated=False`) | Apache-2.0 (GH) / H3-Community (weights) | **READY FOR GB10.** Explicitly supports DGX Spark (`spark` profile in `FastH3-Omni-NVFP4-QAD` and `8-Step-V2-NVFP4-Consumer`), includes 155 MB `transformer/adaln_tables.pt` to skip 26 GB AdaLN projections. Requires VSA-H3 backend (`shift=10`, 80% sparsity). Note: 8-step V2 / Omni are distilled (trade off some `<2%` base fidelity vs 50-step base H3). |
| **`vipshop/ffpa-attn`** | GH: `https://github.com/vipshop/ffpa-attn` (`352★`)<br>PyPI: `https://pypi.org/project/ffpa-attn/` (`0.2.7`) | **EXISTS (HTTP 200)** · Pushed `2026-12-09` | **No** | **Apache-2.0** | **BUILD FROM SOURCE ON GB10 ARM64.** Prebuilt `cu13` wheels are `x86_64` only. CUDA FP8 (`3–6×`) & FP4 (`4–7×`) kernels target `sm_120{a,f}` (family-specific `sm_120f` executes on `sm_121`), with `attn_mask` support added Sep 2026. Build via `bash ./build.sh --arch sm_120f --ext all --headdim 64,128`. |
| **`NVlabs/Sana`** `sol-engine/models/minimax_h3` | GH: `https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3` (`10,020★`)<br>*(Also branch `inferencex/h3`)* | **EXISTS ON `sol-engine` BRANCH** *(Returns HTTP 404 on `main`!)* | **No** *(LTX-2.5 inside `Sol-H3-Spark` requires HF gate accept; `GB10/` base H3 does NOT)* | **Apache-2.0** | **#1 PRODUCTION MATCH FOR GB10.** Contains **`models/minimax_h3/GB10/`** (`config/minimax_h3/gb10_fullopt.toml`, **3.92×** on base 50-step H3 on DGX Spark!), **`models/minimax_h3/Sol-H3-Spark/`** (two-stage 768p in 64.3s), **`models/minimax_h3/Sol-H3-ComfyUI/`**, and **`models/Open-H3-Regenerate-2K/`**. |
| **`multimodalart/MiniMax-H3-Pruned`** | HF: `multimodalart/MiniMax-H3-Pruned` (`https://huggingface.co/multimodalart/MiniMax-H3-Pruned`) | **EXISTS (HTTP 200)**<br>`26,693↓ · 6♥` | **No** (`gated=False`) | H3-Community | **READY FOR GB10.** Diffusers-format AdaLN rank-pruned FL2VA (`40.24 GB`) + Ref2VA (`40.24 GB`) + truncated 50-layer Qwen3-VL (`52.48 GB`). Saves 52 GB across both DiTs with zero visible loss and full LoRA compatibility. |
| **`zechengtang/Spark-H3`** | GH: `https://github.com/zechengtang/Spark-H3` (`230★`)<br>HF code mirror: `Aazeus/Spark-H3` (`https://huggingface.co/Aazeus/Spark-H3`)<br>Companion Ref2VA tool: `https://github.com/zechengtang/VPack` | **EXISTS ON GH & `Aazeus/Spark-H3`** *(HF `zechengtang/Spark-H3` returns HTTP 401!)* | **No** (`gated=False`) | **Apache-2.0** | **NEEDS 1-LINE `sm_121` DISPATCH PATCH ON GB10.** `h3_sparse_attention/README.md` explicitly states plain Sol-Attn falls back to Triton (`sm >= 8.0`), **but Spark-H3 Diffusers dispatch whitelists only SM80/86/89/90/100/120 and raises before reblocking on other architectures** (including GB10 `(12, 1)`). Alias `(12, 1) → SM120` or route to Triton. |
| **`MachGen/open-vc-attention`** | GH: `https://github.com/MachGen/open-vc-attention` (`21★`) | **EXISTS (HTTP 200)** · Pushed `2026-10-12` | **No** | **BSD-3-Clause** | **INCOMPATIBLE WITH GB10 (`sm_121`).** Built on FlashAttention-4 CuTe DSL (`tcgen05`); README explicitly requires **B200 (SM100) or B300 (SM103)**. Do not deploy on GB10; keep as algorithmic reference for ExpCast FP8 softmax (`~2.0×` over BF16 FA4 at `S=73,397` on B200). |

---

## 2. Fast VAEs, Detail VAEs, Multi-Turn VAEs & Neural Latent Upscalers

All repositories below were live-verified (`HTTP 200`, `gated: false`) on Hugging Face / GitHub on 2026-12-11 (except `LiveVAE`, noted explicitly as unreleased):

### 2.1 Drop-In Fast Video VAE Decoders (Attacking 1080p `107.8 s` Decode)

| Repo ID / URL | Architecture & Weights | Speed / Quality Metrics | License | GB10 (`sm_121`) Notes |
|---|---|---|---|---|
| **[`Efficient-Large-Model/Sol-H3-VAE`](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE)** | **NVlabs 24-Layer Non-Causal ViT Decoder** (`sol_h3_vae.safetensors`, `6.47 GB`, 1.62B params). Whole-frame windowed attention over native 5-latent blocks; audio decoder unchanged. | **`45.4 dB` PSNR** (held-out 720p–2K), **`38.2 dB`** (generated 768p). RTX 5090 eager: `12.5s → 5.0s` (**2.5×**); GB200 CUDA graph: `6.16s → 0.34s` (**18.1×** at 720p), `14.5s → 0.89s` (**16.3×** at 2K). | Apache-2.0 (code) / H3-Comm (weights) | **#1 drop-in fast VAE today.** Needs ~24 GiB (720p) / ~48 GiB (2K) with CUDA graph (fits GB10 121 GiB). For `engine="fast"` on SM120/DGX Spark with FA4 `4.0.0b19–b22`, apply [`fa4_sm120.py`](https://github.com/NVlabs/Sana/blob/sol-engine/models/minimax_h3/Sol-H3-ComfyUI/sol_h3_engine/fa4_sm120.py) guard or use `engine="ref"`. |
| **[`Efficient-Large-Model/StreamRender-H3`](https://huggingface.co/Efficient-Large-Model/StreamRender-H3)** (`causal_decoder/causal_vit24_step6000.safetensors`) | **NVlabs 24-Layer Causal Streaming ViT Decoder** (`6.47 GB`, `20.8k↓`). | Decodes 2 latent frames @ 720p in **24 ms** on 1×GB200; supports streaming chunk-by-chunk decode. | H3-Community | Use if streaming/low-VRAM chunked decode is preferred over whole-clip `Sol-H3-VAE`. |
| **[`FastVideo/FastH3-NVFP4-VAE-Decoder`](https://huggingface.co/FastVideo/FastH3-NVFP4-VAE-Decoder)** | Blackwell NVFP4 packed decoders:<br>• `quality-36L/decoder-nvfp4.safetensors` (`1.39 GB`, 36L)<br>• `fast-8L/decoder-nvfp4.safetensors` (`328 MB`, 8L)<br>• Plus BF16 `decoder.safetensors` (`4.86 GB` / `1.10 GB`) & `convert_to_fastvideo_pt.py`. | Retains reference encoder, audio VAE, and exact H3 latent space. `quality-36L` keeps full 36L depth in 1.29 GiB resident VRAM; `fast-8L` trades quality for 0.31 GiB draft speed. | H3-Community | Native Blackwell FP4 kernels (`sm_120`/`sm_121`). Best paired with `FastVideo` (`--decoder` flag) or `convert_to_fastvideo_pt.py`. |
| **[`stdstu123/LynnReal-Onmi-light-vae`](https://huggingface.co/stdstu123/LynnReal-Onmi-light-vae)** ([GH](https://github.com/LynnReal-AI/LynnReal-Omni), `arXiv:2609.15863`) | **26-block distilled light H3 video VAE** (`4` shards, `~7.7 GB` Diffusers; ComfyUI INT8 quant in `Kijai/MiniMax-H3-experimental`). | `~1.3×–1.5×` faster decode; used as default VAE in `FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer`. | H3-Community | **Warning on GB10:** use the **BF16/FP16** weights (`stdstu123/LynnReal-Onmi-light-vae`), **NOT** Kijai's `int8_convrot` quant (as proven in `06_h3_fastvideo_and_sm121_kernels.md`, `int8_convrot` is slower and lower PSNR on GB10). |
| **[`Kijai/MiniMax-H3-TAE`](https://huggingface.co/Kijai/MiniMax-H3-TAE)** & **[`madebyollin/taehv`](https://github.com/madebyollin/taehv/blob/main/safetensors/taeh3.safetensors)** | Tiny AutoEncoders (`taeh3.safetensors`: `10 MB` Kijai / `22.7 MB` madebyollin). | Sub-second live preview decoding during sampling (not for final output). | **Apache-2.0** (Kijai) / MIT (madebyollin) | Drop-in instant preview decoder for denoising monitoring (`madebyollin`'s `taeh3.safetensors` is higher quality than Kijai's early 2D TAE). |
| **[`MeiGen-AI/LiveVAE`](https://github.com/MeiGen-AI/LiveVAE)** *(UNRELEASED)* | Causal Window Attention (`7×7` spatial, `T=2`) streaming encoder+decoder distilled on MiniMax-H3. | Reported: `5.2–6.2×` encode, `3.0–3.3×` decode with higher PSNR, up to `13.4×` E2E on H100. | TBD | **Watchlist only** — repo explicitly states *"Models (coming soon)"* as of 2026-12-11. |

### 2.2 Quality / Detail / Multi-Turn VAEs & Neural Latent Upscalers

| Repo ID / URL | What It Does & Weight Files | Downloads / Likes | License | Notes & Use Case |
|---|---|---|---|---|
| **[`LBH-123-AI/Minimax_h3_latent_Upscaler`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)** ([GH `890★`](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)) | **Learned 24-channel H3 neural latent upscaler** (bypasses 5B VAE decode→encode round-trip!).<br>• `2d_conv_v1` (182M, `364 MB` bf16/fp16 — **NEW 2026-11-10**, cuts latent MSE **84.7%** vs trilinear, `~80%` below `1.5×`!)<br>• `3d_conv_v1` (345M, `691 MB` bf16/fp16). | `483.5k↓ · 547♥` | **Apache-2.0** (HF) / **MIT** (GH) | **Essential for 2-stage 720p→1080p/2K workflows.** Also used inside NVlabs `Sol-H3-Spark`! Fine-tuned community variants live at [`Asirus/Minimax-H3-Latent-Upscaler-BF16-MAXQUALITY`](https://huggingface.co/Asirus/Minimax-H3-Latent-Upscaler-BF16-MAXQUALITY) (`45♥`, Apache-2.0, NEXORA FP16 + conservative BF16). |
| **[`Efficient-Large-Model/Open-H3-Regenerate-2K`](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)** ([Code](https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K)) | Open replacement for closed H3-Regenerate-2K API: **3-step 768p → 2560×1440 (2K) latent-upscale + H3 refinement pass** (`22.45 s` total on 1×B200 with Sol-Engine + 24L VAE). Extracted ComfyUI LoRAs (`155 MB` rank-16 refiner & `200 MB` IC LoRA) also in [`Kijai/MiniMax-H3-experimental`](https://huggingface.co/Kijai/MiniMax-H3-experimental). | `3.40M↓ · 248♥` | H3-Community | **Best open-source high-res detail/text/face refinement model.** Directly restores fine textures, small text, and faces at 1080p–2K in 3 NFE. |
| **[`speach1sdef178/MiniMax-H3-X2-Detail-VAE`](https://huggingface.co/speach1sdef178/MiniMax-H3-X2-Detail-VAE)** | **2-in-1 Native 2× Upscaling + Detail-Enhancement Video VAE**: `MiniMax-H3-X2-Detail-v1.safetensors` (`5.25 GB` BF16) + `int8_convrot` (`2.84 GB`). | `36.5k↓ · 126♥` | H3-Community | Mode 1 acts as a drop-in 2× spatial VAE decoder; Mode 2 adds optional ComfyUI detail enhancement. Use BF16 on GB10 (avoid `int8_convrot`). |
| **[`lovartai/H3-VAE-MT`](https://huggingface.co/lovartai/H3-VAE-MT)** | **Multi-Turn Fine-Tuned Video + Audio VAE Decoders** (`minimax_h3_video_vae_mt_fp16.safetensors` `5.21 GB`, `audio_vae_mt_fp32` `605 MB`, plus Diffusers shards). Encoders frozen for 100% latent compatibility. | `83♥` | H3-Community | Mitigates cumulative audio-visual quality/sharpness degradation during repeated encode/decode cycles (multi-clip chaining, video editing, two-pass workflows). |
| **[`SOLRICKS/MiniMax-H3-Upscaler`](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler)** | Bundled 3D latent upscaler (`691 MB`) + `h3_upscale_refiner_int8.safetensors` (`1.88 GB`) LoRA for `1376×768 → 1952×1088` refinement. | `11.1k↓ · 8♥` | File-specific (see `LICENSES.md`) | Ready-made 768p → 1088p upscale + refine LoRA package. |
| **[`ostris/ostris_h3_image_vae`](https://huggingface.co/ostris/ostris_h3_image_vae)** | Decoder fine-tune of **`MiniMax-H3-Image`** VAE (`1.17 GB` FP16). Smooths overly sharp VAE artifacts and **explicitly improves small text and face quality**. | `39.6k↓ · 110♥` | H3-Image-Community | **Important:** Compatible with `MiniMax-H3-Image` (still-image generation / keyframe creation), **not** the 24-ch `MiniMax-H3` video VAE. Great for generating cleaner input keyframes (`<Picture 1>`) with crisp text/faces! |

---

## 3. Training-Free Acceleration Engines, Sparse Attention Kernels & Structural Compression

All repositories below preserve Base `MiniMax-H3` weights (zero step-distillation quality drift):

| Repo ID / URL | Mechanism & Measured Speedup | License | GB10 (`sm_121` ARM64) Status |
|---|---|---|---|
| **[`NVlabs/Sana`](https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3)** (`sol-engine` branch) | **Full-stack Sol-Engine:**<br>• `models/minimax_h3/GB10/`: **`3.92×` on base 50-step H3 on DGX Spark** (`710.6s → 181.3s`, 480p@5s) via Triton Sol-Attn (`tau=1.0`, exact 951-token prefix KV sink, first 10 steps + 2 blocks dense) + FirstBlockCache (`0.08`) + pruned FP8 DiT + fused QKV/AdaLN/RoPE/SwiGLU + batched VAE tiles.<br>• `models/minimax_h3/Sol-H3-Spark/`: **64.3 s** 1344×768×121f two-stage on DGX Spark (FastH3 VSA DataFree cuDNN BSA → 2× upscaler → [`Efficient-Large-Model/H3-to-LTX-Latent-Adapter`](https://huggingface.co/Efficient-Large-Model/H3-to-LTX-Latent-Adapter) `390 MB` → 3-step LTX-2.5 refiner). | **Apache-2.0** | **Validated on DGX Spark GB10 `aarch64`!** Must check out `-b sol-engine` (absent on `main`). Note: `Sol-H3-Spark` requires accepting gated LTX-2.5 HF terms; `GB10/` base H3 does not. |
| **[`multimodalart/MiniMax-H3-Pruned`](https://huggingface.co/multimodalart/MiniMax-H3-Pruned)** | Lossless rank-8 AdaLN projection pruning (`66.28 GB → 40.24 GB` per DiT, `33.14B → 20.11B`) + truncated 50L Qwen3-VL (`66.71 GB → 52.48 GB`). | H3-Community | **Drop-in Diffusers format.** Zero quality loss; all H3 LoRAs load natively/projected. |
| **[`zechengtang/Spark-H3`](https://github.com/zechengtang/Spark-H3)** ([HF code mirror `Aazeus/Spark-H3`](https://huggingface.co/Aazeus/Spark-H3)) + **[`zechengtang/VPack`](https://github.com/zechengtang/VPack)** | Adaptive Block-Sparse Attention (**Spark-Reblock + Spark-Reweight**, `arXiv:2611.24256`): **`2.19×` Fidelity / `3.12×` Speed** at 1344×768×14.4s; `sparse_scope="joint-video"` accelerates Ref2VA. `VPack` compresses Ref2VA reference videos (`2/5` ratio). | **Apache-2.0** | **Needs 1-line `(12, 1) → SM120` dispatch patch.** Diffusers arch dispatch whitelists SM80/86/89/90/100/120 and raises before reblocking on SM121; plain Sol-Attn falls back to Triton (`sm >= 8.0`). |
| **[`vipshop/ffpa-attn`](https://github.com/vipshop/ffpa-attn)** (`v0.2.7`) | Large-headdim (`D=64..1024`) exact & quantized attention with `attn_mask` support. `CUDA FP8` (`3–6×` vs SDPA) & `CUDA FP4` (`4–7×`, ~980–1000 TOPS @ `D=128` on RTX 5090/PRO 6000) targeting `sm_120{a,f}`. Validated with Cache-DiT on MiniMax-H3 (`1.46×`–`2.22×`). | **Apache-2.0** | **Compile from source on ARM64 GB10** using `bash ./build.sh --arch sm_120f --ext all --headdim 64,128` (prebuilt wheels are `x86_64`-only). |
| **[`kijai/ComfyUI-SolAttn_triton`](https://github.com/kijai/ComfyUI-SolAttn_triton)** (`512★`) & **[`xmarre/ComfyUI-Spectrum-MiniMax-H3`](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3)** (`734★`) | Portable Triton Sol-Attn integration (`512★`, Apache-2.0) and Spectrum spectral-forecasting cache (`734★`) for ComfyUI/PyTorch. | **Apache-2.0** | Pure Triton/PyTorch — runs directly on GB10 `sm_121` Triton 3.7. |
| **[`nvidia/MiniMax-H3-NVFP4`](https://huggingface.co/nvidia/MiniMax-H3-NVFP4)** (`18♥`, updated `2026-12-10`) | Official NVIDIA Model Optimizer NVFP4 quantization of Base `MiniMax-H3` T2VA transformer in Diffusers format (text encoder, VAEs, schedulers unchanged; FL2VA/Ref2VA not included). | NVIDIA Open Model Agreement + H3-Comm notice | **Blackwell-native NVFP4** (`gated=False`). T2VA-only (no Ref2VA partition). |
| **[`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3)** (`33.3M↓ · 2.8k♥`) | Repackaged pruned BF16, FP8-scaled, W6A8, and INT8-ConvRot single-file safetensors for FL2VA & Ref2VA. | H3-Community | **Use pruned BF16 or FP8-scaled on GB10** — avoid `int8_convrot` weights on GB10 `sm_121`. |
| **[`MachGen/open-vc-attention`](https://github.com/MachGen/open-vc-attention)** (`21★`) | Open-source ExpCast FP8 softmax attention (`arXiv:2609.15810`): `~2.0×` over BF16 FA4 at `S=73,397, D=128` on H3 QKV (`2.98–3.19%` rel L2 error). | **BSD-3-Clause** | **DO NOT DEPLOY ON GB10 (`sm_121`).** Hard-requires **B200 (SM100) / B300 (SM103)** FA4 `tcgen05`. |

---

## 4. Quality, Filmic Color Grade, Face Fidelity, Motion & Anti-Burn LoRAs / Tools

### 4.1 Critical Finding on Civitai vs. Hugging Face Access & Text/DPO Gaps

1. **Civitai Download Auth Wall (Verified via live `HEAD` requests on 2026-12-11):** Almost all top Civitai MiniMax-H3 LoRAs (`#2890588`, `#2908686`, `#2899220`, `#3041489`, `#3025511`, `#2890788`, `#2985070`, `#2168120`) now return `HTTP 307 → /login?reason=download-auth` to anonymous clients (requiring a free Civitai API token `?token=...`). **However, the public Hugging Face mirror [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) (417 folders, `gated=False`) plus standalone HF repos host the exact safetensors anonymously with `hf download`!**
2. **Honest Gap Analysis — Text Rendering & DPO Aesthetic LoRAs:** Across 365+ MiniMax-H3 Hugging Face repos, Civitai API searches (`text`, `dpo`, `aesthetic`, `color`, `film`), GitHub, and Firecrawl web search, **NO dedicated public video text-rendering LoRA or DPO-preference aesthetic LoRA exists for `MiniMax-H3` video as of 2026-12-11.**
   - **For crisp small text & fine micro-detail in video:** Use **`Efficient-Large-Model/Open-H3-Regenerate-2K`** (3-step 2K refinement) + **`LBH-123-AI/Minimax_h3_latent_Upscaler`** (2D/3D neural latent upscaler) + **`speach1sdef178/MiniMax-H3-X2-Detail-VAE`**; and for still input keyframes (`<Picture 1>`), **`ostris/ostris_h3_image_vae`** explicitly fixes small text and faces on `MiniMax-H3-Image`.
   - **Closest RL / on-policy preference adapters:** **`mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA`** (`94♥`, `5.06 GB`, Consistency-model GRPO, `arXiv:2605.15190`) and **`taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs`** (`21.0k↓`, Reference-Asymmetric On-Policy Distillation, `arXiv:2610.11498`, improves background plausibility, sharpness & realism).

### 4.2 Verified Public / Ungated Quality, Filmic Grade, Face & Motion Adapters (SFW Only)

*(Note: NSFW-only collections such as `Hearmeman/minimax-h3-loras` and `SexGod1979/*` were inspected and intentionally excluded.)*

| Target Focus | Verified HF Repo ID / GitHub URL | Exact Weight File(s) & Size | Popularity & License | Trigger / Usage Notes |
|---|---|---|---|---|
| **Faces, Skin & Filmic Lighting** | [`fal/MiniMax-H3-Realism-People-LoRA`](https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA) | `h3-realism-people-t2v-i2v-r2v.safetensors` (`131.2 MB`) | `134.7k↓ · 587♥` · H3-Community | **Trigger:** `r34l1sm`. Vendor-trained on 176 24fps clips (16 sweeps); holds up faces in close-up, natural skin texture, documentary lighting & camera motion across T2V/I2V/R2V. |
| **Distant / Small Faces (Structural Fix)** | [`Carasibana/ComfyUI-H3-FaceRefine`](https://github.com/Carasibana/ComfyUI-H3-FaceRefine) | Code / ComfyUI node pack (no custom LoRA required) | `683★` · **MIT** | **Directly solves H3's small-face degradation** (which persists at 720p/1080p when head fraction is small): per-frame detect → crop face to canvas → H3 re-generate → stitch/composite back. |
| **Close-Up Facial Realism** | [`prithivMLmods/MiniMax-H3-Facial-Realism-CloseUp`](https://huggingface.co/prithivMLmods/MiniMax-H3-Facial-Realism-CloseUp) | `minimax-h3-facial-realism-closeup-cp2000.safetensors` (`74.6 MB`) | `30.5k↓ · 94♥` · H3-Community | Lightweight 75 MB adapter tuned specifically for portrait/close-up facial micro-detail and natural lighting. |
| **Facial Dynamics + Lip-Sync Speech** | [`vpakarinen/natural-face-speech-h3-lora`](https://huggingface.co/vpakarinen/natural-face-speech-h3-lora) | `natural_face_speech_h3_lora_v2_500.safetensors` (`310.2 MB`) | `47♥` · **Apache-2.0** | Weight `0.6–0.8`, 20–30 steps; improves facial muscle dynamics and English speech lip-sync (male/female voices in V2). |
| **Eyes / Skin / Hands Fidelity** | [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) (Civitai [`#2899220`](https://civitai.com/models/2899220) mirror) | `minimax-h3-t2va-t2v-polyhedron-perfect-eyes-perfect-skin/polyhedron_minimax_h3_image_lora_v2__perfe8ct.safetensors` (`310.2 MB`) | `5.1k↓` Civitai (`160👍`) · Public HF Mirror | **Triggers:** `perfe8ct`, `perfect hands`, `perfect skin`. Targets eyes, skin pores, and hand anatomy. |
| **Multi-Clip Face Anti-Burn** | [`Imagineer13/H3-Anti-Burn-LoRA`](https://huggingface.co/Imagineer13/H3-Anti-Burn-LoRA) | `h3_antiburn_universal_v1.safetensors` (`310.2 MB`) | `11.0k↓ · 19♥` · H3-Community | Apply on continuation clips in multi-segment videos; reduces crunchy/etched face burn from **`+61% → +4%`** across unseen checkpoints/turbos. |
| **Filmic Color Grade** | [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) (Civitai [`#2927223`](https://civitai.com/models/2927223) mirror) | `cinemagrade/cinemagrade_style_h3_ep50.safetensors` (`71.6 MB`) | Public HF Mirror | **Trigger:** `cinemagrade`. Applies filmic color grading that preserves subject geometry while removing flat digital cast. |
| **Authentic Filmic Texture / Grain (No Plastic Sheen)** | [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) (Civitai [`#2937713`](https://civitai.com/models/2937713) & [`#2908686`](https://civitai.com/models/2908686) mirrors) + [`orangesouth/MinimaxH3CinematicRealism`](https://huggingface.co/orangesouth/MinimaxH3CinematicRealism) | `minimax-h3-cinematic-version-official-release-no-tensor-erro/电影感loraV1.0正式版_剪枝与非剪枝通用.safetensors` (`310.2 MB`, pruned+unpruned safe) · `minimax-h3-cinematic-look-no-tensor-errors/...V0.1...safetensors` (`155.1 MB`) | `5.8k↓` Civitai (`230👍`) / `15♥` HF · Public HF Mirror | **No trigger.** Strips smooth "plastic AI" look for organic film grain, contrast, and shadow roll-off. *(Newer Civitai V2 `#2890588` `11.0k↓` requires Civitai token to download.)* |
| **35mm 1980s Cinema Look** | [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) (Civitai [`#2918690`](https://civitai.com/models/2918690) mirror) | `80sfilm-1980s-35mm-cinema-look-minimax-h3-style-lora/*.safetensors` | Public HF Mirror | **Trigger:** `film80style`. Analog 35mm cinema stock look. |
| **Beauty & Clarity Enhancer** | [`Zakyrie/minimax-h3-beauty-clarity-enhancer`](https://huggingface.co/Zakyrie/minimax-h3-beauty-clarity-enhancer) (Civitai [`#3025511`](https://civitai.com/models/3025511) mirror, also in `Alex995647`) | `MiniMaxH3_Enhancer_minimaxh3_3432130_epoch_5.safetensors` & `_epoch_10.safetensors` (`310.2 MB` each) | `1.6k↓` HF / `5.4k↓` Civitai · H3-Community | **No trigger.** General visual clarity, lighting, and detail boost (`vrgamedevgirl`); start at `epoch_5` or lower weight (`0.4–0.6`) to avoid over-sharpening. |
| **Micro-Detail & Realism Sliders** | [`Alex995647/loras-minimax-h3`](https://huggingface.co/Alex995647/loras-minimax-h3) + [`siraxe/3d_to_real_detail_slider_H3`](https://huggingface.co/siraxe/3d_to_real_detail_slider_H3) | `mmh3-detail-slider/DetailSlider-V1.safetensors` (`5.6 MB`) · `mmh3-realism-slider/MMH3-RealismSlider-V1.safetensors` (`2.7 MB`) · `sharper-video/Salia_Upscale_mmh3.safetensors` (`262.4 MB`) · `3d_to_real_H3_detail_slider_bf16.safetensors` (`74.6 MB`) | Public HF Mirrors / `18♥` (`siraxe`) | Ultra-tiny rank sliders (`2.7–5.6 MB`) to dial surface detail/sharpness up or down without changing composition. *(Civitai Realism Slider V2 `#3041489` `6.5k↓` requires Civitai token.)* |
| **Object & Action Logic (VBVR Reasoning)** | [`LiconStudio/Minimax-H3-VBVR`](https://huggingface.co/LiconStudio/Minimax-H3-VBVR) | `H3-Licon-VBVR-I2V-V2.safetensors` (`149.2 MB`) | `17.4k↓ · 197♥` · **Apache-2.0** | Trained on VBVR-Pro reasoning video data; reduces object duplication, clipping, and interpenetration in I2V. |
| **Human Motion & Continuity** | [`vpakarinen/better-human-motion-h3-lora`](https://huggingface.co/vpakarinen/better-human-motion-h3-lora) + `Alex995647` (`bunny-general-motion-continuity-repair` & `sss-rank-minimax-h3-smooth-slow-sync`) | `better_motion_h3_lora_v1_500.safetensors` (`310.2 MB`) · `Motion_Repair_V2.safetensors` (`148 MB`, Civitai `#2890788` `11.6k↓`) | `83♥` (**Apache-2.0**) / `11.6k↓` Civitai | Improves realistic human locomotion and temporal continuity (weight `0.4–0.8`). |
| **Spatial Physics & Camera Motion** | [`Jojocodex/minimax-h3-spatial-physics-lora`](https://huggingface.co/Jojocodex/minimax-h3-spatial-physics-lora) & [`Jojocodex/minimax-h3-Camera-Motion-lora`](https://huggingface.co/Jojocodex/minimax-h3-Camera-Motion-lora) | `wushu_spatial_physics_clean_3000_pruned.safetensors` (`155.1 MB`) · `camera_motion_h3_lora_v1_3000_pruned.safetensors` (`155.1 MB`) | `16.7k↓ · 145♥` / `18.2k↓ · 92♥` · **Apache-2.0** | Physics LoRA (weight `0.3–0.5`, pruned-compatible) improves collision/gravity logic; Camera Motion LoRA (trigger `camera motion` at prompt start, weight `0.8–1.0`) unlocks dolly/orbit/crane/tracking moves. |
| **Full Ref2VA Fine-Tune (HDR / Prompt Adherence)** | [`WarmBloodAban/Minimax-h3_Singularity`](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity) | `Minimax-h3_Singularity_ref2va_v2_bf16.safetensors` (`66.3 GB`) + pruned/INT8 variants | `1.13M↓ · 986♥` · **Apache-2.0** | Full Ref2VA checkpoint fine-tune with HDR color dynamic range, expanded action coverage, stronger prompt adherence, and audio-reference conditioning fix. |
| **Style Transfer & Character Swap** | [`Ashmotv/H3-Style-Transfer-LoRA`](https://huggingface.co/Ashmotv/H3-Style-Transfer-LoRA) · [`akatz-ai/MiniMax-H3-Character-Swap-LoRA`](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA) · [`pablodawson/MiniMax-H3-360-Orbit-LoRA`](https://huggingface.co/pablodawson/MiniMax-H3-360-Orbit-LoRA) | `Style_transfer_DS_step1080.safetensors` (`155 MB`) etc. | `439♥` / `880♥` / `577♥` · H3-Community | Specialized Ref2VA editing/production LoRAs (triggers: `Styl3_transf3r`, etc.). |

---

## 5. Few-Step Distilled & Learned-Sparse Checkpoints / LoRAs (4–8 Steps)

When a `5×–20×` step reduction is prioritized (e.g., interactive previews, drafts, or two-stage pipelines where `Open-H3-Regenerate-2K` / base H3 refines the draft):

| Repo ID / URL | Tasks & Steps | Exact Highlights & Weights | Downloads / Likes | License |
|---|---|---|---|---|
| **[`OpenVDN/vdn-minimax-h3`](https://huggingface.co/OpenVDN/vdn-minimax-h3)** & **[`OpenVDN/vdn-minimax-h3-edge`](https://huggingface.co/OpenVDN/vdn-minimax-h3-edge)** | T2VA / I2VA / FL2VA / Ref2VA-like · **50-step hybrid** (`stage-b-step-2000`) or **8-step DMD** (`stage-dmd-step-250`) | **Highest-fidelity learned accelerator.** Plug-and-play `4.28 GB` linear branch + `334 MB` / `852 MB` LoRAs (`-0.18 dB` FL2VA PSNR vs base 50-step!). `vdn-minimax-h3-edge` ships `22.9 GB` Blackwell FP8 weights for `FlashML-org/FreeVideo`. | `2.0k↓ · 332♥` (HF) / `53.6k↓` (MS) | Apache-2.0 code / H3-Community |
| **[`FastVideo/FastVideo-FastH3-8-Step-V2`](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2)** + **[`-NVFP4-Consumer`](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer)** + **[`FastH3-Omni-NVFP4-QAD`](https://huggingface.co/FastVideo/FastH3-Omni-NVFP4-QAD)** | T2VA (`8-Step-V2`) & full Ref2VA+Audio (`Omni-8-Step-V1` / `Omni-NVFP4-QAD`) · **8 steps** | DMD2 + VSA-H3 (80% sparsity, shift 10). `NVFP4-Consumer` & `Omni-NVFP4-QAD` explicitly target **DGX Spark GB10** with precomputed `155 MB` `adaln_tables.pt` (skips 26 GB AdaLN projections) & trimmed 50L NVFP4 Qwen3-VL. *(4-step LoRA-only weights live at [`FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA`](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA): `dense-datafree` `1.49 GB`, `vsa-datafree` `5.34 GB`.)* | `1.2k–34k↓` (`145–324♥`) | H3-Community |
| **[`VideoRebirthAI/hyperflow-h3-flash`](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)** | T2VA / I2VA / FL2VA / Ref2VA · **4 / 6 / 8 steps** (default 6, CFG-free) | Compressed **14B** few-step model (`27.4 GB` BF16, `15.9 GB` INT8, GGUF Q4–Q8) with **day-0 NVlabs `Sol-Engine` support** (`models/minimax_h3/HyperFlow-Flash/`). | `1.02M↓ · 337♥` | H3-Community |
| **[`lightx2v/Minimax-h3-Turbo`](https://huggingface.co/lightx2v/Minimax-h3-Turbo)** & **[`lightx2v/Minimax-H3-Turbo-Fusion`](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion)** ([GH `428★`](https://github.com/ModelTC/Minimax-H3-Turbo)) | FL2VA (`Turbo`) & Ref2VA (`Turbo-Fusion`) · **4 or 8 steps** (768p) | Industry-standard distilled LoRAs (`minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors` `1.38 GB`; `ref2v_turbo_fusion_8step_v1.0_lite_r32.safetensors` `665 MB` / full `3.78 GB`). | `1.93M↓ · 1,236♥` / `99.8k↓ · 169♥` | Apache-2.0 code / H3-Community |
| **[`larryvrh/MiniMax-H3-Turbo-Lora`](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora)** ([Pruned ComfyUI `drbaph`](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI)) | T2VA / I2VA · **4–8 steps** (best at **6–8 steps**) | **`minimax_h3_turbo_v4_step600_ema.safetensors`** (fixes `v1` over-sharpening/plastic look; strong faces, fingers & static shots). | `165.3k↓ · 1,271♥` | **Apache-2.0** |
| **[`taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs`](https://huggingface.co/taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs)** | Ref2VA · **6 or 8 steps** (`arXiv:2610.11498`) | Parametric Trajectory Distillation + Reference-Asymmetric On-Policy Distillation (`8.31 GB` 6-step / `11.11 GB` 8-step); upgrades sharpness & realism over plain PTD (`MiniMax-H3-PTD-LoRAs`) and Alibaba PDD (`alibaba-pai/MiniMax-H3-Acc-LoRAs`, `28.9k↓`, `1.37 GB` 8-step FL2VA/Ref2VA). | `21.0k↓ · 31♥` | H3-Community |
| **[`Pika-Labs/Pika-H3-Flex-Turbo-LoRA`](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA)** | FL2VA & Ref2VA · **2 / 4 / 8-step HD** | Single-file LoRAs: `lite_r32` (`310 MB` 4-step) and `8step_hd` (`3.91 GB` FL2VA/Ref2VA). | `205.9k↓ · 210♥` | H3-Community |
| **[`Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview`](https://huggingface.co/Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview)** & **[`-R2VA-Veda-Preview`](https://huggingface.co/Veda-Sparse/Minimax-H3-R2VA-Veda-Preview)** | T2VA & Ref2VA · **Learned block-sparse attention** (`arXiv:2605.30325`) | Compact `275.4 MB` FP8 sparse-attention adapter checkpoints (`veda-sparse/Miowtion`). | `16.4k↓ · 120♥` / `24.7k↓ · 59♥` | H3-Community |

---

## 6. Recommended Download & Build Commands (GB10 `sm_121` ARM64 Ready)

*(Uses `hf download` from `huggingface_hub >= 0.30`; substitute `huggingface-cli download` on older installs. Every command below was verified against exact live repo filenames on 2026-12-11.)*

### 6.1 Tier 1 — Zero-Distillation Acceleration & Fast VAEs (Recommended for `<2%` Fidelity Budget)

```bash
# 1. NVlabs Sol-Engine (MUST checkout the `sol-engine` branch — NOT `main`!)
git clone -b sol-engine --single-branch https://github.com/NVlabs/Sana.git /opt/sol-engine
# Inspect GB10 base 50-step full-opt config (3.92x speedup on DGX Spark):
#   /opt/sol-engine/models/minimax_h3/GB10/README.md
#   /opt/sol-engine/config/minimax_h3/gb10_fullopt.toml

# 2. NVlabs 24-Layer Fast H3 Video VAE Decoder (6.47 GB, 45.4 dB PSNR)
hf download Efficient-Large-Model/Sol-H3-VAE --local-dir ./weights/sol-h3-vae

# 3. FastVideo Blackwell NVFP4 VAE Decoders (quality-36L = 1.39 GB; fast-8L = 328 MB)
hf download FastVideo/FastH3-NVFP4-VAE-Decoder \
  quality-36L/decoder-nvfp4.safetensors quality-36L/config.json \
  fast-8L/decoder-nvfp4.safetensors fast-8L/config.json \
  convert_to_fastvideo_pt.py \
  --local-dir ./weights/fasth3-nvfp4-vae

# 4. Lossless AdaLN-Pruned Base MiniMax-H3 (Diffusers format: 40.24 GB/partition)
#    Download only transformer/ (FL2VA) or transformer_ref/ (Ref2VA) if reusing :8080 conditioner:
hf download multimodalart/MiniMax-H3-Pruned \
  --include "transformer/*" "modular_model_index.json" \
  --local-dir ./weights/minimax-h3-pruned

# 5. Spark-H3 Adaptive Block-Sparse Attention (Apache-2.0 — patch (12,1)->SM120 on GB10)
git clone https://github.com/zechengtang/Spark-H3.git ./repos/Spark-H3

# 6. vipshop/ffpa-attn FP8/FP4 Attention (ARM64 GB10 MUST build from source with sm_120f!)
git clone https://github.com/vipshop/ffpa-attn.git ./repos/ffpa-attn
cd ./repos/ffpa-attn && bash ./build.sh --arch sm_120f --ext all --headdim 64,128
```

### 6.2 Tier 2 — Visual Quality, Filmic Grade, Distant Faces & 2K Detail Refinement

```bash
# 7. Neural 24-ch Latent Upscaler (Apache-2.0; 2D = 364 MB cuts MSE 84.7%; 3D = 691 MB)
hf download LBH-123-AI/Minimax_h3_latent_Upscaler \
  minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors \
  minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors \
  --local-dir ./weights/h3-latent-upscaler

# 8. Open-H3-Regenerate-2K (3-step 768p->2K refiner LoRA via Kijai compact extract = 155 MB,
#    or full checkpoint from Efficient-Large-Model/Open-H3-Regenerate-2K)
hf download Kijai/MiniMax-H3-experimental \
  loras/minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors \
  loras/minimax_h3_open_regenerate_2k_ic_lora_avg_rank_21_bf16.safetensors \
  --local-dir ./weights/h3-regenerate-2k-lora

# 9. Human / Face Realism LoRAs + Distant-Face Refine Node + Anti-Burn LoRA
hf download fal/MiniMax-H3-Realism-People-LoRA \
  h3-realism-people-t2v-i2v-r2v.safetensors --local-dir ./weights/loras
hf download prithivMLmods/MiniMax-H3-Facial-Realism-CloseUp \
  minimax-h3-facial-realism-closeup-cp2000.safetensors --local-dir ./weights/loras
hf download vpakarinen/natural-face-speech-h3-lora \
  natural_face_speech_h3_lora_v2_500.safetensors --local-dir ./weights/loras
hf download Imagineer13/H3-Anti-Burn-LoRA \
  h3_antiburn_universal_v1.safetensors --local-dir ./weights/loras
git clone https://github.com/Carasibana/ComfyUI-H3-FaceRefine.git ./repos/ComfyUI-H3-FaceRefine

# 10. Filmic Color Grade, Cinematic Grain, Eyes/Skin/Hands & Detail Enhancers (Ungated HF Mirrors!)
hf download Alex995647/loras-minimax-h3 \
  "cinemagrade/cinemagrade_style_h3_ep50.safetensors" \
  "minimax-h3-cinematic-version-official-release-no-tensor-erro/电影感loraV1.0正式版_剪枝与非剪枝通用.safetensors" \
  "minimax-h3-t2va-t2v-polyhedron-perfect-eyes-perfect-skin/polyhedron_minimax_h3_image_lora_v2__perfe8ct.safetensors" \
  "mmh3-detail-slider/DetailSlider-V1.safetensors" \
  "mmh3-realism-slider/MMH3-RealismSlider-V1.safetensors" \
  "sharper-video/Salia_Upscale_mmh3.safetensors" \
  --local-dir ./weights/loras-quality
hf download Zakyrie/minimax-h3-beauty-clarity-enhancer \
  MiniMaxH3_Enhancer_minimaxh3_3432130_epoch_5.safetensors \
  MiniMaxH3_Enhancer_minimaxh3_3432130_epoch_10.safetensors \
  --local-dir ./weights/loras-quality

# 11. Motion, Physics & Continuity LoRAs (Apache-2.0)
hf download LiconStudio/Minimax-H3-VBVR H3-Licon-VBVR-I2V-V2.safetensors --local-dir ./weights/loras
hf download vpakarinen/better-human-motion-h3-lora better_motion_h3_lora_v1_500.safetensors --local-dir ./weights/loras
hf download Jojocodex/minimax-h3-spatial-physics-lora wushu_spatial_physics_clean_3000_pruned.safetensors --local-dir ./weights/loras
```

### 6.3 Tier 3 — Learned Hybrid-Attention & 6–8 Step Distilled Fast Paths

```bash
# 12. VDN-H3 Plug-and-Play Hybrid Attention (skips 66 GB h3-base/!)
git clone https://github.com/OpenVDN/vdn-minimax-h3.git ./repos/vdn-minimax-h3
# 50-step hybrid (2.6-3.2x, near-lossless):
hf download OpenVDN/vdn-minimax-h3 --include "stage-b-step-2000/*" --local-dir ./weights/vdn-h3
# 8-step hybrid+DMD (16-20x, -0.18 dB FL2VA PSNR):
hf download OpenVDN/vdn-minimax-h3 --include "stage-dmd-step-250/*" --local-dir ./weights/vdn-h3

# 13. FastH3 8-Step V2 (NVFP4 Spark/Consumer) & FastH3 Omni NVFP4 QAD (Ref2VA + Audio)
hf download FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer \
  --local-dir ./weights/fasth3-8step-v2-nvfp4-consumer
hf download FastVideo/FastH3-Omni-NVFP4-QAD \
  --local-dir ./weights/fasth3-omni-nvfp4-qad

# 14. Best 8-Step Distillation LoRAs (LightX2V FL2VA/Ref2VA & Larry Turbo v4)
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors --local-dir ./weights/loras-turbo
hf download lightx2v/Minimax-H3-Turbo-Fusion \
  minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32.safetensors --local-dir ./weights/loras-turbo
hf download larryvrh/MiniMax-H3-Turbo-Lora \
  minimax_h3_turbo_v4_step600_ema.safetensors --local-dir ./weights/loras-turbo
```

---

## 7. Curated Ecosystem Indexes & Monitoring

For tracking future releases (especially **`MeiGen-AI/LiveVAE`** weights when published, and any future H3 video text/DPO LoRAs):
- [`AtlasCloudAI/awesome-minimax-h3`](https://github.com/AtlasCloudAI/awesome-minimax-h3) (`27★`, CC-BY-4.0, API-verified twice weekly, 137 SFW entries)
- [`wildminder/awesome-minimax-H3`](https://github.com/wildminder/awesome-minimax-H3) (`636★`, deep weight/quant/node inventory)
- [`FastVideo` HF Organization](https://huggingface.co/FastVideo) (91 repos including `FastH3-Omni` & `FastH3-NVFP4-VAE-Decoder`)
- [`Efficient-Large-Model` HF Organization](https://huggingface.co/Efficient-Large-Model) (NVlabs/MIT Han Lab: `Sol-H3-VAE`, `Open-H3-Regenerate-2K`, `StreamRender-H3`, `H3-to-LTX-Latent-Adapter`)
