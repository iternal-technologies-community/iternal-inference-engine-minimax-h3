<!--
  Iternal Inference Engine: MiniMax H3
  Bare-metal C++/CUDA sm_121 inference engines & cross-architecture conditioning
  for 33B joint audio-video diffusion on single-node unified-memory Blackwell
  https://iternal.ai | launch@iternal.ai
-->

<p align="center">
  <img src="assets/images/hero_banner.png" alt="Iternal Inference Engine: MiniMax H3 on Dell Pro Max GB10" width="100%" />
</p>

<h3 align="center">Bare-metal C++/CUDA 13.0 (<code>sm_121</code>) engines and cross-architecture conditioning for 33.12B joint audio-video diffusion on a single 128 GB unified-memory workstation</h3>

<p align="center">
  <em>Developed by <a href="https://iternal.ai">Iternal Technologies, Inc.</a> &mdash; co-resident <code>iie-gb10</code>, <code>HyperBridge-AV</code>, <code>iie-h3-c</code>, and native CUDA OpenVDN on Dell Pro Max GB10.</em>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Iternal_Community_%26_Academic-132034?style=flat-square" alt="License: Iternal Community & Academic" /></a>
  <img src="https://img.shields.io/badge/CUDA-13.0_%C2%B7_sm__121-007EC7?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 13.0 sm_121" />
  <img src="https://img.shields.io/badge/Kernels-cuDNN_9.20_%C2%B7_CUTLASS-1B355C?style=flat-square" alt="cuDNN 9.20 & CUTLASS" />
  <a href="#dell-pro-max-gb10-research-series"><img src="https://img.shields.io/badge/Research_Series-4_Papers-0069A8?style=flat-square" alt="Research Series: 4 Papers" /></a>
  <a href="./ENTERPRISE.md"><img src="https://img.shields.io/badge/Enterprise-launch%40iternal.ai-A8813E?style=flat-square" alt="Enterprise: launch@iternal.ai" /></a>
</p>

<p align="center">
  <strong>1.86&times;&ndash;1.88&times;</strong> 1080p Cinema Speed &nbsp;&middot;&nbsp;
  <strong>&minus;38.0 GiB</strong> Co-Resident Peak RAM &nbsp;&middot;&nbsp;
  <strong>4.69 s</strong> 33B Preset Hot-Swap &nbsp;&middot;&nbsp;
  <strong>25.0 s</strong> Zero-Swap Long-Take &nbsp;&middot;&nbsp;
  <strong>24.8&times;</strong> Projected on B300 Ultra
</p>

<p align="center">
  <a href="#executive-summary">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#verified-single-node-dell-pro-max-gb10-benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#four-pillar-co-resident-architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#real-1080p-and-long-take-side-by-side-visual-showcase">Visual Showcase</a> &nbsp;&middot;&nbsp;
  <a href="#blackwell-sm_121-bare-metal-kernel-engineering">CUDA Kernels</a> &nbsp;&middot;&nbsp;
  <a href="#single-gpu-scaling-desktop-gb10-to-datacenter-blackwell-ultra">Datacenter Scaling</a> &nbsp;&middot;&nbsp;
  <a href="#dell-pro-max-gb10-research-series">Research Papers</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#licensing-and-commercial-use">Licensing</a>
</p>

---

## Executive Summary

Running full 33.12B joint audio-video diffusion (`MiniMax-H3`) alongside a 35B multimodal conditioning model on a single 128 GB unified-memory workstation hits two hard ceilings under standard PyTorch stacks: a **120+ GiB unified-memory OOM wall** (forcing service restarts or swap thrashing between text encoding and video synthesis) and **38&ndash;39.5 minutes per 1080p clip** due to Python dispatch overhead, uncoalesced attention, and Linux page-cache inflation across preset loads.

**Iternal Inference Engine: MiniMax H3** removes both walls without retraining a single Diffusion Transformer (DiT) weight. Built in C and CUDA 13.0 for NVIDIA Grace Blackwell (`sm_121`, 48 SMs, 100 W TDP, 128 GB unified LPDDR5X), the stack combines four verified components in one live co-resident deployment:

- **`iie-gb10` (`:8080`)** &mdash; Bare-metal C/CUDA inference server for `Qwen4-35B-A3B` with 0 MB RAM asynchronous NVMe streaming of the 20B Native-FP8 Per-Layer N-gram Embedding (Engram) table (`18.46&ndash;19.41 GiB` unified RAM, `26.91 tok/s` = `3.24&times;` faster and `4.95&times;` leaner than vLLM FP8).
- **`HyperBridge-AV`** &mdash; Cross-architecture 4-stream hyper-connection conditioning bridge mapping live `Qwen4-35B-A3B` + 27-layer ViT DeepStack `[8, 16, 24]` features onto MiniMax-H3's frozen `TokenRefiner` (`0.9855`&ndash;`0.9938` cosine alignment, zero DiT retraining).
- **`iie-h3-c` (`libiie_h3_c.so`) & Native CUDA OpenVDN (`libiie_h3_openvdn.so`)** &mdash; Bare-metal C++/CUDA dense DiT and hybrid linear-attention long-take engines executing pre-packed `O_DIRECT` `.iie` weights inside a bounded `30.59 GiB` CUDA arena with 50-layer CUDA Graphs, CUTLASS `arch::Sm89` fused `FC1 + SwiGLU` (`223.4 TFLOPS` = `98.2%` FP8 roofline), and zero-copy online-LSE sliding-window cuDNN 9.20 attention.
- **Surgical Audio-Visual Control & Finishing** &mdash; Zero-overhead (`0 ms`) rank-8 orthogonal music-subspace abliteration, exact cross-framework LoRA merging, BF16 chunked `Sol-H3-VAE` decoding, clean-room scene-linear filmic tone mapping, and organic `-58 dBFS` room-tone finishing.

> [!IMPORTANT]
> **Zero-Weights Repository:** This repository distributes Iternal Technologies' inference engines, CUDA kernels, bridge architectures, weight packers, serving code, and four technical papers only. **Zero third-party model weights, checkpoints, LoRA adapters, ONNX binaries, or derived tensors are included.** Users must independently obtain upstream weights and comply with upstream model licenses. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

### Verified Single-Node Dell Pro Max GB10 Benchmarks

All measurements below were recorded on a single **Dell Pro Max GB10** (`sm_121`, 128 GB unified LPDDR5X, 100 W TDP, CUDA 13.0, cuDNN 9.20) with `:8080 iie-gb10` co-resident where noted.

| Workload (Single Dell Pro Max GB10) | PyTorch / Reference Baseline | Iternal Native C++/CUDA | Speedup | Peak Memory / Delta | Verified Fidelity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1080p Cinema &mdash; Monaco Street Circuit**<br><sub>`1920×1088` &middot; `90f` (`3.75 s`) &middot; 23 NFE &middot; 1:1 `seed=52026`</sub> | `2,370.1 s` (`39.50 min`)<br><sub>PyTorch FP8 &middot; `27.18 s` load</sub> | **`1,257.9 s`** (`20.96 min`)<br><sub>`iie-h3-c` &middot; `5.65 s` load (`4.81×`)</sub> | **`1.88×`**<br><sub>`−18.5 min`</sub> | **`30.59 GiB`** CUDA<br><sub>`−4.90 GiB` vs. `35.49 GiB`</sub> | Shared cuts `[44, 81]` &middot; Shot-1 `28.68 dB` / `0.9383` SSIM &middot; Audio cos `0.876` |
| **1080p Cinema &mdash; Live Co-Resident HTTP**<br><sub>`1920×1088` &middot; `90f` (`3.75 s`) &middot; 23 NFE &middot; `S=59,440`</sub> | `2,271.0 s` (`37.85 min`)<br><sub>PyTorch FP8 &middot; `121.30 GiB` host peak</sub> | **`1,218.1 s`** live (`1,270.2 s` offline)<br><sub>`52.96 s/NFE` alongside `:8080`</sub> | **`1.86×`** live<br><sub>`1.79×` offline</sub> | **`83.35 GiB`** host peak<br><sub>**`−38.0 GiB`** host RAM</sub> | `Graph vs. Eager maxAbs = 0.0` &middot; Audio cos `0.99983` |
| **1080p Full-Filter Cinema &mdash; Q2 Boardroom**<br><sub>`1920×1088` &middot; `90f` (`3.75 s`) &middot; Dual-LoRA + Zero-Music + Grade + Refine</sub> | `1,498.5 s` (`24.98 min`)<br><sub>PyTorch BF16 FoldedAdaLN</sub> | **`1,249.4 s`** (`20.82 min`)<br><sub>`iie-h3-c` FP8 + BF16 `fc2`</sub> | **`1.20×`** | **`30.59 GiB`** CUDA<br><sub>`−7.35 GiB` vs. `37.94 GiB`</sub> | Exact cuts `[48, 84]` &middot; Shot-1 `34.62 dB` &middot; `5/5` YuNet faces &middot; `0.0%` clip |
| **1080p Preview**<br><sub>`1920×1088` &middot; `90f` (`3.75 s`) &middot; 12 NFE</sub> | `702.5 s` (`11.71 min`)<br><sub>PyTorch FP8</sub> | **`618.0 s`** (`593.0 s` live HTTP)<br><sub>`10.30 min` offline</sub> | **`1.14×`** | **`30.59 GiB`** CUDA | `Graph vs. Eager maxAbs = 0.0` |
| **720p Cinema Parity**<br><sub>`1280×704` &middot; `107f` (`4.46 s`) &middot; 23 NFE</sub> | `571.2 s` (`9.52 min`)<br><sub>PyTorch FP8</sub> | **`473.6 s`** (`7.89 min`)<br><sub>`iie-h3-c`</sub> | **`1.21×`** | **`27.81 GiB`** CUDA | **`41.76 dB`** PSNR &middot; **`0.9844`** SSIM &middot; `V_cos 0.99993` |
| **720p Preview Parity**<br><sub>`1280×704` &middot; `107f` (`4.46 s`) &middot; 12 NFE</sub> | `291.2 s` (`4.85 min`)<br><sub>PyTorch FP8</sub> | **`242.1 s`** (`4.03 min`)<br><sub>`iie-h3-c`</sub> | **`1.20×`** | **`27.81 GiB`** CUDA | **`39.02 dB`** PSNR &middot; `0.9777` SSIM |
| **Long-Take OpenVDN (`14.38 s`)**<br><sub>`1344×768` &middot; `345f` &middot; 8 NFE continuous AV</sub> | `867.3 s` (`14.46 min`)<br><sub>Stock PyTorch OpenVDN</sub> | **`734.8 s`** (`12.25 min`)<br><sub>`libiie_h3_openvdn.so`</sub> | **`1.18×`** | **`37.32 GiB`** res / `37.82 GiB` peak<br><sub>**`−34.1 GiB`** peak CUDA</sub> | Audio cos **`0.9925`** &middot; Video cos `0.9520` |
| **Long-Take OpenVDN (`25.00 s`)**<br><sub>`1344×768` &middot; `600f` &middot; 8 NFE continuous AV</sub> | OOM / swap wall<br><sub>Exceeds 128 GB unified RAM</sub> | **`1,393.5 s`** (`23.22 min`)<br><sub>`libiie_h3_openvdn.so`</sub> | **Zero-Swap** | **`40.66 GiB`** res / `50.21 GiB` peak<br><sub>Zero LLM eviction</sub> | Continuous 600-frame multi-cut audio-video |
| **33B Preset Hot-Swap (`24.52 GiB` `.iie`)**<br><sub>In-place `O_DIRECT` arena reload</sub> | `29.1&ndash;44.5 s`<br><sub>Python safetensors + page cache</sub> | **`4.65&ndash;4.73 s`** (`4.69 s` typical)<br><sub>`5.61 GB/s` 6-thread `O_DIRECT`</sub> | **`6&ndash;9×`** | **`0.0 GiB`** page-cache bloat<br><sub>`0.0 GiB` drift over 6-job soak</sub> | `679/679` CRC32-verified tensors |
| **Co-Resident LLM (`Qwen4-35B-A3B` on `:8080`)**<br><sub>20B Native-FP8 Engram streamed from NVMe</sub> | `8.31 tok/s`<br><sub>vLLM FP8 (`~96 GiB` UMA)</sub> | **`26.91 tok/s`**<br><sub>`iie-gb10` (`0 MB` RAM Engram)</sub> | **`3.24×`** | **`18.46&ndash;19.41 GiB`** UMA<br><sub>**`4.95×`** leaner (`16.5 GiB` weights)</sub> | `12/12` exact greedy parity vs. vLLM |

---

## Four-Pillar Co-Resident Architecture

<p align="center">
  <img src="assets/images/arch_four_pillar_diagram.png" alt="Iternal Inference Engine: MiniMax H3 Co-Resident Pipeline on Dell Pro Max GB10" width="100%" />
</p>

All four stages reside concurrently inside **~66 GiB of active unified memory** on a single 128 GB Dell Pro Max GB10 (`119.7&ndash;121.6 GiB` usable LPDDR5X), retaining **~54 GiB of free headroom** for OS stability, 1080p activation scratch, and zero-restart transitions between short cinema shots and `25.0 s` continuous long takes:

1. **`iie-gb10` (`:8080`) &mdash; Bare-Metal Multimodal Language Engine:** Serves `Qwen4-35B-A3B` in pure C/CUDA (`16.5 GiB` GPU weight footprint, `18.46&ndash;19.41 GiB` total process RAM) using lossless FP16 dense projections, QuaRot-RHT INT4 MoE experts, and 16-thread asynchronous POSIX `pread` streaming of the 19.07 GiB Native-FP8 Engram table at `0 MB` unified RAM (`0.09&ndash;0.77 ms` NVMe wait).
2. **`HyperBridge-AV` &mdash; Cross-Architecture Trajectory Stitcher:** Projects `Qwen4-35B-A3B` hidden states plus multi-image 27-layer ViT DeepStack `[8, 16, 24]` features into MiniMax-H3's frozen `TokenRefiner` (`59 MB` bridge projection core / `255.9M` full multimodal bridge, `0.9855`&ndash;`0.9938` cosine alignment), replacing the legacy `47.98 GiB` `Qwen3-VL-32B` encoder with zero DiT weight modification.
3. **`iie-h3-c` (`libiie_h3_c.so`) & Native CUDA OpenVDN (`libiie_h3_openvdn.so`):** Executes the 50-layer 33.12B DiT inside a static `24.52 GiB` weight / `26.8 GiB` resident / `30.59 GiB` 1080p-peak CUDA arena with 50-layer CUDA Graphs. Long-take requests (`14.38&ndash;25.00 s`) cleanly hand off to `libiie_h3_openvdn.so` and reload the dense arena in `5.71 s` without interrupting `:8080`.
4. **`Sol-H3-VAE` & Cinematic Finishing:** Decodes latents via windowed BF16 `Sol-H3-VAE` (`chunk=10`, `4.26×` faster than baseline VAE at `40.02&ndash;53.48 dB` PSNR), followed by clean-room scene-linear filmic tone mapping and halation (`opt_h3_gb10/arri_filmic_grade.py`), optional YuNet face-region refinement, and organic `-58 dBFS` stereo room-air finishing (`opt_h3_gb10/audio_post.py`).

---

## Real 1080p and Long-Take Side-by-Side Visual Showcase

Every plate below is a real hardware render captured on a single Dell Pro Max GB10 comparing the reference PyTorch pipeline against Iternal's bare-metal C++/CUDA engines under matched prompts, seeds, and schedulers.

### 1. Q2 Conference Room &mdash; 1080p Full-Filter Cinema (`1920×1088`, `90f = 3.75 s`)

<p align="center">
  <img src="assets/comparisons/q2_conference_1080p_pt_vs_native_c.png" alt="Q2 Conference Room 1080p Full-Filter Cinema: PyTorch BF16 vs. Native C iie-h3-c" width="100%" />
</p>

> **PyTorch BF16 FoldedAdaLN** (`1,498.5 s`, `37.94 GiB` CUDA) vs. **Native C `iie-h3-c`** (**`1,249.4 s` = `1.20×` faster**, **`30.59 GiB` = `−7.35 GiB` peak CUDA**). Identical multi-shot editorial cuts `[48, 84]`, Shot-1 **`34.62 dB` PSNR**, `5/5` YuNet face detections, `1/1` binder lock, `0.0%` highlight clipping, halo metric `5.445`, with the full production stack active (`0.55 + 0.55` dual cinema LoRAs, zero-music subspace abliteration, BF16 `chunk=10` `Sol-H3-VAE`, clean-room scene-linear filmic grade, `-58 dBFS` room air, and post-refinement).

### 2. Monaco Street Circuit &mdash; 1080p 1:1 Seed-Matched Cinema (`1920×1088`, `90f = 3.75 s`)

<p align="center">
  <img src="assets/comparisons/monaco_1080p_pt_vs_native_c.png" alt="Monaco Street Circuit 1080p Cinema 1:1 Seed-Matched Comparison: PyTorch FP8 vs. Native C iie-h3-c" width="100%" />
</p>

> **1:1 seed-matched (`seed=52026`) comparison:** **PyTorch FP8** (`2,370.1 s` / `39.50 min`, `27.18 s` model load, `35.49 GiB` peak CUDA) vs. **Native C `iie-h3-c`** (**`1,257.9 s` / `20.96 min` = `1.88×` faster**, saving **`18.5 min`** per clip; **`5.65 s` load = `4.81×` faster**; **`30.59 GiB` = `−4.90 GiB` peak CUDA**). Exact shared camera cuts `[44, 81]` across Trackside Apex (`f14`, **`28.68 dB` PSNR / `0.9383` SSIM**), Low Front-Wing Tracking (`f60`), and Harbor Chicane Exit (`f85`), audio cosine `0.876`, `0.0%` highlight/shadow clipping.

### 3. Native CUDA OpenVDN &mdash; `14.38 s` (`345f`, 8 NFE) Continuous Long-Take

<p align="center">
  <img src="assets/comparisons/openvdn_14s_stock_vs_native.png" alt="Native CUDA OpenVDN 14.38 s Long-Take Side-by-Side Comparison: Stock PyTorch vs. libiie_h3_openvdn.so" width="100%" />
</p>

> **Left: Stock PyTorch OpenVDN** (`867.3 s`, `63.55 GiB` resident / `71.90 GiB` peak CUDA) vs. **Right: Native CUDA `libiie_h3_openvdn.so`** (**`734.8 s` = `1.18×` faster**, **`37.32 GiB` resident / `−34.1 GiB` peak CUDA**), audio cosine **`0.9925`**. The same native CUDA hybrid-attention suite scales cleanly to **`25.0 s` (`600f`) zero-swap continuous long takes** (`1,393.5 s` in `40.66 GiB` resident RAM) alongside live `:8080 iie-gb10`.

### 4. 720p Cinema Numerical & Visual Parity (`1280×704`, `107f = 4.46 s`, 23 NFE)

<p align="center">
  <img src="assets/comparisons/cinema_720p_pt_vs_native_c.png" alt="720p Cinema Numerical and Visual Parity: PyTorch FP8 vs. Native C iie-h3-c" width="100%" />
</p>

> **Left: PyTorch FP8** (`571.2 s`) vs. **Right: Native C `iie-h3-c`** (**`473.6 s` = `1.21×` faster** in `27.81 GiB` CUDA), achieving **`41.76 dB` PSNR** and **`0.9844` SSIM** (`V_cos = 0.99993`, `A_cos = 0.99984`).

---

## Blackwell `sm_121` Bare-Metal Kernel Engineering

<p align="center">
  <img src="assets/images/sm121_kernel_breakthroughs.png" alt="Blackwell sm_121 Native Kernel Architecture — Four Bare-Metal C++/CUDA Breakthroughs" width="100%" />
</p>

<p align="center">
  <sub><em>Note on Rank-24 Folding: Exact Rank-24 AdaLN projection folding compresses the <code>26.01 GB</code> AdaLN parameter set to <code>232 MB</code> (<code>112&times;</code> reduction, <code>rel_RMS = 1.40e-4</code>), paired with <code>0 ms</code> baked rank-8 zero-music subspace abliteration (<code>k=8, &alpha;=1.0</code>) and zero-overhead LoRA weight merging inside pre-packed <code>.iie</code> binaries.</em></sub>
</p>

First-principles roofline calibration on Dell Pro Max GB10 (`226.12 GB/s` D2D copy, `96.84 TFLOPS` BF16, `227.55 TFLOPS` FP8) drove four architectural decisions inside `iie-h3-c` and `libiie_h3_openvdn.so`:

| Subsystem | Hardware Constraint Diagnosed on `sm_121` | Engineered Native C++/CUDA Solution | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Static Zero-Copy Weight Arena & `O_DIRECT` Loader** | Python safetensors loading duplicates shards in Linux page cache (`121.30 GiB` unified RAM peak, `29.1&ndash;44.5 s` swaps). | 6-thread double-buffered 16 MiB `pread(O_DIRECT)` + `POSIX_FADV_DONTNEED` into a fixed `24.52 GiB` weight (`30.59 GiB` peak) arena. | **`4.69 s`** in-place preset hot-swap (`5.61 GB/s`), **`−38.0 GiB`** host RAM, `0.0 GiB` leak drift |
| **CUTLASS `arch::Sm89` Fused `FC1 + SwiGLU` + BF16 `fc2`** | CUTLASS 3.x `Sm120 kind::f8f6f4` throttles to `54.4 TFLOPS` (`1/4` rate) on `sm_121`; post-SwiGLU activations saturate FP8 on `fc2`. | 2-pass in-place CUTLASS 2.x `arch::Sm89` fused `FC1 + SwiGLU` (`223.4 TFLOPS` = `98.2%` roof) + persistent BF16 `mlp.fc2` & boundary blocks `{0, 1, 48, 49}`. | **`−13.27 ms/layer`**, `−2.91` to `−10.6 GB` scratch, **`41.76 dB`** PSNR, `0.000%` saturation |
| **1-Warp Zero-Sync Fusion & CUDA Graphs** | Multi-kernel norm/RoPE/quantize launches inflate host dispatch and memory traffic across 50 layers &times; 23 NFEs. | Single-warp `uint2 __shfl_sync(lane ± 12)` fusion of `QKV + QK-Norm + 3D RoPE + SolPre` (`90%` memory roof) + fused `GateRes + Norm2 + AdaLN + DynFP8` + zero-recapture device-scalar music-abliteration control inside 50-layer CUDA Graphs. | **`−28.99 ms/layer`** norm/AdaLN savings, **`Graph vs. Eager maxAbs = 0.0`** |
| **Native Hybrid Attention (`cuDNN 9.20` + CuTe + Online-LSE)** | FlashAttention-4 is unavailable on `sm_121`; dense 1080p SDPA (`640.1 ms/L`) and stock OpenVDN (`71.90 GiB`) bottleneck long clips. | Zero-transpose `BTHD` cuDNN 9.20 SDPA (`93.6 TFLOPS` = `96.7%` BF16 roof), AOT CuTe `sm_120` sparse attention (`4.04×` vs. dense SDPA), and zero-copy 2-pass online-LSE `WindowSDPA` (`−11.93 GiB/layer`, `cos = 0.999994`) + Tensor-Core `FrameStats` (`1.98×`). | **`1.86×&ndash;1.88×`** 1080p speed; **`−34.1 GiB`** OpenVDN peak CUDA; **`25.0 s`** zero-swap long-take |

---

## Single-GPU Scaling: Desktop GB10 to Datacenter Blackwell Ultra

<p align="center">
  <img src="assets/images/datacenter_scaling_visual.png" alt="Calibrated Single-GPU Scaling from Dell Pro Max GB10 to NVIDIA B300 Ultra" width="100%" />
</p>

Calibrating a 4-component hardware roofline model across six measured single-node Dell Pro Max GB10 workloads (`−6.8%` to `+1.2%` validation error; full derivation in Paper 4 Section 7) projects single-GPU `iie-h3-c` throughput across NVIDIA's datacenter lineup.

- **Clip durations:** `640p` and `720p` render **`107f @ 24 fps = 4.46 s`** clips; `1080p` renders **`90f @ 24 fps = 3.75 s`** clips.
- **Real-time ratio:** `× RT = clip_duration / render_time` (**`≥ 1.0× RT`** denotes real-time or faster generation).

| Single-GPU Architecture | 640p Preview<br><sub>`4.46 s` clip &middot; 12 NFE</sub> | 640p Cinema<br><sub>`4.46 s` clip &middot; 23 NFE</sub> | 720p Preview<br><sub>`4.46 s` clip &middot; 12 NFE</sub> | 720p Cinema<br><sub>`4.46 s` clip &middot; 23 NFE</sub> | 1080p Preview<br><sub>`3.75 s` clip &middot; 12 NFE</sub> | 1080p Cinema<br><sub>`3.75 s` clip &middot; 23 NFE</sub> | Speedup vs. GB10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dell Pro Max GB10 `sm_121` [Measured]**<br><sub>`100 W` &middot; `128 GB` UMA &middot; `96.8 / 227.6 TF` &middot; `226 GB/s`</sub> | `41.0 s`<br>(`0.11× RT`) | `78.0 s*`<br>(`0.057× RT`) | `242.1 s`<br>(`0.018× RT`) | `473.6 s`<br>(`0.0094× RT`) | `618.0 s`<br>(`0.0061× RT`) | `1,270.2 s`<br>(`0.0030× RT`) | **`1.0×`** |
| **A100 SXM4 80 GB [Proj., BF16]**<br><sub>`400 W` &middot; `312 TF` BF16 &middot; `2.04 TB/s`</sub> | `20.0 s`<br>(`0.22× RT`) | `38.3 s`<br>(`0.12× RT`) | `109.1 s`<br>(`0.041× RT`) | `223.3 s`<br>(`0.020× RT`) | `262.8 s`<br>(`0.014× RT`) | `565.7 s`<br>(`0.0066× RT`) | `2.2×` |
| **H100 SXM5 80 GB [Proj.]**<br><sub>`700 W` &middot; `989 / 1,979 TF` &middot; `3.35 TB/s`</sub> | `5.0 s`<br>(`0.89× RT`) | `9.5 s`<br>(`0.47× RT`) | `26.8 s`<br>(`0.17× RT`) | `55.2 s`<br>(`0.081× RT`) | `65.9 s`<br>(`0.057× RT`) | `143.3 s`<br>(`0.026× RT`) | `8.9×` |
| **H200 SXM5 141 GB [Proj.]**<br><sub>`700 W` &middot; `989 / 1,979 TF` &middot; `4.80 TB/s`</sub> | `4.8 s`<br>(`0.93× RT`) | `9.3 s`<br>(`0.48× RT`) | `26.3 s`<br>(`0.17× RT`) | `54.3 s`<br>(`0.082× RT`) | `65.0 s`<br>(`0.058× RT`) | `141.7 s`<br>(`0.026× RT`) | `9.0×` |
| **B200 SXM 192 GB [Proj.]**<br><sub>`1,000 W` &middot; `2,250 / 4,500 TF` &middot; `8.0 TB/s`</sub> | **`2.3 s`**<br>(**`1.94× RT`**) | **`4.5 s`**<br>(**`0.99× RT`**) | `11.9 s`<br>(`0.37× RT`) | `24.5 s`<br>(`0.18× RT`) | `29.0 s`<br>(`0.13× RT`) | **`63.2 s`**<br>(`0.059× RT`) | **`20.1×`** |
| **B300 Ultra 288 GB [Proj.]**<br><sub>`1,400 W` &middot; `2,250 / 4,500 TF + 2× SFU` &middot; `8.0 TB/s`</sub> | **`2.2 s`**<br>(**`2.03× RT`**) | **`4.2 s`**<br>(**`1.06× RT`**) | **`10.2 s`**<br>(`0.44× RT`) | **`20.8 s`**<br>(`0.21× RT`) | **`23.9 s`**<br>(`0.16× RT`) | **`51.2 s`**<br>(`0.073× RT`) | **`24.8×`** |

<sub><em>*GB10 640p Cinema (<code>78.0 s</code>) scales from measured 640p Preview step latency; all other GB10 entries are directly measured on hardware. Datacenter rows (A100&ndash;B300 Ultra) are calibrated roofline projections (&plusmn;10% SXM TDP band) assuming official dense (non-2:4-sparse) FP8/BF16 Tensor Cores (80% GEMM, 82% BW; A100 BF16 FoldedAdaLN). Because <code>iie-h3-c</code> is &gt;94% compute-bound, H200's +43% HBM3e bandwidth over H100 yields ~1&ndash;3% speed gain while providing 141 GB capacity for 25&ndash;30 s OpenVDN takes. B300 Ultra additionally carries <strong>15 PFLOPS</strong> dense NVFP4 compute headroom not yet exploited in this BF16/FP8 budget.</em></sub>

---

## Dell Pro Max GB10 Research Series

All algorithms, hardware roofline measurements, ablation studies, and visual/spectral verifications are documented in four companion technical papers included in [`research-paper/`](./research-paper/):

| Paper | Title | Pages | Core Verified Contributions | Downloads |
| :---: | :--- | :---: | :--- | :---: |
| **Paper 1** | *Beyond Weight Diffing: Cross-Architecture Hyper-Connection Trajectory Stitching and Asymmetric Subtext Distillation for Frozen Audio-Video Diffusion Transformers on Dell Pro Max GB10* | 13 pp | Proves seven structural walls against cross-architecture weight diffing; introduces `HyperBridge-AV` (`16.1×` Block-0 error reduction, `0.9938` video cosine), `HyperBridge-AV-Subtext` (`+4.78 pp` video / `+13.79 pp` audio over legacy `Qwen3-VL-32B`), and `iie-gb10` (`26.91 tok/s`, `18.46&ndash;19.41 GiB` UMA, `0 MB` RAM 20B NVMe Engram). | [PDF](./research-paper/paper1_hyperbridge_av/paper1-v1.pdf) &middot; [HTML](./research-paper/paper1_hyperbridge_av/paper1-v1.html) |
| **Paper 2** | *Full-HD 33B Joint Audio-Video Diffusion on a Single Dell Pro Max GB10: Exact Rank-24 AdaLN Folding, `sm_121` CuTe Sparse Attention, Post-SwiGLU Precision Preservation, and Bare-Metal CUDA Roofline Analysis* | 11 pp | Derives exact Rank-24 AdaLN folding (`26.01 GB → 232 MB`, `rel_RMS = 1.40e-4`), diagnoses post-SwiGLU FP8 saturation on `mlp.fc2`, deploys CuTe `sm_120` sparse attention (`4.04×` over dense SDPA), windowed `Sol-H3-VAE` (`4.26×`), and `GeoShrink + PoSTCache`. | [PDF](./research-paper/paper2_gb10_1080p_systems/paper2-v1.pdf) &middot; [HTML](./research-paper/paper2_gb10_1080p_systems/paper2-v1.html) |
| **Paper 3** | *Surgical Audio-Visual Control for 33B Diffusion Transformers on Dell Pro Max GB10: Mechanistic Zero-Music Subspace Abliteration, Exact Cross-Framework LoRA Weight Surgery, and Scene-Linear Cinematic Finishing* | 13 pp | Introduces zero-retraining rank-8 orthogonal music abliteration (`0.0000` non-speech leakage, `0 ms` overhead), bit-exact cross-framework LoRA merging across SwiGLU half-swaps and folded AdaLN, clean-room scene-linear filmic grading, and `-58 dBFS` stereo room-air synthesis. | [PDF](./research-paper/paper3_surgical_av_control/paper3-v1.pdf) &middot; [HTML](./research-paper/paper3_surgical_av_control/paper3-v1.html) |
| **Paper 4** | *`iie-h3-c`: Bare-Metal C++/CUDA Inference and Native Hybrid-Attention Kernels for 33B Joint Audio-Video Diffusion on Unified-Memory Blackwell (`sm_121`)* | 14 pp | Details `libiie_h3_c.so` and `libiie_h3_openvdn.so`, the CUTLASS `Sm120 → Sm89` FP8 pivot (`223.4 TFLOPS`), 1-warp zero-sync fusion, 6-thread `O_DIRECT` preset hot-swapping (`4.69 s`), online-LSE `WindowSDPA` (`25.0 s` zero-swap long takes), and calibrated A100&ndash;B300 Ultra scaling (`24.8×`). | [PDF](./research-paper/paper4_iie_h3_c_native_cuda/paper4-v1.pdf) &middot; [HTML](./research-paper/paper4_iie_h3_c_native_cuda/paper4-v1.html) |

---

## Quick Start

### Prerequisites

- **Hardware:** NVIDIA Grace Blackwell GB10 (`sm_121`, 128 GB unified memory) or compatible Blackwell/Hopper GPU (adjust `-arch` in `iie-gb10/Makefile` and `iie-h3-c/Makefile` as needed).
- **Toolchain:** CUDA Toolkit `13.0+`, cuDNN `9.20+`, CUTLASS & CuTe DSL headers (e.g., via Python environment), GCC/G++ (`C11` / `C++17`), and Python `3.10+`.
- **Upstream Weights (User-Acquired):** Locally acquired snapshots of `Qwen4-35B-A3B-FP8` and `MiniMax-H3` (plus optional `Sol-H3-VAE`, `OpenVDN`, and LoRA checkpoints) obtained independently from their official publishers under upstream terms.

### 1. Install Python Dependencies & Build Both Native CUDA Engines

```bash
# Install Python dependencies
pip install -r requirements.txt

# Build bare-metal Qwen4-35B-A3B LLM engine (libiie_gb10.so, iie-gb10, iie-gb10-server)
make -C iie-gb10

# Export AOT CuTe sm_120 sparse-attention object files (required for libiie_h3_c.so link)
python3 iie-h3-c/aot/export_sol_attn_sm120.py

# Build bare-metal 33B DiT engine (libiie_h3_c.so) & native CUDA OpenVDN (libiie_h3_openvdn.so)
make -C iie-h3-c
```

### 2. Pack Locally Acquired Upstream Weights into `.iie` Binaries

```bash
# Pack Qwen4-35B-A3B weights, 20B Native-FP8 Engram table (0 MB RAM), and tokenizer
python3 iie-gb10/tools/pack_iie_gb10.py /path/to/Qwen4-35B-A3B-FP8 ./models/iie-gb10/qwen4-35b-a3b.iie
python3 iie-gb10/tools/pack_iie_engram.py /path/to/Qwen4-35B-A3B-FP8 ./models/iie-gb10/qwen4-35b-a3b.iie_engram
python3 iie-gb10/tools/build_iie_tokenizer.py /path/to/Qwen4-35B-A3B-FP8 ./models/iie-gb10/qwen4-35b-a3b.iie_tok

# Pack MiniMax-H3 33B DiT preset into a single O_DIRECT-aligned .iie binary (24.52 GiB)
python3 iie-h3-c/tools/iie_h3_pack.py \
  --model-dir /path/to/MiniMax-H3 \
  --subfolder transformer \
  --output ./models/iie-h3/h3_final_cinema_duo055.iie \
  --adaln-rank 24 \
  --boundary-bf16 2
```

<sub><em>Optional: pass repeatable <code>--lora /path/to/adapter.safetensors:0.55</code> and <code>--e1-basis /path/to/e1_pure_music_basis.safetensors</code> (reproducible locally via <code>opt_h3_gb10/exp_e1_audio_music_abliteration.py</code>) to bake cinema LoRAs and <code>0 ms</code> zero-music abliteration directly into the packed preset.</em></sub>

### 3. Launch the Co-Resident Stack (`:8080` + `:8092`)

```bash
# Terminal 1: Launch co-resident bare-metal Qwen4-35B-A3B server (:8080)
./iie-gb10/build/iie-gb10-server \
  --host 127.0.0.1 \
  --port 8080 \
  --model ./models/iie-gb10/qwen4-35b-a3b.iie \
  --engram ./models/iie-gb10/qwen4-35b-a3b.iie_engram \
  --tokenizer ./models/iie-gb10/qwen4-35b-a3b.iie_tok \
  --ctx 32768 \
  --io-threads 16

# Terminal 2: Launch HyperBridge-AV + Native C++/CUDA DiT & OpenVDN server (:8092)
python3 server/hyperbridge_h3_server.py \
  --host 127.0.0.1 \
  --port 8092 \
  --iie-url http://127.0.0.1:8080 \
  --model-dir /path/to/MiniMax-H3 \
  --qwen4-model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --dit-backend native_c \
  --iie-final-cinema ./models/iie-h3/h3_final_cinema_duo055.iie \
  --iie-max-seq-len 60000 \
  --openvdn-native-cuda
```

### 4. Verify Live Co-Resident Health

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8092/health

# Run end-to-end co-resident acceptance test (FL2VA + Ref2VA + concurrent :8080 chat)
python3 server/smoke_test_client.py
```

---

## Repository Structure

| Component | Description | Path |
| :--- | :--- | :--- |
| **Bare-Metal 33B DiT & OpenVDN Engine** | C++/CUDA `sm_121` engines (`libiie_h3_c.so`, `libiie_h3_openvdn.so`), CUTLASS `Sm89` `FC1+SwiGLU`, online-LSE `WindowSDPA`, `O_DIRECT` packer, roofline microbenchmarks | [`iie-h3-c/`](./iie-h3-c/) |
| **Bare-Metal Qwen4-35B-A3B Engine** | C/CUDA `sm_121` LLM runtime (`libiie_gb10.so`, `iie-gb10-server`), 0-RAM NVMe Engram streamer, QuaRot-RHT INT4 packer, OpenAI-compatible `:8080` API | [`iie-gb10/`](./iie-gb10/) |
| **Co-Resident Serving Stack** | HTTP video/audio serving daemon (`hyperbridge_h3_server.py`), systemd unit templates, and live co-residency smoke test client | [`server/`](./server/) |
| **Systems & Surgical AV Control Suite** | Rank-24 FoldedAdaLN, zero-music subspace abliteration, cross-framework LoRA merging, clean-room scene-linear filmic grading, stereo room-air finishing | [`opt_h3_gb10/`](./opt_h3_gb10/) |
| **HyperBridge-AV Training & Eval** | Prompt corpus generation, teacher/student feature extraction, geometry probes, multimodal bridge training, and subtext distillation scripts | [`experiments/`](./experiments/) |
| **Research Series (Papers 1&ndash;4)** | Publication PDFs, HTML editions, and vector/comparison figure builders for all four Dell Pro Max GB10 papers | [`research-paper/`](./research-paper/) |
| **Architecture Docs & Datasets** | Design blueprints, feasibility analyses, evaluation prompt JSONLs, and verified benchmark reports | [`docs/`](./docs/) &middot; [`data/`](./data/) &middot; [`results/`](./results/) |

<details>
<summary>Directory tree</summary>

```text
iternal-inference-engine-minimax-h3/
├── iie-h3-c/                         Bare-metal C++/CUDA sm_121 33B DiT & OpenVDN engines
│   ├── Makefile                      Builds libiie_h3_c.so, libiie_h3_openvdn.so & tools
│   ├── include/                      Public C ABI (iie_h3_api.h) & .iie format headers
│   ├── src/                          O_DIRECT loader, CUTLASS Sm89 FC1+SwiGLU, CUDA Graphs, cuDNN 9 SDPA
│   ├── openvdn/                      Native CUDA OpenVDN kernels & zero-copy online-LSE WindowSDPA
│   ├── aot/                          CuTe sm_120 AOT sparse-attention exporter
│   ├── python/                       ctypes Python bindings for dense DiT and OpenVDN engines
│   ├── tools/                        iie_h3_pack.py, gb10_ceilings.cu & parity verification tools
│   ├── PLAN.md & THEORY.md           Hardware roofline derivations & kernel optimization plans
│   └── REPORT.md                     Verified single-node benchmark report
├── iie-gb10/                         Bare-metal C/CUDA sm_121 Qwen4-35B-A3B + NVMe Engram engine
│   ├── Makefile                      Builds libiie_gb10.so, iie-gb10 & iie-gb10-server
│   ├── include/                      C ABI & binary container specification
│   ├── src/                          CUDA kernels, 16-thread NVMe Engram reader, :8080 HTTP server
│   ├── tools/                        pack_iie_gb10.py, pack_iie_engram.py, build_iie_tokenizer.py
│   └── systemd/                      iie-gb10.service unit template
├── server/                           Co-resident :8092 serving daemon
│   ├── hyperbridge_h3_server.py      Unified FL2VA / Ref2VA / T2VA / OpenVDN HTTP server
│   ├── hyperbridge-h3.service        systemd unit template
│   └── smoke_test_client.py          Live co-resident acceptance client
├── opt_h3_gb10/                      FoldedAdaLN, LoRA weight surgery, music abliteration & finishing
│   ├── exp_e1_audio_music_abliteration.py
│   ├── exp_e2_filmic_weight_surgery.py
│   ├── arri_filmic_grade.py          Clean-room scene-linear filmic tone mapping & halation
│   └── audio_post.py                 Organic -58 dBFS room-tone & mastering post-processor
├── experiments/                      HyperBridge-AV extraction, geometry probes & training scripts
├── research-paper/                   Dell Pro Max GB10 Research Series (Papers 1–4 PDF + HTML)
│   ├── paper1_hyperbridge_av/        paper1-v1.pdf (13 pp)
│   ├── paper2_gb10_1080p_systems/    paper2-v1.pdf (11 pp)
│   ├── paper3_surgical_av_control/   paper3-v1.pdf (13 pp)
│   └── paper4_iie_h3_c_native_cuda/  paper4-v1.pdf (14 pp)
├── assets/
│   ├── images/                       Architecture, kernel & scaling graphics
│   └── comparisons/                  Real 1080p, 720p & long-take side-by-side comparison plates
├── docs/                             Architecture specifications & engineering roadmap
├── data/                             Prompt corpora & evaluation JSONLs (zero media/weights)
├── results/                          JSON benchmark & parity reports
├── scripts/                          Prompt generation & validation utilities
├── ROADMAP.md                        Completed milestones & future kernel tracks
├── THIRD_PARTY_NOTICES.md            Zero-weights policy, upstream notices & trademark disclaimer
├── ENTERPRISE.md                     Commercial & enterprise licensing overview
├── CONTRIBUTING.md                   Contribution & CLA guidelines
├── SECURITY.md                       Vulnerability disclosure & operational security guidance
├── requirements.txt                  Python runtime dependencies
└── LICENSE                           Iternal Community & Academic License Agreement
```

</details>

---

## Zero-Weights & Upstream Model Licensing Notice

**Zero third-party model weights, checkpoints, LoRA adapters, ONNX models, or derived parameter/subspace tensors are distributed in this repository.** Specifically, Iternal Technologies, Inc. does not bundle, host, mirror, or redistribute `MiniMax-H3`, `Qwen3-VL-32B`, `Qwen4-35B-A3B`, `Sol-H3-VAE`, `OpenVDN`, community LoRAs, YuNet ONNX weights, or packed `.iie` binary artifacts.

All engines, packers, and scripts operate strictly on weights independently obtained by the user from their respective upstream publishers. **Users are solely responsible for reviewing and complying with all upstream model licenses, acceptable-use policies, export-control rules, and territorial or commercial restrictions imposed by upstream model licensors.**

`opt_h3_gb10/arri_filmic_grade.py` is an independent, clean-room mathematical implementation of scene-linear filmic tone mapping, highlight roll-off, chromatic halation, and fine 35mm-style grain finishing. "ARRI," "ALEXA," and "REVEAL" are registered trademarks of Arnold & Richter Cine Technik GmbH & Co. Betriebs KG; Iternal Technologies, Inc. is not affiliated with, sponsored by, or endorsed by ARRI, and no proprietary ARRI LUTs, matrices, or SDKs are included.

Full upstream attributions and notices are documented in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

---

## Licensing and Commercial Use

This repository is licensed under the **[Iternal Community & Academic License Agreement](./LICENSE)**.

| Use Case | Permitted Under `./LICENSE` | Commercial License Required |
| :--- | :---: | :---: |
| **Individual personal evaluation & hobbyist experimentation** | Free | No |
| **Non-commercial academic & university research** | Free | No |
| **Any company, startup, corporation, partnership, government commercial contractor, or for-profit business entity (regardless of revenue size)** | **No** | **Yes** &mdash; see [ENTERPRISE.md](./ENTERPRISE.md) |

Commercial licenses cover production deployment rights for `iie-h3-c`, `iie-gb10`, `libiie_h3_openvdn.so`, and `HyperBridge-AV`, custom Blackwell (`sm_121` / `sm_100`) and Hopper (`sm_90`) kernel engineering, custom cross-model conditioning bridges, air-gapped studio builds, and SLA-backed enterprise support.

<p align="center">
  <a href="mailto:launch@iternal.ai?subject=Iternal%20Inference%20Engine%20MiniMax%20H3%20Commercial%20Licensing"><img src="https://img.shields.io/badge/Commercial_Licensing-launch%40iternal.ai-1B355C?style=for-the-badge" alt="Commercial Licensing: launch@iternal.ai" /></a>
  &nbsp;
  <a href="https://iternal.ai"><img src="https://img.shields.io/badge/Iternal_Technologies-iternal.ai-007EC7?style=for-the-badge" alt="Iternal Technologies Website" /></a>
</p>

- **Contributing:** Pull requests from individuals and academic contributors are governed by the Contribution License in Section 2.4 of [`./LICENSE`](./LICENSE). See [CONTRIBUTING.md](./CONTRIBUTING.md).
- **Security:** Report security vulnerabilities privately to [launch@iternal.ai](mailto:launch@iternal.ai?subject=%5BSECURITY%5D%20Iternal%20Inference%20Engine%20MiniMax%20H3%20Vulnerability%20Report). See [SECURITY.md](./SECURITY.md).
- **Roadmap:** Completed engineering milestones and next optimization tracks are maintained in [ROADMAP.md](./ROADMAP.md).

---

## Acknowledgments and Citation

This research and bare-metal systems engineering release was produced by **[Iternal Technologies, Inc.](https://iternal.ai)** on Dell Pro Max GB10 hardware. We thank:

- **[Iternal Technologies, Inc.](https://iternal.ai)** for funding, architecture leadership, and releasing the bare-metal CUDA engines, conditioning stack, and four-paper research series to the individual and academic research community.
- **[Dell Technologies](https://dell.com)** for providing a developer unit of the **Dell Pro Max GB10** unified-memory Grace Blackwell workstation platform that enabled single-node 33B + 35B co-resident verification at 100 W deskside power.
- **Sybil Solutions** for the open-source `inference-optimisation-skill` (MIT License) roofline ceiling measurement and disciplined optimization ledger methodology referenced across our kernel engineering studies (`iie-h3-c/PLAN.md` and `iie-h3-c/THEORY.md`).

**About Iternal:** Iternal Technologies is a leading global provider in SI (AI) strategy, implementation, education, inference optimization, and software technologies. Iternal provides specialized expertise that gives you power over your superintelligence transformation, on your terms. It takes organizations from C-suite-ready SI strategy to secure enterprise deployment with consulting, executive training, and software.

<details>
<summary>BibTeX Citations (Dell Pro Max GB10 Research Series, Papers 1&ndash;4)</summary>

```bibtex
@techreport{hanby2026hyperbridge_av,
  title       = {Beyond Weight Diffing: Cross-Architecture Hyper-Connection Trajectory Stitching and Asymmetric Subtext Distillation for Frozen Audio-Video Diffusion Transformers on Dell Pro Max GB10},
  author      = {Hanby IV, John Byron},
  institution = {Iternal Technologies, Inc.},
  series      = {Dell Pro Max GB10 Research Series, Paper 1 of 4},
  month       = dec,
  year        = {2026},
  url         = {https://github.com/iternal-technologies-community/iternal-inference-engine-minimax-h3}
}

@techreport{hanby2026gb10_1080p_systems,
  title       = {Full-HD 33B Joint Audio-Video Diffusion on a Single Dell Pro Max GB10: Exact Rank-24 AdaLN Folding, sm\_121 CuTe Sparse Attention, Post-SwiGLU Precision Preservation, and Bare-Metal CUDA Roofline Analysis},
  author      = {Hanby IV, John Byron},
  institution = {Iternal Technologies, Inc.},
  series      = {Dell Pro Max GB10 Research Series, Paper 2 of 4},
  month       = dec,
  year        = {2026},
  url         = {https://github.com/iternal-technologies-community/iternal-inference-engine-minimax-h3}
}

@techreport{hanby2026surgical_av_control,
  title       = {Surgical Audio-Visual Control for 33B Diffusion Transformers on Dell Pro Max GB10: Mechanistic Zero-Music Subspace Abliteration, Exact Cross-Framework LoRA Weight Surgery, and Scene-Linear Cinematic Finishing},
  author      = {Hanby IV, John Byron},
  institution = {Iternal Technologies, Inc.},
  series      = {Dell Pro Max GB10 Research Series, Paper 3 of 4},
  month       = dec,
  year        = {2026},
  url         = {https://github.com/iternal-technologies-community/iternal-inference-engine-minimax-h3}
}

@techreport{hanby2026iie_h3_c_native_cuda,
  title       = {iie-h3-c: Bare-Metal C++/CUDA Inference and Native Hybrid-Attention Kernels for 33B Joint Audio-Video Diffusion on Unified-Memory Blackwell (sm\_121)},
  author      = {Hanby IV, John Byron},
  institution = {Iternal Technologies, Inc.},
  series      = {Dell Pro Max GB10 Research Series, Paper 4 of 4},
  month       = dec,
  year        = {2026},
  url         = {https://github.com/iternal-technologies-community/iternal-inference-engine-minimax-h3}
}
```

</details>

<p align="center">
  <sub>Copyright &copy; 2026 <a href="https://iternal.ai">Iternal Technologies, Inc.</a> &middot; <em>Iternal Inference Engine</em> and <em>HyperBridge-AV</em> are trademarks of Iternal Technologies, Inc.</sub>
</p>
