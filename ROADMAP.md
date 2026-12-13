# Iternal Inference Engine: MiniMax H3 — Engineering Roadmap (`ROADMAP.md`)

**Updated:** December 13, 2026  
**Status:** Production-verified across all four subsystems (`HyperBridge-AV`, `iie-gb10`, `iie-h3-c` Bare-Metal C++/CUDA `sm_121` DiT & Native CUDA OpenVDN, and the four-paper *Dell Pro Max GB10 Research Series* in `research-paper/`).

---

## Completed Milestones

### 1. Cross-Model Conditioning & Bare-Metal VLM Serving (`HyperBridge-AV` & `iie-gb10`)
- **`HyperBridge-AV-Faithful`** (`255.9M`, 4-stream hyper-connection bridge + 27L ViT + DeepStack `[8, 16, 24]`, 100% frozen native `TokenRefiner` with `0.00000` drift) verified on full-precision 50-step Base `MiniMax-H3` FL2VA (`1280×704`, 5 s, `vCos = 0.9938`, `aCos = 0.8402`) and Ref2VA (`<Picture 1>` + `<Audio 1>` stereo WAVs, 6-clip mean `vCos = 0.8758`, `aCos = 0.7145`).
- **`HyperBridge-AV-Subtext`** (`K=64` dedicated checkpoint) verified exceeding the legacy `Qwen3-VL-32B` teacher ceiling on unseen terse implicit-physics prompts (`+4.78 pp` video, `+13.79 pp` audio).
- **`iie-gb10` (`:8080`)**: Bare-metal C/CUDA 13.0 `Qwen4-35B-A3B` + 0-RAM NVMe 20B PLE/Engram streaming engine (`16.5–19.4 GiB` unified RAM, `26.91 tok/s` = `3.24×` faster than `96 GiB` vLLM).

### 2. Full-HD 1080p Systems Stack on Single-Node Unified-Memory Blackwell (`sm_121`)
- **Exact Rank-24 Folded AdaLN (`26.01 GB → 232 MB`, `rel_RMS = 1.40e-4`) + Post-SwiGLU Precision Preservation (FP8 linear + persistent BF16 `mlp.fc2` & boundary blocks):** Reduces DiT CUDA footprint to `24.64 GiB` (`37.65 GiB` total server VRAM) and cold load from `402 s` to `49.5 s` (`8.1×`).
- **Native CuTe `sm_120` Sparse Attention on GB10 `sm_121` (`sol-attn`):** Cuts 1080p (`S = 50,688`) attention latency from `640.1 ms/layer` (Dense SDPA) to `158.5 ms/layer` (`4.04×` vs. SDPA, `1.69×` vs. Triton, `cos = 0.999968`).
- **Adaptive Trajectory Caching (`GeoShrink + PoSTCache`, 23–24 NFE) + Windowed `Sol-H3-VAE` Decoder (`106.7 s → 25.07 s` at 1080p, `4.26×` faster, `40.02 dB` PSNR).**

### 3. Surgical Audio-Visual Control & Cinematic Finishing
- **Mechanistic Zero-Music Subspace Abliteration (`0.0000` Non-Speech Music Leakage):** Orthogonal rank-8 audio-stream projection abliteration (`k=8, α=1.0`) baked directly into `audio_proj_out.weight` (`0 ms` runtime overhead), paired with H3-native `non_diegetic_music: N/A` prompt grammar and organic `-58 dBFS` room-tone finishing (`opt_h3_gb10/audio_post.py`).
- **Bit-Exact Cross-Framework LoRA Merging (`0` Unmatched Tensors):** Resolves SwiGLU `mlp.fc1` `[gate, value]` half-swap, `token_refiner` routing, exact Rank-24 FoldedAdaLN merge, and zero-RAM unmerge—enabling cinematic dual-LoRA merging (`0.55 + 0.55`), `12-NFE` preview presets, and clean-room scene-linear filmic grading (`opt_h3_gb10/arri_filmic_grade.py`).
- **Single-Shot Multi-Cut Long Takes (`14 s–30 s`):** Verified 3-reference continuous video-audio rendering with OpenVDN and zero-shot music abliteration.

### 4. Bare-Metal C++/CUDA `sm_121` Engine (`iie-h3-c/`) & Native CUDA OpenVDN
- **`libiie_h3_c.so` (Dense 33B DiT Engine):**
  - Single-file O_DIRECT `.iie` weight packing (`24.51 GiB` per preset, `679/679` verified tensors, `4.69 s–5.65 s` NVMe hot swap between presets).
  - Custom `sm_121` kernels: fused `RMSNorm + AdaLN + Dynamic FP8 Quantize`, fused `QKV QK-Norm + 3D RoPE + Sol-Attn` AOT CuTe `sm_120` dispatch, CUTLASS 3.x fused `FC1 + SwiGLU` epilogue, cuBLASLt FP8/BF16 GEMMs, and CUDA Graph replay.
  - **Verified Single-Node Dell Pro Max GB10 Benchmarks vs. PyTorch:**
    - **1080p Cinema (`1920×1088`, 23 NFE, `3.75 s` clip):** `1,257.9 s–1,270.2 s` (`~21.0 min`) vs. `2,271.0 s–2,370.1 s` (`~38–39.5 min`) PyTorch FP8 (`1.79×–1.88×` faster; `1.20×` faster & `−7.35 GiB` vs. PyTorch BF16, `34.6–41+ dB` parity).
    - **1080p Preview (`1920×1088`, 12 NFE):** `618.0 s` (`10.30 min`) vs. `702.5 s` (`1.14×` faster).
    - **720p Cinema (`1280×704`, 23 NFE):** `473.6 s` (`7.89 min`) vs. `571.2 s` (`1.21×` faster, `41.76 dB` PSNR, `0.9844` SSIM).
    - **720p Preview (`1280×704`, 12 NFE):** `242.1 s` (`4.03 min`) vs. `291.2 s` (`1.20×` faster, `39.02 dB` PSNR).
- **`libiie_h3_openvdn.so` (Native CUDA OpenVDN Long-Take Engine):**
  - Zero-Python online-LSE sliding-window cuDNN 9 SDPA + Rank-24 FoldedAdaLN + native `FC1 + SwiGLU` for `14 s–25 s` continuous audio-video rendering.
  - **`14.38 s` (345 frames, 8 NFE):** `734.8 s` (`12.25 min`) vs. `867.3 s` stock PyTorch (`1.18×` faster) while slashing peak unified memory from `63.55 GiB → 37.32 GiB` (`−26.2 GiB` resident / `−34.1 GiB` peak CUDA, audio cosine `0.9925`).
  - **`25.0 s` (600 frames, 8 NFE):** `1,393.5 s` (`23.22 min`) in `40.66 GiB` loaded RAM with zero host eviction alongside live `:8080` `iie-gb10`.

### 5. Dell Pro Max GB10 Research Series (`research-paper/`)
1. **Paper 1 (`research-paper/paper1_hyperbridge_av/paper1-v1.pdf`):** *Beyond Weight Diffing: Cross-Architecture Hyper-Connection Trajectory Stitching and Asymmetric Subtext Distillation for Frozen Audio-Video Diffusion Transformers on Dell Pro Max GB10* (13 pp).
2. **Paper 2 (`research-paper/paper2_gb10_1080p_systems/paper2-v1.pdf`):** *Full-HD 33B Joint Audio-Video Diffusion on a Single Dell Pro Max GB10: Exact Rank-24 AdaLN Folding, sm_121 CuTe Sparse Attention, Post-SwiGLU Precision Preservation, and Bare-Metal CUDA Roofline Analysis* (11 pp).
3. **Paper 3 (`research-paper/paper3_surgical_av_control/paper3-v1.pdf`):** *Surgical Audio-Visual Control for 33B Diffusion Transformers on Dell Pro Max GB10: Mechanistic Zero-Music Subspace Abliteration, Exact Cross-Framework LoRA Weight Surgery, and Scene-Linear Cinematic Finishing* (13 pp).
4. **Paper 4 (`research-paper/paper4_iie_h3_c_native_cuda/paper4-v1.pdf`):** *`iie-h3-c`: Bare-Metal C++/CUDA Inference and Native Hybrid-Attention Kernels for 33B Joint Audio-Video Diffusion on Unified-Memory Blackwell (`sm_121`)* (14 pp, including calibrated A100–B300 Ultra scaling).

---

## Future Engineering Tracks

### Track A — `iie-gb10` `:8080` Decode Hill-Climb (`26.91 → 38–42 tok/s`)
- Measured GB10 memory copy bandwidth (`228.0 GB/s`) with `5.18 GB/token` active read places the lossless decode ceiling at `44.0 tok/s` (`61.1%` achieved today).
- Next zero-loss levers: single-token CUDA Graph decode across all 40 layers, FP8/INT8 `lm_head` (`1.04 GB → 0.52 GB`), and prefix KV/GDN state caching for multi-turn sessions.

### Track B — Native FP8 / NVFP4 Blackwell Attention & Single-Binary Serving (`iie-h3-c`)
- Evaluate sink-safe `sm_121` FP8 FlashAttention and dense NVFP4 weight layouts for 2K/4K budgets and B200/B300 Ultra deployments (`15 PF` NVFP4 headroom).
- Port remaining PyTorch VAE decode and audio post stages to native CUDA C++ for an optional 100% Python-free single-binary server.

### Track C — Distant-Face & Cinema-Grade Spatial Restoration
- Address the frozen `16×` spatial VAE / `(1, 2, 2)` DiT patchify ceiling (`32×32 px/token`) on small distant faces via real-footage face-crop LPIPS LoRA fine-tuning or temporally coherent post-VAE restoration.
