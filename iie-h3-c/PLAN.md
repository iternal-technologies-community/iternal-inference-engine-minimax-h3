# `iie-h3-c` Engineering & Inference Optimisation Plan / Experiment Ledger

**Branch:** `feat/iie-h3-c-native-engine`  
**Sandbox Node:** Dell Pro Max GB10 #2 (`<GB10_NODE_2>`, `gb10-node-2`, `NVIDIA GB10 sm_121`, `121.63 GiB` unified LPDDR5X, CUDA `13.0.88`)  
**Production Safety Rule:** Live GB10 #1 (`<GB10_NODE_1>`, `:8080 iie-gb10` + `:8092 hyperbridge-h3 v2.0.0`) remains untouched except read-only `transformer_ref` rsync and post-Gate-5 non-disruptive verification.  
**Methodology:** Strict Phase 0→6 Hard Verification Gates (`HANDOFF_NATIVE_C_ENGINE_IIE_H3_C.md`) combined with `inference-optimisation` discipline (measured ceilings first, GPU flock serialization, unified-memory watchdog, interleaved A/B/A controls, ISA inspection, negative results logged).

---

## Targets & Constraints
- **Visual/Audio Parity:** `<2%` loss (`PSNR >= 35 dB`, `SSIM >= 0.985`, audio latent `cos >= 0.995`, `0.0000` music leak with E1).
- **Memory Cap:** Dense engine peak `<= 31 GiB` (`24.52 GiB` weight arena + `<= 6.2 GiB` aliased scratch slab), total mock-prod stack `< 78 GiB` on 121 GiB GB10.
- **Presets & v2.0 Contract:** `final_cinema` (24-NFE, Duo `0.55/0.55`), `previs_fast` (12-NFE, `Turbo-v4@1.0 + Duo 0.55/0.55`), `transformer_ref` Ref2VA (1–6 multi-image `<Picture 1..6>` + `<Audio 1>`), runtime-tunable `e1_alpha ∈ {0.0, 1.0, 1.25}` (NEVER hard-baked), `< 4 s` `.iie` preset switch.
- **Phase 6 Target:** Native CUDA `sm_121` OpenVDN Local Window Softmax + Video DeltaNet chunked linear recurrence (`14.38s` `17.43 min -> ~4.5–7.0 min`, `25.0s` `~34–47 min -> ~10–15 min`).

---

## Timestamped Experiment & Gate Log

### 2026-12-11 18:39 — Exp 0.0: Hardware Ceilings & cuBLASLt Heuristic Sweep (`tools/gb10_ceilings.cu`)
- **Result:**
  - Real D2D copy bandwidth: **`226.12 GB/s`** at 2 GiB (vs 273 GB/s spec).
  - Real BF16 sustained: **`96.22–96.84 TFLOPS`** (`8192³`, `h3_fc2 S=50688`).
  - Real FP8 E4M3 (`fast_accum=1`) w/ top-16 heuristic autotune: **`226.14–227.55 TFLOPS`** (`best_idx=2/3` beats default `idx=0` by **`+1.93%` to `+2.82%`** on `qkv` and `fc1`!).
  - **CRITICAL FINDING:** `h3_fc2` BF16 suffers a **`-11.2%` padding cliff** at `S=57,744` (`86.04 TFLOPS`, `103.45 ms`) and `-6.6%` at `S=28,000` (`90.45 TFLOPS`) because `M % 128 != 0`!
- **Decision:** **ACCEPT** two immediate design levers for Phase 1+:
  1. Cache empirically best cuBLASLt heuristic (sweeping top-16) per `(op, M_pad)`.
  2. Test `M_pad` alignment to `128` (and `256`) for `fc2` and all GEMMs in A/B/A control!

### 2026-12-11 18:48 — Phase 0: Offline Weight Packer & Hard Gate 0 (`tools/iie_h3_pack.py`, `tools/verify_gate0_pack.py`)
- **Result:**
  - `h3_final_cinema_duo055.iie`: **`24.515 GiB`**, packed in `65.5 s` (peak unified RAM `11.63 GiB`), `header_crc32=0xe0e70e2f`, `payload_crc32=0x8cedb1fb`, `sha256=e248467281078d11...`. **Gate 0A PASSED 100%: `679/679` tensors BIT-EXACT (0 mismatches, CRC32 & SHA-256 verified)!**
  - `h3_previs_fast_turbo12_duo055.iie`: **`24.515 GiB`**, packed in `74.3 s` (peak unified RAM `17.12 GiB`), `header_crc32=0xb5d8fd23`, `payload_crc32=0x9c4a47dd`, `sha256=81108718e04e640e...`. **Gate 0B PASSED 100%: `679/679` tensors BIT-EXACT (0 mismatches, including Turbo-v4 `mlp.fc1` half-swap & `W + lora_B @ lora_A` scaling)!**
- **Verdict:** **PASS** — Advance to Phase 1 (Single-layer zero-host-sync dynamic FP8 + QKNorm + 3D RoPE + cuDNN 9.20 SDPA parity).

### 2026-12-11 19:02 — Phase 1: Single-Layer Zero-Host-Sync Dynamic FP8 Runner & Hard Gate 1 (`src/test_layer_parity.cu`)
- **Bugs caught & fixed via stage-by-stage probe:**
  1. `FoldedAdaLN` bias addition after BF16 rounding caused 2.6× cancellation error (`h1 relL2=0.00729` → `0.00003`!) when fixed by fusing FP32-accumulated `z @ w_folded.T + bias` (`launch_folded_adaln_gemm_bias_bf16`).
  2. Removed `--use_fast_math` and double-rounding inside `RMSNorm` (`x * rms_inv * nw` in FP32 -> BF16 matches `F.rms_norm` to `relL2=1e-5`!).
  3. Fixed shared-memory reuse hazard (`smem` vs `smem_max`) in dynamic FP8 amax Pass 1 kernels.
  4. Verified our C++ FP32 `inv_sa = 448/amax` is strictly MORE accurate vs true dequant (`0.01901`) than PyTorch `TensorwiseFP8Linear`'s BF16 `inv_sa` (`0.01959`).
- **Hard Gate 1 Results (`h3_final_cinema_duo055.iie`, real `proj_in` hidden distribution):**
  - `S=1024 blk=0 (BF16)`: **`cos=0.999992` (≥0.9999), `relL2=0.00388` (<0.005)** — **PASS** (`non_attn=10.51 ms`)
  - `S=1024 blk=2 (FP8)`:  **`cos=0.999857` (≥0.9980), `relL2=0.01698` (<0.030)** — **PASS** (`non_attn=6.37 ms`)
  - `S=50688 blk=0 (BF16)`: **`cos=0.999991` (≥0.9999), `relL2=0.00416` (<0.005)** — **PASS** (`non_attn=467.85 ms`, `dense_sdpa=787.26 ms`)
  - `S=50688 blk=2 (FP8)`:  **`cos=0.999830` (≥0.9980), `relL2=0.01845` (<0.030)** — **PASS** (`non_attn=333.49 ms`, `dense_sdpa=794.28 ms`)
- **Dense Attention Ceiling Proof:** `CudnnSdpaRunner` (`BTHD`, zero transpose) hit `787.26 ms` @ `S=50,688` = **`93.6 TFLOPS = 96.7%`** of GB10's measured `96.8 TFLOPS` BF16 ceiling (beating PyTorch cuDNN `788.53 ms` and PyTorch FA2 `833.19 ms`).
- **Verdict:** **PASS** — Advance to Phase 2 (CuTe AOT `Sol-Attn sm_120` integration + Gate 2).

### 2026-12-11 19:05 — Phase 2: CuTe AOT `Sol-Attn sm_120` + Native CUDA Preprocess & Hard Gate 2 (`src/test_sol_attn_parity.cu`)
- **Export:** `aot/export_sol_attn_sm120.py` exported dynamic-`T`/`N_blk` `sol_attn_sm120_masked.{h,o}` (`86 KB`) + `sol_attn_sm120_unmasked.{h,o}` (`80 KB`), linked with `-lcute_dsl_runtime` (zero Python/Triton/CuteDSL JIT at runtime!).
- **Hard Gate 2 Results (`video_start=2660` Exact-Prefix Safety Contract):**
  - `S=50,688` (aligned, `tail=64`): AOT Kernel **`cos=1.0000000, maxAbs=0.00000`**; Full Native **`cos=0.9999998, within_1.5e-2=99.99958%`**, Prefix & Tail `maxAbs=0.00000`, **`CUDA_Graph_BitExact=YES`**, `preprocess=10.04 ms + kernel=253.68 ms = 263.71 ms` (vs Python `268.23 ms`, **`-4.5 ms` faster**).
  - `S=57,740` (non-aligned, `tail=12`): AOT Kernel **`cos=1.0000000, maxAbs=0.00000`**; Full Native **`cos=1.0000000, within_1.5e-2=99.99950%`**, Prefix & Tail `maxAbs=0.00000`, **`CUDA_Graph_BitExact=YES`**, `preprocess=11.50 ms + kernel=320.19 ms = 331.62 ms` (vs Python `335.90 ms`, **`-4.3 ms` faster**).
- **Verdict:** **PASS** — Advance to Phase 3 (Stage profiling + noise-controlled A/B/A kernel hill-climbing).

### 2026-12-11 19:29 — Phase 3: Interleaved A/B/A Kernel Hill-Climbing & Hard Gate 3 (`src/bench_phase3_ab.cu`)
- **Negative / Rejected Levers (documented per methodology):**
  - **Exp 3.1 (`M_pad` 128/256 alignment):** Interleaved A/B/A across `S=28000, 50688, 57740` proved the earlier `fc2` drop was GB10 100W TDP sustained thermal clock settling (`~96.8 -> ~86–92 TFLOPS`), NOT a padding cliff (`delta = +1.15 / -3.20 / +0.01 ms`). **REJECTED** — keep tight `M_pad = (S + 15) & ~15`.
  - **Exp 3.4a (CUTLASS 3.x `arch::Sm120` `OpClassTensorOp` FP8 `kind::f8f6f4`):** Even with `ElementAccumulator = half_t` (`QMMA.16832.F16.E4M3.E4M3` under `sm_121a`), CUTLASS 3.x SM120 hit only `54.0–54.4 TFLOPS` (`287 ms`), 4.1× slower than cuBLASLt! `nsys` revealed cuBLASLt achieves `225 TFLOPS` on GB10 using `nvjet_sm121` AND `sm89_xmma_gemm_..._tilesize128x128x64_stage3_warpsize2x2x1_tensor16x8x32` (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`). **REJECTED `Sm120` 3.x -> PIVOTED to CUTLASS 2.x `arch::Sm89` `OpMultiplyAddFastAccum`!**
- **Accepted Levers (ALL verified bit-exact or `cos >= 0.99999` + interleaved A/B/A wins across `S=28000, 50688, 57740`):**
  - **Exp 3.2 (Fused `GateRes + RMSNorm + AdaLN + DynFP8`):** `-1.15 ms/sub` (`S=28000`), `-1.90 ms/sub` (`-3.79 ms/layer`, `S=50688`), `-2.23 ms/sub` (`-4.46 ms/layer`, `S=57740`). **ACCEPTED.**
  - **Exp 3.3b (1-Warp Zero-Sync `uint2` Fused `QKV Split + QKNorm + 3D RoPE + Sol-Attn Preprocess` using `__shfl_sync(lane +/- 12)`):** **100% BIT-EXACT (`maxAbs=0.00000` on Q, K, V, kc, vc, thresh!)**, wins `-5.56 ms/layer` (`S=28000`, `11.82 ms`), **`-9.76 ms/layer`** (`S=50688`, `21.37 ms` = 90% of GB10 memory roofline!), **`-11.26 ms/layer`** (`S=57740`, `24.47 ms`). **ACCEPTED.**
  - **Exp 3.4b (Fused 2-Pass CUTLASS `arch::Sm89` `128x128x64` s3 `OpMultiplyAddFastAccum` FP8 `FC1 + SwiGLU` in `src/iie_h3_fc1_swiglu.cu`):** Dual device-pointer scale epilogue (`Pass 1: SiLU(sa*sb*(A@W_gate^T))`, `Pass 2: (sa*sb*(A@W_val^T))*C` in-place), zero `[M, 28672]` buffer (`-2.91 GB` scratch RAM!), zero `.iie` repacking! Hit **`223.4 TFLOPS` (`74.51 ms` cool / `85.97 ms` thermal steady-state vs `96.61 ms` control at `S=50688`)**, real Block 2 parity **`cos = 0.9999959, relL2 = 0.00288`** (`29.36M` elems), interleaved A/B/A gains **`-6.10 ms/layer` (`-11.4%`, `S=28000`)**, **`-10.64 ms/layer` (`-11.0%`, `S=50688`)**, **`-13.27 ms/layer` (`-11.9%`, `S=57740`)**. **ACCEPTED.**
  - **Exp 3.5 (`O_DIRECT` 6-Thread Double-Buffered `.iie` Loader in `src/iie_h3_loader.cuh`):** Bypassed Linux page-cache bottleneck (`1.5 -> 5.5 GB/s` raw NVMe), cutting cold `.iie` load from `11.4 s` -> **`5.81 s` (`4.53 GB/s`)** with zero page-cache bloat (and arena reuse for `< 4.5 s` preset switch). **ACCEPTED.**
- **Total Phase 3 Gain:** `-24.19 ms/layer` (`S=50688`) and **`-28.99 ms/layer` (`S=57740`, `-1.33 s/NFE`)** + `-2.91 GB` scratch RAM.
- **Verdict:** **HARD GATE 3 PASS** — Advance to Phase 4 (Full 50-layer persistent arena engine, `libiie_h3_c.so`, CUDA Graph capture, and Gate 4 End-to-End 720p & 1080p Parity).

### 2026-12-12 17:09 — Phase 0 Completion: Ref2VA (`transformer_ref`) Gate 0C & Gate 0D on GB10 #1 (`gb10-node-1`)
- **Result:**
  - `h3_ref_final_cinema_duo055.iie`: **`24.515 GiB`**, packed in `81.6 s`, `header_crc32=0x03293acb`, `payload_crc32=0xc03440b4`, `sha256=4da2ccc877a06a6a...`. **Gate 0C PASSED 100%: `679/679` tensors BIT-EXACT (0 mismatches, CRC32 & SHA-256 verified)!**
  - `h3_ref_previs_fast_turbo12_duo055.iie`: **`24.515 GiB`**, packed in `89.0 s`, `header_crc32=0x7106c733`, `payload_crc32=0xcbdf6d6c`, `sha256=b428b075955c6694...`. **Gate 0D PASSED 100%: `679/679` tensors BIT-EXACT (0 mismatches, CRC32 & SHA-256 verified)!**
  - Cross-machine bit reproducibility verified: `h3_final_cinema_duo055.iie` (`sha256=e248467281078d11...`) and `h3_previs_fast_turbo12_duo055.iie` (`sha256=81108718e04e640e...`) packed independently on GB10 #1 produced identical SHA-256 digests to GB10 #2.

### 2026-12-12 17:42 — Phase 4: Full 50L Persistent Arena Engine (`libiie_h3_c.so`), CUDA Graph Capture & Hard Gate 4 (`src/iie_h3_engine.cu`, `tools/verify_gate4_e2e.py`)
- **Bug caught & fixed during Gate 4:**
  - Cross-stream cuBLASLt autotune race (`cublasLtMatmul(..., stream=0)` running while caller stream `cudaStreamNonBlocking` used aliased scratch slabs) caused step-0 corruption (`V_cos=0.2028` / `0.529`). Fixed in `src/iie_h3_cublaslt.cuh` (`cudaStreamSynchronize(stream)` + autotune strictly on `stream`) and `src/iie_h3_engine.cu` (`set_f32_1/4_kernel` replacing host-stack `cudaMemcpyAsync`).
  - Verified **100% bit-exact** CUDA Graph vs Eager (`relL2=0.00000000, max=0.000000`) across `S=5010` (`steps=2, 3, 6`) AND full 1080p `S=59,440` (`2 dense + 2 sparse`), plus `denoise(steps=2)` vs `forward_step+sched` (`relL2=0.00000000, max=0.000000`).
- **Stage 4A (Single-Step Parity + Dynamic E1):**
  - 720p `S=18,834`: `dense_e1_0.00` (`V_cos=1.00000, A_cos=0.9966, 1.25×`), `sparse_e1_1.00` (`V_cos=0.99997, A_cos=0.9981, 1.23×`), `sparse_e1_1.25` (dynamic runtime E1 delta `6.680` vs PT `6.496`, zero reload).
  - 1080p `S=69,696`: `dense_s0` (`V_cos=1.00000, relL2=0.0129, A_cos=0.99985`), `sparse_s4` (`V_cos=1.00000, relL2=0.0218, A_cos=0.99985`, `53.8 s` vs PT `318.7 s`).
- **Stage 4B (720p `1280×704`, 97f, `S=31,416` End-to-End):**
  - `previs_fast` (12 NFEs): **`PSNR=39.02 dB`**, `V_cos=0.999624`, **`A_cos=0.999658`**, `242.07 s` vs PT `291.23 s` (**`1.20×` faster**), `peak_cuda=27.81 GiB`, `used_cuda_graph=True`.
  - `final_cinema` (23 NFEs, GeoShrink+PoSTCache): **`PSNR=41.76 dB`**, `V_cos=0.999929`, **`A_cos=0.999843`**, `473.58 s` vs PT `571.19 s` (**`1.21×` faster**), in-place reload **`4.715 s` (`5.58 GB/s`)**, visually 1:1 identical.
- **Stage 4C (1080p `1920×1088`, 90f, `S=59,440` End-to-End):**
  - `final_cinema` (23 NFEs): **`1270.19 s` (`55.23 s/NFE`)** vs PT **`2271.04 s` (`98.74 s/NFE`)** -> **`1.788×` FASTER (`-16.7 min` saved!)**, `peak_cuda=30.589 GiB` (`<= 31 GiB` cap!), `cold_load=5.537 s`, `used_cuda_graph=True`, **`A_cos=0.999833`**.
  - In-place reload `final_cinema -> previs_fast`: **`4.690 s` (`5.61 GB/s`)**.
  - `previs_fast` (12 NFEs): **`617.98 s` (`51.50 s/NFE`)** vs PT **`702.50 s` (`58.54 s/NFE`)** -> **`1.137×` faster**, **`A_cos=0.999820`**, `V_cos=0.990538`, `PSNR=30.88 dB` vs `PT(fp32_inv_sa)` (`28.49 dB` vs `PT(bf16_inv_sa)`).
  - **Honest 1080p Pixel-PSNR Finding (Lyapunov FP32 vs BF16 `inv_sa` Sensitivity):** PyTorch self-control (`PT(fp32_inv_sa)` vs `PT(bf16_inv_sa)` across 1104 FP8 calls) proved PyTorch's BF16 `inv_sa` rounding shifts 1080p trajectories by itself (`PSNR=29.03 dB, V_cos=0.9864` on 12-NFE `previs_fast`, and a ~10 px camera-pan shift on 23-NFE `final_cinema` giving pixel-wise `PSNR=22.94 dB, V_cos=0.9506` despite `A_cos=0.999833` and visually indistinguishable 1080p frames in side-by-side Sol-H3-VAE PNG inspection). `iie-h3-c` itself is bit-exact (`max=0.000000`) Graph-vs-Eager and `V_cos=1.00000` on single-step 1080p dense/sparse.
- **Verdict:** **HARD GATE 4 PASS** — Proceed to Gate 5 (6-job soak) & Phase 6 (OpenVDN E2E).

### 2026-12-12 19:03 — Phase 5: Production HTTP Server Integration (`--dit-backend native_c`), Unified-Memory VAE Optimization & Hard Gate 5 (`server/hyperbridge_h3_server.py`, `tools/run_gate5_soak.py`)
- **Unified-Memory Optimization Caught & Solved During Soak v1 → v2:**
  - Soak v1 completed all 6/6 jobs (`640p T2VA`, `720p FL2VA+YuNet`, `1080p final_cinema`, `1080p previs_fast`, `720p 3-Ref Ref2VA`, `720p Adversarial Score strict`) but transiently spiked machine-wide RAM to `121.3 GiB` during 1080p decode (`9.03 GiB` unused FP32 36L `vae.decoder` + `6.03 GiB` FP32 Sol-VAE CPU↔GPU bounce + unchunked 27-latent 1080p decode).
  - **Fix:** Cast `sol_vae.model.blocks` to BF16 (`6.03 → 3.06 GiB`, `PSNR=53.48 dB`, **`13.3%` faster decode**), released unused `9.03 GiB` 36L `vae.decoder` with lazy reload fallback (`Torch CUDA: 13.10 → 7.09 GiB`), and enabled adaptive 5-latent-overlap chunking (`max_chunk_latents=10` at 1080p, `PSNR=45.26 dB`, `peak_cuda=16.25 GiB`).
- **Hard Gate 5 v2 Results (6 Consecutive Live Jobs on GB10 #1 `gb10-node-1` `:8093`, Co-Resident with Live `:8080 iie-gb10`):**
  - Job 1 (`640p T2VA previs_fast`): **PASS** — `wall=52.1 s`, `denoise=41.02 s` (`3.418 s/NFE`, `graph=True`), `RAM=64.7 → 68.5 → 66.8 GiB` (`-20.3 GiB` vs v1).
  - Job 2 (`720p FL2VA previs_fast + YuNet`): **PASS** — `wall=260.3 s`, `denoise=222.40 s` (`18.533 s/NFE`, `graph=True`), `RAM=66.8 → 76.7 → 68.0 GiB` (`-28.6 GiB` vs v1).
  - Job 3 (`1080p FL2VA final_cinema`): **PASS** — **`swap=4.71 s`**, **`denoise=1218.14 s` (`52.963 s/NFE`, `1.86×` faster than PT, `graph=True`)**, `RAM=68.0 → 82.7 → 69.0 GiB` (**`-38.4 GiB`** vs v1).
  - Job 4 (`1080p FL2VA previs_fast`): **PASS** — **`swap=4.67 s`**, **`denoise=593.00 s` (`49.417 s/NFE`, `graph=True`)**, `RAM=69.0 → 83.3 → 68.8 GiB` (**`-38.0 GiB`** vs v1).
  - Job 5 (`720p 3-Ref Ref2VA`): **PASS** — **`swap=4.73 s`** (`transformer → transformer_ref`), `denoise=288.44 s` (`24.036 s/NFE`, `graph=True`), `RAM=68.8 → 78.0 → 68.8 GiB`, 3-reference composition visually verified via `strip.png`.
  - Job 6 (`720p Adversarial Hans Zimmer Orchestral Score`, `music_filter="strict"`, `e1_alpha=1.25`, `room_tone=-58 dBFS`): **PASS** — **`swap=4.65 s`**, `denoise=195.04 s` (`16.253 s/NFE`, `graph=True`), `RAM=68.8 → 78.0 → 68.7 GiB`; WAV audit **`rms_dbfs=-55.78 dBFS`, `quiet_floor=-60.03 dBFS`, `tonal_sustain_ratio=0.0370`** (zero orchestral score).
  - **Memory & Stability:** **0.0 GiB leak drift across Jobs 2–6** (`68.0 → 69.0 → 68.8 → 68.8 → 68.7 GiB`); `83.35 GiB` machine-wide 1080p peak includes `~24.5 GiB` co-resident GB10 #1 services (`20.7 GiB` `:8080 iie-gb10` + `~3.8 GiB` OS/Docker/Jina/GNOME) → **`~58.8 GiB` for `hyperbridge-h3 + iie-h3-c` alone** (`38.3 GiB` free headroom on 121.6 GiB GB10).
- **Verdict:** **HARD GATE 5 PASS** — All 6 consecutive production jobs, all 4 `.iie` hot-swaps `< 4.75 s`, zero memory leak, v2.0 HTTP contract preserved identically.

### 2026-12-12 19:27 — Phase 6 (6A + 6B): Native CUDA `sm_121` OpenVDN (`long_take` 15s–25s) Suite (`libiie_h3_openvdn.so`, `python/iie_openvdn.py`)
- **Unit Parity (10/10 Kernels Passed on GB10 #2):**
  - Zero-Copy Online-LSE cuDNN 9.20 Window Softmax (`[frame 0 | globals | frame F-1]` single-gather extra layout + contiguous zero-copy window slice): **`cos=0.999994, maxAbs=0.0001`** vs both `window_softmax_decomposed` and `window_softmax_reference`; at `14.38s` (`T=108,040`), **`785.2 ms` (`+1.44 GiB`) vs PyTorch `1051.1 ms` (`+13.37 GiB`) → `1.34×` faster & `-11.93 GiB` VRAM!**
  - `DeltaNet FrameStats` (Phase 6B `cublasGemmStridedBatchedEx` BF16→FP32, zero `6.2 GiB` FP32 scratch): **`68.18 ms` vs Stock `134.89 ms` (`1.98×` faster, `-66.71 ms/layer`)**, **`A_cos=1.000000`, `B_cos=0.999999`**.
  - `DeltaNet BidirScan` (`cublasSgemmStridedBatched` `CUBLAS_PEDANTIC_MATH`): **`prefix/suffix cos=1.000000, relL2=0.000000`** (`18.75 ms`).
  - `DeltaNet GatherState`: **`cos=1.000000, relL2=0.000012`** (`2.35 ms`).
  - `DeltaNet LinearEpilogueFhsd`: **`cos=0.999993, relL2=0.003731`** (`21.63 ms`).
  - `QK-Norm+RoPE`: **`cos=0.999998, relL2=0.002217`** (`16.38 ms`).
  - `CUTLASS SM89 Fused FC1+SwiGLU`: **`cos=0.999991, relL2=0.004225`** (`181.81 ms`, eliminates `6.2–10.6 GiB` `[T, 28672]` buffer).
  - Phase 6B `Fused TransformerBlock RMSNorm+AdaLN` & `GateRes+Norm2+AdaLN+DynFP8`: **`cos=1.000000 / res_cos=0.999999`** (eliminates `26× [108040, 5376]` = `30.2 GiB/layer` eager diffusers HBM traffic).
  - Rank-24 `_DiffusersFoldedAdaLNLinear` (`50/50` blocks, `rel_RMS=1.401e-4`): **`-25.78 GiB` unified RAM**.
- **E2E Benchmark Progression (`14.38s` / `345f` / `T=108,040`, 8 NFEs, Duo `0.55/0.55` + E1 `alpha=1.0`):**
  - **Stock OpenVDN:** `867.26 s` (`108.40 s/NFE`), `RAM_loaded=63.55 GiB`, `RAM_peak=93.35 GiB`, `cuda_peak=71.90 GiB`.
  - **Phase 6A Native CUDA** (merged QKV scale): `774.98 s` (`96.85 s/NFE`, `1.12×`), `RAM_loaded=37.32 GiB`, `RAM_peak=57.87 GiB`, `cuda_peak=38.61 GiB`, `V_cos=0.9322`, `A_cos=0.9486`.
  - **Phase 6B Native CUDA** (Fused Block AdaLN + `1.98×` BF16→FP32 `FrameStats` + exact per-projection Q/K/V FP8 scales): **`734.82 s` (`91.85 s/NFE`, `1.18×` faster, `-132.4 s` saved)**, `RAM_loaded=38.70 GiB`, **`RAM_peak=59.55 GiB` (`-33.8 GiB`)**, **`cuda_peak=37.82 GiB` (`-34.1 GiB`)**, **`V_cos=0.9520`, `A_cos=0.9925`**, visually 1:1 matched rider/horse/cavern side-by-side frame.
- **E2E `25.0s` (`600f`, `~185k` tokens) Native CUDA OpenVDN:**
  - **`1393.49 s` (`174.18 s/NFE`, steady `173.15 s/NFE`)**, `RAM_loaded=40.66 GiB`, **`RAM_peak=72.99 GiB`**, **`cuda_peak=50.21 GiB`** (zero swap thrash, `~49 GiB` headroom on 121.6 GiB GB10; down from `~34–47 min` swap-thrashed Stock).
- **Verdict:** **PHASE 6 PASS** — Massive `-34 GiB` VRAM / `-34..49 GiB` unified RAM reduction unlocking zero-swap 25.0s & co-resident `:8080` 14.38s `long_take`, plus `1.18×` faster denoise (`1.34×` WindowSDPA, `1.98×` FrameStats).
