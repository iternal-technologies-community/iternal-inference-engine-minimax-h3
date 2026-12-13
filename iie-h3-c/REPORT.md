# `iie-h3-c` Final Engineering Report — Native C++/CUDA `sm_121` Inference Engine for MiniMax-H3 33B + OpenVDN (`long_take`)

**Branch:** `feat/iie-h3-c-native-engine`  
**Target Hardware:** NVIDIA GB10 (`SM 12.1`, 48 SMs, 24 MiB L2, `121.63 GiB` unified LPDDR5X, CUDA `13.0.88`, cuDNN `9.20`)  
**Verified Across Both GB10 Nodes:**
- **GB10 #2 (`gb10-node-2`, `<GB10_NODE_2>`):** Ceilings, Gate 0A/0B, Gate 1, Gate 2, Gate 3 A/B/A, Gate 4A/4B/4C, Phase 6A/6B OpenVDN (`14.38s` & `25.0s`), clean-build regression suite.
- **GB10 #1 (`gb10-node-1`, `<GB10_NODE_1>`):** Cross-machine bit-reproducible `.iie` packing, Gate 0C/0D Ref2VA (`transformer_ref`), Hard Gate 5 6-job consecutive soak co-resident with live `:8080 iie-gb10-server`, live HTTP `long_take` → `native_c` round-trip.

---

## 1. Executive Scorecard (Phases 0–6)

| Gate / Phase | Target & Contract | Measured Result | Verdict |
|---|---|---|---|
| **Exp 0.0 Ceilings** | Measure real GB10 `sm_121` ceilings (`THEORY.md`) | D2D `226.1 GB/s`, BF16 `96.8 TFLOPS`, FP8 `227.6 TFLOPS` | **PASS** |
| **Gate 0A–0D (Pack)** | 4× `24.52 GiB` `.iie` (`transformer` + `transformer_ref`, `final_cinema` + `previs_fast`), 0 bit mismatches | **`679/679` tensors BIT-EXACT** on all 4 binaries; identical SHA-256 across both GB10 hosts | **PASS** |
| **Gate 1 (1-Layer)** | BF16 `cos≥0.9999`, FP8 `cos≥0.998`, cuDNN 9.20 SDPA | `S=50,688`: BF16 `cos=0.999991`, FP8 `cos=0.999830`; cuDNN SDPA **`93.6 TFLOPS` (`96.7%` ceiling)** | **PASS** |
| **Gate 2 (Sol-Attn)** | CuTe AOT `sm_120` + CUDA preprocess, exact prefix `maxAbs=0.0`, CUDA Graph bit-exact | `S=50,688` & `57,740`: AOT **`maxAbs=0.0`**, Native `cos=1.000000`, Prefix/Tail `0.0`, Graph bit-exact, `-4.3 ms` vs Python | **PASS** |
| **Gate 3 (A/B/A Opt)** | Interleaved A/B/A kernel hill-climbing | **`-28.99 ms/layer`** (`S=57,740`), **`-2.91 GB` scratch**, **`223.4 TFLOPS`** CUTLASS SM89 fused `FC1+SwiGLU`, `5.5 s` `O_DIRECT` load | **PASS** |
| **Gate 4 (Full 50L)** | `<=31 GiB` engine, CUDA Graph bit-exact, dynamic E1, 720p & 1080p parity & speed | `30.59 GiB` peak (`<=31 GiB`), Graph vs Eager **`maxAbs=0.0`**, 720p `PSNR=41.76 dB` (`1.21×`), 1080p `final_cinema` **`1270.2 s` vs `2271.0 s` (`1.79×` faster, `-16.7 min`!)**, reload `4.69 s` | **PASS** |
| **Gate 5 (HTTP Soak)** | `--dit-backend native_c`, 6 consecutive live jobs, 3-Ref Ref2VA, `strict` E1 WAV audit, zero leak | **6/6 jobs PASS**, all 4 swaps **`4.65–4.73 s`**, `0.0 GiB` drift J2–J6, Job 6 `-55.78 dBFS` RMS / `tonal_sustain=0.037` (zero music); BF16 chunked Sol-VAE cut 1080p peak **`-38.0 GiB`** (`121.3 → 83.35 GiB` machine-wide incl. `24.5 GiB` `:8080`/OS, `58.8 GiB` H3 stack) | **PASS** |
| **Phase 6 (OpenVDN)** | Native CUDA `sm_121` kernels + Rank-24 FoldedAdaLN for `long_take` (`14.38s` & `25.0s`) | **10/10 unit kernels PASS** (`1.34×` WindowSDPA `-11.9 GiB`, `1.98×` FrameStats); `14.38s` **`734.8 s` vs `867.3 s` (`1.18×`)**, peak CUDA **`71.9 → 37.8 GiB` (`-34.1 GiB`)**, `A_cos=0.9925`; **`25.0s` (`600f`)** zero-swap **`1393.5 s`** at `50.2 GiB` peak CUDA | **PASS** |

---

## 2. Architecture Summary

### 2.1 Dense Engine (`libiie_h3_c.so`, 3.2 MB)
- **Packed Binary Format (`.iie` v1, `24.515 GiB`):** Single contiguous 256-byte-aligned payload (`4096 B` header + CRC32/SHA-256) containing all 638 checkpoint tensors (boundary blocks `{0,1,48,49}` BF16; blocks `2..47` Tensorwise FP8 `qkv/out/fc1` + BF16 `fc2`), exact Rank-24 FoldedAdaLN projections (`rel_RMS=1.40e-4`), pre-merged Cinema Duo (`0.55/0.55`) and optional Turbo-v4 (`1.0`) LoRAs, and the 6-matrix Exp E1 pure-music orthogonal basis (`[5376, 16]` FP32).
- **Zero-Host-Sync Execution & Persistent Arena:**
  - `O_DIRECT` 6-thread double-buffered loader (`./iie-h3-c/src/iie_h3_loader.cuh`) loads `24.52 GiB` directly into one persistent GPU weight arena in **`5.5 s` cold / `4.69 s` in-place hot-swap (`5.61 GB/s`)** with zero Linux page-cache bloat.
  - Strictly aliased `6.07 GiB` scratch slab (`max_seq_len=60,000`, total engine footprint **`30.59 GiB`**).
  - Fixed `M_t=4` row-class timetable + device-scalar `d_e1_alpha` (`0.0 | 1.0 | 1.25`) enables **CUDA Graph capture** for both dense (`sparse=0`) and sparse (`sparse=1`) 50-layer forwards with **zero graph recapture** when changing `e1_alpha`.
  - GPU-resident GeoShrink + PoSTCache 3-slot velocity history solver (`./iie-h3-c/src/iie_h3_solver.cu`).
- **Key Custom `sm_121` Kernels:**
  - **1-Warp Zero-Sync `uint2` Fused `QKV Split + QKNorm + 3D RoPE + Sol-Attn Preprocess`** (`__shfl_sync(lane ± 12)`): **bit-exact `maxAbs=0.0`**, `21.37 ms` @ `S=50,688` (90% of GB10 memory roofline, `-11.26 ms/layer` @ `S=57,740`).
  - **2-Pass In-Place CUTLASS 2.x `arch::Sm89` FP8 `FC1+SwiGLU`** (`./iie-h3-c/src/iie_h3_fc1_swiglu.cu`): **`223.4 TFLOPS`**, eliminates the `2.91 GB` `[M, 28672]` intermediate buffer (`-13.27 ms/layer` @ `S=57,740`, zero `.iie` repacking).
  - **CuTe AOT `Sol-Attn sm_120`** (`sol_attn_sm120_{masked,unmasked}.o`, `-lcute_dsl_runtime`) + **cuDNN 9.20 zero-transpose `BTHD` SDPA** (`93.6 TFLOPS = 96.7%` BF16 ceiling).

### 2.2 Phase 6 Native CUDA OpenVDN Suite (`libiie_h3_openvdn.so`, 3.0 MB)
- **Zero-Copy Online-LSE cuDNN 9.20 Window Softmax** (`./iie-h3-c/openvdn/openvdn_window_sdpa.cpp`): Organizes extra KV as `[frame 0 | globals | frame F-1]` so every window chunk is 2 zero-copy cuDNN 9.20 SDPA calls + 1 vectorized `uint2` online-LSE merge (`cos=0.999994`, `1.34×` faster, **`-11.93 GiB` VRAM** per layer).
- **Native CUDA Video DeltaNet Suite** (`./iie-h3-c/openvdn/openvdn_kernels.cu`): BF16→FP32 Tensor-Core `frame_stats_fast` (`1.98×` faster, eliminates `6.2 GiB` FP32 scratch, `A_cos=1.000000`), cuBLAS `PEDANTIC_MATH` `bidir_scan` (bit-exact `18.75 ms`), fused `gather_state` (`2.35 ms`), fused `linear_epilogue_fhsd`, in-place `softmax_gate`, and fused `qk_norm_rope`.
- **Fused TransformerBlock AdaLN + Rank-24 FoldedAdaLN + CUTLASS SM89 `FC1+SwiGLU`** (`./iie-h3-c/python/iie_openvdn.py`): Rank-24 FoldedAdaLN across all 50 Diffusers blocks (**`-25.78 GiB` RAM**), fused `RMSNorm+AdaLN` & `GateRes+Norm2+AdaLN+DynFP8` (eliminates `30.2 GiB/layer` eager HBM traffic), exact per-projection FP8 Q/K/V scales (eliminates `4.6 GiB` `[T, 21504]` concat buffer), and CUTLASS SM89 in-place `FC1+SwiGLU` (eliminates `6.2–10.6 GiB` FFN buffer).

---

## 3. Engineering Discipline — Accepted vs. Rejected Levers & Root-Cause Fixes

| Investigation | Finding | Decision |
|---|---|---|
| **Exp 3.1 (`M_pad` 128/256 align)** | Interleaved A/B/A proved apparent `fc2` drop was GB10 100W TDP thermal clock settling (`96.8 → 86–92 TFLOPS`), not padding (`delta=+1.15 / -3.20 / +0.01 ms`) | **REJECT** — keep tight `M_pad % 16` |
| **Exp 3.4a (CUTLASS 3.x `Sm120` FP8)** | `OpClassTensorOp` `kind::f8f6f4` capped at `54.4 TFLOPS` (`1/4` rate) on GB10; `nsys` showed cuBLASLt hits `225 TFLOPS` via `sm89_xmma` `m16n8k32` | **REJECT 3.x → PIVOT** to CUTLASS 2.x `arch::Sm89` (`223.4 TFLOPS`) |
| **Gate 4 Cross-Stream Autotune Race** | `cublasLtMatmul(..., stream=0)` during first-use autotune raced with caller `cudaStreamNonBlocking` on aliased scratch slabs | **FIXED** in `iie_h3_cublaslt.cuh` + `set_f32_{1,4}_kernel` → Graph vs Eager **`maxAbs=0.0`** |
| **1080p `previs_fast` Lyapunov Control** | `PT(fp32_inv_sa)` vs `PT(bf16_inv_sa)` self-control shifted `PSNR=29.03 dB` on its own; `iie-h3-c` matches `PT(fp32_inv_sa)` closer (`30.88 dB`, `V_cos=0.9905`, `A_cos=0.99982`) | **VERIFIED** single-step `V_cos=1.0000`, visually identical 1080p frames |
| **Gate 5 1080p Unified RAM Spike** | `9.03 GiB` unused 36L `vae.decoder` + `6.03 GiB` FP32 Sol-VAE bounce + unchunked 27-latent 1080p decode spiked to `121.3 GiB` | **FIXED** via BF16 Sol-VAE blocks (`-3.0 GiB`, `+13.3%` faster, `53.5 dB`) + drop unused 36L decoder + `chunk=10` → **`-38.0 GiB` peak** |
| **Phase 6A→6B QKV Scale Merging** | Merging Q/K/V into one shared scale allocated `+4.6 GiB` and lowered 14.38s parity (`V_cos=0.932`, `A_cos=0.949`) for `<1 ms` gain | **REVERTED** to exact per-projection FP8 scales → **`V_cos=0.952`, `A_cos=0.9925`**, visually 1:1 face/hair match |

---

## 4. Detailed Benchmark Tables

### 4.1 Packed `.iie` Artifacts (Gate 0A–0D — All `679/679` Tensors BIT-EXACT)

| Binary (`24.515 GiB` each) | Subfolder | Merged LoRAs | Header CRC32 | Payload CRC32 | SHA-256 (16 hex) |
|---|---|---|---|---|---|
| `h3_final_cinema_duo055.iie` | `transformer` | Realism `0.55` + CinemaGrade `0.55` | `0xe0e70e2f` | `0x8cedb1fb` | `e248467281078d11` |
| `h3_previs_fast_turbo12_duo055.iie` | `transformer` | Turbo-v4 `1.0` + Realism `0.55` + CinemaGrade `0.55` | `0xb5d8fd23` | `0x9c4a47dd` | `81108718e04e640e` |
| `h3_ref_final_cinema_duo055.iie` | `transformer_ref` | Realism `0.55` + CinemaGrade `0.55` | `0x03293acb` | `0xc03440b4` | `4da2ccc877a06a6a` |
| `h3_ref_previs_fast_turbo12_duo055.iie` | `transformer_ref` | Turbo-v4 `1.0` + Realism `0.55` + CinemaGrade `0.55` | `0x7106c733` | `0xcbdf6d6c` | `b428b075955c6694` |

### 4.2 Dense 50L Engine End-to-End Parity & Speed (Gate 4B & 4C on GB10 #2)

| Resolution / Preset | `S` | NFEs | PyTorch Sprint-2 | `iie-h3-c` Native C | Speedup | Peak CUDA | Audio `cos` | Visual Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 720p `previs_fast` | `31,416` | 12 | `291.23 s` | **`242.07 s`** (`20.17 s/NFE`) | **`1.20×`** | `27.81 GiB` | `0.99966` | **`PSNR=39.02 dB`**, `V_cos=0.99962` |
| 720p `final_cinema` | `31,416` | 23 | `571.19 s` | **`473.58 s`** (`20.59 s/NFE`) | **`1.21×`** | `27.81 GiB` | `0.99984` | **`PSNR=41.76 dB`**, `V_cos=0.99993` |
| 1080p `previs_fast` | `59,440` | 12 | `702.50 s` | **`617.98 s`** (`51.50 s/NFE`) | **`1.14×`** | `30.59 GiB` | `0.99982` | `PSNR=30.88 dB` vs `PT(fp32)`, `V_cos=0.9905` |
| 1080p `final_cinema` | `59,440` | 23 | `2271.04 s` | **`1270.19 s`** (`55.23 s/NFE`) | **`1.79×`** | `30.59 GiB` | `0.99983` | Visually indistinguishable 1080p frame (~10px pan drift) |

### 4.3 Hard Gate 5 v2 — 6-Job Consecutive Production Soak (GB10 #1 `:8093`, Co-Resident with `:8080 iie-gb10`)

| # | Job | Resolution / Mode | Swap | Denoise | s/NFE | Graph | E1 α | Machine RAM (`before→peak→after`) |
|---|---|---|---:|---:|---:|:---:|---:|---|
| 1 | `640p T2VA previs_fast` | `640×352` 107f | `0.00 s` | `41.02 s` | `3.42 s` | Yes | `1.00` | `64.7 → 68.5 → 66.8 GiB` |
| 2 | `720p FL2VA previs + YuNet` | `1280×704` 107f | `0.00 s` | `222.40 s` | `18.53 s` | Yes | `1.00` | `66.8 → 76.7 → 68.0 GiB` |
| 3 | `1080p FL2VA final_cinema` | `1920×1088` 90f | **`4.71 s`** | **`1218.14 s`** | **`52.96 s`** | Yes | `1.00` | `68.0 → 82.7 → 69.0 GiB` |
| 4 | `1080p FL2VA previs_fast` | `1920×1088` 90f | **`4.67 s`** | **`593.00 s`** | **`49.42 s`** | Yes | `1.00` | `69.0 → 83.3 → 68.8 GiB` |
| 5 | `720p 3-Ref Ref2VA` | `1280×704` 107f `<Pic 1..3>` | **`4.73 s`** | `288.44 s` | `24.04 s` | Yes | `1.00` | `68.8 → 78.0 → 68.8 GiB` |
| 6 | `720p Adversarial Score strict` | `1280×704` 107f | **`4.65 s`** | `195.04 s` | `16.25 s` | Yes | **`1.25`** | `68.8 → 78.0 → 68.7 GiB` (RMS `-55.78 dBFS`, tonal `0.037`) |

### 4.4 Phase 6 OpenVDN (`long_take`) Benchmarks (GB10 #2)

| Duration / Variant | Frames / `T` | Denoise (8 NFEs) | s/NFE | Speedup | Loaded RAM | Peak RAM | Peak CUDA | Parity vs Stock |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `14.38s` Stock OpenVDN | `345f` / `108,040` | `867.26 s` | `108.40 s` | `1.00×` | `63.55 GiB` | `93.35 GiB` | `71.90 GiB` | baseline |
| `14.38s` Phase 6A Native CUDA | `345f` / `108,040` | `774.98 s` | `96.85 s` | `1.12×` | `37.32 GiB` | `57.87 GiB` | `38.61 GiB` | `V_cos=0.932`, `A_cos=0.949` |
| **`14.38s` Phase 6B Native CUDA** | `345f` / `108,040` | **`734.82 s`** | **`91.85 s`** | **`1.18×`** | **`38.70 GiB`** | **`59.55 GiB`** | **`37.82 GiB`** | **`V_cos=0.952`, `A_cos=0.9925`** |
| **`25.00s` Native CUDA** | `600f` / `~185k` | **`1393.49 s`** | **`174.18 s`** | zero-swap | **`40.66 GiB`** | **`72.99 GiB`** | **`50.21 GiB`** | zero OOM / `~49 GiB` free |
| **Live HTTP `long_take` → `native_c` Round-Trip (GB10 #1 `:8093` + `:8080`)** | `345f` FL2VA `<Pic 1>` → `107f` `640p` | **`738.47 s`** → **`41.01 s`** | `92.31 s` → `3.42 s` | co-resident | `65.6 → 45.5 GiB` | `112.5 GiB` (peak w/ `:8080`) | `30.59 GiB` return | Clean eviction & `5.71 s` `native_c` reload |

---

## 5. Build, Pack, & Production Cutover Instructions

### 5.1 Build All Targets on GB10 (`sm_121`)
```bash
cd ./iie-h3-c
python3 aot/export_sol_attn_sm120.py
make clean && make -j8 all
```
Produces `./iie-h3-c/build/libiie_h3_c.so` and `./iie-h3-c/build/libiie_h3_openvdn.so`.

### 5.2 Pack & Verify All 4 `.iie` Binaries
All 4 binaries are already packed and Gate-0 bit-exact verified under `./models/iie-h3-c/` on GB10 #1 (`h3_final_cinema_duo055.iie`, `h3_previs_fast_turbo12_duo055.iie`, `h3_ref_final_cinema_duo055.iie`, `h3_ref_previs_fast_turbo12_duo055.iie`). To repack after any LoRA change, run `iie-h3-c/tools/iie_h3_pack.py` and verify with `iie-h3-c/tools/verify_gate0_pack.py`.

### 5.3 Production `hyperbridge-h3.service` Cutover on GB10 #1
To enable the native C++/CUDA engine + Phase 6B OpenVDN on GB10 #1 (`:8092`, co-resident with `:8080 iie-gb10`), update `~/.config/systemd/user/hyperbridge-h3.service` `ExecStart` to add `--dit-backend native_c --iie-max-seq-len 60000 --openvdn-native-cuda` (and remove `--compile`), then reload & start:
```bash
systemctl --user daemon-reload
systemctl --user restart hyperbridge-h3.service
curl -s http://127.0.0.1:8092/v1/health | jq .
```
*(Note: Per dev authorization, `hyperbridge-h3.service` on GB10 #1 was left stopped during dev benchmarking so you can inspect and choose when to cut over; `:8080 iie-gb10.service` remained live and healthy throughout.)*
