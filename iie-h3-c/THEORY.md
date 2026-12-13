# Theoretical Hardware & Model Ceilings — `iie-h3-c` on Dell Pro Max GB10 (`sm_121`)

*Following `inference-optimisation/references/ceilings.md`: every number below is derived from **measured** hardware benchmarks on sandbox node Dell GB10 #2 (`<GB10_NODE_2>`, `NVIDIA GB10`, `SM 12.1`, `48 SMs`, `24.0 MiB L2`, `121.63 GiB` unified LPDDR5X, CUDA `13.0.88`, Driver `580.196.07`) rather than spec sheets.*

---

## 1. Measured Hardware Ceilings (`tools/gb10_ceilings.cu`, 2026-12-11)

### 1.1 Memory Bandwidth (Unified LPDDR5X D2D Copy, Median of 15 runs)
| Buffer Size | Measured Effective D2D Bandwidth | % of 273 GB/s Spec |
|---|---:|---:|
| 256 MiB | `220.71 GB/s` | `80.8%` |
| 512 MiB | `223.13 GB/s` | `81.7%` |
| 1024 MiB | `223.16 GB/s` | `81.7%` |
| **2048 MiB** | **`226.12 GB/s`** | **`82.8%`** |

**Practical Memory Bandwidth Ceiling:** **`226 GB/s`** (every bandwidth-bound elementwise/norm/SwiGLU/residual kernel is bounded by `bytes / 226 GB/s`, NOT `273 GB/s`!).

### 1.2 Tensor Core Compute (`cublasLtMatmul`, `CUBLAS_COMPUTE_32F`, `FAST_ACCUM=1` for FP8)
| Shape (`M × N × K`) | Dtype | Default Heuristic (`idx=0`) | Best Heuristic (`topk=16`) | Free Gain | Notes |
|---|---|---:|---:|---:|---|
| Square `4096³` | BF16 | `1.353 ms` (`101.60 TFLOPS`) | `1.353 ms` (`101.60 TFLOPS`) | `0.00%` | Peak short-burst BF16 |
| Square `8192³` | BF16 | `11.427 ms` (`96.22 TFLOPS`) | `11.427 ms` (`96.22 TFLOPS`) | `0.00%` | Sustained BF16 |
| Square `8192³` | FP8 E4M3 | `5.195 ms` (`211.65 TFLOPS`) | **`4.832 ms` (`227.55 TFLOPS`)** | **`+6.99%`** | `best_idx=3` beats default! |
| H3 `qkv` (`28000 × 21504 × 5376`) | FP8 E4M3 | `29.403 ms` (`220.18 TFLOPS`) | **`28.572 ms` (`226.58 TFLOPS`)** | **`+2.82%`** | `best_idx=3` |
| H3 `out` (`28000 × 5376 × 7168`) | FP8 E4M3 | `9.678 ms` (`222.97 TFLOPS`) | `9.678 ms` (`222.97 TFLOPS`) | `0.00%` | `best_idx=0` |
| H3 `fc1` (`28000 × 28672 × 5376`) | FP8 E4M3 | `38.764 ms` (`222.68 TFLOPS`) | **`37.994 ms` (`227.19 TFLOPS`)** | **`+1.99%`** | `best_idx=2` |
| H3 `fc2` (`28000 × 5376 × 14336`) | BF16 | `47.714 ms` (`90.45 TFLOPS`) | `47.714 ms` (`90.45 TFLOPS`) | `0.00%` | **Padding cliff (`28000 % 128 = 96`)!** |
| H3 `qkv` (`50688 × 21504 × 5376`) | FP8 E4M3 | `52.725 ms` (`222.28 TFLOPS`) | **`51.706 ms` (`226.66 TFLOPS`)** | **`+1.93%`** | `best_idx=3` |
| H3 `out` (`50688 × 5376 × 7168`) | FP8 E4M3 | `17.631 ms` (`221.57 TFLOPS`) | `17.631 ms` (`221.57 TFLOPS`) | `0.00%` | `best_idx=0` |
| H3 `fc1` (`50688 × 28672 × 5376`) | FP8 E4M3 | `70.284 ms` (`222.33 TFLOPS`) | **`68.789 ms` (`227.16 TFLOPS`)** | **`+2.13%`** | `best_idx=3` |
| H3 `fc2` (`50688 × 5376 × 14336`) | BF16 | `80.680 ms` (`96.84 TFLOPS`) | `80.680 ms` (`96.84 TFLOPS`) | `0.00%` | Clean `50688 % 128 == 0`! |
| H3 `qkv` (`57744 × 21504 × 5376`) | FP8 E4M3 | `60.460 ms` (`220.82 TFLOPS`) | **`59.038 ms` (`226.14 TFLOPS`)** | **`+2.35%`** | `best_idx=3` |
| H3 `out` (`57744 × 5376 × 7168`) | FP8 E4M3 | `19.953 ms` (`223.05 TFLOPS`) | `19.953 ms` (`223.05 TFLOPS`) | `0.00%` | `best_idx=0` |
| H3 `fc1` (`57744 × 28672 × 5376`) | FP8 E4M3 | `79.138 ms` (`224.94 TFLOPS`) | **`78.654 ms` (`226.33 TFLOPS`)** | **`+0.61%`** | `best_idx=3` |
| H3 `fc2` (`57744 × 5376 × 14336`) | BF16 | **`103.446 ms` (`86.04 TFLOPS`)** | `103.446 ms` (`86.04 TFLOPS`) | `0.00%` | **HUGE `-11.2%` PADDING CLIFF (`57744 % 128 = 16`)!** |

### 1.3 Early Discovery: `M % 128` BF16 Padding Cliff + Heuristic Autotuning
1. **cuBLASLt Heuristic Autotuning (`topk=16`):** Caching the empirically fastest heuristic per `(op, M_pad)` yields an immediate **+1.9% to +2.8% free speedup** on `qkv` and `fc1` FP8 GEMMs (`226.1–227.2 TFLOPS` vs `220–222 TFLOPS`), saving **`~2.5 ms/layer` (`~3.0 s` per 24-NFE 1080p render)**.
2. **`fc2` BF16 `M % 128` Padding Cliff:** At real 1080p `S = 57,740`, rounding `M` to `16` (`57,744`) drops `fc2` from `96.84 TFLOPS` to `86.04 TFLOPS` (`103.45 ms` instead of `~92.0 ms`!). Padding `M` to a multiple of `128` (`57,856`, `+0.19%` extra rows) is predicted to reclaim **`~11.3 ms/layer` (`~13.5 s` per 24-NFE 1080p render)** — to be A/B verified in Phase 1/3!

---

## 2. Per-Layer Arithmetic & Memory-Traffic Roofline (Middle FP8 Block)

For one middle FP8 transformer block (`blocks 2..47`) at `S = 57,740` (real 90-frame 1080p FL2VA) with `M_pad = 57,856`:

### 2.1 Compute-Bound GEMM Floor (Measured Peak)
| Operator | Formula (`2·M·N·K`) | FLOPs | Measured Peak | Compute Floor |
|---|---|---:|---:|---:|
| `qkv` (FP8 E4M3) | `2 · 57856 · 21504 · 5376` | `13.377 TFLOP` | `226.5 TFLOPS` | **`59.06 ms`** |
| `to_out` (FP8 E4M3) | `2 · 57856 · 5376 · 7168` | `4.459 TFLOP` | `223.0 TFLOPS` | **`20.00 ms`** |
| `fc1` (FP8 E4M3) | `2 · 57856 · 28672 · 5376` | `17.836 TFLOP` | `226.5 TFLOPS` | **`78.75 ms`** |
| `fc2` (BF16, padded 128) | `2 · 57856 · 5376 · 14336` | `8.918 TFLOP` | `96.8 TFLOPS` | **`92.13 ms`** |
| **Total Non-Attn GEMM Floor** | — | **`44.590 TFLOP`** | — | **`249.94 ms/layer`** |

*(Boundary BF16 blocks `{0, 1, 48, 49}` run `qkv/out/fc1` in BF16 @ `~96.8 TFLOPS`, costing `~460.6 ms/layer` GEMM — 4 of 50 blocks.)*

### 2.2 Memory-Bandwidth-Bound Elementwise Floor (`@ 226 GB/s` Measured D2D)
| Operator | Unfused Bytes (`S=57,740`) | Unfused Floor | Phase 3 Fused Bytes | Fused Floor |
|---|---:|---:|---:|---:|
| RMSNorm+AdaLN+DynFP8 (×2) | `2 × 1.55 GB = 3.10 GB` | `13.72 ms` | `2 × 0.93 GB = 1.86 GB` *(Pass 1 fused w/ Residual!)* | **`8.23 ms`** |
| QKV Split + QKNorm + 3D RoPE | `2.48 + 2.48 = 4.97 GB` | `21.99 ms` | `4.97 GB` (single-pass kernel) | **`21.99 ms`** |
| Attn Out DynAmax + FP8 Quant | `0.83 + 1.24 = 2.07 GB` | `9.16 ms` | `1.24 GB` (if amax fused w/ attn epilogue or 2-pass) | `9.16 ms` |
| Gate Residual Add (×2) | `2 × 1.86 GB = 3.72 GB` | `16.46 ms` | `3.72 GB` (absorbs next Pass 1!) | `16.46 ms` |
| SwiGLU (`[S,28672] -> [S,14336]`) | `3.31 + 1.66 = 4.97 GB` | `21.99 ms` | **`0.00 GB` (Phase 3 CUTLASS EVT epilogue!)** | **`0.00 ms`** |
| **Total Elementwise Floor** | **`18.83 GB`** | **`83.32 ms`** | **`11.79 GB`** | **`55.84 ms`** |

*(Wait: notice `FC1` writing `[S, 28672]` BF16 ALSO saves `3.31 GB` of GEMM store traffic when fused with SwiGLU -> `6.62 GB / 226 GB/s = 29.3 ms/layer` total DRAM savings!)*

### 2.3 Full 50-Layer NFE & 24-NFE / 12-NFE Wall-Clock Roofline (`1920×1088`, 90f, `S=57,740`)
- **Non-Attention Per-Layer Target:**
  - Unfused Phase 2: `~250 ms GEMM + ~83 ms elem = ~333 ms/layer` (middle FP8), `~544 ms/layer` (4 boundary BF16) → **`~17.5 s/NFE` non-attn**
  - Fused Phase 3 (128-pad + autotune + fused Residual/Norm/Amax + fused FC1/SwiGLU): `~250 ms GEMM + ~56 ms elem = ~306 ms/layer` (middle FP8) → **`~16.1 s/NFE` non-attn**
- **Attention (`S=57,740`, `+30%` quadratic over `S=50,688`):**
  - Sparse `Sol-Attn cute_sm120`: `~200–215 ms/layer` (46 middle blocks on sparse steps)
  - Dense Flash/CuTe SDPA: `~520–650 ms/layer` (warmup steps + 4 boundary blocks)
- **Honest Warm Wall-Clock Targets (vs Measured PyTorch on GB10):**
  - **1080p `final_cinema` (`24 NFE`, `n_d=10`):** PyTorch `22.8–23.4 min` → `iie-h3-c` practical ceiling **`13.5–17.5 min`** (`1.35×–1.70×` speedup)
  - **1080p `previs_fast` (`12 NFE`, `n_d=3`):** PyTorch `11.59 min` → `iie-h3-c` practical ceiling **`5.8–7.3 min`** (`1.60×–2.00×` speedup)
  - **720p `previs_fast` (`12 NFE`, `S≈28,000`):** PyTorch `3.24–3.70 min` → `iie-h3-c` practical ceiling **`1.6–2.2 min`** (`1.65×–2.10×` speedup)
  - **Cold Load Ceiling (`.iie` `24.52 GiB`):** NVMe sequential read (`~6–7 GB/s`) → **`3.5–4.2 s`** vs PyTorch `25–45 s` (**`~7–11×` faster startup & preset swap!**)
