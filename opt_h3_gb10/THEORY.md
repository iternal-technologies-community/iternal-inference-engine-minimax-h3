# GB10 (`sm_121`) Theoretical Roofline & Ceilings — `HyperBridge-H3` & `iie-gb10`

**Measured Date:** 2026-12-10  
**Hardware:** Dell Pro Max GB10 / NVIDIA DGX Spark (`sm_121`, CUDA 13.0, PyTorch `2.12.0+cu130`, `121.63 GiB` unified LPDDR5X, 20 ARM64 cores, NVMe)

---

## 1. Measured Hardware Primitives (Never Trust Spec Sheets)

| Primitive | Spec Sheet | **Measured on GB10 (`sm_121`)** | Notes |
| :--- | :---: | :---: | :--- |
| Device-to-Device Copy Bandwidth (`1 GiB`) | `273 GB/s` | **`228.0 GB/s`** | `83.5%` of spec — true memory-bound ceiling |
| BF16 Dense GEMM (`4096³`) | — | **`93.1 TFLOPS`** | Warm steady-state |
| BF16 Dense GEMM (H3 FFN `8192×5376×14336`) | — | **`99.5 TFLOPS`** | Exact Base-H3 DiT FFN shape |
| BF16 Dense GEMM (H3 QKV `12288×5376×16128`) | — | **`100.9 TFLOPS`** | Exact Base-H3 DiT QKV shape |
| **FP8 `torch._scaled_mm` Tensorwise** (`H3_FFN_8K`) | ~`2×` BF16 | **`195.8 TFLOPS` (`1.97×`)** | `nan=False` — native `sm_121` FP8 Tensor Cores! |
| **FP8 `torch._scaled_mm` Tensorwise** (`H3_QKV_12K`) | ~`2×` BF16 | **`194.3 TFLOPS` (`1.92×`)** | `nan=False` — native `sm_121` FP8 Tensor Cores! |
| **FP8 `torch._scaled_mm` Rowwise** (`H3_FFN/QKV`) | — | **`53.4 TFLOPS` (`0.54×` TRAP!)** | **3.7× slower fallback on `sm_121` non-square shapes — AVOID!** |
| SDPA Flash (`S=14,000, H=42, D=128`, BF16) | — | **`46.6 ms` (`90.4 TFLOPS`)** | Already `90%` of BF16 compute peak! |
| SDPA cuDNN (`S=14,000, H=42, D=128`, BF16) | — | **`46.8 ms` (`90.0 TFLOPS`)** | Virtual tie with Flash SDPA |
| SDPA Efficient (`S=14,000, H=42, D=128`, BF16) | — | `118.9 ms` (`35.4 TFLOPS`) | `2.55×` slower — never fall back to Efficient! |

---

## 2. Base `MiniMax-H3` 33.12B DiT Single-Step Roofline (50 Layers, `d=5376`, `56H×128`)

Streaming the entire `66.28 GB` BF16 weight set at `228.0 GB/s` takes **`0.29 s`** (`0.15 s` in FP8 `33.1 GB`), whereas real compute takes `9–43 s/step`. **Base `MiniMax-H3` DiT denoising is `30×–150×` compute-bound** — Tensor Core TFLOPS and redundant step skipping dominate wall time!

| Resolution (`5s`, `124f`, `L_txt ≈ 1,800`) | Total Packed Tokens $S$ | 50L Linear FLOPs | 50L Attn FLOPs | **BF16 Roofline Floor** | **Measured BF16 Eager** | BF16 Util | **FP8 Tensorwise Roofline Floor** | Practical FP8+Compile Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`640×352` 5s** (`11×20` patches/f) | `~9,100` | `588 TF` | `89 TF` | `6.86 s` | **`9.18 s/step`** | `74.7%` | **`4.00 s/step`** | **`~5.1 s/step` (`1.80×`)** |
| **`832×480` 5s** (`15×26` patches/f) | `~14,540` | `939 TF` | `227 TF` | `11.90 s` | **`15.65 s/step`** | `76.0%` | **`7.32 s/step`** | **`~8.9 s/step` (`1.76×`)** |
| **`1280×704` 5s** (`22×40` patches/f) | `~30,586` | `1,976 TF` | `1,006 TF` | `30.89 s` | **`43.10 s/step`** | `71.7%` | **`21.26 s/step`** | **`~25.0 s/step` (`1.72×`)** |

### Stacking with `<2%` Quality-Loss Trajectory Reuse (Conservative TaylorSeer / Residual Caching)
Skipping `~40–46%` of smooth middle denoising steps (`steps 8..42`) via 2nd-order Taylor residual extrapolation (strict gate: **`SSIM ≥ 0.980`, `vCos ≥ 0.985`, `aCos ≥ 0.980`** vs. 50-step BF16 GT) adds another **`1.65×–1.80×`** speedup:
- **`640×352` 5s warm render:** `7.65 min` (`459 s`) → **`~2.2 – 2.6 min` (`~3.1×` faster)** + **`0.0 s` reload** (was `+440 s`!)
- **`832×480` 5s warm render:** `13.0 min` (`783 s`) → **`~4.0 – 4.6 min` (`~3.0×` faster)** + **`0.0 s` reload**
- **`1280×704` 5s warm render:** `35.9 min` (`2,153 s`) → **`~11.5 – 13.5 min` (`~2.9×` faster)** + **`0.0 s` reload**

---

## 3. Unified-Memory Co-Residency Budget (`121.63 GiB` GB10 Pool)

| Component | BF16 Co-Resident | **FP8 DiT Co-Resident (1 Partition)** | **FP8 Dual-Partition (FL2VA + Ref2VA BOTH Resident!)** |
| :--- | :---: | :---: | :---: |
| Live `:8080` `iie-gb10.service` (LLM + `/v1/extract_layers`) | `19.41 GiB` | `19.41 GiB` | `19.41 GiB` |
| `Qwen4` 27L ViT (`0.87`) + `HyperBridge-AV-Faithful` (`0.50`) | `1.37 GiB` | `1.37 GiB` | `1.37 GiB` |
| Base `MiniMax-H3` DiT (`transformer/` or `transformer_ref/`) | `61.88 GiB` | **`~32.0 GiB`** | **`~64.0 GiB`** *(BOTH live!)* |
| Full `AutoencoderKLMiniMaxH3` + `AudioVAE` (`32 kHz`) | `10.26 GiB` | `10.26 GiB` | `10.26 GiB` |
| Linux OS + PyTorch CUDA runtime + Activation headroom | `~8.5 GiB` | `~8.5 GiB` | `~8.5 GiB` |
| **Total Peak Unified RAM** | **`~101.4 GiB`** (`~20 GiB` free) | **`~71.5 GiB` (`~50 GiB` FREE!!)** | **`~103.5 GiB` (`~18 GiB` free)** |

---

## 4. `iie-gb10` `:8080` LLM Roofline (Backlog Track #5 Reference)
- Bytes read per emitted token: `3.63 GB` (FP16 dense) + `0.51 GB` (`8/256` INT4 MoE) + `1.04 GB` (FP16 `lm_head`) = **`5.18 GB/token`**.
- **Theoretical Bandwidth Ceiling (`228.0 GB/s`):** `228.0 / 5.18 =` **`44.0 tok/s`** (current `26.91 tok/s` = `61.1%` of ceiling; CUDA Graph capture + INT8 `lm_head` raises practical ceiling toward `40–45 tok/s`).
