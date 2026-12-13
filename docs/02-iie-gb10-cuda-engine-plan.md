# `iie-gb10` Design Plan: Bare-Metal RHT-2048 INT4 + CUDA Unified Memory Engine on NVIDIA GB10 (`sm_121`)

**Architecture Lineage:** Prior RHT-2048 layout (`q4npu` QuaRot-RHT INT4 + 0-RAM NVMe Engram design for `Qwen/Qwen4-35B-A3B` + 20B Engram + MTP) adapted to CUDA 13.0 Unified Memory (`iie-gb10/`)  
**Target Platform:** Dell Pro Max GB10 (`gb10-node-1`, Ubuntu 24.04 `aarch64`, 20-core ARMv9 Cortex-X925/A725, NVIDIA GB10 `sm_121`, CUDA 13.0, `121.63 GiB` unified LPDDR5X @ `273 GB/s`, `2.3 TiB` free NVMe)  
**Purpose in `minimax-h3-neon`:** Replace slow, memory-heavy `vLLM` (`56–96 GiB` RAM, ~35–60 s cold load) with a bare-metal, zero-copy C/CUDA `Qwen4-35B-A3B` engine that:
1. Cuts resident `Qwen4-35B-A3B` + 20B Engram memory from **`56.03 GiB` (vLLM FP8)** down to **`~16.6 GiB` (QuaRot-RHT INT4, 100% resident)** or **`~14.8 GiB` (`MxMoE sens-i3`)** with **`0 MB` NVMe Engram** — achieving **100% co-resident execution alongside the unmodified `61.73 GiB` full-precision BF16 Base `MiniMax-H3` DiT + `10.26 GiB` full H3 VAEs (`88.6 GiB < 121.63 GiB`, `33 GiB` free headroom!)**.
2. Extracts **multi-layer `8,192`-dim 4-stream Hyper-Connection hidden states** (`L ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`) + `2,048`-dim final states directly via a zero-copy C/PyTorch API (extending the prior RHT-2048 prefill hidden-state tap API).
3. Accelerates both **prompt corpus / structured `x*` generation** (~`75–110+ tok/s` projected on GB10's `273 GB/s` unified memory vs `24.5 tok/s` on `72 GB/s` Intel Xe3) and **batched prefill feature extraction** (10k prompts in minutes).

---

## 1. Unified-Memory Budget Comparison on Dell GB10 (`121.63 GiB`)

| Configuration on Dell GB10 | Qwen4 Encoder RAM | Base H3 BF16 DiT | Full H3 Video+Audio VAEs | **Total Peak Weights** | Free Activation Headroom | Co-Resident? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Stock `Qwen3-VL-32B` (50L BF16) + Base H3 | `47.97 GiB` | `61.73 GiB` | `10.26 GiB` | `119.96 GiB` | `1.67 GiB` | ❌ Reloads every clip |
| vLLM `Qwen4-35B-A3B-FP8` (PLE in RAM) + Base H3 | `56.03 GiB` | `61.73 GiB` | `10.26 GiB` | `128.02 GiB` | `-6.39 GiB` | ❌ OOM |
| vLLM `Qwen4-35B-A3B-FP8` (PLE disk offload) + Base H3 | `35.15 GiB` | `61.73 GiB` | `10.26 GiB` | `107.14 GiB` | `14.49 GiB` | ⚠️ Tight w/ Python/CUDA |
| **`q4gb10` (QuaRot-RHT INT4 + 0-RAM NVMe Engram) + Base H3** | **`16.6 GiB`** | **`61.73 GiB`** | **`10.26 GiB`** | **`88.59 GiB`** | **`33.04 GiB`** | **✅ 100% Co-Resident!** |
| **`q4gb10` (`MxMoE sens-i3` + 0-RAM NVMe Engram) + Base H3** | **`14.8 GiB`** | **`61.73 GiB`** | **`10.26 GiB`** | **`86.79 GiB`** | **`34.84 GiB`** | **✅ 100% Co-Resident!** |
| **`q4gb10` (`sens-i3`) + Lossless AdaLN-Pruned Base H3 BF16** | **`14.8 GiB`** | **`37.46 GiB`** | **`5.41 GiB`** *(FP16)* | **`57.67 GiB`** | **`63.96 GiB`** | **✅ Massive Headroom!** |

*(Quality anchor from the prior RHT-2048 layout: QuaRot-RHT INT4 achieves **38/40 = 102.7%** and calibrated `MxMoE sens-i3` achieves **38/40 = 102.7% & 15.05 PPL** vs. full-precision `qwen/qwen4-35b-a3b` at 37/40.)*

---

## 2. Exact Porting Map (Prior RHT-2048 Layout → `iie-gb10`)

| Component | Prior RHT-2048 Reference Component | Target in `iie-gb10/` | Port Strategy |
| :--- | :--- | :--- | :--- |
| **Binary Weight Spec** | 4KB-aligned dense arena + RHT-INT4 expert records | `include/iie_format.h` | Keep exact 4KB-aligned dense arena + 1.508 MiB/expert INT4 records (`IIE_FLAG_EXP_RHT_2048`) + native FP16 dense weights! |
| **Zero-Download Packer** | RHT-2048 + 7-alpha MSE INT4 quantizer | `tools/pack_iie_gb10.py` + `tools/rht_quant_helper.c` | Pack **directly** from cached `${HF_HUB_CACHE:-~/.cache/huggingface/hub}/models--Qwen--Qwen4-35B-A3B-FP8` (33 safetensors shards!) into `.iie` + contiguous `.iie_engram` (native FP8 128 B/row) + `.iie_tok` — **zero GGUF download required!** |
| **Pure-C 248K BPE Tokenizer** | `tokenizer.c` / `tokenizer.h` | `src/tokenizer.c`, `src/tokenizer.h` | 100% portable C (`23.7M tok/s`); clean POSIX file I/O. |
| **0-RAM Async NVMe 20B Engram** | Async disk-backed PLE reader | `src/engram_nvme.c` | Linux **`pread()`** (16-way pthread pool) reading native `F8_E4M3` (128 B/row + global scale). Overlaps Layer 0 execution → `~0.00–0.1 ms` wait, `0 MB RAM`. |
| **CUDA `sm_121` Unified-Memory Kernels** | RHT-INT4 MoE + Hyper-Connection + GDN + QSA kernels | `src/gpu_cuda.cu` | Direct CUDA 13.0 `sm_121` implementation using **`cudaMallocManaged` / `cudaHostAllocMapped`** (zero-copy unified pool), `__dp4a()` for SWAR INT4, and **cuBLASLt** for batched prefill (`T = 64..512`, WY Chunkwise DeltaNet). |
| **Multi-Layer `8,192`-d Tap & Multimodal Hook** | Multi-layer hidden-state prefill API | `src/model_gb10.c`, `include/iie_api.h` | (1) `uint64_t tap_layer_mask` captures **`[T, 8192]` 4-stream HC states** at any layer subset (`{3, 11, 19, 23, 27, 31, 35, 39}`) + `[T, 2048]` post-mixer state in one prefill pass; (2) optional `const float* custom_embeds` (`[T, 2048]`) override so PyTorch can pass Qwen4's tiny `0.83 GiB` ViT embeddings inline for FL2VA/Ref2VA; (3) exposes `libiie_gb10.so` with a Python `ctypes` wrapper (`python/iie_gb10.py`). |

---

## 3. Verification Gate (Before Using `iie-gb10` in Paper Experiments)

To guarantee publication-grade numerical fidelity:
1. **Bit/Logit Parity Check:** Verify `iie-gb10` greedy decode and perplexity on the held-out PPL benchmark sample (`eval_ppl_sample.txt`) matches `15.05–15.32 PPL` and matches `vLLM Qwen4-35B-A3B-FP8` top-1 logits and **Layer-39 / Layer-31 `8,192`-dim HC hidden states** (requiring cosine `> 0.995` between `iie-gb10` and `vLLM-FP8` on reference prompts!).
2. **Quantization Ablation for the Paper:** Because our packer reads directly from the cached `Qwen4-35B-A3B-FP8` safetensors, we can benchmark **both** `q4gb10-i4` (`16.6 GiB`) and `q4gb10-fp8` (`35.2 GiB`) on identical prompts to measure whether QuaRot-RHT INT4 introduces any measurable conditioning drift vs. FP8 inside full-precision BF16 Base `MiniMax-H3`!
3. **Training Compatibility:**
   - **Stage 0, 1, 2A, 2B, 3A** (Frozen `Qwen4` + `ContextAdapter` + Unfrozen `798M` `TokenRefiner` + Asymmetric Subtext slots): `q4gb10` handles 100% of Qwen4 forward passes natively at bare-metal speed!
   - **Optional Stage 2C** (backprop into LoRA on Qwen4's 10 `full_attention` layers): Either add an optional PyTorch autograd path for the 10 QSA layers or evaluate whether Frozen `q4gb10` (`8,192`-d 4-stream HC + Unfrozen `TokenRefiner` + Subtext) already surpasses `Qwen3-VL-32B` without touching Qwen4 weights at all!
