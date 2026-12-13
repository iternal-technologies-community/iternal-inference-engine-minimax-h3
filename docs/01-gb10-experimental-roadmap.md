# Dell GB10 Experimental Roadmap: Full-Precision BF16 Base `MiniMaxAI/MiniMax-H3` Cross-Model Encoder Alignment

**Target Machine:** `gb10-node-1` (NVIDIA GB10 `sm_121`, `121.63 GiB` unified pool, `2.3 TiB` free NVMe)  
**Primary Generation Target:** **Full-Precision BF16 Base `MiniMaxAI/MiniMax-H3`** (`FL2VA/T2VA` 50-step dense SDPA, `guidance_scale=1.0`, full H3 Video+Audio VAE — cached under `${HF_HUB_CACHE:-~/.cache/huggingface/hub}/models--MiniMaxAI--MiniMax-H3`; optional `transformer_ref` 61.73 GiB for Ref2VA).  
**Key Live Constraint:** `qwen4-35b-a3b.service` currently occupies `~51 GiB` GPU + `8.7 GiB` RSS (`96/121 GiB` system memory used; `25 GiB` available). Phase 0A/0B/2/3 require pausing `qwen4-35b-a3b.service` during dedicated compute windows (`systemctl --user stop qwen4-35b-a3b`, restored afterwards); **Phase 1 alignment training (<12 GiB) can run EVEN WHILE `qwen4-35b-a3b.service` stays live!**

---

## 1. Controlled Candidate Matrix (Hero Models + Scientific Controls)

To cleanly isolate **(i) model size**, **(ii) tokenizer mismatch (`151K` vs `248K`)**, **(iii) hybrid Gated DeltaNet vs dense attention**, **(iv) MoE + PLE + 4-stream Hyper-Connections**, and **(v) cross-family generalization**, we organize candidates into a **lean Core Set (already on disk or tiny download)** and an **Extended Paper Matrix**:

| Role in Paper | Model (`HF Repo ID`) | On GB10 Disk? | Tokenizer | Arch / Width | Resident RAM (w/o `lm_head`) | Co-Resident w/ Full BF16 Base H3 DiT (`61.73 GiB`)? |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Teacher Baseline** | `Qwen/Qwen3-VL-32B-Instruct` (Layer 50) | **YES** | 151K (1:1) | 64L Dense GQA, `d=5120`, 27L DeepStack ViT | `47.97 GiB` BF16 | ❌ (`119.4G` w/ VAEs; ✅ `90.8G` w/ AdaLN pruning) |
| **Hero #1 (Smarter + Hybrid MoE + 8,192 HC)** | **`Qwen/Qwen4-35B-A3B-FP8`** | **YES** | 248K (cross) | 40L 3:1 GDN+QSA MoE (`256E/8A`), **`4×2048=8192` HC**, 20B PLE, 27L ViT | **`35.15 GiB`** (NVMe PLE offload) / `~26.8G` @ L30 | **✅ YES (`96.9 GiB` unmodified DiT; `82.3 GiB` w/ AdaLN pruning!)** |
| **Hero #2 (Exact 64L/d=5120 Dense Hybrid)** | **`Qwen/Qwen3.8-27B`** (FP8 / BF16) | **YES** (NVFP4/Q8; pull FP8 if desired) | 248K (cross) | 64L 3:1 GDN+Full Dense, **`d=5120`**, 27L ViT | `28.75 GiB` FP8 / `51.75 GiB` BF16 | **✅ YES in FP8 (`100.2 GiB`)** / ✅ BF16 w/ AdaLN pruning (`94.6 GiB`) |
| **Control #1 (Same-Tokenizer Efficiency)** | **`Qwen/Qwen3-VL-8B-Instruct`** (BF16) | Pull (`16.3 GiB`) | **151K (1:1)** | 36L Dense GQA, `d=4096`, **27L DeepStack ViT** | **`16.33 GiB`** BF16 | **✅ YES (`87.8 GiB` unmodified DiT!)** |
| **Control #2 (Sweet-Spot Compact Hybrid)** | **`Qwen/Qwen3.5-9B`** (BF16) | Pull (`18.0 GiB`) | 248K (cross) | 32L 3:1 GDN+Full Dense, `d=4096`, 27L ViT | **`17.98 GiB`** BF16 | **✅ YES (`89.4 GiB` unmodified DiT!)** |
| **Control #3 (No-PLE MoE Ablation vs Qwen4)** | `Qwen/Qwen3.6-35B-A3B-FP8` *(optional)* | Pull (`34.9 GiB`) | 248K (cross) | 40L 3:1 GDN+Full MoE (`256E/8A`), `d=2048`, **no PLE, no HC** | `34.89 GiB` FP8 | **✅ YES (`106.3 GiB` / `77.8 GiB` pruned)** |
| **Control #4 (Cross-Family Peer)** | `google/gemma-4-12B-it` *(optional)* | Pull (`22.3 GiB`) | 262K SP | 48L Dense, `d=3840`, 48px ViT | `22.28 GiB` BF16 | **✅ YES (`93.7 GiB`)** |

> **Fastest Zero-Download Start:** Notice that **Teacher (`Qwen3-VL-32B-Instruct`)**, **Hero #1 (`Qwen4-35B-A3B-FP8`)**, and **Full-Precision BF16 Base `MiniMax-H3`** are **ALREADY 100% ON DISK ON THE GB10 RIGHT NOW**! We can execute Phase 0 and Phase 1 on `Qwen3-VL-32B → Qwen4-35B-A3B-FP8` with **zero downloads**!

---

## 2. Stratified Prompt & Multimodal Calibration Corpus (`N = 10,000` Core / `50,000` Full)

Grounded in `Trans-LoRA` (`2405.17258` §4.3), `Thinking in Different Spaces` (`2603.20406`), `ClipProj v3.1`, `DistillT5` (`2503.19897`), and `Scaling Text Conditioning` (`2607.29679`), generic web prose (C4/Wikipedia) causes catastrophic OOD collapse. We synthesize a **domain-exact Audio-Video Prompt Corpus** $\mathcal{D}_{\text{prompt}}$ using live `Qwen4-35B-A3B` (`http://127.0.0.1:8080/v1`, **available right now without touching any service!**):

| Bucket | Share | Exact Purpose & Critical Invariants |
| :--- | :---: | :--- |
| **1. Structured H3-Format Cinematic T2VA** | 30% | Official 3-field H3 schema (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`), camera moves, lighting, fluid/rigid physics, 15–300 words. |
| **2. Spoken Dialogue & Multilingual Audio (`<d>...</d>`)** | 25% | Explicit `<d>...</d>`, `<|cutoff|>`, `<|lyrics_start|>...<|lyrics_end|>`, `<|caption_start|>...<|caption_end|>` control tokens balanced across H3's 11 supported dialogue languages (EN, ZH, ES, FR, DE, IT, JA, KO, PT, RU, AR). |
| **3. Terse / Ambiguous / Implicit-Physics Prompts + Structured `x*` Pairs** | 20% | Paired $(x_{\text{raw}}, x^*_{\text{structured}})$ for **Stage 3 Asymmetric Subtext Distillation**: short ambiguous user prompts paired with high-GPG/ED structured audiovisual physical/acoustic specifications (no literary fluff!). |
| **4. Compositional Binding, Counting, Spatial & Negation** | 15% | Multi-object attribute binding, exact counts, spatial left/right/behind relations, temporal event ordering (mirroring T2V-CompBench / VBench-2.0). |
| **5. Quoted On-Screen Typography / OCR & Short Prompts (3–10 words)** | 10% | Explicit quoted text on signs/screens/clothing (`DistillT5` OCR cliff protection) + ultra-short prompts (`3–10` tokens) to prevent Token-0 sink and short-prompt attention imbalance. |
| **6. Vision-Conditioned FL2VA Pairs (`N = 1,000` images)** | Separate split | `<Picture 1>: <|vision_start|><|image_pad|>...<|vision_end|>` + prompt pairs (filtering visual attention sinks `tok_rms > 40`) to solve the Qwen4 DeepStack `[8, 16, 24]` vision gap! |

**Held-Out Evaluation Suite (`N = 120` fixed prompts, NEVER seen during training):**
- `30` VBench / VBench-2.0 prompts, `20` T2V-CompBench (counting/spatial/physics), `20` JavisBench-mini / `<d>...</d>` multilingual spoken-dialogue & AV-Sync prompts, `15` quoted-OCR prompts, `20` terse/implicit-reasoning prompts (for measuring **Teacher-Ceiling Breaking**!), and `15` FL2VA first-frame image-to-video prompts.

---

## 3. Phased Execution Plan on the Dell GB10

### Phase 0: Diagnostic Geometry Probes & Offline Feature Caching (Week 1)
**Goal:** Quantify cross-architecture prompt-journey geometry *before* training a single weight, establish our clean full-precision BF16 Base H3 reference renders, and cache all teacher/student representations to NVMe (`2.3 TiB` free).

1. **Step 0.1 — Generate $\mathcal{D}_{\text{prompt}}$ (`10k` core + `120` held-out) via Live `:8080` Qwen4 API**
   - Runs **immediately** while `qwen4-35b-a3b.service` is live; zero GB10 disruption (~15–25 min).
2. **Step 0.2 — Extract Standalone `context_embedder` + `token_refiner` (`1.487 GiB` BF16)**
   - Read-only slice from Base `MiniMax-H3/transformer` shards `00001` & `00014` via `safetensors.safe_open` into `./artifacts/h3_frontend_bf16.safetensors` (`1.49 GiB`). Also extract Block-0 text attention weights (`transformer_blocks.0.attn.to_{q,k,v,out}`, `norm1`, `norm_q`, `norm_k` ≈ `~300 MiB`) for **Block-0 Length-Agnostic Attention-Output Invariance**!
3. **Step 0.3 — Maintenance Window A (Pause `qwen4-35b-a3b.service`, ~45–60 min): Cache Teacher `Qwen3-VL-32B` Features + Layer-Journey Probe**
   - Load `Qwen3-VL-32B` (50L, `47.97 GiB` BF16) ONCE via adapted `preprocess_minimax_h3_overfit.py`.
   - For **256 diagnostic prompts**, save multi-layer trajectories (`L ∈ {8, 16, 24, 32, 40, 46, 50}`) to compute our publishable **Prompt-Journey Geometry Diagnostic** (permutation-calibrated `mKNN`, non-BOS mean pooling, channel norm/anisotropy profile, exact Token-0 Attention Sink vector $\mathbf{s}_0$, and exact `<d>...</d>` delimiter signatures!).
   - For all **`10k` prompts** (plus structured `x*` rewrites for the `2k` Subtext subset), save exact Layer-50 hidden states $H_{\text{src}}^{(50)}$ (`bf16`) AND precompute post-refiner targets $C_{\text{src}} = \text{TokenRefiner}(\text{ContextEmbedder}(H_{\text{src}}^{(50)}))$ (`~15–25 GiB` on NVMe). Unload teacher completely!
4. **Step 0.4 — Maintenance Window B (~35–45 min): Cache `Qwen4-35B-A3B-FP8` Multi-Layer `8,192`-Dim HC + `2,048`-Dim Features**
   - Run our offline hook script inside the existing local `vllm/vllm-openai:nightly` image (Path A from Track 6: native `sm_121` FP8 + `Qwen4ExpPLEDiskOffloadEmbedding` = `35.15 GiB` RAM!).
   - Hook **both** the **8,192-dim 4-stream HC states** (materialized after delayed `mlp_hyper_connection.combine`) AND the **2,048-dim collapsed states** across post-`full_attention` layers `L ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}` (+ post-`hyper_connection_mixer` final `2048`-d) AND Qwen4's ViT blocks `[8, 16, 24]` on the `1k` FL2VA images!
   - **Kill-Gate Diagnostic #0:** Run permutation-calibrated `mKNN` + Procrustes/Ridge probe comparing `8,192`-dim HC vs `2,048`-dim collapsed vs layer depth `{3..39}` against `Qwen3-VL-32B` Layer 50. **Success criterion:** Verify whether `8,192`-dim post-`full_attention` beats collapsed `2,048`-dim on both `mKNN` and post-`TokenRefiner` cosine!
5. **Step 0.5 — Maintenance Window C (Overnight Batch): Generate Full-Precision BF16 Base H3 Ground-Truth Reference Videos**
   - Using phase-batched execution (load 61.73 GiB Base H3 DiT ONCE → run all prompts → load full H3 Video+Audio VAE ONCE → decode all clips; **always full H3 VAE, never TAEH3!**):
     - Render **`30` core diagnostic eval clips** at `832×480`, `124 frames`, **50 steps**, full-precision BF16 Base H3 (`~7–10 hours` total overnight; or 25-step fast preview first in ~3.5 hours, 50-step for paper baselines) using BOTH `Qwen3-VL-32B(x_raw)` AND `Qwen3-VL-32B(x*_rewritten)` (giving us BOTH the baseline floor AND the explicit-rewriter upper bound!).

---

### Phase 1: Zero-DiT-VRAM Standalone Alignment & Architecture Ablations (Week 2)
**Memory footprint:** **`<12 GiB` GPU/RAM** — **runs at ANY time, even concurrently with live `qwen4-35b-a3b.service`!**  
**Training time per ablation run (`10k` prompts):** **`~10–30 minutes`** on GB10!

We run a **clean, publishable ablation matrix** on the cached features + standalone `1.487 GiB` `context_embedder` + `token_refiner` + Block-0 text attention weights:

1. **Ablation 1A — Input Representation (`Prompt Journey` & Hyper-Connections):**
   - Single-layer collapsed `2,048`-d (L39 post-mixer) *(reproduces naive baseline)*
   - 10-layer collapsed `2,048`-d *(reproduces `Alissonerdx/TE-PK` input)*
   - **Ours (Hero):** Multi-layer post-`full_attention` **4-stream `8,192`-dim Hyper-Connections** (`L ∈ {3, 11, 19, 23, 27, 31, 35, 39}`, including post-PLE Layer `3` for speech/phonetics) with learned static per-layer LayerNorm weighting + 4-stream gated aggregator (`LTX-2` + `GRAN-TED` style, frozen before Stage 2!).
2. **Ablation 1B — Cross-Tokenizer Supervision (`151K → 248K`):**
   - `forced_qwen_seg` (re-tokenize each Qwen3 piece, `Alissonerdx` baseline)
   - **`StepAlign` UTF-8 Byte-Clock (`2611.39489`) + `SRA` Center-of-Mass (`2605.01205`)** on native Qwen4 tokenization (zero inference overhead!)
   - **+ Block-0 DiT Length-Agnostic Attention-Output Invariance** $\|\operatorname{Attn}(Q, K(\hat{c}_t), V(\hat{c}_t)) - \operatorname{Attn}(Q, K(c_s), V(c_s))\|_F^2$!
3. **Ablation 1C — Bridge Architecture & Loss Function:**
   - Rigid Orthogonal Procrustes vs. Spread-Restored Ridge vs. **Procrustes-Initialized Wide Residual SwiGLU `ContextAdapter` (`~180M`)** vs. Q-Former Resampler *(negative control verifying `TRACE-Edit` collapse!)*.
   - Raw Layer-50 MSE *(negative control)* vs. **Mean-Centered Cosine (`2611.38550`) + Exact Target-Norm + Token-0 Sink + `<d>...</d>` Special-Token Anchoring + Frozen-Reader (`token_refiner`) Backprop (`2607.03572`)**!
4. **Ablation 1D — End-to-End Full-Precision BF16 Base H3 Render Check (Stage 1 Kill-Gate):**
   - Inject the winning Phase 1 bridge's conditioning directly into **frozen, unmodified 50-step BF16 Base `MiniMax-H3`** on our `30` core eval clips and compare side-by-side against native `Qwen3-VL-32B` on **VBench, T2V-CompBench, Whisper WER on `<d>...</d>`, CLAP/AV-Sync, and OCR**!
   - **Kill-Gate #1:** Verify that Stage 1 (zero DiT training, zero videos!) cleanly preserves visual fidelity, spoken dialogue intelligibility, and zero short-prompt collapse, AND beats the `2,048`-d collapsed baseline!

---

### Phase 2: Generative DiT Alignment — Unfreezing `TokenRefiner`, Early Blocks `0..3` & Safe Hybrid Qwen4 LoRA (Week 3)
**Goal:** Close the remaining Alignment–Causality Gap (`95% → 99%+` parity with `Qwen3-VL-32B`) on full-precision BF16 Base H3 **without real training videos**, AND test Borobia et al.'s (`arXiv:2604.22127`) hybrid LoRA placement law at 35B MoE scale!

**Memory Budget (Maintenance Window, `qwen4-35b-a3b.service` paused):**
- **Stage 2A — Early-Block 3-Hop Alignment (`NanoFLUX` `2602.06879` + `Implicit Semantic Registers` `2607.19139`):**
  - Load **ONLY `context_embedder` + `token_refiner` + Blocks `0..3`** of Base `MiniMax-H3` (`1.49 + 4 × 1.23 = 6.4 GiB` BF16!!).
  - Backprop through frozen Blocks `0..3` to match exact teacher video+audio hidden states $(h_{\text{vid}}^{(0..3)}, h_{\text{aud}}^{(0..3)})$ on `1,000–2,000` cached noisy latents (from 500–1,000 H3 teacher-synthesized video+audio clips).
  - **HUGE SYSTEMS WIN:** Runs in **`<15 GiB` RAM** (even alongside live Qwen4 or a live 35B student!) and is **12× faster than 50-block backprop** AND **100% tokenizer-length-invariant**, directly calibrating H3's 3D RoPE offset `t_origin = float(L_tgt)`!
- **Stage 2B — Full 50-Block BF16 Base H3 Flow-Matching Velocity Distillation + Unfrozen `TokenRefiner`:**
  - Load frozen 50-block full-precision BF16 Base H3 (`61.73 GiB`, zero DiT gradients/Adam!) with full activation checkpointing; unfreeze ONLY `ContextAdapter` (`~180M`) + 2-layer `token_refiner` (`798M`) ≈ `~1.0B` trainable params (`~6 GiB` 8-bit AdamW) + `~18–22 GiB` checkpointed 480p activations → **`~86–90 GiB` peak < `121.63 GiB`**!
  - Sample shifted timesteps ($s_v = \frac{12u}{1+11u}$, $s_a = \frac{3u}{1+2u}$ verbatim from `train/models/minimax_h3/minimax_h3.py`) on cached teacher-synthesized clean latents, minimizing **gradient-balanced video + audio single-step velocity MSE**:
    $$\mathcal{L}_{\text{vel}} = \bigl\| v_\theta^{\text{vid}}(z_t, t, c_{\text{new}}) - v_\theta^{\text{vid}}(z_t, t, c_{\text{src}}) \bigr\|_2^2 + \lambda_{\text{aud}} \bigl\| v_\theta^{\text{aud}}(z_t, t, c_{\text{new}}) - v_\theta^{\text{aud}}(z_t, t, c_{\text{src}}) \bigr\|_2^2$$
- **Stage 2C — Safe Hybrid LoRA Placement Ablation on `Qwen4-35B-A3B` (Testing `arXiv:2604.22127` at 35B MoE Scale!):**
  - Compare: (i) **Frozen Qwen4 + Bridge + Unfrozen `TokenRefiner`** vs. (ii) **Full-Attention-Only LoRA** (rank 32 strictly on the 10 `full_attention` layers `{3,7,...,39}.self_attn.{q,k,v,o}_proj`, all 30 `linear_attention` layers strictly FROZEN) vs. (iii) **All-Layer Late LoRA (L30–39 including GDN, reproducing `Alissonerdx`)** vs. (iv) **Full-Attention + `shared_expert` LoRA**.
- **Stage 2D — Vision Subspace DeepStack Fix (FL2VA):**
  - Train a lightweight DeepStack-emulating visual bridge tapping Qwen4's 27-layer ViT blocks `[8, 16, 24]` (filtering visual sinks `tok_rms > 40`) supervised through frozen `token_refiner` + Blocks `0..3` on `1k` FL2VA first-frame pairs — testing whether it breaks `Alissonerdx`'s `cos = 0.747` / camera-anchoring failure!

---

### Phase 3: Breaking the `Qwen3-VL-32B` Intelligence Ceiling on a 100% Frozen Full-Precision BF16 DiT (Week 4)
**The Crown-Jewel Scientific Experiment of the Paper!**

1. **Experiment 3A — Asymmetric Cross-Encoder Audio-Visual Subtext Distillation (Zero Real Videos!):**
   - **Input to Student (`Qwen4-35B-A3B`):** Raw terse / ambiguous / physics-implicit prompt $x_{\text{raw}}$ + **`K = 64` unmasked learnable Subtext slots** appended to the conditioning sequence (matching `Subtext`, `arXiv:2611.38550`).
   - **Target from Teacher (`Qwen3-VL-32B` + Frozen BF16 Base H3 DiT):** Single-step video+audio velocity $v_\theta(z_t, t, c_{\text{Qwen3VL}}(x^*_{\text{structured}}))$ + mean-centered Hungarian set-matching loss between the `K = 64` Subtext slots and newly inferred content tokens in $x^*_{\text{structured}}$ (where $x^*_{\text{structured}}$ is a high-GPG/ED structured audiovisual physical+acoustic specification generated offline by `Qwen4-35B-A3B`!).
   - **4-Way Scientific Comparison on the `20` Held-Out Reasoning/Physics/Compositional Prompts (All on Identical Frozen 50-Step BF16 Base H3 DiT!):**
     1. Native `Qwen3-VL-32B(x_raw)` *(Original MiniMax-H3 Baseline)*
     2. Symmetric Aligned `Qwen4-35B-A3B(x_raw)` *(Phase 2 Efficiency-Parity Model)*
     3. **Asymmetric Subtext `Qwen4-35B-A3B(x_raw)` *(Ours — Single-Pass Zero-Latency Ceiling-Breaker!)***
     4. Explicit Test-Time CoT Ceiling: `Qwen3-VL-32B(x*_rewritten)` AND `Subtext-Qwen4(x*_rewritten)` *(Testing additive stacking!)*
2. **Experiment 3B — Optional Decoupled `DiffusionOPSD` (`arXiv:2608.24646`) Self-Reward Polish (0% DiT Weights Touched!):**
   - If Experiment 3A succeeds and compute allows, run 1–2 rounds of decoupled `DiffusionOPSD` updating ONLY `Qwen4` full-attn LoRA + `ContextAdapter` + `TokenRefiner` driven by `Qwen4-VL`'s own zero-shot `Self-SpectraReward` (`arXiv:2607.11886`) + AV-Sync + frozen H3 mid-layer physics probe (`arXiv:2603.14294`).
3. **Experiment 3C — GB10 Unified-Memory Systems & Latency Benchmark:**
   - Measure end-to-end cold and warm wall-clock latency, peak unified RAM, and throughput on `gb10-node-1` comparing:
     - Stock `Qwen3-VL-32B` BF16 (`47.97G`) + Base H3 BF16 (`61.73G`) *(stage-reloading required)*
     - `Qwen3-VL-8B` BF16 (`16.33G`) + Base H3 BF16 (`61.73G`) *(100% co-resident, `87.8 GiB`)*
     - **`Qwen4-35B-A3B-FP8` (NVMe PLE offload, `35.15G`) + Base H3 BF16 (`61.73G`)** *(100% co-resident unmodified DiT, `96.9 GiB`!)*
     - **`Qwen4-35B-A3B-FP8` (`35.15G`) + Lossless AdaLN-Pruned Base H3 BF16 (`37.46G`) + Full VAEs (`9.7G`)** *(entire pipeline 100% co-resident at `82.3 GiB`, zero weight reloads!)*
4. **Experiment 3D — Cross-DiT Generality Check (Optional, High-Impact for NeurIPS/CVPR):**
   - Re-run the exact same `HyperStream-Journey` + `Subtext` recipe on Apache-2.0 **`Efficient-Large-Model/SANA-Video_2.5`** (16B joint AV DiT natively conditioned on `Qwen3-VL-4B`, `arXiv:2611.37711`) to prove our method generalizes across Audio-Video DiTs AND provides a 100% Apache-2.0 reproducible open artifact suite!

---

## 4. Operational Hygiene on `gb10-node-1`

- **Never** run an unfiltered `hf download MiniMaxAI/MiniMax-H3` (it duplicates 473 GiB across `FL2VA/` and `Ref2VA/`!). Everything for full-precision BF16 Base H3 T2VA/FL2VA is **already complete on disk** (`0 bytes` needed!). Only if we explicitly want Ref2VA later: `--include "transformer_ref/*"` (`61.73 GiB`, ~1 min over 10GbE once `enP7s7` is wired, vs ~4.8 h on Wi-Fi).
- **Never** use `pip install` inside `~/fasth3-spark/FastVideo/.venv` (breaks `sm_121` cubin routing); use `uv` or a dedicated `./.venv`.
- **Always** pause `qwen4-35b-a3b.service` cleanly before >20 GiB jobs and restore it cleanly afterwards (`systemctl --user start qwen4-35b-a3b`).
- **Always** evaluate paper metrics using the **full H3 Video & Audio VAEs** (never TAEH3, which drops 38–43% fine detail).
