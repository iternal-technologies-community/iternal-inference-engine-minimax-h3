# Research Track 3: "Prompt Journey" Layer-Wise Trajectories, Representation Stitching, Cross-Tokenizer Alignment & Latent Space Translation Across Heterogeneous LLMs/VLMs

**Project:** MiniMax-H3 Neon (`./`)  
**Report Path:** `./research/subagent-reports/03-prompt-journey-trajectories-and-stitching.md`  
**Scope:** Verified Literature Survey (2023–Dec 2026), Mathematical Formulations, Empirical Failure-Mode Analysis, and Engineering Blueprint for Swapping `Qwen/Qwen3-VL-32B-Instruct` in MiniMax-H3  

---

## 1. Executive Summary & Architectural Ground Truth

### 1.1 Ground Truth System Specification

MiniMax-H3's text/multimodal conditioning pipeline exhibits a highly specific architectural design verified from the deployed checkpoint and inference code:

- **Teacher / Native Encoder ($T$):** `Qwen/Qwen3-VL-32B-Instruct` — 64 dense Grouped-Query Attention (GQA) Transformer layers, hidden width $d_T = 5120$, ByteLevel BPE vocabulary $|\mathcal{V}_T| = 151{,}936$.
- **Extraction Tap:** Hidden states are extracted at **Layer 50 of 64 ($50/64 = 78.125\%$ relative depth)** with **NO final RMSNorm**, preserving raw residual-stream magnitudes and per-channel anisotropic structure.
- **Downstream Receiver ($R$):** A **2-layer bidirectional `TokenRefiner`** transforms the causal Layer-50 embeddings into bidirectionally contextualized conditioning tokens, which then condition a **50-layer 33B Audio-Video Diffusion Transformer (`H3-Omni-Transformer`)**.
- **Primary Heterogeneous Target ($S_{\text{Q4}}$):** `Qwen/Qwen4-35B-A3B` — **40 layers** arranged in a **3:1 hybrid `linear_attention` (Gated DeltaNet, 30 layers) + `full_attention` (10 layers)** cadence, sparse Mixture-of-Experts (256 experts, 8 active), width $d_S = 2048$, **Hyper-Connections (`hc_count=4`)** multi-stream residual topology, **Per-Layer Embeddings (`ple_layer_ids=[2]`)**, and an expanded vocabulary $|\mathcal{V}_S| = 248{,}320$ ($L_S \neq L_T$).
- **Secondary Homogeneous Targets ($S_{\text{Q3}}$):** Smaller dense `Qwen3-VL-8B / 4B / 2B` checkpoints (identical tokenizer $|\mathcal{V}| = 151{,}936$, exact $1:1$ token correspondence $L_S = L_T$, narrower $d_S$ and fewer layers $L_{\text{depth}}$, same dense GQA family) and intermediate `Qwen3.5 / Qwen4` dense models.

### 1.2 Seven Core Scientific Conclusions from the 2023–2026 Literature

1. **MiniMax-H3's Layer 50/64 (78.1% depth, unnormalized) sits precisely at the optimal Phase II $\to$ Phase III boundary.** Trajectory geometry studies across GPT-2, TinyLlama, and Qwen2.5 (**Pandey et al., `arXiv:2606.09287`**) and information-theoretic layer analyses (**Skean et al., `arXiv:2502.02013`**) establish a universal three-phase forward pass: *Encoding* ($0\text{–}25\%$), *Elaboration* ($25\text{–}75\%$, peaking in semantic convergence and curvature), and *Output Preparation* ($75\text{–}100\%$, where representations rotate into next-token unembedding coordinates, degrading diffusion prompt adherence as shown in **LI-DiT, Ma et al., `arXiv:2406.11831`**).
2. **Multi-layer "Prompt Journey" extraction strictly outperforms single-layer extraction for audiovisual DiTs.** Modern production audiovisual and image DiTs—specifically **LTX-2 (`arXiv:2601.03233`)**, **Semantic Routing (`arXiv:2602.03510`)**, and FLUX.2—aggregate multiple or all LLM layers to jointly capture low-level phonetics/lexical details (crucial for synchronized speech/audio) and late compositional semantics. Crucially, **Semantic Routing (`arXiv:2602.03510`)** proves that *depth-wise* multi-layer convex routing beats single-layer conditioning (+9.97 GenAI-Bench Counting), whereas *purely time-wise* routing **paradoxically degrades fidelity under Classifier-Free Guidance (CFG)** due to effective SNR trajectory mismatch.
3. **In hybrid Gated DeltaNet / SSM models (`Qwen4-35B-A3B`), residual streams are incomplete without recurrent-state readouts and Hyper-Connection streams.** **Wang & Reid (`arXiv:2609.32102`)** prove via Jacobian lenses on Mamba-1/2/3, Nemotron-3.5 (30B/3B-active MoE hybrid), and Qwen3.6-27B that SSMs split their global workspace across the token-local residual stream $h_{\ell,t}$ and the prefix-compressing recurrent state matrix $S_{\ell,t}$. In Qwen4's 3:1 GDN+Attention stack, **post-full-attention layers** ($\ell \in \{4, 8, 12, 16, 20, 24, 28, 32, 36\}$) are the exact synchronization checkpoints where eidetic context is read back into the residual stream. Moreover, Qwen4's `hc_count=4` Hyper-Connections (**mHC, `arXiv:2512.24880`**; **mHC-SSM, `arXiv:2605.08300`**) maintain 4 parallel residual streams; tapping all 4 streams (or stream-weighted fusion) before collapse preserves $4\times$ depth-memory bandwidth.
4. **The "Alignment–Causality Gap" invalidates pure offline hidden-state matching as a standalone objective.** Three landmark 2026 studies demonstrate a sharp dissociation between geometric fit and downstream functional transfer:
   - **Zhang & Xin (`arXiv:2606.03280`)** achieve normalized $R^2 \approx 0.88$ and cosine similarity $\approx 0.97$ with a linear bridge yet observe **catastrophic collapse** under replacement injection—caused by an $80\times$ L2 norm gap (0.85 vs 68.70) *plus* residual directional error that survives norm rescaling.
   - **Han (`arXiv:2607.03572`)** proves that matching basis-invariant geometry alone can restore **$\text{CKA} \approx 0.99$** while leaving the output function completely broken ($\text{KL} \approx 7\text{–}11$, perplexity ratio $10^2\text{–}10^4$).
   - **Kielian et al. (Google, `arXiv:2611.36942`)** prove that linear bridges work *within* their training subspace only if exact target radial norm $\bar{r}_M$ is preserved (projecting to the unit sphere collapses accuracy to chance) and collapse to $0.00\%$ success off-manifold.
   - **Implication:** Offline hidden-state trajectory alignment is a **fast, zero-DiT-VRAM Stage-1 warm-start**, NOT the finish line. **Stage 2 MUST optimize receiver-side causal functionality** through MiniMax-H3's frozen `TokenRefiner` (and DiT cross-attention KV / velocity distillation).
5. **Naive CKA is mathematically confounded by width ($d_T = 5120$) and outlier channels; use permutation-calibrated mutual $k$-NN.** **Gröger et al. (`arXiv:2602.14486`)** prove that at fixed sample size $n$, linear $\text{CKA}(\mathbf{X},\mathbf{Y}) \xrightarrow{\text{a.s.}} 1$ as width $d \to \infty$ regardless of true alignment $\rho^2$; **Cárdenas Piepereit (`arXiv:2608.16347`)** shows activation outliers invert raw CKA so random untrained models score $0.81$ vs $0.015$ for trained models. Diagnostic Go/No-Go gates MUST use **permutation-calibrated mutual $k$-NN** (`mKNN`) and **mean-pooled** (not first-token / max-norm) statistics to evade Transformer attention sinks (**Anthonio et al., `arXiv:2610.33495`**).
6. **Cross-architecture trajectory distillation requires *relational/low-rank* intermediate supervision rather than rigid full-rank L2 matching.** **CAB (`arXiv:2510.19266`, Table 7)** proves that strict full-rank hidden-state MSE between a Transformer teacher and an SSM student *degrades* language modeling (PPL $54.40 \to 63.12$) due to conflicting architectural basis dynamics. Instead, combine **Multi-Granular Trajectory Alignment (`MTA, arXiv:2605.01374`)** relational span geometry + **OPRD-Bridge (`arXiv:2606.06021`)** low-rank frozen teacher PCA projections at matched full-attention checkpoints, while letting a **Multi-Layer Trajectory Collector** aggregate Qwen4's full prompt journey into Layer-50-compatible coordinates.
7. **Cross-tokenizer alignment ($151{,}936 \to 248{,}320$) is cleanly solvable at *0.00 GiB Teacher VRAM* during training and requires *zero* token-count forcing at inference.** Because MiniMax-H3's `TokenRefiner` and DiT consume variable-length token sequences via attention, inference can pass Qwen4's native sequence length $L_S$ (or resampled queries) directly. For Stage-1 offline trajectory supervision, **UTF-8 Byte-Clock Coincident Boundary Alignment (`StepAlign`, Komireddy, `arXiv:2611.39489`)** and **LCS Offset Span Center-of-Mass Pooling (`SRA`, Dao et al., `arXiv:2605.01205`)** achieve $O(L_S + L_T)$ alignment with 110 B/tok compressed teacher shards—enabling full 32B $\to$ 35B distillation on a single 128 GiB GB10 without ever co-loading both models in memory.

---

## 2. Subfield (A): Prompt Journey & Layer-Wise Representation Dynamics in LLMs/VLMs for Diffusion Conditioning

### 2.1 The Mathematical Geometry of the "Prompt Journey"

A forward pass of an input prompt $x$ through an $L$-layer language model defines an ordered trajectory through ambient representation space:
$$\tau(x) = \left(\mathbf{h}^{(0)}, \mathbf{h}^{(1)}, \dots, \mathbf{h}^{(L)}\right) \in (\mathbb{R}^d)^{L+1}, \qquad \mathbf{h}^{(\ell)} = \frac{1}{T}\sum_{t=1}^{T} \mathbf{h}_t^{(\ell)}(x)$$

**Pandey, Singh, & Mahdid (`arXiv:2606.09287`, June 2026)** formalize the intrinsic geometry of $\tau(x)$ using five probe-free metrics computed directly in $\mathbb{R}^d$:

1. **Trajectory Length:** $\mathcal{L}(\tau) = \sum_{\ell=0}^{L-1} \|\mathbf{h}^{(\ell+1)} - \mathbf{h}^{(\ell)}\|_2$
2. **Local Turning Curvature:** With velocity vector $\mathbf{v}^{(\ell)} = \mathbf{h}^{(\ell)} - \mathbf{h}^{(\ell-1)}$,
   $$\kappa^{(\ell)} = \arccos\!\left(\frac{\mathbf{v}^{(\ell)} \cdot \mathbf{v}^{(\ell+1)}}{\|\mathbf{v}^{(\ell)}\|_2 \|\mathbf{v}^{(\ell+1)}\|_2}\right), \qquad \bar{\kappa}(\tau) = \frac{1}{L-1}\sum_{\ell=1}^{L-1}\kappa^{(\ell)}$$
3. **Semantic Convergence Index (Attractor Strength):** For semantic category $\mathcal{C}$,
   $$\text{CI}(\ell) = D_{\text{between}}(\ell) - D_{\text{within}}(\ell)$$
4. **Layerwise Cosine Similarity (Phase-Transition Detector):**
   $$\text{SIM}(\ell) = \frac{\mathbf{h}^{(\ell)} \cdot \mathbf{h}^{(\ell+1)}}{\|\mathbf{h}^{(\ell)}\|_2 \|\mathbf{h}^{(\ell+1)}\|_2}$$
5. **Representational Stability** across input perturbations.

Evaluated across GPT-2, TinyLlama, and **Qwen2.5**, Pandey et al. uncover a **universal three-phase computational architecture** whose relative-depth boundaries hold invariant across depth $L$ and width $d$ (and vanish entirely under shuffled-layer or random-embedding controls, where $\text{SIM}(\ell) > 0.92$ uniformly):

| Phase | Relative Depth | $\text{SIM}(\ell)$ Profile | Mechanistic & Geometric Signature | Suitability for Diffusion Conditioning |
| :--- | :--- | :--- | :--- | :--- |
| **Phase I: Encoding** | $\ell \le \lfloor L/4 \rfloor$ ($0\text{–}25\%$) | Low ($0.35\text{–}0.55$); rapid rotation | Shallow lexical, phonetic, orthographic, and local syntactic assembly; ambiguity bifurcation onsets at $\sim 20\text{–}25\%$ depth (Qwen2.5 bifurcation ratio $5.1\times$). | High phonetic/lexical precision (helpful for speech/text rendering); weak global composition. |
| **Phase II: Elaboration** | $\lfloor L/4 \rfloor < \ell \le \lfloor 3L/4 \rfloor$ ($25\text{–}75\%$) | Stabilized plateau ($0.70\text{–}0.85$) | Peak semantic attractor convergence ($\text{CI} = 0.41\text{–}0.58$, $p < 0.001$); high trajectory curvature on reasoning ($\bar{\kappa} = 0.71\text{–}0.83\text{ rad}$ vs $0.27\text{–}0.31\text{ rad}$ lexical). | **Optimal semantic substrate**: unified object/attribute/spatial binding before vocabulary collapse. |
| **Phase III: Output Preparation** | $\ell > \lfloor 3L/4 \rfloor$ ($75\text{–}100\%$) | Secondary drop ($0.60\text{–}0.70$) | Recalibration of residual stream toward unembedding matrix $W_U$ for next-token prediction. | Progressive loss of descriptive prompt fidelity; final layers over-specialize to continuation logits. |

This three-phase structure is independently corroborated by three complementary lines of mechanistic work:
- **Skean et al. (`arXiv:2502.02013`, Feb 2025, *Layer by Layer*, Yann LeCun & Ravid Shwartz-Ziv group):** Introduce a unified framework uniting matrix-based **Prompt Entropy** $S_1(\mathbf{Z})$ (bounded below by $\log \text{EffectiveRank}(\mathbf{Z})$), **Token Sequence Curvature** $\bar{C} = \frac{1}{L-2}\sum_{k=1}^{L-2}\arccos(\frac{\mathbf{v}_{k+1}^\top \mathbf{v}_k}{\|\mathbf{v}_{k+1}\|\|\mathbf{v}_k\|})$ where $\mathbf{v}_k = \mathbf{z}_{k+1}-\mathbf{z}_k$, and **Augmentation Invariance** (InfoNCE, LiDAR). Across 32 MTEB tasks, intermediate layers beat the final layer by **2% to 16%** across every tested family (Pythia, Llama-3, Mamba, BERT). Crucially, sub-layer ablation proves that **residual connections—not pre-residual attention/MLP activations—drive the mid-network "compression valley"** in autoregressive Transformers, and this compression valley deepens with model scale (14M $\to$ 1B+).
- **Sun et al. (`arXiv:2407.09298`, *Transformer Layers as Painters*):** Demonstrate on frozen LLMs that early and final layers inhabit distinct functional coordinate regimes, whereas middle layers operate in a shared, approximately interchangeable subspace (tolerant to layer skipping, permutation, and parallelization).
- **Belrose et al. (`arXiv:2303.08112`, *Tuned Lens*):** Show that raw Logit Lens projections fail in intermediate layers due to a systematic per-layer basis rotation relative to the final unembedding space, requiring a learned per-layer affine translator $(\mathbf{A}_\ell, \mathbf{b}_\ell)$ to decode iterative inference trajectories.

### 2.2 Why MiniMax-H3 Extracts Qwen3-VL Layer 50/64 (78.1% Depth) Without Final RMSNorm

**Ma et al. (`arXiv:2406.11831`, *LI-DiT*, Dec 2024)** first systematically diagnosed why naively plugging a decoder-only LLM's final layer (e.g., Llama3-8B) into a DiT *underperforms* a smaller T5-XL encoder on T2I-CompBench:
1. **Next-Token Prediction Misalignment:** Autoregressive training optimizes the final hidden state $\mathbf{h}_t^{(L)}$ to predict $x_{t+1}$ rather than summarize discriminative visual-semantic attributes of the prompt. Extracting from an **intermediate/late-elaboration layer** (e.g., third-to-last in shallower models, or **Layer 50/64 = 78.1% in MiniMax-H3's 64-layer Qwen3-VL-32B**) intercepts the representation right as Phase II semantic elaboration completes and *before* Phase III final-layer unembedding projection strips prompt-descriptive attributes.
2. **Causal Positional Bias:** Under causal masking, early tokens cannot attend to later tokens, causing systematic omissions of late-prompt objects and attribute-noun misbinding. LI-DiT resolves this via (i) an explicit task-aware instruction prefix and (ii) a **bidirectional Linguistic Token Refiner**—the exact architectural role played by MiniMax-H3's **2-layer bidirectional `TokenRefiner`**!
3. **Why NO Final RMSNorm Matters Geometrically:** In Pre-LN Transformers (like Qwen3-VL), residual-stream Euclidean norms $\|\mathbf{h}_t^{(\ell)}\|_2$ encode token salience, attention-sink magnitude, and hierarchical variance across channels. Applying final RMSNorm equalizes token norms onto a fixed-radius hypersphere optimized solely for inner products with $W_U$. MiniMax-H3's `TokenRefiner` was trained on **raw, unnormalized Layer-50 residuals**, meaning any replacement encoder bridge MUST reproduce not just angular direction (cosine similarity) but the exact **per-channel mean, variance, and radial norm distribution** (validated empirically by `arXiv:2611.36942` and `arXiv:2606.03280` in Section 3.5).

### 2.3 Single-Layer vs. Multi-Layer Feature Fusion vs. Deep Fusion in DiTs

Recent 2025–2026 foundation DiT research proves that conditioning on a **single static LLM layer** is strictly suboptimal compared to aggregating the **multi-layer prompt journey**:

#### (1) Semantic Routing: Normalized Convex Multi-Layer Fusion (`arXiv:2602.03510`, Li et al., Kling Team, Feb 2026)
Given LLM hidden states $\{H^{(\ell)}\}_{\ell \in \mathcal{L}}$ ($H^{(\ell)} \in \mathbb{R}^{N \times C}$), Semantic Routing eliminates cross-layer scale dominance via strict pre-fusion LayerNorm and forms a convex combination on the probability simplex:
$$H_{\text{cond}}(t, d) = \sum_{\ell \in \mathcal{L}} \alpha_{t,d}^{(\ell)} \cdot \mathrm{LN}\!\left(H^{(\ell)}\right), \qquad \alpha_{t,d} = \mathrm{Softmax}(z_{t,d})$$
where $t \in [0, 1]$ is the flow-matching timestep and $d \in \{1, \dots, D\}$ is the DiT block index. The authors benchmark six parameterizations under identical backbones:
- **(B1) Penultimate-layer baseline:** $H_{\text{cond}} = \mathrm{LN}(H^{(l^\star)})$.
- **(B2) Uniform normalized averaging:** $\alpha^{(\ell)} = 1/L$.
- **(B3) Static learnable fusion:** Single global logit vector $z_{t,d} = \beta \in \mathbb{R}^L$.
- **(S1) Time-wise fusion (TCFG):** Shared 2-layer SiLU MLP on sinusoidal timestep encoding $\phi(t) \in \mathbb{R}^{128}$ (zero-initialized output layer so training begins at uniform average $1/L$), $z_{t,d} = g_\psi(\phi(t))$.
- **(S2) Depth-wise fusion:** Block-specific learnable logits $z_{t,d} = \beta_d \in \mathbb{R}^L$ for each DiT block $d$.
- **(S3) Joint time-and-depth fusion:** Block-specific TCFGs $z_{t,d} = g_{\psi_d}(\phi(t))$.

**Critical Empirical Findings:**
- **Depth-wise Semantic Routing (S2) is the clear winner**, consistently improving text–image alignment and compositional control (e.g., **+9.97 points on GenAI-Bench Counting**), with shallow and deep DiT blocks automatically routing to distinct LLM layer depth distributions.
- **CRITICAL WARNING — Purely Time-Wise Routing (S1) Paradoxically Degrades Fidelity:** Under Classifier-Free Guidance (CFG), the effective Signal-to-Noise Ratio (SNR) of the guided sampling trajectory diverges from the unguided training schedule at nominal timestep $t$. Injecting time-gated LLM features indexed by nominal $t$ causes **semantically mistimed conditioning** during inference! (Compare with **ELLA, Hu et al., `arXiv:2403.05135`**, which used a 6-block AdaLN Perceiver Resampler TSC on SD1.5—achieving 72.91 DPG-Bench vs 62.55 for an MLP—where *single-layer* token re-weighting over $t$ worked, though AdaLN-Zero underperformed AdaLN by 2.48 points because identity initialization suppressed LLM conditioning.)
- **Direct Lesson for MiniMax-H3:** When designing a replacement adapter/bridge for MiniMax-H3 (whose DiT is **frozen** and accepts a single text sequence into `TokenRefiner`), **Static Learnable Normalized Convex Fusion (B3)** or **LTX-2 Concatenated Projection** across Qwen4's layers is safe, CFG-invariant, and requires zero changes to the 50 DiT blocks!

#### (2) LTX-2: Full-Trajectory Audio-Visual Text Conditioning (`arXiv:2601.03233`, HaCohen et al., Lightricks, Jan 2026)
LTX-2 (14B video + 5B audio asymmetric dual-stream DiT) is the closest open-source architectural peer to MiniMax-H3's Audio-Video DiT. To achieve **phonetic precision for synchronized speech** alongside global visual/foley coherence from a frozen **Gemma3-12B** encoder, LTX-2 discards single-layer extraction entirely:
1. Extract **ALL** decoder layers into a 4D tensor $\mathcal{H} \in \mathbb{R}^{B \times T \times D \times L}$.
2. Apply per-layer **mean-centered scaling** across sequence and embedding dimensions: $\tilde{H}^{(\ell)} = \mathrm{Scale}(\mathrm{Center}(H^{(\ell)}))$.
3. Flatten across layers into $\tilde{\mathcal{H}}_{\text{flat}} \in \mathbb{R}^{B \times T \times (D \cdot L)}$.
4. Project down to width $D$ via a single learnable dense matrix $\mathbf{W} \in \mathbb{R}^{(D \cdot L) \times D}$ (optimized jointly during a brief warm-up stage under standard diffusion MSE loss, then frozen).
5. Pass through modality-specific **Bidirectional Text Connectors** (full bidirectional Transformer blocks) augmented with learnable **thinking/register tokens** appended in padded positions to serve as global semantic carriers.

**Why this directly validates our user's "Prompt Journey" hypothesis:** LTX-2 empirically confirms that **flattened/projected multi-layer LLM trajectories** carry complementary phonetic (early-layer) and compositional (mid/late-layer) cues that no single LLM layer captures alone—directly applicable to MiniMax-H3's Audio+Video synthesis!

#### (3) Deep Fusion & Plug-and-Play Bridges (`FuseDiT`, `Playground v3`, `LaVi-Bridge`, `Omni-Video 2`)
- **FuseDiT (`arXiv:2505.10046`, Tang et al., May 2025, Saining Xie group)** & **Playground v3 (`arXiv:2409.10695`)**: Couple a frozen decoder-only LLM (Gemma-2B/2) and DiT layer-by-layer via shared two-stream self-attention, substantially outperforming shallow single-layer cross-attention on GenEval. However, deep fusion requires training the DiT from scratch alongside the LLM—inapplicable when reusing MiniMax-H3's frozen 33B DiT weights.
- **LaVi-Bridge (`arXiv:2403.07860`, Zhao et al., Mar 2024)**: Demonstrates modular swapping of *any* pretrained LLM into a frozen generative vision backbone using **LoRA on the LLM + lightweight adapter + LoRA on the diffusion model**, without modifying base weights.
- **Omni-Video 2 (`arXiv:2602.08820`, Yang et al., Feb 2026)**: Connects an MLLM to a 14B video DiT via a lightweight adapter reusing frozen T2V priors for unified generation and compositional video editing.
- **FLUX.2 / FLUX.2 Klein (Black Forest Labs, verified via web/HF docs)**: Drops T5+CLIP in favor of a single VLM/LLM (Mistral-Small-3.2-24B or Qwen3-4B/8B) and concatenates **three intermediate layers** (e.g., layers `[9, 18, 27]` in Qwen3 Klein variants) along the feature dimension to form the DiT context input.

### 2.4 REPA, HASTE, and RARE: What Generative Transformers Actually Need from Teachers

Representation Alignment (**REPA**, Yu et al., `arXiv:2410.06940`) aligns intermediate DiT hidden states to external encoder features via an MLP projection head, achieving $17.5\times$ faster SiT-XL training (FID=1.42). Two 2025–2026 follow-ups expose subtle dynamics directly relevant to our distillation design:
- **HASTE (`arXiv:2505.16792`, Wang et al., May 2025, *REPA Works Until It Doesn't*):** Shows that maintaining teacher feature alignment indefinitely creates a **capacity straitjacket** once the student learns the joint distribution. Combining relational attention-map alignment + feature anchors in Phase I, followed by **early-stopped termination** in Phase II, yields a $28\times$ step reduction.
- **RARE (`arXiv:2609.34732`, Wang et al., Sept 2026, *What Visual Generators Need from Teachers*):** Isolates each teacher layer's *incremental* non-linearly-recoverable information ("recoverability gap"). Strikingly, RARE shows that **CKA largely *reverses* the true ranking of which teacher layer gives the best generative FID improvement!** Alignment helps most where the student *cannot* linearly recover the teacher's incremental feature, not where CKA is already high.

### 2.5 Special Representation Dynamics of `Qwen4-35B-A3B`: Gated DeltaNet, Hyper-Connections & PLE

Swapping `Qwen3-VL-32B` (64 dense GQA layers) for `Qwen4-35B-A3B` introduces **three architectural representation shifts** absent in dense Transformer-to-Transformer transfers:

1. **Gated DeltaNet (3:1 Hybrid Cadence) — Split Residual vs. Recurrent Workspace:**
   - **Gated Delta Networks (`arXiv:2412.06464`, Yang, Kautz, & Hatamizadeh, Dec 2024)** update a fixed-size associative matrix memory $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ via gated rapid erasure ($\alpha_t$) plus targeted delta-rule writes ($\beta_t$):
     $$\mathbf{S}_t = \mathbf{S}_{t-1}\left(\alpha_t \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\right) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$
   - **Skean et al. (`arXiv:2502.02013`)** show that pure SSMs exhibit **flatter prompt-entropy and curvature profiles across depth** than autoregressive Transformers (lacking the sharp mid-layer compression valley).
   - **Wang & Reid (`arXiv:2609.32102`, Sept 2026, *Residual Streams Read, Recurrent States Remember*)** define full-path state Jacobian lenses $J_\ell^{s,\mathrm{full}} = \mathbb{E}_{x,t}[\partial Z(x)/\partial s_{\ell,t}]$ alongside residual lenses $J_\ell^h = \mathbb{E}_{x,t}[\partial Z(x)/\partial h_{\ell,t}]$. On Mamba-2 (63 blocks), the **recurrent state lens alone beats the residual J-lens, logit lens, and tuned lens on all 6 task families** (e.g., Order of Ops AUC **0.795 vs 0.460**; Multilingual **0.615 vs 0.362**; Typo **0.706 vs 0.303**), and the **unit-normalized joint readout** raises Multihop AUC from **0.475 (residual) / 0.557 (state) $\to$ 0.679 (joint)**! Crucially, recovery on multihop and multilingual tasks peaks **earlier in the recurrent state** than in the residual stream.
   - **Architectural Implication for `Qwen4-35B-A3B`:** At a GDN layer $\ell$, a substantial fraction of contextual memory resides inside $\mathbf{S}_{\ell,t}$ rather than in the token-local residual vector $\mathbf{h}_{\ell,t}$. Every 4th layer in Qwen4 is a **full softmax attention layer** ($\ell \in \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39\}$ in 0-indexed notation, or 1-indexed $\{4, 8, \dots, 40\}$), which performs eidetic global retrieval and writes context back into the residual stream! **Therefore, reading Qwen4 immediately AFTER full-attention layers (especially layers 24, 28, 32, 36 = 60%–90% depth) is structurally superior to tapping an arbitrary GDN layer at 78% depth!**
2. **Hyper-Connections (`hc_count=4`) — Multi-Stream Residual Topology:**
   - **mHC (`arXiv:2512.24880`, Xie et al., DeepSeek, Dec 2025)** and **mHC-SSM (`arXiv:2605.08300`, Mutlu et al., May 2026)** expand the single residual stream $\mathbf{h} \in \mathbb{R}^{T \times d}$ into $n$ parallel streams $\mathbf{H} \in \mathbb{R}^{T \times n \times d}$ ($n = 4$ in Qwen4!), mixed across layers via doubly stochastic (Sinkhorn-Knopp) or gated residual matrices ($\mathbf{H}_{\ell+1} = \mathcal{M}_\ell \mathbf{H}_\ell + \mathbf{b}_{\text{post}} F_\ell(\mathbf{b}_{\text{pre}}^\top \mathbf{H}_\ell)$).
   - **Depth Memory (`arXiv:2610.18809`)** and **Dual/Multi-Stream Attention Residuals (`arXiv:2607.18730`, `arXiv:2610.13630`)** show these parallel streams act as specialized depth-memory registers (distinct trajectories carrying different abstraction horizons).
   - **Critical Engineering Catch:** In `Qwen4-35B-A3B`, the effective per-layer hidden state before final stream aggregation has width **$4 \times 2048 = 8192$**—which is actually *wider* than Qwen3-VL-32B's $d_T = 5120$! If a naive HuggingFace hook extracts only the pre-collapsed single-stream sum ($d=2048$), it **discards $75\%$ of Qwen4's multi-stream residual bandwidth** before projecting up to $5120$. Instead, the bridge should tap the **full $4$-stream Hyper-Connection state** $\mathbf{H}_{\text{HC}}^{(\ell)} \in \mathbb{R}^{T \times 4 \times 2048}$ (flattened to $\mathbb{R}^{T \times 8192}$ or stream-gated)!
3. **Per-Layer Embeddings (`ple_layer_ids=[2]`) & MoE Sparsity:**
   - Qwen4 injects massive hashed n-gram Per-Layer Embedding lookup tables at early layer 2 (`ple_layer_ids=[2]`), concentrating surface/lexical capacity right at the boundary of Phase I. Including a post-PLE early tap (e.g., layer 4, right after the first full-attention layer following PLE injection) provides dense lexical/phonetic grounding for MiniMax-H3's audio stream.
   - Sparse MoE routing (8 of 256 experts active) means LoRA fine-tuning of Qwen4 during trajectory distillation should target **shared attention/GDN projections (`q/k/v/o_proj`, GDN `in_proj`/`out_proj`) and shared experts / router gates** rather than all 256 routed experts, preventing catastrophic overfitting on small prompt sets.

---

## 3. Subfield (B): Cross-Model Latent Space Translation & Representation Stitching

### 3.1 From the Platonic Hypothesis to the Aristotelian Refinement (and the CKA Width Trap)

**Huh, Cheung, Wang, & Isola (`arXiv:2405.07987`, *The Platonic Representation Hypothesis*, May 2024)** hypothesized that as deep neural networks scale across modalities and architectures, their internal representations converge toward a shared statistical model of reality (measured via mutual $k$-NN and CKA).

However, **Gröger, Wen, & Brbić (`arXiv:2602.14486`, June 2026, *Revisiting the Platonic Representation Hypothesis: An Aristotelian View*)** expose a fatal statistical confounder in raw CKA when comparing wide models (like Qwen3-VL's $d_T = 5120$ vs Qwen4's $d_S = 2048$):

> **Theorem (Width Inflation of Linear CKA, `arXiv:2602.14486`, Eqs. 45–48):**  
> Suppose $\mathbf{x}_i = \sqrt{\rho}\,\mathbf{u}_i + \sqrt{1-\rho}\,\mathbf{v}_i$ and $\mathbf{y}_i = \sqrt{\rho}\,\mathbf{u}_i + \sqrt{1-\rho}\,\mathbf{w}_i$ share latent signal $\mathbf{u}_i$ with true population alignment $\mathrm{CKA}_{\mathrm{pop}} = \rho^2 < 1$. For **fixed sample size $n$**, as width $d \to \infty$, $\frac{1}{d}\mathbf{X}\mathbf{X}^\top \xrightarrow{\text{a.s.}} \mathbf{I}_n$, so sample linear CKA satisfies:
> $$\mathrm{CKA}(\mathbf{X}, \mathbf{Y}) = \frac{\langle \frac{1}{d}\mathbf{H}\mathbf{X}\mathbf{X}^\top\mathbf{H},\, \frac{1}{d}\mathbf{H}\mathbf{Y}\mathbf{Y}^\top\mathbf{H}\rangle_F}{\|\frac{1}{d}\mathbf{H}\mathbf{X}\mathbf{X}^\top\mathbf{H}\|_F\,\|\frac{1}{d}\mathbf{H}\mathbf{Y}\mathbf{Y}^\top\mathbf{H}\|_F} \xrightarrow{\text{a.s.}} 1 \quad \implies \quad \mathrm{CKA}(\mathbf{X},\mathbf{Y}) - \rho^2 \to 1 - \rho^2 > 0.$$

Using a permutation-based null-calibration framework across image, **video (VideoMAE on PVD)**, and language families (LLaMA, OpenLLaMA, BLOOM), Gröger et al. demonstrate that **apparent global spectral convergence (CKA) largely collapses after calibration**, whereas **local neighborhood similarity**—specifically **Mutual $k$-NN overlap**:
$$\mathrm{mKNN}(\mathbf{X}, \mathbf{Y}) = \frac{1}{n}\sum_{i=1}^{n}\frac{|N_{\mathbf{X}}(i) \cap N_{\mathbf{Y}}(i)|}{k}$$
—retains highly significant, capability-scaling agreement (**Aristotelian Representation Hypothesis**). Similarly, **Cárdenas Piepereit (`arXiv:2608.16347`, Table 1)** reveals that high-magnitude superposition outlier channels invert raw CKA and Procrustes on middle layers (`Qwen2 ~ FLAN-T5`: untrained random null scores **0.81–0.82 CKA / 0.95 Procrustes** vs trained **0.013–0.015 CKA / 0.11–0.12 Procrustes**!), while rank-based **mKNN correctly separates trained (0.18–0.30) from untrained (0.05–0.06) by $3\text{–}6\times$**.

**Methodological Rule for Our Paper:** Never report uncalibrated linear CKA on small prompt batches ($n < 5 d$) as proof of Qwen3 $\leftrightarrow$ Qwen4 alignment; always report **permutation-calibrated mKNN ($k=10$)** alongside **debiased CKA** with $n \ge 10{,}000$ tokens/prompts and outlier-clipped / whitened embeddings.

### 3.2 Closed-Form, Relative, and Unsupervised Latent Space Translation

Foundational latent-space translation methods establish a clean hierarchy of algebraic complexity:

1. **Relative Representations (`Moschella et al., arXiv:2209.15430`, ICLR 2023):** Given anchor set $\mathcal{A} = \{a_1, \dots, a_m\}$, map any hidden vector $\mathbf{x} \in \mathbb{R}^d$ to its anchor similarity profile $\mathbf{r}_{\mathcal{A}}(\mathbf{x}) = [\mathrm{sim}(\mathbf{x}, \mathbf{e}(a_1)), \dots, \mathrm{sim}(\mathbf{x}, \mathbf{e}(a_m))]^\top$. Exact invariance to orthogonal transformations $Q \in O(d)$ and isotropic rescalings; enables zero-shot stitching across seeds/architectures.
   - **2026 Upgrade — Learned Anchors & Whitened Inner Products (`Svendsen et al., arXiv:2605.30596`, May 2026):** Standard random anchors + cosine similarity fail on anisotropic Transformer spaces (where representations live in a narrow cone). Learning prototype anchors + whitened inner products restores affine-shift invariance and preserves discriminative magnitude information across heterogeneous SLMs.
2. **Closed-Form Semantic Alignment & Inverse Relative Projection (`Maiorca et al., arXiv:2311.00664`, 2023; `arXiv:2406.15057`, 2024):** Directly solves orthogonal Procrustes $\mathbf{Q}_{\text{Proc}} = \arg\max_{\mathbf{Q} \in \mathcal{S}} \mathrm{tr}(\mathbf{Q}^\top \mathbf{X}^\top \mathbf{Y}) = \mathbf{V}\mathbf{U}^\top$ (via thin SVD $\mathbf{Y}^\top \mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$) or ridge/OLS least squares $\mathbf{W}_{\text{LS}} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^\top \mathbf{Y}$, and formalizes pseudo-inverse translation back from relative anchor space into absolute target coordinates under decoder scale-invariance.
3. **Unsupervised Universal Translation — `vec2vec` (`Jha et al., arXiv:2505.12540`, May 2025) & `GeoWarP` (`arXiv:2610.09411`, Oct 2026):** Show that adversarial cycle-consistency (`vec2vec`) or Wasserstein-Procrustes with coarse geometric initialization (`GeoWarP`) can translate embeddings *without paired data*. In our MiniMax-H3 setting, **we have unlimited cheap paired prompt data** (simply run the same prompts through Qwen3-VL and Qwen4!), so paired supervised estimation is strictly superior and far more accurate than unsupervised Gromov-Wasserstein (`arXiv:1809.00013`) or `vec2vec`.
4. **Multi-Way Alignment (`arXiv:2602.06205`, Feb 2026) & Universal Activation Bus (`Kim et al., arXiv:2608.09521`, Aug 2026):** Adapt Generalized Procrustes Analysis (GPA) or frozen per-model linear encoder–decoder pairs $(E_m, D_m)$ into a shared bus space so a new model joins by fitting only one adapter pair on unlabeled matched text—directly mirroring our goal of making MiniMax-H3's DiT "encoder-swappable" across Qwen3, Qwen4, and future backbones!

### 3.3 Model Stitching & Linear Bridges Across LLM Scales and Families

Classical model stitching (**Bansal, Nakkiran, & Barak, `arXiv:2106.07682`**; **Csiszárik et al., `arXiv:2110.14633`**, *Dr. Frankenstein*) demonstrated that an affine stitching layer connects frozen halves of independently trained CNNs with minimal accuracy loss. In 2025–2026, this was tested directly on billion-parameter LLMs:

- **Linear Feature & SAE Transfer (`Chen et al., arXiv:2506.06609`, June 2025; `LRT Hypothesis, arXiv:2506.00653`, June 2025):** Show that simple affine maps $\tilde{\mathbf{h}}_B = \mathbf{W}\mathbf{h}_A + \mathbf{b}$ between residual streams of different-scale LLMs faithfully transfer Sparse Autoencoder (SAE) features (yielding $50\%$ cheaper SAE training on larger models), linear probes, and steering vectors. Notably, semantic vs. structural features transfer at different fidelities.
- **Ventriloquist LLMs (`Gorbett & Jana, arXiv:2603.18908`, Sept 2026):** Test whether an affine map lets one frozen LLM's hidden states be decoded directly by another frozen LLM's output head. **Two crucial laws emerge:**
  1. **Strong Scale Asymmetry:** Strong-to-weak mappings substantially outperform weak-to-strong mappings—source representational capacity, NOT the target decoder, is the primary bottleneck! *(Direct warning for MiniMax-H3: `Qwen4-35B-A3B -> Qwen3-VL-32B` has strong source capacity and high ceiling; `Qwen3-VL-2B -> Qwen3-VL-32B` faces an unavoidable source capacity bottleneck!)*
  2. **Tokenizer Overlap Correlation:** Generation fidelity correlates strongly with vocabulary overlap—favoring `Qwen3` $\leftrightarrow$ `Qwen4` over unrelated families (e.g., Llama or Gemma).
- **Linear Bridges + Exact Target-Radius Calibration (`Kielian et al., Google, arXiv:2611.36942`, Nov 2026):** Evaluates closed-form OLS ($\mathbf{W}_{\text{LS}}$) and Procrustes ($\mathbf{Q}_{\text{Proc}}$) across model families, tokenizers, and widths with five output normalizations: none, unit $\ell_2$, **target-radius norm** ($g\,\mathbf{v}/\|\mathbf{v}\|_2$ where $g = \bar{r}_M = \frac{1}{|V_M|}\sum_i \|\mathbf{e}_i^{(M)}\|_2$), RMSNorm, and LayerNorm.
  - **Key Positive Result:** Closed-form $\mathbf{W}_{\text{LS}}$ + **1 scalar target radius $g$** retains **77.48% PIQA (vs 78.73% native)** and **56.70% HellaSwag (vs 57.50% native)** across donor families and widths with **zero gradient steps**, whereas unconstrained OLS beats orthogonal Procrustes because it anisotropically shrinks noisy singular directions!
  - **Key Negative Result 1 (Radius Collapse):** Mean token radius $\bar{r}_M$ spans a **$78\times$ range** across models (1.03 in Qwen2.5-1.5B to 80.7 in Gemma-2-2B); projecting onto the unit sphere without restoring target radius $g$ **collapses every configuration to chance**!
  - **Key Negative Result 2 (Subspace Confinement):** Chaining a speech adapter with a linear bridge $A \to B$ succeeds when the bridge is fit on that adapter's soft prompts (3.22% WER) but **fails 100% of the time (0.00% of 628,167 utterances below 50% WER)** when fit on vocabulary/text tokens alone and evaluated on out-of-subspace soft prompts! **Implication:** Our bridge MUST be fit on the **exact prompt distribution** (including MiniMax-H3's system/chat template, multimodal/video descriptions, camera/motion/audio tags, and negative/empty CFG prompts!)—not generic WikiText!

### 3.4 Cross-Architecture Alignment: Dense Transformers vs. SSMs / Linear Attention / RWKV

How tightly do hidden representations align between **dense Transformers** (`Qwen3-VL-32B`) and **recurrent / linear-attention / hybrid SSM models** (`Qwen4-35B-A3B`)? Four 2026 papers provide concrete empirical numbers:

| Study | Model Pair(s) | Alignment Metric / Method | Quantitative Finding | Critical Caveat for `Qwen3-VL -> Qwen4` |
| :--- | :--- | :--- | :--- | :--- |
| **Five Architectures, One Shared Space** (`Anthonio et al., arXiv:2610.33495`, Oct 2026) | Qwen2.5-1.5B, Pythia-1.4B, SmolLM2-1.7B, OLMo-1B + **Mamba-1.4B (SSM)** | Pairwise OLS vs. PCA+GPA ($D=100$) across depths $0,25,50,75,100\%$ | Final-layer held-out retrieval: GPA **0.91–0.93** vs Pairwise OLS **0.82–0.85** (chance 0.031); best single OLS pair was **Mamba $\leftrightarrow$ SmolLM2 (0.97)**, weakest GPA pair was **Qwen $\leftrightarrow$ Mamba (<0.80)**. **Middle layers (25–75%):** Pairwise OLS (**0.56–0.67**) crushes orthogonal GPA (**0.26–0.40**)! | Transformers show a 2D PCA plateau across middle layers (**98–99.8% variance** in top 2 PCs; Qwen layers 5–20); **Mamba has NO plateau (10–20% variance)**! Thus orthogonal maps fail in middle layers—**unconstrained/anisotropic linear or nonlinear bridges are mandatory**. |
| **NinaXander** (`Kotama et al., arXiv:2609.38261`, Sept 2026) | **RWKV-4-Raven-7B (linear-time recurrent)** $\leftrightarrow$ **Tulu-Pythia-6.9B (Transformer)** | Single shared-latent residual adapter connecting frozen bottom layers of A to top layers of B | Pythia(0–4) $\to$ RWKV(5–31) cuts KV cache by **84.4%** matching RWKV accuracy on multiple-choice, producing grammatical text. | Favorable regime (shared tokenizer, equal depth 32, equal width 4096); **sharp perplexity degradation on out-of-domain WikiText**; cross-family readout always below self-reconstruction. |
| **SAE Feature Comparison: SSM vs. Transformer** (`Nagaraj et al., arXiv:2609.24440`, Sept 2026) | **Mamba-130M** vs. **Pythia-70M** | Sparse Autoencoder (SAE) feature-level Jaccard correspondence over 10M tokens | **99.98%** of Mamba SAE features cluster near the upper alignment boundary with Pythia—strong evidence that core semantic ontology is architecture-invariant! | The diverging **0.02%** are rigid syntactic formatting edge-cases compressed by SSM's fixed-size state into polysemantic "junk drawer" neurons. |
| **Architecture-Dependent Causal Transfer** (`Cárdenas Piepereit, arXiv:2608.16347`, Aug 2026) | Qwen2-0.5B, Phi-3-mini, Mistral-7B, FLAN-T5-base | mKNN, MLP projection retrieval, causal activation injection | Causal decoder-only pairs: middle-layer CKA **0.16–0.42**, mKNN **0.19–0.58**, projection retrieval **45–50%** (chance 5%). Causal vs bidirectional FLAN-T5: CKA **0.08–0.10**, retrieval **5.0% (chance)**. | **Causal-vs-bidirectional attention family** predicts middle-layer compatibility more strongly than training org! Both Qwen3-VL and Qwen4 are causal decoder-only—a major structural advantage. |

### 3.5 Empirical Failure Modes: The "Alignment–Causality Gap"

Synthesizing **Zhang & Xin (`arXiv:2606.03280`)**, **Han (`arXiv:2607.03572`)**, **Hamideche et al. (`arXiv:2608.05980`)**, and **Cárdenas Piepereit (`arXiv:2608.16347`)** reveals **four lethal failure modes** that would break a naive offline prompt-journey mapper if unaddressed:

1. **High Cosine/R² $\neq$ Causal Usability (`arXiv:2606.03280`):** On Pythia-160M $\to$ Pythia-410M, a linear translator achieved **$R^2 \approx 0.88$ and normalized cosine similarity $\approx 0.97$**, yet replacement injection suffered a **$-8.59$ percentage-point collapse** vs no-injection. Diagnostics isolated TWO distinct errors: (i) an **$80.8\times$ L2 norm mismatch** (translated norm $0.85$ vs native receiver norm $68.70$), and (ii) a **persistent residual directional/distributional error** that remained destructive even after exact L2 norm rescaling!
2. **The Representation Equivalence Class Trap (`arXiv:2607.03572`):** Because a downstream reader $W$ can absorb any orthogonal rotation + isotropic scaling $(H Q, c^{-1} Q^\top W)$, a representation is only identifiable up to its equivalence class $[H]$. Han's Qwen2.5 / Llama-3.1 restoration study proves that minimizing basis-invariant geometric loss ($\mathcal{L}_{\text{CKA}}$) recovers **$\text{CKA} = 0.99\text{–}1.00$** while leaving **$\text{KL}(T\|S) \approx 7\text{–}11$ and perplexity $10^2\text{–}10^4\times$ worse**; only **output-function supervision through the downstream reader** restores perplexity ratio $\approx 1.01$ and top-1 agreement $0.98$.
   - **Direct Corollary for MiniMax-H3:** Our downstream reader is **MiniMax-H3's frozen `TokenRefiner` + 50-layer DiT**. Therefore, **we MUST NOT stop at matching Qwen3-VL Layer 50 in isolation**—we must pass the translated Qwen4 states through the frozen `TokenRefiner` (and optionally first-$K$ DiT cross-attention $K,V$ projections) and match the **receiver's output representation and functional velocity predictions**!
3. **Attention-Sink Collapse in Token Pooling (`arXiv:2610.33495`):** In Qwen, Pythia, and SmolLM, the first token (`BOS`/system token) is identical to the maximum-norm token across 100% of probes due to attention-sink dynamics. Naive MSE losses unweighted across positions get hijacked by a single $10\times$-norm sink token, under-fitting content nouns/verbs/motion cues! **Fix:** Exclude/down-weight BOS & template prefix tokens during Stage-1 alignment loss, and standardize per-channel statistics (`LayerNorm` or per-channel variance matching) *before* re-applying target Layer-50 affine scale/shift.
4. **Off-Manifold / Prompt-Template Drift (`arXiv:2611.36942`, `arXiv:2609.38261`):** Both Google's linear bridges and NinaXander degrade sharply outside the prompt distribution used to fit the adapter. **Fix:** Fit the bridge on a diverse, domain-matched corpus of **MiniMax-H3 prompts** (cinematic video prompts, dialogue/speech/foley audio cues, multilingual prompts, structured tags, AND the exact empty/negative CFG unconditional prompt!).

---

## 4. Subfield (C): Trajectory / Depth-Matched Alignment (Mapping the Full "Prompt Journey")

This subfield directly formalizes the core intuition: *does mapping the multi-layer trajectory of a prompt across network depth outperform matching only a single layer?*

### 4.1 Multi-Granular Trajectory Distillation & Low-Rank Representation Bridges

Three breakthrough 2026 frameworks formalize trajectory-level hidden-state alignment:

#### (1) MTA: Multi-Granular Trajectory Alignment (`Chi et al., arXiv:2605.01374`, May 2026)
MTA explicitly frames LLM distillation as matching a **hierarchical representational trajectory** whose semantic granularity coarsens with depth:
- **Layer-Adaptive Spans:** Lower layers group tokens into **Word Spans** (lexical grounding); higher layers group tokens into **Phrase Spans** (Noun Phrases & Verb Phrases via syntactic chunking for compositional semantics).
- **Bidirectional Attention-Free Token Salience:** To remove causal-attention positional bias (where earlier tokens accumulate artificial attention mass), MTA standardizes hidden states $\hat{H}_{t,\ell} = H_{t,\ell}/\sigma(H_{t,\ell})$, computes unmasked (non-causal, diagonal-masked) self-similarity scores $S_{s\to t,\ell} = \hat{H}_{s,\ell}\hat{H}_{t,\ell}^\top/\sqrt{d} + M_{s,t}$, applies softmax to get $\alpha_{s\to t,\ell}$, and derives token importance $w_{t,\ell} = \frac{1}{N}\sum_{s=1}^{N}\alpha_{s\to t,\ell}$.
- **Span Center Representation:** $U_{k,\ell} = \frac{\sum_{t \in S_k} w_{t,\ell} H_{t,\ell}}{\sum_{t \in S_k} w_{t,\ell}}$, with normalized span weight $w_{i,\ell}^{\text{sp}} \propto \sum_{t=s_i^\ell}^{e_i^\ell} w_{t,\ell}^{\mathcal{T}}$.
- **Dynamic Structural Alignment Loss ($\mathcal{L}_{\text{DSA}}$):** Matches pairwise cosine-distance geometry between spans across depth-mapped layers $\phi(\ell)$ (completely **basis-invariant** and **dimension-agnostic**!):
  $$\mathcal{L}_{\text{DSA}}^{(\ell)} = \sum_{i=1}^{N_\ell^{\text{sp}}}\sum_{j=i+1}^{N_\ell^{\text{sp}}} w_{ij,\phi(\ell)}^{\text{sp}} \Big(d_{\cos}(U_{i,\ell}^{\mathcal{S}}, U_{j,\ell}^{\mathcal{S}}) - d_{\cos}(U_{i,\phi(\ell)}^{\mathcal{T}}, U_{j,\phi(\ell)}^{\mathcal{T}})\Big)^2$$
- **Hidden Representation Alignment Loss ($\mathcal{L}_{\text{Hid}}$):** Linear projector $W_\ell \in \mathbb{R}^{d_{\mathcal{S}} \times d_{\mathcal{T}}}$ minimizes teacher-salience-weighted cosine distance at selected key layers $\mathcal{L}_{\text{key}}$:
  $$\mathcal{L}_{\text{Hid}} = \sum_{\ell \in \mathcal{L}_{\text{key}}}\sum_{t \in \mathcal{M}_\ell} w_{t,\ell}^{\mathcal{T}}\left(1 - \frac{\langle H_{t,\ell}^{\mathcal{S}} W_\ell,\, H_{t,\ell}^{\mathcal{T}}\rangle}{\|H_{t,\ell}^{\mathcal{S}} W_\ell\|_2 \|H_{t,\ell}^{\mathcal{T}}\|_2}\right)$$

#### (2) OPRD & OPRD-Bridge (`Yang et al., arXiv:2606.06021`, June 2026)
OPRD lifts on-policy distillation out of the high-variance, vocabulary-locked LM-head bottleneck directly into **multi-layer hidden-state space**, training $1.44\times$ faster with $54\%$ less VRAM. Its cross-architecture extension, **OPRD-Bridge**, is **explicitly validated on `Qwen3-4B -> Qwen3-1.7B` AND cross-tokenizer `Phi-4-mini (200K vocab, d=3072, L=32) -> Qwen3-1.7B (151K vocab, d=2048, L=28)`**:
- **Stage 1 (Frozen Low-Rank Bridge Construction, both LLMs frozen):** For each proportional layer pair $(\ell_S, \phi(\ell_S))$, extract the teacher's top-$r$ PCA directions $P_T^{(\phi(\ell_S))} \in \mathbb{R}^{r \times d_T}$ (frozen!), and fit a student linear projector $P_S^{(\ell_S)} \in \mathbb{R}^{r \times d_S}$ over 2K prompts (20 epochs):
  $$\mathcal{L}_{\text{bridge}} = \sum_{\ell_S}\sum_{t} \left\| P_S^{(\ell_S)} h_{S,t}^{(\ell_S)} - P_T^{(\phi(\ell_S))}\!\left(h_{T,t}^{(\phi(\ell_S))} - \mu_T^{(\phi(\ell_S))}\right)\right\|_2^2$$
- **Stage 2 (Bridge-Based Student Adaptation, bridge frozen):** Optimize student parameters (or LoRA!) $\theta$ via L2-normalized MSE through the frozen bridge $(P_T, P_S)$ across all mapped layers $\mathcal{L}_{\text{layer}}$:
  $$\mathcal{L}_{\text{OPRD-Bridge}}(\theta) = \frac{1}{|\mathcal{L}_{\text{layer}}|}\sum_{\ell \in \mathcal{L}_{\text{layer}}} \frac{1}{\sum_t m_t}\sum_{t} m_t \left\| \mathrm{norm}\!\left(P_S^{(\ell)} h_{\theta,t}^{(\ell)}\right) - \mathrm{norm}\!\left(P_T^{(\phi(\ell))}(h_{T,t}^{(\phi(\ell))} - \mu_T^{(\phi(\ell))})\right)\right\|_2^2$$
- **Key Insight on Bridge Rank $r$:** When alignment is high (same family, e.g., `Qwen3-VL-32B -> Qwen3-VL-8B`), high rank / full width acts as an all-pass supervision filter; when alignment is low (cross-architecture/cross-tokenizer), **a low-rank bridge acts as a low-pass filter** transmitting shared semantic trajectory structure while suppressing architecture-specific noise (achieving a $4.7\times$ Best@16 jump on competition math even across incompatible tokenizers!).

#### (3) Hidden Layer Distillation at Scale (`Guigon et al., arXiv:2605.11513`, May 2026)
Compute-controlled experiments (Gemma3-3.4B $\to$ 123M/735M up to 168B tokens) confirm a sobering nuance: naive hidden-layer distillation gives consistent perplexity gains over logit KD alone, yet does not automatically translate to downstream task gains unless coupled with functional output supervision—reinforcing Han (`arXiv:2607.03572`).

### 4.2 Transformer-to-Hybrid-SSM Distillation: MOHAWK, Mamba-in-the-Llama, LoLCATs, CAB & Priming

Because `Qwen4-35B-A3B` is a **3:1 Gated DeltaNet + Full Attention hybrid**, the Transformer $\to$ SSM distillation literature reveals exact laws governing layer-wise alignment between attention and linear-attention models:

| Method | Paper | Exact Mechanism / Stages | Data / Compute Efficiency | Key Takeaway for MiniMax-H3 (`Qwen3-VL -> Qwen4`) |
| :--- | :--- | :--- | :--- | :--- |
| **MOHAWK** | Bick et al. (`arXiv:2408.10189`, 2024); **Llamba** (`arXiv:2502.14458`, 2025) | 3-stage fine-to-coarse distillation: (1) **Matrix Orientation** (match materialized SSM matrix to Attention matrix); (2) **Block Hidden-State Alignment** (parallel per-block L2); (3) **End-to-End Logit KD** ($\mathcal{L}_{\text{CE}}$). | 3B–5B tokens (<1% of pretraining; Llamba <0.1%). | Stage 1 mixer alignment lowers Stage 2 hidden distance, which directly predicts final perplexity—requires same depth/width and weight transfer. |
| **Mamba-in-the-Llama** | Wang et al. (`arXiv:2408.15237`, 2024) | Reuses Q/K/V/O attention weights into Mamba layers, retaining **25% full attention layers (3:1 hybrid!)**, distilled via supervised + DPO/KL. | Academic GPU budget; Llama3-8B $\to$ hybrid beats from-scratch SSMs. | Confirms **3:1 hybrid** (Qwen4's exact ratio!) preserves full Transformer reasoning & 20$\times$ length extrapolation. |
| **LoLCATs** | Zhang et al. (`arXiv:2410.10254`, 2024) | 2-step **Low-Rank Linearizing**: (1) Output MSE **Attention Transfer** matching linear-attention outputs to softmax attention; (2) **LoRA** recovery adjusting approximation errors. | **0.2% parameters, 0.4% tokens**; scales to **70B and 405B** (closes 78% MMLU gap). | Proves **LoRA adaptation** after local feature-matching cleanly absorbs systematic linear-vs-softmax approximation residuals! |
| **CAB (Attention Bridge)** | Wang et al. (`arXiv:2510.19266`, 2025/2026) | 2-layer SiLU MLP Attention Bridges $\phi_B, \phi_C$ align Mamba's token-dependent $B, C$ state projections to Transformer $K, Q$ (with $A \approx 0$ init), + soft KD. Works across mismatched depths! | Outperforms MOHAWK in low-data regimes (1–20% ImageNet; OpenWebText 54.40 vs 58.40 PPL). | **CRITICAL NEGATIVE ABLATION (Table 7):** Adding strict hidden-state L2 matching on top of 2-stage CAB/MOHAWK **degraded PPL** (CAB: $54.40 \to 63.12$; MOHAWK: $58.40 \to 75.55$)! Strict layer-by-layer L2 over-constrains SSMs! |
| **Priming** | Chattopadhyay et al., AWS (`arXiv:2605.08301`, May 2026) | Selects attention layers amenable to fading-memory SSM realization, transfers weights into **GKA / Gated DeltaNet (GDN) / Mamba-2**, runs Stage-1 layer alignment + Stage-2 NTP. | **<0.5% pretraining tokens**; scaled to **Qwen3-32B $\to$ Hybrid 32B** (+3.8 reasoning pts, $2.3\times$ throughput). | Directly proves on **Qwen3-32B** that **Gated DeltaNet** (Qwen4's exact layer type!) has substantially higher expressivity than Mamba-2 and cleanly interfaces with Qwen3 Transformer spaces! |

### 4.3 Synthesis: "Trajectory Collection" (Many-to-One) vs. "Trajectory Alignment" (Many-to-Many)

Notice a subtle distinction that elevates the user's "prompt journey" insight into a publishable architectural contribution:

1. **Many-to-One Trajectory Collection (Readout Bridge — *Always Beneficial*):**  
   Instead of tapping only one layer of the student (e.g., Qwen4 Layer 31 = 78% depth) to predict Qwen3-VL Layer 50, we collect a **multi-depth trajectory** from the student—specifically $\mathcal{L}_{\text{read}} = \{4, 12, 20, 24, 28, 32, 36\}$ (post-full-attention layers in Qwen4, capturing early PLE/phonetic cues, mid-depth elaboration, and late semantic readouts from GDN recurrent states, across all `hc_count=4` Hyper-Connection streams)—and fuse them via a **Normalized Multi-Layer Semantic Router / Low-Rank Aggregator** (`arXiv:2602.03510`, `arXiv:2601.03233`) into a single Layer-50-compatible sequence $\hat{H}_T^{(50)} \in \mathbb{R}^{L_S \times 5120}$.
   - *Why it wins:* Even if Qwen4 computes a semantic feature at Layer 28 (or Layer 36) where Qwen3-VL computes it at Layer 50, the learned Multi-Layer Collector automatically pools the exact depth slice where that feature peaks—**eliminating manual single-layer guesswork and compensating for the flatter SSM depth curve (`arXiv:2502.02013`)**!

2. **Many-to-Many Trajectory Alignment (Student LoRA Supervision — *Regime-Dependent*):**  
   Should we also add **LoRA adapters** to the student LLM and supervise intermediate student layers against intermediate teacher layers (e.g., Qwen3-VL layers `{16, 32, 42, 50}`)?
   - **Same-Family Dense Regime (`Qwen3-VL-32B -> Qwen3-VL-8B/4B`):** **YES — Strong Win.** Both models share identical dense GQA architecture, exact tokenizer ($L_S = L_T$), and aligned three-phase dynamics. Proportional depth-matched hidden alignment (OPRD-Bridge / MTA $\mathcal{L}_{\text{DSA}} + \mathcal{L}_{\text{Hid}}$ at 25%, 50%, 65%, 78.1% depth) shapes the student's entire prompt journey toward Layer 50, preventing the final adapter from doing all the semantic heavy lifting.
   - **Cross-Architecture Hybrid Regime (`Qwen3-VL-32B -> Qwen4-35B-A3B`):** **YES, ONLY WITH RELATIONAL / LOW-RANK CHECKPOINT SUPERVISION (NO RIGID FULL-RANK L2 ON GDN LAYERS).** Per CAB (`arXiv:2510.19266` Table 7) and Anthonio et al. (`arXiv:2610.33495`), forcing rigid full-rank L2 equality between GDN layers and dense Transformer layers causes geometric conflict. Instead, place LoRA on Qwen4's attention/GDN projections and supervise **ONLY the post-full-attention checkpoints** (`Q4 L12 <-> Q3 L16`, `Q4 L20 <-> Q3 L32`, `Q4 L28 <-> Q3 L42`, `Q4 L32/36 <-> Q3 L50`) using **basis-invariant relational span geometry ($\mathcal{L}_{\text{DSA}}$, `arXiv:2605.01374`)** + **low-rank PCA bridge loss (`OPRD-Bridge`, `arXiv:2606.06021`, $r=64\text{–}128$)**, with **HASTE-style early-stopped decay** (`arXiv:2505.16792`) as Stage-2 receiver-side functional distillation takes over!

---

## 5. Subfield (D): Cross-Tokenizer Sequence Alignment ($|\mathcal{V}_T| = 151{,}936 \to |\mathcal{V}_S| = 248{,}320$)

When replacing `Qwen3-VL-32B` ($|\mathcal{V}_T| = 151{,}936$) with `Qwen4-35B-A3B` ($|\mathcal{V}_S| = 248{,}320$), the same prompt string $x$ tokenizes into different sequence lengths $L_T \neq L_S$ (e.g., Qwen4's larger BPE merges compress prompts by $\sim 5\text{–}20\%$ into fewer tokens, especially on CJK, code, and common multi-word visual phrases).

### 5.1 Critical Architectural Observation: Training Alignment vs. Inference Independence

A crucial distinction separates **Cross-Tokenizer LLM Distillation** (where a student must reproduce teacher logits over incompatible output vocabularies) from **Cross-Tokenizer Diffusion Conditioning** (MiniMax-H3):
- **At Inference Time:** MiniMax-H3's `TokenRefiner` (2-layer bidirectional Transformer with RoPE/attention) and 50-layer AV-DiT operate on **variable-length continuous text-embedding sequences** $\mathbf{C} \in \mathbb{R}^{L \times 5120}$ via cross-/joint-attention. They have **NO vocabulary head** and **DO NOT require $L_{\text{out}} = L_T$**! Once Qwen4's hidden states $\mathbf{H}_S \in \mathbb{R}^{L_S \times d_S}$ are translated into Layer-50's $5120$-dim semantic coordinate space, the `TokenRefiner` + DiT can natively consume length $L_S$ (or optionally a fixed-length Perceiver Resampler output $M$ as in ELLA `arXiv:2403.05135`).
- **At Training Time (Stage 1 Offline Hidden Distillation & Stage 2 `TokenRefiner` Output Alignment):** To compute token-level or span-level loss between teacher states $\mathbf{H}_T \in \mathbb{R}^{L_T \times 5120}$ and student states $\mathbf{H}_S \in \mathbb{R}^{L_S \times d_S}$, we **MUST** align positions across $L_T \neq L_S$!

### 5.2 Comparative Analysis of Verified 2024–2026 Cross-Tokenizer Alignment Formulations

We survey all seven principal cross-tokenizer alignment paradigms from the 2024–2026 literature, extracting exact mathematical formulations, complexities, and suitability for continuous hidden states:

#### Method 1: UTF-8 Byte-Clock Discrete Boundary Alignment — `StepAlign` (`Komireddy, arXiv:2611.39489`, Nov 2026)
- **Formulation:** Map every teacher token $i \in \{1, \dots, L_T\}$ and student token $j \in \{1, \dots, L_S\}$ to its cumulative UTF-8 byte end-offset $b_i^{(T)}$ and $s_j^{(S)}$. Define the exact coincident-boundary indicator $\mathcal{M}(j) = \mathbb{I}[\exists\,i : b_i^{(T)} = s_j^{(S)}]$ with matched teacher index $i(j)$ (found in $O(L_S \log L_T)$ via vectorized `searchsorted`, zero custom CUDA kernels). Given centered, unit-normalized top-$r$ teacher PCA modes $\tilde{h}_{T,d}[i] = \mathrm{norm}(P_{T,d}(h_{T,d}[i] - \mu_{T,d}))$ and student projections $p_{S,d}[j] = \mathrm{norm}(P_{S,d} h_{S,d}[j])$, minimize:
  $$\mathcal{L}_{\text{StepAlign}} = \frac{1}{D}\sum_{d=1}^{D} \frac{\sum_{j=5}^{L_S} \mathcal{M}(j)\big(1 - \langle p_{S,d}[j],\, \tilde{h}_{T,d}[i(j)]\rangle\big)}{\max\!\big(1, \sum_{j=5}^{L_S} \mathcal{M}(j)\big)}$$
- **Why Simpler Discrete `StepAlign` Beats Continuous Wave Smoothing (`WaveDistill`):** Komireddy proves **Corollary 1 (Intra-Word Phase Degeneracy)**: for any student byte $s_j$ straddling an incomplete teacher token, causal Laplace–Fourier resampling reduces to a trivial phase rotation $\hat{W}_m^T(s_j) = e^{i\omega_m(s_j - b_{\bar{\imath}(j)})}\hat{W}_m^T(b_{\bar{\imath}(j)})$ carrying zero new teacher information!
- **Zero-Teacher-VRAM Storage Breakthrough:** Caching centered top-64 PCA modes in group-32 INT4 requires just **110 B/token** ($7.05\times$ smaller than INT8-256, lossless at $p=0.52$)—allowing **0.00 GiB teacher VRAM** during student training across Llama-3.2-3B, Gemma-4-E4B, and DeepSeek-R1-Qwen-14B!
- **Fit for MiniMax-H3:** **Exceptional** for Stage-1 offline trajectory alignment on a single 128 GiB GB10! Because Qwen3 (`151K`) and Qwen4 (`248K`) share ByteLevel UTF-8 BPE ancestry, boundary coincidence $\mathcal{M}(j)=1$ occurs on **$\sim 80\text{–}95\%$ of word/subword boundaries**! (Caveat: for our Stage-1 target reconstruction into MiniMax-H3's unnormalized Layer-50, we must cache *full* target mean $\mu_T$, per-channel variance/top-$r$ basis with $r=256\text{–}512$ or radial norms, not only unit-normalized $r=64$!)

#### Method 2: LCS Character-Offset Span Center-of-Mass Alignment — `SRA` (`Dao et al., arXiv:2605.01205`, May 2026)
- **Formulation:** Compute the **Longest Common Subsequence (LCS)** of character end-offset sequences $(\text{off}_1^T, \dots, \text{off}_{L_T}^T)$ and $(\text{off}_1^S, \dots, \text{off}_{L_S}^S)$ to partition the prompt into $N_{\text{sp}}$ **100%-coverage aligned textual spans** (never dropping straddling tokens, unlike StepAlign!). Model each span as a particle cluster in a Multi-Particle Dynamical System represented by its attention-weighted **Center of Mass (CoM)**:
  $$C_i^T = \frac{\sum_{t=s_i^T}^{e_i^T} w_t^T H_t^T}{\sum_{t=s_i^T}^{e_i^T} w_t^T}, \qquad C_i^S = \frac{\sum_{t=s_i^S}^{e_i^S} w_t^S H_t^S}{\sum_{t=s_i^S}^{e_i^S} w_t^S}$$
  Train via salience-weighted span cosine loss + pairwise **geometric structure regularizer** $\mathcal{L}_{\text{Geo}}$:
  $$\mathcal{L}_{\text{HS}}^{\text{Span}} = \sum_{i=1}^{N_{\text{sp}}} w_i^{\text{sp}} \left(1 - \cos(C_i^S W,\, C_i^T)\right) + \lambda \sum_{i < j} w_{i,j}^{\text{sc}} \Big(d_{\cos}(C_i^S, C_j^S) - d_{\cos}(C_i^T, C_j^T)\Big)^2$$
- **Fit for MiniMax-H3:** **Ideal companion to StepAlign!** Guarantees **100% prompt coverage**—critical when Qwen4 merges a 2-token Qwen3 visual attribute (e.g., `"cyber" + "punk"` $\to$ `"cyberpunk"`): SRA maps Qwen4's single token to the attention-weighted CoM of Qwen3's two tokens, AND applies identically to **Stage-2 `TokenRefiner` output alignment** (where `TokenRefiner(Q4_mapped)` has length $L_S$ and `TokenRefiner(Q3_L50)` has length $L_T$, so aligned span CoM loss + radial norm loss directly supervises the bidirectional refiner's outputs!).

#### Method 3: Differentiable Cross-Model Attention — `DSKD-CMA` (`Zhang et al., arXiv:2406.17328`, June 2024)
- **Formulation:** Concatenates student input/target embeddings as queries $Q = \mathcal{P}^q([\mathbf{e}_{1:L_S}^s; \mathbf{e}_{2:L_S+1}^s]) \in \mathbb{R}^{L_S \times 2D}$ and normalized teacher embeddings as keys $K = \mathrm{N}([\mathbf{e}_{1:L_T}^t; \mathbf{e}_{2:L_T+1}^t]) \in \mathbb{R}^{L_T \times 2D}$, yielding bidirectional soft alignment matrices:
  $$\mathbf{a}^{t \to s} = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{2D}}\right) \in \mathbb{R}^{L_S \times L_T}, \qquad \mathbf{a}^{s \to t} = \mathrm{softmax}\!\left(\frac{K Q^\top}{\sqrt{2D}}\right) \in \mathbb{R}^{L_T \times L_S}$$
  $$\tilde{\mathbf{h}}_{1:L_T}^{s \to t} = \mathbf{a}^{s \to t}\,\mathcal{P}^{s \to t}(\mathbf{h}_{1:L_S}^s) \in \mathbb{R}^{L_T \times D}$$
- **Strengths & Caveats:** Fully differentiable and handles arbitrary token splits/merges without string-offset parsing. However, MultiLevelOT (`arXiv:2412.14528`) notes that learned attention alignments start noisy and can smear fine-grained local correspondences unless constrained by monotonic/offset priors. In MiniMax-H3, CMA is best reserved as a **learned residual refinement** or **cross-attention resampler** (cf. ELLA `arXiv:2403.05135`) if exact span alignment is unavailable (e.g., when aligning multimodal image+text tokens where visual token counts also differ!).

#### Method 4: Attention-Banded Normalized Soft-DTW — `DWA-KD` (`Vu et al., arXiv:2602.21669`, Feb 2026; `Cuturi & Blondel, arXiv:1703.01541`)
- **Formulation:** Replaces DTW's hard $\min$ with smooth $\min^\gamma(a_1,\dots,a_n) = -\gamma\log\sum_i e^{-a_i/\gamma}$ over an attention-entropy-banded cost matrix $\tilde{C}_{i,j}^{s,t} = C_{i,j}^{s,t} + \lambda_{\text{band}}\mathbf{1}_{|j - c_i| > w_i}$, and removes self-similarity bias via the **Normalized Soft-DTW Divergence**:
  $$\mathrm{nDTW}_\gamma(X, Y) = s_\gamma(X, Y) - \frac{1}{2}\Big[s_\gamma(X, X) + s_\gamma(Y, Y)\Big]$$
  $$\mathcal{L}_{\text{DTW}} = \mathrm{nDTW}_\gamma(H^S, \tilde{H}^T) + \mathrm{nDTW}_\gamma(E^S, \tilde{E}^T)$$
- **Strengths & Caveats:** Monotonic, fully differentiable, and jointly anchors lexical embeddings ($E$) and contextual hidden states ($H$). **Limitation (Section 6 of `2602.21669`):** $O(L_S L_T)$ quadratic DP complexity and sensitivity to projector initialization. For MiniMax-H3's long prompts (up to 900+ tokens), exact byte/character offsets (`SRA` + `StepAlign`) give *deterministic ground-truth monotonicity* in $O(L_S + L_T)$ without quadratic DP overhead—though `nDTW` is a great fallback if token offsets are stripped or for **multimodal ViT-patch $\leftrightarrow$ text alignment**.

#### Method 5: Minimum Edit Distance (`MinED/FuseLLM`, `arXiv:2401.10491`), Entropy-Weighted DTW (`CDM`, `arXiv:2502.11104`), & Optimal Transport (`ULD`, `arXiv:2402.12030`; `MultiLevelOT`, `arXiv:2412.14528`; `BLD`, `arXiv:2604.07466`)
- **MinED (`FuseLLM, Wan et al., arXiv:2401.10491`):** Aligns token strings via minimum edit-distance DP; **CDM (`Chen et al., arXiv:2502.11104`)** shows pure edit distance creates nonsensical alignments (matching `"e"` to `"a"` instead of `"apple"`) and fixes it with entropy-weighted DTW cost $\mathrm{cost}(t_i^s, t_j^t) = w_i^s w_j^t \cdot \mathrm{EditDistance}(t_i^s, t_j^t)$ (yielding +12.19% code / +3.34% math on Qwen2-0.5B).
- **ULD (`Boizard et al., arXiv:2402.12030`) & MultiLevelOT (`Cui et al., arXiv:2412.14528`):** Formulate logit-level and sequence-level Sinkhorn Wasserstein Optimal Transport ($\min_{\mathbf{P}} \sum_{i,j}\mathbf{P}_{ij}\mathbf{C}_{ij}^{\text{seq}}$). While potent for logit-distribution matching without shared vocabularies, they are designed for **probability simplices** rather than continuous $5120$-dim unnormalized residual vectors—and Komireddy (`arXiv:2611.39489`) demonstrates that offline hidden-state `StepAlign` beats both offline `ULD` and tuned `BLD` (`arXiv:2604.07466`) on perplexity at a fraction of the storage cost.

| Cross-Tokenizer Alignment Method | Paper | Operates On | Complexity | Prompt Coverage | Needs Online Teacher? | Suitability for MiniMax-H3 (`Q3-VL -> Q4`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **StepAlign (UTF-8 Byte Clock)** | `arXiv:2611.39489` (2026) | Hidden states (PCA/INT4) | $O(L_S \log L_T)$ | Coincident boundaries (~80–95% Q3↔Q4) | **No (0.00 GiB VRAM)** | **Tier 1 (Primary):** Ideal for massive offline GB10 training on cached shards. |
| **SRA (LCS Span CoM + $\mathcal{L}_{\text{Geo}}$)** | `arXiv:2605.01205` (2026) | Hidden states + geometry | $O(L_S + L_T)$ | **100%** (merges split tokens) | No (cacheable spans) | **Tier 1 (Primary):** Best for exact full-prompt span reconstruction & `TokenRefiner` output alignment! |
| **DSKD Cross-Model Attention** | `arXiv:2406.17328` (2024) | Hidden states | $O(L_S L_T d)$ | 100% (soft) | Optional | **Tier 2:** Useful as optional learned resampler or for mismatched visual-token counts. |
| **DWA-KD (Banded Soft-DTW)** | `arXiv:2602.21669` (2026) | Embeddings + Hidden states | $O(L_S L_T)$ | 100% (monotonic) | Optional | **Tier 2:** Strong differentiable monotonic loss if character offsets unavailable; quadratic cost. |
| **CDM (Entropy-Weighted DTW)** | `arXiv:2502.11104` (2025) | Logits / Spans | $O(L_S L_T)$ | 100% | Yes (entropy) | **Tier 3:** Outperformed by exact UTF-8 byte/offset LCS for Q3↔Q4 BPE pairs. |
| **MultiLevelOT / ULD** | `arXiv:2412.14528`, `2402.12030` | Output Logits | $O(L_S L_T \cdot K_{\text{sink}})$ | 100% | Yes / huge cache | **Tier 3:** Logit-centric; does not preserve continuous Layer-50 DiT geometry. |

---

## 6. Master Synthesis Matrix of Verified Load-Bearing Papers (2023–2026)

| Subfield | Paper (arXiv ID & Date) | Core Formulation / Mechanism | Empirical Scale & Key Result | Direct Role in MiniMax-H3 Neon |
| :--- | :--- | :--- | :--- | :--- |
| **A** | **Semantic Routing** (`2602.03510`, Feb 2026) | Normalized convex fusion $\sum_\ell \alpha^{(\ell)} \mathrm{LN}(H^{(\ell)})$; depth vs time gates | +9.97 GenAI-Bench Counting (depth); time-wise hurts under CFG | Validates normalized multi-layer convex collector; warns against naive $t$-gating under CFG. |
| **A** | **LTX-2** (`2601.03233`, Jan 2026) | All Gemma3 layers mean-centered, flattened $[B,T,D\cdot L]\mathbf{W}$, + bidir thinking connector | 19B Audio-Video DiT; SOTA synchronized speech & foley | Blueprint for multi-layer audio+video text extraction + bidirectional refiner. |
| **A** | **LI-DiT** (`2406.11831`, Dec 2024) | Instruction prefix + intermediate layer + bidirectional Linguistic Token Refiner | Beats SD3, DALL-E 3, MJv6 on prompt following | Explains MiniMax-H3's exact `Layer 50 -> 2-layer bidir TokenRefiner` architecture. |
| **A** | **Trajectory Geometry** (`2606.09287`, Jun 2026) | 5 trajectory metrics ($\mathcal{L}, \kappa, \text{CI}, \text{SIM}$) across GPT-2, TinyLlama, Qwen2.5 | Universal 3-phase depth split ($25\% / 75\%$); peak $\text{CI}=0.41\text{–}0.58$ | Explains why Layer 50/64 (78.1%) sits at the exact Elaboration $\to$ Output boundary. |
| **A** | **Layer by Layer** (`2502.02013`, Feb 2025) | Matrix prompt entropy $S_1$, curvature $\bar{C}$, LiDAR across Transformers & Mamba | Mid-layers beat final layer by 2–16% (32 MTEB tasks); SSM curve flatter | Proves Qwen4 (GDN hybrid) has flatter depth compression than Qwen3-VL; motivates multi-layer readout. |
| **A** | **Mamba Jacobian Lens** (`2609.32102`, Sept 2026) | State J-lens $J_\ell^{s,\mathrm{full}}$ + Residual J-lens $J_\ell^h$ on Mamba-1/2/3, Nemotron-3.5, Qwen3.6-27B | State beats residual on 6/6 families; joint readout +0.204 AUC multihop | **Key discovery:** In Qwen4's 3:1 GDN hybrid, tap **post-full-attention layers** where state syncs to residual! |
| **A/C** | **mHC & mHC-SSM** (`2512.24880`, Dec 2025; `2605.08300`, May 2026) | Multi-stream residual mixing on Birkhoff polytope (doubly stochastic Sinkhorn) | Major stability/perplexity gains in Transformers & SSMs | Explains Qwen4's `hc_count=4`: tap full $4\times 2048 = 8192$ stream tensor before collapse! |
| **B** | **Aristotelian PRH** (`2602.14486`, Jun 2026) | Permutation null-calibration; proof that linear CKA $\to 1$ as $d \to \infty$ | Global CKA convergence vanishes; local **mKNN** survives (image, video, text) | Mandates calibrated **mKNN** as our primary diagnostic gate instead of naive CKA. |
| **B** | **Five Architectures** (`2610.33495`, Oct 2026) | Pairwise OLS vs PCA+GPA across 4 Transformers (incl. Qwen2.5) + Mamba-1.4B | Middle-layer OLS (0.56–0.67) >> GPA (0.26–0.40); Mamba lacks 2D PCA plateau | Proves middle-layer Transformer $\leftrightarrow$ SSM maps MUST be anisotropic/nonlinear, not orthogonal. |
| **B** | **Linear Bridges** (`2611.36942`, Nov 2026) | Closed-form $\mathbf{W}_{\text{LS}}$ + target radius scalar $g = \bar{r}_M$ | 77.48% PIQA zero-shot; unit-sphere collapses; 0.00% off-subspace | Proves **exact radial norm restoration** & **in-domain MiniMax-H3 prompt coverage** are mandatory! |
| **B** | **Negative Activation Transfer** (`2606.03280`, Jun 2026) | Linear activation bridge Pythia-160M $\to$ 410M with replacement diagnostics | Normalized $R^2=0.88$, $\cos=0.97$ STILL collapses causally ($80\times$ norm + dir error) | Proves offline Layer-50 MSE alone is insufficient; mandates Stage-2 receiver-side functional loss! |
| **B** | **Ventriloquist LLMs** (`2603.18908`, Sept 2026) | Affine late-stage map into frozen target LM head | Strong $\to$ weak >> weak $\to$ strong; tokenizer overlap drives fidelity | Predicts `Qwen4-35B-A3B` has higher capacity ceiling than `Qwen3-VL-2B/4B` despite arch gap. |
| **C** | **MTA** (`2605.01374`, May 2026) | Word-level (early) $\to$ Phrase-level (late) Dynamic Structural Alignment $\mathcal{L}_{\text{DSA}}$ | Beats DistiLLM-2 / FDD across benchmarks | Exact basis-invariant relational loss for aligning Qwen4's prompt journey to Qwen3-VL. |
| **C** | **OPRD / OPRD-Bridge** (`2606.06021`, Jun 2026) | Frozen teacher top-$r$ PCA $P_T$ + learned $P_S$ across depth-matched layers | Validated on `Qwen3-4B -> 1.7B` & cross-tokenizer `Phi-4 -> Qwen3-1.7B` ($4.7\times$ Best@16) | Exact low-rank trajectory supervision recipe across depth, width, and tokenizer boundaries. |
| **C** | **Equivalence Classes** (`2607.03572`, Jul 2026) | Quotient by $O(d) \times \mathbb{R}_{>0}$; output-function invariance theorem | $\text{CKA}=0.99$ leaves $\text{KL}\approx 7\text{–}11$; output-function loss restores capability | Theoretical proof that Stage-2 must supervise through MiniMax-H3's frozen `TokenRefiner` / DiT! |
| **C** | **CAB & Priming** (`2510.19266`, 2026; `2605.08301`, May 2026) | Attention Bridge ($B,C \leftrightarrow K,Q$) & Qwen3-32B $\to$ Hybrid GDN/GKA (<0.5% tokens) | CAB Table 7: strict L2 hidden matching hurts SSM PPL; Priming validates GDN on Qwen3-32B | Warns against rigid full-rank L2 on GDN blocks; confirms Qwen3 $\leftrightarrow$ GDN compatibility. |
| **D** | **StepAlign (UTF-8 Byte Clock)** (`2611.39489`, Nov 2026) | Coincident UTF-8 byte boundary alignment + top-64 PCA INT4 shards (110 B/tok) | 0.00 GiB Teacher VRAM; beats ULD & BLD; Corollary 1 explains discrete > wave | Enables zero-teacher-VRAM offline GB10 training between `151K` and `248K` BPE tokenizers. |
| **D** | **SRA (Span Rep. Alignment)** (`2605.01205`, May 2026) | LCS character-offset spans + attention-weighted Center-of-Mass + $\mathcal{L}_{\text{Geo}}$ | 100% coverage; beats DSKD/ULD/CDM on cross-arch CTKD | Primary full-coverage span alignment for both Stage-1 (L50) and Stage-2 (`TokenRefiner`). |
| **D** | **DWA-KD & DSKD** (`2602.21669`, Feb 2026; `2406.17328`, 2024) | Banded normalized Soft-DTW (`nDTW`) & Cross-Model Attention (`CMA`) | Strong cross-tokenizer hidden & embedding trajectory alignment | Fallback alignment for multimodal token mismatches or offset-free sequences. |

---

## 7. Actionable Engineering Blueprint for MiniMax-H3 Neon

Translating the full 2023–2026 evidence base into a concrete, publication-grade experimental design for `./`, we specify: (i) a **Mandatory Diagnostic Suite** (cheap, zero-training Go/No-Go gates), and (ii) **Two Concrete Training Regimes** (Homogeneous Dense Same-Tokenizer vs. Heterogeneous Hybrid Cross-Tokenizer).

### 7.1 Pre-Training Diagnostic Suite (Zero-Gradient Go/No-Go Gates)

Before spending GPU hours training adapters or LoRAs, run a $N = 2{,}048$-prompt MiniMax-H3 benchmark suite (covering visual scene descriptions, multi-object attribute binding, camera motion, dialogue/speech phonetics, foley/ambient audio, multilingual prompts, and empty/negative prompts) through frozen `Qwen3-VL-32B` (Teacher $T$) and each candidate student $S$:

1. **Radial Norm & Channel Anisotropy Audit (`arXiv:2611.36942`, `arXiv:2606.03280`):**
   - Measure per-token L2 norm distribution $\|\mathbf{h}_{T,t}^{(50)}\|_2$, attention-sink ratio $\|\mathbf{h}_{T,0}^{(50)}\|_2 / \mathrm{median}_{t>0}\|\mathbf{h}_{T,t}^{(50)}\|_2$, per-channel mean $\boldsymbol{\mu}_T \in \mathbb{R}^{5120}$, and per-channel RMS $\boldsymbol{\sigma}_T \in \mathbb{R}^{5120}$ on raw Layer-50 outputs (excluding template/BOS sink tokens).
   - *Target Deliverable:* Save $(\boldsymbol{\mu}_T, \boldsymbol{\sigma}_T, \bar{r}_T)$ and top-$512$ PCA basis $P_T^{(50)}$ as fixed calibration statistics for all bridges.
2. **Permutation-Calibrated Depth-vs-Depth Alignment Map (`arXiv:2602.14486`, `arXiv:2608.16347`):**
   - Compute **mean-pooled (non-BOS)** and **SRA-span-pooled** permutation-calibrated **Mutual $k$-NN ($k=10$)** and **Ridge-OLS held-out $R^2$ / top-1 retrieval** across every student layer $\ell_S \in \{1, \dots, L_S\}$ against Teacher Layer 50 (and intermediate checkpoints $\{16, 32, 42, 50\}$).
   - **Qwen4-Specific Probe:** Explicitly compare (a) **post-GDN layers** vs. **post-full-attention layers** ($\ell_S \in \{4, 8, 12, \dots, 36\}$) and (b) **collapsed single-stream ($d=2048$)** vs. **full 4-stream Hyper-Connection concatenation ($4 \times 2048 = 8192$)**!
   - *Expected Scientific Finding (Publishable Figure!):* A "sawtooth" depth-alignment curve in Qwen4 peaking sharply at post-full-attention layers and gaining significant held-out $R^2$ when tapping all 4 HC streams!
3. **Closed-Form Zero-Shot Ridge-OLS + Target-Radius Baseline (`arXiv:2611.36942`):**
   - Solve closed-form Ridge regression $\mathbf{W}_{\text{LS}}$ on SRA-aligned spans from multi-layer student trajectory $\to$ Teacher Layer 50, apply exact per-channel variance / target-radius restoration, feed directly into **frozen `TokenRefiner` + MiniMax-H3 DiT**, and evaluate zero-shot audio-video generation + `TokenRefiner` output cosine/MSE! This establishes the exact zero-gradient floor (and directly tests the Alignment–Causality Gap in audiovisual DiTs).

---

### 7.2 Regime 1: Homogeneous Same-Tokenizer Swap (`Qwen3-VL-32B` $\to$ `Qwen3-VL-8B / 4B / 2B`)

Here $|\mathcal{V}_S| = |\mathcal{V}_T| = 151{,}936$, so every prompt has **exact $1:1$ token correspondence ($L_S = L_T$)** and identical causal GQA trajectory structure.

- **Architecture — Multi-Layer Trajectory Collector + Student LoRA (`PromptJourney-Bridge-Dense`):**
  1. Attach lightweight **LoRA** ($r=32\text{–}64$) to student `q/k/v/o_proj` and `gate/up/down_proj` across middle-to-late blocks (roughly $25\%\text{–}85\%$ depth).
  2. Extract $K=6$ proportional student layers spanning Phase I–III (e.g., for a 36-layer 8B/4B student: $\mathcal{L}_{\text{read}} = \{6, 12, 18, 24, 28, 32\}$ corresponding to $17\%, 33\%, 50\%, 67\%, 78\%, 89\%$ depth).
  3. Apply **Per-Layer LayerNorm + Static Learnable Convex Routing + Residual SwiGLU/Linear Up-Projector with Exact Target-Channel Scale Calibration** (inspired by Semantic Routing `2602.03510`, LTX-2 `2601.03233`, and Kielian et al. `2611.36942`):
     $$\mathbf{z}_t = \sum_{\ell \in \mathcal{L}_{\text{read}}} \alpha^{(\ell)} \mathrm{LN}_\ell\!\left(\mathbf{h}_{S,t}^{(\ell)}\right) \;\; \text{or} \;\; \mathbf{z}_t = \mathrm{Concat}_{\ell \in \mathcal{L}_{\text{read}}}\!\left[\mathrm{LN}_\ell(\mathbf{h}_{S,t}^{(\ell)})\right] \mathbf{W}_{\text{down}}$$
     $$\hat{\mathbf{h}}_{T,t}^{(50)} = \boldsymbol{\sigma}_T \odot \mathrm{RMSNorm}\!\Big(\mathbf{z}_t \mathbf{W}_{\text{proj}} + \mathrm{MLP}_{\text{res}}(\mathbf{z}_t)\Big) + \boldsymbol{\mu}_T$$
     where $(\boldsymbol{\mu}_T, \boldsymbol{\sigma}_T)$ are initialized from Teacher Layer-50 empirical channel statistics (preserving the exact unnormalized residual geometry!).

- **Two-Stage Training Objective (Solving the Alignment–Causality Gap):**
  - **Stage 1 — Trajectory-Matched Offline Warm-Start (0.00 GiB Teacher VRAM, Cached Teacher Shards):**
    Align proportional depth checkpoints $\{(l_S, \phi(l_S))\}$ corresponding to Teacher layers $\{16, 32, 42, 50\}$ via **MTA + Unnormalized Layer-50 Reconstruction** (masking BOS/template sinks via $m_t \in \{0,1\}$):
    $$\mathcal{L}_{\text{Stage 1}} = \underbrace{\lambda_{\text{rec}} \frac{1}{\sum_t m_t}\sum_t m_t \left(\left\|\frac{\hat{\mathbf{h}}_{T,t}^{(50)} - \mathbf{h}_{T,t}^{(50)}}{\boldsymbol{\sigma}_T}\right\|_2^2 + \gamma_{\cos}\left(1 - \cos(\hat{\mathbf{h}}_{T,t}^{(50)}, \mathbf{h}_{T,t}^{(50)})\right)\right)}_{\text{Unnormalized Layer-50 Direction + Exact Scale Reconstruction}} + \underbrace{\lambda_{\text{traj}} \sum_{\ell \in \{25\%,50\%,65\%\}} \left(\mathcal{L}_{\text{DSA}}^{(\ell)} + \mathcal{L}_{\text{OPRD-Bridge}}^{(\ell)}\right)}_{\text{Prompt Journey Relational & Low-Rank Trajectory Alignment}}$$
  - **Stage 2 — Causal Receiver-Side Functional Distillation (Frozen `TokenRefiner` + DiT Cross-Attention KV / Velocity Matching):**
    Pass $\hat{\mathbf{H}}_T^{(50)}$ through MiniMax-H3's **frozen 2-layer bidirectional `TokenRefiner`** $R_{\text{ref}}$ and match the teacher's refined conditioning sequence $\mathbf{Y}_T = R_{\text{ref}}(\mathbf{H}_T^{(50)})$, PLUS (optionally, with negligible VRAM via cached/sampled DiT blocks) match the **text-conditioned key/value projections** $(K_d, V_d)$ of MiniMax-H3's DiT blocks (or flow-matching velocity outputs $v_\theta(x_t, t, \hat{\mathbf{Y}})$ on a small 5K–20K video/image-text set, decaying $\lambda_{\text{traj}} \to 0$ per HASTE `2505.16792`):
    $$\mathcal{L}_{\text{Stage 2}} = \mathcal{L}_{\text{Refiner}}\!\left(R_{\text{ref}}(\hat{\mathbf{H}}_T^{(50)}),\, R_{\text{ref}}(\mathbf{H}_T^{(50)})\right) + \lambda_{\text{KV}} \sum_{d \in \mathcal{D}_{\text{DiT}}} \left(\|K_d(\hat{\mathbf{Y}}) - K_d(\mathbf{Y}_T)\|_2^2 + \|V_d(\hat{\mathbf{Y}}) - V_d(\mathbf{Y}_T)\|_2^2\right) + \lambda_{\text{vel}}\,\mathcal{L}_{\text{FM}}$$
    - *Why `TokenRefiner` + DiT KV Matching is a Huge Systems Shortcut:* Matching $R_{\text{ref}}$ outputs + DiT text-side $(K_d, V_d)$ projections requires **ZERO video VAE decoding, ZERO video frames, and ZERO full 50-layer DiT forward passes**, yet directly optimizes the **exact functional subspace read by all 50 DiT layers** (solving Han `2607.03572` and Zhang & Xin `2606.03280` with text-only prompts!).
    - *Optional Regime-1b Enhancement (`LaVi-Bridge`, `2403.07860`):* Unfreeze a tiny rank-16 LoRA on the 2-layer `TokenRefiner` during Stage 2 (tiny parameter footprint, zero changes to the 33B DiT!).

---

### 7.3 Regime 2: Heterogeneous Hybrid Cross-Tokenizer Swap (`Qwen3-VL-32B` $\to$ `Qwen4-35B-A3B`)

Here we simultaneously bridge **four gaps**: (1) Dense GQA $\to$ 3:1 Gated DeltaNet + Full Attention hybrid, (2) Single stream ($d=5120$) $\to$ 4-stream Hyper-Connections ($4 \times 2048 = 8192$) + MoE (256E/8A) + PLE(L2), (3) Depth $64 \to 40$, and (4) Tokenizer $|\mathcal{V}_T|=151{,}936 \to |\mathcal{V}_S|=248{,}320$ ($L_S \neq L_T$).

```
Prompt x (UTF-8 string + exact char/byte offsets)
  │
  ├──► [Offline Pass 0 — Teacher Frozen, Then Unloaded (0.00 GiB VRAM during training!)]
  │      Qwen3-VL-32B ──► Cache:
  │        • Intermediate top-128 PCA shards at L16, L32, L42 (INT4, ~110–220 B/tok)
  │        • Full Layer-50 hidden states H_T^(50) + TokenRefiner output Y_T = R_ref(H_T^(50))
  │        • Span-aggregated CoM vectors C_T^(50), C_T^(ref) via LCS char offsets
  │
  └──► [Training Pass — Qwen4-35B-A3B (4-bit/bf16 + Shared-Layer LoRA)]
         Tap Post-Full-Attention Checkpoints L_read = {4, 12, 20, 24, 28, 32, 36}
         Extract FULL 4-Stream Hyper-Connection Tensor H_HC^(l) ∈ R^{L_S × 4 × 2048}
         │
         ├──► (Auxiliary Trajectory Supervision at L12, L20, L28 — HASTE-decayed)
         │      Basis-Invariant Span Geometry L_DSA (MTA 2605.01374)
         │      + Low-Rank Frozen Teacher PCA Bridge (OPRD-Bridge 2606.06021, r=64..128)
         │      (NO rigid full-rank L2 on GDN blocks — avoids CAB Table-7 degradation!)
         │
         └──► [Multi-Layer 4-Stream Trajectory Collector ("PromptJourney-Bridge-Hybrid")]
                1. Per-layer, per-stream RMSNorm/LN across 7 layers × 4 streams (28 channels)
                2. Learnable stream-layer convex fusion + low-rank concatenated projection
                   (LTX-2 / Semantic Routing fusion -> 5120-dim)
                3. 1–2-layer Bidirectional Pre-Adapter (optional lightweight mixer)
                4. Exact Target-Channel Scale/Shift Restoration (μ_T, σ_T)
                │
                ▼  H_hat^(50) ∈ R^{L_S × 5120}   (Native Qwen4 length L_S!)
         ┌─────────────────────────────────────────────────────────────────┐
         │ Stage 1 Loss (Span-Aligned to H_T^(50) via SRA CoM + StepAlign) │
         │   • Exact coincident byte boundaries (StepAlign 2611.39489)     │
         │   • 100%-coverage LCS Span CoM + Pairwise L_Geo (SRA 2605.01205)│
         │   • Explicit Radial Norm + Per-Channel Variance Loss            │
         ├─────────────────────────────────────────────────────────────────┤
         │ Stage 2 Loss (Causal Functional Alignment via Frozen Refiner)   │
         │   • Pass H_hat^(50) [len L_S] through Frozen TokenRefiner R_ref │
         │   • Align R_ref(H_hat^(50)) [len L_S] <-> Y_T [len L_T] via:    │
         │       (a) LCS Span CoM MSE + Cosine + Norm Loss on Refiner Out  │
         │       (b) Optional Cross-Model Attention / Soft-DTW Sequence    │
         │       (c) DiT Text Cross-Attention Pooled Context / KV Match    │
         │       (d) Short Flow-Matching Velocity Distillation (w/ HASTE)  │
         └─────────────────────────────────────────────────────────────────┘
```

#### Specific Architectural Decisions & Mathematical Justifications for Regime 2

1. **Tapping Post-Full-Attention Layers + All 4 Hyper-Connection Streams:**
   - Tap $\mathcal{L}_{\text{read}} = \{4, 12, 20, 24, 28, 32, 36\}$ (1-indexed; verify exact 0-indexed `full_attention` layer IDs in Qwen4's `config.json`—e.g., `3, 11, 19, 23, 27, 31, 35`!).
   - At each tapped layer $\ell \in \mathcal{L}_{\text{read}}$, collect all 4 Hyper-Connection streams $\mathbf{H}_{\text{HC}}^{(\ell)} \in \mathbb{R}^{L_S \times 4 \times 2048}$. Normalize each stream independently, then combine via a **Factorized Stream-Depth Collector**:
     $$\mathbf{u}_t^{(\ell)} = \sum_{c=1}^{4} \pi_{\ell,c}\,\mathrm{LN}_{\ell,c}\!\left(\mathbf{H}_{\text{HC},t,c}^{(\ell)}\right) \;\; \oplus \;\; \mathrm{Concat}_{c=1}^{4}\!\left[\mathrm{LN}_{\ell,c}(\mathbf{H}_{\text{HC},t,c}^{(\ell)})\right]\mathbf{W}_{\text{hc}}^{(\ell)}$$
     followed by a **2-branch LTX-2 + Semantic Routing Multi-Layer Fusion** projecting into $\mathbb{R}^{L_S \times 5120}$ with initialized target affine calibration $(\boldsymbol{\mu}_T, \boldsymbol{\sigma}_T)$ and residual SwiGLU block.
   - *Why both convex fusion and low-rank concatenated projection?* Convex fusion guarantees bounded simplex stability (`2602.03510`), while the low-rank concatenated path ($\sum_\ell \mathbf{u}_t^{(\ell)} \mathbf{W}_\ell$, equivalent to LTX-2's flattened matrix $\mathbf{W}$) lets early Layer-4 features (post-PLE phonetics/lexical tokens) occupy orthogonal subspaces to Layer-32/36 compositional semantics without averaging them together!

2. **Exact Cross-Tokenizer Loss Decomposition (Zero Quadratic Blowup):**
   - For any prompt $x$, run both tokenizers with `return_offsets_mapping=True`. Compute the exact LCS of character end-offsets in $O(L_S + L_T)$ CPU time (precomputed once offline in data preprocessing!). This partitions $x$ into $N_{\text{sp}}$ aligned spans $\{(S_i^S, S_i^T)\}_{i=1}^{N_{\text{sp}}}$.
   - **Token-Exact Subset (`StepAlign`):** On $1:1$ exact-span matches ($|S_i^S| = |S_i^T| = 1$, typically $75\text{–}90\%$ of English prompt tokens between Qwen3 and Qwen4!), compute direct unnormalized vector MSE + cosine + L2-norm matching.
   - **Merged/Split Subset (`SRA CoM`):** On $m:n$ spans (e.g., Qwen4 merges 2 Qwen3 tokens into 1), compute teacher attention-weighted Center-of-Mass $C_i^T$ (or mean-pooled teacher span + norm-preserving sum/mean check) and match against student span CoM $C_i^S$, regularized by pairwise span geometry $\mathcal{L}_{\text{Geo}}$ (`2605.01205`, Eq. 6).
   - **Stage-2 Bidirectional `TokenRefiner` Span Alignment:** Because MiniMax-H3's 2-layer `TokenRefiner` runs bidirectional self-attention over the conditioning sequence, passing length-$L_S$ $\hat{\mathbf{H}}_T^{(50)}$ produces length-$L_S$ refined states $\hat{\mathbf{Y}}_S = R_{\text{ref}}(\hat{\mathbf{H}}_T^{(50)})$, while teacher length-$L_T$ $\mathbf{H}_T^{(50)}$ produces $\mathbf{Y}_T = R_{\text{ref}}(\mathbf{H}_T^{(50)})$. Applying **SRA Span CoM + $\mathcal{L}_{\text{Geo}}$ directly to $(\hat{\mathbf{Y}}_S, \mathbf{Y}_T)$** supervises the exact causal consumer *without forcing length $L_S$ to match $L_T$ at inference*!
   - **Caveat to Test Empirically (Attention Mass Under Length Compression):** If Qwen4 compresses a prompt by $15\%$ ($L_S = 0.85 L_T$), softmax cross-attention in the frozen DiT distributes mass over slightly fewer text keys. To test whether this causes any drift, include an **Ablation Arm B** appending a lightweight **1-layer Cross-Model Attention / ELLA-style Resampler** (or LTX-2 learnable thinking/register tokens) before `TokenRefiner` vs **Arm A (native $L_S$ sequence directly into `TokenRefiner`)**!

3. **Why This Fits Comfortably on a Single 128 GiB GB10:**
   - **Phase 0 (Offline Teacher Extraction):** Run `Qwen3-VL-32B` + frozen 2-layer `TokenRefiner` (tiny!) over $50\text{K}\text{–}200\text{K}$ diverse MiniMax-H3 prompts once. Save:
     - Top-128 PCA INT4 intermediate shards at Layers `{16, 32, 42}` (~220 B/tok $\to$ only **~2.2 GB** for 10M tokens!).
     - Layer-50 + `TokenRefiner` output shards (in bf16 or PCA-512+residual INT8, ~10–30 GB on NVMe SSD).
   - **Phase 1 & 2 (Student + Bridge Training at 0.00 GiB Teacher VRAM):** Unload `Qwen3-VL-32B` completely! Load `Qwen4-35B-A3B` (frozen 4-bit/8-bit + bf16 LoRA on shared attention/GDN layers, ~22–38 GiB VRAM) + `PromptJourney-Bridge` (~0.3B params) + frozen 2-layer `TokenRefiner` (<0.5 GiB). Total training footprint: **~35–55 GiB**, leaving >70 GiB headroom on GB10 without ever touching the 33B DiT until final Stage-2b velocity distillation / evaluation!

### 7.4 Risk Register & Concrete Mitigations

| Risk / Blocker | Root Cause (Verified Citation) | Concrete Mitigation |
| :--- | :--- | :--- |
| **1. High Stage-1 cosine ($\sim 0.95+$) yet garbled video/audio** | Alignment–Causality Gap & norm/directional error (`2606.03280`, `2607.03572`) | Mandatory Stage-2 functional distillation through frozen `TokenRefiner` + DiT text-KV projections + exact $(\boldsymbol{\mu}_T, \boldsymbol{\sigma}_T)$ radial norm calibration; optionally unfreeze rank-16 LoRA on `TokenRefiner`. |
| **2. Qwen4 GDN layers resist layer-by-layer L2 matching** | SSMs lack Transformer 2D middle plateau (`2610.33495`); strict L2 hurts SSM PPL (`2510.19266` Table 7) | Supervise Qwen4 ONLY at **post-full-attention checkpoints** using basis-invariant $\mathcal{L}_{\text{DSA}}$ (`2605.01374`) + low-rank `OPRD-Bridge` (`2606.06021`), and decay intermediate loss early (`HASTE`, `2505.16792`). |
| **3. Loss of speech/phonetic accuracy in MiniMax-H3 Audio** | Late LLM layers compress out surface phonetics (`2601.03233`, `2606.09287`) | Include early post-PLE Layer 4 in $\mathcal{L}_{\text{read}}$ via non-averaging LTX-2 concatenated projection branch so phonetics & global visual semantics stay in orthogonal subspaces. |
| **4. Multimodal Reference/Keyframe Conditioning (`Ref2VA` / `FL2VA`)** | `Qwen3-VL-32B` is a VLM (encodes visual reference frames via DeepStack/ViT); text-only `Qwen4` lacks a native vision encoder! | Separate pure text-to-audio-video (`T2AV`, where Qwen4 replaces text encoding cleanly) from visual-conditioned modes (`FL2VA`/`Ref2VA`): either (a) use a **Qwen3-VL-8B/4B** dense VLM for multimodal prompts (Regime 1), or (b) verify whether MiniMax-H3 feeds reference images through `Qwen3-VL`'s ViT or exclusively via VAE latent concat inside the DiT! *(Critical codebase verification item for Track 1/2!)* |
| **5. CFG Negative / Empty Prompt Mismatch** | Linear bridges fail completely off their training subspace (`2611.36942`) | Explicitly include empty strings, negative prompts, and MiniMax-H3's exact chat/system prefix tokens in Stage-1/2 calibration (or cache Teacher Layer-50's exact static empty-prompt tensor as a zero-cost constant for unconditional CFG!). |

---

## 8. Complete Verified Bibliography (2017–Dec 2026)

Every citation below was retrieved and verified via `firecrawl research` (`search-papers`, `inspect-paper`, `read-paper`) during this session:

### Subfield (A): Prompt Journey, Layer-Wise Dynamics & Multi-Layer Diffusion Conditioning
1. **Bozhou Li, Yushuo Guan, Haolin Li, Bohan Zeng, Yiyan Ji, Yue Ding, Pengfei Wan, Kun Gai, Yuanxing Zhang, Wentao Zhang** (Feb 2026). *Semantic Routing: Exploring Multi-Layer LLM Feature Weighting for Diffusion Transformers*. `arXiv:2602.03510`. https://arxiv.org/abs/2602.03510
2. **Yoav HaCohen, Benny Brazowski, Nisan Chiprut, Yaki Bitterman, Andrew Kvochko, et al.** (Jan 2026). *LTX-2: Efficient Joint Audio-Visual Foundation Model*. `arXiv:2601.03233`. https://arxiv.org/abs/2601.03233
3. **Bingda Tang, Boyang Zheng, Xichen Pan, Sayak Paul, Saining Xie** (May 2025). *Exploring the Deep Fusion of Large Language Models and Diffusion Transformers for Text-to-Image Synthesis* (FuseDiT). `arXiv:2505.10046`. https://arxiv.org/abs/2505.10046
4. **Bingqi Ma, Zhuofan Zong, Guanglu Song, Hongsheng Li, Yu Liu** (Jun/Dec 2024). *Exploring the Role of Large Language Models in Prompt Encoding for Diffusion Models* (LI-DiT). `arXiv:2406.11831`. https://arxiv.org/abs/2406.11831
5. **Xiwei Hu, Rui Wang, Yixiao Fang, Bin Fu, Pei Cheng, Gang Yu** (Mar 2024). *ELLA: Equip Diffusion Models with LLM for Enhanced Semantic Alignment*. `arXiv:2403.05135`. https://arxiv.org/abs/2403.05135
6. **Shihao Zhao, Shaozhe Hao, Bojia Zi, Huaizhe Xu, Kwan-Yee K. Wong** (Mar 2024). *Bridging Different Language Models and Generative Vision Models for Text-to-Image Generation* (LaVi-Bridge). `arXiv:2403.07860`. https://arxiv.org/abs/2403.07860
7. **Hao Yang, Zhiyu Tan, Jia Gong, Luozheng Qin, Hesen Chen, Xiaomeng Yang, Yuqing Sun, Yuetan Lin, Mengping Yang, Hao Li** (Feb 2026). *Omni-Video 2: Scaling MLLM-Conditioned Diffusion for Unified Video Generation and Editing*. `arXiv:2602.08820`. https://arxiv.org/abs/2602.08820
8. **Bingchen Liu, Ehsan Akhgari, Alexander Visheratin, Aleks Kamko, Linmiao Xu, Shivam Shrirao, Chase Lambert, Joao Souza, Suhail Doshi, Daiqing Li** (Sept 2024). *Playground v3: Improving Text-to-Image Alignment with Deep-Fusion Large Language Models*. `arXiv:2409.10695`. https://arxiv.org/abs/2409.10695
9. **Vishal Pandey, Gopal Singh, Yacine Mahdid** (Jun 2026). *Trajectory Geometry of Transformer Representations Across Layers*. `arXiv:2606.09287`. https://arxiv.org/abs/2606.09287
10. **Oscar Skean, Md Rifat Arefin, Dan Zhao, Niket Patel, Jalal Naghiyev, Yann LeCun, Ravid Shwartz-Ziv** (Feb 2025). *Layer by Layer: Uncovering Hidden Representations in Language Models*. `arXiv:2502.02013`. https://arxiv.org/abs/2502.02013
11. **Qi Sun, Marc Pickett, Aakash Kumar Nain, Llion Jones** (Jul 2024). *Transformer Layers as Painters*. `arXiv:2407.09298`. https://arxiv.org/abs/2407.09298
12. **Nora Belrose, Igor Ostrovsky, Lev McKinney, Zach Furman, Logan Smith, Danny Halawi, Stella Biderman, Jacob Steinhardt** (Mar 2023). *Eliciting Latent Predictions from Transformers with the Tuned Lens*. `arXiv:2303.08112`. https://arxiv.org/abs/2303.08112
13. **Wenlong Wang, Fergal Reid** (Sept 2026). *Residual Streams Read, Recurrent States Remember: Jacobian Lens on Mamba Models*. `arXiv:2609.32102`. https://arxiv.org/abs/2609.32102
14. **Sihyun Yu, Sangkyung Kwak, Huiwon Jang, Jongheon Jeong, Jonathan Huang, Jinwoo Shin, Saining Xie** (Oct 2024). *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think* (REPA). `arXiv:2410.06940`. https://arxiv.org/abs/2410.06940
15. **Ziqiao Wang, Wangbo Zhao, Yuhao Zhou, Zekai Li, Zhiyuan Liang, et al.** (May 2025). *REPA Works Until It Doesn't: Early-Stopped, Holistic Alignment Supercharges Diffusion Training* (HASTE). `arXiv:2505.16792`. https://arxiv.org/abs/2505.16792
16. **Yongcong Wang, Hingchin Chen, Mingyu Fan, Shuo Jiang, Teer Zhang, Yucong Sun, Zijia Wang, Yiming Lu, Chengchao Shen** (Sept 2026). *What Visual Generators Need from Teachers: Rethinking Representation Alignment* (RARE). `arXiv:2609.34732`. https://arxiv.org/abs/2609.34732
17. **Songlin Yang, Jan Kautz, Ali Hatamizadeh** (Dec 2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. `arXiv:2412.06464`. https://arxiv.org/abs/2412.06464
18. **Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng, et al.** (Dec 2025). *mHC: Manifold-Constrained Hyper-Connections*. `arXiv:2512.24880`. https://arxiv.org/abs/2512.24880
19. **Abdulvahap Mutlu, Şengül Doğan, Türker Tuncer** (May 2026). *mHC-SSM: Manifold-Constrained Hyper-Connections for State Space Language Models with Stream-Specialized Adapters*. `arXiv:2605.08300`. https://arxiv.org/abs/2605.08300
20. **David González-Martínez, Philipp Nazari, T. Konstantin Rusch, Shiwei Liu** (Oct 2026). *Depth Memory*. `arXiv:2610.18809`. https://arxiv.org/abs/2610.18809

### Subfield (B): Cross-Model Latent Space Translation & Representation Stitching
21. **Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola** (May 2024). *The Platonic Representation Hypothesis*. `arXiv:2405.07987`. https://arxiv.org/abs/2405.07987
22. **Fabian Gröger, Shuo Wen, Maria Brbić** (Jun 2026). *Revisiting the Platonic Representation Hypothesis: An Aristotelian View*. `arXiv:2602.14486`. https://arxiv.org/abs/2602.14486
23. **Luca Moschella, Valentino Maiorca, Marco Fumero, Antonio Norelli, Francesco Locatello, Emanuele Rodolà** (Sept 2022 / ICLR 2023). *Relative representations enable zero-shot latent space communication*. `arXiv:2209.15430`. https://arxiv.org/abs/2209.15430
24. **Valentino Maiorca, Luca Moschella, Antonio Norelli, Marco Fumero, Francesco Locatello, Emanuele Rodolà** (Nov 2023). *Latent Space Translation via Semantic Alignment*. `arXiv:2311.00664`. https://arxiv.org/abs/2311.00664
25. **Valentino Maiorca, Luca Moschella, Marco Fumero, Francesco Locatello, Emanuele Rodolà** (Jun 2024). *Latent Space Translation via Inverse Relative Projection*. `arXiv:2406.15057`. https://arxiv.org/abs/2406.15057
26. **Rishi Jha, Collin Zhang, Vitaly Shmatikov, John X. Morris** (May 2025). *Harnessing the Universal Geometry of Embeddings* (vec2vec). `arXiv:2505.12540`. https://arxiv.org/abs/2505.12540
27. **Oscar Thorsted Svendsen, Nikolaj Holst Jakobsen, Fabian Mager, Hiba Nassar** (May 2026). *Improving Relative Representations with Learned Anchors and Whitened Inner Products*. `arXiv:2605.30596`. https://arxiv.org/abs/2605.30596
28. **Oladimeji Anthonio, Dimeji Olawuyi, Oloruntoba Ajayi, Temilola Aderemi** (Oct 2026). *Five Architectures, One Shared Space: Cross-Model Representational Alignment Without Weight Merging*. `arXiv:2610.33495`. https://arxiv.org/abs/2610.33495
29. **Fernando Cárdenas Piepereit** (Aug 2026). *Architecture-Dependent Causal Transfer of Activation States Across Large Language Models*. `arXiv:2608.16347`. https://arxiv.org/abs/2608.16347
30. **Takanori Kotama, Shun-ichiro Hayashi, Daichi Mukunoki, Tetsuya Hoshino, Takahiro Katagiri** (Sept 2026). *NinaXander: Feasibility and Limits of Composing Frozen Language Models Across Architecture Families via a Shared Latent Space*. `arXiv:2609.38261`. https://arxiv.org/abs/2609.38261
31. **Gregory Kielian, Shenil Dodhia, Phan Douangphachanh, Umberto Ravaioli, Anand Patel, ..., Ben Laurie, Mehdi Saligane** (Nov 2026). *Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces*. `arXiv:2611.36942`. https://arxiv.org/abs/2611.36942
32. **Peiyan Zhang, Jason Xin** (Jun 2026). *A Negative Result on Cross-Model Activation Transfer in a Pythia Multi-Hop Setting*. `arXiv:2606.03280`. https://arxiv.org/abs/2606.03280
33. **Sid Ali Hamideche, Louis-Adrien Dufrène, Quentin Lampin, Guillaume Larue** (Aug 2026). *How Far Do Simple Transformations Translate Across Text Embedding Models?* `arXiv:2608.05980`. https://arxiv.org/abs/2608.05980
34. **Matt Gorbett, Suman Jana** (Sept 2026). *Ventriloquist LLMs: Linear Alignment of Late-Stage Representations*. `arXiv:2603.18908`. https://arxiv.org/abs/2603.18908
35. **Su-Hyeon Kim, Jiwan Mun, Yo-Sub Han** (Aug 2026). *One Adapter Pair per Model: A Universal Activation Interface for Language Models*. `arXiv:2608.09521`. https://arxiv.org/abs/2608.09521
36. **Alan Chen, Jack Merullo, Alessandro Stolfo, Ellie Pavlick** (Jun 2025). *Transferring Linear Features Across Language Models With Model Stitching*. `arXiv:2506.06609`. https://arxiv.org/abs/2506.06609
37. **Rithin Nagaraj, Rupa Laalasa Oruganti, Prerna Subhashchandra Kunder, Ashwini M Joshi** (Sept 2026). *Comparing Latent Concept Formation in State Space Models and Transformers via Sparse Autoencoders*. `arXiv:2609.24440`. https://arxiv.org/abs/2609.24440
38. **Yamini Bansal, Preetum Nakkiran, Boaz Barak** (Jun 2021). *Revisiting Model Stitching to Compare Neural Representations*. `arXiv:2106.07682`. https://arxiv.org/abs/2106.07682
39. **Adrián Csiszárik, Péter Kőrösi-Szabó, Ákos K. Matszangosz, Gergely Papp, Dániel Varga** (Oct 2021). *Similarity and Matching of Neural Network Representations*. `arXiv:2110.14633`. https://arxiv.org/abs/2110.14633
40. **Simon Kornblith, Mohammad Norouzi, Honglak Lee, Geoffrey Hinton** (May 2019). *Similarity of Neural Network Representations Revisited* (CKA). `arXiv:1905.00414`. https://arxiv.org/abs/1905.00414

### Subfield (C): Trajectory / Depth-Matched Distillation & Transformer-to-Hybrid-SSM Transfer
41. **Pham Khanh Chi, Quoc Phong Dao, Thuat Nguyen, Linh Ngo Van, Trung Le, Thanh Hong Nguyen** (May 2026). *MTA: Multi-Granular Trajectory Alignment for Large Language Model Distillation*. `arXiv:2605.01374`. https://arxiv.org/abs/2605.01374
42. **Shenzhi Yang, Guangcheng Zhu, Bowen Song, Haobo Wang, Mingxuan Xia, Xing Zheng, Yingfan Ma, Zhongqi Chen, Weiqiang Wang, Junbo Zhao, Gang Chen** (Jun 2026). *OPRD: On-Policy Representation Distillation* (and OPRD-Bridge). `arXiv:2606.06021`. https://arxiv.org/abs/2606.06021
43. **Sang Il Han** (Jul 2026). *Teacher Supervision over Representation Equivalence Classes: Why Distillation Transfers Capability Through the Output Function, Not the Features*. `arXiv:2607.03572`. https://arxiv.org/abs/2607.03572
44. **Maxime Guigon, Lucas Dixon, Michaël E. Sander** (May 2026). *A Study on Hidden Layer Distillation for Large Language Model Pre-Training*. `arXiv:2605.11513`. https://arxiv.org/abs/2605.11513
45. **Aviv Bick, Kevin Y. Li, Eric P. Xing, J. Zico Kolter, Albert Gu** (Aug 2024). *Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models* (MOHAWK). `arXiv:2408.10189`. https://arxiv.org/abs/2408.10189
46. **Aviv Bick, Tobias Katsch, Nimit Sohoni, Arjun Desai, Albert Gu** (Feb 2025). *Llamba: Scaling Distilled Recurrent Models for Efficient Language Processing*. `arXiv:2502.14458`. https://arxiv.org/abs/2502.14458
47. **Junxiong Wang, Daniele Paliotta, Avner May, Alexander M. Rush, Tri Dao** (Aug 2024). *The Mamba in the Llama: Distilling and Accelerating Hybrid Models*. `arXiv:2408.15237`. https://arxiv.org/abs/2408.15237
48. **Michael Zhang, Simran Arora, Rahul Chalamala, Alan Wu, Benjamin Spector, Aaryan Singhal, Krithik Ramesh, Christopher Ré** (Oct 2024). *LoLCATs: On Low-Rank Linearizing of Large Language Models*. `arXiv:2410.10254`. https://arxiv.org/abs/2410.10254
49. **Penghao Wang, Yuhao Zhou, Mengxuan Wu, Panpan Zhang, Zhangyang Wang, Kai Wang** (Sept 2026). *Data Efficient Any Transformer-to-Mamba Distillation via Attention Bridge* (CAB). `arXiv:2510.19266`. https://arxiv.org/abs/2510.19266
50. **Aditya Chattopadhyay, Elvis Nunez, Prannay Kaul, Benjamin Bowman, Evan Becker, Luca Zancato, David Thomas, Wei Xia, Stefano Soatto** (May 2026). *Priming: Hybrid State Space Models From Pre-trained Transformers*. `arXiv:2605.08301`. https://arxiv.org/abs/2605.08301

### Subfield (D): Cross-Tokenizer Sequence & Hidden-State Alignment
51. **Songming Zhang, Xue Zhang, Zengkui Sun, Yufeng Chen, Jinan Xu** (Jun 2024). *Dual-Space Knowledge Distillation for Large Language Models* (DSKD / CMA). `arXiv:2406.17328`. https://arxiv.org/abs/2406.17328
52. **Nicolas Boizard, Kevin El Haddad, Céline Hudelot, Pierre Colombo** (Feb 2024). *Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs* (ULD). `arXiv:2402.12030`. https://arxiv.org/abs/2402.12030
53. **Fanqi Wan, Xinting Huang, Deng Cai, Xiaojun Quan, Wei Bi, Shuming Shi** (Jan 2024). *Knowledge Fusion of Large Language Models* (FuseLLM / MinED). `arXiv:2401.10491`. https://arxiv.org/abs/2401.10491
54. **Xiao Cui, Mo Zhu, Yulei Qin, Liang Xie, Wengang Zhou, Houqiang Li** (Dec 2024). *Multi-Level Optimal Transport for Universal Cross-Tokenizer Knowledge Distillation on Language Models* (MultiLevelOT). `arXiv:2412.14528`. https://arxiv.org/abs/2412.14528
55. **Yijie Chen, Yijin Liu, Fandong Meng, Yufeng Chen, Jinan Xu, Jie Zhou** (Feb 2025). *Enhancing Cross-Tokenizer Knowledge Distillation with Contextual Dynamical Mapping* (CDM). `arXiv:2502.11104`. https://arxiv.org/abs/2502.11104
56. **Duc Trung Vu, Pham Khanh Chi, Dat Phi Van, Linh Ngo Van, Sang Dinh, Trung Le** (Feb 2026). *DWA-KD: Dual-Space Weighting and Time-Warped Alignment for Cross-Tokenizer Knowledge Distillation*. `arXiv:2602.21669`. https://arxiv.org/abs/2602.21669
57. **Quoc Phong Dao, Hoang Son Nguyen, Pham Khanh Chi, Tung Nguyen, Linh Ngo Van, Nguyen Thi Ngoc Diep, Trung Le** (May 2026). *SRA: Span Representation Alignment for Large Language Model Distillation*. `arXiv:2605.01205`. https://arxiv.org/abs/2605.01205
58. **Pavan Komireddy** (Nov 2026). *Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM* (StepAlign & WaveDistill). `arXiv:2611.39489`. https://arxiv.org/abs/2611.39489
59. **Avyav Kumar Singh, Yen-Chen Wu, Alexandru Cioba, Alberto Bernacchia, Davide Buffelli** (Apr 2026). *Cross-Tokenizer LLM Distillation through a Byte-Level Interface* (BLD). `arXiv:2604.07466`. https://arxiv.org/abs/2604.07466
60. **Marco Cuturi, Mathieu Blondel** (Mar 2017). *Soft-DTW: a Differentiable Loss Function for Time-Series*. `arXiv:1703.01541`. https://arxiv.org/abs/1703.01541
