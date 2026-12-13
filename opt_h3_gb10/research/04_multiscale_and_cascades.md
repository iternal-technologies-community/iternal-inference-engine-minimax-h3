# Multi-Scale Cascades, Progressive Resolution & Latent Video Super-Resolution for Native-Fidelity 1080p MiniMax-H3 on GB10

**Author:** Agent 4 (Multi-Scale Cascades, Progressive Resolution & Latent SR Researcher) — Neon Research Fleet  
**Date:** 2026-12-10  
**Target System:** Full-Precision Base `MiniMax-H3` (`33.12B` single-tower packed AV-DiT, 50 layers, `d=5376`, `50` flow-matching steps, `shift=12.0`, 16× spatial / 4× temporal 3D causal VAE, `2×2` patchify = `32×32 px/token`) running co-resident with `:8080` `iie-gb10.service` on NVIDIA GB10 (`sm_121`, `121.63 GiB` unified LPDDR5X).  
**Target Goal:** Accelerate `1920×1088` (native 1080p) rendering from `48.6 min` (`3.75s` clip) / `~78.0 min` (`5.1s` clip) down to `17–38 min` (and `<18 min` when stacked with sparse attention & FP8) **without degrading foreground faces, small background faces, or audio-video synchronization**.

---

## Executive Summary & Top-5 Actionable Findings

| Rank | Strategy | Training Req. | Projected GB10 Time (`3.75s` / `5.1s`) | Speedup vs. `34f` 1080p (`48.6m / 78.0m`) | Speedup vs. `50f` 1080p (`71.5m / 114.7m`) | Small Background Face Fidelity | Audio-Video Sync Risk |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Spectral-Matched 2-Stage ProRes (`960×544` → `1920×1088`) + TRACE $\delta^H$ Calibration + 1080p `<Picture 1>` Swap** (`t*=0.30–0.40`, `shift 6→12`, continuous `sched_a`) | **Zero (Training-Free)** | **`24.5–28.3 min`** / **`38.4–44.5 min`** *(with TaylorSeer)* | **`1.72× – 2.03×`** | **`2.53× – 2.98×`** | **Near-Native 1080p** (all fine face synthesis occurs at `34×60` 1080p grid w/ 1080p keyframe) | **Very Low** (audio trajectory uninterrupted; logit bias fixes 4× dilution) |
| **2** | **3-Stage Spectral ProRes (`640×352` → `1280×704` → `1920×1088`) + TaylorSeer** (`15 + 10 + 12` computed steps) | **Zero (Training-Free)** | **`23.9 min`** / **`37.5 min`** | **`2.03× – 2.08×`** | **`2.99× – 3.06×`** | **High** (12–15 native 1080p steps; slight framing risk unless Jenga text-amp $\beta$ enabled) | **Low** (must preserve continuous `sched_a` + cross-modal $\beta_a$ across 2 switches) |
| **3** | **Stacking Strategy #1 (`540p→1080p`) + Sparse Attention on 1080p Stage (`AttenCarve`/Radial, 53% attn FLOPs)** | **Zero (Training-Free)** | **`~17–19 min`** / **`~26–29 min`** *(est. 1.55× attn cut)* | **`~2.6× – 2.9×`** | **`~3.9× – 4.3×`** | **Near-Native 1080p** (preserves full 1080p token budget + keyframe attention) | **Very Low** (keep audio/text/keyframe blocks dense in sparse mask!) |
| **4** | **`1280×704` Base (`34f` TaylorSeer) + 1-Step Post-Hoc Diffusion VSR (`SeedVR2` / `FlashVSR`) + Optional `VividFace`/`CreativeVR` Face Pass** | **Zero (Pretrained Open Weights)** | **`17.1 min`** / **`25.5 min`** *(+0.5m VSR)* | **`2.84× – 3.06×`** | **`4.18× – 4.50×`** | **Medium–High** (sharp foregrounds, but photometric VSR *stabilizes* rather than repairs warped tiny faces without `CreativeVR`/`VividFace`) | **Zero** (post-hoc video-only pass never perturbs Stage-1 audio!) |
| **5** | **Lightweight Learned H3-VAE 2× Latent Upsampler (`LUA`/`LTX-2` style, ~50–150M params) + `8–12` Step Distilled/Shifted 1080p H3 Refinement (`shift=1–3`)** | **Light (~2–4 GPU-days on H3-VAE latents)** | **`24–28 min`** / **`38–43 min`** *(from 720p)* or **`16–20 min`** *(from 540p)* | **`1.8× – 3.9×`** | **`2.6× – 5.8×`** | **Very High** (eliminates latent manifold deviation + re-injects 1080p `<Picture 1>` & prompt) | **Zero** (lock clean Stage-1 audio via `condition_audio_timestep=1.0`) |

### The 5 Highest-Leverage Discoveries

1. **The `shift=12.0` Step-Allocation Paradox Explains Both Two-Pass Ghosting AND Why Progressive Resolution Is a 2× Free Lunch on MiniMax-H3:** Under MiniMax-H3's `shift=12.0` 50-step rectified-flow ladder ($\sigma(t) = \frac{12t}{1+11t}$), **38 of 50 steps (76%) occur at $\sigma \ge 0.80$** and **47 of 50 steps occur at $\sigma \ge 0.50$**, leaving only **3 Euler steps** below $\sigma = 0.50$. This mathematically explains why naive SDEdit re-noising at $\sigma = 0.4$–$0.5$ causes ghost-doubled edges (only 2–3 Euler steps to re-transport upsampled edges on the shifted grid) — AND simultaneously proves that running early high-noise steps (`steps 0..34`, $\sigma \in [0.837, 1.000]$) at `960×544` (`5.3×–5.9×` cheaper per step!) with `shift_LR = 6.0` before switching to native `1920×1088` (`shift_HR = 12.0`) leaves **15–20 full native 1080p steps** across $\sigma \in [0.889, 0.0]$, synthesizing small background faces natively before fine facial anatomy ever crystallizes (**Spectral Progressive Diffusion**, `arXiv:2605.18736`; **Jenga**, `arXiv:2505.16864`).
2. **Exact Shift–Resolution Algebraic Continuity via Spectral Noise Expansion + TRACE One-Time VAE Calibration:** Pairing Esser et al.'s SD3 resolution shift scaling ($\alpha_{\text{LR}} = \alpha_{\text{HR}} / r$) with Spectral Progressive Diffusion's orthonormal frequency noise expansion yields an **exact closed-form manifold identity**: expanding a `960×544` (`shift=6.0`, $r=2$) latent at linear time $t^*$ lands **exactly** on the native `1920×1088` (`shift=12.0`) noise schedule at the same $t^*$ ($\tilde{\sigma}_{\text{HR}} = \frac{r\sigma_{\text{LR}}}{1+(r-1)\sigma_{\text{LR}}} = \frac{12 t^*}{1+11 t^*}$). To avoid both bilinear latent manifold deviation (**LSRNA**, `arXiv:2503.18446`) and RGB bicubic over-smoothing, **TRACE** (`arXiv:2611.15983`) computes a **single one-time VAE transfer offset** $\delta^H = (\mathcal{T}_H - \mathcal{U}_H)(\tilde{z}_{s_H-1}^L)$ right before the switch step to align latent upsampling to the true 3D causal VAE high-res manifold with zero training.
3. **Full-Resolution `<Picture 1>` Swapping at $t^*$ Unlocks Hosted-Vendor Small-Face Quality Without Retraining:** Modern SOTA 1080p cascades (**HunyuanVideo 1.5 SR-DiT**, `arXiv:2511.18870`; **LTX-2**, `arXiv:2601.03233`) achieve superior face fidelity by keeping the original semantic/identity conditioning active throughout high-res denoising rather than refining degraded pixels alone. Because MiniMax-H3 packs `<Picture 1>` directly into the self-attention sequence (`v_rows[:v_start]`), pre-encoding `<Picture 1>` at native `1920×1088` and swapping `cond_v` at switch step $t^*$ gives every 1080p token direct dense attention to razor-sharp foreground and small background faces from the keyframe.
4. **Post-Hoc 1-Step VSR (`SeedVR2` / `FlashVSR`) Delivers `3×+` Speedup With Zero Audio Risk, But Cannot Repair Structural Face Distortions Alone:** One-step diffusion VSR models (**SeedVR2**, `arXiv:2506.05301`; **FlashVSR**, `arXiv:2510.12747`; **DOVE**, `arXiv:2505.16239`) upscale a `1280×704` base render to 1080p in ~20–40s with zero audio interference. However, **CreativeVR** (`arXiv:2512.12060`) proves that photometric-degradation VSR models *stabilize* warped/melted small AI faces rather than fixing their geometry. For distant faces in wide shots, either (a) synthesize at native 1080p via mid-trajectory ProRes (Finding #1), or (b) follow `720p → SeedVR2/FlashVSR` with an AIGC-structure-aware restorer (**CreativeVR**, `+37%` FIQA) or 1-step video face enhancer (**VividFace**, `arXiv:2509.23584`, `2.7×` faster than SeedVR2-3B; **RGFVR**, `arXiv:2606.16401` reference-guided). Never use per-frame 2D face-crop restoration (`CodeFormer`/`GFPGAN` per frame), which breaks temporal consistency (**RFV-LQ**, `arXiv:2410.11828`; **PGTFormer**, `arXiv:2404.13640`).
5. **Preserving Audio-Video Sync Across Mid-Denoising Video Scaling Requires Three Non-Negotiable Safeguards:** In MiniMax-H3's single-tower packed attention (`[text | <Picture 1> | <Audio 1> | audio | video]`), scaling video from `540p → 1080p` quadruples $N_{\text{video}}$ (`15,810 → 63,240`) while $N_{\text{audio}}$ stays constant (~`0.9%` of sequence!). To prevent lip-sync drift and audio collapse: (a) **NEVER re-noise audio at $t^*$** — exploit MiniMax-H3's independent `sched_a` and `build_row_timesteps` to keep audio continuous on its native 50-step ODE (supported by **AVCache**, `arXiv:2612.11383`, showing audio instability in mid-steps at only `1–5%` latency cost); (b) apply **Cross-Modal Attention Logit Compensation** ($\beta_{v\to\{t,a\}} = +\rho \ln(N_v^{\text{HR}}/N_v^{\text{LR}})$) and **Audio-Query YaRN Temperature** ($\tau_a = 1 + 0.1\ln(4)$) to counteract `4×` video-key softmax dilution (**Jenga**, `arXiv:2505.16864`; **TIDE**, `arXiv:2603.08928`); and (c) keep the **temporal RoPE axis $t$ strictly invariant** across spatial resolution switches (**LTX-2**, `arXiv:2601.03233`; **Apollo MixD-RoPE**, `arXiv:2601.04151`).

---

## 1. Mathematical Anatomy of MiniMax-H3 at 1080p on GB10

### 1.1 Exact Token Scaling & Roofline Bottleneck Breakdown

From our verified GB10 (`sm_121`) roofline measurements in `./opt_h3_gb10/THEORY.md` and the packed sequence builder in `./server/hyperbridge_h3_server.py` (lines 407–514) and `./experiments/lib/fast_h3_loader.py` (lines 341–510):

- **Canvas Divisibility Law:** Both $W$ and $H$ must be divisible by `32` (`16×` VAE spatial stride × `2×2` DiT patchify = `32×32 px/token`).
- **Packed Unified Self-Attention:** Every DiT block (`50` layers, `d=5376`) runs single-tower full attention over `[text | keyframe <Picture 1> | ref audio <Audio 1> | target audio | target video]`, with per-token AdaLN (`adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags`) and **independent flow-matching schedulers** `sched_v` (video) and `sched_a` (audio).
- **Calibrated GB10 Step Costs (`bf16_fp8_adaln` + Triton Fusions, anchored to measured `48.6 min` @ `3.75s` and `78.0 min` @ `5.1s` using `34`-step `fast_lt2pct` TaylorSeer):**

| Clip Length | Resolution (`W×H`) | Patches / Frame ($H/32 \times W/32$) | Video Tokens $N_v$ | Total Packed Tokens $S$ | 50L Linear FLOPs | 50L Attn FLOPs (% of Total) | Est. `s / computed step` | Cheaper vs. 1080p | `34f` TaylorSeer Time | `50f` Exact Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3.75s` (`92f`, `23` lat)** | `640×352` (`352p`) | `11×20 = 220` | `5,060` | `7,480` | `483 TF` | `60 TF` (`11.1%`) | **`7.62 s`** | **`11.26×`** | `4.3 min` | `6.4 min` |
| | `960×544` (`540p`) | `17×30 = 510` | `11,730` | `14,440` | `933 TF` | `224 TF` (`19.4%`) | **`16.22 s`** | **`5.29×`** | `9.2 min` | `13.5 min` |
| | `1280×704` (`720p`) | `22×40 = 880` | `20,240` | `23,320` | `1,507 TF` | `585 TF` (`28.0%`) | **`29.31 s`** | **`2.93×`** | `16.6 min` | `24.4 min` |
| | **`1920×1088` (`1080p`)** | **`34×60 = 2,040`** | **`46,920`** | **`51,160`** | **`3,305 TF`** | **`2,815 TF` (`46.0%`)** | **`85.76 s`** | `1.00×` | **`48.6 min`** | `71.5 min` |
| **`5.1s` (`124f`, `31` lat)** | `640×352` (`352p`) | `11×20 = 220` | `6,820` | `9,466` | `612 TF` | `96 TF` (`13.6%`) | **`10.47 s`** | **`13.14×`** | `5.9 min` | `8.7 min` |
| | `960×544` (`540p`) | `17×30 = 510` | `15,810` | `18,746` | `1,211 TF` | `378 TF` (`23.8%`) | **`23.51 s`** | **`5.86×`** | `13.3 min` | `19.6 min` |
| | `1280×704` (`720p`) | `22×40 = 880` | `27,280` | `30,586` | `1,976 TF` | `1,006 TF` (`33.7%`) | **`44.12 s`** | **`3.12×`** | `25.0 min` | `36.8 min` |
| | **`1920×1088` (`1080p`)** | **`34×60 = 2,040`** | **`63,240`** | **`67,706`** | **`4,374 TF`** | **`4,930 TF` (`53.0%`)** | **`137.65 s`** | `1.00×` | **`78.0 min`** | `114.7 min` |

**Why Background Faces Jump Dramatically at 1080p:** A distant background face occupying `5%` of frame height is `17.6 px` (`0.55` DiT tokens!) at `640×352` (impossible for the `32×32 px/token` patch grid to represent eyes/mouth), `27.2 px` (`0.85` tokens) at `960×544`, `35.2 px` (`1.1` tokens) at `1280×704`, and **`54.4 px` (`1.7×1.7 ≈ 3` DiT tokens = `3.4×3.4` VAE latent cells)** at `1920×1088`. Crucially, this sub-patch information bottleneck only bites during the **low-to-mid noise steps ($\sigma < 0.85$)** when high spatial frequencies emerge — NOT during the high-noise layout steps ($\sigma \in [0.85, 1.00]$).

---

### 1.2 The `shift=12.0` Step-Allocation Paradox & Why Naive SDEdit Re-Noising Ghosts

In rectified flow matching (**Esser et al., SD3**, `arXiv:2403.03206`), resolution-shifted noise schedules warp linear time $t_i = 1 - i/N \in [0, 1]$ via:

$$\sigma_{\alpha}(t) = \frac{\alpha \cdot t}{1 + (\alpha - 1) \cdot t}$$

Computing the exact distribution of MiniMax-H3's `50`-step ladder across shift factors $\alpha \in \{12.0, 6.0, 3.0, 1.0\}$ exposes a massive structural asymmetry:

| Flow Shift $\alpha$ (`50` Steps) | Steps at $\sigma \ge 0.90$ | Steps at $\sigma \ge 0.80$ | Steps at $\sigma \ge 0.70$ | Steps at $\sigma < 0.50$ | Steps at $\sigma < 0.40$ | Exact $\sigma$ at Steps `[25, 30, 35, 40, 44, 46, 47, 48, 49]` |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`12.0` (H3 Default)** | **29 (`58%`)** | **38 (`76%`)** | **42 (`84%`)** | **3 (`6%`)** | **2 (`4%`)** | `0.923, 0.889, 0.837, 0.750, 0.621, 0.511, 0.434, 0.333, 0.197` |
| **`6.0` (540p-Matched)** | 20 (`40%`) | 31 (`62%`) | 37 (`74%`) | 7 (`14%`) | 5 (`10%`) | `0.857, 0.800, 0.720, 0.600, 0.450, 0.343, 0.277, 0.200, 0.109` |
| **`3.0` (Refiner)** | 13 (`26%`) | 22 (`44%`) | 29 (`58%`) | 12 (`24%`) | 9 (`18%`) | `0.750, 0.667, 0.563, 0.429, 0.290, 0.207, 0.161, 0.111, 0.058` |
| **`1.0` (Uniform Refiner)** | 6 (`12%`) | 11 (`22%`) | 16 (`32%`) | 24 (`48%`) | 19 (`38%`) | `0.500, 0.400, 0.300, 0.200, 0.120, 0.080, 0.060, 0.040, 0.020` |

**Two Immediate Consequences:**
1. **Why Classic Two-Pass SDEdit Re-Noising Ghosts on MiniMax-H3:** Prior H3 two-pass experiments (upsample latent → re-noise to $\sigma = 0.4$–$0.6$ → integrate remainder on the shifted ladder) produced **ghost-doubled edges and text** at every strength tested. The table above explains why: under `shift=12.0` (or even `shift=6.0` at 30 steps), entering at $\sigma = 0.4$ leaves only **2–3 discrete Euler steps** to re-transport every spatial edge onto the higher-resolution grid. The ODE solver under-integrates, superimposing blurred upsampled edges atop freshly synthesized high-res edges. **Rule:** Any post-hoc SDEdit refinement pass entering at $\sigma \le 0.5$ MUST use a dedicated **unshifted / low-shift refinement ladder** (`shift_refine = 1.0–3.0`, $\ge 10$–$15$ steps below entry $\sigma$).
2. **Why Mid-Trajectory Progressive Resolution Is Exceptionally Lucrative at `shift=12.0`:** Because **70% of MiniMax-H3's 50-step compute (`steps 0..34`) lives at $\sigma \in [0.837, 1.000]$**, shifting those 30–35 pure-structure steps to `960×544` (`5.3×–5.9×` cheaper per step!) cuts total compute nearly in half **while preserving all 15–20 steps from $\sigma = 0.889 \to 0.0$ at full native `1920×1088`**!

---

### 1.3 Exact Algebraic Identity Linking Resolution Shift and Spectral Noise Expansion

In **Spectral Progressive Diffusion** (`arXiv:2605.18736`, May 2026), expanding a noisy latent $\mathbf{x}_{\sigma_{\text{LR}}}^{s_i}$ by linear spatial factor $r = s_{i+1}/s_i > 1$ in an orthonormal frequency basis $\Phi$ (2D DCT/FFT or Haar wavelet) preserves all partially denoised low-frequency modes $\omega \in \Omega_{s_i}$ and pads the newly exposed high-frequency band $\omega \in \Omega_{s_{i+1}} \setminus \Omega_{s_i}$ with fresh standard Gaussian noise $\sigma_{\text{LR}} \epsilon'^{(\omega)}$:

$$\left(\mathbf{x}_{\sigma_{\text{LR}}}^{s_{i+1}}\right)^{(\omega)} = \begin{cases} (1 - \sigma_{\text{LR}})\left(\mathbf{x}_0^{s_i}\right)^{(\omega)} + \sigma_{\text{LR}} \epsilon^{(\omega)}, & \omega \in \Omega_{s_i} \\ \sigma_{\text{LR}} \epsilon'^{(\omega)}, & \omega \in \Omega_{s_{i+1}} \setminus \Omega_{s_i} \end{cases}$$

Because orthonormal identification scales clean low-frequency amplitudes by $(\mathbf{x}_0^{s_{i+1}})^{(\omega)} = r \cdot (\mathbf{x}_0^{s_i})^{(\omega)}$, matching both the signal and noise coefficients on the higher-resolution rectified-flow manifold yields the **exact amplitude rescaling and aligned high-res noise level** (Eqs. 5–6 of `arXiv:2605.18736`):

$$\tilde{\mathbf{x}}_{\tilde{\sigma}_{\text{HR}}}^{s_{i+1}} = \frac{r}{1 + (r - 1)\sigma_{\text{LR}}} \cdot \mathbf{x}_{\sigma_{\text{LR}}}^{s_{i+1}}, \qquad \tilde{\sigma}_{\text{HR}} = \frac{r \cdot \sigma_{\text{LR}}}{1 + (r - 1)\sigma_{\text{LR}}}$$

Now substitute Esser et al.'s resolution-scaled Stage-1 shift $\alpha_{\text{LR}} = \alpha_{\text{HR}} / r$ at linear time $t^* \in (0, 1)$, so $\sigma_{\text{LR}}(t^*) = \frac{\alpha_{\text{LR}} t^*}{1 + (\alpha_{\text{LR}} - 1) t^*}$:

$$\tilde{\sigma}_{\text{HR}} = \frac{r \cdot \frac{\alpha_{\text{LR}} t^*}{1 + (\alpha_{\text{LR}} - 1) t^*}}{1 + (r - 1) \cdot \frac{\alpha_{\text{LR}} t^*}{1 + (\alpha_{\text{LR}} - 1) t^*}} = \frac{(r \alpha_{\text{LR}}) \, t^*}{1 + (r \alpha_{\text{LR}} - 1) \, t^*} = \sigma_{\alpha_{\text{HR}}}(t^*) \quad \blacksquare$$

**Engineering Significance for MiniMax-H3:**
- **Stage 1 (`960×544`, $r = 2.0$):** Run with **`shift_LR = 6.0`** (`= 12.0 / 2.0`) from $t = 1.0 \to t^*$.
  - At $t^* = 0.40$ (step `30/50`): $\sigma_{\text{LR}} = 0.800 \xrightarrow{\text{Spectral Expand}} \tilde{\sigma}_{\text{HR}} = 0.8889$, which is **step `30/50` of native 1080p `shift=12.0`**!
  - At $t^* = 0.30$ (step `35/50`): $\sigma_{\text{LR}} = 0.720 \xrightarrow{\text{Spectral Expand}} \tilde{\sigma}_{\text{HR}} = 0.8372$, which is **step `35/50` of native 1080p `shift=12.0`**!
- **Stage 1 (`1280×704`, $r = 1.5$):** Run with **`shift_LR = 8.0`** (`= 12.0 / 1.5`) from $t = 1.0 \to t^*$, landing on the exact same `shift=12.0` 1080p timestep!
- Because the linear clock $t$ is **100% synchronized across stages**, MiniMax-H3's separate audio scheduler `sched_a` (running on its native 50-step grid indexed by $t$) stays **phase-locked to the exact same normalized denoising progress** with zero discontinuities!

---

## 2. Training-Free Progressive Resolution & Multi-Scale Denoising (2024–2026 Survey)

### 2.1 Modern Progressive-Resolution Flow-Matching & Video DiT Methods

#### 1. Jenga: Progressive Resolution (`ProRes`) + Dynamic Attention Carving (`arXiv:2505.16864`, NeurIPS 2025)
- **Codebase:** `github.com/JIA-Lab-research/Jenga` (HunyuanVideo & Wan2.1 plug-and-play).
- **Core Mechanism (`Algorithm 1`):**
  1. Runs Stage 1 at lower resolution (e.g., `540p` for `50%` of steps), then at switch step $t$, predicts clean latent $\hat{x}_0 = x_t - \sigma_t v_t$, upsamples $\mathcal{U}(\hat{x}_0)$, and re-noises to $x_{t-1} = (1 - \sigma_t)\mathcal{U}(\hat{x}_0) + \sigma_t \tilde{\epsilon}$, while **bumping the flow shift** ($\alpha \leftarrow \alpha + 2$) for the higher-resolution stage.
  2. **Critical Discovery — Field-of-View (FOV) Shrinkage & Text-Attention Amplifier:** Jenga discovered that generating Stage 1 at low resolution shrinks the camera Field of View because lower-resolution video tokens disproportionately attend to spatial neighbors rather than conditioning tokens. Jenga fixes this training-free by adding a resolution-dependent logit bias $\beta$ to vision-to-condition attention scores:
     $$q_v k_c^\top + \beta, \qquad \beta = -\rho \log\!\left(\frac{\text{numel}(R_s)}{\text{numel}(R_S)}\right), \qquad \rho = 0.5$$
     and resetting $\rho \leftarrow 0$ once switching to target resolution $R_S$. For `540p → 1080p` ($\text{numel ratio} = 1/4$), $\beta = +0.5 \ln(4) \approx +0.693$.
  3. **Stackability with Sparse Attention (`AttenCarve`):** Orders 3D latent patches along a **Generalized Hilbert Space-Filling Curve** ($m=128$ blocks) with 26-neighbor 3D adjacency masks and head-aware top-$k$ block carving ($k=0.3$ in Stage 1, $k=0.2$ in Stage 2) + TeaCache-style middle-step skipping (`23` of `50` steps retained).
- **Measured Results:** Up to **`8.83×` speedup** on HunyuanVideo (`125×720×1280`, 115K tokens) with negligible VBench loss; explicitly cautions that $>3$ stages (`S > 3`) causes compounding latent-resizing artifacts.

#### 2. Spectral Progressive Diffusion (`arXiv:2605.18736`, May 2026)
- **Core Insight:** Exploits diffusion's **spectral autoregression** (low frequencies emerge early; high frequencies remain noise-dominated until mid-to-late timesteps).
- **Exact Transition:** Replaces naive re-noising (which discards the low-res noise realization) with **Spectral Noise Expansion** (Section 1.3 above), preserving exact Gaussian variance across all frequency bands and analytically determining switch times $t_i^*$ directly from the signal power spectrum using a single error-tolerance threshold.
- **Measured Results:** Up to **`2.5×` training-free speedup on Wan video DiTs** (and `7×` on FLUX / Z-Image / PixelGen) outperforming heuristic progressive baselines in both latency and perceptual fidelity; optional lightweight fine-tuning pushes quality even further.

#### 3. TRACE: Trajectory Synchronization for Training-Free Video Resolution Extension (`arXiv:2611.15983`, Nov 2026)
- **Codebase:** `github.com/libozhu03/TRACE` (tested on Wan2.1 at `1920×1080` and `3840×2160`).
- **Breakthrough Over Naive Latent Upsampling:**
  1. **Variance-Preserving Coupled Noise:** Initializes $z_0^H$ and $\epsilon^L$ via restriction operator $R z_0^H = \epsilon^L$ such that $\text{Cov}(z_0^H) = I_H$, keeping full high-frequency stochastic variation available for synthesizing fine details (like distant faces!).
  2. **One-Time VAE Manifold Calibration Offset $\delta^H$:** Directly addresses why bilinear latent upsampling $\mathcal{U}_H$ differs from VAE decode-upscale-reencode $\mathcal{T}_H$ (latent manifold deviation!). Right before the first high-res step $s_H$, TRACE runs **one** VAE round-trip on the cached low-res clean estimate $\tilde{z}_{s_H-1}^L$ to compute a fixed manifold offset:
     $$\delta^H = (\mathcal{T}_H - \mathcal{U}_H)(\tilde{z}_{s_H-1}^L)$$
  3. **Zero-HR-Forward Early Velocity Transport:** For all early steps $p < s_H$, high-res state $z_p^H$ is advanced analytically from low-res velocity $v_p^L$ without ever invoking the high-res DiT:
     $$v_p^H = \mathcal{U}_H v_p^L + \frac{z_p^H - \mathcal{U}_H z_p^L - \delta^H}{\sigma_p}, \qquad p < s_H$$
  4. **Trajectory-Guided Structural Correction (TGSC):** Detects duplicated subjects/heads in high-res attention maps against the low-res layout and surgically resets only the offending latent region and its solver history while preserving detail elsewhere.
- **Measured Results:** `2.0×–2.9×` end-to-end speedup over FreeSwim on `1080p` and `4K` video DiTs with superior detail sharpness and zero duplicated subjects.

#### 4. MrFlow: Multi-Resolution Flow Matching (`arXiv:2607.01642`, Jul 2026)
- **Key Finding:** Demonstrates on FLUX.1-dev and Qwen-Image-20B that **direct latent interpolation** introduces persistent blur/artifacts, whereas **pixel-space GAN super-resolution (e.g., Real-ESRGAN)** between Stage 1 and Stage 2 — followed by VAE re-encode, low-strength noise re-injection, and a small number of high-res flow refinement steps — preserves crisp high-frequency edges and achieves **`10×` training-free speedup within `<1%` OneIG quality gap** (up to `25×` stacked with step distillation).
- **Caveat for Video:** Image GAN SR (Real-ESRGAN) applied frame-by-frame introduces mild temporal shimmer unless replaced by a temporally consistent video SR model (`SeedVR2`/`FlashVSR`) OR followed by enough 3D-attention refinement steps ($\ge 10$–$15$ steps on an unshifted ladder) to re-establish temporal coherence.

#### 5. Pyramidal Flow Matching (`arXiv:2410.05954`, ICLR 2025), PyramidalWan (`arXiv:2601.04792`, Jan 2026), & PPFlow (`arXiv:2506.23543`)
- **Pyramidal Flow (`arXiv:2410.05954`):** Unifies multi-resolution cascading into a single DiT trajectory with piecewise flow matching across spatial/temporal pyramid stages, avoiding multi-model knowledge fragmentation, but originally required training from scratch.
- **PyramidalWan (`arXiv:2601.04792`):** Proves a **pretrained Video DiT (Wan2.1)** can be converted to a 3-stage spatiotemporal pyramid (`21×112×208` → `41×224×416` → `81×448×832`) via **low-cost fine-tuning (`lr=1e-5`)** using orthogonal Haar-wavelet-generalized resamplers and natural stage boundaries $\varsigma_c^{(2)} = 0.9412, \varsigma_c^{(1)} = 0.5858$. Per-step DiT latency collapses from **`631.8 ms` (Stage 0 hi-res) → `33.8 ms` (Stage 1 mid-res) → `7.6 ms` (Stage 2 lo-res)**!
- **Pyramidal Patchification Flow / PPFlow (`arXiv:2506.23543`):** Keeps the full-resolution latent intact across all steps, instead using **larger patch sizes** (e.g., `4×4`) at high-noise steps and small patch sizes (`2×2`) at low-noise steps with learned patchify/unpatchify linear layers — zero spatial resampling artifacts, but requires fine-tuning the `4×4` patch projector.
- *(Terminology Note: "ProRes" in Jenga refers to **Pro**gressive **Res**olution spatial denoising, whereas **Progressive Autoregressive VDM / PA-VDM**, `arXiv:2410.xxxxx`, assigns progressively increasing per-frame noise levels along time for 60s autoregressive clips — orthogonal to spatial 1080p acceleration.)*

---

### 2.2 Compatibility Audit: UNet-Era High-Res Methods vs. Global-Attention Video DiTs

A crucial trap in the literature is porting 2023–2024 UNet high-resolution tricks blindly onto global-attention Video DiTs like MiniMax-H3. **Here is what breaks vs. what transfers:**

| Method Family | Papers | Mechanism | Works on Global-Attention Video DiT (`MiniMax-H3`)? | Verdict & Evidence |
| :--- | :--- | :--- | :---: | :--- |
| **Dilated Conv / UNet Frequency Fusion** | **ScaleCrafter** (`arXiv:2310.07702`), **HiDiffusion** (`arXiv:2311.17528`), **FouriScale** (`arXiv:2403.12963`), **FreeScale** (`arXiv:2412.09626`) | Dilated convolutions + low-pass frequency gating + tailored self-cascade | **NO (direct) / Partial (video-adapted)** | MiniMax-H3 has zero conv layers in the DiT backbone. The DiT-native successor to FreeScale is **CineScale** (`arXiv:2508.15774`), which replaces conv dilation with **Adaptively Rectified RoPE**. |
| **Tiled MultiDiffusion & Dilated Sub-Lattice** | **DemoFusion** (`arXiv:2311.16973`), **ResMaster** (`arXiv:2406.16476`), **DiffuseHigh** (`arXiv:2406.18459`), **MegaFusion** (`arXiv:2408.11001`) | Overlapping tile averaging + interleaved sub-lattice sampling + VLM local guidance | **BREAKS without global prior!** | Global 3D self-attention is non-separable across sub-lattices. **FrescoDiffusion** (`arXiv:2603.17555`) explicitly proves naive tiling fails on Wan2.2 DiT and requires injecting a global low-res prior at every step. **UltraGen** (`arXiv:2510.18775`) and **AtlasVid** (`arXiv:2605.16649`) show dual global+local attention must be *trained* (or LoRA-adapted), not bolted onto a frozen global DiT. |
| **Mixed-Resolution Patch RoPE** | **Phase-Aligned RoPE / PMA** (`arXiv:2511.19778`) | High-res tokens only on salient regions (e.g., faces), low-res background, unified via phase-aligned RoPE | **YES (Promising R&D)** | Proves naive fractional/integer RoPE rescaling fails due to RoPE's periodic scale bias $\kappa(\Delta) = \mathbb{E}[\langle\hat{q},\mathcal{R}(\Delta)\hat{k}\rangle]$ (strongest in RoPE-dominant heads `rds > 0.085`). PMA keeps every Q-K pair at native reference scale — directly enables future *foveated HR-face / LR-background* denoising! |
| **Dynamic RoPE & Attention Entropy Control** | **DyPE** (`arXiv:2510.20766`), **CineScale** (`arXiv:2508.15774`), **TIDE** (`arXiv:2603.08928`), **SEGA** (`arXiv:2605.22668`), **UltraImage** (`arXiv:2512.04504`), **RIFLEx** (`arXiv:2502.15894`) | Time-decaying NTK/YaRN $\kappa(t)=\lambda_s t^{\lambda_t}$; Adaptively Rectified RoPE; YaRN logit temperature $\tau(s)=0.1\ln(s)+1$ + Text Anchoring | **YES (100% Training-Free!)** | Directly solves **both** OOD spatial RoPE extrapolation (if pushing beyond training res) AND **attention dilution** ($H_i = \log L - \sigma_i^2/2$) when token count jumps `4×` at 1080p. Notice: MiniMax-H3 *was* trained natively up to 1080p (`1920×1088`), so standard native integer RoPE works at 1080p, while **TIDE/Jenga attention logit anchoring** is essential during the `540p→1080p` transition! |

---

### 2.3 Transition Mechanics Deep-Dive: Optimal $t^*$, Upsampling Operator, and Re-Noising

#### A. Optimal Switch Timestep $t^*$ for Preserving Small Background Faces
Multiple independent 2025–2026 findings converge on the exact same spectral boundary:
1. **Wan 2.2 MoE Expert Switch:** Splits global-layout High-Noise Expert from fine-detail Low-Noise Expert at **$\sigma_{\text{switch}} \approx 0.875$ (T2V) / $0.900$ (I2V)** (aligned with the `50%` SNR crossover).
2. **PyramidalWan (`arXiv:2601.04792`):** Places the mid-to-high resolution natural noise boundary at $\varsigma_c^{(1)} = 0.5858$ (which maps to $\sigma \approx 0.876$ under `shift=5` and **`0.945` under `shift=12`**!).
3. **Jenga (`arXiv:2505.16864`):** Switches `540p → target` at `50%` of steps (`step 25/50` $\Rightarrow t^* = 0.50, \sigma_{\text{HR}} = 0.923$ under `shift=12.0`).
4. **MiniMax-H3 Sweet Spot (`shift=12.0`):**
   - **Ultra-Safe (Zero Small-Face Risk):** Switch at **$t^* = 0.40$ (`step 30/50`)** $\implies \sigma_{\text{LR}}(6.0) = 0.800 \to \sigma_{\text{HR}}(12.0) = 0.889$, giving **20 full native 1080p steps** (`1.72×–1.75×` speedup w/ TaylorSeer).
   - **Balanced Optimal (Recommended Default):** Switch at **$t^* = 0.30$ (`step 35/50`)** $\implies \sigma_{\text{LR}}(6.0) = 0.720 \to \sigma_{\text{HR}}(12.0) = 0.837$, giving **15 full native 1080p steps** across the entire facial-feature crystallization band $\sigma \in [0.837, 0.0]$ (**`1.98×–2.03×` speedup** w/ TaylorSeer; `2.91×–2.98×` vs 50-step exact!).
   - **Danger Zone (Do NOT Cross for Wide-Shot Faces):** Switching at $t^* < 0.20$ ($\sigma_{\text{HR}} < 0.750$, `<10` steps left) causes small background faces to lock into blurry 540p topology before entering 1080p, requiring generative repair rather than natural synthesis.

#### B. Upsampling Operator Comparison (Why Bilinear Latent Interpolation Alone Underperforms)

| Upsampling Operator | Latency Overhead | Latent Manifold Fidelity | High-Freq / Small-Face Sharpness | Key Literature Evidence |
| :--- | :---: | :---: | :---: | :--- |
| **Direct Latent Bilinear / Bicubic** $\mathcal{U}(\hat{x}_0)$ | `<5 ms` | **Poor** (manifold deviation & blurry/blocky VAE decode) | Low–Medium (must rely on $\ge 15$ HR steps to repair) | **LSRNA** (`arXiv:2503.18446`), **LUA** (`arXiv:2511.10629`), **LUVE** (`arXiv:2602.11564`) |
| **Spectral Noise Expansion (DCT/FFT/Haar)** | `<15 ms` | **Exact Gaussian Covariance** ($\text{Cov}=I_H$) on noisy state; still slight VAE grid mismatch | **High** (retains exact high-freq stochasticity at $\sigma \ge 0.83$) | **Spectral Progressive Diffusion** (`arXiv:2605.18736`), **PyramidalWan** (`arXiv:2601.04792`) |
| **VAE Decode → Pixel Bicubic → VAE Re-Encode** $\mathcal{T}_H(\hat{x}_0)$ | `~18–25 s` (1 decode + 1 encode) | **Exact VAE Manifold** | Medium (RGB bicubic over-smooths fine texture; **LSRNA** Fig. 2) | **LSRNA** (`arXiv:2503.18446`), **MrFlow** (`arXiv:2607.01642`) |
| **VAE Decode → Pixel GAN/VSR → VAE Re-Encode** | `~22–35 s` | **Exact VAE Manifold + Pre-Sharpened Edges** | **Very High** (best for late switches $t^* \le 0.25$ / Stage-2 refine!) | **MrFlow** (`arXiv:2607.01642`) |
| **TRACE One-Time Offset $\delta^H = (\mathcal{T}_H - \mathcal{U}_H)(\tilde{z}_{s_H-1}^L)$ + Spectral Expansion** | `~18–25 s` (once!) | **Exact VAE Manifold + Exact Noise Covariance** | **Highest Training-Free** (zero manifold drift + full HR noise freedom!) | **TRACE** (`arXiv:2611.15983`) |
| **Learned Lightweight 3D Latent Upsampler** (`LTX-2` / `LUA` / `VLUer`) | `~0.4–2.0 s` | **Exact Learned Manifold** (trained w/ $\mathcal{L}_{\text{latent}} + \mathcal{L}_{\text{pixel}}$) | **Highest Overall** (no VAE round-trip, sharp eyelashes/faces!) | **LTX-2** (`arXiv:2601.03233`), **LUA** (`arXiv:2511.10629`), **LUVE** (`arXiv:2602.11564`) |

---

## 3. Learned 2-Stage Latent Upsamplers & Face-Preserving Cascaded Refiners

Modern SOTA 1080p video systems almost universally **abandon full-trajectory 1080p generation**, instead decoupling low-res semantic/motion synthesis from high-res detail synthesis. Below is a comparative breakdown of every major 2024–2026 paradigm:

### 3.1 Master Comparison of Production Cascaded & VSR Video Pipelines

| System / Paper | Architecture & Stage Split | Latent vs. Pixel Space | Context Re-Injected in Stage 2? | Step Count (Stage 2) | Small/Distant Face Preservation | Open Weights / License |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **HunyuanVideo 1.5 SR-DiT** (`arXiv:2511.18870`) | Stage 1: 8.3B DiT (`480–720p`, SSTA sparse attn) → Learned Latent Alignment Block → Stage 2: 8.3B SR-DiT (channel-concat LR + noise) | **Latent Space** | **YES (Full text prompt + I2V ref image!)** | Distilled / multi-step | **Gold Standard** — keeps LR latent + original prompt/ref active at *every* step | Open Weights (Tencent Community) |
| **LTX-2** (`arXiv:2601.03233`) | Stage 1: 14B Video + 5B Audio dual-stream (`~0.5 MP`) → `LTX2LatentUpsamplerModel` (`2×`) → Stage 2: Tiled Refinement w/ distilled LoRA | **Latent Space** | **YES (Prompt + Stage-1 `audio_latents`)** | **3 steps** (`[0.909, 0.725, 0.422, 0]`) | **High** (note: overlapping tiles save VRAM; small faces benefit from `0.909` noise injection) | Open Weights (LTX License, free <$10M ARR) |
| **Kandinsky 6.0 Video** (`arXiv:2610.05608`) | Stage 1: 29B Pro / 3B Lite AV CrossDiT (`480p` + 44 kHz audio) → `×2`/`×4` Latent Upscaler → Hann-tiled text-free SR-DiT ($\pi$-Flow DX) | **Latent Space** | No (text-free SR-DiT) | **2 NFEs** ($\pi$-Flow) | **High** (explicitly notes MiniMax H3 still leads on native visual fidelity vs. 480p→SR) | **MIT License** |
| **FlashVideo** (`arXiv:2502.05179`) | Stage 1: 5B CogVideoX (`270p`, 50 steps, 30s) → Stage 2: 2B 3D-RoPE Flow-Matching straight ODE from LR→HR (`1080p`/`2K`) | **Latent Space** | **YES (Text prompt)** | **4 NFEs** (`72s` @ 1080p) | **High** — straight LR→HR flow + latent-noise degradation curriculum repairs Stage-1 face glitches | Open Research |
| **SimpleGVR** (`arXiv:2506.19838`) & **LUVE** (`arXiv:2602.11564`) | Stage 1: Base T2V → Lightweight 3D Latent Upsampler (`VLUer` INR + pixel+latent loss) → Sparse-local / Dual-Frequency Expert SR-DiT | **Latent Space** | **YES (Text)** | Few-step / Multi-step | **High** — proves AIGC-matched degradation + pixel supervision eliminates blocky VAE artifacts | Research |
| **SeedVR2** (`arXiv:2506.05301`) | 1-step Diffusion Adversarial Post-Training (APT) DiT (`3B`/`7B`) with **Adaptive Window Attention** + feature-matching loss | **Pixel → SeedVR VAE → Pixel** | No (blind VSR) | **1 NFE** (`~4×+` faster than 50-step VSR) | **Good foregrounds; mixed tiny AI faces** (sharpens cleanly w/o flicker, but cannot fix deformed anatomy) | **Apache-2.0** (`ByteDance-Seed/SeedVR`) |
| **FlashVSR** (`arXiv:2510.12747`) | 1-step streaming DMD-distilled Wan2.1-1.3B + Locality-Constrained Sparse Attn (`10–20%`) + **Tiny Conditional Decoder (`7×` faster VAE)** | **Pixel → TC Decoder** | No (blind VSR) | **1 NFE** (`~17 FPS` @ `768×1408` A100) | **Good foregrounds; ultra-fast**, same blind-VSR limit on severely warped tiny faces | Open (`OpenImagingLab/FlashVSR`) |
| **STAR** (`arXiv:2501.02976`) & **DOVE** (`arXiv:2505.16239`) | CogVideoX-5B VSR + Local Info Enhancement Module (LIEM) + Dynamic Frequency Loss (STAR); 1-step fine-tuned CogVideoX (`28×` faster, DOVE) | **Pixel → CogVideoX VAE** | Optional caption | 15–50 (STAR) / **1 NFE** (DOVE) | **Strong natural faces/text** (LIEM fixes global-attention local blind spots) | Open Research |
| **CreativeVR** (`arXiv:2512.12060`, Adobe) | Frozen T2V DiT + Deep Degradation-Conditioned Adapter w/ scalar precision knob $\gamma_\ell$; trained on **temporally coherent warping/morphing** | **Pixel → Latent Adapter** | No (structure-aware prior) | Few-step (`~4 FPS` @ 1080p A100) | **SOTA for AIGC Distorted Faces/Hands** (`+37%` relative FIQA on Veo3/Kling/LTX-2/Sora2!) | Research (Adobe) |
| **VividFace** (`arXiv:2509.23584`) & **DVFace** (`arXiv:2604.14560`) & **RGFVR** (`arXiv:2606.16401`) | 1-step Wan-based Video Face Enhancement w/ Joint Latent-Pixel Face Masks (`VividFace`); Dual-Prior 1-step (`DVFace`); Reference-Guided Flow Matching (`RGFVR`) | **Face-Region Video Latent** | **YES in RGFVR** (identity ref image!) | **1 NFE** (`VividFace`: `7.43s` for 81f `512²`, `2.7×` faster than SeedVR2-3B!) | **Best Temporal Face Restoration** (crisp eyes/teeth, preserves identity & zero flicker; avoids per-frame 2D crop bugs!) | Open Research |

### 3.2 Critical Architectural Lessons for Small Background Faces

1. **Why Blind Photometric VSR Fails on Distant Generated Faces:** As **CreativeVR** (`arXiv:2512.12060`) and **FlashVideo** (`arXiv:2502.05179`) both demonstrate, standard VSR models trained on bicubic/Gaussian/compression degradations learn to *preserve and sharpen* whatever geometry is in the low-res input. If a `640×352` or `1280×704` base render produces a slightly melted or asymmetric 30-pixel background face, `SeedVR2` / `FlashVSR` / `Real-ESRGAN` will render a razor-sharp *deformed* face. Only three mechanisms reliably fix this:
   - **Mechanism A (Training-Free, Immediate):** Synthesize the face natively at `1920×1088` via **Mid-Trajectory ProRes** switching at $t^* \in [0.30, 0.40]$ ($\sigma_{\text{HR}} \ge 0.837$) **with the native 1080p `<Picture 1>` keyframe swapped in**!
   - **Mechanism B (Open Bolt-On Post-Pass):** Run `1280×704` Base → `SeedVR2`/`FlashVSR` → **tracked video-face pass** using a temporally coherent 1-step video face model (**VividFace**, `arXiv:2509.23584`, or **RGFVR**, `arXiv:2606.16401`, conditioned on `<Picture 1>` face crops), skipping micro-faces below an eye-distance threshold (`<12–16 px`) to avoid hallucination. *Never* run per-frame 2D face enhancers (e.g., frame-wise CodeFormer/GFPGAN), which cause severe identity/pose flicker (**RFV-LQ**, `arXiv:2410.11828`; **PGTFormer**, `arXiv:2404.13640`).
   - **Mechanism C (Best Long-Term Custom Investment):** Train a lightweight **H3-VAE `2×` Latent Upsampler** (~50–150M params, SwinIR/3D-Conv pixel-shuffle architecture following **LTX-2** `LTX2LatentUpsamplerModel` + **LUA** `arXiv:2511.10629` + **LUVE** `arXiv:2602.11564`, trained on `(LR_latent, HR_latent)` pairs from MiniMax-H3's frozen 3D VAE with $\mathcal{L}_1(\text{latent}) + \lambda\mathcal{L}_{\text{LPIPS}}(\text{decoded pixel})$) paired with **in-context 1080p H3 refinement** (`shift=1–3`, `8–12` steps, re-injecting native 1080p `<Picture 1>` + prompt + locked clean audio).
2. **Why Wan 2.2 MoE & NVIDIA Cosmos-Predict2.5 Validate Decoupled Precision/Resolution Allocation:** **Wan 2.2** separates denoising at $\sigma \approx 0.875$–$0.900$ into distinct High-Noise (layout) vs. Low-Noise (detail) experts; **Cosmos-Predict2.5** (`arXiv:2511.00062`) and **Cosmos 3** (`arXiv:2606.02800`) likewise leverage flow-matching noise curricula where coarse physics/motion decouple cleanly from fine texture. On MiniMax-H3, this motivates an even bolder hybrid: **aggressive speedups (`540p` + FP8/TaylorSeer) during Stage 1 ($\sigma \ge 0.84$)**, and **full-precision BF16 + native 1080p `<Picture 1>` during Stage 2 ($\sigma < 0.84$)**!

---

## 4. Audio-Video Sync Under Mid-Denoising Video Resolution Switching in Joint AV DiTs

MiniMax-H3 is a **single-tower packed multimodal DiT** (structurally closest to **Apollo**, `arXiv:2601.04151`, with Omni-Full Attention across `[text | <Picture 1> | <Audio 1> | audio | video]`, rather than dual-stream cross-attention models like **LTX-2**, `arXiv:2601.03233`, or **Kandinsky 6.0**, `arXiv:2610.05608`). Changing video spatial resolution mid-denoising while **audio latent length stays constant** introduces four concrete physical failure modes — and each has a clean, exact mathematical fix:

### 4.1 Failure Mode 1: `4×` Cross-Modal Softmax Attention Dilution

In MiniMax-H3's unified self-attention (`packed` sequence of length $S = N_{\text{text}} + N_{\text{kf}} + N_{\text{ref\_a}} + N_a + N_v$), the audio token count $N_a = \text{audio\_latent\_num\_frames}(F) \times C_{\text{aud}}$ is **invariant to video resolution** (`~626` tokens for `5.1s`, `~465` for `3.75s`). Meanwhile, video tokens quadruple from `540p` to `1080p`:

| Resolution (`5.1s` Clip) | $N_v + N_{\text{kf}}$ | $N_{\text{text}}$ | $N_a$ (Target Audio) | Audio Share of Softmax Keys | Relative Attention Entropy Jump $\Delta H = \ln(S_{\text{HR}}/S_{\text{LR}})$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `640×352` (`352p`) | `7,040` | `~1,800` | `~626` | `6.6%` | Baseline |
| `960×544` (`540p`) | `16,320` | `~1,800` | `~626` | `3.3%` | `+0.68 nats` vs `352p` |
| `1280×704` (`720p`) | `28,160` | `~1,800` | `~626` | `2.0%` | `+1.17 nats` vs `352p` |
| **`1920×1088` (`1080p`)** | **`65,280`** | **`~1,800`** | **`~626`** | **`0.92%`** | **`+1.28 nats` vs `540p` (`+1.97` vs `352p`)** |

**What Breaks:**
1. **Stage-1 FOV & Audio-Coupling Distortion (Low-Res Bias):** At `540p`, video keys are `4×` sparser than at `1080p`, shifting the balance between video-video, video-text, and video-audio attention weights (**Jenga**, `arXiv:2505.16864`).
2. **Stage-2 Audio-Query Entropy Collapse (High-Res Dilution):** When switching to `1080p`, every audio query $q_a$ suddenly attends over `4×` more video keys $k_v$. By **TIDE** (`arXiv:2603.08928`, Eq. 8: $H_i = \log L - \sigma_i^2/2$), attention entropy jumps by `+1.28 nats`, flattening audio→video lip-sync and foley alignment, while video queries $q_v$ allocate `4×` less softmax mass to audio keys $k_a$ and text keys $k_t$!

**Exact Training-Free Fix (10 Lines in SDPA / Attention Hook):**
1. **Stage-1 (`540p`) Jenga Text-Attention Amplifier** on `video → text` logits:
   $$\beta_{v\to t}^{\text{Stage 1}} = +\rho_t \ln\!\left(\frac{N_v^{\text{1080p}}}{N_v^{\text{540p}}}\right) \approx +0.5 \ln(4) = +0.693 \quad (\text{reset to } 0 \text{ at 1080p})$$
   Prevents `540p` Field-of-View zoom-in so Stage-1 framing matches native 1080p!
2. **Stage-2 (`1080p`) Cross-Modal Anchor & Temperature (if drift is observed vs. native 1080p):** Because MiniMax-H3 *was* trained natively at 1080p, test $\beta = 0$ first in Stage 2; if lip-sync or speech articulation softens relative to native 1080p, add gentle TIDE/YaRN sharpening exclusively on `audio → video` ($\tau_a = 1 + 0.1\ln(4) \approx 1.139$) and/or `video → audio` logit bias $\beta_{v\to a} \in [0.2, 0.5]$.

### 4.2 Failure Mode 2: Audio Trajectory Discontinuity & Cross-Modal Error Propagation

**AVCache** (`arXiv:2612.11383`, Dec 2026) directly measured per-step velocity L1 change in joint AV-DiTs (LTX-2, Ovi) and uncovered a critical **modality asymmetry**:
- Video velocity is smooth/redundant through middle steps, whereas **audio remains high-variance and unstable across middle steps** — while costing only **`1.3%–4.4%`** of step compute.
- Perturbing or stalely caching audio in middle steps triggers **bidirectional cross-modal drift** that visibly breaks lip-sync and foley timing.

**Exact MiniMax-H3 Prescription (Zero Audio Perturbation!):**
Look at `./experiments/lib/fast_h3_loader.py` (lines 432–499):
```python
sched_v.set_timesteps(steps, device=dev)
sched_a.set_timesteps(steps, device=dev)
...
u_ts, inv_ts = build_row_timesteps(
    layout,
    video_timestep=tv_val,
    audio_timestep=ta_val,
    condition_video_timestep=max(tv_val, MINIMAX_H3_KEYFRAME_NOISE_AUG),
    condition_audio_timestep=1.0,
)
```
MiniMax-H3 **already has decoupled `sched_v` and `sched_a` AND per-token timesteps `u_ts`**! Therefore:
1. **In Mid-Trajectory ProRes (`540p → 1080p` at $t^*$):**
   - Run `sched_v` at `shift_LR = 6.0` for steps `0 .. s*-1` (`540p`), apply **Spectral Noise Expansion (+ optional TRACE $\delta^H$)** ONLY to `v_rows[v_start:]`, and switch `sched_v` to `shift_HR = 12.0` for steps `s* .. 49` (`1080p`).
   - **Keep `a_rows[a_start:]` and `sched_a` 100% UNINTERRUPTED** on the exact native 50-step audio ODE from `si = 0` to `49`! Because $t^*$ is identical on the linear clock, `ta_val` and `tv_val` remain seamlessly aligned across the switch!
   - **TaylorSeer Interaction Warning:** Following AVCache (`arXiv:2612.11383`), reset `v_hist` AND `a_hist` immediately at switch step `s*` and enforce at least **`3–4` unskipped exact 1080p warmup steps** (`s* .. s*+3`) after resolution transition before resuming `TaylorN2` skipping!
2. **In Post-Hoc Stage-2 Video Refinement (LTX-2 / Learned Upsampler Mode):**
   - **Lock Stage-1 Clean Audio:** Feed the clean Stage-1 audio latent `a_lat_stage1` into `a_rows` with **`audio_timestep = 0.0`** (or clean conditioning tag matching `condition_audio_timestep = 1.0` in Ref2VA conventions — verify MiniMax-H3's clean-signal timestep convention `0.0` vs `1.0` in `build_row_timesteps` before deploying!) and discard Stage-2 audio velocity outputs, decoding the exact pristine Stage-1 audio track. This guarantees **0.00% audio degradation** while letting 1080p video lips attend to clean speech audio throughout refinement!

### 4.3 Failure Mode 3: Temporal RoPE Misalignment Across Resolution Switches

Both **LTX-2** (`arXiv:2601.03233`, §3.1.1) and **Apollo** (`arXiv:2601.04151`, MixD-RoPE) establish that audio-video synchronization depends strictly on **temporal RoPE alignment** between 3D video tokens $(t, h, w)$ and 1D temporal audio tokens $(t_a)$.
- **Mandatory Invariant:** When switching `layout` from `960×544` (`lat_h=34, lat_w=60`? Wait: `544/16 = 34, 960/16 = 60`, patchified `17×30`) to `1920×1088` (`lat_h=68, lat_w=120`, patchified `34×60`), rebuild `layout` via `build_packed_sequence(..., latent_height=68, latent_width=120, num_audio_latents=num_aud_lat)` and recompute `cached_rope = dit._rotary_for(pos_ids_1080p, dtype)` ONCE at step `s*` (`<5 ms`).
- Because `num_vid_lat` (`23` or `31`) and `num_aud_lat` are unchanged, the temporal axis $t$ of `pos_ids` stays **bit-for-bit identical** for both video and audio, preserving exact frame-level lip-sync and SFX transients!
- **Do NOT apply uniform 3D Position Interpolation (PI) to the temporal axis!** If you ever extrapolate beyond 1080p (e.g., 1440p/4K), apply **CineScale Adaptively Rectified RoPE** (`arXiv:2508.15774`) or **DyPE** (`arXiv:2510.20766`) **exclusively to the spatial axes `(h, w)`**, never to `(t)`.

### 4.4 Failure Mode 4: Keyframe `<Picture 1>` Resolution Mismatch

In `./server/hyperbridge_h3_server.py` (lines 451–463), `<Picture 1>` is resized to `(W, H)` and VAE-encoded into `cond_v` before denoising.
- **If you leave `cond_v` encoded at `960×544` or naively upsample it at `s*`, you throw away the highest-resolution facial identity anchor you already possess!**
- **Exact Fix:** Pre-encode `<Picture 1>` **twice** during Stage 2 (`~1.5 s` extra VAE encode total): `cond_v_540p` (`17×30 = 510` rows) for Stage 1 and **`cond_v_1080p` (`34×60 = 2,040` rows) for Stage 2**! At switch step `s*`, replace `v_rows[:v_start]` with `cond_v_1080p` (using the exact same `MINIMAX_H3_KEYFRAME_NOISE_AUG` seed). Every 1080p frame now attends to crisp native-1080p eyes, lips, and background faces in `<Picture 1>` — replicating the hosted-vendor context-re-injection advantage (`HunyuanVideo 1.5` / MiniMax hosted 2K) with **zero retraining**!

---

## 5. Concrete Experimental Roadmap for GB10 (`opt_h3_gb10`)

All experiments reuse the existing co-resident GB10 harness (`./opt_h3_gb10/bench_h3_levers.py` and `./experiments/lib/fast_h3_loader.py`) on `bf16_fp8_adaln` (`49.81 GiB` DiT, leaving `~40 GiB` free for 1080p activations) and evaluate against **50-step / 34-step native `1920×1088` Ground Truth** on multi-face wide-shot clips (e.g., `gold-04-boardroom-strategy-multicut-6s` & `gold-05` Ref2VA).

### Evaluation Gates (Face & AV-Sync Specific — Do Not Rely on Global PSNR Alone!)
1. **Global Visual Parity:** `vCos ≥ 0.97` vs. native 1080p or human A/B win/tie rate `≥ 90%` (note: because mid-res switching alters high-freq realization, pixel PSNR is too strict — use **LPIPS, MUSIQ, MANIQA, and human 4× zoomed face-crop A/B**!).
2. **Foreground & Small Background Face Gate:** Detect all faces via RetinaFace; measure **FIQA (Face Image Quality Assessment)** + **ArcFace identity cosine vs. `<Picture 1>`** separately for **Large Faces (`>100 px`)** and **Small Background Faces (`32–96 px`)**; require **`<3%` FIQA drop** and **zero ghost-doubling** vs. native 1080p!
3. **Audio-Video Sync Gate:** **`aCos ≥ 0.980`** (vs. native 1080p audio or clean Stage-1 audio), **SyncNet LSE-D / LSE-C lip-sync parity**, and zero audible clicks/drift across switch step `s*`.

### Prioritized Experiment Ladder

#### `Exp-MS1` (Priority 1 — 2 Hours Coding, Zero Training): Spectral-Matched 2-Stage ProRes (`960×544` → `1920×1088`) + 1080p `<Picture 1>` Swap
- **Implementation:** Add `run_prores_h3_denoise()` in `./experiments/lib/fast_h3_loader.py`:
  1. Pre-encode `cond_v_540p` & `cond_v_1080p`; build `layout_540p` & `layout_1080p`; precompute both `cached_rope_540p` and `cached_rope_1080p`.
  2. **Stage 1 (`si = 0 .. s*-1` at `960×544`):** `sched_v_lr` with **`shift = 6.0`**; `sched_a` untouched on native `50`-step schedule; enable Jenga Text-Attention Amplifier $\beta_{v\to t} = +0.693$ (ablate `0.0` vs `0.693`).
  3. **Transition at `s*` (`s* ∈ {30, 35}`, i.e. $t^* \in \{0.40, 0.30\}$):**
     - Unpatchify `v_rows[v_start:]` to `[1, 24, T, 34, 60]`.
     - **Arm A (Spectral Noise Expansion — `<15 ms`):** Apply 2D orthonormal DCT (`torch_dct` or `torch.fft.rfft2` with exact Nyquist handling) per `(C, T)` slice, pad spatial high frequencies `(34×60 → 68×120)` with i.i.d. $\sigma_{\text{LR}} \mathcal{N}(0, 1)$, inverse-transform, and rescale by $\kappa = \frac{2}{1 + \sigma_{\text{LR}}}$.
     - **Arm B (TRACE $\delta^H$ Hybrid — `+20 s` once):** Compute clean estimate $\hat{x}_0^L = x_{s^*}^L - \sigma_{\text{LR}} v_{s^*}^L$, run one VAE decode → bicubic 1080p → VAE encode to obtain $\mathcal{T}_H(\hat{x}_0^L)$, compute $\delta^H = \mathcal{T}_H(\hat{x}_0^L) - \mathcal{U}_H(\hat{x}_0^L)$, and add $(1 - \tilde{\sigma}_{\text{HR}})\delta^H$ to the spectrally expanded latent so the clean component lies **exact-on-manifold** of MiniMax-H3's 3D causal VAE!
     - **Arm C (Jenga Re-Noise Baseline):** Re-noise $\mathcal{U}(\hat{x}_0^L)$ directly at $\tilde{\sigma}_{\text{HR}}$ with fresh Gaussian noise.
  4. **Stage 2 (`si = s* .. 49` at `1920×1088`):** Swap `cond_v_1080p`, `layout_1080p`, `cached_rope_1080p`, `sched_v_hr` (`shift = 12.0`); reset `v_hist, a_hist`; run `4` exact warmup steps before re-enabling `TaylorN2`; keep `a_rows` & `sched_a` 100% continuous!
- **Expected GB10 Speedup:** **`48.6m → 24.5–28.3m`** (`3.75s`) and **`78.0m → 38.4–44.5m`** (`5.1s`) — **`1.72×–2.03×` faster** than `fast_lt2pct`, **`2.53×–2.98×` faster** than 50-step exact, with **native 1080p small faces**!

#### `Exp-MS2` (Priority 2 — 1 Hour Sweep): 3-Stage Spectral ProRes (`640×352` → `1280×704` → `1920×1088`)
- Test `shift=4.0` (`640×352`, steps `0..19`) → `shift=8.0` (`1280×704`, steps `20..34`) → `shift=12.0` (`1920×1088`, steps `35..49`) with TaylorSeer (`15 + 10 + 12 = 37` total steps, only `12` at 1080p!).
- **Expected GB10 Time:** **`23.9m`** (`3.75s`) / **`37.5m`** (`5.1s`) (`2.08×` vs `34f`, `3.06×` vs `50f`). Check whether `352p` start degrades wide-shot framing vs. `540p` start (Jenga `S>2` caution).

#### `Exp-MS3` (Priority 3 — 3 Hours Benchmarking): `1280×704` Base (`34f` TaylorSeer) + 1-Step VSR (`SeedVR2-3B/7B` & `FlashVSR`) + `VividFace` Face-Crop Benchmark
- Benchmark **`1280×704` (`16.6m` / `25.0m`) + `SeedVR2` (Apache-2.0, `~30s`)** and **`FlashVSR` (`~15s`)** side-by-side against `Exp-MS1` (`540p → 1080p`) specifically on **small background faces (`32–80 px`)** in `gold-04` boardroom wide shots.
- If `720p + SeedVR2/FlashVSR` matches or beats native 1080p on background faces, it delivers **`2.84×–3.06×` speedup (`17.1m / 25.5m`) with zero audio touch**. If distant faces look overly smoothed/warped, layer `VividFace` (`~7s`) on tracked face tubes or prefer `Exp-MS1`!

#### `Exp-MS4` (Priority 4 — Synergy With Fleet Sparse-Attention Agent): Stack `Exp-MS1` (`540p→1080p`) + Block-Sparse Attention (`AttenCarve` / Radial / STA)
- At `1920×1088` (`5.1s`), **53.0% of all DiT FLOPs are self-attention** (`4,930 TF` out of `9,304 TF`).
- Applying `70–80%` sparse attention (keeping `text`, `<Picture 1>`, and `audio` rows **100% dense** to protect face identity and AV sync!) cuts Stage-2 1080p step time by **`~1.55×–1.70×`**.
- **Combined Stack (`Exp-MS1` + Sparse Attn + `TaylorN2`):** Drops `5.1s` 1080p from **`78.0 min → ~26–29 min`** (`~2.8×` vs `34f`, **`~4.2×` vs `50f` exact**) — and with per-modality FP8 (`~1.5×` on Linear GEMMs), reaches **`~17–19 min` for 5.1s native-quality 1080p AV video on a single GB10**!

#### `Exp-MS5` (Priority 5 — Medium-Term R&D, ~2–4 GPU-Days): Custom H3-VAE `2×` Latent Upsampler (`LUA`/`LTX-2` Architecture) + Unshifted 8-Step Refiner
- Train a lightweight `~80M` SwinIR / 3D-ResNet pixel-shuffle latent upsampler specifically for MiniMax-H3's 24-channel `16×4` causal VAE (`[B, 24, T, 34, 60] → [B, 24, T, 68, 120]`) using $\mathcal{L}_1(\text{latent}) + 2.0 \cdot \mathcal{L}_{\text{LPIPS}}(\text{decoded pixel})$ (per **LUVE** `arXiv:2602.11564` & **LUA** `arXiv:2511.10629`).
- Pair with an **unshifted (`shift=1.5–2.0`) 8–10 step 1080p refinement pass** starting at $\sigma = 0.45$, with **native 1080p `<Picture 1>`** and **locked clean Stage-1 audio**. Eliminates VAE round-trip latency and ghosting while cutting `5.1s` 1080p (`540p Base + 8-step 1080p Refine`) to **`~31 min` (eager) / `~14–16 min` (stacked w/ Sparse Attn + FP8)**.

---

## 6. Verified Bibliography (2023–2026)

| Method / Model | arXiv ID / Repo | Year | Key Contribution Relevant to 1080p MiniMax-H3 |
| :--- | :--- | :---: | :--- |
| **Jenga** | `arXiv:2505.16864` / `github.com/JIA-Lab-research/Jenga` | 2025 | Training-free ProRes + Hilbert-curve `AttenCarve`; shift bump $\alpha+2$; Text-Attention Amplifier $\beta$ prevents low-res FOV shrinkage (`8.83×` speedup). |
| **Spectral Progressive Diffusion** | `arXiv:2605.18736` | 2026 | Orthonormal Spectral Noise Expansion + exact flow-matching timestep alignment Eqs. (5)–(6); data-power-spectrum switch $t^*$ (`2.5×` training-free on Wan). |
| **TRACE** | `arXiv:2611.15983` / `github.com/libozhu03/TRACE` | 2026 | Coupled noise ($R z_0^H=\epsilon^L$), one-time VAE transfer offset $\delta^H$, zero-HR-forward early transport Eq. (4), duplicate-subject TGSC (`2.0–2.9×` @ 1080p/4K). |
| **MrFlow** | `arXiv:2607.01642` | 2026 | Proves pixel-space GAN SR between LR and HR flow stages beats naive latent interpolation (`10×` speedup within `<1%` gap on FLUX/Qwen-Image). |
| **Pyramidal Flow Matching** | `arXiv:2410.05954` | 2024/25 | Unified multi-stage spatial/temporal pyramidal flow matching in a single DiT. |
| **PyramidalWan** | `arXiv:2601.04792` | 2026 | Converts pretrained Wan2.1 to 3-stage spatiotemporal pyramid via Haar-orthogonal transitions + cheap fine-tuning (`632ms → 34ms → 7.6ms`/step). |
| **PPFlow** | `arXiv:2506.23543` | 2025 | Pyramidal Patchification Flow: coarse patch sizes early, fine patch sizes late on full latent grid. |
| **Phase-Aligned RoPE (PMA)** | `arXiv:2511.19778` | 2025/26 | Diagnoses RoPE periodic scale bias $\kappa(\Delta)$ breaking mixed-resolution DiTs; training-free PMA stabilizes HR-salient / LR-background denoising. |
| **CineScale** | `arXiv:2508.15774` | 2025/26 | Adaptively Rectified RoPE unlocks crisp 4K on 720p-trained Wan2.2/Hunyuan/CogVideoX without NTK blur. |
| **DyPE** | `arXiv:2510.20766` | 2025 | Dynamic timestep-decaying RoPE extrapolation $\kappa(t) = \lambda_s t^{\lambda_t}$ (compress early, full native RoPE late for crisp details). |
| **TIDE** | `arXiv:2603.08928` | 2026 | Attention entropy analysis ($H_i = \log L - \sigma_i^2/2$), Text Anchoring, and step-aware YaRN temperature control. |
| **SEGA / UltraImage / RIFLEx** | `arXiv:2605.22668`, `2512.04504`, `2502.15894` | 2025–26 | Spectral-energy RoPE scaling, recursive dominant-frequency correction, and temporal RoPE length extrapolation. |
| **LSRNA** | `arXiv:2503.18446` | 2025 | Proves bilinear latent upsampling causes manifold deviation while RGB bicubic over-smooths; fixes via learned Latent SR + Region-wise Noise Addition. |
| **LUA (Latent Upscaler Adapter)** | `arXiv:2511.10629` | 2025 | Lightweight SwinIR + pixel-shuffle single-pass latent upscaler before VAE decode (`+0.42s` @ 1K, preserves eyelashes/skin). |
| **FrescoDiffusion / UltraGen / AtlasVid** | `arXiv:2603.17555`, `2510.18775`, `2605.16649` | 2025–26 | Proves naive tiling fails on global-attention Video DiTs without global prior regularization or trained hierarchical global+local attention. |
| **UNet High-Res Classics** | `arXiv:2310.07702` (ScaleCrafter), `2311.17528` (HiDiffusion), `2311.16973` (DemoFusion), `2403.12963` (FouriScale), `2406.16476` (ResMaster), `2412.09626` (FreeScale) | 2023–25 | Foundational conv-dilation / sub-lattice / frequency-fusion methods; explain why global-attention Video DiTs require RoPE & trajectory-level redesigns. |
| **HunyuanVideo 1.5** | `arXiv:2511.18870` | 2025 | Open-weights 8.3B DiT + cascaded 8.3B SR-DiT (learned latent alignment + channel concat + re-injected text & I2V image context). |
| **LTX-Video & LTX-2** | `arXiv:2501.00103`, `arXiv:2601.03233` | 2025–26 | Asymmetric 14B+5B AV DiT, 1D temporal AV cross-attn RoPE, `LTX2LatentUpsamplerModel` (`2×`), 3-step distilled Stage-2 (`[0.909, 0.725, 0.422, 0]`). |
| **Kandinsky 6.0 Video** | `arXiv:2610.05608` | 2026 | MIT-licensed 29B AV CrossDiT + `×2`/`×4` Latent Upscaler + 2-NFE $\pi$-Flow Hann-tiled 1080p SR-DiT. |
| **Apollo** | `arXiv:2601.04151` | 2026 | Single-tower Omni-Full Attention AV MM-DiT + `MixD-RoPE` shared temporal axis (closest architectural twin to MiniMax-H3). |
| **AVCache** | `arXiv:2612.11383` | 2026 | Proves audio stream is unstable mid-denoising (`1–5%` compute) and caching/perturbing it causes cross-modal drift; motivates never interrupting `sched_a`. |
| **FlashVideo / SimpleGVR / LUVE / Ultra Flash** | `arXiv:2502.05179`, `2506.19838`, `2602.11564`, `2606.09150` | 2025–26 | Straight LR→HR 4-NFE flow cascades, AIGC-degradation curricula, INR video latent upsamplers (`VLUer`), and real-time 1K/2K streaming SR. |
| **SeedVR / SeedVR2** | `arXiv:2501.01320`, `arXiv:2506.05301` | 2025–26 | Apache-2.0 1-step Adversarial Post-Training VSR DiT with Adaptive Window Attention (`4×+` faster than multi-step VSR). |
| **FlashVSR / SwiftVR** | `arXiv:2510.12747`, `arXiv:2606.09516` | 2025–26 | 1-step streaming Wan2.1 VSR, Locality-Constrained Sparse Attn, Tiny Conditional Decoder (`7×` faster VAE, `~17 FPS` @ `768×1408`). |
| **STAR / DOVE / Upscale-A-Video / VEnhancer** | `arXiv:2501.02976`, `2505.16239`, `2312.06640`, `2407.07667` | 2023–25 | T2V-prior VSR (LIEM + Dynamic Frequency Loss in STAR; 1-step `28×` speedup in DOVE; background-drift trade-offs in VEnhancer). |
| **CreativeVR** | `arXiv:2512.12060` | 2025 | Structure/motion-correcting VSR adapter trained on temporally coherent warping/morphing; repairs distorted AIGC faces/hands (`+37%` FIQA). |
| **VividFace / DVFace / FADRA / RGFVR** | `arXiv:2509.23584`, `2604.14560`, `2607.06389`, `2606.16401` | 2025–26 | 1-step & reference-guided temporal Video Face Restoration (`VividFace`: `2.7×` faster than SeedVR2-3B; `RGFVR`: identity-ref flow matching). |
| **RFV-LQ / PGTFormer** | `arXiv:2410.11828`, `arXiv:2404.13640` | 2024 | Proves per-frame 2D blind face restoration breaks temporal consistency on video faces. |
| **SD3 / Cosmos-Predict2.5 / Cosmos 3** | `arXiv:2403.03206`, `2511.00062`, `2606.02800` | 2024–26 | Rectified-flow resolution-dependent time-shift scaling law and omnimodal world-model flow architectures. |
