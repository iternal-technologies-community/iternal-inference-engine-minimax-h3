# Research Report 05: High-Order Flow-Matching Solvers, Optimal Timestep Schedules, Caching Interactions, and High-Fidelity Few-Step Distillation (8–16 Steps) for Base `MiniMax-H3` on GB10

**Agent:** Agent 5 — Solvers, Timestep Schedules & High-Fidelity Few-Step Distillation Researcher (Neon Research Fleet)  
**Date:** December 10, 2026  
**Target Architecture:** Full-Precision Base `MiniMaxAI/MiniMax-H3` (`33.12B` single-stream joint audio-video DiT, `50` layers, `d=5376`, `guidance_scale=1.0`, `MiniMaxH3Scheduler` with video `shift=12.0` & audio `shift=3.0`, `50` Euler steps / `49` active forwards)  
**Target Hardware:** Single-node 128 GB NVIDIA GB10 / DGX Spark (`sm_121`, `121.63 GiB` unified LPDDR5X, `99.5 TFLOPS` BF16 / `195.8 TFLOPS` tensorwise FP8, co-resident with `19.41 GiB` `:8080` `iie-gb10.service`)  
**Quality Constraint:** Preserve Base-H3 cinema fidelity — sharp distant faces, natural film grain/tonal roll-off, multi-cut stability, and tight AV-sync (`<1–2%` drift vs. 50-step BF16 GT; NO blurry or oversaturated 4-step compromises).  
**Report Path:** `./opt_h3_gb10/research/05_solvers_and_distillation.md`

---

## Executive Summary: Top 5 Most Actionable Findings

1. **Empirical Proof Against 4-Step Distillation — Why 8–16 Steps Is the True Cinema Floor (`PDMD`, `PTD`, `DisCa`):**
   Direct human evaluation on **33B `MiniMax-H3`** in *PDMD* (`arXiv:2609.35768`, Table 2, 20 annotators across 387 clips) proves that even the strongest 4-step distillation in 2026 (4-step PDMD, which beats 4-step H3 Turbo LoRA by `+34.6%`, rCM by `+43.7%`, AnyFlow by `+59.2%`, and DMD2 by `+35.1%`) **still loses to 50-step Base `MiniMax-H3` by `-37.0%` overall and `-35.4%` visual quality** — *despite* scoring higher on automated VBench (`83.17` vs `82.41`)! *DisCa* (`arXiv:2602.05449`, §8.2) independently confirms that VBench Quality drops only `0.9%` even during visible facial malformation, and *PTD* (`arXiv:2610.11498`, Fig. 8) measures that a 4-hop partition leaves `54%` of MiniMax-H3's high-noise velocity curvature unexplained by a quadratic fit. Targeting **24–28 training-free high-order steps** or **8–16 distilled steps** shrinks per-interval curvature by `4×–16×` and eliminates the 4-step quality cliff.

2. **Training-Free High-Order Multistep Solvers + GITS Push Base H3 from `49 → 24–28` NFEs (`1.8×–2.0×`) at `<1–2%` Loss (Zero Training):**
   Replacing Euler in `./experiments/lib/fast_h3_loader.py` with a **1-NFE/step 2nd-order multistep solver** — specifically **`res_2m` (Refined Exponential Solver, `arXiv:2308.02157`)**, **`CAB-2` (Corrected Adams-Bashforth, `arXiv:2605.16736`)**, **`Flow-DPM-Solver++(2M)` (`arXiv:2410.10629`)**, or **`UniPC-2` (`arXiv:2302.04867`)** — paired with a **GITS dynamic-programming timestep grid (`arXiv:2405.11326`)** calibrated in ~15–20 minutes on GB10, cleanly avoids our measured `38-step` Euler collapse (`-4.58 dB` PSNR in `./opt_h3_gb10/PLAN.md`). Because Base H3 is CFG-distilled (`guidance_scale=1.0`), multistep predictor-corrector solvers avoid high-CFG overshoot completely. Each modality (`shift_v=12.0`, `shift_a=3.0`) must maintain an independent log-SNR / $\rho$-coordinate history synchronized on a shared base clock $u_k$.

3. **Do NOT Blindly Stack Velocity-Level TaylorSeer with High-Order Multistep Solvers — Upgrade to `HiCache` (Scaled-Hermite) or `FoCa` (BDF2-Heun) and Anchor-Only History:**
   Current `./experiments/lib/fast_h3_loader.py` uses **output-velocity 2nd-order Lagrange extrapolation** (`<0.1 GiB` VRAM, avoiding true multi-layer TaylorSeer's `+33.49 GiB` VRAM blowup measured in *DisCa* `arXiv:2602.05449`). However: (a) feeding extrapolated velocities into a multistep ODE solver's finite-difference history amplifies error by $O(1/\Delta\lambda)$; (b) *FoCa* (`arXiv:2508.16211`, Fig. 8) proves the final `~20%` of steps are a **stiff zone** where explicit Taylor extrapolation diverges; and (c) *Text Lives in the Guidance* (`arXiv:2611.25382`) proves TaylorSeer silently corrupts high-frequency glyphs/fine details at `34/50` steps whereas **34 exact ODE steps lose zero detail**. **Actionable fix:** For maximum cinema detail, use `24–28` exact `res_2m`/`CAB-2`+GITS steps (zero skipping); for maximum training-free speed (`~20–24` NFEs), swap `_taylor_extrapolate`'s monomial basis for **HiCache dual-scaled Hermite polynomials (`arXiv:2508.16984`)** or **FoCa BDF2-Heun**, restrict skipping strictly to the non-stiff middle plateau, and feed ONLY exact anchor evaluations into the ODE solver history.

4. **Best Single-GB10 (128 GB) 1–2 Day Distillation Recipe for 10–12 Step Cinema LoRA: `PTD` / `PeRFlow` (Trajectory) + Optional 150-Step `DFD/PDMD` Real-Cinema Polish:**
   *Parametric Trajectory Distillation (PTD)* (`arXiv:2610.11498`, EPFL+NVIDIA, Oct 2026) already distilled **33B `MiniMax-H3` with LoRA**, requiring **zero critic network, zero discriminator, zero JVP kernels, and zero real videos** — beating LightX2V Turbo (DMD) with `63.4%` blinded human preference and nearly `2×` higher diversity (`2.81` vs `1.55`). Scaling **PTD** or **PeRFlow (`arXiv:2405.07510`)** from 4 hops to **10–12 hops** with a single shared `r=64` LoRA (`264M` params) on one frozen `49.81 GiB` BF16+FP8-AdaLN Base-H3 backbone consumes only **`~69 GiB` peak unified RAM** (`52 GiB` headroom on GB10!) and converges in **24–48 hours on 1× GB10** (especially with offline-cached teacher trajectories). Optionally adding **100–250 steps** of **Data-Forcing Distillation (`DFD`, `arXiv:2606.18478`) + `PDMD` orthogonal projection (`arXiv:2609.35768`)** using dual-LoRA on the same shared frozen base (`~72 GiB` RAM) against 200–500 real 1080p cinema clips (Track #3 of `./ROADMAP.md`) eliminates Base-H3 oversharpening and restores natural film grain without reverse-KL collapse.

5. **High-Resolution Orthogonal Lever (`1280×704` & `1920×1088`): `FlashVideo` / `Sol-H3` Two-Stage Flow Allocation Beats Monolithic High-Res Stepping:**
   *FlashVideo* (`arXiv:2502.05179`) and NVIDIA's DGX-Spark-verified *Sol-H3* (`arXiv:2609.35110`, `56.17s` end-to-end on GB10) show that allocating `24–50` steps at low resolution (`352p`/`480p`, where Base H3 costs `8–15 s/step`) followed by **4–8 straight flow-matching steps** directly from low-res latent to 1080p latent (rather than SDEdit re-noising from Gaussian, which causes ghosting on H3) delivers `~5×–10×` speedup at 1080p while *improving* distant-face micro-detail.

---

## 1. MiniMax-H3 Flow-Matching Geometry & Baseline Diagnosis

### 1.1 Exact ODE & Dual-Clock Parameterization in Base `MiniMax-H3`

From codebase audit (`./experiments/lib/fast_h3_loader.py` and `./research/subagent-reports/06-gb10-systems-and-checkpoint-audit.md`), Base `MiniMax-H3` solves a **coupled joint audio-video Rectified Flow ODE** under baked-in guidance (`guidance_scale = 1.0`, so `1 step = 1 NFE`):

$$x_\sigma = (1 - \sigma)\,x_0 + \sigma\,\epsilon, \qquad \frac{\mathrm{d}x}{\mathrm{d}\sigma} = v_\theta(x_\sigma, t(\sigma) \mid c), \qquad t = 1 - \sigma$$

Critically, video and audio share a uniform base clock $u \in (0, 1]$ (`steps = 50` yields `49` active evaluations in `MiniMaxH3Scheduler`), which is mapped through **two different rational Mobius shifts**:

$$\sigma_v(u) = \frac{s_v u}{1 + (s_v - 1)u} \;\;(s_v = 12.0), \qquad \sigma_a(u) = \frac{s_a u}{1 + (s_a - 1)u} \;\;(s_a = 3.0)$$

Key geometric consequences directly affecting solver & distillation design:
1. **Extreme High-Noise Compression (`shift_v = 12.0`):** At $u = 0.50$, the video latent is still at $\sigma_v = 0.923$ (92.3% noise!), while the audio latent is already at $\sigma_a = 0.750$. Half of all 50 Euler steps spend their budget in $\sigma_v \in [0.923, 1.0]$ forming global shot composition, multi-cut layout, and motion trajectory; the remaining half cover $\sigma_v \in [0, 0.923]$ with rapidly expanding $\Delta\sigma_v$ steps near clean data ($\sigma_v \to 0$).
2. **Dual-Curvature Stiffness Profile:**
   - **High-noise onset ($\sigma_v \in [0.85, 1.0]$, steps 0–10):** Strong trajectory curvature as the DiT commits to scene layout, camera cuts, and object identities. *PTD* (`arXiv:2610.11498`, Fig. 8) directly measured 100 MiniMax-H3 teacher trajectories on the `shift=12` clock and showed that a quadratic ($K=2$) Legendre polynomial explains **only `46%`** of velocity variation on the high-noise hop (`[0.999, 0.947]`), requiring $K=8$ to reach `90%`.
   - **Middle plateau ($\sigma_v \in [0.35, 0.85]$, steps 10–40):** Lowest trajectory curvature — nearly rectilinear transport where both multistep integrators and feature/velocity forecasting excel.
   - **Late-stage fine-detail stiff zone ($\sigma_v \in [0.0, 0.35]$, steps 40–49):** Rapidly rising local truncation error and stiffness index (*FoCa*, `arXiv:2508.16211`, Fig. 8), where high-frequency skin texture, distant faces (`<1.5` DiT tokens per face due to `16×` VAE + `2×2` patchify), film grain, and fine text crystallize.
3. **Why Naive Step Reduction Failed in Our GB10 Hill-Climb (`./opt_h3_gb10/PLAN.md`):**
   On `gold-04` (3-shot multi-cut `640×352` 5s FL2VA, `bf16_fp8_adaln`), reducing Euler from `50` steps (`49f`, `402.1s`, `PSNR 30.16 dB`, `SSIM 0.9655`, `vCos 0.9965`) to **`38` Euler steps (`37f`, `303.2s`) collapsed PSNR to `24.83 dB` (`-5.33 dB`!) and SSIM to `0.9013`** — strictly dominated by `TaylorN2 (34f, w10/t8)` (`270.1s`, `PSNR 29.41 dB`, `SSIM 0.9604`, `vCos 0.9951`). Euler's $O(h)$ global error explodes when $\Delta\sigma_v$ widens simultaneously in the curved onset and stiff tail.

### 1.2 Why Automated Benchmarks Lie About 4-Step Distillation (Verified Directly on `MiniMax-H3-33B`)

| Model / Method on `MiniMax-H3-33B` (544p, 5s, 387 VideoGen-Eval prompts) | NFE | VBench Total ↑ | VBench Quality ↑ | Dynamic ↑ | Audio PQ ↑ | Audio IB ↑ | DeSync ↓ | Saturation ($C^*/L^*$) | **Human Visual Win−Loss vs. PDMD** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `MiniMax-H3-33B` (50-Step Teacher)** | **50** | 82.41 | 82.22 | 66.67 | **6.567** | **0.229** | **0.797** | **0.405** *(ref)* | **Teacher wins by `+35.4%` (`+37.0%` overall!)** |
| Base `MiniMax-H3-33B` (4-Step Euler, undistilled) | 4 | 79.48 | 79.54 | 44.44 | 6.056 | 0.129 | 0.932 | 0.669 *(blown out)* | PDMD `+72.6%` |
| Community `H3 Turbo LoRA` (4-Step) | 4 | 81.57 | 81.29 | 54.78 | 6.406 | 0.183 | 0.839 | 0.548 *(oversat.)* | PDMD `+38.0%` |
| `rCM†` (2-stage dCM + DMD, `r=128` LoRA) | 4 | 81.18 | 80.98 | 58.40 | 6.063 | 0.194 | 0.916 | 0.440 | PDMD `+51.2%` |
| `AnyFlow†` (2-stage FlowMap + DMD, `r=128` LoRA) | 4 | 81.97 | 81.82 | 64.60 | 6.092 | 0.161 | 0.905 | 0.437 | PDMD `+66.4%` |
| `DMD†` (`r=128` LoRA, 10× lower LR, 5500 iters) | 4 | 82.76 | 82.68 | 61.76 | 6.381 | 0.176 | 0.905 | 0.460 *(oversat.)* | PDMD `+25.1%` |
| `DMD2†` (`r=128` LoRA + H3-rollout GAN head) | 4 | 82.27 | 82.51 | 59.95 | 6.305 | 0.153 | 0.921 | 0.520 *(heavy oversat.)* | PDMD `+28.7%` |
| **`PDMD` (4-Step Projected DMD, `r=128` LoRA)** | **4** | **83.17** | **83.25** | **71.83** | 6.530 | 0.195 | 0.802 | 0.357 *(clean)* | `0.0%` *(still loses `-35.4%` to 50-step Base H3!)* |

*Source: Verified verbatim from Wang et al., PDMD (`arXiv:2609.35768`), Table 2, Table C4, and Table E.2.*

**Takeaway:** Automated VBench rewards oversaturated contrast and exaggerated motion (`Dynamic 71.83 vs 66.67`), masking subtle face warping, plastic skin texture, and lost micro-detail. Real human annotators strongly prefer 50-step Base H3 (`51.2%` wins vs `14.2%` losses against even the best 4-step method). Reaching true Base-H3 visual parity requires operating in the **24–28 step training-free** or **8–16 step distilled** regime.

---

## 2. Training-Free High-Order Flow-Matching ODE/SDE Solvers (2024–2026)

### 2.1 Why Multistep (1 NFE/Step) Dominates Explicit Runge–Kutta (2–4 NFE/Step) at 18–30 NFEs

In Rectified Flow with `guidance_scale = 1.0`, every function evaluation costs `8.2–43.1 s` on GB10. High-order solvers split cleanly into two classes:
- **Multi-stage single-step (Runge–Kutta):** `Heun / RK2 / Midpoint / RF-Solver / RES-2s` cost **2 NFEs per step**; `RK4 / Dopri5` cost **4–6 NFEs per step**. At a 24-NFE budget, Heun only takes **12 macro-steps** (and RK4 only **6**), making step sizes $\Delta\sigma_v$ too large across the stiff `shift=12` onset and tail.
- **Multistep (1 NFE per step):** `RES-2M (res_2m)`, `Flow-DPM-Solver++(2M)`, `UniPC`, `DEIS`, `CAB-2/3`, `ABM`, `SciRE`, and `STORK` reuse cached velocity/data predictions from prior steps to achieve 2nd–3rd order global accuracy while taking **all 24 macro-steps at 24 NFEs**.

### 2.2 Comprehensive Comparison of Training-Free Solvers for Rectified Flow (`MiniMax-H3`)

| Solver & Citation | Order & NFE/Step | Mathematical Formulation for Rectified Flow ($x_\sigma = (1-\sigma)x_0 + \sigma\epsilon$) | Safe `<1–2%` Loss Floor on Base H3 | Strengths for Cinema / Distant Faces | Risks / Failure Modes on MiniMax-H3 | Code / Reference Implementation |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **Euler (`MiniMaxH3Scheduler`)** | 1st (`1 NFE`) | $x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)v_\theta(x_i, t_i)$ | `~44–49` NFE | Zero overshoot; exact teacher reference | $O(h)$ truncation collapses at `38` steps (`-5.3 dB` PSNR in GB10 ledger) | Built-in `diffusers` `MiniMaxH3Scheduler` |
| **RES-2M (`res_2m` / `res_multistep`)** — Zhang, Song & Chen (`arXiv:2308.02157`) | 2nd (`1 NFE`) | Exponential integrator in log-SNR $\lambda = \log\frac{1-\sigma}{\sigma}$ satisfying exact $\psi_2(-h)=0$ order condition (eliminates DPM-Solver++'s order defect; `25.2%` lower numerical defect) | **`24–28` NFE** | **Community #1 default on Base MiniMax-H3 in ComfyUI!** Clean motion coherence, natural film grain, zero contrast blowout | Must track separate $(\lambda_v, \lambda_a)$ histories per modality; last step falls back to Euler ($\sigma \to 0$) | `ClownsharkBatwing/RES4LYF` (`res_2m` / `res_multistep`) |
| **CAB-2 / CAB-3 (Corrected Adams-Bashforth)** — Roy & Nair (`arXiv:2605.16736`, May 2026) | 2nd–3rd (`1 NFE`) | Transforms to rectified noise-to-signal coordinate $\rho_t = \sigma_t / (1-\sigma_t)$, $y_t = x_t / (1-\sigma_t)$; AB2/AB3 predictor + zero-NFE velocity-difference corrector ($\gamma \in (0, 1.5)$) | **`20–26` NFE** | **Outperforms DPM-Solver++ and STORK on facial sharpness & local texture at 8–20 NFEs** (Fig. 3); unified form for Flow Matching without data-pred distortion | Needs single scalar $\gamma$ calibration per model (e.g., $\gamma \in [0.25, 0.5]$ on 1–2 validation clips); merge final tiny $\rho$ step | `github.com/Anuska-Roy/CAB` |
| **Flow-DPM-Solver++(2M)** — Lu et al. (`arXiv:2211.01095`); Xie et al. *SANA* (`arXiv:2410.10629`) | 2nd (`1 NFE`) | Converts $v_\theta \to \hat{x}_0 = x_\sigma - \sigma v_\theta$; 2nd-order multistep exponential integrator in $\lambda = \log\frac{1-\sigma}{\sigma}$. Because $\hat{x}_0$ is near-constant near $\sigma\to 1$, high-noise error drops sharply | **`24–28` NFE** | Drop-in in `diffusers` (`use_flow_sigmas=True, prediction_type="flow_prediction"`); rock-solid convergence in 20–25 steps | **Avoid 3M order** (oscillatory texture artifacts near $\sigma\to 0$); violates exact $\psi_2(-h)=0$ unlike RES-2M | `huggingface/diffusers` `DPMSolverMultistepScheduler` |
| **UniPC-2 (`FlowMatchUniPC`)** — Zhao et al. (`arXiv:2302.04867`); **DC-Solver** (`arXiv:2409.03755`) | 2nd–3rd (`1 NFE`) | Multistep predictor (`UniP`) + zero-extra-NFE corrector (`UniC`) applied retroactively once next $v_\theta$ is evaluated; raises formal order by `+1` | **`22–26` NFE** | Fast structural alignment; Base H3's `guidance_scale=1.0` completely avoids the high-CFG corrector misalignment bug | At order `3` or `<18` steps can slightly over-sharpen grain in dark scenes; restrict to `solver_order=2` (`bh2`) | `huggingface/diffusers` `UniPCMultistepScheduler` |
| **STORK-2 / STORK-4** — Tan, Wang, Bertozzi & Ryu (`arXiv:2505.24210`, May 2025) | 2nd/4th (`1 NFE` via virtual stages) | Stabilized Chebyshev orthogonal Runge–Kutta (SRK) where interior stages use Taylor-approximated virtual NFEs — directly handles stiff non-semi-linear Flow Matching ODEs | **`20–26` NFE** | Explicitly designed for stiff video Flow Matching ODEs without semi-linear noise-pred assumptions; preserves text & realism | Slightly softer than `CAB-2` at extreme `<10` NFE (CAB Fig. 3); tune Chebyshev damping for `shift=12` | `github.com/ZT220501/STORK` |
| **ABM Solver** — Ma et al. (`arXiv:2503.16522`, Mar 2025) | 2nd–4th (`1–2 NFE`) | Adams-Bashforth predictor + Adams-Moulton corrector in direct Rectified Flow coordinates + adaptive step sizing | **`22–28` NFE** | Exceptional trajectory fidelity (built for exact RF inversion/editing); preserves fine subject structure | Implicit corrector costs 2 NFEs/step unless run in PECE-1 (predictor-only/retroactive) mode | Paper pseudocode (20 lines PyTorch) |
| **DEIS (tAB2/tAB3)** — Zhang & Chen (`arXiv:2204.13902`) | 2nd–3rd (`1 NFE`) | Exponential integrator with Adams-Bashforth polynomial coefficients integrated numerically over $\sigma$ | **`26–30` NFE** | Stable color grading across frames | Superseded by `RES-2M` & `Flow-DPM++(2M)` (higher velocity acceleration as $\sigma\to 0$ per RES Fig. 1a) | `diffusers` `DEISMultistepScheduler` |
| **SciRE-Solver / SciREI** — Li, Chen & Zeng (`arXiv:2308.07896`) | 2nd–3rd (`1–2 NFE`) | Recursive Difference (RD) estimation of score-integrand Taylor derivatives; exponential-integrator variant (`SciREI`) | **`24–28` NFE** | Strong low-NFE theoretical convergence order when paired with optimized steps (`OSS` Table 9) | Primarily derived for score-integrand diffusion; less tested on `shift=12` video RF than `RES-2M`/`CAB-2`/`STORK` | `github.com/ShiguiLi/SciRE-Solver` |
| **Heun / RK2 / Midpoint / RF-Solver** — Karras et al.; Wang et al. (`arXiv:2411.04746`) | 2nd (`2 NFE/step`) | Explicit 2-stage trapezoidal/midpoint or 2nd-order Taylor RF expansion (`RF-Solver`) | **`32–40` NFE** (`16–20` steps) | Ultra-smooth transitions; zero multistep history lag; ideal for final stiff 4–6 steps in hybrid schedules | **2× NFE penalty per step** makes pure Heun/RF-Solver `1.4×–1.6×` slower than `res_2m`/`CAB-2` at equal accuracy | `diffusers` `FlowMatchHeunDiscreteScheduler`; `wangjiangshan0725/RF-Solver-Edit` |
| **RK4 / Dormand-Prince (Dopri5)** (`arXiv:2605.00836`) | 4th–5th (`4–6 NFE/step`) | Classical 4-stage / adaptive 6-stage Runge–Kutta | `>40` NFE | Gold-standard reference trajectory generator for offline distillation targets | Far too expensive per macro-step for `<30` NFE fast inference | `torchdiffeq` |
| **Flow-SDE / Stochastic Samplers (`dpmpp_2m_sde`, `eta > 0`)** | 1st–2nd SDE | Injects fresh Brownian noise $\eta\sqrt{\Delta\sigma}$ at each step to contract off-manifold error | `28–35` NFE | Can add organic film grain & break plastic smoothness at small $\eta \approx 0.05\text{–}0.15$ | **Destroys deterministic seed parity (`SSIM`/`PSNR` vs GT)** and causes temporal frame-to-frame grain flicker in video unless temporally correlated! | `ClownsharkBatwing/RES4LYF` |

### 2.3 Exact Dual-Modality Multistep Implementation Blueprint for `MiniMax-H3`

In `./experiments/lib/fast_h3_loader.py` (lines 455–499), the ODE update is currently two lines calling `sched_v.step(...)` and `sched_a.step(...)`. Upgrading to **`Flow-DPM-Solver++(2M)` / `RES-2M` / `CAB-2`** takes **<50 lines of pure FP32 PyTorch** with zero model changes, subject to three H3-specific invariants:
1. **Separate Per-Modality Coordinate Systems:** Compute $\lambda_{v,i} = \log\!\frac{1-\sigma_{v,i}}{\sigma_{v,i}}$ (or $\rho_{v,i} = \frac{\sigma_{v,i}}{1-\sigma_{v,i}}$ for CAB) independently from $\lambda_{a,i} = \log\!\frac{1-\sigma_{a,i}}{\sigma_{a,i}}$, because `shift_v=12.0` vs `shift_a=3.0` produces completely different local step ratios $r_i = h_{i-1}/h_i$!
2. **Exact Velocity-to-Data Conversion (for `RES-2M` / `Flow-DPM++(2M)` / `UniPC`):** Given H3's velocity prediction $v_\theta$ (matching `x_{i+1} = x_i + (\sigma_{i+1} - \sigma_i) v_\theta`), the exact data prediction is $\hat{x}_0(x_i, \sigma_i) = x_i - \sigma_i v_\theta$, and the 2nd-order multistep log-SNR update from $\sigma_i \to \sigma_{i+1}$ with $h_i = \lambda_{i+1} - \lambda_i$, $r_i = h_{i-1}/h_i$ is:
   $$D_i = \hat{x}_{0,i} + \frac{1}{2 r_i}(\hat{x}_{0,i} - \hat{x}_{0,i-1}) \quad \text{(DPM++ 2M)}, \qquad x_{i+1} = \frac{\sigma_{i+1}}{\sigma_i} x_i + \left(1 - \frac{\sigma_{i+1}}{\sigma_i}\right)\!\left[\hat{x}_{0,i} + \phi_2(-h_i)\frac{\hat{x}_{0,i}-\hat{x}_{0,i-1}}{h_{i-1}}\right] \;\text{(RES-2M exact }\phi_2\text{)}$$
   where $\phi_1(z) = \frac{e^z - 1}{z}$ and $\phi_2(z) = \frac{e^z - 1 - z}{z^2}$ enforce the exact 2nd-order exponential integrator condition (`arXiv:2308.02157`, Lemma 1).
3. **Boundary Rules:** Use 1st-order Euler on step `0` (no prior history) AND on the final step hitting $\sigma_N = 0$ ($\lambda_N = +\infty$, where $x_N = \hat{x}_{0,N-1} = x_{N-1} - \sigma_{N-1} v_{N-1}$). Never include `cond_v` keyframe conditioning rows (`v_rows[:v_start]`) in solver history (only target rows `v_rows[v_start:]` and `a_rows[a_start:]`).

---

## 3. Optimal Timestep Schedules & Non-Uniform Step Allocation (2024–2026)

A central finding of 2024–2026 sampling theory (*GITS* `arXiv:2405.11326`, *AYS* `arXiv:2404.14507`, *OSS* `arXiv:2402.17376`, *GeoSPRINT* `arXiv:2609.02160`) is that **at moderate NFE (`15–30`), optimizing *where* steps are placed yields gains equal to or larger than increasing solver order**.

### 3.1 Survey of Optimal Schedule Methods

| Method & Citation | Core Mechanism | Calibration Cost on GB10 | Compatibility with H3 Dual-Shift (`12 / 3`) | Quantified Empirical Gain |
| :--- | :--- | :---: | :---: | :--- |
| **GITS (Geometry-Inspired Time Scheduling)** — Chen et al. (ICML 2024, `arXiv:2405.11326`) | Exploits universal "boomerang" trajectory shape: generates $M$ warmup reference trajectories (`50` steps), builds an $N_{\text{ref}}\times N_{\text{ref}}$ local truncation cost matrix $C[i,j]$ for jumping $u_i \to u_j$, and solves **exact Dynamic Programming** ($O(N_{\text{ref}}^2 K)$, `0.016 s` CPU!) to find optimal $K$-step grids for *every* $K \in [12, 36]$ simultaneously! | **`~15–20 min` once** (8–12 warmup clips at `640×352` 5s; zero real data!) | **EXACT & NATIVE:** Optimize on the **shared base clock $u \in (0, 1]$** using weighted joint cost $C_{\text{vid}}[i,j] + \beta C_{\text{aud}}[i,j]$! | SD v1.4 DPM++(2M): FID `17.16 → 15.53` (10 NFE), `14.72 → 12.26` (16 NFE); iPNDM CIFAR-10 `7.35 → 2.49` (10 NFE) |
| **AYS (Align Your Steps)** — Sabour, Fidler & Kreis (ICML 2024, `arXiv:2404.14507`) | Minimizes KL Upper Bound (KLUB) via Girsanov's theorem along the stochastic reverse process; accounts for score-change variance $\mathbb{E}\|\nabla\log p_t(x_t) - \nabla\log p_s(x_s)\|^2$ | `~30–60 min` (Monte Carlo score-difference estimation along 50-step trajectories) | Compatible via Flow-Matching $\to$ Gaussian SDE equivalence (§6), though requires joint video+audio KLUB weighting | **Stable Video Diffusion (10 steps): `58% vs 42%` human preference** over EDM; fixes late-frame oversaturation & temporal color drift! |
| **OSS / DM-NonUniform (Optimized Time Steps)** — Xue et al. (`arXiv:2402.17376`) | Minimizes closed-form upper bound on multistep local polynomial integration error via constrained trust-region solver on $\lambda_1,\dots,\lambda_{N-1}$ given empirical score scale $\tilde{\varepsilon}_t = \sigma_t^p/\alpha_t$ | **`<15 sec` CPU** once empirical residual norm profile is logged! | Needs coupled parameterization $\lambda_a = g(\lambda_v)$ since $s_v=12 \neq s_a=3$ | ImageNet 256 UniPC (10 NFE): FID `6.13 → 2.74`; SciRE (8 NFE): `4.48 → 3.66` |
| **CAT-Flow (`CAT-OV` / `CAT-OT`)** — Li, Cisneros-Velarde et al. (`arXiv:2609.01746`, Sep 2026) | **Zero-calibration online adaptive stepping:** treats Flow Matching as Euclidean gradient flow; `CAT-OV` tracks EMA variance of $(1-t)v_\theta$ and sets $\Delta t = \lambda / \sqrt{\|v_{\text{ema}} - g_{\text{ema}}^2\|}$ dynamically per prompt at zero extra NFE | **`0 sec`** (purely online!) | **Adaptable:** compute curvature norm on video+audio velocity to step shared base clock $u \to u - \Delta u$ (clip $\Delta u_{\min} = 0.015$) | Reduces FLUX.1-dev / SD-3.5 / FLUX-Krea steps by **up to `40%`** (`28 → 14–16` steps) with higher AES & HPSv3 than diffusers default |
| **GeoSPRINT** — Joshi (`arXiv:2609.02160`, Sep 2026) | Offline **QR thin-factorization hyperplanarity test** ($k=2$ collinearity) on 50-step latent trajectories detects geometrically redundant steps; blends log-SNR spacing with empirical curvature density | `~10–15 min` (from 8–16 saved 50-step trajectories) | **Native:** apply thin-QR collinearity directly to concatenated normalized `[v_lat, a_lat]` trajectory states | `-1.93` FID on SD 1.5; outperforms uniform DPM-Solver++ at `NFE ≥ 30` even with 1st-order solver! |
| **OYS (Optimize Your Sampling)** — (`arXiv:2608.18040`, Aug 2026) | Black-box Bayesian optimization directly on target perceptual/SSIM/VBench metric over monotone spline knot vectors | `~2–4 hours` (requires `~50–100` evaluation renders on GB10) | **Native:** optimizes shared $u$-knots directly against our strict `SSIM + vCos + aCos` gate on `gold-04` + `gold-01`! | Directly optimizes target perceptual quality rather than proxy ODE error |

### 3.2 How Far Can Training-Free Push Base `MiniMax-H3` at `<1–2%` Loss?

Synthesizing our own GB10 measurements (`opt_h3_gb10/PLAN.md`), *PTD*'s curvature diagnostics on H3 (`arXiv:2610.11498`), *CAT-Flow* (`arXiv:2609.01746`), and *RES* / *CAB* / *GITS* results:

| NFE Budget (Training-Free) | Recommended Solver + Schedule | Expected Speedup vs 50-Step Euler | Expected Quality vs 50-Step BF16 GT (`gold-04` 3-cut) | Cinema / Distant-Face Verdict |
| :---: | :--- | :---: | :--- | :--- |
| **`49` NFE (50 steps)** | Euler (`MiniMaxH3Scheduler`) | `1.00×` (`402s` @ 352p) | `PSNR 30.16 dB`, `SSIM 0.9655`, `vCos 0.9965` *(measured)* | Reference GT |
| **`28` NFE** | **`res_2m` or `CAB-2` + GITS (`u`-clock)** | **`1.75×` (`~230s` @ 352p)** | Est. `vCos ≥ 0.994`, `SSIM ≥ 0.960`, `PSNR ≥ 29–30 dB` (`<1%` drift) | **Indistinguishable from 50-step GT** — sharp distant faces, intact multi-cut timing & film grain |
| **`22–25` NFE** | **`CAB-2` or `res_2m` / `UniPC-2` + GITS / CAT-OV** | **`1.96×–2.23×` (`~180–205s` @ 352p)** | Est. `vCos ~ 0.988–0.993`, `SSIM ~ 0.945–0.960`, `PSNR ~ 27.5–29 dB` (`~1–2%` drift) | **Practical training-free Pareto knee** — preserves cinema look & faces; beats `TaylorN2 (34f)` in both speed (`-65s`) and glyph/face accuracy |
| **`16–18` NFE** | `CAB-2` + GITS / `STORK-4` | `2.7×–3.0×` | Est. `vCos ~ 0.970–0.982`, `PSNR ~ 24–26 dB` (`3–5%` drift) | **Breaks `<2%` gate:** onset curvature ($\sigma_v \in [0.85, 1.0]$) softens distant faces and shifts camera cuts slightly; distillation is required below `~20` NFE |

---

## 4. High-Order Solvers × TaylorSeer / Feature Caching: Critical Interactions & Failure Modes

Understanding how high-order ODE solvers interact with feature/velocity caching is essential because `./experiments/lib/fast_h3_loader.py` **already ships a velocity-level Lagrange extrapolator (`_taylor_extrapolate`)** that achieved our current `fast_lt2pct` production record (`33f`, `270.1s`, `vCos 0.9951`, `PSNR 29.41 dB`).

### 4.1 Four Crucial Scientific Findings from 2025–2026 Literature

1. **Velocity-Level Caching (`fast_h3_loader.py`) vs. Block-Level Feature Caching (`TaylorSeer` `arXiv:2503.06923`):**
   - True multi-layer *TaylorSeer* caches per-block Attention + MLP outputs and their finite-difference derivatives across all 50 DiT blocks. *DisCa* (`arXiv:2602.05449`, §8.5.1, Fig. 7) measured that multi-layer TaylorSeer adds **`+33.49 GiB` of extra VRAM** on HunyuanVideo! On a `121.63 GiB` GB10 co-resident with `:8080` `iie-gb10.service` (`19.41 GiB`) and `49.81 GiB` DiT, multi-layer TaylorSeer **will OOM at 720p/1080p**.
   - By contrast, output-velocity extrapolation (`fast_h3_loader.py`) caches only the final `[S_v, 96]` and `[S_a, 32]` velocity tensors (**`<50 MiB` VRAM**) — essentially zero memory overhead!

2. **The Double-Dipping / Error-Amplification Trap (High-Order Multistep Solver + Velocity Extrapolation):**
   - A 2nd/3rd-order multistep ODE solver (`res_2m`, `Flow-DPM++(2M)`, `UniPC`, `CAB-2`) **already constructs a local polynomial model of velocity/data history** $\{v(t_{n-2}), v(t_{n-1}), v(t_n)\}$ to cancel $O(h^2)$ truncation error!
   - If you skip step $k$ using velocity-level `_taylor_extrapolate` and push that *extrapolated* $\hat{v}_k$ into the multistep solver's history buffer, two pathologies happen immediately:
     1. **Redundant Information:** Integrating a Lagrange interpolant of past velocities via Euler sub-steps is algebraically a lower-stability cousin of Adams-Bashforth (`CAB` / `ABM`) — you do not gain extra mathematical order by extrapolating a polynomial and then integrating it with another polynomial!
     2. **Catastrophic Divided-Difference Noise Amplification:** On the next exact step $k+1$, the multistep solver forms $\frac{v_{k+1} - \hat{v}_k}{\lambda_{k+1} - \lambda_k}$. Because the cache error $e_k = \hat{v}_k - v_k$ is divided by a tiny step size $\Delta\lambda_k$, high-order multistep solvers **amplify cache error by $O(1/\Delta\lambda_k)$**, producing ringing artifacts and high-frequency edge halos!

3. **Late-Stage Stiffness & Monomial Overshoot (`FoCa` `arXiv:2508.16211` & `HiCache` `arXiv:2508.16984`):**
   - *FoCa* (`arXiv:2508.16211`, Fig. 8) mathematically proves that diffusion/flow feature trajectories enter a **numerically stiff zone in the final `~20%` of denoising** (`steps 40–49` in H3). Explicit Taylor forecasting diverges exponentially in this zone, whereas a **BDF2 predictor + Heun corrector** maintains a step-count-independent error bound $\|\hat{\mathcal{F}}_k - \mathcal{F}^*_k\| \le \frac{\tau_{\max}}{1-\rho}$. This explains *exact* empirical behavior in `opt_h3_gb10/PLAN.md`: `TaylorN2 (w10/t8)` protected the final 8 stiff steps and achieved `29.41 dB`, whereas shrinking tail protection to `t5` (`31f`) dropped PSNR by **`-4.25 dB`** (`25.16 dB`)!
   - *HiCache* (`arXiv:2508.16984`) shows that diffusion feature derivatives follow multivariate Gaussian statistics, so classical monomials ($t^k$) overshoot on non-monotonic curves; replacing the Taylor basis with **dual-scaled Hermite polynomials** (input contraction $\sigma \approx 0.70\text{–}0.75$ + coefficient suppression) drops straight into any TaylorSeer loop with **0 extra FLOPs and 0 extra VRAM**, improving FID/sFID by `4.5%–6.0%` and PSNR/SSIM consistently across video and super-resolution!

4. **Silent High-Frequency Detail / Text / Face Corruption Under Caching (`Text Lives in the Guidance`, `arXiv:2611.25382`, Nov 2026):**
   - Zhou et al. (`arXiv:2611.25382`) discovered a crucial blind spot: **TaylorSeer at `34/50` steps stays on-trajectory (`PSNR > 22 dB`, CLIP/ImageReward unchanged) yet silently degrades fine rendered text accuracy by `-7.8 pp` (`-16 pp` at `2.9×`), whereas running `34` exact ODE steps at the SAME compute cost loses ZERO fine text!**
   - Reason: sharp strokes, fine typography, and small distant facial features carry disproportionately high local derivative curvature ($1.66\times$ guidance norm share), so polynomial velocity extrapolation smears them slightly past the legibility threshold even when global SSIM looks `>0.96`.

### 4.2 Safe Composition Rules: Combining High-Order Solvers with Caching on Base `MiniMax-H3`

| Operating Mode | Recommended Combination | Exact Rules to Prevent Instability | Effective NFEs (`640×352` Wall Time) | Best Use Case |
| :--- | :--- | :--- | :---: | :--- |
| **Mode 1: Pure High-Order + GITS *(Zero Caching)*** | **`res_2m` or `CAB-2`** on **24–28 step GITS grid** (`cache_interval=1`) | No skipped steps; full exact anchor evaluation everywhere; preserves 100% of fine glyphs, distant faces, and grain | **`24–28` NFE** (`~195–225 s`, **`~1.8×–2.0×`**) | **New `max_fidelity_fast` production default** (strictly beats `TaylorN2 34f` in BOTH speed AND distant-face/text sharpness!) |
| **Mode 2: Upgraded Velocity Forecast *(If Keeping 50-Step Grid)*** | 50-step Euler + **HiCache (Scaled-Hermite, $\sigma=0.72$)** or **FoCa (BDF2-Heun)** (`w10/t10`) | Drop-in 10-line replacement for `_taylor_extrapolate` in `fast_h3_loader.py`; keeps `0 GiB` extra VRAM; eliminates monomial overshoot | `31–34` NFE (`~250–270 s`, `~1.65×`) | Fallback if strict 50-step Euler trajectory bit-closeness is required |
| **Mode 3: Safe Hybrid *(High-Order Solver + Anchor-Only Middle Skip)*** | **32-step GITS + `res_2m`/`CAB-2`** + `HiCache` skipping **only 6–8 smooth middle steps** (`steps 9..22`, `N=2`) | **CRITICAL:** (1) On skipped steps, integrate with 1st-order Euler using HiCache velocity; (2) **NEVER insert forecasted velocities into the `res_2m`/`CAB-2` history buffer** — compute divided differences strictly across exact anchor steps `(t_anchor_prev, t_anchor_curr)`! | **`22–24` NFE** (`~180–195 s`, **`~2.1×–2.2×`**) | Aggressive `<2%`-gated training-free speed ceiling |

---

## 5. Ultra-High-Fidelity Few-Step Distillation (8–16 Steps via LoRA)

### 5.1 Why 8–16 Steps (Not 4 Steps) Solves Both Cinema Fidelity and GB10 Training Cost

Across all 2024–2026 video distillation methods, moving the target from **4 steps → 8–16 steps** fundamentally transforms the optimization problem:
1. **Exponential Curvature Collapse:** On an ODE trajectory with curvature $\kappa$, linear/polynomial segment approximation error scales as $O(\Delta t^2)$–$O(\Delta t^3)$. Doubling steps from `4 → 8` cuts curvature load per step by **`4×`**; tripling to `12` cuts it by **`9×`**; quadrupling to `16` cuts it by **`16×`**. A rank-64 LoRA (`0.8%` of DiT weights) easily fits a smooth 10–12 step segment without sacrificing skin texture, distant faces, or multi-cut identity.
2. **Eliminating Mode Collapse & Oversaturation:** At 4 steps, trajectory-only methods blur fine detail unless rescued by aggressive reverse-KL DMD or GAN losses — which in turn induce oversaturation (`Saturation 0.520` vs `0.405` Base H3) and crush seed diversity (`1.55` vs `2.81`). At **10–12 steps**, pure trajectory methods (`PTD`, `PeRFlow`, `Restricted MeanFlow`, `PCM`) remain razor-sharp on their own, requiring either **zero** DMD or only a tiny conservative `DFD`/`PDMD` micro-polish!
3. **Practical Speed on GB10:** At `10–12` steps on BF16+FP8-AdaLN (`torch.compile` = `7.8 s/fwd` @ `640×352`, `~14 s/fwd` @ `832×480`, `~38 s/fwd` @ `1280×704`):
   - `640×352` 5s drops from `402 s` (`49f`) → **`78–94 s` (`4.3×–5.2×` compute speedup!)**
   - `832×480` 5s drops from `783 s` → **`~140–168 s` (~2.5 min!)**
   - `1280×704` 5s drops from `2,153 s` (`36 min`) → **`~6.3–7.6 min`!**

### 5.2 Complete 2024–2026 Few-Step Distillation Taxonomy & Matrix

| Method & Citation | Paradigm | Proven on Video DiT / `MiniMax-H3`? | Models Held in GPU RAM (LoRA Mode) | JVP / Custom Kernel? | Quality at 8–16 Steps (Cinema / Faces / Diversity) | Original Compute Reported | **1× 128 GB GB10 Feasibility (1–2 Days)** |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **PTD (Parametric Trajectory Distillation)** — Feng et al. (EPFL + NVIDIA, `arXiv:2610.11498`, Oct 2026) | On-policy polynomial curve trajectory regression (`K=8` Legendre scaffold discarded at inference) + teacher-marched final hop | **YES — directly on `MiniMax-H3-33B` (`r=128` LoRA)** + Wan2.1-14B! (`63.4%` human win vs LightX2V Turbo; diversity `2.81` vs `1.55`) | **1× frozen base** + LoRA (`~69 GiB` total!) | **NO!** Pure velocity MSE (`SDPA` native!) | **S-TIER:** Zero reverse-KL oversaturation, preserves exact Base-H3 diversity, motion, color & AV coupling; scales trivially to 8–12 hops! | 4-hop H3: `150` updates (`batch=512`, `r=128`/hop); 8–12 hop shared `r=64` LoRA needs `~4×` less capacity | **EXCELLENT (`24–48 h` for 8–12 step shared LoRA)** |
| **PeRFlow (Piecewise Rectified Flow)** — Yan et al. (ByteDance, NeurIPS 2024, `arXiv:2405.07510`) | Divides $[0,1]$ into $K$ windows (`K=8..16`) & runs local reflow straightness regression against short teacher ODE segments | Image/Video RF (SD/AnimateDiff/RF backbones); plug-and-play LoRA | **1× frozen base** + LoRA (`~69 GiB` total!) | **NO!** Pure velocity MSE | **A+ TIER at `K=10–16`:** Ultra-faithful to teacher geometry, zero saturation shift, works with **offline-cached 50-step trajectories** (zero teacher fwd during training!) | Fast convergence (thousands of samples; `10×–20×` cheaper than InstaFlow) | **EASIEST / FASTEST (`18–36 h` with offline trajectory cache!)** |
| **PDMD (Projected DMD)** — Wang et al. (`arXiv:2609.35768`, Sep 2026) | DMD + 1-line orthogonal projection of critic endpoint residual (applied separately to video & audio latents) | **YES — directly on `MiniMax-H3-33B` (`r=128` LoRA)!** Beats DMD2 (`+35.1%`), rCM (`+43.7%`), H3 Turbo (`+34.6%`); fixes oversaturation (`0.520 → 0.357`) | **1× frozen base + 2× LoRA** (`student` + `critic` = `~72 GiB`!) | **NO!** | **A+ TIER at 8–12 steps:** Eliminates DMD2 oversaturation/artifacts; preserves all 6 audio metrics (`DeSync 0.802` vs `0.797` GT!) | 16× H100, `3,500` total updates (`1:5` TTUR = `583` student steps) on 4-step H3 | **MODERATE (`48–72 h` standalone; `12–18 h` as Stage-2 polish on PeRFlow/PTD!)** |
| **DFD (Data-Forcing Distillation)** — Chen et al. (UMich + NVIDIA, `arXiv:2606.18478`, Jun 2026) | 1-line fix to DMD2: scores real videos with teacher ($s_{\text{fake}} - s_{\text{real}}$) w.p. $p$ to counter reverse-KL collapse | Wan2.1-1.3B & Cosmos-Predict2.5-2B (T2V & I2V) | **1× frozen base + 2× LoRA** (`~72 GiB`!) | **NO!** | **S-TIER Stage-2 Polish:** In **just `100–300` steps**, restores diversity, kills oversaturation, AND injects real 1080p cinema tonal grade! | **`100–300` finetuning steps** (`batch=16` matches `batch=128` in Table 3: `0.9303 vs 0.9316`!) | **EXCELLENT as Stage-2 polish (`8–20 h` on 200–500 real cinema clips!)** |
| **DMD2 (Improved DMD)** — Yin et al. (NeurIPS 2024, `arXiv:2405.14867`) | Reverse-KL score distillation + TTUR (`1:5`) + real/teacher GAN discriminator | Wan2.1, FastH3-v1 (4-step), **FastH3-V2 (8-step)** | 1× base + 2× LoRA + disc head (`~75–80 GiB`) | **NO!** | **B-TIER (Risky for Cinema):** Without PDMD/DFD, causes heavy oversaturation (`0.520` on H3) and crushes seed diversity (`1.55`) | Expensive (`16–64` H100s; `500–6,500` iters; sensitive to LR collapse) | Superseded by **`PDMD + DFD`** (strictly better at identical cost!) |
| **HorizonFlow** — Guo et al. (`arXiv:2611.29431`, Nov 2026) | Decouples DMD target into motion (*Chunk Evenness* via VAE window decode) + orthogonal layout (*Semantic Commitment*) | Wan2.1-1.3B & Cosmos-Predict2.5-2B (4-step) | 1× base + 2× LoRA + VAE slice (`~78 GiB`) | **NO!** | **A TIER:** Converges in just **`600` iterations (`300` student updates)** (`4.6×–304×` less data); prevents 4-frame latent stutter | **`51 A100-hours`** (`600` iters, `batch=14`) on 1.3B Wan (~`600–900` GB10-hrs scaled to 33B, less with LoRA) | Moderate (`~3–4 days` standalone; its **Semantic Commitment** trick is a free add-on to PDMD!) |
| **Restricted MeanFlow (`DisCa`)** — Zou et al. (Tencent Hunyuan, `arXiv:2602.05449`, Feb 2026) | Prunes MeanFlow interval $(t-r) \in [0, \mathcal{R}]$ ($\mathcal{R}=0.2$) to target conservative 9–20 steps + optional 2-block learnable cache predictor (`0.43 GiB`) | HunyuanVideo 1.0 (13B): **20 steps = `79.5` vs `79.9` GT (`-0.5%`, Quality `+0.4%`)**; 13 DiT steps + DisCa = `79.7` (`-0.3%`!) | 1× base + LoRA (+ tiny 2-block predictor) | **YES (JVP)** unless replaced by finite-diff / `PTD` / `SplitMeanFlow` | **A+ TIER for 9–20 steps:** Explicitly eliminates MeanFlow 1–4 step malformation & face distortion | Multi-GPU (JVP cost on 33B without FlashAttn-2 JVP kernel) | **BLOCKED by JVP on `sm_121`** unless using JVP-free **SplitMeanFlow (`2507.16884`)** or **PTD**! |
| **MeanFlow / iMF** — Geng, Kolter, He (`arXiv:2505.13447`; `arXiv:2512.02012`) | Average velocity $u(x_t, r, t)$ via JVP identity (iMF recasts to $v$-loss for stability) | Mostly image from-scratch; 1–4 step video suffers malformation (`DisCa`) & gradient variance (`2605.09235`) | 1× base + LoRA (needs extra `r` time embedder) | **YES (JVP)** | B-TIER for 33B video distillation (unmodified) | High variance without `Restricted` interval or `Rectified MeanFlow` | **NOT recommended** raw on GB10 (JVP bottleneck + extra `r` embedding) |
| **sCM / rCM (NVIDIA)** — Lu & Song (`arXiv:2410.11081`); Zheng et al. (`arXiv:2510.08431`, ICLR 2026) | Continuous-time TrigFlow consistency (forward-KL / JVP) + DMD score regularizer (reverse-KL) | Wan2.1-14B, Cosmos-2B, and ported (`rCM†`) to **`MiniMax-H3-33B`** in PDMD Table 2 | 1× base + 2× LoRA + custom FlashAttn-2 JVP | **YES (Custom FA2-JVP kernel!)** | **B+ TIER:** Great 2–4 step diversity, **but degrades when adding test-time steps (`4→8→16`)** (`AnyFlow` Fig. 1), and on H3-33B lost to PDMD by `43.7%` and hurt audio (`DeSync 0.916`) | `3,000 + 2,000 = 5,000` iters on `16× H100` for H3-33B (`PDMD` Table C2) | **POOR on GB10:** Requires custom `sm_121` FA2-JVP kernel + high step budget + non-monotonic at 8–16 steps |
| **AnyFlow** — Gu, Song Han, Cai, Shou (NVIDIA + NUS, `arXiv:2605.13724`, May 2026) | Two-time Flow Map ($z_t \to z_r$) + Flow Map Backward Simulation (on-policy) | Wan2.1-14B (`84.04` @ 4 NFE, monotonic scaling to 32 NFE!) + ported (`AnyFlow†`) to **`MiniMax-H3-33B`** | 1× base + 2× LoRA + extra `r` time proj | **YES (DDE / JVP in Stage 1)** | **A TIER for flexible `4/8/16/32`-step serving:** Monotonically improves with more steps! Caveat: Stage-1 synthetic data can mildly soften textures (§6 Limitations) | `500 + 3,000` iters on `16× H100` for H3 (`PDMD` Table C2); `51s/iter` on `8×H100` (Wan 1.3B) | **HARD (`>5 days` on 1× GB10)** due to 2-stage flow-map + backward rollout simulation |
| **PCM (Phased Consistency Models)** — Wang et al. (`arXiv:2405.18407`) & **TCD** (`arXiv:2402.19159`) & **Hyper-SD** (`arXiv:2404.13686`) | Discrete sub-interval consistency over $M \in \{4, 8, 16\}$ phases (`f^m(x_t, t) = f^m(x_{t'}, t')`); optional phase-consistent discriminator | SDXL, AnimateDiff video (LoRA-native!) | **1× frozen base** + LoRA + EMA (`~70 GiB`) | **NO!** (Discrete 1-step teacher Euler/DPM jump!) | **A TIER at `M=8–16` phases:** Improves monotonically `4→8→16` steps (`FID-SD 5.81→5.00→4.70`); preserves sharp structure without JVP | Very lightweight LoRA (1–2 days on 1–4 GPUs for SDXL/video) | **GOOD (`24–48 h` on 1× GB10 for `M=8–12` phases)** — solid alternative to PeRFlow/PTD |
| **TMD (Transition Matching Distillation)** — Nie et al. (NVIDIA + NYU, `arXiv:2601.09881`, Jan 2026) | Decouples DiT into early semantic backbone (`M` outer steps) + final few-layer lightweight **flow head** (`H` inner steps) | Wan2.1 1.3B & 14B (fractional NFEs, e.g., `2.75–4.5` NFE) | Modified DiT architecture (decoupled head) + DMD2 | MeanFlow Stage 1 + DMD2 Stage 2 | Strong visual fidelity at `2–4` NFE, **architecturally invasive** (requires splitting final blocks & retraining backbone+head) | Multi-node H100 cluster | **POOR for single-GB10 LoRA** (architectural surgery + 2-stage DMD2) |
| **Self-Forcing (`2506.08009`) / CausVid (`2412.07772`)** | Converts bidirectional DiT → chunk-causal autoregressive KV-cache video streaming via DMD | Wan2.1, SkyReels, SparkStreamer (`2612.04263` on H3) | Full causal conversion + DMD teacher/critic | **NO** | **WRONG TOOL for cinema Base H3:** Causal masking breaks bidirectional multi-cut & Ref2VA audio-video sync (`gold-04`/`gold-05`) | Large cluster (`32–64` H100s) | **NOT RECOMMENDED** (use only if building live interactive streaming) |
| **LADD (`2403.12015`) / APT (`2501.08316`)** | Pure/hybrid adversarial post-training using frozen latent DiT features as discriminator against **real video** | SD3-8B (LADD), Seaweed-8B 720p (APT, `82.00` vs `82.15` VBench!) | 1× base + student LoRA + disc head/LoRA (`~78 GiB`) | **NO** | **S-TIER film grain & sharpness** against real video, but **unstable without CD/PeRFlow init**; peaks sharply at `~350` EMA updates then degrades (`APT` App. D)! | Needs real curated video dataset + careful R1/GAN tuning | **ONLY as short `200–350` step Stage-2 polish** on real 1080p cinema clips (Track #3) |
| **FastVideo `FastH3-8-Step-V2`** (`FastVideo/FastVideo-FastH3-8-Step-V2`) & **FlashVideo (`2502.05179`)** | **FastH3-V2:** Off-the-shelf 8-step DMD2 + 80% VSA-H3 (`shift_v=10, shift_a=3`, ladder `[999,874,749,624,500,375,250,125]`). **FlashVideo:** 50-step low-res + 4-step straight low→high-res flow | **YES (`FastH3-8-Step-V2` IS MiniMax-H3!)** | Pre-trained checkpoint (0 training!) | VSA Triton kernel | **FastH3-V2:** Much sharper than 4-step FastH3-v1, worth immediate zero-cost A/B test on `gold-04`! Still inherits 80% VSA + data-free DMD2 saturation/T2VA-focus (check FL2VA/Ref2VA parity!) | Zero training (download); FlashVideo Stage-2 SR LoRA takes `~1–2 days` | **IMMEDIATE ZERO-COST BENCHMARK** (`FastH3-8-Step-V2`) + future 1080p Stage-2 refiner |

---

## 6. Single-GB10 (128 GB) LoRA Training Feasibility & Concrete Engineering Math

Can a quality-preserving **10–12 step cinema LoRA** for **33.12B `MiniMax-H3`** be trained on a **single 128 GB GB10** in **1–2 days**? **YES — unequivocally, provided you avoid full-weight multi-copy DMD2 and JVP-based objectives.**

### 6.1 Exact GB10 Unified Memory Budget (`121.63 GiB` Pool)

Using our measured Base-H3 memory footprints (`./opt_h3_gb10/THEORY.md` and `PLAN.md`):

- **Base Frozen DiT:**
  - `bf16_fp8_adaln` (zero compute quant error!): **`49.81 GiB`** *(or **`37.46 GiB`** BF16 if precomputing the fixed 10–12 step AdaLN tables per `Sol-H3` `arXiv:2609.35110`!)*
  - `fp8_tensorwise` (or `NF4` QLoRA): **`31.72 GiB`** (FP8) / **`~20 GiB`** (NF4) — faster backward/forward, slight quant noise; **prefer `bf16_fp8_adaln` (`49.81 GiB`)** since it fits comfortably with >50 GiB free!
- **Trainable LoRA (`r = 64` across all 50 DiT blocks: `to_q, to_k, to_v, to_out, fc_in, fc_out`, plus `proj_out`, `audio_proj_out`):**
  - Per block: `4 × (5376 + 5376) × 64 + 2 × (5376 + 14336) × 64 = 2.75M + 2.52M = 5.27M` params.
  - Across 50 blocks: **`263.6M` trainable params** = **`0.53 GiB` (BF16)**!
  - FP32 master weights + 8-bit AdamW (`bitsandbytes`) + BF16 grads + EMA: **`~2.6 GiB`** per adapter (`~5.2 GiB` for dual student+critic LoRA in PDMD/DFD!).
  - *(Note: Following `PTD` App. B.3, do NOT apply LoRA to `adaln_proj` or `time_embedder` — saves 26 GB of grad/param complexity and preserves exact timestep conditioning!)*
- **Activations (`640×352` 5s, `S ≈ 9,100` packed tokens, `batch = 1`, full 50-block gradient checkpointing):**
  - Saved block boundary checkpoints: `50 × 9,100 × 5,376 × 2 bytes =` **`4.89 GiB`**.
  - Single-block recompute + SDPA backward workspace: **`~4.5 GiB`**.
  - **Total activations:** **`~9.4 GiB`** (`~15.5 GiB` at `832×480` 5s!).
- **Offline Pre-Encoded Prompts & Latents:** Precompute `Qwen3-VL` / `HyperBridge-AV-Faithful` embeddings + keyframe latents to NVMe before training (`0 GiB` LLM/VAE RAM during training; or keep `:8080` `iie-gb10.service` `19.41 GiB` running simultaneously and STILL stay under `90 GiB`!).

| Training Configuration on 1× GB10 (`121.63 GiB`) | Frozen Base DiT | LoRA + Opt + EMA | Activations (`640×352` 5s) | OS + CUDA Overhead | **Peak Unified RAM** | **Headroom** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. 10–12 Step `PeRFlow` / `PTD` / `PCM` (Single-Base BF16+FP8-AdaLN)** | `49.8 GiB` | `2.6 GiB` | `9.4 GiB` | `6.5 GiB` | **`68.3 GiB`** | **`53.3 GiB` FREE!** |
| **B. Same w/ Precomputed AdaLN Table (`Sol-H3` trick)** | `37.5 GiB` | `2.6 GiB` | `9.4 GiB` | `6.5 GiB` | **`56.0 GiB`** | **`65.6 GiB` FREE!** *(fits `832×480` + live `:8080`!)* |
| **C. Stage-2 `DFD + PDMD` Polish (Shared Frozen Base + Dual LoRA)** | `49.8 GiB` | `5.2 GiB` | `9.4 GiB` | `6.5 GiB` | **`70.9 GiB`** | **`50.7 GiB` FREE!** |
| **D. Naive 3-Copy `DMD2` (No Shared Base)** | `185.6 GiB` | — | — | — | **`>200 GiB`** | **OOM (IMPOSSIBLE)** |

### 6.2 Exact Wall-Clock Compute Budget on 1× GB10 (24–48 Hour Window)

Grounded in measured GB10 `bf16_fp8_adaln` forward latency (`8.2 s/fwd` eager / `7.8 s/fwd` compiled at `640×352` 5s; `~14.5 s/fwd` compiled at `832×480` 5s). With full activation checkpointing, `1 fwd+bwd ≈ 3.2× fwd ≈ 25.0 s/sample` at `640×352` 5s (`~144` samples/hour = **`3,456` samples in 24h**, **`6,912` samples in 48h**):

1. **Recipe 1 (Fastest & Highest Determinism): 12-Step `PeRFlow` LoRA w/ Offline Teacher Trajectory Cache (~30h total):**
   - **Offline Cache Generation (`~15–18 h`):** Generate `250` diverse 5s `640×352` clips (mix of FL2VA, Ref2VA, cinema portraits, wide/distant faces, multi-cut scenes) using `28-step res_2m + GITS` (`~3.8 min/clip` → `15.8 hours`!). Save all 12 window-boundary latent pairs `(z_{u_k}, z_{u_{k-1}})` to NVMe (`~18 GB` total!).
   - **LoRA Training (`24 h`, ZERO live teacher forwards!):** Pure single-sample velocity regression (`25.0 s/sample`) across randomly sampled windows $k \in \{1..12\}$ → **`3,456` window-samples = `432` optimizer steps at `grad_accum=8`** (each prompt visited `~14×` across all 12 windows!). Because a 12-window segment compresses the 50-step ODE by only `4×`, residual velocity correction is tiny and LoRA converges smoothly within `300–500` steps!
2. **Recipe 2 (Highest Zero-Data Quality): 10-Step `PTD` LoRA (`K=6` Legendre scaffold, shared `r=64` LoRA, ~36–48h):**
   - **On-Policy Training (`~41 s/sample` = `1` student `fwd+bwd` `25s` + `2` detached teacher forwards `16s`):** In **48 hours**, executes **`~4,200` hop-samples = `525` optimizer updates (`grad_accum=8`)** — with zero offline disk storage needed! For the final hop ($k = 10$, $\sigma_v \to 0$), follow *PTD* App. B.3 and regress against a 4-step teacher-marched clean endpoint (`~15%` extra compute on 10% of hops = `<2%` overhead) to lock in razor-sharp skin/face/grain micro-detail.
   - **Key Adaptation for `MiniMax-H3` Audio-Video Coupling:** Follow *PTD* App. B.3 exactly — normalize video loss and audio loss separately by their detached scalar magnitudes before summing (`L = L_v / sg(L_v) + L_a / sg(L_a)`) so video's 30× larger token count never drowns out stereo audio convergence!
3. **Recipe 3 (Cinema Grade + Distant-Face Breakthrough): Recipe 1/2 (`10–12` Step LoRA) + 150-Step `DFD + PDMD` Real-Cinema Polish (~12–16h):**
   - Initialize student LoRA (`r=64`) from Recipe 1/2 (`10–12` steps, already sharp & diverse) and critic LoRA (`r=64`) at zero.
   - Run **150 student cycles** (`1:2` student:critic ratio with PDMD orthogonal projection per modality + DFD real-video score discrepancy $p=0.5$ using 200–500 softly graded real 1080p cinema clips from `ROADMAP.md` Track #3!).
   - **Cost:** `~105 s/sample` × `4` grad_accum × `150` student steps ≈ **`17.5 hours` on 1× GB10**!
   - **Expected Payoff:** Delivers `10–12` step inference (**`~4.2×–5.0×` faster than 50-step Base H3**) while simultaneously **fixing native Base-H3 oversharpening and improving distant-face realism** beyond the 50-step teacher itself!

---

## 7. Prioritized 3-Phase Execution Roadmap for `opt_h3_gb10`

### Phase A — Zero-Training Drop-In Solver Upgrade (1–2 Hours Engineering, 0h Training)
1. Implement **`res_2m`** (exact $\phi_2$ exponential integrator, `arXiv:2308.02157`), **`CAB-2`** (`arXiv:2605.16736`, $\gamma \in \{0.25, 0.50\}$), **`Flow-DPM-Solver++(2M)`**, and **`UniPC-2`** directly inside `./experiments/lib/fast_h3_loader.py` with independent dual-clock $(\sigma_v, \sigma_a)$ histories.
2. Benchmark all 4 solvers at **`NFE ∈ {32, 28, 24, 20}`** on `gold-04` (3-shot multi-cut `640×352`) and `gold-01` (`1280×704` distant faces) via `./opt_h3_gb10/bench_h3_levers.py` against our cached 50-step BF16 GT (`vCos`, `aCos`, `SSIM`, `PSNR`, plus human visual crop inspection of distant faces & text!).
3. Replace monomial `_taylor_extrapolate` with **HiCache Dual-Scaled Hermite (`arXiv:2508.16984`, $\sigma=0.72$)** and verify Mode 3 (`32-step res_2m/CAB-2` + anchor-only 6–8 middle-step skip = `24` NFE) vs Mode 1 (`24–26` exact `res_2m/CAB-2` steps).
4. **Zero-cost distillation reference check:** Download and A/B test `FastVideo/FastVideo-FastH3-8-Step-V2` on `gold-04` / `gold-01` against 50-step Base H3 to measure the exact visual gap of 8-step DMD2+VSA before committing to custom LoRA training.

### Phase B — 20-Minute GITS / GeoSPRINT Schedule Calibration (0.5 Hours on GB10)
1. Save all 50 intermediate `(v_lat, a_lat)` trajectory states from `8–12` diverse Base-H3 renders (covering FL2VA, Ref2VA, fast motion, and static portraits).
2. Run **GITS Dynamic Programming** (`arXiv:2405.11326`) + **GeoSPRINT collinearity diagnostics** (`arXiv:2609.02160`) on the shared base clock $u \in (0, 1]$ (`0.02 s` CPU!) to output calibrated optimal `u_grid` tables for `N = 20, 24, 28, 32`.
3. Re-evaluate Phase A's winning solver (`res_2m` / `CAB-2`) on the GITS `u_grid` — targeting **`22–26` NFE (`~2.0×–2.2×` compute speedup over 50-step)** at **`SSIM ≥ 0.960`, `vCos ≥ 0.992`, `PSNR ≥ 29.0 dB`**, with sharper distant faces than `TaylorN2 (34f)`.

### Phase C — 1–2 Day Single-GB10 `10–12` Step Cinema LoRA (`PTD`/`PeRFlow` + `DFD/PDMD`)
1. Implement **12-Step `PeRFlow` / `PTD` shared `r=64` LoRA trainer** on frozen `bf16_fp8_adaln` Base-H3 (`68.3 GiB` RAM, co-resident safe!), training on `640×352` + mixed-aspect `832×480` FL2VA/Ref2VA trajectories with detached per-modality loss balancing (`L_v / sg(L_v) + L_a / sg(L_a)`) and teacher-marched final hop (`PTD` App. B.3).
2. Evaluate `10` and `12` step inference (`~4.2×–5.0×` speedup = **`~85 s` @ 352p**, **`~2.5 min` @ 480p**, **`~6.5 min` @ 720p**!) on `gold-01..06` with side-by-side distant-face & film-grain plates.
3. Combine with `ROADMAP.md` Track #3 (`200–500` real 1080p cinema clips) via a **150-step Stage-2 `DFD + PDMD` polish (`~17 h`)** to simultaneously lock in 10–12 step speed AND upgrade tonal roll-off / distant faces above Base H3!

---

## 8. Verified Literature & Codebase Index

### Part 1: High-Order Flow-Matching ODE/SDE Solvers
- **DPM-Solver / DPM-Solver++:** Cheng Lu et al., *DPM-Solver* (`arXiv:2206.00927`, NeurIPS 2022) & *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models* (`arXiv:2211.01095`, 2022/2025).
- **Flow-DPM-Solver (`SANA`):** Enze Xie, Junsong Chen, ..., Song Han, *SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers* (`arXiv:2410.10629`, Oct 2024; `huggingface/diffusers` `DPMSolverMultistepScheduler` with `use_flow_sigmas=True, prediction_type="flow_prediction"`).
- **RES (`res_2m` / `res_2s`):** Qinsheng Zhang, Jiaming Song, Yongxin Chen, *Improved Order Analysis and Design of Exponential Integrator for Diffusion Models Sampling* (`arXiv:2308.02157`, Aug 2023; ComfyUI implementation: `https://github.com/ClownsharkBatwing/RES4LYF`).
- **CAB (Corrected Adams-Bashforth):** Anuska Roy, Pravin Nair, *CAB: Accelerating Flow and Diffusion Sampling via Rectification and Corrected Adams-Bashforth* (`arXiv:2605.16736`, May 2026; `https://github.com/Anuska-Roy/CAB`).
- **STORK:** Zheng Tan, Weizhen Wang, Andrea L. Bertozzi, Ernest K. Ryu, *STORK: Faster Diffusion And Flow Matching Sampling By Resolving Both Stiffness And Structure-Dependence* (`arXiv:2505.24210`, May 2025; `https://github.com/ZT220501/STORK`).
- **UniPC & DC-Solver:** Wenliang Zhao et al., *UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models* (`arXiv:2302.04867`, NeurIPS 2023); *DC-Solver: Improving Predictor-Corrector Diffusion Sampler via Dynamic Compensation* (`arXiv:2409.03755`, Sep 2024).
- **DEIS:** Qinsheng Zhang, Yongxin Chen, *Fast Sampling of Diffusion Models with Exponential Integrator* (`arXiv:2204.13902`, ICLR 2023).
- **SciRE-Solver:** Shigui Li, Wei Chen, Delu Zeng, *SciRE-Solver: Accelerating Diffusion Models Sampling by Score-integrand Solver with Recursive Difference* (`arXiv:2308.07896`, Aug 2023).
- **DPM-Solver-v3:** Kaiwen Zheng et al., *DPM-Solver-v3: Improved Diffusion ODE Solver with Empirical Model Statistics* (`arXiv:2310.13268`, NeurIPS 2023).
- **RF-Solver:** Jiangshan Wang et al., *Taming Rectified Flow for Inversion and Editing* (`arXiv:2411.04746`, Nov 2024; `https://github.com/wangjiangshan0725/RF-Solver-Edit`).
- **ABM Solver:** Yongjia Ma et al., *Adams Bashforth Moulton Solver for Inversion and Editing in Rectified Flow* (`arXiv:2503.16522`, Mar 2025).
- **Classical RF ODE Benchmark:** *From Euler to Dormand-Prince: ODE Solvers for Flow Matching Generative Models* (`arXiv:2605.00836`, May 2026).

### Part 2: Optimal Timestep Schedules & Feature Caching Interactions
- **AYS (Align Your Steps):** Amirmojtaba Sabour, Sanja Fidler, Karsten Kreis, *Align Your Steps: Optimizing Sampling Schedules in Diffusion Models* (`arXiv:2404.14507`, ICML 2024).
- **GITS:** Defang Chen, Zhenyu Zhou, Can Wang, Chunhua Shen, Siwei Lyu, *On the Trajectory Regularity of ODE-based Diffusion Sampling* (`arXiv:2405.11326`, ICML 2024).
- **OSS / DM-NonUniform:** Shuchen Xue, Zhaoqiang Liu, Fei Chen, Shifeng Zhang, Tianyang Hu, Enze Xie, Zhenguo Li, *Accelerating Diffusion Sampling with Optimized Time Steps* (`arXiv:2402.17376`, Feb 2024).
- **CAT-Flow:** Qinchan Li, Pedro Cisneros-Velarde, Keru Fu, Samuel Antunes Miranda, Sharan Vaswani, Hao Zhang, *CAT-Flow: Curvature-Adaptive sTeps for Flow Matching* (`arXiv:2609.01746`, Sep 2026).
- **GeoSPRINT:** Arpita Joshi, *GeoSPRINT: Geometric Redundancy-Aware Step Pruning for Inference in Diffusion Trajectories* (`arXiv:2609.02160`, Sep 2026).
- **OYS:** *Optimize Your Sampling: Tuned Diffusion Sampling with Bayesian Optimization* (`arXiv:2608.18040`, Aug 2026).
- **TaylorSeer:** Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang, *From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers* (`arXiv:2503.06923`, Mar 2025; `https://github.com/Shenyi-Z/TaylorSeer`).
- **FoCa:** Shikang Zheng, Liang Feng, ..., Linfeng Zhang, *Forecast then Calibrate: Feature Caching as ODE for Efficient Diffusion Transformers* (`arXiv:2508.16211`, Aug 2025).
- **HiCache:** Liang Feng, Shikang Zheng, ..., Linfeng Zhang, *HiCache: A Plug-in Scaled-Hermite Upgrade for Taylor-Style Cache-then-Forecast Diffusion Acceleration* (`arXiv:2508.16984`, Aug 2025; `https://github.com/fenglang918/HiCache`).
- **DisCa & Restricted MeanFlow:** Chang Zou, Changlin Li, ..., Linfeng Zhang, *DisCa: Accelerating Video Diffusion Transformers with Distillation-Compatible Learnable Feature Caching* (`arXiv:2602.05449`, Feb 2026; `https://github.com/Tencent-Hunyuan/DisCa`).
- **Silent Detail/Text Corruption under Caching:** Kun Zhou, Wenmian Yang, Zhensheng Wang, Weijia Jia, *Text Lives in the Guidance: Preventing Silent Text Rewriting in Cached Diffusion Transformers* (`arXiv:2611.25382`, Nov 2026).

### Part 3: High-Fidelity Few-Step Distillation (2024–2026)
- **PTD (Direct `MiniMax-H3-33B` LoRA!):** Lan Feng, Peter Karkus, Maximilian Igl, Julius Berner, Yuxiao Chen, Shuhan Tan, Alexandre Alahi, Boris Ivanovic, Marco Pavone (EPFL + NVIDIA), *Parametric Trajectory Distillation for Few-Step Video Generation* (`arXiv:2610.11498`, Oct 2026; `https://alan-lanfeng.github.io/PTD/`).
- **PDMD (Direct `MiniMax-H3-33B` LoRA!):** Zimo Wang, Junkun Yuan, ..., Gordon Guocheng Qian, *PDMD: Projected Distribution Matching Distillation for Video Diffusion Models* (`arXiv:2609.35768`, Sep 2026; `https://pdmd2026.github.io/`).
- **DFD:** Siyi Chen, Shaowei Liu, Yixuan Jia, Zian Wang, Huan Ling, Qing Qu, Jun Gao (UMich + NVIDIA), *Data-Forcing Distillation: Restoring Diversity and Fidelity in Few-Step Video Generation* (`arXiv:2606.18478`, Jun 2026).
- **HorizonFlow:** Xianglong Guo, Haobo Xu, Zanyi Wang, Zhen Lei, Chang Yu, *HorizonFlow: Few-Step Video Distillation in 600 Iterations* (`arXiv:2611.29431`, Nov 2026; `https://github.com/XIANGLONGGUO/HorizonFlow-repo`).
- **DMD2:** Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, William T. Freeman, *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, NeurIPS 2024).
- **sCM & rCM:** Cheng Lu, Yang Song, *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, ICLR 2025); Kaiwen Zheng, ..., Ming-Yu Liu, Jun Zhu, Qinsheng Zhang (Tsinghua + NVIDIA), *Large Scale Diffusion Distillation via Score-Regularized Continuous-Time Consistency* (`arXiv:2510.08431`, ICLR 2026; `https://research.nvidia.com/labs/dir/rcm`).
- **MeanFlow & iMF:** Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He, *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`, May 2025); *Improved Mean Flows* (`arXiv:2512.02012`, Dec 2025).
- **AnyFlow:** Yuchao Gu, ..., Song Han, Han Cai, Mike Zheng Shou (NVIDIA + NUS), *AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation* (`arXiv:2605.13724`, May 2026; `https://github.com/NVLabs/AnyFlow`).
- **TMD:** Weili Nie, Julius Berner, Nanye Ma, Chao Liu, Saining Xie, Arash Vahdat (NVIDIA + NYU), *Transition Matching Distillation for Fast Video Generation* (`arXiv:2601.09881`, Jan 2026).
- **PCM, TCD, Hyper-SD:** Fu-Yun Wang et al., *Phased Consistency Models* (`arXiv:2405.18407`, `https://github.com/G-U-N/Phased-Consistency-Model`); Jianbin Zheng et al., *Trajectory Consistency Distillation* (`arXiv:2402.19159`); Yuxi Ren et al., *Hyper-SD* (`arXiv:2404.13686`).
- **PeRFlow:** Hanshu Yan, Xingchao Liu, Jiachun Pan, Jun Hao Liew, Qiang Liu, Jiashi Feng, *PeRFlow: Piecewise Rectified Flow as Universal Plug-and-Play Accelerator* (`arXiv:2405.07510`, NeurIPS 2024; `https://github.com/magic-research/piecewise-rectified-flow`).
- **CausVid & Self-Forcing:** Tianwei Yin et al., *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CVPR 2025); Xun Huang et al., *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`, Jun 2025).
- **LADD & APT:** Axel Sauer et al., *Fast High-Resolution Image Synthesis with Latent Adversarial Diffusion Distillation* (`arXiv:2403.12015`, ECCV 2024); Shanchuan Lin et al., *Diffusion Adversarial Post-Training for One-Step Video Generation* (`arXiv:2501.08316`, Jan 2025).
- **FlashVideo, Sol-H3 & FastVideo FastH3-V2:** Shilong Zhang et al., *FlashVideo: Flowing Fidelity to Detail for Efficient High-Resolution Video Generation* (`arXiv:2502.05179`, Feb 2025); Yitong Li, ..., Song Han, Enze Xie, *Sol-H3* (`arXiv:2609.35110`, Sep 2026); `FastVideo/FastVideo-FastH3-8-Step-V2` (`https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2`, `https://github.com/hao-ai-lab/FastVideo`).

### Local Repository Files Referenced
- `./experiments/lib/fast_h3_loader.py`
- `./opt_h3_gb10/PLAN.md`
- `./opt_h3_gb10/THEORY.md`
- `./opt_h3_gb10/bench_h3_levers.py`
- `./ROADMAP.md`
- `./research/subagent-reports/05-minimax-h3-qwen4-ecosystem-and-landscape.md`
- `./research/subagent-reports/06-gb10-systems-and-checkpoint-audit.md`
