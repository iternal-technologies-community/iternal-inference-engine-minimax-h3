# E7 engineering memo — MiniMax-H3 audio, filmic detail, and GB10 inference

**Decision.** Ship the music ablation through an isolated audio path if bit-identical video is a release requirement. Start the filmic work with late, spatially selective velocity damping and use the AdaLN edit as a separate comparison arm. For CUDA, bring up a real, checkpoint-backed attention path before optimizing GEMM epilogues. E5 supports a **12–15.5 minute warm planning estimate at its synthetic token count**, or **roughly 14–18.5 minutes for the current 90-frame, one-keyframe 1080p packing geometry** under the assumptions below. Neither is a measured end-to-end result.

## 1. E1 → E7 | Permanent music ablation with bit-identical video

E1 arm 4 lowered the quiet floor from **−37.97 to −70.22 dBFS** and reached **0.90546 audio-latent cosine** against the model’s no-music-prompt control. Video-latent cosine against the same-prompt music baseline was **0.91530**. The output-head-only arm reached **−43.95 dBFS**, **0.66415 audio cosine**, and **0.93213 video cosine**. I also decoded and hashed the saved MP4 video streams. Both edited streams differed from the baseline. The strongest arm was 4.71 dB quieter in overall RMS than the dry control, so the quiet-floor gain alone cannot establish dialogue or Foley preservation. [E1 results](./opt_h3_gb10/exp_overnight/exp_e1_audio_abliteration_summary.json:110) · [E1 scoring and reference selection](./opt_h3_gb10/exp_e1_audio_music_abliteration.py:493)

### Bake the output head exactly and reproduce the five block edits in a native residual path

Use column-vector notation, \(D=5376\), and zero-based blocks \(\mathcal L=\{34,38,42,46,49\}\). For each block use its own \(U_\ell\in\mathbb R^{D\times8}\). Use the separately probed \(U_o\) for the input to `audio_proj_out`, after `norm_out`. At \(\alpha=1\),

\[
P_\ell=I-U_\ell U_\ell^\top,\qquad
W_o'=W_o-(W_oU_o)U_o^\top,\qquad W_o\in\mathbb R^{32\times5376}.
\]

Merge the head in FP32, round once to checkpoint dtype, and use the existing bias. The rank-eight factors are \(B_o=-W_oU_o\), \(A_o=U_o^\top\). This reproduces E1’s **head weight edit** with the existing GEMM. [E1 head merge and block hooks](./opt_h3_gb10/exp_e1_audio_music_abliteration.py:460)

For the other five edits, let \(h\) be the residual entering the FFN half of a block, \(f\) the post-SwiGLU activation, and \(D_g=\operatorname{diag}(g_{\mathrm{mlp}}(t,2))\). The E1 hook acts on the **sum** of skip and FFN branch. Its native equivalent on selected audio rows is

\[
\begin{aligned}
y &= h+D_g(W_2 f+b_2),\\
y' &= P_\ell y
   = P_\ell h+(P_\ell D_gW_2)f+P_\ell D_gb_2 .
\end{aligned}
\]

Persist \(U_\ell\) and execute the rank-eight correction in the block’s final residual kernel, after the gated add. This is hook-free and avoids a dense \(D\times D\) projector. Match E1’s BF16 casts and operation order when checking against its hook oracle. Editing only `fc_out` misses \(P_\ell h\), and moving the projector across the diagonal gate changes the result in general. Apply the correction to `layout.audio_indices` for the E1 parity test. For Ref2VA production, start with generated audio rows and explicitly test conditioned audio before extending the edit to those rows. [Block residual ordering](./experiments/lib/h3_frontend.py:630) · [E1 row selection and hook](./opt_h3_gb10/exp_e1_audio_music_abliteration.py:468)

### Fit a stock-forward option in the audio AdaLN slice

The loader installs `FoldedAdaLNLinear` at **`blk.adaln_proj.linear`**. Its `w_folded` has shape `[96768, 24]`. View it as `[3, 6, 5376, 24]` with the six groups ordered attention shift, scale, gate, then MLP shift, scale, gate. Audio tag `2` owns flat rows **`[64512:96768)`**. Video and text use tags `0` and `1`. The runtime lookup is `3 * timestep_index + token_tag`. [Folded linear](./experiments/lib/sprint2_ops.py:78) · [Loader replacement](./experiments/lib/sprint2_ops.py:652) · [FastVideo modulation layout](https://github.com/hao-ai-lab/FastVideo/blob/main/fastvideo/models/dits/minimax_h3.py#L659-L729) · [FastVideo modality tags](https://github.com/hao-ai-lab/FastVideo/blob/main/fastvideo/pipelines/basic/minimax_h3/packing.py#L16-L18)

For each \(\ell\in\mathcal L\), fit a rank-eight affine edit in folded coordinates. Let \(z=V_r x\), where \(x\) is the 2688-wide input to the folded linear. Use \(B_\ell\in\mathbb R^{32256\times8}\), \(C_\ell\in\mathbb R^{8\times24}\), and \(d_\ell\in\mathbb R^8\):

\[
F_{\ell,2}'=F_{\ell,2}+B_\ell C_\ell,\qquad
b_{\ell,2}'=b_{\ell,2}+B_\ell d_\ell,\qquad
\Delta m_{\ell,2}(t)=B_\ell(C_\ell z(t)+d_\ell).
\]

Start with \(B_\ell\) supported on the MLP shift, scale, and gate groups. Fit against the native projector teacher on matched noisy states, with a loss on the audio residual or velocity and a penalty on changes to dry dialogue and Foley. An input-dependent residual projection and timestep-dependent channel modulation are different operators. The fit must earn back the E1 result on held-out trajectories. For an adapter trained in full coordinates, fold the update as \(\Delta F=B(A V_r^\top)\) and merge before FP8 packing. E4 documents that product, but its type guard checks `blk.adaln_proj` while the loader replaces `.linear`. Fix the guard and assert that every intended tensor was merged before using E4 as evidence. [E4 merge implementation](./opt_h3_gb10/exp_e4_opensource_loras.py:105)

### Enforce zero video perturbation across the denoise loop

Packed self-attention lets video and text queries read audio K/V. A block edit can therefore reach video at the **next block in the same NFE**. Even the output-head edit changes the audio state that the **next NFE** packs back into the shared transformer. A tensorwide FP8 scale computed from edited audio and baseline video is another dependency. A tag-local edit alone cannot provide the requested bit identity. [Packed DiT forward](./experiments/lib/fast_h3_loader.py:342) · [Dual-clock update](./experiments/lib/sprint2_ops.py:941)

- **Reference implementation.** Run the unedited joint trajectory and retain its video output. Run the edited audio trajectory against the saved baseline video state at each model evaluation, then mux the resulting audio with the baseline video. This gives a clean quality oracle and makes the additional pass explicit.
- **Production implementation.** Maintain baseline states \((v_s,a_s)\) and edited audio state \(\tilde a_s\). Baseline queries read baseline K/V and baseline quantization scales. Edited audio queries read baseline nonaudio K/V plus edited audio K/V. Update \(v_s,a_s\) from the baseline velocities and \(\tilde a_s\) from the edited audio velocity. Keep separate scheduler histories and sparse-routing state where they depend on the edited activations. Share immutable weights and cached positions. Establish parity through block 49 and across NFEs before optimizing away duplicate audio-side work. Prefix KV sinks do not enforce this dependency boundary.

**Release gates.** Require byte equality of video latents after every solver update and of raw decoded frames against a repeatable, same-backend baseline. Treat E1’s boardroom result as a reproduction target. Report stereo floor and music leakage alongside dialogue level, ASR errors, lip-sync offset, and Foley onset and level on held-out clips. Refit the basis using matched speech and Foley toggles and channel-aware temporal windows. E1’s protection contrast also changes the scene, its four chunks split flattened audio rows, and the reported top-eight variance is measured **before** speech/Foley orthogonalization. [E1 probes and SVD](./opt_h3_gb10/exp_overnight/../exp_e1_audio_music_abliteration.py:346) · [Audio packing](./opt_h3_gb10/exp_overnight/../exp_e1_audio_music_abliteration.py:493)

## 2. E2 → E7 | Reduce edge halos while retaining text and eyes

| E2 arm | Laplacian energy | Highlight clip | Shadow clip | SSIM vs. base |
|---|---:|---:|---:|---:|
| Base | 198.56 | 0.130% | 2.805% | — |
| All-step Haar only | 202.31 | 0.221% | 3.278% | 0.86007 |
| Late FFT only | 204.62 | 0.122% | 3.097% | 0.96880 |
| Haar plus late FFT | 188.29 | 0.101% | 3.307% | 0.86796 |

The **5.2% drop in Laplacian energy and 22.3% relative drop in highlight clipping** came from the combined arm. FFT-only is the useful timing control because it retained more global structure, although its Laplacian energy rose. The script measures squared Laplacian response, which includes legitimate detail, and clipping counts RGB components near the ends of the encoded range. Neither metric measures edge overshoot directly. [E2 results](./opt_h3_gb10/exp_overnight/exp_e2_filmic_surgery_summary.json:16) · [Metric implementation](./opt_h3_gb10/exp_e2_filmic_weight_surgery.py:222)

### Surgery A | Late, generated-video AdaLN gate damping

Start at blocks **44–49**, on the video MLP gate at tag `0`, flat rows **`[26880:32256)`**. Use a generated-video row flag in addition to the tag, since keyframes and some prefix rows use tag `0` too. Let \(\sigma_{35},\sigma_{49}\) be the actual video scheduler values on the reference ladder, and define

\[
u_s=\operatorname{clip}_{[0,1]}
\frac{\sigma_{35}-\sigma_s}{\sigma_{35}-\sigma_{49}},\qquad
g_s=u_s^2(3-2u_s).
\]

For a calibrated channel mask \(q_\ell\in[0,1]^D\) and initial maximum attenuation \(\lambda=0.05\), use \(M_{\ell s}=\operatorname{diag}(1-\lambda g_s q_\ell)\). Bake the fixed-ladder gate table from

\[
F^{\mathrm{mlp\ gate}}_{\ell,0,s}=M_{\ell s}F^{\mathrm{mlp\ gate}}_{\ell,0},\qquad
b^{\mathrm{mlp\ gate}}_{\ell,0,s}=M_{\ell s}b^{\mathrm{mlp\ gate}}_{\ell,0}.
\]

Route generated rows to that table and retain the baseline coefficients for conditioning rows. Select \(q_\ell\) on held-out clips by measuring which channel groups reduce signed edge overshoot while preserving OCR and eye detail. Start with the MLP gate alone. Because later attention and subsequent NFEs still couple modalities, measure audio drift or use the isolation boundary from section 1 when the audio profile must also stay fixed. [AdaLN lookup](./experiments/lib/fast_h3_loader.py:367) · [E2 conditioning rows and late-step placement](./opt_h3_gb10/exp_e2_filmic_weight_surgery.py:151)

### Surgery B | Late, detail-protected Wiener correction on velocity

Unpatchify generated video velocity to \([1,24,T,H_l,W_l]\). Use an overlap-add spatial FFT per frame and channel with a Hann window, reflect padding, and normalization by summed squared windows. Let \(Z\) be a windowed velocity spectrum and \(P_{\rm keep}\), \(P_{\rm excess}\) be smoothed power estimates from clean-detail and halo calibration crops at matched \(\sigma\). Use true FFT bin coordinates \(r=\sqrt{(2f_x)^2+(2f_y)^2}\), and define

\[
\begin{aligned}
w(r)&=\operatorname{smoothstep}\!\left(\operatorname{clip}_{[0,1]}
      \frac{r-0.65}{1.25-0.65}\right),\\
G_s(f)&=1-0.20\,g_s\,w(r)
 \frac{P_{\rm excess}(f)}{P_{\rm keep}(f)+P_{\rm excess}(f)+\epsilon},\\
v_s'&=v_s+(1-M_{\rm protect})\odot
 \operatorname{OverlapAdd}\!\left[\mathcal F^{-1}\!\left((G_s-1)Z\right)\right].
\end{aligned}
\]

Build \(M_{\rm protect}\) from tracked text and eye ROIs, dilate it on the latent grid, and feather its boundary within each shot. The correction is zero at DC and in fully protected cells **at this update**. Later model evaluations and the VAE still affect those regions. True FFT bins also avoid the shifted `linspace(-1,1)` mask’s conjugate-pair mismatch on even grids. [E2 FFT implementation](./opt_h3_gb10/exp_overnight/../exp_e2_filmic_weight_surgery.py:95)

For the first E7 comparison, keep raw anchor velocities in GeoShrink history, as E2 does. Filter the effective generated-video increment once before writing the state, including the PoSTCache correction if the step has one. Run an exact-solver comparison to isolate filter behavior from extrapolation. Gate on framewise OCR character error, tracked glyph-edge displacement, eye-crop detail, and signed overshoot along edge normals. Include highlight and shadow clipping as independent measures. If the desired ALEXA-like look includes a highlight shoulder, fit that in the output color pipeline on unclipped, correctly linearized RGB. Spatial velocity filtering controls acutance, while ARRI’s display rendering maps tones and colors to a display target. [E2 solver loop](./opt_h3_gb10/exp_overnight/../exp_e2_filmic_weight_surgery.py:165) · [ARRI REVEAL Color Science](https://www.arri.com/en/learn/image-science/reveal-color-science)

## 3. E5 → native GB10 | Complete the block, then remove the largest intermediate

At `S=50,688`, E5 measured **53.02 ms QKV**, **17.55 ms attention output projection**, **70.31 ms FC1**, and **80.84 ms BF16 FC2**. QKV and FC1 reached **221.0 and 222.2 TFLOPS**. The synthetic non-attention loop took **274.79 ms/layer**. It writes QKV and then quantizes a separately initialized attention buffer. `158.50 ms/layer` is a hard-coded attention reference, so **21.66 s/NFE and 8.67 min/24 NFEs are composite projections**. [E5 measurements](./opt_h3_gb10/exp_overnight/exp_e5_baremetal_c_sm121.jsonl:3) · [Timed loop](./iie-h3-c/bench_h3_block_sm121.cu:239)

| Missing path | Implementation and parity check |
|---|---|
| **Real checkpoint and AdaLN state** | Load one persistent device arena for all 50 layers, with per-matrix E4M3 weights and FP32 scales for QKV, `to_out`, and FC1. Keep FC2 BF16 and preserve the reference BF16 boundary blocks `{0,1,48,49}`. The four core matrices total about **22.7 GiB** across 50 layers with that boundary policy, before norms, folded AdaLN, heads, and scratch. Replace all-zero tags and the reused norm/modulation with actual `norm1`, `norm2`, both gate/scale/shift triples, and `3 * timestep_index + tag`. Precompute modulation tables for fixed schedules. The benchmark already retains one synthetic weight set across repeats. Production needs 50 distinct sets. [CUDA allocation and initialization](./iie-h3-c/bench_h3_block_sm121.cu:246) · [Reference precision map](./experiments/lib/sprint2_ops.py:597) |
| **Dynamic activation scaling** | For each FP8 GEMM input, compute \(a=\max(\lVert X\rVert_\infty,10^{-12})\), pass \(s_A=a/448\) to cuBLASLt, and cast \(\operatorname{clamp}(X/s_A,-448,448)\) to E4M3. Use a device reduction and quantization pass with no host readback. Exact tensorwide amax must be known before the final cast. Match the reference rounding path separately for fused QKV and standalone linears. In E5’s transposed cuBLASLt view, descriptor `A_SCALE_POINTER` is the **weight** scale and `B_SCALE_POINTER` is the **activation** scale. [CUDA descriptor setup](./iie-h3-c/bench_h3_block_sm121.cu:186) · [Reference activation quantization](./experiments/lib/fast_h3_loader.py:79) · [NVIDIA cuBLASLt documentation](https://docs.nvidia.com/cuda/cublas/index.html) |
| **QKNorm, RoPE, and real attention** | Split the `[S,21504]` result into Q/K/V with 56 heads of width 128. Apply learned per-head RMSNorm to Q and K, then packed three-axis RoPE to the first 96 channels. Pass the last 32 channels and V through. Write directly into the attention backend’s contiguous BF16 `[B,S,56,128]` buffers. Implement dense noncausal attention first. Export or port the pinned Sol-Attn `cute_sm120` launch path to C++ and validate the resulting target on GB10. Reproduce `tau=1`, `diag`, the prefix KV sink and the 64-token exact-block mask from `video_start`. Validate exact prefix **query** behavior independently of the sink, including partial tiles and real sequence length. Time the entire backend call, including any preparation and fallback, on the same stream. [H3 QKNorm and RoPE](./experiments/lib/h3_frontend.py:196) · [Repo Sol-Attn dispatch](./experiments/lib/sprint2_ops.py:1203) · [NVlabs Sol-Attn backend](https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends) · [NVIDIA CuTe AOT C/C++ integration](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/cute_dsl_general/dsl_ahead_of_time_compilation.html) |

### Warm wall-clock budget

For 24 NFEs, there are 1,200 layer calls. With \(n_d\) fully dense NFEs and four dense boundary blocks on the remainder, \(N_d=50n_d+4(24-n_d)\). Use seconds throughout:

\[
T_{\rm warm}=1200(0.27479+\delta)
 +(1200-N_d)t_{\rm Sol}+N_dt_{\rm dense}+T_{\rm other}.
\]

At the E5 shape, use `tSol=0.1585 s` provisionally, `n_d=8–10`, `t_dense=0.45–0.635 s`, `δ=15–35 ms/layer` for parity work omitted by E5, and `T_other=35–90 s` for frontend, solver overhead, decode, and mux. This produces **11.8–15.3 minutes**. Dense attention and the parity allowance are sensitivity inputs. Log actual evaluated indices because the dense cutoff is a scheduler-step threshold and the anchor builder can round two requested anchors onto one index. Report cold load and compilation separately. [Anchor construction](./experiments/lib/sprint2_ops.py:836) · [Dense cutoff and boundary policy](./experiments/lib/sprint2_ops.py:1203)

The shape discrepancy is material. Current FastVideo packing gives **27 video latent frames** for 90 output frames. At `1920×1088`, that is `27 × 34 × 60 = 55,080` target video tokens alone. One keyframe and stereo audio bring it to **57,420 plus text**. Rescaling the scenario with linear non-attention work and quadratic attention at fixed routing density gives **about 14–18.5 minutes warm**. Verify the pinned FastVideo revision and log its actual `S` and routing density before using that estimate. The checked-in compiled gold-04 record is **1,404.02 s denoise plus 70.69 s decode**. The available logs do not establish a matched **2.1×** speedup. [FastVideo frame and token packing](https://github.com/hao-ai-lab/FastVideo/blob/main/fastvideo/pipelines/basic/minimax_h3/packing.py#L258-L277) · [Gold-04 benchmark layout](./opt_h3_gb10/bench_sprint2_s23_s24_hd.py:216) · [Compiled gold-04 timing](./opt_h3_gb10/hd_s2/s26b_1080p_gold04_nvlabsfp8_compiled_solattn_cute_meta.json:1)

### Highest-ROI fusion after parity

**Fuse FC1’s paired value/gate epilogue into BF16 SwiGLU, then feed the existing BF16 FC2.** Pack matching value and gate columns into the same GEMM tile offline and emit only \(v\odot\operatorname{SiLU}(g)\). At `S=50,688`, the current `[S,28672]` BF16 FC1 output is **2.91 GB**. Eliminating one materialization and reread removes up to **5.81 GB of logical traffic per layer**, and the standalone SwiGLU already costs **18.14 ms/layer**. Judge the custom kernel on **FC1 plus SwiGLU together** against the measured **88.45 ms/layer**. A slower replacement GEMM can erase the traffic gain. Keep the intermediate BF16 rounding where required for parity. Profile residual-add plus next RMSNorm/AdaLN as the lower-risk follow-up if paired tiling underperforms. [E5 buffer sizes and SwiGLU]( ./iie-h3-c/bench_h3_block_sm121.cu:267) · [E5 component timings](./opt_h3_gb10/exp_overnight/exp_e5_baremetal_c_sm121.jsonl:3)

The audit verified the saved outputs and timing arithmetic. The E7 edits, native attention port, and wall-clock estimates still require checkpoint-backed runs on GB10.