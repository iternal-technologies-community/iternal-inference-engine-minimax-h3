# MiniMax-H3 GB10 audit: 12 picture frames and 1 audio plate

**Verdict:** No frame reaches ARRI Alexa finishing grade; the aerial dense BF16 reference comes closest. The S2-4b hard-FFT upscale is unusable. E3f (zero-music, 22.7 m) matches the S2-6b champion (23.4 m) on picture in shot 1, so removing music cost no visible image quality there. In E1, arm 4 is the cleanest audio, but the current metrics cannot prove 0% music.

I judged single stills only. Flicker, shimmer, lip sync and the E3 clips' actual audio are not covered, and I took the runtime and sustain labels as given.

## 1. Scorecard (1-10)

| # | Frame | Photorealism & grade | Foreground face | Background faces | Text/edge cleanliness | Cinema usability |
|---|---|---|---|---|---|---|
| 1 | S2-6b 1080p shot 1 | 7 | 7.5 | 5.5 | 5 | 6.5 |
| 2 | S2-6b 1080p shot 3 | 7.5 | 7.5 | 7 | 6.5 | 7.5 |
| 3 | S2-4b 540p→1080p hard-FFT | 1 | 2 | 1 | 1 | 1 |
| 4 | Aerial dense BF16 ref (68.2 m) | 8.5 | — | — | 8 | 8.5 |
| 5 | Aerial fast sol-attn (19.9 m) | 7.5 | — | — | 7 | 7.5 |
| 6 | E3f 1080p shot 1 | 7.5 | 8 | 5.5 | 6 | 7 |
| 7 | E3f binder close-up | 6.5 | — | — | 4.5 | 5.5 |
| 8 | E3j 1080p sci-fi Ref2VA | 7.5 | — | — | 7 | 7.5 |
| 9 | E3i 720p thriller Ref2VA | 6 | 5 | — | 6.5 | 6 |
| 10 | E2 arm 1 base | 7 | — | — | 4 | 5.5 |
| 11 | E2 arm 3 FFT damping | 7 | — | — | 4.5 | 5.5 |
| 12 | E2 arm 4 Haar + FFT | 6 | — | — | 4 | 4.5 |

## 2. Frame-by-frame critique

**Boardroom (frames 1, 2, 6, 7)**
- **Frame 1:**
  - Face: her skin holds pores and crow's feet, but her eyes sit in shadow with no catchlight.
  - Grade: saturated amber, window highlights clipped with no shoulder, chair blacks crushed.
  - Sharpening: tweed and table grain carry clarity-slider micro-contrast.
  - Background: the two center-table faces (roughly 70-100 px tall) are smooth blobs without defined eyes; the right-hand trio (about 150 px) hold structure.
  - Text: "Q2" renders as "OD", "REVIEW" prints twice, and the subtitle and logo are garbled.
- **Frame 2:** This is the best human frame.
  - The gray-haired man's beard and forehead lines convince at about 300 px.
  - The blonde woman's cheek and jaw are waxy.
  - His silver hair is over-etched strand by strand.
  - His clasped hands are knotted, with an ambiguous finger count.
  - Shirt whites sit near clip.
- **Frame 6:** Same blocking as frame 1 with a better face: eye contact, catchlights, defined irises.
  - Forehead and nasolabial lines carry more local contrast than soft window light would produce.
  - "Q2 STRATEGY REVIEW" is legible, the duplicate "REVIEW" persists, and the subtitle is a near miss ("ENECUTTE BRIEFING").
  - Background faces are unchanged from frame 1.
- **Frame 7:** This is the softest 1080p frame; the wood grain is smeared and effective detail is nearer 720p.
  - The title letters carry a faint second contour, and the subtitle is illegible.
  - Continuity breaks against frame 6: smooth navy blazer instead of charcoal tweed, spine-bound binder instead of coil-bound.
  - The left hand's ring is oversized and warps the finger.

**Frame 3 (S2-4b):** Contour-line ringing radiates from every edge. Background faces are reduced to wave patterns, the foreground eyes are ringed, and the title prints twice at an offset. This is the pattern a brick-wall frequency cutoff without a taper produces; the doubled title suggests an added spatial offset between bands. No grade rescues it.

**Aerial (frames 4, 5)**
- **Frame 4:** The sky rolls off to cream without a hard clip, the mist has soft backlit edges, and mountain shadows are desaturated slate. Mild softness reads as lens plus motion.
- **Frame 5:** Tree positions and the river bend differ from frame 4, so the pair is not a matched comparison. Forest blacks are crushed, mountain shadows are pushed to saturated blue, the river leans cyan, and foliage is crunchier. The 3.4× speedup came with either a look shift or a different trajectory; a seed-matched pair would settle which.

**Ref2VA (frames 8, 9)**
- **Frame 8:** Strong one-point composition with haze depth and plausible bloom on the practicals.
  - The left and right halves are near-perfect mirrors, including the upper catwalks.
  - Cyan cores clip to white with saturated halos.
  - The fine catwalk grating is an aliasing risk in motion.
  - Tank surfaces are smeary.
- **Frame 9:** Motivated tungsten and moonlight mix, good low-key mood, but it reads as a digital painting.
  - There is no grain, and the arm skin is waxy.
  - The profile face is about 40 px with no defined eye.
  - The lap mass under the dress is oversized.
  - The milky shadows near the door will band under compression.

**E2 arms (frames 10-12).** The title is glyph soup in all three.
- **Arm 1:** A bright fringe runs along the finger edges against the paper (a sharpening halo). Large paper areas sit near clip, and the glass speculars are hard.
- **Arm 3:** Same composition as arm 1, with slightly gentler glass speculars and title edges. The −5.2% Laplacian change is measurable but barely visible.
- **Arm 4:** Hand pose, ring, cuff and binder edge all differ, so this is not an A/B of the same image. The paper is toned down, so the clipping gain is real. The back of the hand shows a scale-like crosshatch near the knuckles that arms 1 and 3 lack; skin is worse.

**E1 audio plate (frame 13)**

| Panel | Score / sustain / floor / RMS | Spectrogram | Verdict |
|---|---|---|---|
| 1 asks-music control | 0.588 / 0.122 / −38.0 dB / −19.4 dB | Stacked horizontal partials before speech and from end of speech to end of clip | Music bed present |
| 2 no-music prompt | 0.510 / 0.128 / −61.3 dB / −28.1 dB | No sustained partials; diffuse broadband floor; two clicks and a low-frequency event | Music removed by prompt alone in this sample |
| 4 multilayer k8 α1.0 | 0.295 / 0.066 / −70.2 dB / −32.8 dB | Near-black tail; one full-band transient; faint low-mid striations | Cleanest; not literally zero |

- **Panel 3 (proj_out only)** is nearly identical to panel 1: the music survives.
- **Panel 5 (k16 α1.3)** adds stationary bands across the whole clip, silence included, and smears the speech.
- **The metrics do not track music.** Sustain reads 0.122 with obvious music and 0.128 with none, and music_score moves only from 0.588 to 0.510. The sustain percentages on the E3 runs are therefore not evidence of zero music.
- **The −32.3 dB headline** compares arm 4 with the asks-music control. Against the no-music prompt the gain is 8.9 dB.
- **Arm 4's likely value is robustness.** Because panel 3 matches panel 1, I infer arms 3-5 reuse the asks-music prompt; if so, arm 4 removes music even when the prompt requests it.

## 3. Top 3 recommendations

1. **Picture: intervene late in denoising, then finish in post.**
   - Make arm 3 the default; it alters no content.
   - Reject arm 4 as built. Apply the Haar attenuation only in the final denoising steps or to the final latent, so seed-matched frames stay comparable, then retest on skin.
   - Remove the S2-4b upscale; render natively at about 23 m, or test a learned upscaler with a low-strength refine pass.
   - Prompt for neutral, lower-contrast output so the model does not bake the amber grade into the image.
   - In the grade, add a highlight shoulder from about 80% IRE, cut orange-axis saturation 10-15%, lift blacks, and add resolution-scaled grain and light halation on clipped practicals.

2. **Faces and text: give them pixels or take them out of focus.**
   - Block shots so mid-distance faces are either large or optically defocused.
   - Add a face-region refine pass: detect, crop, re-denoise at low strength with the same conditioning, and feather back.
   - Feed hero text as a reference image through the Ref2VA `<Picture 1>` path, or composite it with a planar track.
   - Check the prompt for the cause of the doubled "REVIEW" in frames 1, 3, 6 and 7.
   - Lock wardrobe and prop descriptions across shots.

3. **Audio: ship arm 4, replace the metric, prove zero on a batch.**
   - Default to multilayer k=8 α=1.0 stacked with the no-music prompt; drop arms 3 and 5.
   - Sweep α 0.8-1.2 for the highest setting without arm 5's stationary bands.
   - Measure only outside speech: tonal-peak persistence and spectral flatness in the gaps, plus a music-class probability on the non-speech residual. A valid metric must score panel 1 far from panel 2.
   - Gate on at least 20 seeds across several prompt genres, including prompts that request a score. Pass means no sustained partial longer than about 0.5 s outside speech.
   - Compare the speech spectral envelope of arm 4 against arm 2 for notch coloration; 0.905 cosine against dry leaves room for an audible change.
   - In the mix, lay room tone near −55 dBFS, because a −70 dB floor makes dialogue sound gated.

## Files

I wrote no file, because this turn was restricted to Read; the report exists only in this reply.

- Frames 1-5: `./opt_h3_gb10/hd_s2/`
- Frames 6-12 and the audio plate: `./opt_h3_gb10/exp_overnight/`
- Audio plate: `./opt_h3_gb10/exp_overnight/exp_e1_spectrograms.png`
