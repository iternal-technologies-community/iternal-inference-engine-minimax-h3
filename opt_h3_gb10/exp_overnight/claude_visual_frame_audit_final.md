All 12 frames are read; the audit follows.

# DP audit: E4 / E7 frames versus the S2-6b (6.5) and E3f (7.0) baselines

**Verdict:** this is not ARRI Alexa photorealism yet. The two graded 1080p Shot 1 frames reach 8.0, which is high-end corporate-commercial quality and a real step up from 7.0. Oversharpening is reduced, text is fixed only for the main title in Shot 1, and the 8-step speedup holds on the talking head but fails on the motion insert.

## 1. Scorecard

Overall is my judgment weighted toward usability, not a mean. In Shot 2 rows the face column scores hands, and both baselines were Shot 1 frames, so Shot 2 deltas are indicative only.

| # | Frame | Photoreal & grade | FG face / hands | BG faces | Text / edges | Usability | Overall | Δ vs S2-6b | Δ vs E3f |
|---|---|---|---|---|---|---|---|---|---|
| 1 | E4 Base BF16 720p, Shot 1 | 6.5 | 7.0 | 6.0 | 4.5 | 6.0 | **6.0** | −0.5 | −1.0 |
| 2 | E4 Duo 720p, Shot 1 | 7.0 | 7.0 | 6.0 | 4.5 | 6.5 | **6.5** | 0.0 | −0.5 |
| 3 | E4 Duo 720p, Shot 2 | 7.5 | 7.0 | n/a | 2.0 | 4.0 | **5.0** | −1.5 | −2.0 |
| 4 | E4 Turbo-v4 8-step 720p, Shot 1 | 6.5 | 7.0 | 6.0 | 4.5 | 6.0 | **6.0** | −0.5 | −1.0 |
| 5 | E7 arm4 Ultimate 1080p raw, Shot 1 | 7.5 | 8.0 | 6.5 | 6.0 | 7.5 | **7.5** | +1.0 | +0.5 |
| 6 | E7 arm4 + ARRI grade, Shot 1 | 8.0 | 8.0 | 6.5 | 6.0 | 8.0 | **8.0** | +1.5 | +1.0 |
| 7 | E7 arm4, Shot 2 overhead | 7.5 | 6.0 | n/a | 3.5 | 4.5 | **5.0** | −1.5 | −2.0 |
| 8 | E7 arm5 Turbo 12-step 1080p, Shot 1 | 7.0 | 7.5 | 6.5 | 6.5 | 7.0 | **7.0** | +0.5 | 0.0 |
| 9 | E7 arm5 Turbo 12-step, Shot 2 | 8.0 | 7.0 | n/a | 5.5 | 7.0 | **7.0** | +0.5 | 0.0 |
| 10 | E7 arm6 Turbo 8-step + Duo raw, Shot 1 | 7.5 | 8.0 | 6.5 | 6.0 | 7.5 | **7.5** | +1.0 | +0.5 |
| 11 | E7 arm6 + ARRI grade, Shot 1 | 8.0 | 8.0 | 6.5 | 6.0 | 8.0 | **8.0** | +1.5 | +1.0 |
| 12 | E7 arm6 Turbo 8-step + Duo, Shot 2 | 5.5 | 6.0 | n/a | 2.5 | 3.0 | **4.0** | −2.5 | −3.0 |

Three defects appear in every Shot 1 frame and hold the ceiling at 8.0:

- **Eyelines:** the gray-haired man and the blonde woman at frame right appear to look into the lens instead of at the speaker.
- **Small text:** the title wraps to a duplicated "REVIEW" line, and the subtitle and logo wordmark are pseudo-glyphs that change from arm to arm.
- **Depth of field:** the wall monitor's bezel looks crisper than the people seated in front of it.

## 2. Critique

### (a) Dream Cinema Duo versus Base
- **720p gain is small.** Frame 2 has slightly softer micro-contrast on the wool and hair than frame 1, and the same composition, palette and garbled text. I score it +0.5.
- **The Duo changes the performance.** In frames 1 and 4 she is mid-word at f01; in frame 2 her mouth is closed with a slight smile. Check lip sync on every Duo arm before trusting the audio.
- **1080p is where it pays.** Arm6 (Duo) has calmer skin and less orange than arm5 (no Duo), whose skin is crunchier and whose mouth is exaggerated. That comparison mixes 8 steps with 12, so the Duo effect is not isolated.
- **Prop text may be the cost.** All three Duo inserts (frames 3, 7, 12) have smeared or gibberish titles; the one non-Duo insert (frame 9) has a readable "STRATEGY REVIEW". The sample is four frames at different step counts, so this is a pattern to test, not a finding.

### (b) ARRI scene-linear finishing grade
- **It earns +0.5 on both arms.** It pulls the orange out of skin and wood so the face separates from the table, softens the hair rim light, and adds grain that masks the remaining digital crispness. Frames 6 and 11 are nearly indistinguishable, so the grade behaves the same across arms.
- **Grain looks uniform across tones.** It appears to sit on the near-white monitor and paper as heavily as in the midtones; make it tone-dependent.
- **The grade is global.** The foreground face loses the same contrast as the background, and the blazer shadows at lower left go slightly milky. A power window on the face and a firmer black point would fix both.
- **It cannot recover clipped highlights.** The window at frame left is still a flat cream field with no exterior detail.
- Confirm the grain and black-level points on a waveform; I judged them by eye.

### (c) 8-step and 12-step Turbo-v4 versus the 25-minute Ultimate
- **Shot 1: the 8-step arm holds.** I cannot find a difference between frames 10 and 5 that I would defend on a still, raw or graded. For a static talking head, 8.47 minutes buys the same frame as 24.9.
- **Shot 2: the 8-step arm fails.** Frame 12 shows a ghosted, semi-transparent page mid-turn, the blue footer band floating across the page, scribble pseudo-text, and what looks like residual noise in an ungraded frame.
- **The Shot 2 comparison is not controlled.** The three arms rendered different blocking at f03: arm4 a static top-down with the binder mostly out of frame, arm5 hands resting on the binder, arm6 a page turn.
- **12-step without the Duo is the surprise.** Frame 9 is the best insert of the set (light shaft, glass caustics, wood grain), but frame 8 runs hotter and crunchier on the face than either Duo arm.
- **"Under 2% loss" is unproven.** It is plausible for low-motion shots and contradicted by the one motion frame I have. One still per shot cannot establish a percentage, and I saw no motion, flicker or lip sync.

## 3. Recommendation for the morning

1. **Dialogue and low-motion shots:** adopt arm6 (8-step Turbo-v4 + Duo, 1080p) plus the ARRI grade, after watching the MP4 at 1:1 for lip sync and flicker.
2. **Inserts with hand or page motion:** do not use 8-step. Run one controlled test first: Shot 2, same seed, 12 steps, Duo off versus Duo at 0.55 versus Duo at about 0.35. That shows whether the Duo or the step count breaks the binder.
3. **Prop text:** stop relying on generated small type. Simplify the cover to a single-line title with no subtitle or wordmark, or replace the cover in finishing with a planar track.
4. **Prompt fixes:** direct the colleagues to look at the speaker, and reframe the overhead so the binder sits inside the frame; frame 7 is mostly empty table.
5. **Grade pass 2:** tone-dependent grain, a face window, a firmer black point.
6. **Continuity:** the title reads as "Q3" in Shot 1 and "Q2" in Shot 2 to my eye, and frame 3 shows two different sleeve fabrics on one person. Check both against the prompt at 1:1.

## Limits of this audit
- I judged single stills by eye; render times, the −70.8 dB figure and the Laplacian numbers are yours, not verified here.
- The earlier audit file on disk is empty, so the 6.5 and 7.0 baselines are the numbers you quoted, not a rubric I could re-read.
- The set has no base 720p Shot 2 and no graded Shot 2.

Files are in `./opt_h3_gb10/exp_overnight/`:
- `e7_arm4_ultimate_1080p_cinema_nomusic_f01_arri_grade.png` (best frame, tied)
- `e7_arm6_turbo_v4_cinema_1080p_8step_nomusic_f01_arri_grade.png` (best frame, tied)
- `e7_arm5_turbo_v4_1080p_12step_nomusic_f03.png` (best insert)
- `e7_arm6_turbo_v4_cinema_1080p_8step_nomusic_f03.png` (weakest frame)
- `claude_visual_frame_audit_final.md` (empty)
