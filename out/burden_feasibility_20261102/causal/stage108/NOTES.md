# Stage 108: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4780–4900 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 108: can TwoNN see a width of 12 to 16 at ADNI's sample size? (no training; rules written 2 Dec about 10:52, before any of its results; the user asked for it)

- **Why.** Stage 107's one trusted estimator, TwoNN, reads ADNI at 8.3 / 10.0 / 9.8 / 11.1 from 16- to 32-unit codes
  (R3 unresolved). Wider ADNI codes (48, 64 units) would show whether that rise levels off or keeps climbing, but only
  if TwoNN can still see a rise at those widths with 1,412 subjects. It reads low as the dimension grows: 9.2 on the
  drawn bank (|C| = 10), and −0.24 on 7 flat noise-free latents (stage 107's synthetic checks). So a plateau could be
  the estimator saturating rather than the content ending. This stage measures how far it sees before any wider
  training is proposed.
- **Synthetic codes** (`causal/stage108/twonn_calibration.py`; numpy only, no ADNI data).
  - D shared latents with sd 1/√3 each: uniform (on [−1, 1]) or Gaussian.
  - Embedded by W random sine features, sin(c·w + b), with w ~ N(0, s²) and b uniform. s is set so that the phase c·w
    has sd σ, whatever D is: 0.75 (gentle) or 1.5 (folded).
  - Each view adds its own Gaussian noise, scaled so that the views' disagreement (stage 107's noise ratio, trace of
    e's covariance over m's, set before standardizing) is .025 (ADNI's codes: .018–.034) or .06 (the main bank's
    32-unit codes: .059–.080).
  - Stage 107's protocol: n = 1,412; each view standardized on the first 1,016; m the views' mean; TwoNN and
    Levina–Bickel imported from `causal/stage107/width_estimators.py`.
  - Conditions: latent law (2) × σ (2) × noise (2) × W (32, 64) = 16. D = 7, 10, 12, 14, 16, 20, 24. Ten draws per
    condition and D, each a fresh embedding and sample.
- **Rules.**
  - **R1, can TwoNN see a rise from 12 to 16?** Per condition, Δ = mean TwoNN at D = 16 minus mean TwoNN at D = 12.
    - Sees if Δ ≥ 2.5 in all 16 conditions.
    - Saturates if Δ < 1.5 in at least 8 of 16.
    - Otherwise unresolved.
  - **R2, does the code's width alone move TwoNN?** For each of the 8 condition pairs that differ only in W, δ = mean
    TwoNN at W = 64 minus mean TwoNN at W = 32, at D = 12 and at D = 16 (16 values).
    - Clean if every |δ| ≤ 0.5.
    - Confounded if |δ| ≥ 1.5 in at least 8 of 16.
    - Otherwise unresolved.
  - **What they decide.** Training 48- and 64-unit ADNI codes is worth proposing to the user if R1 sees and R2 is
    clean, and not worth it if R1 saturates or R2 is confounded. Otherwise the numbers go to the user.
  - Why 2.5 and 1.5: a wider-code test would call "keeps climbing" at 2 or more above the 32-unit median and "levels
    off" within 1 of it. A true rise of 4 must move TwoNN by more than 2 to register; under 1.5 it could pass for
    levelling off.
- **Described.**
  - D1: TwoNN and Levina–Bickel against D in every condition (mean and sd over draws), and the noise ratio after
    standardizing.
  - D2, the bank anchor: D = 7 at W = 32 against the main bank's 32-unit codes (7.43; 6.91–7.87), and D = 10 against
    the drawn bank (medians 9.0–9.3). Conditions whose D = 7, W = 32 mean lies in 6.91–7.87 are called bank-like.
  - D3: ADNI's medians (8.3 / 10.0 / 9.8 / 11.1) mapped to the D at which each condition's mean reading equals them
    (linear interpolation), over all conditions and over the bank-like ones.
  - D4, the subset signature: TwoNN on a half, a quarter and an eighth of the subjects (stage 107's `noise_checks`, 8
    draws each) in every cell. The main bank falls .6–.9 at an eighth; ADNI rises .4–1.7 at a quarter. Also run on
    two soft-edged contents: 24 latents whose sds shrink by a factor of .9 or .8 per latent. Which contents, if any,
    rise at a quarter?
  - D5, sample size: D = 10, 12 and 16 at n = 706, 1,412, 2,824 and 5,648 (W = 32, noise .025, both latent laws and
    both σ; five draws).
- **Expectation** (confidence low unless stated).
  - TwoNN reads within .5 of D at 7 and increasingly low above 10: about 11 at 12, 13–14 at 16, 16–17 at 20. Δ about
    2.5–3 for uniform latents and 2–2.5 for Gaussian ones, so R1 unresolved, leaning towards sees.
  - R2 clean: at a fixed D the code's width barely matters, as on the main bank (7.25 → 7.43 from 16 to 32 units).
  - D3: ADNI's 32-unit median maps to a D of 12–14, its 16-unit median to about 9.
  - D4 (moderate confidence): noise, small samples and soft edges all make TwoNN fall on subsets; only folding can make
    it rise. So no gently curved content reproduces ADNI's rise, and the soft-edged ones fall.
- **Runs.** On the PC, CPU only, 4 threads, about 10 minutes. Files in `causal/stage108/`: `twonn_calibration.py`,
  its tests in `test_twonn_calibration.py`, `calibration.json`, `summary.txt`.
- **Change before any result at n = 1,412, 2 Dec about 10:57.**
  - **What was seen.** The end-to-end test (n = 400, two draws; Gaussian latents, σ 0.75, noise .025, W 32 and 64)
    read TwoNN 9.1 at D = 7. Random noise spread over every unit at ADNI's disagreement ratio inflates TwoNN far above
    the main bank's 7.43, which the bank reaches at a higher ratio (.06). So most of the banks' view disagreement
    must be systematic, a smooth difference between the two views' maps. That adds no dimension to m; only random
    noise does.
  - **What changed.**
    - Two noise levels were added, 0 and .005, so there are 32 conditions. D5 runs at noise 0 and .025.
    - R1 and R2 are judged on the bank-like conditions: D2's definition, unchanged (the W = 32 twin reads D = 7 within
      6.91–7.87, and both widths are kept). If none is bank-like, they are judged on all 32. Their verdicts over all
      32 are described.
    - "All 16" becomes "every judged condition", and "at least 8 of 16" becomes "at least half". The thresholds are
      unchanged.
  - The test's other numbers are not results and are not used, but they were seen: D = 12 and 16 read 12.2 and 13.1 at
    W = 32, and 12.4 and 15.0 at W = 64.
  - The 16 tests pass.
- **Read 2 Dec about 11:05 (item 85)** (`causal/stage108/calibration.json`, `summary.txt`; ran 10:58–11:00). The times
  above were corrected at the read from the run log's clock: rules about 10:52, the end-to-end test about 10:55, the
  change about 10:57, the run from 10:58.
  - **Judged on 14 bank-like conditions of 32:** noise 0 or .005, plus uniform σ 1.5 at .025. Every other condition
    with noise .025 or .06 reads D = 7 too high (8.7–11.4).
  - **R1 unresolved, close to sees.** A true rise from 12 to 16 moves TwoNN by 2.1–4.8: 11 of 14 conditions reach 2.5,
    and the three short ones are gently curved at W = 32 (2.09, 2.19, 2.45). None is under 1.5, so TwoNN does not
    saturate at n = 1,412. Over all 32 conditions: 1.8–4.8.
  - **R2 unresolved.** The code's width alone moves TwoNN, always upwards. From 32 to 64 units it adds −0.01 to +1.10 at
    D = 12 (median +0.40) and +1.10 to +2.23 at D = 16 (median +1.29). A 32-unit embedding compresses a wide or
    strongly folded content.
  - **Decision: unresolved; the numbers go to the user.**
  - **D1 and D2.** Bank-like medians at D = 7 / 10 / 12 / 14 / 16 / 20 / 24:
    - W = 32: 7.7 / 10.0 / 11.7 / 13.3 / 15.1 / 17.4 / 17.9;
    - W = 64: 7.6 / 10.4 / 12.4 / 14.3 / 16.4 / 20.9 / 24.4.
    - TwoNN reads near the truth up to about 14, then low where D crowds a 32-unit code. At D = 10 the bank-like
      conditions read 9.1–11.0, and the drawn bank's 9.2 sits at the low end.
  - **D3.** ADNI's medians correspond to true widths of 7.6 / 9.7 / 9.5 / 10.8 at 16 / 20 / 24 / 32 units (bank-like
    medians; at 32 units 9.6–13.2). TwoNN is not biased low there: "about 10" stands, and about 11 at 32 units.
  - **D4.**
    - Only strongly folded content (σ 1.5) rises on a quarter of the subjects, and only at W = 64 (5 bank-like cells,
      +0.41 to +0.78). At W = 32 no content rises by more than +0.36.
    - Gently curved content changes by −1.70 to +0.09. Soft-edged contents fall in every condition (−2.00 to −0.31).
    - Soft-edged content shrinking by .8 per latent reads 9.3–11.1 in bank-like conditions, like ADNI's 32-unit codes,
      but it falls on subsets and ADNI's does not.
  - **D5.** Sample size barely matters. From 1,412 to 5,648 subjects TwoNN moves by −0.4 to +0.9; at 706 it moves by
    −1.0 to +0.4.
  - **Expectation.**
    - The bias was right at W = 32 (low from about 16 on) and wrong at W = 64, where folded content reads near the
      truth up to 24.
    - R1 right (unresolved, leaning towards sees). R2 wrong: the width alone adds about 1.3 at D = 16.
    - D3 wrong: ADNI's 32-unit median maps to about 11 (9.6–13.2), not 12–14, and its 16-unit median to 7.6, not 9.
    - D4 right.
  - **Reading.**
    - TwoNN can see a rise in width at ADNI's sample size, and more subjects would not sharpen it. Its ADNI readings
      are about the true widths bank-like synthetic codes would have: about 11 at 32 units.
    - Wider ADNI codes would separate a ceiling from growth, if the width effect is allowed for. If the content stays
      at about 11, 64-unit codes should read 0 to about 1.1 above the 32-unit ones (the width effect at D = 12). If it
      grows to about 15, they should read about 3 or more above (the rise plus the width effect). A rule for that test
      needs those thresholds, not "within 1" and "2 or more". Three seeds per width give medians good to about ±0.7:
      ADNI's seed spread within a width is 1–1.8.
    - Two corrections to stage 107's reading:
      - ADNI's rise on subsets does not point to a soft edge: soft-edged contents fall on subsets in every condition
        here. In synthetic codes only strongly folded content rises, and only at 64 units. What makes 16–32-unit codes
        rise is open.
      - Part of ADNI's rise with the code's width could be narrow codes compressing a fixed content, which R2 shows
        directly. Random features compress more than trained encoders: the main bank lost about 0.8 at 8 units against
        32 (D/W .875). So how much of ADNI's 2.8 this explains is open.

