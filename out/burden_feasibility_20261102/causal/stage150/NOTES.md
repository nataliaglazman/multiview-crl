# Stage 150: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9642–9671 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 150: what dimensionality does TwoNN estimate from 2 mm ADNI codes at matched code widths? (rules written 7 Dec about 16:06, before any new runs; widths and seeds chosen by the user)

- **Question.** Does the 2 mm code's TwoNN estimate differ from the 3 mm estimate at the same code width, and how does
  the 2 mm estimate change as the code widens?
- **2 mm runs.** Stage 131's recipe and trainer on `adni/bank_n4_96`: widths 16, 32, 64, 128, 512 and 1024; seeds
  42, 1 and 2; 20,000 steps; code batches; `--jitter 3` (6 mm shift) and 3-degree rotations. One A100 job per
  width-seed (18 jobs) to avoid running multiple 96³ training processes on one GPU.
- **3 mm references.** Existing matched-seed results at widths 16, 32, 64, 128 and 512 are reused. The user chose
  not to train a new 3 mm 1024-unit model, so 1024 is a 2 mm-only extension, not a resolution comparison.
- **Scoring.** Stage 109's `adni_twonn.py`, unchanged, on the same 1,412 same-visit subjects. It standardizes each
  view using the training split, averages T1 and FLAIR codes per subject, and reports TwoNN, Levina–Bickel, the
  view-disagreement ratio and subset checks. Per-subject codes and IDs stay on the cluster; only aggregate JSONs
  return.
- **Calibration.** After scoring, reuse stage 108's synthetic bank-like generator at each tested code width. Use the
  four distinct bank-like law/curvature settings, dimensions 7–40 (not above the code width), ten draws per
  dimension, and the measured median view-disagreement ratio for that resolution-width group. Report raw TwoNN
  alongside each seed's calibrated estimate and its calibration range. The 1024-width plateau rule is described
  only if every synthetic 1024-unit curve rises by at least 1.5 between dimensions 16 and 20.
- **Rules.**
  - At least 2 of 3 runs are required at a width; otherwise it is incomplete.
  - At common widths, 2 mm is **higher** only if the median calibrated difference is at least +1.5 and all three
    matched-seed differences are positive; **lower** is the symmetric rule. **No material shift** requires a median
    difference within ±0.5 and all three absolute differences at most 1.5. Otherwise unresolved.
  - At 2 mm, 512 to 1024 **levels off** if the calibrated median increase is within ±1.5; **keeps growing** if it is
    at least +3; otherwise unresolved. If the calibration readability check fails or an estimate lies outside its
    calibrated range, this comparison is not resolved.
- **Execution.** `causal/stage150/submit_s150.sh` checks dependencies and existing names before submitting.
  The 18 jobs were submitted on 7 Dec; all 18 were confirmed individually with Run:ai `describe` after the list
  command omitted some entries. `wait_s150.sh` retrieves aggregate reports only and makes `out/summary.txt`.

### Stage 150: read 11 Dec about 10:50

Read by a desktop session at another session's request (`out/summary.txt`, `out/calibration_s150.json`). No
expectation had been written.

- **The runs.** 15 of 18 finished, between 7 Dec 22:21 and 8 Dec 10:33. Each logged DONE at step 20,000. The
  recalibrated cross-view top-1 at step 20,000 is .938–.985 (3 mm at 512 units: .945–.975).
  - The three 16-unit jobs are gone from Run:ai ("workload not found"). Seed 1 stopped at step 50 (7 Dec 16:20).
    Seeds 42 and 2 left no log. Who stopped them is not recorded. Nothing was rerun.
- **Retrieval.** `wait_s150.sh` counted only jobs Run:ai still knows as finished, so it would have waited 72 hours
  for the deleted ones. Fixed 11 Dec, before the read: a job Run:ai no longer knows now counts as finished. No rule
  changed. The 15 aggregate files (counts, TwoNN, Levina–Bickel, noise ratio, subset readings; about 380 bytes each,
  no subject IDs) are in `out/`. Each covers the same 1,412 subjects (1,016 fit, 396 read) as the 3 mm reports.
- **The table.** Seeds 42 / 1 / 2. Each group is calibrated at its own median measured noise ratio (the views'
  disagreement). "out" is below the calibrated range.

| width | noise ratio 2 mm / 3 mm | raw TwoNN 2 mm | raw TwoNN 3 mm | calibrated 2 mm | calibrated 3 mm | calibrated 2 mm − 3 mm (median) | rule |
|---|---|---|---|---|---|---|---|
| 16 | – / .019 | – | 8.27 / 8.26 / 9.18 | – | out / out / 9.45 | – | incomplete (0 of 3) |
| 32 | .040 / .026 | 14.26 / 15.07 / 16.00 | 11.08 / 11.63 / 10.25 | 14.43 / 15.86 / 17.64 | 10.04 / 10.78 / 9.15 | +4.39 / +5.08 / +8.49 (+5.08) | higher at 2 mm |
| 64 | .064 / .041 | 18.35 / 18.39 / 17.57 | 14.65 / 14.43 / 15.18 | 16.38 / 16.43 / 15.32 | 12.81 / 12.54 / 13.47 | +3.57 / +3.89 / +1.85 (+3.57) | higher at 2 mm |
| 128 | .079 / .060 | 18.92 / 19.44 / 19.84 | 15.50 / 16.63 / 17.67 | 15.12 / 15.61 / 15.97 | 12.11 / 13.40 / 14.57 | +3.01 / +2.20 / +1.40 (+2.20) | higher at 2 mm |
| 512 | .084 / .073 | 20.12 / 20.89 / 19.27 | 18.36 / 18.53 / 19.48 | 15.32 / 16.02 / 14.54 | 14.09 / 14.28 / 15.40 | +1.23 / +1.75 / −0.85 (+1.23) | unresolved |
| 1024 | .078 / – | 19.81 / 19.93 / 19.70 | – | 15.12 / 15.25 / 15.01 | – | – | no 3 mm comparator |

- **Rule, 2 mm against 3 mm.** 2 mm is **higher** at 32, 64 and 128 units: medians +5.08, +3.57 and +2.20, every
  seed above 0. At 512 it is **unresolved**: the median is +1.23 and seed 2 is −0.85. At 16 it is **incomplete**. No
  width shows "no material shift".
- **Rule, 512 → 1024 units at 2 mm: levels off.** By seed −0.19, −0.77 and +0.47; median −0.19. The check passes:
  every 1024-unit curve rises 2.90–5.20 from D = 16 to D = 20. Every estimate is inside its calibrated range.
- **Described.**
  - The calibration's range: the four (law, sigma) conditions read 13.6–17.5 for the 2 mm 1024-unit codes and
    13.1–17.7 for the 3 mm 512-unit codes. The rules read the median over the conditions.
  - The 32-unit calibration fails the readability check the rules apply at 1024 units: one condition rises only
    1.07 (2 mm noise) or 1.15 (3 mm noise) from D = 16 to 20. So the size of the 32-unit gap is loose. The raw
    differences point the same way (+3.18 to +5.74).
  - At 16 units, two of the three 3 mm codes read below the D = 7 curve in one condition. A 16-unit rerun at 2 mm
    could not resolve that comparison.
  - The noise ratio is higher at 2 mm at every common width (.040 against .026 at 32 units; .084 against .073 at
    512). It grows with width at both resolutions. The calibration takes it into account.
  - Subsets: 2 mm TwoNN does not fall as the subset shrinks (for example 20.12 / 22.39 / 24.28 / 22.44 at 512
    units, seed 42), as at 3 mm. So view noise shows no sign of inflating it.
  - Levina–Bickel at 2 mm: 15.2–16.5 at 32 units, 19.5–21.1 at 64, 22.3–23.1 from 128 units on.
  - Cross-check: the 3 mm 128-unit codes calibrate to 12.11 / 13.40 / 14.57 here, against 12.28 / 13.54 / 14.64 in
    stage 114's noise check (`causal/stage114/noise_sensitivity.txt`, code audit item 3) at the same noise.
  - Stage 157's notes (8 Dec about 12:30) already told the user "about 15–16 from 64 units up" for 2 mm. That
    reading was never recorded here. It matches.
- **Reading.** At 2 mm the calibrated width is about 15–16 at every width from 32 to 1024 units, and ends at 15.12
  (seeds 15.01–15.25). At 3 mm, calibrated the same way, it rises from 10.0 at 32 units to 14.3 at 512. Stage 127's
  "plateau at about 17" holds only under its calibration's view noise (.000–.025 as drawn). ADNI's codes measure
  .04–.08 from 64 units. At the measured noise, 3 mm levels off at about 14 (14.24 at 256 units in the noise check,
  14.28 at 512 here). 2 mm reads 2–5 higher than 3 mm at 32–128 units; at 512 the two are about 1 apart
  (unresolved).
- **Misses.** No expectation was written. The 16-unit width is incomplete. The results sat on the cluster for three
  days before anyone read them.

- **Post hoc (16 Dec, described; not a rule).** The 1,412 subjects this stage reads (stage 107's `adni_purepy.py`, as
  every ADNI TwoNN since stage 107) are 1,016 training-split subjects and 396 held out, read together. Stage 188 (11 Dec)
  later found the codes memorise their training subjects (whole-code T1–FLAIR agreement .96 there, .81 on new ones).
  - `posthoc150_memo_twonn.py` (synthetic only; log `posthoc150_memo_twonn.log`): stage 108's generator plus a
    per-subject fingerprint both views share on training rows and draw apart on new rows, 15% of code variance. The
    pooled TwoNN rises by 2–4 (true width 8: 8.65 → 10.31–12.41 at 32 units; 12: 12.60 → 14.56–15.95), while the
    noise ratio rises only to .04–.05, inside what this stage measured on ADNI (.04–.08).
  - So the readings above may run high. The test is TwoNN on held-out and training subjects read apart (not run).
  - HANDOFF finding 9 and CLAIMS A1 now cite this stage's reading with this caveat (the user: "Correct them").
