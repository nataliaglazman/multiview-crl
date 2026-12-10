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

