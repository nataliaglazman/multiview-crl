# Stage 113: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5296–5380 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 113: does ADNI's shared width level off at 96 or 128 units? (rules written 2 Dec about 16:35, before its calibration, runs or results; the user asked for it: "i think we should try a wider run to see if adni levels off")

- **Why.** Stage 109 found that TwoNN keeps growing to 64 units: 14.65, about a true 14 by stage 108's calibration.
  But the last step was small: +0.90 from 48 to 64 units, against +2.67 from 32 to 48. So whether it levels off is
  still open. The code's width alone moves TwoNN, and with ADNI's 1,412 subjects TwoNN reads low at larger widths.
  Stage 108 calibrated both only for 32–64 units and true widths 7–24, so this stage calibrates its own widths
  first. multiview-crl-62 suggested the same. Session multiview-crl-e0.
- **Part C, the calibration** (PC, numpy only, no ADNI data; it runs before the jobs are submitted):
  - Stage 108's synthetic codes and protocol are imported unchanged from `twonn_calibration.py` (`codes`, `measure`,
    `inverse`, n = 1,412 with 1,016 fitting).
  - Its seven bank-like (law, σ, noise) conditions, at W = 32, 64, 96 and 128 and true widths D = 10, 12, 14, 16,
    18, 20, 24, 28 and 32, with ten draws each.
  - For each condition and W, the mean TwoNN over draws traces a curve against D. ADNI's median at a width W maps to
    the D where that curve reaches it. **T_W is the median of those D over the seven conditions.**
- **Part A, the runs:** stage 109's design at 96 and 128 units.
  - Stage 90's C3 recipe with `--content-units` 96 or 128, seeds 42, 1 and 2 side by side in one A100 job per width
    (`burden-s113-c96`, `burden-s113-c128`), runs `adni_codebatch_predict1_c{96,128}_20k_s*`.
  - Each code is exported with `stage90/adni_width.py`. TwoNN runs through the cluster's `stage109/adni_twonn.py`,
    unchanged, on stage 109's 1,412 same-visit subjects.
  - Exports stay on the cluster; only aggregates come back.
- **Rule V,** on the calibrated widths, with T_64 from stage 109's 64-unit median (14.65) on this stage's
  calibration:
  - **Readable** only if TwoNN still sees growth at 128 units: in every bank-like condition, the W = 128 curve rises
    by at least 1.5 from D = 16 to D = 20. Otherwise rule V is described only, since a plateau could be the
    estimator saturating.
  - **Levels off** if T_96 and T_128 both lie within 1.5 of T_64.
  - **Keeps growing** if T_128 is at least 3 above T_64 and T_96 is above T_64.
  - Otherwise unresolved.
  - A width counts only if at least 2 of its 3 codes train and score. A median past the D = 32 curve counts as
    T above 32.
  - Why 1.5 and 3: ADNI's seeds spread within a width (48 units 11.8–15.3, 64 units 14.4–15.2), so a median of three
    is good to about ±0.7 in TwoNN and about ±1 in calibrated width. A rise of 3 is clearly past that.
- **Described:**
  - every code's TwoNN, Levina–Bickel, noise ratio and subset readings;
  - the series of raw medians and of calibrated widths from 16 to 128 units;
  - the raw medians against 64's, read by stage 109's thresholds (within 1.2: levels off; 3 or more above: keeps
    growing);
  - the training times.
- **Expectation** (confidence low): raw medians about 15.5 at 96 and 16.5 at 128, of which the width effect is most
  or all. T_128 − T_64 between 0 and 2, so it levels off or is unresolved, leaning towards levels off.
- **Cost:** two A100 jobs side by side. Stage 109 took 2 h 05 at 48 units and 3 h 28 at 64; at 96–128 units, about
  5–7 hours.
- **Files** (`causal/stage113/`): `calibration.py` (part C and rule V's read) and its tests; `job_s113.sh`,
  `submit_s113.sh` and `wait_s113.sh`, adapted from stage 109's.
- **Amended about 16:36, before part C's real run:** D = 7 added to the calibration's widths. The one-draw plumbing
  check put the 32-unit reading (described only) below one condition's D = 10 point.
- **Part C read 16:37, before any run** (`calibration.json`, `calibration_before_runs.txt`; 10 draws, about 1 minute):
  - **Readable:** every W = 128 curve rises 2.53–5.10 from D = 16 to 20.
  - **The width alone,** at D = 14–18: 64 → 96 units −.13 to +.93; 64 → 128 units +.11 to +1.37 (32 → 64: +.58 to
    +3.40).
  - **T_32 = 11.14 and T_64 = 14.24.** So "levels off" means T_96 and T_128 within 12.74–15.74, and "keeps growing"
    means T_128 at least 17.24 with T_96 above 14.24.
- **Submitted 2 Dec 16:38** as `burden-s113-c96` and `burden-s113-c128` (the user's request, about 16:30). 5 tests
  passed. Every read-only check passed:
  - `adni_width.py` 04369a9e05ec, `adni_purepy.py` ce1c901f4d23 and `adni_twonn.py` 89f2e18cba47 are the PC's;
  - the table is 9b483b2b54c1;
  - every run name is new.
  - The cluster's copy of `job_s113.sh` is 41911740ebee.
  - `wait_s113.sh` watches from the PC, copies back aggregates (each checked for subject IDs) and writes
    `summary.txt`.
- **Read 2 Dec about 22:15** (`causal/stage113/summary.txt`): **rule V levels off, at the edge.** All 6 codes
  trained and scored with no tracebacks. The jobs queued behind stage 111's GPUs, then ran 17:42–19:56 (c96) and
  17:47–22:10 (c128).
  - **Readable:** yes (part C).
  - **Calibrated widths:** T_96 = 15.11 and T_128 = 15.65, against T_64 = 14.24 (T_32 = 11.14). So T_96 − T_64 =
    +0.87 and T_128 − T_64 = +1.41, both within 1.5. Each of the seven conditions puts the 64 → 128 rise at +1.1 to
    +1.9; three of them are at 1.5 or more.
  - Each 32 units adds less: +3.10 (32 → 64), +0.87 (64 → 96), +0.54 (96 → 128).
  - **Raw TwoNN** (seeds 42 / 1 / 2): 14.90 / 15.82 / 17.92 at 96 units and 15.50 / 16.63 / 17.67 at 128 (medians
    15.82 and 16.63). Within a width the seeds spread by 2–3, more than the rise.
  - **By seed** (post hoc; each seed's 64-unit code from stage 109, on this calibration): T_64 / T_96 / T_128 are
    14.24 / 14.46 / 14.78 (seed 42), 14.05 / 15.11 / 15.65 (seed 1) and 14.71 / 16.86 / 16.52 (seed 2). The 64 → 128
    rises are +0.54, +1.60 and +1.81: two seeds sit just past the 1.5 limit, none near the 3 of "keeps growing".
  - **Described:**
    - By stage 109's thresholds on the raw medians: unresolved (+1.17 at 96, +1.98 at 128). The calibration puts
      up to 1.37 of a 64 → 128 rise on the code's width alone.
    - Raw series from 16 units: 8.27 / 9.99 / 9.83 / 11.08 / 13.75 / 14.65 / 15.82 / 16.63.
    - Levina–Bickel 16.7–19.4. Noise ratio .049–.063 (64 units: .039–.048).
    - Subsets read higher than the full set, as at 64 units (a half 16.5–19.3, a quarter 17.3–20.8).
    - Training, three seeds side by side: c96 2 h 11, c128 4 h 21.
  - **Expectation** (raw about 15.5 and 16.5; T_128 − T_64 between 0 and 2, leaning levels off): held.
  - **Reading.** ADNI's calibrated width slows to about 15–16 by 128 units (seeds 14.8–16.5). Growth fell from
    about 3 per 32 units (32 → 64) to about 0.5–1. Whether it stops cannot be told at a seed spread of 2–3. For the
    paper, the sensitivity series behind the stated tolerance (section 1, stage 109) now ends in this slowdown.

