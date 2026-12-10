# Stage 127: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6920–6973 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 127: does ADNI's calibrated width stop growing between 256 and 512 units? (rules written 4 Dec about 15:20, before its calibration, run or results; the user asked "can we run the contrastive model at more units", then chose "first use more directions, and then also train wider than 256")

- **Why.** Stage 114 read "levels off" by rule X (T_256 = 16.78 against T_128 = 15.65, +1.13), but the calibrated
  width still gains about 1.1 per doubling, the same in all three seeds from 64 to 256 units. One more doubling shows
  whether the gain shrinks.
- **Part C, the calibration** (PC, numpy only, no ADNI data; it runs before the job is submitted):
  `calibration_512.py`, stage 114's `calibration_256.py` with the width moved up. Stage 114's `calibration.json` is
  copied unchanged (W = 32–256). W = 512 is drawn with stage 108's codes and protocol in the same seven bank-like
  conditions, at D = 7 … 32, ten draws each.
- **Part R, the run:** stage 114's job one width up (`job_s127.sh`, stage 114's with only its names and width
  changed). Stage 90's recipe at 512 units, seeds 42, 1 and 2 side by side on one A100, then each code exported with
  `stage90/adni_width.py` and TwoNN scored with stage 109's `adni_twonn.py`, unchanged. Exports stay on the cluster.
- **Rule Y** (rule X's thresholds), on the calibrated widths, against T_256 = 16.78:
  - **readable** only if TwoNN still sees growth at 512 units: every condition's W = 512 curve rises by at least 1.5
    from D = 16 to D = 20. Otherwise rule Y is described only;
  - **levels off** if |T_512 − T_256| ≤ 1.5; **keeps growing** if T_512 − T_256 ≥ 3.0; otherwise unresolved;
  - the width counts only if at least 2 of its 3 codes train and score.
- **Described:**
  - every code's TwoNN, Levina–Bickel, noise ratio and subset readings;
  - the raw and calibrated series from 32 to 512 units;
  - each seed's calibrated width at 64, 256 and 512 units, and its rises;
  - the raw median against 256's 18.07 (stage 109's thresholds);
  - training quality at step 20,000 (the recalibrated cross-view top-1).
- **Expectation** (confidence low): the gain per doubling keeps shrinking slowly. T_512 about 17.5–18.2 (+0.7 to
  +1.4), so levels off by the rule, still not flat. Raw median about 19–19.5.
- **Run:** one A100 job, `burden-s127-c512`, three seeds side by side, about 3 hours (stage 114: 2 h 20 at 256 units).
  It may queue behind stage 123's A100 jobs until about 15:40. Only aggregates come back.
- **Part C read 4 Dec 15:16, before the run** (`causal/stage127/calibration.json`, `calibration_before_run.txt`; about
  a minute on the PC).
  - **Readable:** every W = 512 curve rises 3.09–5.35 from D = 16 to 20.
  - The width alone, 256 → 512 units, moves TwoNN by −0.37 to +0.51 at D = 14–18.
  - The 32–256 widths reproduce stage 114 (T_256 = 16.78). `test_calibration_512.py` passed (6 tests).
- **Submitted 4 Dec 15:17** as `burden-s127-c512` (`job_s127.sh` ad5bd07a57fb).
  - `DRY=1 submit_s127.sh` passed every check.
  - Its first try stopped on `adni_width.py`: the PC's working copy has uncommitted edits by another tool. The check
    now pins the cluster's copy to the committed version, 04369a9e05ec, which stage 114 used.
  - `wait_s127.sh` polls every 10 minutes, then reads rule Y into `causal/stage127/summary.txt`.
- **Read 4 Dec 20:10** (`causal/stage127/summary.txt`). The job queued until 15:42, trained until 19:56 (3 of 3
  seeds), exported 19:58, and finished 19:59. **Rule Y: levels off.**
  - **Raw TwoNN at 512 units:** 18.36, 18.53 and 19.48 (seeds 42, 1, 2; median 18.53), against 18.07 at 256 (+0.46).
    Levina–Bickel 20.5–21.9; noise ratio .071–.082.
  - **Calibrated:** T_512 = 17.01 against T_256 = 16.78, so +0.24 (conditions 15.5–21.6).
    - The series is 11.14 / 14.24 / 15.11 / 15.65 / 16.78 / 17.01 at 32 / 64 / 96 / 128 / 256 / 512 units.
    - The gain per doubling is 3.10, 1.41, 1.13, then 0.24.
  - **By seed** (64 / 256 / 512): 14.24 / 16.78 / 16.87, 14.05 / 16.52 / 17.01, 14.71 / 17.22 / 17.86. The rises
    from 256 to 512 are +0.09, +0.49 and +0.65, against +2.0, +0.87 and +0.70 from 128 to 256.
  - **Training quality** (step 20,000): recalibrated cross-view top-1 .958 / .975 / .945, like the 256-unit codes'
    (.967 for seed 42).
  - **Expectation:** levels off right. The size wrong: +0.24, not +0.7 to +1.4. The raw median is 18.53, not
    19–19.5.
  - **Reading.** ADNI's calibrated shared width plateaus at about 17 between 256 and 512 units: the gain per
    doubling falls from about 1.1 to 0.2, in all three seeds. Earlier rules read "levels off" while the width was
    still growing; this one shows it stopping.

