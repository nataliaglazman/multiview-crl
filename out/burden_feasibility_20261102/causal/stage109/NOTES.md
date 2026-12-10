# Stage 109: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4901–4979 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 109: does ADNI's TwoNN level off in wider codes? (48 and 64 units; rules written 2 Dec about 11:15, before it is submitted or any of its results exist; the user asked for it)

- **Why.** TwoNN reads ADNI at 8.3 / 10.0 / 9.8 / 11.1 from 16- to 32-unit codes (stage 107). In bank-like synthetic
  codes those readings are true widths of about 7.6 / 9.7 / 9.5 / 10.8 (stage 108). Whether the rise levels off is
  open. Stage 108 says wider codes can tell a ceiling from growth: TwoNN sees a true rise from 12 to 16 as 2.1–4.8,
  and widening a code from 32 to 64 units alone adds −0.01 to +1.10 at a true width of 12.
- **What runs.**
  - Stage 90's recipe at 48 and 64 units: C3's flags with `--content-units` 48 or 64, `warm.py … cold 20000 2000`.
    Three seeds (42, 1, 2) per width, side by side in one A100 job per width: `burden-s109-c48` and
    `burden-s109-c64`. Runs `adni_codebatch_predict1_c{48,64}_20k_s*` in `adni/runs` and `adni/logs`. About 4.5–5.5
    hours each, the two in parallel.
  - In the same job: each code exported with `stage90/adni_width.py export`, as stage 90 did. Then TwoNN with stage
    107's `adni_purepy.py`, imported unchanged: the same 1,412 same-visit subjects (1,016 fitting, 396 reading), with
    Levina–Bickel, the noise ratio and TwoNN on a half, a quarter and an eighth of the subjects. No charts.
  - The exports stay in `adni/stage109/`. Only the aggregate reports come back.
- **Rule W**, on the median TwoNN over seeds at each width, against stage 107's 32-unit median (11.08):
  - **Levels off** if the 48- and 64-unit medians both lie within 1.2 of it (9.88–12.28).
  - **Keeps growing** if the 64-unit median is at least 3 above it (14.08 or more) and the 48-unit median is above it.
  - Otherwise unresolved.
  - A width counts only if at least 2 of its 3 codes train and score; otherwise the rule is incomplete.
  - Why 1.2 and 3: from 32 to 64 units the width effect alone is at most 1.1 at a true width of 12 (stage 108), and a
    true rise of about 4 shows as 2.1–4.8 plus that effect. ADNI's seeds spread by 1–1.8 within a width, so a median
    of three is good to about ±0.7.
- **Described.** Every code's TwoNN, Levina–Bickel, noise ratio and subset readings (a reading that falls on subsets
  would point to noise); the series from 16 to 64 units; each run's training time.
- **Expectation** (confidence low): unresolved, leaning towards growth. Continuing the 20–32-unit slope (about 0.09
  per unit) gives about 12.5 at 48 units and 14 at 64. The subset readings do not fall, as at 16–32 units.
- **Scripts** (`causal/stage109/`): `job_s109.sh` (inside Run:ai, `UNITS=48` or `64`); `adni_twonn.py` (the scoring
  and the read, standard library only); `submit_s109.sh` (PC: read-only checks, copies with checksums, submits both
  jobs); `wait_s109.sh` (PC: watches the logs, copies back aggregates only).
- **Submitted 2 Dec 11:19** (the user's OK: "let's try training the wider codes"; they renewed the Run:ai login).
  Before submitting: the three tests passed, and every read-only check passed. The cluster's `stage90/adni_width.py`
  is 04369a9e05ec and its `stage107/adni_purepy.py` is ce1c901f4d23, both the PC's. The anchor table is
  9b483b2b54c1. The copies in `stage109/` are `job_s109.sh` a880833b0faa and `adni_twonn.py` 89f2e18cba47.
  Both jobs were Pending at 11:20 (low priority, preemptible). `wait_s109.sh` is watching from the PC. Read with
  `python3 causal/stage109/adni_twonn.py read causal/stage109/twonn_c48.json causal/stage109/twonn_c64.json
  --reference causal/stage107/adni/r3.json --summary causal/stage109/summary.txt`.
- **Finished.** All six runs trained, three side by side per A100: 48 units from 11:29 to 13:34 (2 h 05 min), 64
  units from 11:30 to 14:58 (3 h 28 min). Exports took 2–4 minutes, and TwoNN about 20 seconds per width. The
  watcher copied back only the aggregates (`twonn_c48.json`, `twonn_c64.json`, the TwoNN, job and training logs). A
  second watcher that another session started at 14:02 was stopped at once and copied nothing.
- **Read 2 Dec about 15:10 (item 87; `causal/stage109/summary.txt`): rule W keeps growing.**
  - The median TwoNN is **13.75 at 48 units and 14.65 at 64**, against 11.08 at 32: the 64-unit median is 3.57
    above it (at least 3 needed), and the 48-unit median is above it.
  - Series of medians, 16 / 20 / 24 / 32 / 48 / 64 units: 8.27 / 9.99 / 9.83 / 11.08 / 13.75 / 14.65.
  - Per code, TwoNN (a half / a quarter / an eighth of the subjects) | Levina–Bickel | noise ratio:
    - 48 units: s42 11.80 (12.56 / 12.87 / 12.45) | 12.30 | .033; s1 13.75 (14.24 / 14.90 / 13.56) | 13.96 | .037;
      s2 15.31 (16.00 / 16.37 / 15.14) | 15.53 | .040.
    - 64 units: s42 14.65 (15.86 / 16.52 / 15.11) | 16.01 | .041; s1 14.43 (15.13 / 15.77 / 15.17) | 14.99 | .039;
      s2 15.18 (15.79 / 16.99 / 15.35) | 15.55 | .048.
    - The same 1,412 subjects throughout (1,016 fitting, 396 reading).
  - Described:
    - Levina–Bickel agrees (12.3–16.0).
    - Subsets: the half and the quarter read 0.5–1.9 higher than all subjects, and the eighth −0.2 to +0.7. At
      16–32 units those were 0.0–1.7 and −0.4 to +0.8. No code falls on the half or the quarter, so nothing points
      to noise.
    - The noise ratio rises with the width (.018–.034 at 16–32 units, .033–.048 here) but stays small.
    - The 48-unit seeds spread widely (11.80–15.31); the 64-unit seeds agree (14.43–15.18).
    - The step from 48 to 64 units (+0.90) is much smaller than the one from 32 to 48 (+2.67).
  - Described, post hoc (stage 108's calibration, not in the rules): on its bank-like conditions:
    - The 64-unit median corresponds to a true width of about 14.3 (W = 64 conditions; 12.9–17.5).
    - The 32-unit median corresponds to about 11.3 (W = 32 conditions; 10.1–13.2).
    - The 48-unit median corresponds to 13.4 (W = 64) to 14.5 (W = 32).
    - So the rise is not the code's width alone: the 64-unit codes hold about three more dimensions of shared
      variation than the 32-unit codes.
  - **Expectation** (unresolved, leaning towards growth; about 12.5 at 48 and 14 at 64; subsets do not fall):
    **the verdict wrong** (it crossed into "keeps growing"). The direction and the 64-unit level are about right; the
    48-unit level is higher than expected. Subsets right.
  - **Reading.** ADNI's shared content, as these codes see it, has no width that levels off by 64 units. TwoNN rises
    from about 8 at 16 units to about 15 at 64 (about 14 after calibration).
    - A slowing near 14–15 between 48 and 64 units is possible, given the small last step and the 48-unit spread,
      but not shown.
    - The anatomy FreeSurfer measures needs 8–12 units (stage 105). So the extra dimensions are beyond it. Stage 106
      found that the 16–32-unit codes' shared directions are not the scanner; the 48- and 64-unit codes were not
      audited.
    - What the extra dimensions are stays open: finer anatomy, or session-level effects both scans share.
    - **(Withdrawn in part 10 Dec: "no further ADNI width stage" is out of date. Stages 113, 114 and 127 trained
      wider codes after this read. The calibrated width plateaus at about 17 between 256 and 512 units (stage 127),
      about 2 lower at ADNI's own noise (stage 114's correction). So very wide codes do give a measured width.)** For
      the paper: ADNI's width is a stated tolerance, checked against the FreeSurfer anchors, with this series as the
      sensitivity analysis. No further ADNI width stage is planned before 22 Jan.

