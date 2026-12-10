# Stage 114: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5381–5505 of `HANDOFF_archive_20261210.md`).
It holds Stage 114, Stage 114 follow-up.
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 114: does ADNI's calibrated width stop growing between 128 and 256 units? (rules written 3 Dec about 10:15, before its calibration, run or results; the user asked for it: "let's try one with a bigger size")

- **Why.** Stage 113 found that ADNI's calibrated width levels off by rule V, but only just: T_128 − T_64 = +1.41,
  against the limit of 1.5. By seed the rises are +0.54, +1.60 and +1.81, and each 32 units still adds 0.5–0.9. A code
  twice as wide separates a stop (T_256 near T_128) from a slow climb: at 0.5 per 32 units, T_256 would be about 2
  above T_128. I had said more widths would not settle it while the seeds spread by 2–3; the user chose to try one.
  Session multiview-crl-e0.
- **Part C, the calibration** (PC, numpy only, no ADNI data; it runs before the job is submitted):
  - Stage 113's `calibration.json` is copied unchanged, so W = 32–128 keep their draws and values (T_64 = 14.24,
    T_96 = 15.11, T_128 = 15.65).
  - W = 256 is drawn with stage 108's codes and protocol (`twonn_calibration.py`, through stage 113's module,
    unchanged), in the same seven bank-like conditions, at D = 7–32, ten draws each.
  - T_256 is the median over the conditions of the D where each condition's W = 256 curve reaches ADNI's 256-unit
    median.
- **Part A, the run:** stage 113's design at 256 units.
  - C3's recipe with `--content-units 256`; seeds 42, 1 and 2 side by side in one A100 job (`burden-s114-c256`); runs
    `adni_codebatch_predict1_c256_20k_s*`.
  - Exported with `stage90/adni_width.py`. TwoNN runs through the cluster's `stage109/adni_twonn.py`, unchanged, on
    the same 1,412 subjects.
  - Exports stay on the cluster; only aggregates come back.
- **Rule X,** on the calibrated widths, against T_128 = 15.65:
  - **Readable** only if TwoNN still sees growth at 256 units: in every bank-like condition, the W = 256 curve rises
    by at least 1.5 from D = 16 to D = 20. Otherwise rule X is described only.
  - **Levels off** if T_256 lies within 1.5 of T_128 (14.15–17.15).
  - **Keeps growing** if T_256 is at least 3 above T_128 (18.65 or more).
  - Otherwise unresolved.
  - The width counts only if at least 2 of its 3 codes train and score. A median past the D = 32 curve counts as T
    above 32.
  - The thresholds are rule V's, for the same reason: a median of three is good to about ±1 in calibrated width.
- **Described:**
  - every code's TwoNN, Levina–Bickel, noise ratio and subset readings;
  - the series of raw medians and of calibrated widths from 16 to 256 units;
  - by seed, each seed's calibrated width at 64, 128 and 256 units, and its rises;
  - the raw median against 128's 16.63, read by stage 109's thresholds (within 1.2: levels off; 3 or more above:
    keeps growing);
  - the width alone, 128 → 256 units, at D = 14–18;
  - the training time.
- **Expectation** (confidence low): a raw median of about 17.5–18.5, with the width alone adding about 1–2. T_256
  about 16–17, so T_256 − T_128 between −0.5 and +1.5: levels off.
- **Cost:** one A100 job, three seeds side by side: about 3–6 hours (stage 113: 2 h 11 at 96 units, 4 h 21 at 128).
- **Files** (`causal/stage114/`): `calibration_256.py` (part C and rule X's read) and its tests; `job_s114.sh`,
  `submit_s114.sh` and `wait_s114.sh`, adapted from stage 113's.
- **Part C read 10:15, before the run** (`calibration.json`, `calibration_before_run.txt`; about 30 seconds):
  - **Readable:** every W = 256 curve rises 2.80–5.07 from D = 16 to 20.
  - Stage 113's widths are unchanged: a test checks the copied draws, and T_64 = 14.24 and T_128 = 15.65 again.
  - **The width alone,** at D = 14–18: 128 → 256 units −0.15 to +0.52 (64 → 128: +0.11 to +1.37). TwoNN's width
    effect flattens past 128 units, so the expectation's "about 1–2" was wrong before the run.
  - In raw TwoNN at 256 units, "levels off" (T_256 14.15–17.15) means a median of about 15.0–18.5, and "keeps
    growing" (T_256 at least 18.65) means about 20.3 or more. T_256 = T_128 is a raw 16.7, about 128 units' 16.63.
- **Submitted 3 Dec 10:16** as `burden-s114-c256` (the user's request, about 10:10). 6 tests passed. Every read-only
  check passed:
  - `adni_width.py` 04369a9e05ec, `adni_purepy.py` ce1c901f4d23 and `adni_twonn.py` 89f2e18cba47 are the PC's;
  - the table is 9b483b2b54c1;
  - the run names are new, and no other job was running or pending in the project.
  - The cluster's copy of `job_s114.sh` is d83c73d5deed.
  - `wait_s114.sh` (started 10:17) watches from the PC, copies back aggregates (each checked for subject IDs) and
    writes `summary.txt`.
- **From 10:26 Run:ai's phase reads Failed** ("There are issues with your connection to the cluster"), but the job
  runs. At 10:41–10:42 the pod `burden-s114-c256-lc74s` was Running on dgxa100-b, and all three seeds were training
  (steps 3,000–4,000 of 20,000, logs written seconds before). This is the same display fault as burden-s106 on 2 Dec,
  so it was not resubmitted when the user asked at 10:40: a second copy would duplicate the runs. Expect it about
  13:00–13:30 (the slowest seed runs at 0.48 s/step).
- **Checked again 10:55 at the user's question:** still Running, steps 5,000–6,100, logs written 10 seconds before.
- **Read 3 Dec** (`causal/stage114/summary.txt`; the job finished 12:35, and the read was reported about 15:20).
  **Rule X: levels off.** T_256 = 16.78 against T_128 = 15.65, so +1.13, within 1.5.
  - Raw TwoNN at 256 units: 18.07, 17.75, 18.62 (seeds 42, 1, 2; median 18.07). Against 128's 16.63 that is +1.43,
    unresolved by stage 109's raw thresholds (described).
  - Calibrated series: 11.14 / 14.24 / 15.11 / 15.65 / 16.78 at 32 / 64 / 96 / 128 / 256 units. The rise per doubling
    goes 3.10, 1.41, 1.13.
  - **By seed:** 128 → 256 is +2.00, +0.87 and +0.70. **64 → 256 is +2.53, +2.47 and +2.51, the same in all three
    seeds.**
  - Expectation (raw about 18, T_256 about 16–17, levels off): held. The width-alone guess of 1–2 was wrong; part C
    gave −0.15 to +0.52.
  - **Reading.** By the rule the width levels off. But it has not stopped: the calibrated width still gains about 1.1
    per doubling of the code, and the three seeds agree closely from 64 to 256. ADNI's calibrated width is about 16–17
    at 256 units. The other session's replication at seeds 201–205 (the follow-up below) tests the 128 → 256 step
    again.
  - **Training quality at 256 units** (logs, step 20,000): the recalibrated cross-view top-1 among the validation
    subjects is .967–.980 (.988–.999 among 32). See the 3 Dec training-quality entry in section 1 for every width.
  - **Described, post hoc (3 Dec about 15:50; Codex's code audit, item 3; the expectation was written in the script
    before it ran).** The calibration drew view noise ratios of 0, .005 and .025, but ADNI's codes measure .051–.063
    at 128 units and .069–.072 at 256.
    - Redrawn at each width's median ADNI noise (.0602 and .0693), in the four (law, sigma) pairs, ten draws per
      width: `causal/stage114/noise_sensitivity.py`, summary `noise_sensitivity.txt`.
    - T_128 = 13.54 and T_256 = 14.24, so +0.69. With both widths at .0602 the rise is +1.13; at .0693, +1.32. By
      seed, +1.95, +0.37 and +0.13.
    - Rule X's verdict stands under every version: levels off. The calibrated level is about 2 lower, so ADNI's width
      at 256 units reads about 14 at its own noise, against 16–17 at the calibration's.
    - The expectation held: noise raises TwoNN at a fixed width, so the widths fall, and ADNI's noise grows with the
      code's width, so the matched rise is smaller than +1.13.
    - The synthetic noise lands on target at sigma 1.5 and about .02 high at sigma .75. Stage 108's generator sets it
      before standardizing, and the original conditions overshot the same way.

### Stage 114 follow-up: fresh matched seeds and anatomy retention

- **Submitted 3 Dec with the user's go-ahead.** Run:ai accepted ten `burden-s114r-cWIDTH-sSEED`
  training jobs and three `burden-s114-chart-sSEED` jobs. The shared anchor table checksum matched Stage 114.
  At 14:37 eight training logs were advancing. The remaining 256-unit seeds 204 and 205 were pending.
  The original seed-42 chart pods exited with errors and Run:ai could not retrieve their logs.
  Submitted `burden-s114-chart-s42-retry` with a persistent attempt log. Its pod was pending at 14:42.

- **Width replication.** Train 128- and 256-unit codes with Stage 114's recipe for 20,000 steps at seeds
  201–205, on the same bank. Score on Stage 114's 1,412 subjects with its TwoNN route and frozen calibration.
  Read Rule X on the two calibrated medians once all five pairs are available. Report every paired change and a
  descriptive 95% bootstrap interval for the medians' difference, resampling whole seed pairs. Expect a rise
  within 1.5 dimensions, with some individual seeds over 1.5. An interval extending above 1.5 leaves uncertainty
  about the leveling-off threshold even if the primary point estimate meets it.
- **Anatomy retention.** Fit 14-, 17- and 20-unit charts with the Stage 90 method and five restarts on each
  of Stage 114's three original 256-unit codes. Chart fitting and direction selection use training subjects.
  For each chart compare held-out kernel R² to the 256-unit parent and to the same-width top shared directions
  of its untrained twin, as in Stage 115. Read each of Stage 105's seven adjusted targets in both views through
  its shared readout on the same-visit subjects. A width meets the retention rule when all 14 anchor-view
  readings per seed are within 0.05 R² of the parent or better, for all three seeds. An unavailable chart
  leaves that width unconfirmed. Report chart-minus-twin by anchor as context. Expect 17 and 20 to keep most
  parent readings, with 14 dropping more; whether 17 meets the all-anchor rule is open.
- **Cluster entry points.** Files are under `causal/stage114_followup/` locally. Place `job_width.sh`,
  `job_charts.sh` and `chart_retention.py` under `out/burden_feasibility_20261102/stage114_followup/`
  in the cluster checkout. Use `bash causal/stage114_followup/runai_commands.sh` from the experiment
  directory to print the ten training and three chart job commands. The jobs use the existing Stage 90,
  105, 109, 112b and 115 scripts on the cluster. The chart jobs can run independently of the new training.
- **Reading.** From each `adni/stage114_followup/cWIDTH_sSEED/` copy back only `twonn.json`, giving
  each copy a distinct name. Pass the ten files to `replication.py`. For chart jobs, collect the
  `retention.txt` files from `adni/stage114_followup/charts_sSEED/`. Apply the existing subject-ID check
  before copying aggregate reports. Chart arrays, twins and individual subject records stay on the cluster.

