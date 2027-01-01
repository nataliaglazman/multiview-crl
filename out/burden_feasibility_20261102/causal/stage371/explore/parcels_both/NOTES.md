# Exploratory, 27 Dec 2026: the parcel model (F16) with both scans, beside the 1 mm whole-brain codes

Asked for by the user (17:01 and 17:23 GMT); the small job for the averaged codes approved on a card (17:35 GMT). Described only, no rule.

- Side by side: from stage 371 Part A's saved parts (`run.sh`, `rows.txt`). Averaged: one CPU job, `burden-s371avg`, 17:37 to 17:39 GMT (`averaged371.py`, `job_averaged.sh`, `rows_averaged.txt`; log `job_averaged.log`). Rehearsal: `trial.sh`.
- Checks: R1 averaged gives back stage 313's file exactly; F16 side by side gives back Part A's within 3e-8.
- Mean R² over the 253 measures, 272 new people: F16 averaged .3006, side by side .3030; R1 averaged .2678, side by side .2499; P1t side by side .2391, averaged .2317.
- F16 averaged minus R1 averaged +.033 [+.019, +.055]; minus P1t +.062 [+.049, +.076]; averaged minus side by side -.002 [-.010, +.006].
- Clearly lower than both whole-brain codes on one row: the lateral ventricles.
- `region_plot.py` and `region_gain_plot.py` draw from `rows.txt` (F16 side by side).
