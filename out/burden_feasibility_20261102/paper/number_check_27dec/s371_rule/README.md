# Stage 371: is the bias of a single brain measure what the rule says?

27 Dec 2026. The rule: bias left = bias with nothing adjusted x (1 - R2).

- `avg.json`: averages per brain measure only, **nothing per person**. For each code and scan (`T1`, `FLAIR`, `side` = both scans side by side; code `X` is the shuffled-people control) and each of the
  253 measures: bias with nothing adjusted; 1 - R2; bias with the usual adjustment; bias with the gentler adjustment. The last three have one number per run (three, or one for W16, Ap and PC64).
- `calc.py`: every number below and the full tables. `python calc.py`; it also reads `causal/stage371/out/result.json` and `measures371.json`. It is the script first run in `/tmp`, with the paths changed and the last block (the rows below) added.
- **Source:** stage 371's part files on the cluster, `adni/stage371/parts/bias_*.npz`, full-sample values only (not the 1,000 resamples), read over ssh without a job.
- **Check:** they repeat `causal/stage371/out/result.json` (gentler bias, R2, the saved errors of the rule on the 169 measures) to within 1e-15.
- **How:** one scan = T1 and FLAIR averaged; each value is the middle of the runs; R2 is always the usual reader's (cross-validated penalties), also beside the gentler adjustment, for which no R2 is saved.

## Rows the paper quotes (recomputed from `avg.json`; all match)

- **Hippocampus volume, left and right averaged, one scan, usual adjustment, 1 mm:** nothing adjusted .67 (.6723). Whole-brain contrastive (R1e) found .38, rule .33 (.3795, .3307). 16 regions (F16) found .35, rule .32 (.3481, .3185).
- **All 253 measures, all 12 codes, one scan and both, usual adjustment:** mean absolute error .013 to .027; off by more than .06 for at most 11 measures; largest .104 (fourth ventricle, F16, one scan).
- **Hippocampus volume, each side, usual adjustment, all 12 codes, one scan and both:** +.011 to +.057 above the rule.
- **Gentler adjustment, all 253, all 12 codes, one scan and both:** mean absolute error .023 to .058; the bias found is below the rule for at least 250 of the 253 measures in every code.
