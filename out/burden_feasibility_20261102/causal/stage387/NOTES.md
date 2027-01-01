# Stage 387: is a faint factor kept because it is needed? (drawn landscapes)

The rules are in RULES.md (sha256 in rules.sha256, frozen 2026-12-28 09:02:23 GMT, before any code or result). This file says how they are carried out.
Written 2026-12-28 09:06:15 GMT, after checks 2 and 3 and a rehearsal (seeds 101 and 102, 1,000 steps, thrown away), before any run of the test.

- scenes332.py, train332.py and read332.py are byte copies. scenes387.py redraws own parts for the second picture (stream [387, kind, seed, pool]) and runs the graph forward. ALL-11 gets
  stage 332's scenes number for number, so with the same seeds, card and code ALL-11 should repeat stage 341's runs exactly. **Check 1 then tests the copy; it is not a new sample of runs.**
- run387.py trains the ten seeds of a setting side by side with train332.train; only the steps at which codes are saved and the units differ.
- Checks 2 and 3 (out/scenes.json): 20,000 scenes for the numbers; the straight-line reader is a ridge fitted on 10,000 second pictures of each kind and scored on 10,000 others.
  It is fitted on FOUR against ALL from different streams. As a control it must notice the faint factor drawn at x 0.1 instead of x 0.05.
- Right scene of 32 and held-out loss: 620 random groups of 32 held-out scenes, both directions averaged (loss: summed, as in training).
- First kept step: "never" is tied at the last rank. The exact Mann-Whitney test handles ties by going through all 184,756 ways to split the 20 runs (two-sided: rank sum at least as far from its mean).
  "Earlier" also needs the lower mean rank in FOUR.
- Bias: 100 made-up studies per factor. m = the own part of the faint factor as drawn in that look, standardised; treatment with probability .1 + .8/(1+exp(-m)); outcome m + treatment + noise of SD 1.
  Estimator: that of stages 303 and 341 (estimate_ate, kernel learner, clip .025, five folds). Bias = mean of (estimate - 1) over studies; the median over runs is quoted. Same studies for all settings and runs of a look where the drawn values are the same.
  If 100 studies are too slow, the number of studies is lowered before any bias is seen, and that is written here.
- Order: ALL-11 disc, ALL-11 stripes, (check 1), FOUR-11, FOUR-7. The script stops at 60 minutes.

## Result (2026-12-28 10:14:22 GMT)
**Verdict by the rules: shown** (out/result.txt, out/runs.csv). All checks pass. p = 1.1e-05 (disc) and 2.2e-05 (stripes), the same for FOUR-11 and FOUR-7. At 20,000 steps the settings barely differ (0, 1, 0 and 0, 0, 0 of 10);
the difference comes by step 30,000 (40,000 for one seed of the stripes). ALL-11 repeats stage 341's reads within .001 (the codes themselves differ slightly from rounding on the card).
Scheduling, not in the first plan: the last four settings trained two side by side (rest387.py) and were read on the processor, to stay inside the hour (09:06:15 to 09:54:23 GMT).
