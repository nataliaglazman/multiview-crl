# Stage 347: code width against causal estimates

Rules written 26 Dec 2026 17:00 GMT, before any code of this stage was scored. Project thread "Check the dimensionality idea for ADNI". No training, no GPU.

**Question.** The user (26 Dec 16:55): "we need to check the idea of the dimensionality for ADNI because the Yao theory holds under the idea that we know how many latents there are. But then we also can show that the
bias/causal estimates work equally as well if the width is misspecified (if that is true) with the synthetic codes maybe". So: do the effect estimates and the causal graph hold up when the code is too narrow or too
wide, and what does that mean for ADNI, where the number of latents is unknown? The rules below come from the project's brief; the lines marked "choice" are mine, fixed here before any score.

## What was already known (so these are not fresh tests)

- Stage 99: 24 and 32 units have the same bias as 10 (.079 / .074 against .080 / .073). Stage 95: 8-unit codes that hold every factor .067 / .057, those that do not .115 / .113. Stage 304 U: the same with both scans.
  **Rules W and M therefore rest almost wholly on codes whose bias has been seen.** Only stage 74's codes at 4 to 10 units are new to the benchmark.
- Stage 74: a factor's own part (what its causes do not explain) reads .02 at worst at 4 units, .07 at 5, .08 at 6, .30 at 7, .56 at 8 (mean of 3 seeds). So 4 to 7 units are known to miss content; whether that costs the estimates is not.
- Stage 328, ADNI at 1 mm, one scan, contrastive: .337 / .347 / .348 / .369 at 512 / 256 / 128 / 64 units. Stage 323, 2 mm, 512 units: contrastive .354 (one scan), .350 (both, side by side); autoencoder .380, .343.
  No bias has been seen for any 2 mm code of 256 units or fewer with the gentler adjustment; stage 304's checks at 256 and 128 units saw two measures with the usual one.

## Part A: simulated scans, 7 true factors

- **Codes, all of them, complete or not** (choice: a width's pool is every code of the frozen recipe named here):
  - 4, 5, 6, 7, 9 units: stage 74, seeds 42, 3, 4 (`stage89/pool74`), converted.
  - 8 units: stage 95's fifteen and stage 74's three = 18. 10 units: stage 97's ten and stage 74's three = 13. 12 units: stage 74's three.
  - 16 units: stage 74's three and stage 99's five = 8. 24, 32 units: stage 99's five each.
  - If two entries turn out to be the same code, it counts once.
- **Conversion:** the codes are copied unchanged; factors, own parts, graph and identity come from an existing bundle of the same bank, after all 1,000 people and 7 factors are found equal in the pool file (within 1e-5, as stage 95's
  `chart_bundles.py` checks).
- **Scoring:** stage 99's three benchmark calls: effects with the rbf learner (**the rules**), effects with the linear learner, discovery with the rbf decoder. Each scan by itself. **Bias** = mean error of the effect estimate over ten
  simulated tasks (true effect 1).
- **Gates.** A1: the codes that stage 99 scored repeat its bias within 1e-4, per code and learner (F1 within 1e-4 too). A2: each converted file holds the pool file's numbers exactly; and where a 9- or 10-unit code has a twin in `causal/`
  that is the same run, the two agree. If a gate fails, nothing is read.
- **Words** (difference = width minus the pooled 10-unit codes, T1 and FLAIR):
  - **Rule W, too wide:** 16, 24 and 32 units pooled. "No cost" if the difference is within .02 either way in both scans; "costs" if at least +.02 in both; otherwise unresolved.
  - **Rule N, too narrow:** 4, 5, 6 and 7 units, each by itself. "Costs" if at least +.02 in both; "no cost" if under +.01 in both; otherwise unresolved.
  - **Rule M, matched:** all 8-unit codes, the words of rule N.
- **Interval (95%, beside the words, not part of them):** 10,000 draws, resampling codes within each group and the ten simulated tasks (the same tasks for both groups). With 3 codes a width, resampling codes cannot show the full spread: **3 seeds is few.**
- **Described, no rule:** the linear learner; image-tabular F1 and skeleton F1; 9 and 12 units; complete and incomplete codes apart, by stage 96's kernel readout (both measures at least .40 in both scans; run for every code).

## Part B: ADNI at 2 mm

- **Codes:** stage 288's contrastive codes at their stopping points and autoencoders at their own stop, 512, 256, 128, 64, 32, 16 and 8 units, seeds 42, 1, 2 (512 contrastive: stage 272; 512 and 64 autoencoder: stage 175). They are on
  the cluster only.
- **Test:** stage 323's estimator as stage 328 used it: 84 measures, same people (272 new ones), drawn studies, folds and 1,000 resamples for every width. Usual and gentler adjustment. The reader's kernel width scales with the number of
  units and its grid runs from 1/16 to 4 times that, so no width gets a worse grid.
- **One scan:** T1 and FLAIR alone, averaged. **Both scans** (choice, stage 315's and 328's way): the contrastive T1 and FLAIR codes averaged into one, the autoencoder's side by side. Contrastive side by side is shown beside.
- **Rule B, contrastive, gentler adjustment, each width against 512, for one scan and for both:** difference in mean bias over the 84 measures, middle of three runs, 95% interval over the people. "Costs" if at least +.02 with the interval
  above 0; "no cost" if under +.02 with the interval's upper end under +.02; otherwise unresolved. The same words are shown for the autoencoder as a description.
- **Gates.** B1: every code file is the named one by checksum, at the step and width named. B2: the bias with nothing adjusted repeats stage 323 within 1e-9 (about .63). B3: the 512-unit codes repeat stage 323's saved bias and reads
  within .002. B4: a code with its people shuffled leaves the bias with nothing adjusted within .02. No subject ID in anything copied back. If one fails, nothing is read until the reason is found.
- **Described:** where the bias starts to rise, beside the estimate of 18 to 25 shared dimensions (finding 9). **Agreement would not confirm that estimate:** bias can rise because content is spread thin, because faint measures go first, or
  because the smoother adjustment has fewer numbers to work with.

## Plain explanations, named before the results

1. **A narrow code may cost by losing one factor that the simulated treatment leans on**, not by width itself. The complete/incomplete split and the own parts speak to this.
2. **Seeds and machines differ between widths** (stage 74, 95, 97, 99). Stage 74's own 8- and 10-unit codes are shown apart, so the narrow codes can also be compared inside one sweep.
3. **The learner:** its kernel width is one over the number of columns, so width changes the learner too. The linear learner is shown beside.
4. **ADNI's stopping steps differ by width** (4,000 to 18,000).

## Expectation (from the brief)

Rule W no cost. Rule N costs at 4, 5, 6 and 7 units. Rule M unresolved. Rule B no cost at 256 and 128 units, costs from 32 or 16 down.

## Result, part A (26 Dec 2026, scored 17:01 to 17:07 GMT; `summary.txt`, `result_a.json`, `tabular_*.json`)

**Too wide costs nothing. Too narrow costs at 4, 5 and 6 units. At 7 units the effect estimate shows no cost, but the graph is worse and every code has lost part of the content.**

- **Gates pass.** A1: the 46 codes stage 99 scored repeat exactly (difference 0). A2: converted codes equal the pool files. None of the nine same-named 8-, 9- and 10-unit files in `causal/` is the same run (they differ by 2 to 6 SD), so the twin check had nothing to compare.
- **Rules** (rbf learner, against 13 ten-unit codes at .087 / .079; T1 / FLAIR):

| Rule | Codes | Bias | Difference [95%] | Word |
|---|---|---|---|---|
| W: 16, 24, 32 units | 18 | .086 / .076 | -.000 [-.021, +.018] / -.002 [-.023, +.016] | **no cost** |
| N: 4 units | 3 | .322 / .304 | +.235 [+.117, +.349] / +.225 [+.121, +.330] | **costs** |
| N: 5 units | 3 | .174 / .172 | +.087 [+.042, +.133] / +.093 [+.049, +.137] | **costs** |
| N: 6 units | 3 | .163 / .157 | +.076 [+.039, +.114] / +.079 [+.036, +.122] | **costs** |
| N: 7 units | 3 | .086 / .084 | -.001 [-.025, +.022] / +.006 [-.018, +.028] | **no cost** |
| M: 8 units | 18 | .086 / .079 | -.001 [-.021, +.021] / +.000 [-.021, +.024] | **no cost** |

- **Do not read 7 units as safe.** All three 7-unit codes are incomplete (a direction of the own parts reads .03 to .13). Their image-tabular F1 is .859 / .859 against .949 / .953 (-.089 [-.201, +.004] / -.094 [-.185, -.029]), skeleton F1 .868 / .868 against
  .905 / .924. The interval on bias still allows a cost of about .03. What they miss (ventricles, sulcal width) happens to matter little to a confounder that adds up all seven factors.
- **Rule M's "no cost" hides a split:** the 12 complete 8-unit codes .068 / .058, the 6 incomplete ones .122 / .120. What costs is lost content; at 8 units that is a lottery.
- **The sweep on one machine (stage 74) alone** says the same for 4, 5 and 6 units (+.21, +.07, +.06). Its three 10-unit codes happen to be biased (.110 / .099), so 7 to 9 units look better there.
- **The linear learner** orders the widths the same way.
- **Expectation against result:** right on W and on 4, 5 and 6 units. Wrong on 7 (expected a cost) and on M (expected unresolved).
- **Deviations from the rules:** none in the scoring. The completeness readout was stopped and restarted in eight lists to save time (`complete.sh`); same script and settings.
- **Limits:** 3 seeds at each narrow width; one simulated bank of 7 factors; W and M rest on codes seen before.

## Part B: built, waits for the user's yes to one Run:ai CPU job (26 Dec 17:06 GMT)

- `widths347.py` (318 parts), `job_s347.sh`, `submit_s347.sh`, `wait_s347.sh`. `run_tests.sh` on made-up people passes: planted costs at 16 and 8 units are read as costs, and a strayed saved number stops the reading. All 42 code files exist at the right width,
  and the 21 contrastive ones at the right step. The submit script's checks pass (`DRY=1`): 135 files on the cluster are the named ones.
- Cost by stage 328's job of nearly the same size: about 70 minutes, 16 cores, no GPU.
- **Approved:** the user chose "Submit burden-s347" on the card "Submit the ADNI width job (burden-s347) to the cluster?" (26 Dec 17:09:52 GMT). One job only.

## Result, part B (job `burden-s347`, 26 Dec 2026, 17:10 to 18:25 GMT, one start; every number is in `out/rule.txt` and `out/result.json`)

**On ADNI, 256 units cost nothing against 512, 128 are unresolved, and 64 or fewer cost. The bias starts to rise well above the estimated 18 to 25 shared dimensions.**

- **Gates pass.** The 512-unit codes and the bias with nothing adjusted repeat the saved numbers within 1e-12; a code that knows nothing leaves .630 to .632, nothing adjusted .630. No subject ID in the outputs. Not recounted by a separate script.
- **Rule B** (contrastive, gentler, mean of 84 measures; difference from 512 units):

| Units | One scan | Difference | Word | Both scans | Difference | Word |
|---|---|---|---|---|---|---|
| 512 | .354 | | | .341 | | |
| 256 | .358 | +.004 [-.001, +.007] | **no cost** | .344 | +.003 [-.002, +.007] | **no cost** |
| 128 | .370 | +.015 [+.009, +.022] | **unresolved** | .358 | +.017 [+.009, +.024] | **unresolved** |
| 64 | .379 | +.025 [+.019, +.032] | **costs** | .368 | +.027 [+.021, +.035] | **costs** |
| 32 | .414 | +.060 [+.049, +.072] | **costs** | .405 | +.064 [+.053, +.077] | **costs** |
| 16 | .458 | +.103 [+.083, +.122] | **costs** | .453 | +.112 [+.092, +.132] | **costs** |
| 8 | .476 | +.121 [+.098, +.147] | **costs** | .472 | +.131 [+.108, +.158] | **costs** |

- **128 units:** a small rise is clear (interval above 0), but whether it reaches .02 is not.
- **Usual adjustment (described):** a smaller cost: no cost at 256 and 128, unresolved at 64, costs from 32 down.
- **Autoencoder (described):** almost the same course (one scan .380 to .497, both .343 to .467). Its loss has no matched width to meet, so the rise is probably about room in the code in general and is no sign of the number of shared latents.
- **Beside the estimate of 18 to 25 dimensions (described, seen afterwards):** a code of 32 units, already above it, leaves .06 more bias than 512. The largest steps are 64 to 32 (+.035) and 32 to 16 (+.044), but the rise starts by 128. This neither confirms
  nor refutes the estimate. Unlike the simulation, being just above the estimated number is not enough here. Possible reasons, not told apart: the estimate is low, or a trained code needs more units than there are dimensions to keep faint content readable.
- **Expectation against result:** right on 256 (no cost) and on 32 and below. Wrong on 128 (unresolved, not no cost); the cost starts at 64, not at 32 or 16.
- **Deviations:** none.
- **Limits:** three runs a width; one real measure at a time drives a drawn treatment and outcome; the stopping steps differ by width; nothing wider than 512 units, so that the bias has levelled off is suggested by 256 against 512, not shown beyond.
