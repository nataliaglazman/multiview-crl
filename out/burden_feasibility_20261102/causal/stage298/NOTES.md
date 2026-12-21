# Stage 298 — When does missing a shared feature bias treatment effects?

Rules written 21 December 2026, before generating tasks or estimating any effects for this stage.
The representation scores from [stage 283](../stage283/NOTES.md) were known when we chose the comparison.
No encoder training, new subjects, graph discovery or real data.

## Question and prediction

Take the same simulated people and make one shared feature harder to see in their paired scans.
Does the resulting representation give a more biased estimate of a treatment effect **specifically
when that feature is a confounder**, a cause of both treatment and outcome?

We expect a larger penalty for weak visibility when the feature matters for adjustment. We expect
that penalty to shrink when the estimator also gets the true feature. We expect a smaller penalty
at 11 units than at 9, with less confidence. These are predictions about the group averages.

## What is already known

The spot is an eighth anatomical factor, independent of the other seven. Its value is the same
for each person across banks. The gain controls how much the spot changes the scan. H has gain
1.0 and L has gain 0.275. Use the underlying factor, never the rendered volume, in the causal task.

A run recovers the spot if the nonlinear prediction of its value explains at least 40% of its
variance in each view. A complete run also meets the stage 283 rule for the worst combination
of all eight factors' independent variations. These are different counts.

| Code width | H spot | L spot | H complete | L complete |
|---|---:|---:|---:|---:|
| 9, matched to eight factors after cosine normalisation | 10/10 | 1/10 | 1/10 | 1/10 |
| 11, two extra units | 10/10 | 4/10 | 5/10 | 3/10 |

Nine units is primary because the spot recovery gap is largest and the complete counts are
identical. H also reads some other factors less well than L. Either bank could therefore have
lower bias when the spot is irrelevant. Comparing the banks on a single task cannot settle this.

## Inputs and pairing

- Use all 40 final 20,000-step code bundles named by `stage283/score283.py::run_name` in
  `causal/*.npz`. Pair H and L by width and training seed 6–15. Keep T1 and FLAIR separate.
  Use every run regardless of recovery. No run selection, averaging views or fitting an image model.
- Use the same 1,000 test subjects. The 100 task seeds 0–99 redraw the treatment study on these
  people. Each seed gives two tasks, with the spot on and off. Generate the pair once and reuse
  it across banks, widths, training seeds and views. This gives 16,000 primary and secondary
  code estimates before controls (40 runs × 2 views × 100 seeds × 2 tasks).
- Keep the eight columns in bundle order. Identify the spot by name and check it is column 3
  (counting from zero). The other seven enter in exactly the same way in both tasks.

## Two tasks differing in one coefficient

Follow `eval/causal/tabular_scm.py::simulate_tabular` for the effect task. Use double precision,
true effect 1, heterogeneity 0, confounding 1 and overlap 0.1. For each task seed draw all eight
signs and all random numbers once, from the same streams and in the same order as the simulator.

Let Z be the eight true factors centred and scaled to unit standard deviation over the 1,000
subjects, with population standard deviations. Let b be the eight random signs and j the spot.
Let q = Z b, and s be the population standard deviation of q. Compute s once with all eight factors.

```text
image_on  = (q - mean(q)) / s
image_off = image_on - b[j] * Z[:, j] / s
```

On reproduces the existing eight-factor benchmark. Off removes the spot from both equations.
Keep the same denominator and signs. Dropping a column and calling the simulator again would
change the weights of the other factors. Changing the effect modifier would test a different question.

Use the simulator's three tabular covariates W1, W2, W3, one uniform draw U and one standard
normal error e per person, identical across tasks. For each image score compute

```text
index = image + (W1 + W2) / sqrt(3.2)
p     = 0.1 + 0.8 * sigmoid(index)
A     = 1 if U < p, otherwise 0
Y0    = index + 0.5 * W3 + e
Y1    = Y0 + 1
Y     = Y0 + A
```

A is treatment and Y is the observed outcome. Use the simulator's clipping of the sigmoid input.
Treatment and observed outcome can change between on and off. Within either task they must be
identical for every comparison. The total variance of the index can change when the spot is off.

## Estimator and controls

Use the nonlinear estimator from [stage 95](../stage95/NOTES.md), augmented inverse probability
weighting. It combines predictions of treatment probability and outcomes, each made for people
left out of fitting. Call `eval.causal.effect_estimation.estimate_ate` with `learner="rbf"`,
`clip=0.025`, `seed=0`. Use five common folds for both tasks and every arm, made once with
`KFold(5, shuffle=True, random_state=0)` on subject rows. This deliberately replaces stage 95's
treatment-stratified split so that changing treatment cannot change fold membership. Use the
existing training-fold preprocessing. No tuning on effect estimates.

| Adjustment variables | Purpose |
|---|---|
| None, then the three tabular covariates W alone | Show the scale of confounding |
| W and the seven true factors excluding the spot | Deliberately omit exactly the spot |
| W and all eight true factors | Check adjustment with all causes observed |
| W and one entire code | Main test, same route for every factor |
| W, the true spot and the same entire code | Diagnostic only, does supplying the missing factor remove the penalty? |

Use `unadjusted_ate` for the first row without W. For the true-factor controls put all covariates
in the individually scaled block (`tabular_width` equal to the number of columns). For code arms
use 3, or 4 when adding the spot before the code. The diagnostic uses a label only for evaluation.
It never enters training, run selection or the primary estimator.

## What decides the result

Bias is the mean estimated average treatment effect minus 1. Average equally over tasks and
training seeds. Compute every contrast on paired estimates first. A positive gap means more
upward bias with the weak spot. Report T1 / FLAIR separately. Do not take absolute values first.

```text
G_on  = bias(L, on)  - bias(H, on)
G_off = bias(L, off) - bias(H, off)
D     = G_on - G_off
```

D is the extra weak-visibility penalty when the spot becomes a confounder. Compute the same
contrast after supplying the true spot (D_given). The primary margin is 0.02, two percent of
the true effect and the bias gap used in stage 95's rule R2. It is a practical choice for this
simulation. Apply all cuts before rounding.

### Uncertainty

Use 10,000 paired bootstrap draws with NumPy `default_rng(298)`. In each draw sample ten training
seed indices with replacement and, independently, 100 task seed indices with replacement. Average
their full crossed table. Reuse both index lists for every bank, task condition, width, view and
adjustment arm. For controls without codes use the task list only. Recompute contrasts within
each draw and report the 2.5th and 97.5th percentiles. These intervals describe variation across
training runs and simulated studies on this fixed population. The 1,000 people do not change.
The views and repeated fits are not independent replications.

### Gates before reading the codes

1. **Inputs.** Require all 40 unique runs, correct bank, seed, step, width and both finite code
   matrices. Check metadata and row identities within each bank. Across H and L the bank paths
   and generator hashes may differ. Require identical ordered factor names, factor arrays,
   own-noise arrays and graph, with the spot isolated. Check against each bank's test rows
   and stage 283's recorded runs. Never disable identity checks globally.
2. **Tasks.** For every seed reproduce the standard eight-factor simulator's on treatment exactly
   and its probabilities and potential outcomes within 1e-10. Verify the off index independently
   from the seven retained contributions with the original scale. Check shared random draws,
   the constant effect, identical folds and both treatment groups in every fitting fold.
   Require complete, finite estimates and converged fits. Report any failure and stop the
   affected comparison. Never discard a seed or replace it.
3. **Sensitivity.** For each task condition let O be bias with seven true factors minus bias
   with all eight. Require O_on ≥ 0.02 with its interval above zero, the entire O_off interval
   inside [−0.02, 0.02], and absolute mean bias with all eight ≤ 0.03 in each condition.
   Otherwise report the controls and call the benchmark inconclusive. Do not increase the
   spot coefficient or redraw the tasks to get a pass.

### R1 — Primary test at 9 units

- **Supported** if in both views D ≥ 0.02 with its interval wholly above zero, and G_on is
  positive with its interval wholly above zero. The second condition prevents an advantage
  for L in the off task alone from being called harm in the on task.
- **Reversed** if in both views D ≤ −0.02 with its interval wholly below zero.
- **A positive penalty of 0.02 is excluded in both views** if both upper bounds for D are below
  0.02 and the reversed rule does not apply. This does not establish equality.
- **Unresolved** otherwise. Show both views even when only one clears the rule.

Only say the off gap is negligible if both G_off intervals lie wholly inside [−0.02, 0.02].
Otherwise report it explicitly. A positive D can coexist with a general difference between banks.

### R2 — Does the true spot explain the penalty?

If R1 is supported, call the penalty **removed by supplying the spot** only if both views have
a positive D − D_given with its interval above zero and the entire D_given interval inside
[−0.02, 0.02]. If both lower bounds for D_given exceed 0.02, a material penalty remains.
Otherwise attribution is unresolved. If R1 is not supported, report these quantities descriptively.
Adding the true value also changes the fitted predictor. Even a successful check supports a
role for spot recovery without proving it is the only difference between representations.

### R3 — Secondary width comparison

Report D at 11 units and the paired difference D_9 − D_11. Describe attenuation if R1 is
supported and that difference is positive with its interval above zero in both views. Also show
the four bank-by-width biases per task so a worse H code cannot be mistaken for an improved L
code. Claim lower on-task bias for L only if the interval for bias(L9, on) − bias(L11, on)
is above zero in both views. Width changes initial weights. Matching seed labels keeps the
comparison balanced. It does not give identical initial networks. R2 and R3 cannot rescue R1.

## Reporting and limits

Show the control table first, then mean estimate, signed bias, mean absolute error, the fraction
of fitted probabilities clipped and the range across training seeds for each arm. Plot each
seed's paired D and the overall interval. Report G_on, G_off, D, D_given and the paired contrasts
with intervals. Save per-task and per-run values under `causal/stage298/`. No stage 283 files change.

This tests the effect of changing visibility under one training recipe and one simulated causal
model. Recovery is measured imperfectly and other factors can change with training. A result
on these subjects cannot establish a universal feature-strength rule or a clinical treatment effect.

## Run record, 21 December 2026, GMT

The user requested the run and approved the lab PC. The rules above were fixed before scoring.
Launched at 16:03 with seven low-priority CPU workers, scoring from 16:04 after the running
stage 295 check. Process 503322 writes `run.log`. Process 505910 waits for successful completion
before running `read298.py` and writing `read.log`. All seven tests passed locally and on the PC.
The two checkouts agree on the simulator, estimator and all three stage scripts.

- Inputs and tasks passed for 40 codes in two views and 100 task pairs.
- [Sensitivity passed](results/controls.txt). Omitting the spot from the true factors increased
  bias by 0.09696 [0.08624, 0.10804] with confounding and 0.00068 [−0.00201, 0.00346] without.
  All eight factors gave bias −0.00906 and −0.00782 respectively. These are controls only.
- The scorer writes `results/controls.csv` and `results/codes.csv`. Errors equal the estimated
  effect minus 1. The reader checks every row and writes `summary.txt`, `contrasts.csv` and
  `penalty.png` under `results/`. It rejects a partial table.

To reproduce on the PC from the repository root, use the project Python and a fresh output folder.

```sh
S=out/burden_feasibility_20261102/causal/stage298
export PYTHONPATH=.:$S OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$S" -p test298.py
python "$S/score298.py" --workers 7 --out "$S/repeat" && python "$S/read298.py" --out "$S/repeat"
```

## Results, 21 December 2026, 16:22 GMT

**Making the same spot harder to see increased treatment-effect bias when it was a confounder.**
At 9 units, both groups had just 1 of 10 complete runs. Which variation the codes missed
mattered for the treatment question. The true effect was 1 throughout.

All gates passed. The 800 control and 32,000 code estimates were complete. Direct resampling
of the saved estimates reproduced the main paired intervals in both views to within 1e-12.
The intervals below are 95% bootstrap intervals across training and task seeds on the same people.

| Signed bias or paired contrast | T1 | FLAIR |
|---|---:|---:|
| 9 units, confounder, strong → weak | .1002 → .1500 | .0995 → .1465 |
| 9 units, irrelevant, strong → weak | .0846 → .0797 | .0851 → .0788 |
| Weak minus strong, confounder | +.0498 [.0307, .0695] | +.0470 [.0272, .0670] |
| Weak minus strong, irrelevant | −.0049 [−.0199, .0103] | −.0063 [−.0221, .0096] |
| **Extra bias D at 9 units** | **+.0547 [.0452, .0644]** | **+.0533 [.0434, .0635]** |
| D after supplying the true spot | +.0002 [−.0014, .0018] | +.0005 [−.0011, .0021] |
| D at 11 units | +.0413 [.0305, .0525] | +.0393 [.0283, .0508] |

- **R1 supported.** The extra bias cleared .02 in both views. Descriptively, all ten training
  seeds showed a positive D in both views at 9 units. The irrelevant-task gap was small, but
  its FLAIR interval crossed −.02. Equivalence in both views remains unresolved.
- **R2 supported.** Supplying the true value reduced D by .0545 [.0449, .0643] /
  .0528 [.0427, .0630]. The remaining D was within the equivalence band in both views.
  Bias from other sources remained. For example, the weak codes with the true spot still
  gave bias .0727 / .0723 on the confounded task.
- **R3 supported.** Widening reduced D by .0134 [.0043, .0232] / .0140 [.0043, .0242].
  On the confounded task, weak-code bias fell by .0252 [.0102, .0423] / .0235 [.0068, .0421].
  Strong-code bias also fell, to .0935 / .0946. A penalty remained at 11 units.

[Full estimates and rule readings](results/summary.txt) · [Per-seed figure](results/penalty.png)
