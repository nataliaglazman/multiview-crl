### Stage 290: with early stopping, do the AMIGO people help scan-only E512 memorise less, at 2 mm and 1 mm? (no training; claimed 21 Dec 12:36, rules written 21 Dec 12:37, before this stage's code, exports or results; desktop session 0343c0f4)

The user asked: "was the 1mm model run with the best recipe? (no residuals scan, early stopping and coarser grid
etc.?)". Stage 276 used scan only, but not early stopping (fixed reads at 20,000 and 48,000 steps) and not G's coarser
readout. Offered "Read early stopping from stage 276's saved checkpoints?", the user answered "Read early stopping"
(21 Dec about 12:30).

- **Why.**
  - Stage 276: the AMIGO people reduce scan-only E512's memorisation at 2 mm, not enough (A2 at 48,000 steps: median
    drop .209 against R's .305), and give no help at 1 mm at equal passes (A1 .295 against R1's .345).
  - The study's best E512 setup is scan only with stage 267's stopping rule (stage 272's R_stop: stops 8,000 / 16,000 /
    8,000, drops .180 / .235 / .113). G's coarser readout adds nothing to it (stage 280: G_stop .231, rule B no help
    against R_stop). So this stage reads early stopping only.
  - Stage 276 kept every run's checkpoint every 2,000 steps, so the rule can be applied without training, as stage 272
    did for R.
- **Known before these rules:** everything in HANDOFF and the stage notes by 21 Dec 12:35, stage 276's results
  included (its `rules_full.txt`), and each stage 276 run's held-out loss as its training log prints it, to three
  decimals. The lowest logged value falls at (ties at three decimals; the full-precision values decide):

  | run | seed 42 | seed 1 | seed 2 |
  |---|---|---|---|
  | A2 (2 mm + AMIGO, 48,000 steps) | 30k or 44k | 28k, 34k, 40k or 46k | 34k–48k (7 ties) |
  | R1 (1 mm, 20,000 steps) | 12k or 16k | 10k or 12k | 12k or 20k |
  | A1 (1 mm + AMIGO, 48,000 steps) | 30k, 38k, 40k or 48k | 32k, 44k, 46k or 48k | 22k, 30k, 32k or 46k |

  Nothing else of this stage: no full-precision curve, no stopped checkpoint's export or drop.
- **Terms** as stage 276 defines them: own part, drop d, memorised share, d* = .027; each 512-unit code's top 20
  principal components fitted on ADNI's 1,121 training people; new people are ADNI's 431 (validation 275, test 156).

#### The stopping point (stage 267's rule, unchanged)

- Among a run's checkpoints, every 2,000 steps from 2,000 to its last step (20,000 for R1; 48,000 for A2 and A1), the
  one with the lowest held-out loss in the trainer's evaluation, the earlier on a tie. The held-out loss is the
  training InfoNCE on consecutive batches of 32 of the 275 validation people's clean codes, read from the run's
  `report.json` at full precision. The pick uses no test person and no label.
- **Not equal:** R and R1 trained 20,000 steps, so they cannot stop later; A2 and A1 can stop up to 48,000. Their
  logged curves are flat or rising after 8,000–12,000 steps (R .047–.060 from 4,000; R1 .029–.033 from 8,000), so a
  longer R or R1 run would probably stop no later, but that is not measured here. Stated with every reading.

#### Sides

- **R_stop:** stage 272's exports of stage 267's R at its stops (8,000 / 16,000 / 8,000), reused.
- **A2_stop, R1_stop, A1_stop:** each stage 276 run's checkpoint at its stopping point, exported here on the CPU with
  stage 276's `export276.py`, from a folder holding the run's report and that checkpoint as `model.pt` (stage 276's
  job, unchanged).
- **Described only:** R (stage 267, 20,000), A2_48k, R1 (20,000) and A1_48k (stage 276's exports).

#### Rules (stage 267's words and margins)

- **Rule M (the side alone):** not memorised: d < d* in every seed; memorised: d ≥ d* and share ≥ .5 in every seed;
  partly: anything else.
- **Rule B:** Δ_B = the reference's median drop − the side's; margin .08. less memorisation: Δ_B ≥ .08; no
  difference: |Δ_B| < .08; more memorisation: Δ_B ≤ −.08. A2_stop against R_stop (2 mm); A1_stop against R1_stop
  (1 mm).
- **Reading per resolution:**
  - **"The AMIGO people stop it, with early stopping"** if A_stop reads not memorised.
  - **"They reduce it, not enough"** if not that, and rule B reads less memorisation.
  - **"No help with early stopping"** if rule B reads no difference or more memorisation.
- **Described, no rule:** the stopping points; R1_stop against R1 at 20,000 and A_stop against A at 48,000 (what
  early stopping changes in each arm); R1_stop against R_stop (resolution; the networks differ); held-out anatomy
  (stage 187's M, whole and own parts) per side and its differences; seed agreement (stage 184's top-20 a) per cell.

#### Gates (if one fails, nothing it covers is read)

- **S (stopping points):** each run's curve from `report.json` holds every evaluation from 0 to its last step, every
  2,000, each finite; every full-precision held-out loss is within .0005 of the log's three-decimal value; the rule
  applied to stage 272's R curves gives stage 272's stops (8,000 / 16,000 / 8,000).
- **X (exports):** each export records its checkpoint's step and holds ADNI's 1,552 people in R's order, all finite.
  R1 seed 42 at 20,000, exported again here on the CPU, matches stage 276's GPU export: its largest absolute
  difference is at most .001 times the code's standard deviation.
- **G (the scorer):** R_stop's drops reproduce stage 272's (.1798 / .2350 / .1130) and R1's reproduce stage 276's
  (.3450 / .3452 / .3240), each within .002.
- **T:** at least two seeds per stopped side are exported and loaded.

#### Plain explanations, named before the results

- **Later stops:** the AMIGO runs' validation loss keeps falling for longer (the table above), so the rule stops them
  later than R and R1. A drop difference then mixes "more people" with "trained longer". That is the recipe as used;
  the stops are reported with every reading.
- **Seed noise:** three seeds per side; rule B's margin is stage 188's simulation.
- **Device:** these exports run on the CPU; stage 276's ran on V100s (gate X). Both sides of every rule are CPU
  exports (stage 272's R_stop included).
- **Near-twins** do not move drops (stage 273 check P).

#### Expected (from the three-decimal curves only)

- Stops: R1 at 10,000–20,000; A1 at 22,000–48,000; A2 at 28,000–48,000.
- R1_stop memorised, median drop about .20–.30 (below R1's .345; R's fell from .305 to .180 under this rule). A1_stop
  memorised, about .20–.30 (between its .151 at 20,000 and .295 at 48,000). A2_stop memorised or partly, about
  .15–.21 (between .120 and .209).
- **"No help with early stopping" at both resolutions:** the rule stops the AMIGO runs late, where they memorise about
  as much as R_stop (.180) and R1_stop.

#### Known before the job (21 Dec 12:43, after the rules)

- A read-only check on the cluster's head node (pure Python, the rule's own logic; nothing written) gave the stopping
  points the job will use. No drop or other result was read.
  - R (stage 272's curves): 8,000 / 16,000 / 8,000, stage 272's stops (gate S).
  - A2: 44,000 / 46,000 / 38,000 (seeds 42 / 1 / 2). R1: 16,000 / 10,000 / 12,000. A1: 48,000 / 48,000 / 46,000.
  - Every curve holds all its evaluations, and every full-precision value is within .0005 of the log's.
- So for A1 the rule stops at or next to its last checkpoint: its held-out loss was still falling at 48,000, and
  A1_stop is close to A1 at 48,000 (stage 276: median drop .295). The rule cannot say where a longer A1 run would stop.

#### Read (21 Dec 13:30)

- Ran 12:45–13:28 on one Run:ai CPU job (`burden-s290`, one pod, no restart). Exports: A2 68–74 s each; the 1 mm ones
  556–620 s, three or four side by side. Scoring 13:07–13:28; `wait_s290.sh` read the rules at 13:29 (`rules.txt`).
- **Gates pass.** G: R_stop's drops .1798 / .2350 / .1130 and R1's .3450 / .3452 / .3240 reproduced. X: R1 seed 42's
  CPU re-export differs from stage 276's GPU export by at most 4.1e-06 of the code's SD. S: stage 272's R stops
  reproduced; every curve complete and within .0005 of its log. T: every export records its step and holds the 1,552
  people in R's order; three seeds on every side.
- **2 mm: "No help with early stopping."** A2_stop (stops 44,000 / 46,000 / 38,000) is memorised: drops .222 / .224 /
  .236, shares .68 / .67 / .61; median .224 against R_stop's .180, Δ_B −.044 (no difference).
- **1 mm: "No help with early stopping."** A1_stop (stops 48,000 / 48,000 / 46,000) is memorised: drops .290 / .329 /
  .270, shares .55 / .56 / .53; median .290 against R1_stop's .294 (stops 16,000 / 10,000 / 12,000; drops .300 / .294
  / .284), Δ_B +.005 (no difference).
- As expected, except A2_stop's median (.224) sits just above the expected .15–.21. R1_stop and A1_stop fell inside
  .20–.30.
- Described, no rule:
  - Early stopping changes little in stage 276's arms: R1 .345 → R1_stop .294 (Δ_B +.051); A2_48k .209 → A2_stop
    .224; A1_48k .295 → A1_stop .290. At 2 mm it took R from .305 to .180 (stage 272); at 1 mm the rule stops R1 at
    10,000–16,000 steps, where it already memorises nearly as much as at 20,000.
  - Resolution: stopped early, the 1 mm code memorises more than the 2 mm one (R1_stop .294 against R_stop .180).
  - Held-out anatomy (M, whole / own): R_stop .281 / .232, A2_stop .272 / .240 (differences −.009 [−.029, +.010] and
    +.008 [−.004, +.018]); R1_stop .304 / .258, A1_stop .320 / .282 (+.016 [+.006, +.028] and +.024 [+.012, +.036]).
    At 1 mm the AMIGO people add a little held-out anatomy; at 2 mm the intervals cover 0. Early stopping costs R1 a
    little (−.005 / −.009 against R1 at 20,000).
  - Seed agreement: A2_stop against R_stop D −.006, A1_stop against R1_stop D −.010 (a little lower with the AMIGO
    people); the stopped codes against their arms' fixed reads move by under .005.
- **So with the study's best recipe (scan only, early stopping) the AMIGO people do not reduce memorisation at either
  resolution.** The lowest memorisation of any E512 setup stays stage 272's R_stop (2 mm, ADNI only, median .180).
