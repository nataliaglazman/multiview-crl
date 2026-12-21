### Stage 277: does scan-only E512's network change the synthetic outcomes? E's encoder at 8 and 10 units against the frozen recipe (training on the PC; claimed 20 Dec 17:40, rules written 20 Dec 17:42, before this stage's code or any of its runs; desktop session 3013c03b)

The user's words: "can you train a model like e512 (without tailcode or residual inputs) on the synthetic data to see if
the architecture change would improve the outcomes as compared to the old synthetic encoder?" Asked at which width, the
user chose "8 and 10 units" (20 Dec about 17:38; the other options were 512 units, or all three).

- **Why.**
  - On ADNI, E's network (stage 251: `train_ae.py`'s four stride-2 convolutions, flatten, one linear map) read held-out
    anatomy better than C's network (the recipe's backbone, TailCode and head) at 512 units, and on the scan alone
    (stage 267's arm R) better again: held-out M .276 / .231 against E512's .228 / .187, with less memorising. It is
    the network stages 272–276 build on.
  - Every synthetic finding was made with the frozen recipe (HANDOFF section 3): C's backbone, TailCode pooling with its
    BatchNorm gauge and head, the scan plus its normative residual, and the cross-view prediction term.
    - At 8 units (the matched width, |C| + 1) it is complete in 6 of 10 seeds (stage 76 B, read non-linearly by stage
      116). No change to training made that reliable (finding 3, claim C4).
    - At 10 units it is complete in 15 of 15 (stages 85 and 97, read by stage 116). The method starts from such a
      code.
  - Open: does E's network, as the ADNI model uses it, change these outcomes? Better at 8 units would reword C4 (a
    network that does what no training change did) and tie the synthetic findings to the ADNI model. No better keeps C4
    for this network too. Worse at 10 units would mean the method's first step, a complete wide code, needs the
    recipe's network.
- **Known before these rules:** every result in HANDOFF and the stage notes by 20 Dec 17:40 (stages 76, 85, 97, 116,
  250, 251, 259, 265 and 267 included), and a timing of E's network on random 64³ tensors on the PC: .018 s per
  training step at batch 32 with both views, at 8 or 512 units; 460,000 weights per view at 8 units. Nothing of this
  stage.
- **Terms.**
  - **Own part:** the variation of a factor that its causes do not explain (its noise in the bank's causal model).
  - **Complete** (the paper's criterion; the user's of 3 Dec): stage 96's kernel ridge reads the own-parts spectrum's
    last value (the R² of the least-recovered direction of the seven own parts) and the ventricle–burden plane's worst
    direction at .40 or more each, in both views, on the 1,000 test subjects (five folds).
  - **Holds** (the linear reading): the same two values at .40 or more with stage 96's ridge readout. Described beside;
    it never decides.

#### Arms

- **E8 and E10: stage 267 R's network on the synthetic main bank.** Stage 267's trainer copy (`causal/stage267/warm.py`,
  sha256 cee2a4d38d02) unchanged, run as `run_pc.sh`'s arms are: `warm.py bank_causal_nofield_fixedpos runs/NAME cold
  20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2
  --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units N --seed S`.
  - **The network.** Each view's encoder is four stride-2 convolutions (16, 32, 64 and 64 channels, kernel 4, GELU)
    down to a 4³ map of 64 channels (the bank's edge is 64), flattened (4,096 values), then one linear map to N units.
    Those units are the code: no TailCode, no gauge, no head. Each view keeps its own network; both start from the same
    weights.
  - **The input is the scan alone.** The start is E512's two-channel draw with the residual channel's weights cut
    (`--cut-residual`), as for R.
  - **The loss** is the recipe's InfoNCE (each view standardized over the batch, cosine, τ .1, the other view's codes as
    negatives, both directions). There is no prediction term, as in E512: it reads TailCode's gauge, which this network
    lacks (`--pool tail` is passed only because the trainer's code path needs it; `--backbone ae` replaces the pool).
  - **The pipeline** is the frozen recipe's for this bank, unchanged: T1 with lesion value .4 (`t1_04`); code batches
    (an anchor and its 31 nearest subjects in the current code, rebuilt every 500 steps); each view moved on its own by
    up to 2 voxels and 3° each step; AdamW at 1e-4 with clip 2.0; batches of 32 subjects; 20,000 steps, evaluated
    every 2,000. (E512 on ADNI moves 3 voxels at edge 96; this keeps the synthetic recipe's 2 at edge 64.)
  - **E8:** 8 units, seeds 6–15 (stage 76 B's seeds, for bookkeeping only: the networks differ, so a seed pairs
    nothing).
  - **E10:** 10 units, seeds 66–75 (stage 97's seeds, the same way).
  - Runs `ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c{8,10}_20k_s{seed}`, on the PC's RTX
    3090.
- **References (the old synthetic encoder), trained and bundled already, scored again in the same calls:**
  - **R8:** stage 76 B's ten 8-unit recipe codes (seeds 6–15, A100s): complete 6 of 10 (s6, s10, s11, s12, s13, s15),
    hold 5 of 10 (the same without s15; stage 116's `main8recipe`).
  - **R10:** the fifteen 10-unit recipe codes (seeds 36–40 from stage 85 and 66–75 from stage 97, A100s): complete 15
    of 15, hold 15 of 15 (stage 116's `main10`).

#### Measure

- Each run's bundle on the 1,000 test subjects: `causal_bundle.py`'s `save` (both views' codes, the factors, the own
  parts) with the run loaded by stage 267's `warm.load_ae_run` (`bundle277.py`; `causal_bundle.py`'s own loader takes
  only the recipe's network).
- `causal/stage96/nonlinear_complete.py measure`, unchanged: one call per width with both arms (E8 with R8; E10 with
  R10).

#### Rules

- **Rule A (8 units). K8 = the number of complete E8 codes of 10** (stage 250's cuts, plus one for worse):

  | K8 | reading |
  |---|---|
  | 9 or 10 | **E's network makes the matched width reliable** (C4 must be reworded) |
  | 8 | unresolved |
  | 3 to 7 | **no reliable change at the matched width** (C4 stands for this network too) |
  | 0 to 2 | **worse at the matched width** than the recipe |

- **Rule B (10 units). K10 = the number of complete E10 codes of 10:**

  | K10 | reading |
  |---|---|
  | 9 or 10 | **wide codes stay complete** (as the recipe's 15 of 15) |
  | 8 | unresolved |
  | 7 or fewer | **E's network loses completeness at 10 units** |

- **The linear reading** gets the same cuts (L8 beside R8's 5 of 10, L10 beside R10's 15 of 15) and is reported
  beside. If the two readings disagree, the kernel reading decides.
- **The answer, fixed before results:**
  - **"E's network improves the synthetic outcome"** if rule A reads "reliable" and rule B "stay complete".
  - **"No better"** if rule A reads "no reliable change" and rule B "stay complete".
  - **"Worse"** if rule A reads "worse" or rule B "loses completeness" (each named).
  - Any other pattern (an unresolved word) is given as it stands, with both words.
- **Why these cuts.** Chance for ten codes at a true rate p (binomial):

  | K of 10 | p = .5 | p = .6 (R8) | p = .9 | p = .95 |
  |---|---|---|---|---|
  | 9 or more | 1.1% | 4.6% | 73.6% | 91.4% |
  | 7 or fewer | 94.5% | 83.3% | 7.0% | 1.2% |
  | 2 or fewer | 5.5% | 1.2% | 0.0% | 0.0% |

  - 9 of 10 against R8's 6 of 10 is not a proven difference (one-sided Fisher p = .15; 10 of 10 gives .043). It says
    C4 cannot stand as worded. Likewise 2 of 10 against 6 of 10 gives p = .085 (1 of 10, .029).
  - R10's 15 of 15 puts the recipe's rate at 10 units above .82 (95%, one-sided). 7 of 10 against 15 of 15 gives
    p = .052; 8 of 10, .15.
  - No new noise simulation is needed: the readout and the threshold are stage 96's, the cuts stage 250's, read on
    codes of the same bank at the same widths.

#### Gates (if one fails, nothing it covers is read)

- **G (the scorer):** in the same calls, R8 reads 6 complete and 5 holding with stage 116's verdict for every code, and
  R10 reads 15 and 15. If not, the scoring has changed and nothing is read.
- **C (the build):** `causal/stage267/warm.py` is cee2a4d38d02. Before the runs, a smoke run with E8's flags on this
  bank (a few dozen steps) shows one input channel per view, a 4,096 → 8 linear map, both views' networks moving, a
  code-batch rebuild and a saved checkpoint; `bundle277.py` reloads it, and its codes are finite, 8 wide, equal to the
  trained encoders' outputs on the clean test scans, with the test subjects in the bank's order. Its numbers are not
  read.
- **T (trained):** every run's log ends in `DONE` after step 20,000, and it bundles 1,000 test subjects. A run that
  crashes is run once more with the same seed and flags. Rules A and B need all ten runs of their arm.
- **L (learning):** for every run, the training InfoNCE's 50-step average at step 20,000 is at most half its step-50
  value (stage 222's L1). A run that fails it counts as not complete and is named.

#### Plain explanations, named first

1. **Chance**, as above. Which seeds succeed is a lottery that even the GPU type changes (claim C1); only the counts
   are read.
2. **The GPU.** R8 and R10 trained on A100s; E8 and E10 train on the PC's RTX 3090. The recipe's 8-unit runs on the PC
   (stage 64) held in 3 of 5 (linear), the A100s' rate. The recipe is not rerun on the 3090.
3. **Three changes at once:** the network (no TailCode, gauge or head; the code is a linear map of 4,096 values), the
   input (no residual channel) and the loss (no prediction term). A difference cannot be given to one of them. On this
   bank the recipe needed each of the residual and the prediction term (items 41–44), so removing them may cost here
   what they gave there.
4. **Linear readability.** The tails kept the recipe's narrow code linearly readable (items 41–44). Without them E's
   code may hold the own parts only non-linearly. Rule A reads the kernel; the linear count is beside it.
5. **An untrained flatten-and-linear map keeps much of the image** (stage 251: E512's untrained twin read anatomy).
   Described: each E run's untrained twin, bundled and read the same way, so completeness the training did not buy is
   seen.
6. **Memorising.** E512 memorised its ADNI training people; the recipe's synthetic codes memorise little (stage 250:
   found their other view first among 1,000 in .81 of cases for training subjects and .73 for test subjects).
   Described: the same gap for every E code and its references.

#### Described (no rule)

- Every code's kernel and linear values (T1 / FLAIR); each own part's kernel R² per code (stage 250's `describe.py`
  item 2, same folds and grid), with each incomplete code's weakest own part.
- The untrained twins' kernel and linear values.
- **Finding the other view:** each view's code standardized with the training subjects' mean and SD; the cosine of each
  subject's T1 code with every FLAIR code in a set of 1,000; top-1 is the share whose own FLAIR code is nearest,
  averaged over both directions. Among the first 1,000 training subjects and among the 1,000 test subjects; the gap is
  their difference. For E's codes and for their references (from `causal/pool/`).
- Each run's trainer evaluations every 2,000 steps (code volume R², per-factor R²), training InfoNCE at steps 50 and
  20,000, and wall time.

#### Expectation (before results, low confidence)

- **Rule A: no reliable change, 2–6 of 10 (most likely 4).** The failure at matched width is the InfoNCE's entropy step
  at the batch's resolution (finding 2, theory section 5), which a network change does not touch, and the residual and
  prediction term the recipe needed on this bank are gone.
- **Rule B: wide codes stay complete or unresolved, 7–10 of 10 (most likely 9).** E's network read ADNI anatomy as well
  as C's or better; burden's own part is the one at risk.
- **Linear counts below the kernel ones** (no tails).
- So "no better", possibly "worse" at 8 units.

#### Runs as

- Twenty runs on the PC's RTX 3090, five side by side with 3 CPU threads each (`train277.sh`), timed by the smoke run
  before they start. Then `score277.sh`: twenty trained and twenty untrained bundles, the `nonlinear_complete.py` calls
  (E8 with R8, E10 with R10, then the twins), `describe277.py`, and `summary277.py` (gates, rules A and B, the answer).
  Nothing leaves the PC; no cluster is used.

#### To build (as written before the build)

- `train277.sh`: the twenty runs (names, flags, the trainer's checksum), finished runs skipped, one log per run under
  `logs/`.
- `bundle277.py`: a run's bundle, trained or `--untrained`, through `causal_bundle.save`, plus a pool-style export
  (first 1,000 training and all test codes) for the top-1 description.
- `score277.sh`, `summary277.py` (gates G, T and L, rules A and B, the answer) with `test_summary277.py`, and
  `describe277.py`.

#### Built (20 Dec 17:48, before any run; nothing read)

- **Files** (sha256, first 12 characters): `train277.sh` 066e365da566, `bundle277.py` 5d61926d4a48, `check277.py`
  87253ac8f4b0. Used unchanged: stage 267's `warm.py` cee2a4d38d02, `causal_bundle.py` 02a598a26fc3, stage 96's
  `nonlinear_complete.py` 741910a29996.
- **Gate C passes** (`check277.txt`, `smoke/check.json`; the smoke run's numbers are not read). E8's flags, read from
  `train277.sh`, ran 100 steps at seed 6 on the main bank (evaluations at 0, 50 and 100) in a child process with the
  start's weights saved: one input channel per view; a 4,096 → 8 linear map; every weight of both views' networks
  moved; a code-batch rebuild and the step-50 loss line logged; the checkpoint at step 100. `bundle277.py`'s codes are
  finite, 1,000 × 8 per view and equal to the trained encoders' outputs on the clean test scans (largest difference
  1.5e-08), the test subjects in the bank's order; its pool export's training codes equal the encoders' outputs on the
  first 1,000 training subjects; its `--untrained` network equals the saved start in every tensor. (The first try
  compared no tensors, through a key-name slip in the check, and failed on that alone; fixed and rerun.)
- **Found in the build, no rule changed:** stage 267's `warm.load_ae_run(..., trained=False)` builds a one-channel draw,
  which is not a `--cut-residual` run's start, so `bundle277.py --untrained` builds the start as the trainer does (the
  two-channel draw at the run's seed, then the cut).
- **Timing:** about .2 s per step alone on the 3090 (reading and moving the scans dominates; the network's own step is
  .018 s), so about 70 minutes per run alone.

#### Amendment A1 (20 Dec 17:55, before any result; described only)

- The described top-1 is stage 250's `top1`, imported unchanged: each view's code is standardized over the 1,000
  subjects of the set it is read in, not with the training subjects' mean and SD as written above. So E's numbers and
  the references' are the measure stage 250 quoted (.81 / .73 for R8). No rule reads it.

#### Scoring built (20 Dec 17:55, before any result)

- **Files** (sha256, first 12 characters): `summary277.py` ebec44cd05b6, `test_summary277.py` a16b42cdaae7,
  `describe277.py` 818a8b6fc3bc, `score277.sh` 12d08304a81c, `wait277.sh` e8fdf04177d3.
- **13 tests pass** (`python -m unittest test_summary277` from this folder): the rule words at every boundary, the
  answer for each pattern, gate L's halving, gate T for a run unfinished and one unscored, gate G on stage 116's stored
  rows (and failing when one reference's verdict changes), and the reading end to end on made-up rows.
- `describe277.py`'s paths were run on the smoke bundle and on reference runs (its numbers not read). On r8_s6 the
  measure repeats stage 116's values (kernel .67 / .67), and stage 250's top-1 gives .853 training against .772 test.
- **Running:** `train277.sh` started 17:48 (PID 4036062 in `train.pid`, log `logs/train.log`), five runs side by side
  at about .25 s per step with the GPU at 93% busy, so about 85 minutes per five and about 5.5 hours for the twenty.
  `wait277.sh` (PID in `wait.pid`, log `logs/wait.log`) runs `score277.sh` when `train277.sh` ends.

#### Results (read 21 Dec 00:45; desktop session 3013c03b)

- **The runs.** All twenty trained on the PC's 3090 from 17:48 to 00:18, five at a time (1.4–1.7 h each). None
  crashed, so nothing was rerun. `score277.sh` ran 00:19–00:34 (`summary.txt`, `describe.txt`, `a8.txt`, `a10.txt`,
  `floors.txt`).
- **Gates pass.**
  - G: in the same calls R8 reads 6 complete and 5 holding, and R10 15 and 15, every code with stage 116's verdict in
    both readings.
  - T: every run's log ends in `DONE` after step 20,000, and every run bundled the 1,000 test subjects.
  - L: training InfoNCE fell from 9.0–10.6 at step 50 to .43–.62 at step 20,000 in every run.
- **Rule A (8 units): unresolved. 8 of 10 E8 codes are complete** (all but s9 and s11), against R8's 6 of 10. The
  linear reading, beside: 8 of 10 hold, against R8's 5 of 10 (the same word).
- **Rule B (10 units): wide codes stay complete. 10 of 10 E10 codes are complete**, as R10's 15 of 15. The linear
  reading, beside: 8 of 10 hold (s71 and s74 just under the bar: .38 / .40 and .40 / .37), against 15 of 15, which
  reads "unresolved". The readings disagree; the kernel decides.
- **The answer: as it stands, with both words: rule A unresolved, rule B wide codes stay complete.** E's network is
  not shown to make the matched width reliable, and it keeps the wide code complete. C4 is neither reworded nor
  confirmed for this network.
- **Against the expectation.** Rule A was expected at 2–6 of 10 and read 8; rule B at 7–10 and read 10; the answer was
  expected to be "no better". The reason given, that the recipe needed the residual and the prediction term on this
  bank (items 41, 42, 44), does not carry over: without either, E's network is complete in 10 of 10 at 10 units and 8
  of 10 at 8. The linear count is below the kernel one at 10 units (8 against 10), as expected, and equal at 8.

##### Described (no rule)

- **Chance.** 8 of 10 against 6 of 10: Fisher two-sided p = .63, and E8's rate could be anywhere from .44 to .97 (exact
  95% interval). 10 of 10 against 15 of 15: p = 1; E10's rate .69 to 1. The linear 8 of 10 against 15 of 15 at 10
  units: p = .15.
- **What the codes keep.** Kernel R² of each own part, mean of both views over the complete codes (`describe.txt`
  section 1):

  | codes | brain | ventricle | burden | thickness | temporal | left–right | sulcal |
  |---|---|---|---|---|---|---|---|
  | E8 (8 complete) | .99 | .94 | .63 | .87 | .95 | .96 | .89 |
  | R8 (6 complete) | .98 | .86 | .65 | .86 | .92 | .94 | .79 |
  | E10 (10) | .99 | .94 | .66 | .87 | .95 | .96 | .89 |
  | R10 (15) | .98 | .85 | .65 | .84 | .91 | .92 | .81 |

  E's network reads the larger own parts as well or better (ventricle by .08–.09, sulcal by .08–.10). Burden's own
  part, the one with by far the smallest effect on the scan (stage 278), it reads the same.
- **How the codes fail.** E8's two failures lack burden's own part entirely (R² −.01 / .00 and −.01 / .02); their
  other six own parts read as in the complete codes. R8's four failures read burden's own part partly (.34–.52), with
  other parts weaker too (ventricle .54–.85, sulcal .52–.83). E's failures look like the recipe's on 20,000 subjects
  (stages 250 and 259: they lack burden's own part and never moved).
- **When burden comes in.** The trainer's own reading of lesion volume from the code (test subjects, mean of the views)
  reaches about .56 by step 2,000 in every E run. That is about the share burden's causes explain: the failures stop
  there with an own-part R² of 0, and .56 plus .63 of the rest is close to the complete codes' final .80–.89. It stays near
  .56–.61 until burden's own part comes in. At 8 units the eight complete codes first read .75 at 12,000–18,000 steps
  (R8's ten codes: 6,000–12,000); s9 and s11 stay at .55–.57 from step 2,000 to 20,000. At 10 units: 8,000–14,000
  (R10: 8,000–10,000). So E's network takes burden's own part later. Longer training is untried for it (stage 259's
  recipe codes that were flat this long never moved).
- **The untrained twins** (each E run's network at its own start): 0 of 20 complete or holding; the worst direction
  reads −.08 to −.04 (burden's own part absent). At step 0 E's untrained network already reads more of the larger
  factors than the recipe's untrained network (the trainer's evaluations at 8 units, mean of the views: ventricle .53
  against .26, brain .63 against .50), as stage 251 found on ADNI. The completeness comes from training.
- **Finding the other view** (stage 250's top-1 among 1,000 subjects; amendment A1): E's codes .95 on test subjects at
  both widths, against .73 (R8) and .69 (R10). Training minus test: .027 at both widths, against .073 and .080. E's
  codes match the two views far more often and memorise less by this measure, though so near the ceiling the gap has
  less room.
- **Unplanned, not read.** E8's failures are seeds 9 and 11. The recipe's codes at seeds 9, 11 and 12 still lacked
  burden's own part after 200,000 steps on 20,000 subjects (stage 259), and R8's s9 failed too. The networks differ,
  and so does stage 259's bank; by chance two failures among ten fall inside a given three in 3 of 45 cases (7%). By
  these rules a seed pairs nothing.
- **Limits.** Three changes at once (the network, the scan alone, no prediction term), so no difference can be given to
  one of them. GPU: E trained on the 3090 and R on A100s; the recipe was not rerun on the 3090 (its 8-unit rate on the
  PC matched the A100s', stage 64). Ten seeds per arm.
- **Not done.** More E8 seeds, with cuts fixed before they run, would settle rule A. Not run: the user's call.

- **Later (21 Dec 12:58):** stage 284 trained ten more 8-unit seeds (16–25) of E8 and read all twenty by rule A2, written
  first: 16 of 20 complete (8 of the new ten), rate .56–.94, "unresolved, and left so (no more seeds)". Its notes also
  hold an unplanned lead: the incomplete codes have the highest late training InfoNCE.
