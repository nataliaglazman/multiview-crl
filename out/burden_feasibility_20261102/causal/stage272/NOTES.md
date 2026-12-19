### Stage 272: does scan-only E512 with early stopping stop memorising? (no training; claimed 19 Dec 22:13, rules written 19 Dec about 22:40, before this stage's code or any of its exports; desktop session 2861382a; the user's words: "Set it up", on the offer "Test scan-only input with early stopping, scoring its saved checkpoints (no retraining)?")

- **Why.**
  - Stage 267 tried four changes to E512 one at a time (E512: stage 251's 512-unit InfoNCE on the autoencoder's
    encoder). None stopped its memorisation. Two reduced it, not enough:
    - **R** (scan only: the residual input channel removed) cut the median drop from .467 to .305, gained held-out
      anatomy (M .276 whole, .231 own, against E512's .228 / .187) and agreed more across seeds (a .966 against .917).
    - **K** (early stopping by the validation loss) cut it from .384 (its own step 20,000) to .206, at no anatomy cost.
  - The **drop** is stage 188's memorisation measure: how much better a person's T1 and FLAIR **own parts** (the part
    of a seed's code the other seeds do not predict) agree among training people than among new people. In every seed
    under d* (.027) is **not memorised**.
  - The two levers were never combined. R's runs kept a checkpoint every 2,000 steps and logged their validation loss
    at the same steps, so early stopping on R needs only exports and scoring.
- **Known before these rules:** every result in HANDOFF and the stage notes by 19 Dec 22:12, stage 267's included, and
  R's logged validation curve (its training logs, copied back with stage 267's results at 22:07; three decimals):

  | R's held-out InfoNCE on the 275 validation people | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 | 14,000 | 16,000 | 18,000 | 20,000 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | seed 42 | .075 | .060 | .056 | **.051** | .058 | **.051** | .052 | **.051** | .058 | .055 |
  | seed 1 | .078 | .055 | .058 | **.052** | .059 | .099 | .059 | **.052** | .055 | .057 |
  | seed 2 | .071 | .056 | .054 | **.047** | .049 | .052 | .050 | .055 | .054 | .056 |

  - So the stopping rule below picks step 8,000 for seed 2, and 8,000, 12,000 or 16,000 for seed 42 and 8,000 or
    16,000 for seed 1: those tie at three decimals, and the job reads the full precision.
  - The curve is flat from about 4,000 steps (.047–.060 but for seed 1's .099 at 12,000). E512's rose from .08–.09
    at 2,000–6,000 steps to .18 at 20,000 (stage 267's notes); that is why K stopped at 2,000–5,000.
  - R's drops at steps 10,000 (.123 / .110 / .132 for seeds 42 / 1 / 2) and 20,000 (.274 / .310 / .305) are known.
    No step the rule can pick is one of them, so no stopping point's drop is known.
  - The code's effective rank on validation people (the log) is 30–37 at 8,000–16,000 steps and 39 at 20,000.

#### The arm

- **R's runs** are stage 267's: `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{42,1,2}`, E512's job with
  the scan alone as input, 20,000 steps, a checkpoint every 2,000 steps. Nothing is trained here.
- **Exports:** all ten checkpoints per seed (2,000 to 20,000 steps), on clean scans, with stage 228's export
  (`export228.py` e39d2e2c8bc3, the export stage 267 used), in one CPU job. Each checkpoint is exported from a folder
  holding the run's report and that checkpoint as `model.pt`, as stage 267's job did; the export's recorded step must
  be the checkpoint's. Steps 10,000 and 20,000 are exported again too, so the whole trajectory comes from one job and
  one device (stage 267 exported them on its GPUs); gate R_R checks them against stage 267's.
- **The stopping point** of a seed: stage 267's rule, unchanged. Among its checkpoints (here 2,000 to 20,000, every
  2,000), the one with the lowest held-out loss in the trainer's evaluation, the earlier one on a tie. The held-out
  loss is the training InfoNCE on consecutive batches of 32 of the 275 validation people's clean codes, read from the
  run's `report.json`. The pick uses no test person and no label.
- **R_stop** is each seed's code at its stopping point; **R20** is its code at step 20,000.

#### Readings (stage 267's measures and words, unchanged)

- **Memorisation:** stage 188's measure as stages 260 S, 266 and 267 read it: stage 222's `memorisation.py`
  (ae0cecd5ed06) on each 512-unit code's top 20 principal components fitted on the training people (d* = .027); each
  seed's own part against the other seeds of its own side (R_stop: the other seeds' stopping points). 1,121 training
  people; 431 new (275 validation and 156 test).
- **Seed agreement a:** stage 260 S's top-20 a (stage 222's `seed_stability.py`, daf32adad324).
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`: the seeds' median view-averaged kernel
  R², averaged over the measures the image reads (whole table; own parts), on the 272 held-out people.
- **Two readings of R_stop, each with stage 267's rules M, B, A and S and its reading words:**
  1. **Against E512** (stage 251's exports): **the two levers together.** The answer: "scan only with early stopping
     is sufficient / prevents it, at a cost / prevents it, cost unresolved / reduces it, not enough / is no help".
  2. **Against R20** (the same runs at step 20,000, paired): **early stopping added to scan only.** The answer:
     "early stopping on scan only is sufficient / …", in the same words. If every read seed stops at step 20,000, it
     reads **does not stop early** and its rules are not read.

#### Rules (stage 267's, unchanged; the reference is E512 for reading 1 and R20 for reading 2)

- **Rule M (R_stop alone):** **not memorised:** in every seed d < d* (.027); **memorised:** in every seed d ≥ d* and
  the memorised share (1 − new agreement / training agreement) ≥ .5; **partly:** anything else.
- **Rule B:** Δ_B = the reference's median drop − R_stop's median drop; margin .08. **less memorisation:** Δ_B ≥ .08;
  **no difference:** |Δ_B| < .08; **more memorisation:** Δ_B ≤ −.08.
- **Rule A (anatomy), each table (whole, own), held out:** Δ_A = M(R_stop) − M(reference), paired resamples.
  **costs anatomy:** Δ_A ≤ −.03, interval below 0; **gains anatomy:** Δ_A ≥ .03, interval above 0; **level:**
  |Δ_A| ≤ .01, interval inside ±.03; **unresolved:** anything else.
- **Rule S:** D = a(R_stop) − a(reference); margin .03. **agrees less:** D ≤ −.03, interval below 0; **agrees more:**
  D ≥ .03, interval above 0; **no different:** |D| < .03; **unresolved:** anything else.
- **Reading:** **sufficient:** "not memorised", rule A not "costs anatomy" on either table, rule S not "agrees less",
  and no unresolved cost whose point is at or below −.03; **prevents memorisation, at a cost:** "not memorised" with
  a cost word (named); **prevents memorisation, cost unresolved:** "not memorised", no cost word, an unresolved cost at
  or below −.03; **reduces it, not enough:** not "not memorised", rule B "less memorisation" (costs named); **no
  help:** rule B "no difference" or "more memorisation".

#### Gates (if R_M, R_S, R_A, R_R or T fails, nothing is read)

- **R_M, R_S, R_A (stage 267's):** E512's own-part drops equal stage 260 S's (.466824, .489592, .439119), its median
  top-20 a equals .917144 and its held-out M equals stage 251's (.227639 whole, .187444 own), each within .002.
- **R_R (the re-exports):** R's step-20,000 and step-10,000 codes exported here give stage 267's drops for R (.273788,
  .309993, .304695) and R_10k (.122985, .110492, .131748), R20's held-out M is stage 267's R's (.276294 whole,
  .230751 own) and its median top-20 a is stage 267's (.965500), each within .002.
- **A (stage 188's):** ae512's own part (stage 175) drops by d* or more in at most one seed; otherwise rule M reads
  "unresolved".
- **T:** a seed counts if its validation curve holds all eleven evaluations (0 to 20,000, every 2,000, finite) and all
  ten checkpoints are exported, each export holding E512's people in E512's order and recording its checkpoint's
  step. At least two seeds; with two, the readings say so.
- **P (the pick):** the stopping points the cluster scored are the ones the rule gives from the curves in `score.json`,
  re-derived on the PC; the curve files copied back equal those curves; the log's three-decimal losses agree with
  them.
- R's runs passed stage 267's gate L (the training InfoNCE fell from 3.4–4.4 to .005–.006).

#### Plain explanations, named before the results

- **A flat curve picks by noise.** From 8,000 steps R's validation losses differ in the third or fourth decimal. Which
  of 8,000, 12,000 or 16,000 steps a seed stops at is close to chance, so R_stop is "R at about 8,000–16,000 steps",
  not a tuned stop. The rule is stage 267's, unchanged, so R_stop joins the two levers as stage 267 defined them. No
  rule fitted to this curve is added: it would be chosen knowing the curve.
- **Coarser checkpoints.** R kept one every 2,000 steps (K every 1,000). The rule's picks are at 8,000 or later, so
  this does not bind the rule; but the trajectory has no 1,000-step code.
- **Less training.** An earlier code is narrower (rank 30–37 against 39) and may memorise less for that reason alone.
  Rule A reads the anatomy; each code's participation ratio is described.
- **The pick uses the validation people,** who are 275 of the 431 new people in the memorisation measure and part of
  the 272 held-out people in M. Described: R_stop's and R20's drops with the 156 test people alone (no d* at that n).
- **Seeds at different steps.** If one seed stops at 16,000 and the others at 8,000, its own part is read against
  codes from another step, as K_stop's was in stage 267.
- **Neighbouring checkpoints swing.** In stage 267, K's median drop moved by up to about .1 between neighbouring late
  checkpoints (16,000 / 17,000 / 18,000: .416 / .305 / .411). Described: every checkpoint's drops.
- **Rerun noise.** Reading 1 compares different runs: in stage 267 a rerun of E512 (K20) moved the median drop by .083,
  about rule B's margin. Reading 2 compares checkpoints of the same runs.
- **The device.** The exports run on CPU, stage 267's on GPU: the same weights, rounding apart. Gate R_R.

#### Described (no rule)

- Every seed's own-part training and new agreement, drop and memorised share; the whole code's drops.
- **R's trajectory**, at every 2,000 steps from 2,000 to 20,000: each seed's drop and the step's rule M word, held-out
  M on both tables, a, participation ratio; the validation curves; each seed's stopping point; the earliest step, if
  any, at which every seed's drop is under d*, with its M.
- R20 against E512 (stage 267's R, re-exported); the largest difference between the re-exported step-10,000 and
  step-20,000 codes and stage 267's exports of them.
- Cross-arm agreement: E512's seeds predict R_stop's top 20, and R_stop's E512's.
- M on all 982 people with FreeSurfer anchors, both tables, every code.
- Stage 267's K_stop (median drop .206, held-out M .241 / .190, a .951), quoted beside R_stop, not re-scored: another
  run, so the difference is described only.

#### Expectation (before results, low confidence)

- **Stopping points:** 8,000 for seed 2; 8,000, 12,000 or 16,000 for seed 42; 8,000 or 16,000 for seed 1.
- **R_stop's median drop about .10–.20**, between R's .11–.13 at 10,000 steps and .27–.31 at 20,000; rule M
  "memorised" (R's memorised share at 10,000 is .59–.69).
- **Reading 1 (against E512): reduces it, not enough**, with gains: anatomy on both tables (R at 10,000 reads .279 /
  .231 held out against E512's .228 / .187) and agreement.
- **Reading 2 (against R20): reduces it, not enough** if the seeds stop at 8,000–12,000; **no help** if two stop at
  16,000. Anatomy level; agreement more or no different.
- **Trajectory:** drops at 2,000 steps about .03–.08; probably no step with every seed under d*.
- So the two levers together still memorise; early stopping adds to scan only only if it stops near 8,000.

#### To build

- `score272.py` (cluster scoring and PC rules; stage 267's scorer adapted: sides E512, R at each checkpoint, R_stop
  and ae512; R's stopping rule every 2,000 steps; the two readings; gate R_R) and `test_score272.py`.
- `job_s272.sh` (one CPU job: the checkpoint folders, the thirty exports with their step check, the validation curves,
  the comparison with stage 267's exports, the scoring), `submit_s272.sh` (with `DRY=1`) and `wait_s272.sh` (stage
  267's watcher, reading Run:ai's running pods and wanting three terminal polls in a row).
- **Checked before submission:** the tests; a dry run of the submission.

#### Runs as

- One CPU job (16 cores): thirty exports, then the scoring. Only aggregates come back. Writes `stage272/` (the code)
  and `adni/stage272/` (checkpoint folders whose `model.pt` links to the run's checkpoint, exports, curves, scores) on
  the cluster; stage 267's folders are only read. The submission needs the user's OK.
