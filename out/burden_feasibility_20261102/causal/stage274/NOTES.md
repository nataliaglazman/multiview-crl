### Stage 274: does a smaller readout stop scan-only E512 memorising? (training; claimed 20 Dec 00:33, rules written 20 Dec about 00:45, before this stage's code or any of its runs; desktop session 2861382a; the user's words: "shrink the 13,824 → 512 map, e.g. average to a coarser grid before it, or share its weights across positions; - can you test this")

- **Why.**
  - Scan-only E512 (stage 267's arm R: E512 on the scan alone) is the best E512 tried: median drop .305 at step 20,000
    (E512 .467), more held-out anatomy (M .276 whole, .231 own) and seed agreement (a .966). It still memorises, and
    early stopping does not cure it (stage 272: .180 at the rule's stop, .047 even at 2,000 steps).
  - Its encoder is four stride-2 convolutions down to 64 channels on a 6³ grid (427,184 weights), flattened to 13,824
    numbers, then one linear map to the 512-unit code (7,078,400 weights, 94% of all). That map gives every position
    and channel its own weight to every code unit: room to store details of single training people.
  - The **drop** is stage 188's memorisation measure: how much better a person's T1 and FLAIR **own parts** (the part of
    a seed's code the other seeds do not predict) agree among training people than among new people; under d* (.027)
    in every seed is **not memorised**.
- **Known before these rules:** every result in HANDOFF and the stage notes by 20 Dec 00:30 (stages 267 and 272
  included; stage 273, the hybrid encoder, is still training). Nothing of this stage.

#### Arms

- **Each arm is R's job with one change, the readout** (the layers after the fourth convolution). R's job is stage
  267's: stage 267's trainer copy, `cold 20000 2000`, E512's flags with `--cut-residual` (the scan alone, from E512's
  untrained start with the residual channel's weights cut), InfoNCE, code batches (an anchor and its 31 nearest people
  in the arm's own code, rebuilt every 500 steps), jitter 3 / rotate 3°, AdamW 1e-4, batches of 32, checkpoints every
  2,000 steps kept. Seeds 42, 1, 2; 20,000 steps; V100-32GB.

  | arm | the readout after the 64 × 6³ map | readout weights |
  |---|---|---|
  | R (reference, stage 267) | flatten 13,824 → one linear map → 512 | 7,078,400 |
  | **G** (coarser grid) | average over 2 × 2 × 2 cells → 64 × 3³ = 1,728 → one linear map → 512 | 885,248 |
  | **S** (shared across positions) | at every one of the 216 cells the same small network, 64 → 512, GELU, 512 → 512, then the average over cells | 295,936 |

- **The start:** each arm's convolutions start as R's do (E512's untrained draw, the residual channel cut); its readout
  draws its own start from the same seed. Nothing else changes.
- **G** keeps where things are, on a grid twice as coarse (each of 27 cells a 32 mm cube at 2 mm voxels). **S** keeps
  no position at all beyond what the convolutions' features hold (each cell's receptive field is about 46 voxels
  wide): the code is the average of one network's output over the brain, as in Deep Sets.
- **Runs:** `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_{grid3,shared}_s{42,1,2}`; each exports its step
  20,000 and step 10,000 codes on clean scans (stage 267's export, with this stage's loader for the new readouts).

#### Readings (stage 267's measures and words, unchanged; the reference is R)

- **Memorisation:** stage 188's measure (stage 222's `memorisation.py` ae0cecd5ed06) on each code's top 20 principal
  components fitted on the training people (d* = .027); each seed's own part against its own arm's other seeds. 1,121
  training people; 431 new.
- **Seed agreement a:** stage 260 S's top-20 a (`seed_stability.py` daf32adad324).
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`, held out (272 people), whole table and
  own parts.
- **Rules M, B, A, S and the reading**, each arm against R (stage 267's exports, seeds 42, 1, 2):
  - **Rule M (the arm alone):** **not memorised:** in every seed d < d*; **memorised:** in every seed d ≥ d* and the
    memorised share ≥ .5; **partly:** anything else.
  - **Rule B:** Δ_B = R's median drop (.305) − the arm's; margin .08. **less memorisation** / **no difference** /
    **more memorisation**.
  - **Rule A, each table, held out:** Δ_A = M(arm) − M(R); **costs anatomy:** ≤ −.03, interval below 0; **gains
    anatomy:** ≥ .03, interval above 0; **level:** |Δ_A| ≤ .01, interval inside ±.03; **unresolved:** anything else.
  - **Rule S:** D = a(arm) − a(R); margin .03; **agrees less** / **agrees more** / **no different** / **unresolved**.
  - **Reading:** **sufficient** ("not memorised", no cost on either table or in agreement, no unresolved cost at or below
    −.03); **prevents memorisation, at a cost**; **prevents memorisation, cost unresolved**; **reduces it, not enough**
    (not "not memorised", rule B "less memorisation"); **no help** (rule B "no difference" or "more memorisation").
  - **The answers:** G: "averaging to a coarser grid is sufficient / prevents it, at a cost / prevents it, cost
    unresolved / reduces it, not enough / is no help"; S: "sharing the readout across positions …", in the same words.
    Costs are named.

#### Gates (if R_M, R_S, R_A, R_R or T fails, nothing is read; if L fails for a seed, that seed is dropped)

- **R_M, R_S, R_A (stage 267's):** E512's own-part drops (.466824, .489592, .439119), median top-20 a (.917144) and
  held-out M (.227639 / .187444) recomputed here, each within .002.
- **R_R:** R's own-part drops (.273788, .309993, .304695), held-out M (.276294 / .230751) and a (.965500), stage 267's,
  recomputed here within .002.
- **A:** ae512's own part (stage 175) drops by d* or more in at most one seed; otherwise rule M reads "unresolved".
- **T:** at least two seeds per arm trained to step 20,000 and exported, each export holding E512's people in order.
- **L (trained):** the training InfoNCE's 50-step average at step 20,000 is at most half its step-50 value.

#### Plain explanations, named before the results

- **A weaker code memorises less for that reason alone.** Rule A reads anatomy; rule S agreement; each code's
  participation ratio and each run's training and held-out InfoNCE are described.
- **S drops position.** Anatomy that needs to know where (regional volumes) may be lost: a cost under rule A would say
  so. The convolutions' features still carry some position (their receptive fields cover large parts of the brain).
- **The convolutions can memorise too.** 427,184 weights stay in every arm; a readout change cannot remove what they
  store.
- **Rerun noise.** R is another run: in stage 267 a rerun of E512 moved the median drop by .083, about rule B's margin.
  So "less memorisation" needs a median drop of .225 or less, and differences near the margin are noise.
- **Memorisation grows with training** (stage 272: .047 at 2,000 steps to .305 at 20,000 for R). An arm that learns
  more slowly may only be behind. Described: each arm at step 10,000 against R's (.123).
- **Seed noise:** three seeds; the margins and d* come from simulations at this n (stages 184 and 188).

#### Described (no rule)

- Every seed's own-part agreements, drop and memorised share; the whole code's drops.
- Each arm at step 10,000 (drop, held-out M) against R at step 10,000 (stage 267's R_10k exports).
- Cross-arm agreement (R's seeds predict each arm's top 20 and back); participation ratios; M on all 982 people.
- Each run's step-20,000 log lines (training InfoNCE, held-out InfoNCE, top-1 among training and new people), its
  logged validation curve and its GPU.

#### Expectation (before results, low confidence)

- **G: no help, or reduces it, not enough** (median drop .20–.30). The convolutions and the training objective, which
  stage 272 suggests keeps separating training people long after new people are matched, are unchanged.
- **S: reduces it, not enough** (median drop .15–.25), with an anatomy cost or unresolved anatomy on the whole table.
- So a smaller readout alone does not stop the memorisation; if anything stops it here, it is S, at a cost.

#### To build

- `warm.py`: stage 267's trainer copy (cee2a4d38d02) with `--readout {flat,grid3,shared}` (default flat: exactly stage
  267's copy), its loader reading the run's readout; `export274.py`: stage 228's export with this copy's loader.
- `check_copy274.py` on the synthetic stand-in bank, CPU: flat with R's flags trains exactly as stage 267's copy;
  G's and S's convolutions start as R's; G's code depends on the map only through its 2 × 2 × 2 block means and S's
  is unchanged when the cells are shuffled; each trains; refusals; every export equals the trained encoders on clean
  scans, IDs in order, and this export on an R run equals stage 228's.
- `score274.py` (stage 267's scorer adapted) and `test_score274.py`; `job_train.sh`, `job_s274_score.sh`,
  `submit_s274.sh`, `wait_s274.sh` (stage 267's watcher).
- **Checked before submission:** the tests; the copy check; a dry run.

#### Runs as

- Six V100-32GB training jobs (about 4.5 hours each, as R's took), then one CPU scoring job. Only aggregates come back.
  The submission needs the user's OK.

#### Built (20 Dec, 10:25)

- **Files** (sha256, first 12): `warm.py` e881358e74d9, `export274.py` 9be5c7821dcb, `job_train.sh` 9dc5238864f6,
  `check_copy274.py` 98846b885ca6, `score274.py` 189c5181375a, `test_score274.py` da42a0338772, `job_s274_score.sh`
  e5cce2207e8c, `submit_s274.sh` 421c76f24a5c, `wait_s274.sh` 0f0748530c6f, `check96.py` 3f3bc85149d3.
- **Copy check** (`check_copy274.txt`, 00:39) passes. With R's flags this copy leaves the same weights as stage 267's to
  the last bit, with the same report history. G and S start from R's 16 convolution tensors. The readout weights are as
  the rules give (G 262,656 and S 295,936 at the stand-in's edge of 64). Changing the map inside each 2 × 2 × 2 block
  with the block means kept moves G's code by 1.8e-07 and R's by 1.9. Shuffling the cells moves S's code by 3e-08 and
  R's by 2.5. Every export equals the trained encoders on clean scans (largest difference 0). On R's run, export274
  gives stage 228's codes exactly.
- **check96.py** (96³, random input, seeds 42, 1, 2): 427,184 convolution weights in every arm. The readouts have
  7,078,400 (flat), 885,248 (G) and 295,936 (S) weights, as the rules give. Each readout equals a formula written
  separately (largest difference 2.2e-08), and every weight gets a gradient.
- **Tests:** `test_score274.py`, 17 tests, pass.
- **Dry run** of `submit_s274.sh` passes every check: tests, copy check, the cluster's measures and inputs, no stage 274
  run or job.
- **Authorship.** At 10:19 the scoring, watch and submit scripts, `check96.py`, a first `score274.py` and a first
  `test_score274.py` were written into this folder by a writer not in this session's transcript. At 10:20 this
  session's `score274.py` overwrote that scorer. The user then chose to keep this session's scorer and have its tests
  redone ("Keep yours, redo tests"). The other files were read, checked against this scorer and kept unchanged. A
  submission at 10:20 stopped at its first check (the tests) and submitted nothing (`submit.log`).

#### Submitted (20 Dec 10:27, on the user's "Submit it")

- `submit_s274.sh` passed its checks again and submitted `burden-s274-{g,s}-s{42,1,2}`. All six pods were running on
  V100-SXM2-32GB by 10:28. Each log has its readout line (grid3 885,248 weights; shared 295,936). At about step 200
  the steps took 1.39 s (G and S seed 42) or 0.86 s (S seeds 1 and 2), so 20,000 steps take about 5–8 hours.
- The training InfoNCE near step 150–250 is .82–.95 for G and 4.2–5.3 for S. S's code starts nearly the same for
  everyone (an average over cells of one network's output), so its loss starts high. Gate L reads each run against
  its own step 50.
- `wait_s274.sh` (PID 3854150, log `wait.log`) watches the jobs, submits the scoring job once every seed is done or
  failed, copies back `score.json` and `finals.txt`, and writes `rules.txt` and `rules.json`.

#### Results (20 Dec 18:11; `rules.txt`, `rules.json`, `score.json`, `finals.txt`; read by the rules above, unchanged)

All six runs finished on V100s (seen done by the watcher: S seeds 1 and 2 at 15:11, G seed 2 at 17:11, S seed 42 at
17:47, G seeds 42 and 1 at 17:52); the scoring job
`burden-s274-score` ran 17:52–18:10. Every gate passes: L for all six seeds (training InfoNCE G 3.2–3.9 → .007,
S 6.8–7.2 → .012), T (three seeds per arm), R_M, R_S, R_A and R_R reproduce stages 260, 251 and 267 exactly, and A
(ae512 not memorised, median drop .008).

| | median drop (seeds) | rule B against R (.305) | anatomy held out, whole / own (rule A) | seed agreement a (rule S) | reading |
|---|---|---|---|---|---|
| G (coarser grid) | .223 (.213, .231, .223) | +.082: less memorisation | +.001 level / +.002 level | .967 against .966: no different | **reduces it, not enough** |
| S (shared readout) | .305 (.280, .305, .310) | .000: no difference | −.023 unresolved / −.043 costs anatomy | .921: agrees less (−.045) | **no help** (costs anatomy (own), seed agreement) |

- **Answers:** "averaging to a coarser grid reduces it, not enough"; "sharing the readout across positions is no help".
  Both arms still memorise by rule M in every seed (drops .21–.31 against d* .027).
- **G passes rule B by .002.** Its Δ_B is +.082 against the .08 margin, and every G seed's drop sits below every R seed's
  (.213–.231 against .274–.310). The plain explanation "rerun noise" (a rerun moved E512's median drop by .083) was
  named before the results: G's reduction is about one rerun's size, so it is the smallest reduction the rules can see.
- **Not slower learning, not a weaker code (G).** At step 10,000 G's median drop is .119 against R's .123, so G memorises
  as early as R and parts from it only later. G's anatomy is level with R's and its seed agreement no different. Its
  code is a little narrower (participation ratio 41–43 against R's 47–49). Its own part on training people is lower
  (.29–.40 against .39–.45), while on new people it is about R's (median .139 against .118): G stores less about each
  training person; it does not read new people better.
- **S is worse than R, not better.** Same memorisation; a third less own anatomy than R (held-out own M .188, E512's
  level, against R's .231); agreement between seeds falls to E512's level (.921 against .917). Its code is narrow
  (participation ratio about 24). At step 10,000 S already drops .233, more than R's .123 then. Dropping position costs
  anatomy, as the plain explanation said, and does not stop the memorisation; so the convolutions (427,184 weights
  in every arm) or the objective, not the readout's size alone, carry it.
- **Expectation:** G was expected no help or reduces it, not enough (it is the second, at the bottom of the .20–.30
  range); S was expected to reduce it, not enough, at an anatomy cost (it pays the cost and does not reduce it).
- **Held-out InfoNCE** (described): G ends at .042–.045 (R .056), S at .066–.077 (E512 .181). Held-out top-1 is .996–1.0
  in every arm, so neither reads memorisation (R memorises with a flat held-out loss).
- So shrinking the 13,824 → 512 map does not stop scan-only E512 memorising. Averaging to a coarser grid takes off
  about a quarter of R's drop at no anatomy cost; sharing the readout across positions takes off nothing and costs
  anatomy. Nothing in stages 267, 272, 273 or 274 has yet brought the drop near d*.
