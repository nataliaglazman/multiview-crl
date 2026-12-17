### Stage 222: is the 2 mm seed-agreement gap the objective or the network? The autoencoder's loss on the contrastive network (A), and the contrastive loss on the autoencoder's encoder (E) (training; rules written 15 Dec about 14:05, before this stage's code exists or any of its runs; the user said "Draft the rules" to "Shall I draft rules for the matched-architecture control?", desktop session 21539cb7)

- **Why.**
  - Stage 184: at 2 mm and 20 units the autoencoder's seeds agree more than the contrastive seeds (a .887 against
    .724, D −.164). Seed noise, the readout, the weighting and width do not explain it.
  - On synthetic data, where both objectives share one encoder, its starting weights and the seeds, the contrastive
    seeds agree more at every width (D +.065 to +.150). On ADNI they do not share one. Stage 184 named this and left
    it untested ("the encoders differ between the objectives on ADNI but not on synthetic").
  - On ADNI the two codes differ in almost everything but the loss:

    | | ae20 (stage 157's `train_ae.py`) | C (stage 131's `warm.py` recipe) |
    |---|---|---|
    | network | one per view: four stride-2 convolutions, flatten, one linear map | backbone, TailCode (BatchNorm gauge, tail means), head |
    | input | the scan | the scan and its normative residual |
    | moves | none | shifts 3 voxels, rotations 3° |
    | batches | uniform, 32 | an anchor and its 31 nearest subjects in code |
    | stopping | best validation epoch (patience 50) | step 20,000, the last step exported |

  - Stages 187–206 treated the gap as the objective's (memorisation, the loss running out). If it is the network's or
    the pipeline's, those remedies were aimed at the wrong thing. One arm per side settles which.
  - **Known before these rules:** stages 184–206's results; stages 219 and 220 not yet read.
- **Arms.** Seeds 42, 1, 2 each; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read step 20,000.
  - **A, the autoencoder's loss on the contrastive network.** Stage 131's recipe with the multiview objective
    removed (the global InfoNCE and the prediction term, `--predict-weight 1` → 0). The only loss is stage 206's
    reconstruction term: each view's exported 20-unit code goes through its own copy of stage 144's decoder and
    rebuilds that view's clean scan, with stage 120's foreground-weighted squared error, weight 1. Everything else is
    C's: the network, the two input channels, the moves, the code batches (neighbourhoods in A's own code), the
    optimizer, learning rate and clip, 20,000 steps and the last step's export.
  - **E, the contrastive loss on the autoencoder's encoder.** Stage 131's recipe with C's network (backbone,
    TailCode, head) replaced by `train_ae.py`'s encoder at 96³: four stride-2 convolutions (16, 32, 64, 64 channels,
    GELU), flatten and one linear map to 20 units, one network per view, taking the recipe's two input channels. The
    global InfoNCE is the recipe's (each view standardized over the batch, cosine, τ 0.1, cross-view negatives, both
    directions). The prediction term is dropped, since it reads C's backbone map through TailCode's gauge, which E
    lacks (named below). Everything else is C's.
  - All six jobs run on V100-32GB, like stages 205, 206 and 220. The job logs record each GPU.
- **References.**
  - **The contrastive reference:** stage 220's CV (C retrained on V100s) if at least two of its seeds are trained to
    step 20,000 and exported when this stage is scored; otherwise stage 131's C (A100). Which one is used is fixed by
    that check alone, before any result of this stage is read. The other is described when it exists.
  - **ae20:** stage 157's 20-unit 2 mm autoencoders (`ae96_u20`), seeds 42, 1, 2, as stages 184 and 219 read them.
- **Measure.** Stage 184's a through stage 205's copy of `seed_stability.py` (daf32adad324), settings unchanged: K′,
  cross-fitted over five folds, every whitened direction counted once, views read separately and averaged, all 1,552
  subjects, median over each arm's six ordered pairs. Intervals from 1,000 subject resamples shared by every arm.
- **Margin m = .03.** Stage 184's null at this n with three seeds per arm (34 repeats): the 95th percentile of |D| is
  .022, under the .03 floor. Same statistic, same n and same number of seeds, so no new simulation is needed.
- **Gates.** If any fails, nothing is read.
  - **R (replication):** the median a of C equals .723885 (stages 205 and 219) and of ae20 .887 (stage 184), each
    within .002. CV, if it is the reference, is not gated.
  - **T:** at least two seeds per arm trained to step 20,000 and exported, every code with the same subjects in the
    same order.
  - **L (each arm trained):** A's held-out reconstruction loss at step 20,000 is at most half its first logged value;
    E's cross-view top-1 among new subjects at step 20,000 is at least .10 (chance about .002).
- **Rules.** With the reference X: D_Y = a(Y) − a(X) and Δ_Y = a(Y) − a(ae20), each with its interval.
  - **Rule O (A: does the objective carry the gap?)**
    - **The objective, all of it:** D_A ≥ m with the interval above 0, and Δ_A > −m.
    - **The objective, part of it:** D_A ≥ m with the interval above 0, and Δ_A ≤ −m with the interval below 0.
    - **Not the objective:** |D_A| < m.
    - Anything else is described (D_A ≤ −m included).
  - **Rule N (E: does the network carry the gap?)**
    - **The network, all of it:** D_E ≥ m with the interval above 0, and Δ_E > −m.
    - **The network, part of it:** D_E ≥ m with the interval above 0, and Δ_E ≤ −m with the interval below 0.
    - **Not the network:** |D_E| < m.
    - **The autoencoder's encoder agrees less:** D_E ≤ −m with the interval below 0.
    - Anything else is described.
- **Reading together (fixed before results).**
  - **O the objective, N not the network (or agrees less):** the gap is the objective's. On this network and
    pipeline, reconstruction settles on one code and InfoNCE does not. Stages 187–206's line (memorisation, a loss
    that runs out) stands.
  - **O not the objective, N the network (all or part):** the gap is the network's. Stage 184's ADNI result compared
    networks, not objectives, and the synthetic result (contrastive more stable with a shared encoder) is the one about
    objectives. The next question is which part of C's network (TailCode, its gauge, the head).
  - **O not the objective, N not the network:** neither swap moves agreement, so it sits in what both arms keep from
    C (the moves, the code batches, the residual channel, the last-step export) or in how network and objective
    combine. Then ae20 is moved onto C's pipeline one piece at a time.
  - **O and N both carry part:** both contribute; the two shares are described, not added.
  - Anything else is described as it comes.
- **Plain explanations, named before the results.**
  - **Seed noise:** three seeds per arm; the margin is the null's.
  - **The GPU:** C trained on A100s, these arms on V100s; hence CV as the reference when it exists.
  - **A coarser code:** a reconstruction code may agree more only because it keeps the image's largest variance
    (intensity, size, scanner), which every seed reproduces (stage 184's "reproducible is not content"). Described:
    stage 187's anatomy M (whole table and the measures' own parts) and stage 188's whole-code T1–FLAIR match on new
    subjects, for A, E, the reference and ae20.
  - **A's training settings:** the learning rate and clip were set for InfoNCE; A may train worse than ae20 for that
    alone, and an undertrained code may agree less. Described: A's held-out reconstruction loss at step 20,000
    against ae20's best validation loss (the same loss; ae20 sees no moves).
  - **E is two changes:** the network and the dropped prediction term. If N reads "the network", the prediction term
    is named beside it, and the two are not told apart here.
  - **E's flatten and linear map are tied to position:** under the recipe's shifts it must learn tolerance in its
    weights. Gate L catches a run that fails to train; a run that trains poorly but passes is described by its
    top-1 and held-out loss.
  - **The export:** both arms export the last step, as C does; ae20 keeps its best epoch. Described: a at step
    10,000 for A and E from the kept checkpoints (stage 204: C-like codes agree most there).
- **Described:**
  - a(A → ae20) and a(ae20 → A): does A reach the autoencoder's code? a(E → X) and a(X → E).
  - Each arm's P and per-direction spectrum of a; stage 188's own-part drop and memorised share.
  - Each run's step-20,000 log lines (training and held-out loss; top-1 among training and new subjects for E).
- **Expectation (before results), low confidence:** O "the objective, part of it" (D_A about +.10, Δ_A about −.06);
  N "not the network" (D_E about −.02). Reasons: with a shared encoder on synthetic data the objectives already swap
  places, and stage 206's reconstruction term at one rule-set weight moved C by +.05.
- **To build (as written before the build; built 15 Dec, see Built below):** a copy of stage 205's `warm.py` (74ad37258a12) with two flags, off by default:
  `--recon-only` (arm A) and `--backbone ae` (arm E). Checked before submission: with both off the copy leaves the
  original's model exactly (stage 205's `check_copy`); each arm trains a few steps and reloads for export. If the
  trainer refuses a flag combination these arms need, the change is recorded here before any run.
- **Runs as** six V100 jobs, then one CPU scoring job (stage 205's `remedies.py` with the arms changed, ae20 loaded as
  stage 219 loads it). Only aggregates come back. Each needs the user's OK.
- **Amendment L1 (15 Dec, about 17:45, before any run; desktop session 21539cb7).** Gate L's test for E is replaced.
  - **Why:** the smoke run (6 steps, synthetic stand-in bank) showed an untrained E matching the two views well above
    chance: top-1 .42 among 32 stand-in subjects at step 0 (chance .03). A random flatten-and-linear map of two images
    on one grid already matches them, so E's top-1 cannot show that E trained.
  - **Now:** E passes L if its training InfoNCE (the 50-step average the trainer logs) at step 20,000 is at most half
    its first logged value (step 50). E's top-1 among new subjects at steps 0 and 20,000 is described.
  - A's test is unchanged.
- **Built (15 Dec, about 19:00; desktop session 21539cb7).** Nothing submitted: the six training jobs and the scoring
  job need the user's OK.
  - **Trainer:** `warm.py` 1ce1815b5411, stage 205's copy (74ad37258a12) with two flags, off by default.
    - `--recon-only` (A): the reconstruction term alone at weight 1. The global InfoNCE is logged and trains nothing;
      the held-out reconstruction loss is logged at every evaluation.
    - `--backbone ae` (E): `train_ae.py`'s encoder per view; its 20 linear outputs are the code (`FlatCode`, identity
      gauges, in place of `TailCode`).
    - Each refuses every option its arm does not use.
  - **Export:** `export222.py` 4fbed4b68f2c, `adni_width`'s export unchanged, with E's runs reloaded by
    `warm.load_ae_run`.
  - **Scripts:** `job_train.sh` 1958348cdffc (it also exports the step-10,000 checkpoint, described);
    `job_s222_score.sh` 6308c205da18; `submit_s222.sh` 03c8a1c5d04c; `wait_s222.sh` 601d1ea97c06.
  - **Scorer:** `remedies222.py` abfbd6fcd563. `test_remedies222.py` 9d80d0c6f985: 13 tests pass. `batches.py`,
    `memorisation.py` and `seed_stability.py` are stage 205's, unchanged.
  - **Copy check** (`check_copy.txt`; `check_copy.py` 5b859a51b832; CPU, synthetic stand-in bank). CHECK COPY PASSES.
    - With the flags off the copy leaves the original's model exactly (largest difference 0, reports equal);
      `--backbone recipe` gives 0; stage 206's R against stage 205's copy gives 0.
    - Arms A and E train: each moves from its own untrained twin (largest difference .00049 and .00060), and each
      reloads for export.
    - E moves only its encoders, both views start from the same weights, and its exported code is each view's linear
      map output.
    - A at `--tau 0.3` equals A exactly, so the InfoNCE trains nothing in A.
  - **Export check** (`check_export.txt`; `check_export.sh` e2e2e80aa76f). EXPORT PATH PASSES.
    - `job_train.sh`'s export steps, end to end for both arms, on a stand-in bank with the cluster's `adni_width.py`
      (04369a9e05ec).
    - The final model and the mid-run folder (built as the job builds it) export under the names the job tests, at
      the right steps, with finite codes.
  - **Gate L against C's own logs** (aggregate log lines, before any run): C's training InfoNCE falls from 8.4–9.5 at
    step 50 to .017–.020 at step 20,000. So amendment L1's halving is passed by any E that trains at all.
  - **Dry run** (`DRY=1 bash submit_s222.sh`): every check passes (tests, the copy check for this copy, the cluster's
    modules, inputs present, no stage 222 run, runai logged in).
  - **CV:** at 19:00 stage 220's three CV seeds were at step 8,450–8,550 of 20,000, none exported. `wait_s222.sh`
    waits for them, for up to 12 hours after the six runs end, so the reference is CV whenever it can be.
- **Submitted (15 Dec 19:06–19:07; the user: "Yes, submit").** `submit_s222.sh` passed its checks again, copied the
  eight files into the cluster's `stage222/` (checksums checked) and created `burden-s222-a-s{42,1,2}` and
  `burden-s222-e-s{42,1,2}` (V100 only). `wait_s222.sh` watches on the PC (PID in `wait.pid`, log `wait.log`); it
  submits `burden-s222-score` once the six runs and stage 220's CV seeds have ended, then reads the rules into
  `rules.txt`.
  - At 19:08 `a-s1` was training (Tesla V100-SXM2-32GB; its log shows weight 1.0 and "reconstruction only"); the
    other five were being created or waiting for a GPU.
  - Stage 221's CPU job (`burden-s221`, another session's) was evicted by the scheduler at 19:06:54, the second these
    jobs arrived ("bin packing (resource consolidation)"), and restarted on another node at 19:07:06. Not touched here.
- **Amendment L2 (15 Dec, about 19:30, after submission and before any of A's held-out values past step 0; desktop
  session 21539cb7; the user: "Yes, amend").** Gate L's test for A is replaced.
  - **Why:** the scorer passes gate L for an arm only if every seed passes, and any failed gate leaves both rules
    unread. Evidence from before these runs puts a well-trained A close to the old bar (held-out reconstruction loss
    at step 20,000 at most half its step-0 value, about .373):
    - ae20, stopped early on validation, reaches .288 on new subjects (T1 .26, FLAIR .315), 39% of its untrained
      value.
    - Stage 206's R (the same decoder and loss, beside the InfoNCE) brought its training reconstruction loss to
      .308–.311 at step 20,000, 41–42% of its step-50 value (.743–.746).
    - An A that trained as well as these, for 20,000 steps on another network with no early stopping, could end
      anywhere around .30–.38 on new subjects, either side of the bar.
  - **Now:** A passes L if its training reconstruction loss (the 50-step average the trainer logs; the only term A
    trains) at step 20,000 is at most half its first logged value (step 50). This is the same form as E's (L1).
    - An A that does not train stays near .74 and fails.
    - Neither the old test nor this one is known to fail an A whose decoder learns only the average scan: that loss is
      not measured here (R's training loss was .52 at step 200 and .45 at step 500).
    - A's held-out reconstruction loss at steps 0, 10,000 and 20,000 is described, beside ae20's .288.
  - **Seen when amended:** A's step-0 held-out losses (.745–.750), seed 1's step-50 training line (reconstruction
    .744) and the watcher's step counts (A at steps 350–400 at 19:23). Nothing from step 2,000 on.
  - **Files:** `remedies222.py` 9f1456921f24, on the PC and in the cluster's `stage222/` (checksums equal; scoring not
    yet submitted); `test_remedies222.py` b44e8adf6921, 13 tests pass.
- **Trained and scored (16 Dec; read 09:13, desktop session af482f27).** All six runs reached step 20,000 by 05:45, and
  stage 220's three CV seeds by 05:25 (`DONE_*` for each). The Run:ai login had lapsed, so `wait_s222.sh` retried the
  scoring submission from 05:46 until the user logged in; `burden-s222-score` ran 08:26–08:39 with 0 errors and the
  watcher wrote `rules.txt`, `rules.json` and `score.json`.
  - **The reference is CV** (stage 220's three seeds trained and exported), by the check fixed before results.
  - **Gates pass.** R: C .723885 and ae20 .887425, both exact. T: three seeds per arm. L (as amended by L1 and L2): A's
    training reconstruction .741–.744 → .308–.311; E's training InfoNCE 6.19–7.09 → .010–.011.
  - G = a(ae20) − a(CV) = +.154 [+.150, +.161] (described).
  - **RULE O (A): NOT THE OBJECTIVE.** D_A = −.018 [−.039, −.002], Δ_A = −.172 [−.194, −.158]; a A .715, CV .733,
    ae20 .887.
  - **RULE N (E): NOT THE NETWORK.** D_E = +.011 [+.004, +.017], Δ_E = −.144 [−.151, −.139]; a E .744.
  - **Reading: neither swap moves agreement.** It sits in what both arms keep from C (the moves, the code batches, the
    residual channel, the last-step export) or in how network and objective combine. The next step fixed before
    results: move ae20 onto C's pipeline one piece at a time.
  - **Plain explanation not ruled out: A's training settings.**
    - A's held-out reconstruction at step 20,000 is .414, .473 and .387 (step 0 .745–.750), against ae20's best
      validation .288 (T1 .26, FLAIR .315). Its training reconstruction (.308–.311) equals stage 206's R's, so A fits
      the training subjects as R does and generalises worse than ae20.
    - A was still moving: a .589 at step 10,000 against .715 at step 20,000 (D −.127 [−.146, −.114]). E was not
      (.770 at step 10,000, +.026 over step 20,000, like C in stage 204).
    - So "not the objective" holds for this pipeline at 20,000 steps; an A trained to a settled code was not tested.
  - **Described:**
    - A against C: D −.009 [−.029, +.008]; E against C: D +.020 [+.014, +.026]; CV − C: +.009 [+.004, +.014].
    - P (variance-weighted): A .879, E .757, CV .805, ae20 .954. A's strongest directions agree like the autoencoder's;
      its weak ones do not. E's spectrum is flatter than CV's.
    - Cross-arm a: A → ae20 .526, ae20 → A .722 (ae20 holds most of A, A holds about half of ae20); E → CV .581,
      CV → E .439.
    - Memorisation: A's own part is about 0 (training .00, new −.10 to −.01), like ae20's; its whole-code T1–FLAIR
      match on new subjects is .44–.58 (ae20 .64–.65, CV .80–.81). E memorises like C (own part .84–.87 → .10–.16)
      with a lower T1–FLAIR match on new subjects (.71–.73).
    - Anatomy M, whole table: A .155 and E .160 against CV .180 (Δ −.025 [−.035, −.015] and −.019 [−.029, −.010]).
      The measures' own parts: A .072 (Δ −.029 [−.039, −.018]), E .125 (Δ +.025 [+.015, +.034]).
    - Step 20,000: E's top-1 among new subjects .962–.975 (step 0 .145–.180), held-out InfoNCE .17–.20. A's held-out
      InfoNCE 7.5–9.7 (it trains no InfoNCE).
  - **Expectation** (O "the objective, part of it", D_A about +.10; N "not the network", D_E about −.02): wrong on O,
    right on N.
