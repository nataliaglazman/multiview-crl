# Stage 228: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 228: does C's pipeline carry the 2 mm seed-agreement gap? The autoencoder's encoder and loss together on C's pipeline (P), then without the shifts and rotations (P−J) and without the residual channel (P−Q) (training; rules written 16 Dec about 09:45, before this stage's code exists or any of its runs; the user asked "can we do the ablations with shifts and rotations etc.?", desktop session af482f27)

- **Why.**
  - Stage 222 read "neither swap moves agreement". The autoencoder's loss on C's network (A .715) and the InfoNCE on
    the autoencoder's encoder (E .744) both agree like C (CV .733), not like ae20 (.887). Its reading, fixed before
    results: the gap sits in what both arms keep from C (the moves, the code batches, the residual channel, the
    last-step export, C's optimizer settings) or in how network and objective combine.
  - Stage 222 filled three cells of a network × objective table on C's pipeline: (C's network, InfoNCE) = CV,
    (C's network, reconstruction) = A, (the autoencoder's encoder, InfoNCE) = E. ae20 has (the autoencoder's encoder,
    reconstruction) on its own pipeline. The fourth cell on C's pipeline is missing, and it separates the two
    explanations: if the autoencoder's own network and loss agree like ae20 on C's pipeline, the pipeline is not the
    gap; if they agree like CV, it is.
  - Two pieces of C's pipeline are already read on C itself: code batches against uniform batches (stage 189, D −.002)
    and stronger moves (stage 196, 6 voxels and 6°, D +.007). Neither moves C's agreement. Moves at 3 voxels and 3°
    against none were read on C only at 64 units, for anatomy (stage 187), not agreement. Neither moves nor the
    residual channel has been read on the autoencoder.
  - **Known before these rules:** stages 184–222's results, stage 222's included.
- **Arms.** Seeds 42, 1, 2 each; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read step 20,000.
  - **P, the fourth cell.** Stage 222's E (the autoencoder's encoder per view, its 20 linear outputs the code) trained
    with stage 222's A's loss alone (each view's code rebuilds its clean scan through stage 144's decoder, stage
    120's foreground-weighted squared error, weight 1). Everything else is C's pipeline as stage 222 ran it: the two
    input channels, shifts of 3 voxels and rotations of 3°, code batches (anchor and its 31 nearest in P's own code,
    rebuilt every 500 steps), C's optimizer, learning rate and clip, 20,000 steps and the last step's export.
  - **P−J, P without the moves:** P with `--jitter 0 --rotate 0`.
  - **P−Q, P without the residual channel:** P without `--residual` (the scan alone, as ae20).
  - All nine jobs run on V100-32GB, like stages 205, 206, 220 and 222. The job logs record each GPU.
  - Code batches are not ablated: stage 189 found them inert on C, and a per-subject reconstruction loss on a network
    without batch statistics sees the batch only through gradient noise. The export is not ablated by training; it is
    described from the kept checkpoints (below).
- **References.** CV (stage 220's three seeds; trained and exported) and ae20 (stage 157's `ae96_u20`, seeds 42, 1, 2),
  as stage 222 reads them. Stage 222's A and E are described beside them.
- **Measure.** Stage 222's: stage 184's a through stage 205's copy of `seed_stability.py` (daf32adad324), settings
  unchanged (K′, five folds, every whitened direction once, views separately and averaged, all 1,552 subjects, median
  over the six ordered pairs; 1,000 subject resamples shared by every arm).
- **Margin m = .03:** stage 184's null at this n with three seeds per arm (95th percentile of |D| .022), as stage 222.
- **Gates.** If any fails, nothing is read.
  - **R:** C .723885 and ae20 .887425 reproduce, each within .002 (stage 222).
  - **T:** at least two seeds per arm trained to step 20,000 and exported, the same subjects in the same order.
  - **L:** for every seed of every arm, the training reconstruction loss (the 50-step average) at step 20,000 is at
    most half its step-50 value (stage 222's L2).
- **Rule P (does C's pipeline carry the gap?)** D_P = a(P) − a(CV), Δ_P = a(P) − a(ae20), each with its interval.
  - **The pipeline, all of it:** Δ_P ≤ −m with the interval below 0, and |D_P| < m.
  - **The pipeline, part of it:** Δ_P ≤ −m with the interval below 0, and D_P ≥ m with the interval above 0.
  - **Not the pipeline:** |Δ_P| < m.
  - Anything else is described.
- **Rules J and Q (which piece?)**, each against P: D_J = a(P−J) − a(P), D_Q = a(P−Q) − a(P).
  - **The piece lowers agreement:** D ≥ m with the interval above 0.
  - **Not the piece:** |D| < m.
  - **The piece raises agreement:** D ≤ −m with the interval below 0.
  - Anything else is described.
  - J and Q are read only if rule P reads "the pipeline, all of it" or "part of it". Otherwise they are described.
- **Reading together (fixed before results).**
  - **Not the pipeline:** the autoencoder's encoder and loss agree like ae20 even on C's pipeline. The gap is how
    network and objective combine: neither alone (A, E) agrees, both together do. Stage 184's comparison is then about
    the pair, and the next question is what in that pair settles the code.
  - **The pipeline (all or part), and J lowers agreement:** the shifts and rotations carry it, in the share D_J
    covers. Since stage 187 found that dropping them costs C's anatomy, this is a trade, not a fix, and is said so.
  - **The pipeline (all or part), and Q lowers agreement:** the residual channel carries it, in the share D_Q covers.
  - **The pipeline (all or part), and neither J nor Q:** the gap sits in what P keeps from C beside them (the code
    batches, the last-step export, C's optimizer, learning rate and clip). Those are moved next, one at a time.
  - **Both J and Q lower agreement:** both are named, with their shares described, not added.
  - Anything else is described as it comes.
- **Plain explanations, named before the results.**
  - **Seed noise:** three seeds per arm; the margin is the null's.
  - **The training settings:** C's optimizer, learning rate and clip are not ae20's (AdamW at 1e-3, no clip). If P
    reads "the pipeline", these are part of what P keeps from C, and are named beside the pipeline, not told apart
    from it here.
  - **Not settled at step 20,000:** stage 222's A was still moving (a .589 at step 10,000, .715 at 20,000). Described:
    a at step 10,000 for each arm, and its step 10,000 − step 20,000 difference.
  - **The stopping:** ae20 keeps its best validation epoch; P keeps its last step. Described: a at the kept checkpoint
    (every 2,000 steps) with the lowest held-out reconstruction loss, per seed. That selects on the 431 new subjects
    the measure also uses, so it is described only.
  - **Overfitting without moves:** P−J sees each training scan unmoved, about 570 passes over 1,121 subjects (stage
    187: training top-1 1.000 without moves). Described: P−J's held-out against training reconstruction loss, beside
    P's and ae20's (.288).
  - **P−Q changes the first layer:** one input channel in place of two. Named; not separable here.
- **Described:**
  - a for stage 222's A and E beside P, and the four cells of the network × objective table on C's pipeline.
  - Cross-arm a: P → ae20 and ae20 → P; P → A and A → P.
  - Each arm's P (variance-weighted agreement) and per-direction spectrum; stage 188's own-part drop and the whole-code
    T1–FLAIR match on new subjects.
  - Stage 187's anatomy M (whole table and the measures' own parts) for each arm against CV and ae20.
  - Each run's step-20,000 log lines: training and held-out reconstruction loss, held-out InfoNCE (logged, untrained).
- **Expectation (before results), low confidence:** P "the pipeline, all of it" (a about .74); J "the piece lowers
  agreement" (D_J about +.06); Q "not the piece". Reasons: A and E both sit at CV's level whichever network or loss they
  carry, and the moves are the one piece every C-pipeline arm shares that ae20 lacks and that acts on the input.
- **To build:** a copy of stage 222's `warm.py` (1ce1815b5411) that accepts `--recon-only` with `--backbone ae` (P),
  everything else refused as now. Checked before submission: with the change unused the copy leaves stage 222's A and
  E exactly (stage 222's `check_copy`); P, P−J and P−Q each train a few steps, differ from their untrained twins and
  reload for export. If the trainer refuses a flag combination these arms need, the change is recorded here before
  any run.
- **Runs as** nine V100 jobs, then one CPU scoring job (stage 222's `remedies222.py` with the arms changed). Only
  aggregates come back. Each needs the user's OK.
- **Built (16 Dec, about 10:10; desktop session af482f27, the user: "Build it").** Nothing submitted: the nine training
  jobs and the scoring job need the user's OK.
  - **Trainer:** `warm.py` 9a37181e57fe, stage 222's copy (1ce1815b5411) with one change: `--recon-only` is accepted
    with `--backbone ae` (arm P), and `--backbone ae` accepts the reconstruction weight `--recon-only` sets. Every other
    option is refused as before. No flag combination these arms need was refused.
  - **Arms as run:** stage 222's job flags with `--backbone ae --recon-only`; P `--residual --jitter 3 --rotate 3`
    (`..._j3_aerecon_sS`), PJ `--residual --jitter 0 --rotate 0` (`..._j0_aerecon_sS`), PQ `--jitter 3 --rotate 3`
    (`..._j3_nores_aerecon_sS`).
  - **Export:** `export228.py` e39d2e2c8bc3 (stage 222's, pointed at this copy). `job_train.sh` 14bc896ea77f also
    exports the step-10,000 checkpoint and the kept checkpoint (steps 2,000–20,000) with the lowest held-out
    reconstruction loss, both described.
  - **Scorer:** `remedies228.py` 5613dbdc6cc4: rules P, J and Q as written; J and Q read only when P reads the pipeline.
    One reading made explicit in code: "neither J nor Q" means both read "not the piece"; J lowers with Q anything else
    reads "the shifts and rotations carry it" (likewise for Q); any other mix is described. ae20 joins the anatomy
    readout (stage 222 left it out), so each arm's M is described against CV and against ae20. `test_remedies228.py`
    8a408844c70e: 14 tests pass. `batches.py`, `memorisation.py` and `seed_stability.py` are stage 205's, unchanged.
  - **Scripts:** `job_s228_score.sh` 1be71cb101f7, `submit_s228.sh` edb4b1e7f814, `wait_s228.sh` c8f8cd4e5e5b (no CV
    wait: stage 220's CV is exported).
  - **Copy check** (`check_copy.txt`; `check_copy.py` deab2841ef2d; CPU, synthetic stand-in bank). CHECK COPY PASSES.
    - The recipe, stage 222's A and stage 222's E leave stage 222's copy's model and report exactly (difference 0).
    - P, PJ and PQ train: their encoders move from their untrained twin, nothing else in the network moves, the
      decoders are saved at weight 1, the held-out reconstruction loss is logged, and each reloads for export with
      finite 20-unit codes equal to its encoders' linear maps. PQ's encoders read one channel.
    - P starts from E's untrained network exactly.
    - The rules' check "P at τ 0.3 equals P" cannot run (`--backbone ae` refuses `--tau`, as in stage 222). In its place
      the copy ran through a wrapper that triples the global InfoNCE: P is unchanged (difference 0) and E, the control,
      moves (.00091). So P trains nothing through the InfoNCE.
    - Seen in the check: after 6 steps PJ's encoders differ from P's by at most 2.4e-5 (P moved .00057 from its start)
      and the held-out losses agree to 9 decimals. AdamW's first steps move each weight by about ±lr whatever the
      gradient's size, so a few steps barely separate them. The code path was read: the code is computed from the moved
      images (`x = jitter(...)`) and rebuilds the unmoved scan (`clean`), so the moves reach P and not PJ.
  - **Export check** (`check_export.txt`; `check_export.sh` faeda640e3b9). EXPORT PATH PASSES for all three arms: the
    final, step-10,000 and best-checkpoint exports, with the job's own best-checkpoint snippet cut from `job_train.sh`,
    against the cluster's `adni_width.py` (04369a9e05ec). In 4 steps the best checkpoint was always the last, so the
    job's branch that copies an earlier `model_NNNNN.pt` was not exercised (the name is the trainer's own
    `model_{step:05d}.pt`).
  - **Dry run** (`DRY=1 bash submit_s228.sh`): every check passes (tests, the copy check for this copy, the cluster's
    modules, CV's, A's, E's and ae20's inputs present, no stage 228 run or job, runai logged in).
  - **Expected cost:** stage 222's E took about 8 hours a seed on a V100 and A about 10.5; P's network is E's, so about
    8–9 hours a run, nine runs.
- **Submitted (16 Dec 10:17; the user: "Yes, submit").** `submit_s228.sh` passed its checks again, copied the eight
  files into the cluster's `stage228/` (checksums checked) and created `burden-s228-{p,pj,pq}-s{42,1,2}` (V100 only).
  By 10:20 all nine were running, each on a Tesla V100-SXM2-32GB, with warm.py 9a37181e57fe, the autoencoder's encoder
  and "reconstruction only" in its log. `wait_s228.sh` watches on the PC (PID in `wait.pid`, log `wait.log`); it
  submits `burden-s228-score` once the nine runs end, then reads the rules into `rules.txt`.
- **Stopped before step 20,000; nothing scored (found 16 Dec 12:40, desktop session 81035b23).** All nine jobs left
  Run:ai about 11:55: none is in `runai training standard list`, and describe says "workload not found". The cluster
  logs stop at 11:55–11:56, at steps 3,750–3,900 (P, PJ) and 6,300–7,000 (PQ), with no traceback. `wait_s228.sh`
  counted three "not found" polls, logged "gate T fails; not scoring" and exited at 12:08. Other jobs in the project
  were untouched. The cause is not recorded. No result was read. A rerun from step 0 needs the user's OK, and
  `submit_s228.sh` refuses while the partial runs (`adni/runs/...aerecon_sS`) and their logs exist.
