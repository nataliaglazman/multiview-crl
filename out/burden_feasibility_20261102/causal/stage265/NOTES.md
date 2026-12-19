# Stage 265: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 18 Dec 17:13 by a session started by desktop session 9dc31f2d (study 3 of the user's four ADNI studies of
18 Dec). The user's words, relayed by 9dc31f2d: "Do ablation studies for tailcode and cross-view prediction features".
In this session the user chose "2×2 on E512", "Beside E's linear map", "Recipe's term, GAP target" and "Old reader
rules, wide described", then asked "can you also run ablations for batchnorm?" and chose "TailCode's BN gauge".

### Stage 265: do the recipe's TailCode, its BatchNorm gauge and its cross-view prediction term add anything when put back on E512? (training; rules written 18 Dec from 17:20, before this stage's code exists or any of its runs)

- **Why.**
  - Stage 251 read "the network": on C's pipeline, at 512 units, InfoNCE on the autoencoder's encoder (E512) reads
    held-out FreeSurfer anatomy better than C's network (c512): whole table +.046, own parts +.069. Stage 260 part S
    found E512's seeds agree more (top-20 a .917 against .605) and that both memorise. So E became the ADNI
    contrastive encoder at width.
  - E512 lacks two pieces of the frozen recipe (HANDOFF section 3):
    - **TailCode** (`--pool tail`): the map's average (GAP) plus rectified tails over the interior cells, 448 values,
      a per-view BatchNorm gauge, then a head shared by the views.
    - **The prediction term** (`--predict-weight 1`): each view's code predicts the other view's whitened GAP, taken
      from a momentum copy of the network, through a linear map.
    - E512 was trained without the prediction term because the term read C's map through TailCode, which E lacks
      (stage 251).
  - On the synthetic bank each of these was needed, at narrow widths (items 41, 42, 44): the tails kept a narrow
    code linearly readable, and the prediction term was one of three pieces the recipe could not drop. Neither has
    been read on ADNI, on E, or at 512 units.
  - TailCode's BatchNorm gauge has its own history on ADNI. Evaluation through its stored running statistics made the
    code dip (stages 68, 73), and the stored statistics change which subjects share a code batch (stage 248; stage 253
    is pending). TailCode already offers a running gauge (`--gauge running`) that standardizes the same way in
    training and at test.
  - Stage 260 part L (submitted 16:41, pending) measures, without training, what C's pooling and C's 100 hidden units
    drop. That bears on TailCode **in place of** a layout-keeping readout. This stage adds TailCode **beside** E's
    readout (the user's choice), which part L does not measure. No measurement is repeated.
  - **Known before these rules:** every result in HANDOFF and the stage notes by 18 Dec 17:15, stages 251 and 260's
    parts S and X included. Stage 260's parts L and W, 253 and 262 are pending. Nothing of this stage.

- **Terms.**
  - **E's map:** the output of E's fourth convolution after its GELU: 64 channels on a 6³ grid (96³ input, four
    stride-2 convolutions). E's code is one linear map of this map flattened (13,824 → 512).
  - **Interior cells of E's map:** the cells of the 6³ grid whose mean brain occupancy over the first 300 training
    subjects reaches .9. This is the recipe's `interior_cells`, with the map pooled by 16 in place of 4. The count is
    recorded at the build.
  - **TailCode's features on E's map:** TailCode's own `ungauged` features, unchanged in form: per channel the GAP over
    all cells, then the mean over interior cells of ReLU(z − t) and ReLU(−z − t) at t = 2, 3, 4, log-compressed. Here
    z is each cell's value standardized by running statistics of that cell and view. That gives 64 × 7 = 448 values
    per view.

- **Arms.** Seeds 42, 1, 2 each; 512 units; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read step
  20,000. Every arm is E512's job (stage 251: `--backbone ae --residual --jitter 3 --rotate 3 --content-units 512`, on
  C's pipeline: the scan and its residual as two channels, independent shifts of 3 voxels and rotations of 3°, code
  batches of an anchor and its 31 nearest subjects in the arm's own code rebuilt every 500 steps, AdamW at 1e-4 with
  the recipe's clip, 20,000 steps, the last step exported), with one or two changes:
  - **E512** (stage 251's three runs, reused; not retrained): the baseline.
  - **T, E512 + TailCode:** each view's code is one linear map of [E's map flattened (13,824), the view's 448
    TailCode features through TailCode's per-view BatchNorm gauge] → 512. The 13,824 columns are E's linear map. The
    448 new columns start at zero.
  - **Tr, T with the running gauge:** T with TailCode's running gauge (`--gauge running`) in place of the BatchNorm
    gauge. This is the BatchNorm ablation.
  - **P, E512 + the prediction term:** the recipe's term at the recipe's settings (weight 1, momentum .996, ridge
    .1, linear maps). Each view's code, standardized over the batch as the InfoNCE sees it, predicts through its own
    linear map the other view's GAP of E's map (64 values). The targets come from a momentum copy of the network on the
    unmoved images, whitened by running statistics, with no gradient.
  - **TP, E512 + both:** T and P together (BatchNorm gauge).
  - **The same start:** with the same seed every arm starts from E512's untrained network exactly (its convolutions
    and its linear map). The new columns start at zero and the prediction maps are drawn without moving the random
    state, so at step 0 each arm's code equals E512's untrained code and the same batches are drawn. The arms differ
    from E512 only by their change, and then by GPU rounding.
  - All twelve jobs run on V100-32GB, as E512 did. The job logs record each GPU.
  - Runs: `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tail_sS` (T), `..._predict0_..._aeenc_tailrun_sS` (Tr),
    `adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_sS` (P), `..._predict1_..._aeenc_tail_sS` (TP).

- **Measures** (each as the stage that defined it reads it, unchanged).
  - **M (anatomy):** stage 187's M, through stage 251's `anatomy()` with the codes changed: kernel ridge K′
    cross-fitted over five folds of the 982 subjects with FreeSurfer anchors, each view read separately and the two
    views' R² averaged, the seeds' median per measure. The rules read the 272 held-out subjects, whom no encoder trained
    on, on both tables: the whole table (192 measures) and the measures' own parts (37). Intervals: stage 181's subject
    resamples (seed 181), shared by every code, so differences are paired. M_s is one seed's value.
    - **The reader:** stage 187's, as stage 251 read E512 (the user's choice). Stage 260 part W's wide reader (its
      wider grids, settings saved) is described for every arm.
  - **a (seed agreement):** stage 260 part S's, through stage 222's copy of `seed_stability.py` (daf32adad324),
    settings unchanged. Each seed's whole code predicts each other seed's top 20 principal components, fitted on the
    1,121 training subjects. K′, five folds over all 1,552 subjects, views read separately and averaged, the median over
    the six ordered pairs, intervals from 1,000 subject resamples (seed 184) shared by every arm.
  - **Memorisation:** stage 260 part S's: stage 188's measure through stage 222's copy of `memorisation.py`
    (ae0cecd5ed06), each 512-unit code entering as its top 20 principal components fitted on the training subjects.
    The own part's drop d (its T1–FLAIR agreement on training subjects minus that on the 431 new subjects) and its
    memorised share, per seed.

- **Comparisons.** Each with its interval, held out:
  - **C_T = arm T − E512:** TailCode added, without the prediction term.
  - **C_P = arm P − E512:** the prediction term added, without TailCode.
  - **C_TP = arm TP − E512:** both added.
  - **C_G = arm Tr − arm T:** the running gauge in place of the BatchNorm gauge, with TailCode on.

- **Margins** (stage 251's for M, stage 260 part S's for a, stage 188's for memorisation). No new simulation: every
  comparison has stage 251's or part S's design (three seeds against three, 512 units, the same subjects and GPU type).
  - **M:** .03 for a change that counts; .01, with its interval within ±.03, for none. Stage 187's paired held-out
    differences have 95% half-widths of .011–.023. The subject intervals hold no seed noise, so a change that counts
    also needs its seeds to separate: every seed of one code above every seed of the other. Under exchangeable seeds
    that has probability 1/20 with three seeds each and 1/10 with two in one arm.
  - **a:** m = .03 (stage 184's null at n = 1,552 with three seeds per arm: 95th percentile of |D| .022).
  - **Memorisation:** d* = .027 (stage 188's family-wise threshold, carried to top-20 components by part S).

- **Gates.** If any fails, nothing is read.
  - **R (the readers):** E512's held-out M reproduces stage 251's within .002: whole .227639, own .187444.
  - **R_S:** E512's a reproduces part S's .917144 within .002.
  - **R_M:** E512's own-part drops reproduce part S's within .002: .466824, .489592, .439119 (seeds 42, 1, 2).
  - **T (trained):** at least two seeds per arm trained to step 20,000 and exported, every code with the same
    subjects in the same order as E512's exports.
  - **L (each run learned):** for every seed of every arm, the training InfoNCE's 50-step average at step 20,000 is at
    most half its step-50 value (stage 222's L1).
  - **K (the change is in the run):** each run's log states its change: the TailCode branch and its gauge (T, Tr, TP)
    and the prediction term's weight, target and momentum (P, TP). A P or TP run's logged prediction loss is finite at
    every 50-step line.
  - Gate A of part S (the autoencoder's own part does not drop) read these same subjects and passed; it is not rerun.

- **Words, per comparison.**
  - **On M, per table** (stage 251's words): **adds** if the difference is at least .03, its interval above 0 and
    every seed of the first code above every seed of the second; **none** if its size is at most .01 with its
    interval within ±.03; **costs** for the mirror of adds; **part** otherwise.
  - **The comparison's M verdict:** adds on both tables "adds"; none on both "none"; costs on both "costs";
    anything else "mixed", described with its two tables.
  - **On a** (part S's words): **agrees more** if D ≥ .03 with its interval above 0; **no different** if |D| < .03;
    **agrees less** if D ≤ −.03 with its interval below 0; anything else is described.
  - **Memorisation, per arm** (stage 188's words): **memorised** if in every seed d ≥ d* and the memorised share is
    at least .5; **not memorised** if in every seed d < d*; **partly** otherwise. E512 reads memorised (part S).
    An arm **memorises less** than E512 if its word is partly or not memorised.

- **Reading (fixed before results).**
  - **For TailCode (C_T) and for the prediction term (C_P), each:**
    - **Put back:** M verdict "adds" and a not "agrees less". The piece adds held-out anatomy to E512 without costing
      seed agreement. It is proposed for the ADNI model; the user decides.
    - **Leave out:** M verdict "none" or "costs", or a "agrees less". E512 stays without it: the piece buys nothing
      on E (or costs), and E is simpler without it.
    - Anything else ("mixed", or a described a) is described; E512 stays as it is meanwhile.
    - Either way, an arm that **memorises less** than E512 is named as a gain of its own, since memorisation was the
      cost E512 kept (part S).
  - **Both (C_TP):** read with the same words. If C_TP reads "adds" while neither piece alone does, the two act only
    together, and that is said. If C_TP is "none" or "costs" while a piece alone adds, the other piece cancels it.
  - **The gauge (C_G):**
    - **The running gauge is preferred wherever TailCode is used** if C_G's M verdict is "none" or "adds" and a is not
      "agrees less": it reads as well, and it removes the stored-statistics mismatch of stages 68, 73 and 248.
    - **The BatchNorm gauge is kept** if C_G reads "costs" or a "agrees less"; the cost is named.
    - Anything else is described.
    - The gauge matters for the model only if TailCode is put back; otherwise its reading is described for the recipe
      C, where the BatchNorm gauge still sits.
  - The report to the user says, per piece, what it adds or costs on E512 in anatomy (both tables), seed agreement
    and memorisation.

- **Plain explanations, named before the results.**
  - **Seed noise:** the margins and the seed condition.
  - **The new columns start at zero:** TailCode reaches the code only as training moves those weights. AdamW moves a
    weight by about the learning rate each step whatever its gradient's size, so a zero start does not stop them.
    Described: the TailCode branch's share of each arm's code variance on new subjects at step 20,000 (the variance of
    the 448 columns' contribution over the code's variance, per view and seed, the median over units).
  - **Part of TailCode is already in E:** the GAP is a linear function of the flattened map, so up to the gauge it
    adds nothing a linear map could not already read. Only the tails and the gauge are new to E.
  - **E's map is coarse:** the tails sit over the few interior cells of a 6³ grid, where C's sit over a 24³ grid. A
    "none" says TailCode adds nothing on E's map, not that tails at a finer grid would add nothing.
  - **The prediction target is the cross-view part:** E's code is a linear map of the map whose GAP is the target, so
    a code already holds its own view's GAP linearly. The term pays only for predicting the other view's GAP.
  - **The prediction term's momentum copy reads unmoved images:** as in C. Named; not separated.
  - **The BatchNorm gauge under code batches:** in training the gauge standardizes by the batch's statistics, which are
    one neighbourhood's. The export recomputes both kinds of gauge over the clean training images
    (`recalibrated_pool`, stage 73), so the exports of T and Tr are read in the same way. C_G therefore measures what
    each gauge does in training, not at export.
  - **Training length:** E512 read the whole table slightly better at step 10,000 than at step 20,000 (stage 251,
    +.009). Described: every arm at step 10,000.
  - **Top-20 agreement favours codes that concentrate their variance** (stage 184), and part X found a wide code's top
    20 directions less reproducible than a narrow code's. Described: each arm's participation ratio and part X's
    matched a20.
- **Described.**
  - M on all 982 subjects; M_s for every seed; every arm at step 10,000.
  - The conditional effects M(TP) − M(P) (TailCode with the prediction term on) and M(TP) − M(T) (the prediction term
    with TailCode on), and the interaction M(TP) − M(T) − M(P) + M(E512), with intervals, on both tables.
  - Every arm under stage 260 part W's wide reader, with the share of fits at each end of each grid.
  - Memorisation's whole-code and shared-part drops, and the whole code's T1–FLAIR match on new subjects.
  - a20 (part X's matched test) and each code's participation ratio.
  - Held-out TwoNN, if cheap: stage 242's raw TwoNN of each arm's code on the 431 new subjects, the views' mean, beside
    E512's. No calibration and no rule (stage 262 reads E512's held-out width properly).
  - The TailCode branch's share of the code (above).
  - Each run's step-20,000 log lines: training InfoNCE, top-1 among training and new subjects, held-out InfoNCE, the
    prediction loss (P, TP), the targets' spread (P, TP).
- **Expectation (before results), low confidence.**
  - C_T none on both tables: the tails over a 6³ grid add little to a readout that already sees each cell, and the
    kernel reader reads curves anyway.
  - C_P none on the whole table, none or part on the own parts: at 512 units the code is already wide, and the
    prediction term mattered at narrow widths.
  - C_TP none. C_G none.
  - a no different in every comparison. Every arm memorised: C memorised with the prediction term (stage 188).
  - So: leave both out, and the running gauge preferred (for the recipe C).

- **To build (before any run).**
  - **Trainer:** a copy of stage 228's `warm.py` (9a37181e57fe, the copy E512 ran) with two changes, off by default:
    - `--ae-tails`: with `--backbone ae`, the TailCode branch beside E's linear map (arm T), its gauge chosen by the
      existing `--gauge batch|running`. `--gauge running` stays refused with `--backbone ae` unless `--ae-tails` is on.
    - `--predict-weight` accepted with `--backbone ae`, its target the GAP of E's map (arms P, TP), every other
      prediction option at its default.
    - With either change on, E's network is split so that `_encode` returns E's map and the linear map sits in the
      pool. That keeps the trainer's map-based paths (the prediction target, the gauge's recompute) unchanged.
  - **Copy check** (PC, CPU, the synthetic stand-in bank, as stages 222, 228, 251 and 253):
    - with neither change, the copy leaves stage 228's copy exactly for E512's flags (model, report history; largest
      difference 0) and for P512's;
    - the split network with neither branch (TailCode or prediction) trains exactly as E512 (largest difference 0),
      so the split itself changes nothing;
    - each new arm starts from E512's untrained code exactly, trains, moves its new parts, logs its change, and
      reloads for export with finite 512-unit codes equal to the trained network's;
    - T's tails equal TailCode's `ungauged` on E's map; P's target equals the momentum copy's GAP of E's map; Tr's
      gauge is a running gauge; the export recomputes both gauges as `recalibrated_pool` does;
    - the refusals.
  - **Export:** `export265.py`, stage 228's `export228.py` (e39d2e2c8bc3) pointed at this copy, loading the split
    network for the new arms.
  - **Scorer:** `score265.py`: stage 251's `anatomy()` for M, stage 260's `seeds260` functions for a and
    memorisation, stage 260's wide reader (described), the gates, the words and the readings; `test_score265.py`.
  - **Jobs:** `job_train265.sh` (one run: train, check the log for the change, export steps 20,000 and 10,000),
    `job_s265_score.sh`, `submit_s265.sh` (`DRY=1` checks only) and `wait_s265.sh`.
- **Runs as** twelve V100-32GB jobs side by side (about 10–12 hours each: E512 ran at about 1.85 s a step; the
  momentum copy adds a forward pass in P and TP), with few CPU cores each (V100 nodes run out of cores before GPUs),
  then one CPU scoring job. Only aggregates come back. The user's OK is asked before the training jobs are submitted;
  as in stages 251 and 253, the watcher submits the scoring job when training ends, so one OK covers both.

#### Built (18 Dec, before any run)

- **Files.** `warm.py` (the copy), `export265.py`, `tailshare265.py` (described), `finals265.sh`, `score265.py`,
  `test_score265.py`, `check_copy265.py`, `check_export265.sh`, `job_train265.sh`, `job_s265_score.sh`,
  `submit_s265.sh`, `wait_s265.sh`. Checksums are in `check_copy265.txt` and `check_export265.txt`; the job names the
  copy's and the export's and refuses any other.
- **The split, as built.** "To build" put E's linear maps in the pool. Built that way, the split network with no
  branch did not train bit for bit as E512 (first copy check, 18 Dec 17:40): the conv weights differed by about 1e-8
  and the linear maps' biases by up to 3.4e-4 after 6 steps, with the training log otherwise equal. Cause: moving the
  linear maps changed the parameters' order, so the gradient clipping summed its norm in another order (about 1e-8);
  and with `--standardize-code` (the recipe's, per view over the batch) the code's constant shift cancels in the loss,
  so the biases have no true gradient and AdamW steps them on rounding noise, about lr per step. No measure reads that
  shift (every reader standardizes the code), but the check asked for exact equality. Rebuilt: the linear maps stay in
  the encoders (`MapEncoder` keeps FlatEncoder's whole `net`, so its state keys and parameter order are E512's; its
  forward stops at the map), and the pool reaches each view's `net[9]` through a plain reference (MapCode, MapTailCode
  register no copy). The tail maps are the pool's only parameters.
- **Interior cells.** ADNI's 6^3 map has 23 cells at occupancy ≥ .9 (27 at .8, 43 at .5, 140 above 0), measured on
  the cluster's head node over the first 300 training FLAIR volumes, as `ae_interior_cells` computes it; only the
  counts came back. The stand-in bank's 4^3 map has none at .9 (its eight central cells sit at .84–.86), so the copy
  check's and the export check's arm runs go through wrappers that set the occupancy to .8 (8 cells). The copy refuses
  `--ae-tails` when no cell is interior.
- **The GAP top-1 diagnostic** (the top-1 of the encoder output's GAP, logged at each evaluation) changes with the
  split by design: E512's encoder output is its 512-unit code, the split encoder's is E's map. It trains nothing and no
  rule reads it; the copy check compares the reports without it.
- **Gate K's prediction count** is built from each run's log by `finals265.sh`: the 50-step lines carrying the term
  and how many of those are finite (at least 400 lines, all finite).
- **Seen on the stand-in (export check, 50 steps on the 64^3 bank; not ADNI, not a result).** The TailCode branch,
  though it starts at zero, carried .996–.9997 of the code's variance on new subjects after 50 steps in T, Tr and TP
  (`tailshare265.py`), and the tail arms' codes moved by 3.4–4.6 between steps 25 and 50 against .017 for P. The
  gauged tail features have unit variance; E's linear map gives small values from E's map. So the plain explanation
  "zero-start columns" (the branch stays too small to matter) may run the other way on ADNI: T's code may become
  mostly TailCode early. The share at step 20,000 is described for every tail run; the design (one linear map of
  both, the user's choice) is unchanged.
- **Amendment A1 (18 Dec, about 21:00, before any run; the user's choice).** The copy check's 50-step arm runs then
  showed the tail arms collapsing on the stand-in, with either gauge: by step 25 T, Tr and TP had code rank about 2,
  top-1 near chance and held-out InfoNCE 7.4–8.0 against 2.9 at the start (E512 2.9, P 2.9); training InfoNCE at step
  50 was 5.7–6.2 against E512's 3.5. Diagnosis on T's checkpoints: E's linear part had a per-unit SD of about .0015
  (E's map activations average |x| ≈ .005), the gauged tail features about 1.3; AdamW moves the zero-start tail maps
  by about lr per step whatever the gradient, so within 25 steps the branch was 30–45 times E's code and nearly rank 2
  (top two directions 90–96% of its variance). A stand-in test that multiplied the gauged features by .005 trained
  like E512 (step 50: InfoNCE 3.47 against 3.50, rank 8.2 against 8.2), the branch holding 2–9% of the code's
  variance; by .05 the code half collapsed (rank 4–5, branch 85–98%). Asked how to build the arms, the user chose
  "Scale to E's map (Recommended)": each view's gauged TailCode features are multiplied by the mean |activation| of
  that view's untrained E map over the first 32 training subjects, set once before training, stored with the pool
  (so the export reproduces it) and logged. The zero start is kept, so T, Tr and TP still begin at E512's code
  exactly. Gate K also asks a tail run's log for its feature scale. Nothing else changes: the arms, measures, margins,
  gates, words and readings stand. Arm T now reads "TailCode features, at the size of E's own inputs, beside E's
  linear map". The checks were rerun on the amended copy.
- **Checks on the amended copy (18 Dec, about 22:00).** `check_copy265.txt`: CHECK COPY 265 PASSES (copy
  04525d00c7fe, export265 486e9dd29366, job_train265.sh dbf6b5db9444). With E512's and P512's flags the copy leaves
  stage 228's exactly (largest difference 0, equal reports); the split network with no branch trains as E512 bit for
  bit (largest difference 0, state keys equal, reports equal apart from the GAP top-1 diagnostic); each arm states its
  change, starts from E512's untrained code exactly, draws E512's subjects, stores the feature scale recomputed by the
  check (stand-in .00461 / .00462), moves its encoders and tail maps, keeps the linear maps in the encoders, gauges as
  named, reloads to codes equal to an independent computation, recomputes its gauge over the training images, and P's
  target is the GAP of E's map; P moves the network away from the split E; all seven refusals hold. On the stand-in
  the tail arms now train like E512 (step 50: training InfoNCE 3.35–3.50 against 3.50; rank about 8 in every arm).
  `check_export265.txt`: EXPORT PATH PASSES (the job's export steps end to end with the cluster's adni_width.py; each
  export equals the reloaded run's recalibrated code; tail share on the stand-in at step 50 .015–.075; finals parsed
  and gate K passes). `test_score265.py`: 17 tests pass. `DRY=1 submit_s265.sh`: every check passes.
- **Submitted 18 Dec 21:17** (the user: "Submit the jobs"): twelve V100-32GB jobs `burden-s265-{t,tr,p,tp}-s{42,1,2}`,
  4 CPU cores each; `wait_s265.sh` (PID in `wait.pid`, log `wait.log`) submits `burden-s265-score` when training ends
  and reads the rules into `rules.txt`. First ADNI log lines: E's 6^3 map has 23 interior cells; feature scale T1
  .00514, FLAIR .00521 (arm T, seed 42); P's step-0 evaluation equals E512's (stage 251: top-1 .916, held-out InfoNCE
  1.774, rank 149.4 / 148.4).

#### Results (19 Dec; ran 18 Dec 21:17 – 19 Dec 07:00, scored by `burden-s265-score` 07:00–07:50)

From `rules.txt` and `score.json` (aggregates only; per-subject data stayed on the cluster). Each job started once and
none moved a partial run aside (no restart).

- **Gates.** R passes (E512's held-out M whole .227639, own .187444, as stage 251), R_S (.917144), R_M (.466824,
  .489592, .439119), T (three seeds in every arm), L (training InfoNCE about 1.8–2.5 at step 50, .004–.005 at step
  20,000 in every run), K (every run's change in its log; P and TP's prediction loss finite on every line).
- **C_T (TailCode, T − E512).** M whole +.0028 [−.0008, +.0063] **none**; own −.0044 [−.0085, +.0019] **none**; a .916
  against .917, D −.0015 [−.0033, +.0011] **no different**. Memorised (shares .82, .87, .82; E512 .83, .88, .80).
- **C_P (the prediction term, P − E512).** M whole −.0487 [−.0638, −.0329] **costs** (P's seeds .173–.184, every one
  below E512's .223–.231); own −.0644 [−.0784, −.0438] **costs** (.122–.131 against .175–.195); a .659 against .917, D
  −.2585 [−.2677, −.2547] **agrees less**. Memorised, shares .93–.98: the own part's T1–FLAIR match on new people falls
  to .008–.024 (E512 .065–.113).
- **C_TP (both, TP − E512).** M whole −.0478 [−.0640, −.0320] **costs**; own −.0547 [−.0727, −.0380] **costs**; a .650,
  D −.2667 [−.2758, −.2631] **agrees less**. Memorised, shares .95–.97.
- **C_G (the running gauge, Tr − T).** M whole +.0039 [−.0014, +.0102] **none**; own +.0091 [+.0005, +.0129] **none**;
  a .902 against .916, D −.0132 [−.0193, −.0046] **no different** (within m .03). Memorised (.82, .80, .82).
- **Reading (the rules' words).** TailCode: **leave out** (M none, a no different). The prediction term: **leave out**
  (M costs, a agrees less). Both: **leave out**; neither piece adds alone, so neither "the two act only together" nor
  "cancels" applies. The gauge: **the running gauge is preferred wherever TailCode is used** (M none, a no different);
  TailCode is not put back, so this is described for the recipe C. No arm memorises less than E512.
- **Plain explanations.**
  - **The new columns start at zero: this one holds, strongly.** At step 20,000 the TailCode branch carries
    .000014–.000023 of T's code variance on the 431 new people, .000007–.000012 of Tr's and .00015–.00023 of TP's
    (`tailshare/`; the ratio of summed variances over the 512 units, where the rules named the median over units; both
    are described only). On the stand-in at step 50 it held .015–.075; E's linear map outgrew it. So T and Tr are
    E512 with an idle branch. C_T's "none" says that E, given TailCode at the size of its own inputs, leaves it unused
    and reads the same; it does not say that a TailCode the code relied on would add nothing. C_G compares two gauges
    feeding that idle branch, so its reading carries little weight, even for C.
  - **Seed noise** does not explain C_P or C_TP: every seed of P and TP lies below every seed of E512 on both tables.
  - **Top-20 agreement favours concentrated codes:** P's code is spread wider (participation ratio 140–141 against
    E512's 74–81; held-out TwoNN 21–24 against 18–20), but on part X's matched a20 P still agrees much less (.462
    against .663, D −.200 [−.212, −.192]). The drop is not only concentration.
  - **Training length:** every arm reads the whole table better at step 10,000 (E512 +.009, T +.007, P +.018, TP
    +.012), and P still costs there (whole .197 against E512's .236; own .145 against .189).
  - The wide reader changes no comparison's word.
- **Described.** P generalises its own objective worse: at step 20,000 its held-out InfoNCE is 1.26–1.42 against T's
  .18–.20, its top-1 among new people .88–.93 against .996–.998, while training top-1 is .996–1.000 in both. The whole
  code's T1–FLAIR match drops from training to new people .61–.66 → .33–.34 in P, against E512's .85–.89 → .56–.60.
  Conditional effects (held out, old reader): TailCode with the prediction term on (TP − P) whole +.0009, own +.0097;
  the prediction term with TailCode on (TP − T) whole −.0506, own −.0502; interaction whole −.0019 [−.0075, +.0026],
  own +.0141 [+.0012, +.0173] (TailCode's branch in TP carries .0002 of the code, so this is not read).
- **Expectation.** C_T none, C_G none and every arm memorised: right. C_P and C_TP none, and a no different
  everywhere: wrong. The prediction term costs anatomy, seed agreement and generalisation on E. Leaving both out was
  expected, for a weaker reason.
