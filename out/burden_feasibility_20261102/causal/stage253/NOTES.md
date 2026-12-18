# Stage 253: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 17 Dec 13:06 by session c9201e90, started by desktop session 772b0187 for the normalization issue of the 17 Dec
audit of a Codex review. The user's words to this session: "Submit it" (stage 248's job) and "Set it up" (to "Set up
the training arm that rebuilds batches in the recomputed gauge?", after stage 248's reading).

### Stage 253: do code batches built in the gauge the exports use change what the ADNI recipe learns? Stage 220's recipe with every code-batch rebuild coded in the recomputed gauge (arm G), against CV (training; rules written 17 Dec 2026 from 13:10, before this stage's code or any of its runs)

- **Why.**
  - The recipe rebuilds its batches every 500 steps. Each batch is an anchor and its 31 nearest training subjects in
    the current code. The rebuild codes the subjects in evaluation mode, so TailCode's BatchNorm gauge uses its stored
    running statistics. The exports use statistics recomputed over all training subjects' clean images (stage 73).
  - **Stage 248** (read 17 Dec 13:05) measured the batches this gives. At the nine rebuild checkpoints of CV's three
    seeds, the median subject's batch kept 22–25 of its 31 nearest in the recomputed code; the gauge's own noise keeps
    29–30. ~~The swapped-in subjects sat just beyond the 31 (median rank 16–19 against 16).~~ R248a read "partly
    different"~~ and R248b "near"~~. [withdrawn 17 Dec 22:28 by desktop session 25b1445a, before any result of this
    stage: that median rank is set by the kept neighbours, so where the swapped-in subjects sat is unmeasured;
    stage 248's correction 1, stage 258. Measured 17 Dec 23:39 by stage 258: "near", the swapped-in subjects at
    median rank 41–48.] By the rules fixed then, the training arm is the user's choice.
  - Stage 248 measured which subjects trained together, not what the code learned from them. This stage trains the
    recipe with batches built in the recomputed gauge and reads what the ADNI stages read: seed agreement on new
    subjects and FreeSurfer anatomy.
  - **Known before these rules:** every stage read by 17 Dec 13:06, stage 248 included. Stage 246's rules and
    simulation are known; none of its training results exists.
- **Terms.** New subjects, a_new, s, w, a_new − s and s / w as stage 233 defines them (stage 219's measure, on the
  bank's 431 subjects outside its training split). **M** as stage 246 defines it (stage 240's): stage 187's readout K′,
  cross-fitted over 982 subjects (710 training, 272 held out), the seeds' median of the view-averaged kernel R²,
  averaged over the readable measures; the whole table (k = 0) and the measures' own parts (k = 5); read on the 272
  held-out subjects.
- **Arm G.**
  - Stage 220's CV job unchanged, plus one new option, `--rebuild-gauge recomputed`. The CV job is stage 131's recipe:
    `--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints` on
    `adni/bank_n4_96`, 20,000 steps, evaluations every 2,000.
  - With the option, each of the 40 rebuilds (steps 1, 501, …, 19,501) codes the 1,121 training subjects with
    `recalibrated_pool(model, pool, train, device)`. That is the gauge recomputed over their clean images at that
    moment, as every export computes it.
  - Nothing else changes. The loss still standardizes each batch by its own statistics. The stored running statistics
    still update, so the log's evaluation lines read as CV's do. The extra pass draws no random numbers.
  - Seeds 42, 1, 2, on V100-32GB like CV (the A100 nodes and h1–h3 excluded). Each G seed starts from CV's weights for
    that seed and draws the same random streams. So G and CV differ in which subjects share a batch, and otherwise only
    by GPU rounding.
  - The first rebuild already differs. At step 1, CV's stored statistics are BatchNorm's starting values (mean 0,
    variance 1), so CV's first 500 steps drew batches from unstandardized pooled features. G's first batches come from
    standardized ones.
- **References.** **CV:** stage 220's three V100 seeds (the rules' reference). **C:** stage 131's A100 seeds (gate G;
  described).
- **Measures** (stage 246's, unchanged in their statistics).
  - **Agreement:** stage 233's scorer (stage 219's `recon_check.py` through stage 205's `seed_stability.py`) on the 431
    new subjects: a_new, s, w and s / w per arm. G − CV comes with intervals from 1,000 resamples of the new subjects,
    shared by every arm.
  - **Anatomy:** stage 240's `core240.anatomy`: M per arm and table, and Δ_M = M(G) − M(CV) with its interval (seed
    181's resamples), on the 272 held-out subjects.
  - **Memorisation** (described): stage 188's own-part drop (`memorisation.py`), G and CV each on their 1,121 training
    subjects against the new subjects.
- **Margins: stage 246's simulation's** (`causal/stage246/sim/margins.json`): **m_A 0.0685, m_s 0.0673** (for scale),
  **m_M_whole 0.0100, m_M_own 0.0100**.
  - Stage 246 drew two arms of three seeds alike from stage 240's generator, calibrated to C, 200 times, on 431 new and
    272 held-out subjects. G against CV is that design: the same subjects, three seeds per arm, 20 units, both arms on
    the same 1,121 training subjects.
  - Stage 219's older null gave .029 for a_new (stage 233's margin). Stage 246's simulation found two arms drawn alike
    differ by up to about .07, so its margins apply.
  - **What the rules can see** (stage 246's checks). Rule M sees an anatomy gain of about .02: a plant of +.021 on the
    whole table read "more" in 100 of 100 draws. Rule A sees an agreement change of about .07 or more: a plant of +.041
    read "more" in 25 of 100. A smaller change in agreement reads level.
- **Gates.** If any fails, nothing is read.
  - **G (the scorers):** C's a_new and s reproduce stage 219's (.658262, .565616) within .002, and C's M reproduces
    stage 240's (whole .186154, own .093520) within .002.
  - **T (training):** at least two G seeds trained to step 20,000 and exported, holding the same subjects in the same
    order as CV's exports.
  - **R (the rebuilds):** each exported G seed's log has a line saying the gauge was recomputed over the 1,121
    training subjects at every rebuild: 40 lines, at steps 1, 501, …, 19,501.
  - **L (learning):** for every G seed, the training InfoNCE (the 50-step average) at step 20,000 is at most half its
    step-50 value (stage 222's L1).
- **Rule A (do batches in the export's gauge change agreement?)** D_A = a_new(G) − a_new(CV), with its interval.
  - **More:** D_A ≥ m_A with the interval above 0.
  - **Level:** |D_A| < m_A.
  - **Less:** D_A ≤ −m_A with the interval below 0.
  - Anything else is described.
- **Rule M (do they change anatomy?)** Per table, D_M = M(G) − M(CV), with its interval.
  - **More:** D_M ≥ m_M with the interval above 0. **Level:** |D_M| < m_M. **Less:** D_M ≤ −m_M with the interval
    below 0. Anything else is described.
- **Reading together (fixed before results).** Over the three verdicts (rule A, and rule M on each table):
  - **All three level: the stored gauge's batches do not change what the recipe learns,** within what three seeds per
    arm can see (about .07 in agreement and .01 in anatomy). The ADNI stages built on the recipe stand as read. New
    trainer copies rebuild in the recomputed gauge as hygiene, and no stage is rerun for it.
  - **At least one "more" and none "less": batches in the export's gauge improve the recipe.** The stored gauge held
    the recipe back. G's rebuild becomes the recipe's for new stages, and the handoff lists the ADNI verdicts that rest
    on the values G moves, for the user to decide what is rerun.
  - **At least one "less" and none "more": the stored gauge's batches did better.** Described, plain explanations
    first. The recipe is kept.
  - Anything else (a "more" with a "less", or a described verdict beside level ones) is described as it comes.
- **Plain explanations, named before the results.**
  - **Seed noise.** Three seeds per arm; the margins are stage 246's simulation's.
  - **A new path, not better batches.** Any change to the batches sends a run down another path, so G's seeds are new
    draws of the recipe. The null covers this: two arms drawn alike differ by up to about .07 in agreement.
  - **The first 500 steps.** CV's first batches came from unstandardized pooled features (above). If G differs from
    CV, part of it may come from that start rather than from the stored statistics' drift later in training. Named,
    not separated.
  - **The GPUs.** Both arms train on V100s, which have no TF32 (stage 248's A1). Stage 220 read CV against C (V100
    against A100) level on everything.
- **Described.**
  - For G, CV and C: a_new, s, w, a_new − s and s / w, each with its interval; P (variance-weighted agreement); the
    directions another seed predicts at R² ≥ .9 and at ≥ .5.
  - D_s (m_s for scale) and D_R.
  - Memorisation: stage 188's own-part drop for G and CV.
  - M per table for G, CV and C, and Δ_M for C − CV.
  - Each run's step-20,000 log lines: training InfoNCE, top-1 among new and training subjects (stored gauge), held-out
    loss.
  - G's rebuild lines: at each rebuild, how far the stored statistics sit from the recomputed ones (median and 90th
    percentile over pooled features of |stored mean − recomputed mean| / recomputed SD, per view). They still update in
    G but no longer choose the batches.
- **Expectation (before results), low confidence:** all three level. Reasons: stage 248 found three quarters of each
  batch were the same subjects~~ and the rest the next few ranks~~ [withdrawn 17 Dec 22:28, before any result of this
  stage: stage 248's correction 1; stage 258 measured it "near", median rank 41–48, 23:39]; and stage 220 found the
  GPU, another small change to
  training, moved nothing.
- **To build.**
  - **Trainer:** a copy of stage 220's `warm.py` (f7e9b6412679, the one CV ran) with `--rebuild-gauge stored|recomputed`
    (default `stored`). It is refused without `--code-batches`, with `--pool gap` (no gauge), and with
    `--remainder-units` (whose rebuilds it would leave unchanged).
  - **Copy check** (PC, CPU, a synthetic stand-in bank, as stages 220 and 233):
    - the default and `--rebuild-gauge stored` leave stage 220's copy exactly: model, TailCode, prediction maps and
      report history (largest difference 0), with no rebuild-gauge line in the log;
    - `recomputed` trains, differs, logs the recomputed gauge at every rebuild and records the option in the report;
    - with `recomputed`, the neighbours built at each rebuild equal, row for row, `cb.nearest_neighbours` of the
      recomputed-gauge codes of the checkpoint before it (recorded through stage 248's wrapper), and differ from the
      stored-gauge ones;
    - the recompute leaves torch's random state unchanged;
    - the refusals;
    - G's run reloads and exports through this stage's export, and a run with the default exports exactly as stage
      220's copy and export do.
  - **Export:** `export253.py`, stage 220's `export220.py` checking for this copy.
  - **Scorer:** `score253.py`, stage 246's `score246.py` with arms G, CV and C, rules A and M, and gates G, T, R and L.
    No cohorts, joined seeds or step-50,000 reading. Tests on made-up values, and end to end on stand-in exports.
  - **Jobs:** `job_train253.sh` (one seed: train, check the rebuild lines, export step 20,000), `job_s253_score.sh`,
    `submit_s253.sh` (`DRY=1` checks only) and `wait_s253.sh`.
- **Runs as** three V100 jobs of about 11 hours (CV took 10.5; the extra pass over the 1,121 training subjects at each
  of the 40 rebuilds adds well under an hour), then one CPU scoring job of about 20 minutes. Only aggregates come back.
  The user's OK to submit is asked first. As in stages 220 and 233, the watcher submits the scoring job when the
  training jobs end, so one OK covers both.

### Build (17 Dec, from 13:15; before any run)

- **Scorer.** `score253.py` prints stage 246's m_R 0.0857 beside D_R, for scale only (described, as m_s). Its margins
  are `sim/margins.json`'s to every digit; a test checks them against that file and against this section and the
  margins bullet above.
- **Files** (sha256, first 12): `warm.py` 866b5c7e7498 (stage 220's copy f7e9b6412679 plus `--rebuild-gauge`, default
  "stored"; the diff is the docstring, the argument, its refusal, `gauge_offsets` and the loop's three-line change),
  `export253.py` 2c0df18047d2 (export220.py with only its docstring and its `/stage253/warm.py` check changed),
  `score253.py` 1dc83f5f172d, `test_score253.py` 92869e130227, `check_copy253.py` 8f26bd200554,
  `check_export253.sh` 0c73594e8c97, `job_train253.sh` bf0a8d8822ac, `job_s253_score.sh` c28d5d42b861,
  `submit_s253.sh` 629405fdebde, `wait_s253.sh` 4d22922f7c02; stage 246's copies unchanged: `batches.py`
  101e156ede24, `memorisation.py` ae0cecd5ed06, `seed_stability.py` daf32adad324, `recon_check.py` f96c11f2fbc5,
  `core246.py` 44d532bd693c, `core240.py` 9ec7c87c020c. `job_train253.sh`'s flags are stage 220's CV job's plus
  `--rebuild-gauge recomputed`; the score job's inputs are stage 246's.
- **Tests.** `test_score253.py` passes (14 tests, ~100 s): readings, gates G/T/R/L, margins against stage 246's file
  and this NOTES, finals parsing on stage 233's real lines, agreement equal to core246's, and end to end on stand-in
  exports, where a planted noisier G reads lower in agreement and anatomy.
- **Copy check** (`check_copy.txt`, 17 Dec, ended about 16:25 at PC load ~32): CHECK COPY PASSES. Default and
  "stored" train identically to stage 220's copy (largest difference 0, report history equal, no rebuild-gauge line);
  "recomputed" logs one line per rebuild, leaves torch's random state unchanged by every recompute, and its neighbours
  equal the export procedure's (fresh bank, `recalibrated_pool`, `features`) in 64 of 64 rows at checkpoints 2 and 4,
  the stored gauge's in 0 of 64; it refuses without `--code-batches` and with `--pool gap`; the run reloads for
  export through code_audit.load_run.
- **Export check** (`check_export.txt`): EXPORT PATH PASSES. Four 4-step stand-in exports (64 training rows): this
  copy's default run exported by export253.py and by export220.py differ by 0.0, and from stage 220's copy's run by
  0.0; G differs from it (3.44); G's rebuild-gauge line parses through `score253.finals_of` (step 1, 64 rows).
- **Dry run** (`DRY=1 submit_s253.sh`, 17 Dec evening, read-only): every check passes (tests, both check files,
  checksums, stage 246's check M, the cluster's adni_width.py and study modules, inputs, 1,121 training subjects, no
  stage 253 run or job, Run:ai logged in). Nodes as stage 220's: the A100s and h1–h3 excluded, so V100s only; the job
  also refuses any other GPU.
- **Fixes during the build, none to a rule:** (1) the copy check's gap refusal drops `--content-units`, which the
  trainer refuses first; (2) the submit script requires only stage 246's check M (its check R, rate .24, concerns
  stage 246's rule R, which stage 253 does not use); (3) the export check's negated grep was an explicit `if` (`! cmd`
  does not stop `set -e`), its neighbourhood-line count used a basic regex (`+` literal; now `grep -E`), its
  finals-parsing step lacked stage 187 on the path, and `python -` put the working folder first, whose older
  `recon_check.py` shadowed stage 253's (now `-P`, with a check of each module's file, as the score job does).
- **Built; nothing submitted.** The three V100 jobs (burden-s253-g-s42, -s1, -s2) and the scoring job the watcher
  submits need the user's OK.

### Run (17 Dec 19:56, on the user's "Submit it" in this session)

- `submit_s253.sh` (checks passed again) submitted burden-s253-g-s42, -s1, -s2; all three running on Tesla V100-SXM2-32GB
  by 19:57, warm.py copy 866b5c7e7498 and export253 loaded from stage253/. `wait_s253.sh` watches (PID in `wait.pid`,
  log `wait.log`) and submits burden-s253-score once at least two seeds are done.
- First rebuild (step 1) in each run: recomputed over 1,121 training subjects; the running statistics sit a median
  6.6–6.9 SD (T1) and 6.3–6.4 SD (FLAIR) from the recomputed gauge, p90 22–29 SD (BatchNorm's start, mean 0 and
  variance 1, as in the copy check). Step 100 at ~2.6 s/step (s1 3.8 s at step 50): about 15 h to step 20,000.
