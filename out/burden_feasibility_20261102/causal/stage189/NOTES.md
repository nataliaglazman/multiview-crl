### Stage 189: do nearest-neighbour code batches make the 2 mm contrastive code memorise, and its seeds disagree? (training; rules written 11 Dec about 18:35, before this stage's code exists or any of its runs; the user said "Yes, draft it" to "Retrain the 2 mm recipe with random batches to test whether nearest-neighbour batches cause it?", after asking "why is this happening?" about stage 184's ADNI result)

- **Why.**
  - Stage 184: on ADNI the 2 mm contrastive seeds agree less than the autoencoder's (a .72 against .89, 20 units).
  - Stage 188: most of each contrastive seed's own part is memorised. Its T1–FLAIR agreement is .57–.72 among
    training subjects and .13–.23 among new ones (drops +.489, +.445, +.460 for seeds 42, 1, 2).
  - The training logs (stage 184's notes): at step 20,000 the training InfoNCE loss is .02. Cross-view top-1 is
    .88–1.00 among training subjects against .65–.93 among new ones. The synthetic runs, same recipe, end at .23.
  - Each batch is an anchor and its 31 nearest subjects in the current code, rebuilt every 500 steps. So the last part
    of the loss pays for telling near-identical subjects apart. Anatomy that transfers may not do that; recognising
    the training subjects does.
  - The handoff's "code batches beat uniform batches on everything" (items 41, 42, 44) is a synthetic result, where
    there is little to recognise. No ADNI run with uniform batches exists.
  - **Known before these rules:** stages 184 and 188 and the training logs above.
- **Arms.** Stage 131's 2 mm recipe on the cluster's `warm.py` (69506dc92387, unchanged since 25 Nov; stage 131
  trained 5–6 Dec): `bank_n4_96 cold 20000 2000 --pool tail --t1key t1 --real --residual --jitter 3 --rotate 3
  --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --content-units 20 --seed S`. One A100 job each.
  - **C, code batches** (`--code-batches 500 --code-neighbours 31`): stage 131's codes, seeds 42, 1 and 2. Not
    retrained.
  - **U, uniform batches** (`--uniform`: 32 distinct subjects drawn uniformly, in place of the two flags above):
    seeds 42, 1 and 2.
  - **R, replica** (described): C's recipe for seed 42 again, to see whether a run made today behaves like stage 131's.
  - U and R also keep a checkpoint every 2,000 steps (`--keep-checkpoints`, 6 MB each) for later reads. The rules
    read step 20,000, the step C's exports hold.
  - Each run is exported as stage 131's were (`stage90/adni_width.py export`, 04369a9e05ec).
- **Scoring** (`batches.py score`, one CPU job once all four exports exist; torch-free).
  - **Memorisation:** stage 188's `measure`, unchanged (`memorisation.py` ae0cecd5ed06, copied).
    - For each seed it splits off the own part (what the other seeds of its arm do not predict).
    - It measures that part's cross-view agreement among training subjects and among new ones, the drop between them,
      and the memorised share.
    - R's own part is taken against stage 131's seeds 1 and 2.
  - **Seed agreement:** stage 184's a (`seed_stability.py` daf32adad324, copied): K′, cross-fitted over all 1,552
    subjects, five folds (seed 141), 1,000 subject resamples (seed 184). Every ordered pair within U and within C.
  - **Gate G:** C is recomputed in the same job, and its drops must equal stage 188's (.4894, .4446, .4603) within
    .005. Otherwise the stage is not read.
  - **Gate T:** at least two U seeds trained to step 20,000 and exported. Otherwise not read.
- **Rule B (memorising).** Δ_B = C's median own-part drop − U's.
  - Margin m_B = .08. In stage 188's simulation, two arms of three seeds that memorise equally differ in median drop
    by up to .053 (fully memorised, 12 runs) or .076 (half memorised, 12 runs) at the 95th percentile. Without
    memorising, .030.
  - **Code batches drive the memorising:** Δ_B ≥ .08 and U's median drop at most half of C's (with C at .460, U at
    most .230).
  - **Partly:** Δ_B ≥ .08 and U's median drop above half of C's.
  - **Not the code batches:** |Δ_B| < .08.
  - **Uniform batches memorise more:** Δ_B ≤ −.08.
  - Described: stage 188's rule M on U alone (d* = .027 from its simulation).
- **Rule S (seed agreement).** D_U = U's median a over its ordered pairs − C's (K′, views averaged), with its
  interval from the shared resamples. Margin .03: stage 184's null at n = 1,552 with three seeds per arm (95th
  percentile .022).
  - **Uniform batches agree more:** D_U ≥ .03 with the interval above 0.
  - **Uniform batches agree less:** D_U ≤ −.03 with the interval below 0.
  - **No difference beyond seed noise:** |D_U| < .03.
  - Otherwise unresolved.
- **Described:**
  - R:
    - its own-part drop beside stage 188's seed 42 (+.489);
    - a between R and stage 131's seed 42 (same seed and recipe, trained again: how far one run reproduces another);
    - a between R and seeds 1 and 2, against C's pairs.
  - What stage 175's 64-unit autoencoders predict of each U and C code (a). A code that keeps only coarse anatomy
    would agree more across seeds for that reason alone. This shows whether U's code is coarser (C: .74, stage 184).
  - From each run's log at step 20,000: the training loss, cross-view top-1 among training and among new subjects, and
    the held-out loss. U's training loss is not comparable with C's (easier negatives); the top-1 values are.
  - Each arm's whole code: cross-view agreement among new subjects (stage 188's "whole").
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds per arm. The margins come from the two simulations.
  - **A coarser code:** uniform batches may learn less fine anatomy. Such a code would memorise less and agree more,
    which says nothing in favour of uniform batches. The autoencoder's a and the new-subject top-1 read this. The
    FreeSurfer table is not read here.
  - **The cluster:** R shows whether a code-batch run made today behaves like stage 131's.
  - **More than the negatives changes:** uniform batches also skip the code rebuild every 500 steps. That is part of
    the batch rule, so it is part of what is tested.
- **Expectation** (low confidence):
  - B partly (U's drops about .2–.3);
  - S: uniform batches agree more (D_U about +.05 to +.10);
  - R's drop within C's range (.44–.49), and a between R and stage 131's seed 42 about like two seeds (.72–.79);
  - U's code no coarser by the autoencoder's a (within .03 of C's).
- **Run.**
  - Four A100 jobs: `burden-s189-uniform-s{42,1,2}` and `burden-s189-replica-s42`, about 7–8 hours each.
  - Then `wait_s189.sh` submits one CPU job, `burden-s189-score` (minutes), once all four exports exist.
  - Only `score.json`, each run's final log lines and the logs come back, each checked for anything shaped like a
    subject ID. The rules are read on the PC (`batches.py rules`).
  - **Not submitted: needs the user's OK.**
- **Built 11 Dec, about 18:12** (`causal/stage189/`):
  - `batches.py` (101e156ede24): `score` (cluster) and `rules` (PC). It uses `memorisation.py` (ae0cecd5ed06, stage
    188's copy) and `seed_stability.py` (daf32adad324, stage 184's copy) unchanged.
  - `test_batches.py` (143004793fc9): 6 tests pass on the PC (4 s). They cover:
    - rules B and S at their thresholds and the reading of the log lines;
    - the pair plan, and a missing uniform seed;
    - the subject check across exports;
    - end to end on stand-ins in the cluster's layout: a memorising code-batch arm against a non-memorising uniform
      arm reads "code batches drive the memorising", no ADNI-shaped ID reaches the output, and a stage 188 reference
      .01 away fails gate G.
  - `job_s189.sh` (3e3505905d06), `job_s189_score.sh` (40b292e40f7b), `submit_s189.sh` (b53692c9aa55), `wait_s189.sh`
    (376910c07eda): stages 184's and 187's, with the names changed.
    - The wait script polls the four training jobs, with the three-in-a-row "not found" guard. With at least two
      uniform seeds done it submits the scoring job, then copies back and reads the rules. Its PID goes to `wait.pid`.
  - Smoke run of `job_s189_score.sh` on stand-ins in the cluster's layout passes. Its subject-ID guard stops the job
    when a log holds an ID. With the real simulations the rules use d* .027 and margin .030.
  - `DRY=1 submit_s189.sh` passes:
    - the tests;
    - both copies' hashes;
    - the cluster's `warm.py` 69506dc92387 and `adni_width.py` 04369a9e05ec;
    - the bank, stage 131's exports and logs, and stage 175's autoencoders;
    - no run, export or folder of stage 189's names;
    - the runai login.
  - The cluster's `warm.py` accepts `--uniform` with `--real`, and `--keep-checkpoints` only saves `model_STEP.pt`.
    (The PC's `warm.py`, 24d2c6355401, differs; the cluster's is the one that runs.)
- **Submitted 11 Dec 18:14, with the user's OK ("Yes, submit").**
  - `submit_s189.sh` passed its checks again and copied the five files to the cluster's `stage189/` (checksums match).
  - It submitted `burden-s189-uniform-s42`, `-uniform-s1`, `-uniform-s2` and `-replica-s42` (one A100 each).
  - `wait_s189.sh` started (PID in `wait.pid`, log `wait.log`).
  - All four are pending ("Unschedulable": no free A100). They are queued behind:
    - stage 179's three jobs, running since 09:10 (about 11–12 h each);
    - stage 187's three no-augmentation jobs, running since 13:16 (about 7–8 h);
    - stage 187's three longer-training jobs, pending since 13:16.
  - Checked after submitting (read-only):
    - No ADNI run had used `--uniform` before. In the cluster's `warm.py` the uniform path skips every neighbourhood
      rebuild and draws 32 distinct training subjects per step from a generator seeded by `--seed`. Logging only reads
      the empty "spread" field.
    - The replica's flags are stage 131's seed 42 command line (its log's first line), plus `--keep-checkpoints`.
- **Training done; scoring submitted late (12 Dec, recorded 18:33 by multiview-crl-e0).**
  - All four runs trained to step 20,000 and exported (DONE markers): uniform seeds 2, 1 and 42 at 03:51, 04:39 and
    09:46; the replica at 08:41.
  - At 09:46 `wait_s189.sh` tried to submit `burden-s189-score`, but Run:ai's login on aicheadnode had expired. It
    logged "could not submit burden-s189-score" and exited. Nothing was scored.
  - At 14:55 multiview-crl-e0 read each run's step-20,000 evaluation line to answer the user's question about the
    uniform runs. These lines are described in the rules, not used for any verdict, and the rules are unchanged:
    new-subject top-1 is .78, .91 and .93 for uniform seeds 42, 1 and 2 (training .95–1.00), and .65 for the replica
    (training .88).
  - **Restarted 18:31 with the user's OK** ("Yes" to restarting the watcher, 18:30). Checked first: the five files in
    the cluster's `stage189/` still match the PC's sha256 (`batches.py` 101e156ede24, `memorisation.py`
    ae0cecd5ed06, `seed_stability.py` daf32adad324, `job_s189_score.sh` 40b292e40f7b, `job_s189.sh` 3e3505905d06).
    All four exports exist; no scoring job and no `score.json` existed.
  - The watcher found the four DONE markers and submitted `burden-s189-score` at 18:31. Its log shows every module
    imported from `stage189`. The new watcher's PID 3193561 is in `wait.pid`, and its output is appended to
    `wait.log` after a restart line. It copies back the aggregates and reads the rules into `rules.txt`, as built.
- **Read (12 Dec 18:34–18:36, multiview-crl-e0).** `burden-s189-score` ran 18:31–18:34. The watcher copied back
  `score.json`, `finals.txt` and the logs (each checked for subject IDs; none blocked) and read the rules into
  `rules.txt` and `rules.json`. Subjects: 1,121 training and 431 new; no export missing.
  - **Gate G passes** (C's drops equal stage 188's; largest gap .0000). **Gate T passes** (3 uniform seeds).
  - **Rule B: NOT THE CODE BATCHES.** Δ_B = C's median own-part drop − U's = +.062 (margin .08). U's drops are
    +.363, +.398 and +.415 (seeds 42, 1, 2); C's are +.489, +.445 and +.460. Every U seed is below every C seed, but
    by less than two equally memorising arms can differ in stage 188's simulation (up to .076). Stage 188's rule M on
    U alone: memorised.
  - **Rule S: NO DIFFERENCE BEYOND SEED NOISE.** D_U = −.002 [−.008, +.002]; a (K′) is U .721 (.702–.785) against
    C .724 (.699–.788).
  - **Against the expectation:** B was expected partly (U's drops .2–.3) and S to favour uniform batches (+.05 to
    +.10); both were wrong. U's code is no coarser by the autoencoder's a (.732 against C's .739), as expected. R's
    drop (+.489) is in C's range, as expected. But R is not "like two seeds": it reproduces stage 131's seed 42
    exactly (a 1.000 both ways; the same step-20,000 line, top-1 .645 / .876, held-out loss 1.104, training loss
    .017; the same drop). Training on the cluster is deterministic for a given seed, so differences between seeds
    come from the seed, not the hardware.
  - Described:
    - The other agreement statistics, U − C: P −.091 (linear) and −.092 (kernel); the last direction −.003 and +.064;
      linear a −.007. The uniform codes spread over more directions: effective rank at step 20,000 is 12.6–16.6 (T1)
      against 5.9–11.1 for the code-batch seeds, every uniform seed above every code-batch seed. Their seeds agree
      less on the strongest directions and, by the kernel, more on the weakest, with the same a.
    - Step 20,000, top-1 for new / training subjects: U .778 / .949, .909 / .995, .933 / .991 (seeds 42, 1, 2); C
      .645 / .876, .875 / .998, .929 / 1.000. Held-out loss U .36–.75, C .43–1.10. Training loss is not comparable
      (easier negatives).
    - R predicting seeds 1 and 2: .760; seeds 1 and 2 predicting R: .707; C's own pairs .724.
  - **Plain reading.** The nearest-neighbour code batches are not why the 2 mm contrastive code memorises or why its
    seeds disagree. With uniform batches it still memorises (slightly less in every seed, within the margin), and its
    seeds agree just as much. With stage 187, the memorising follows from the training itself: about 570 passes over
    the same 1,121 subjects. Shifts and rotations limit it (stage 187, J), more steps add to it (stage 187, L), and the
    batch rule does not matter.
