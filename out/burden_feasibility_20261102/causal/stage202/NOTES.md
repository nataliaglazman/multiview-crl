### Stage 202: a cycling temperature at 2 mm (Y): can the seeds agree more without the softer loss's detail loss? (training; rules written 14 Dec about 08:37, before this stage's code exists or any of its runs; the user said "Ok can you implement the temperature cycling", multiview-crl-e0)

- **Why.**
  - Stage 196: a softer InfoNCE (temperature 0.3, T) made the seeds agree more (D +.071), but its code read less
    anatomy (−.030 over the whole table) and lost most where the anatomy is finest: on the measures' own parts (the
    table's top five components removed) .058 against C's .105 (−.047).
  - Stage 201 and its reading (HANDOFF_log 14 Dec 05:40): the seeds agree more only where the training task is left
    unsolved; the low temperature (0.1) solves it, leaving part of the code free for each seed to fill.
  - Kukleva et al. (ICLR 2023, "Temperature schedules for self-supervised contrastive methods on long-tail data"): a
    high temperature favours group-wise structure, a low one instance detail. A temperature that cycles between the
    two on a cosine "ensures that the model learns both group-wise features, as well as instance-specific details".
    Their schedule: τ(t) = (τ+ − τ−) (1 + cos(2πt/P)) / 2 + τ−, starting at τ+; τ− = 0.1, τ+ = 1.0 and period P = 400
    epochs of 2,000 (five cycles; their repository uses 200). They report it robust to P.
  - The hope: the high phases pin the code down as T did (agreement), the low phases keep C's fine anatomy.
  - **Known before these rules:** stages 196 and 201 (all arms), stages 184 and 187–189 and 193, and the literature
    in HANDOFF_log (13 Dec 19:49, 14 Dec 08:09). Nothing of this arm has been run.
- **Arm.** Stage 131's 2 mm recipe (`bank_n4_96 cold 20000 2000 --pool tail --t1key t1 --real --residual --jitter 3
  --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --content-units 20 --code-batches 500
  --code-neighbours 31 --seed S`) with one change, `--tau-cycle 4000`:
  - At step s (1 to 20,000) the global InfoNCE's temperature is τ(s − 1) by the formula above, with τ− = 0.1 (the
    recipe's), τ+ = 1.0 and P = 4,000 steps: five cycles, as the paper's 2,000 epochs with P = 400. It starts at 1.0,
    is 0.1 at steps 2,001, 6,001, …, 18,001, and is back at about 1.0 at step 20,000.
  - As `--tau` (stage 196's T), the term is multiplied by τ / 0.1, so its gradient keeps the recipe's scale against the
    cross-view prediction term (SupCon's convention; the paper, with no other term, does not scale).
  - Evaluation (held-out loss, top-1) uses the recipe's 0.1 throughout, so the step-20,000 lines compare with C's. The
    trained term is logged at the step's temperature (not comparable with C's), with the temperature itself.
  - The trainer is a copy of stage 201's `warm.py` (the cluster's 69506dc92387 with two flags, off by default), with
    this flag added, off by default. With it off the copy must leave the original's model (checked before submission,
    as stage 201's check_copy).
  - Seeds 42, 1, 2; a checkpoint every 2,000 steps (`--keep-checkpoints`), so the low-temperature steps (18,000) can be
    read later; the rules read step 20,000. One A100 job per seed, then one CPU scoring job.
- **Reference and comparison.** C: stage 131's codes, seeds 42, 1, 2 (not retrained). T: stage 196's τ 0.3 codes,
  seeds 42, 1, 2 (not retrained), scored again in the same job, described only.
- **Scoring:** stage 201's `remedies.py` with the arms changed (C, T described, Y read), and one rule added (F):
  - memorisation: stage 188's measure; seed agreement: stage 184's a, every ordered pair within each arm; anatomy:
    stage 187's readout, M over the readable measures, whole table and the measures' own parts (k = 5).
  - The same modules (`batches.py`, `memorisation.py`, `seed_stability.py`: 101e156ede24, ae0cecd5ed06, daf32adad324)
    and settings (five folds, 1,000 subject resamples, stage 181's seed).
- **Gates** (stage 201's):
  - **G:** C's own-part drops, recomputed, equal stage 188's (.4894, .4446, .4603) within .005.
  - **A:** C's M (whole and own) equals stage 187's c20 (.185, .105) within .002.
  - **T:** Y is read only with at least two seeds trained to step 20,000 and exported.
  - If G or A fails, nothing is read. T's recomputed D and Δ_A against stage 196's (+.071, −.030) are described.
- **Rules, Y against C.**
  - **Rule S (seed agreement)**, stage 196's: D = Y's median a over its ordered pairs − C's, interval from the shared
    resamples, margin .03 (stage 184's null): agree more (D ≥ .03, interval above 0); agree less (D ≤ −.03, interval
    below 0); no difference beyond seed noise (|D| < .03); unresolved otherwise.
  - **Rule A (anatomy, whole table)**, stage 196's: Δ_A = Y's M − C's (all subjects), paired resamples, stage 187's
    margins: costs anatomy (Δ_A ≤ −.03, interval below 0); gains anatomy (Δ_A ≥ .03, interval above 0); level
    (|Δ_A| ≤ .01, interval inside ±.03); unresolved otherwise.
  - **Rule F (fine anatomy, new):** Δ_F, the same as Δ_A on the measures' own parts (k = 5), with the same margins and
    words. No simulated margin exists for the own parts; the whole table's is used. T's −.047 would read "costs".
  - **Rule B (memorisation)**, stage 196's, read and reported, not part of the reading: Δ_B = C's median own-part
    drop − Y's, margin .08.
- **Reading (fixed before results):**
  - **Agreement without the detail loss:** S agree more, and A and F each level or gains.
  - **Agreement at a cost to anatomy:** S agree more, and A or F costs anatomy.
  - **Costs anatomy, no gain in agreement:** S not "agree more", and A or F costs anatomy.
  - **No gain in agreement:** S no difference or agree less, and A and F each level or gains.
  - Anything else is described as it comes.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds; the margins come from stages 188, 184 and 187's simulations and rules.
  - **The last phase decides:** step 20,000 is at τ about 1.0, so the code read may be mostly the high-temperature
    phase's, a T-like code. Then Y would read like T (agree more, costs detail). Described: top-1 among training
    subjects and the trained term's log over the last cycle; the step-18,000 checkpoint (τ 0.1) stays for a later read.
  - **A slower, not a different, schedule:** the high phases weaken the loss's push; if Y simply trains less sharply,
    its training top-1 falls part of the way to T's (.32–.67) and it reads between C and T on everything.
  - **Gradient scaling:** the scaling keeps the term's weight against the prediction term; the paper's unscaled form
    would weaken it about tenfold in the high phases. Not tested here.
- **Described:** rule M on Y alone; each arm's own-part and whole-code agreement among training and new subjects;
  P (variance-weighted agreement) and the per-direction agreement; M on held-out subjects; the autoencoders' a onto
  each arm; each run's step-20,000 lines; T's recomputed numbers against stage 196's.
- **Expectation (before results), low confidence** (mine were wrong for three of stages 196 and 201's four arms):
  agreement at a cost to anatomy, smaller than T's: D about +.04, Δ_F about −.02, because the last phase is the
  high one.
- **Built (14 Dec 09:20, multiview-crl-e0).**
  - `warm.py`: stage 201's copy with `--tau-cycle P` added (9cfc714e6a5f): `cycled_tau` is the paper's formula with t = step − 1 and TAU_MAX = 1.0; each step sets the temperature and the term's scale (τ / 0.1); after the step it returns to 0.1, so evaluations and code-batch rebuilds read the recipe's. The step's temperature is logged as `tau` after the other terms. Refused with --tau, --imix, --projector and --tau's exclusions.
  - `test_stage202.py` (9 tests pass): the formula at nine steps; 1.0 at the start and at 4,001, 8,001, 16,001; 0.1 at 2,001, …, 18,001; above .999 at 20,000; five minima; the parser's refusals.
  - `check_copy.py` → `check_copy.txt`: **CHECK COPY PASSES.** On the synthetic stand-in bank (64 training, 32 validation subjects, CPU, 6 steps): with the flag off the copy leaves the original's 75 tensors exactly and equal reports; with the cycle's upper end set to 0.1 (a flat cycle) it does too, so the wiring adds nothing but the temperature; with --tau-cycle 4 it trains, its step-0 evaluation equals the original's, its model differs (largest .34), and it loads through code_audit.load_run with the copy imported as `warm`.
  - `remedies.py`: stage 201's with arms C, T (stage 196's τ 0.3, described, its D, Δ_A and Δ_F printed against stage 196's) and Y; rule F and this stage's reading; P and the per-direction agreement described. `test_remedies.py`: 12 tests pass.
  - Job scripts: `job_s202.sh`, `job_s202_score.sh`, `submit_s202.sh`, `wait_s202.sh` (stage 201's, adapted). Not dry-run yet: the dry run's checks read the cluster, and submission waits for the user's OK.
- **Submitted (14 Dec 09:22, multiview-crl-e0).** The user said "yes" to the dry run and submission. The dry run passed every check; `submit_s202.sh` then copied `warm.py` (9cfc714e6a5f), the job scripts and the scoring code into the checkout's `stage202/` (checksums checked) and submitted `burden-s202-s{42,1,2}`. `wait_s202.sh` (PID 118946, `wait.pid`) submits `burden-s202-score` once they end and reads the rules.
- **Seed 42 lost (14 Dec, recorded 16:57, multiview-crl-e0).**
  - Another user's job preempted `burden-s202-s42` at 11:05, four minutes after it started at 11:01 (its training log stops at step 1). That left its run folder `adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s42` behind.
  - Run:ai's retry at 13:40 refused to run: the wrapper log ends "…taucycle_s42 already exists; refusing to overwrite". `wait_s202.sh` marked s42 failed at 13:40, and the job sat Pending, retrying the same refusal.
  - At 16:57, on the user's "delete it", the job was deleted. `runai training standard describe` now says "workload not found", and s1 and s2 still run. Its partial run folder is kept, and seed 42 is not resubmitted.
  - Gate T needs at least two seeds, so stage 202 is scored on seeds 1 and 2 when they end. The watcher submits the scoring job as written.
- **Seed 2 preempted (recorded 14 Dec 20:51, multiview-crl-e0).**
  - Seed 1 finished at 17:05 (`DONE_s1`). Seed 2's training log stops at step 16,600, last written at 17:38, and its retry pod has been Pending (Unschedulable) since. The project has 11 GPUs running from stages 205, 206 and 212, so this seed is far over quota.
  - This stage's `warm.py` copy cannot resume, and `job_s202.sh` refuses an existing run folder. When the retry gets a GPU it will refuse, as seed 42's did at 13:40. The watcher will then mark s2 failed and stop with "gate T fails; not scoring" (one seed).
  - Nothing changed; the user's decision is pending.
- **Seed 2 restarted from step 0 (14 Dec 23:40, multiview-crl-e0),** on the user's choice "Let's do 1" (restart from scratch, without adding resume).
  - Its retry pod was still Pending and had not refused. The partial run folder (checkpoints to step 16,000; 55 MB) was renamed `adni/runs/…taucycle_s2.preempted`, not deleted. Its training log was copied to `adni/logs/…taucycle_s2.preempted.log`, because the new run overwrites the original.
  - The Pending retry runs `job_s202.sh 2` unchanged when it gets a GPU, and now trains from step 0: about 8 hours at 1.42 s/step. It can be preempted again (the project is over quota). If it is, resume gets added before any further restart.
  - `wait_s202.sh` (still running, unchanged) scores on seeds 1 and 2 when seed 2 writes `DONE_s2`. The scoring reads exports by exact name and only the step-20,000 log lines, so neither the renamed folder nor seed 42's partial one enters it.
- **Seed 2's retry started (15 Dec 08:56; recorded 09:01, multiview-crl-e0).** Pod `burden-s202-s2-v7zrc` runs on an A100-SXM4-40GB with the unchanged `warm.py` copy 9cfc714e6a5f, training from step 0. At 09:01 it was at step 100, τ .997, 1.22 s per step: about 8 hours, so it ends around 17:00 if not preempted. The watcher then scores seeds 1 and 2.
- **Read (15 Dec 14:51 by `wait_s202.sh`; recorded 14:52, multiview-crl-e0). Rule reading: ARM Y COSTS ANATOMY, NO GAIN IN AGREEMENT** (seeds 1 and 2; gates G, A and T pass).
  - Rule S: D = −.052 [−.069, −.041]; Y's seeds agree less by stage 184's a (K′ .672 against C's .724).
  - Rule A: Δ_A −.033 [−.040, −.024] (M .153 against .185). Rule F: Δ_F −.053 [−.063, −.045] (own parts .052 against .105). Rule B: memorises less (+.105).
  - Stage 196's T, recomputed, matches (D +.071, Δ_A −.030, Δ_F −.047).
  - Described, not a rule: variance-weighted agreement P is higher for Y (.936; C .810, T .855), but two of Y's 20 directions do not carry across seeds (−.55, −1.30), which pulls a down. The 64-unit autoencoders predict Y at a .015, against C's .739.
  - Step 20,000 held-out top-1: Y .336 / .700, against C's .65–.93. The run ends in the cycle's high phase (τ about 1.0).
  - The expectation (agreement at a smaller cost) was wrong.
