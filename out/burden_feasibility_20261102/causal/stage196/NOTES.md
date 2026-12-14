### Stage 196: two remedies for memorisation at 2 mm, stronger shifts and rotations (M) and a softer InfoNCE (T) (training; rules written 13 Dec about 00:17, before this stage's code exists or any of its runs; the user said "Let's write and run stage 1 and 2", multiview-crl-e0)

- **Why.**
  - With 1,121 training subjects, each seen about 570 times in 20,000 steps, every contrastive code memorises who is
    who (stages 187–189). Stage 193: the 20-unit code passes rule M from step 4,000 and its memorised part grows to the
    end, while its anatomy keeps rising.
  - Memorisation is where the seeds disagree. Each seed's own part (what the other seeds do not predict) is mostly
    memorised (stage 188). More memorisation means less agreement: without shifts and rotations, .66 → .22 at 64 units;
    20,000 more steps at 512 units, .54 → .37 (stage 187). At 20 units the contrastive seeds agree less than the
    autoencoder's (a .72 against .89, stage 184).
  - Two remedies, each one flag on stage 131's recipe:
    - **M, stronger moves.** Shifts and rotations are the one setting known to limit memorisation. Without them the
      64-unit code memorised almost completely, its seeds agreed far less and it read less anatomy (Δ −.085, stage
      187). M doubles them.
    - **T, a softer InfoNCE.** At step 20,000 the training InfoNCE is .02: the task is solved on the training
      subjects, and what is left pushes near-identical subjects apart. A higher temperature weights that hard-negative
      separation less. Expanded in 1/T, the loss keeps alignment, centring and isotropy, and full uniformity enters only
      at higher orders (warm.py's `--tau` note).
  - **Known before these rules:** stages 184 and 187–189 and 193 (above), and the training speed of stage 131's
    recipe on an A100 (1.0–1.6 s per step). Nothing of either arm has been run.
- **Arms.** Stage 131's 2 mm recipe on the cluster's `warm.py` (69506dc92387): `bank_n4_96 cold 20000 2000 --pool tail
  --t1key t1 --real --residual --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --content-units 20
  --code-batches 500 --code-neighbours 31 --seed S`, plus:
  - **C, the reference:** `--jitter 3 --rotate 3`. Stage 131's codes, seeds 42, 1 and 2, not retrained. Training is
    deterministic per seed (stage 189's replica reproduced stage 131's seed 42 exactly).
  - **M:** `--jitter 6 --rotate 6` (shifts up to 6 voxels, 12 mm; rotations up to 6° about each axis; zero outside the
    box). Seeds 42, 1, 2.
  - **T:** `--jitter 3 --rotate 3 --tau 0.3` (temperature 0.3 in place of the recipe's 0.1; the term is scaled so its
    gradient keeps the recipe's size against the other terms). Seeds 42, 1, 2.
  - Both new arms keep a checkpoint every 2,000 steps (`--keep-checkpoints`) for later reads; the rules read step
    20,000. One A100 job per run, six in all, each exported as stage 131's were (`stage90/adni_width.py export`,
    04369a9e05ec).
- **Scoring** (one CPU job once the exports exist; stage 189's and stage 193's code, unchanged where it is reused):
  - **Memorisation:** stage 188's measure (`memorisation.py` ae0cecd5ed06) on each arm's seeds. Each seed's own part is
    taken against the other seeds of its own arm.
  - **Seed agreement:** stage 184's a (`seed_stability.py` daf32adad324), K′ cross-fitted over all 1,552 subjects, five
    folds, 1,000 subject resamples, views averaged, every ordered pair within each arm.
  - **Anatomy:** stage 187's readout (`retrain.read`, via stage 193's `curve.read`): cross-fitted K′ over the 982
    subjects with FreeSurfer anchors; per measure the seeds' median of the view-averaged R²; M is the mean over the
    192 readable measures (the 2 mm image reads ≥ .10). Whole table (k = 0) for the rule; own parts (k = 5) and held-out
    subjects described. 1,000 paired subject resamples (stage 181's seed).
- **Gates.**
  - **G:** C's own-part drops, recomputed in the same job, equal stage 188's (.4894, .4446, .4603) within .005.
  - **A:** C's M (whole and own) equals stage 187's c20 (.185, .105) within .002.
  - **T:** an arm is read only with at least two seeds trained to step 20,000 and exported.
  - If G or A fails, nothing is read.
- **Rules, for each new arm X (M and T) against C.**
  - **Rule B (memorisation).** Δ_B = C's median own-part drop − X's. Margin .08: stage 188's simulation (two equally
    memorising arms of three seeds differ by up to .076 at the 95th percentile), as stage 189's rule B.
    - **Less memorisation:** Δ_B ≥ .08.
    - **No difference:** |Δ_B| < .08.
    - **More memorisation:** Δ_B ≤ −.08.
  - **Rule S (seed agreement).** D = X's median a over its ordered pairs − C's, with its interval from the shared
    resamples. Margin .03: stage 184's null at n = 1,552 with three seeds per arm (95th percentile .022), as stage
    189's rule S.
    - **Agree more:** D ≥ .03 with its interval above 0.
    - **Agree less:** D ≤ −.03 with its interval below 0.
    - **No difference beyond seed noise:** |D| < .03.
    - **Unresolved:** otherwise.
  - **Rule A (anatomy).** Δ_A = X's M − C's (whole table, all subjects), paired resamples. Stage 187's margins.
    - **Costs anatomy:** Δ_A ≤ −.03 with its interval below 0.
    - **Gains anatomy:** Δ_A ≥ .03 with its interval above 0.
    - **Level:** |Δ_A| ≤ .01 with its interval inside ±.03.
    - **Unresolved:** otherwise.
  - **Reading each arm (fixed before results):**
    - **Fights memorisation:** B less memorisation, S agree more, and A not "costs anatomy".
    - **Costs anatomy:** A costs anatomy, whatever B and S say.
    - **Less memorisation, no gain in agreement:** B less memorisation and S not "agree more".
    - **No effect:** B no difference and S no difference beyond seed noise.
    - Anything else is described as it comes.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds per arm; the margins come from stages 188 and 184's simulations at this n.
  - **A coarser code:** either remedy may keep less fine detail. Such a code memorises less and agrees more for that
    reason alone. Rule A reads anatomy directly, and what stage 175's 64-unit autoencoders predict of each code (a) is
    described, as in stage 189 (C .74).
  - **The box edge (M):** larger shifts move more of the brain to the box's edge, where it is filled with zeros. A loss
    there shows in rule A.
- **Described:** rule M (stage 188's, d* = .027) on each arm alone; each arm's own-part and whole-code agreement among
  training and new subjects; M on own parts and on held-out subjects; the autoencoders' a onto each arm; each run's
  step-20,000 log lines (training loss, cross-view top-1 among training and new subjects, held-out loss).
- **Expectations (before results).**
  - M: fights memorisation (Δ_B about .10–.15, D about +.05, anatomy level or better). Stage 187's 0 → 3 step helped on
    every count; I expect 3 → 6 to help less but in the same direction.
  - T: less memorisation, no gain in agreement (low confidence). A softer loss should memorise less, but it may also
    make the code coarser.
- **Built and submitted (13 Dec 00:23, multiview-crl-e0).** `remedies.py` (score on the cluster, rules on the PC) reuses stage 189's `batches.py`, `memorisation.py` and `seed_stability.py` (copied, hashes 101e156ede24, ae0cecd5ed06, daf32adad324) and stage 187's `retrain.read`. Its 10 tests pass, on stand-in codes and on stages 184, 187 and 188's recorded aggregates. The cluster's `warm.py` (69506dc92387, stage 131's) accepts `--tau` with this recipe (TailCode pooling, InfoNCE, no patch loss, no queue). The dry run's checks passed. Six A100 jobs (`burden-s196-{moves,tau}-s{42,1,2}`) were submitted at 00:23. `wait_s196.sh` (PID 3358516, `wait.pid`) submits `burden-s196-score` once they end and reads the rules. At stage 131's 1.0–1.6 s per step each run takes about 6–9 hours.
- **Read (13 Dec 11:53–11:57, multiview-crl-e0).** All six runs trained to step 20,000 and exported, each in one attempt started at 00:23 (no pod retry). M seed 2 ran slower than the rest (2.3 s per step at first), so training ended at 11:36; `burden-s196-score` ran 11:39–11:51. Nothing copied back holds a subject ID.
  - **Gates G, A and T pass.** C's own-part drops equal stage 188's exactly (.4894, .4446, .4603), and its M equals stage 187's c20 exactly (whole .185, the measures' own parts .105). Both arms have all three seeds.
  - **Arm M (stronger moves): NO EFFECT.**
    - Rule B: no difference. Δ_B = +.070 (margin .08). Every M seed's drop (.365, .401, .390) is below every C seed's (.489, .445, .460), but the median gap is inside what two equally memorising arms give (stage 188's 95th percentile .076). Passing the margin would not have changed the bottom line: with S as it is, the reading would have been "less memorisation, no gain in agreement".
    - Rule S: no difference beyond seed noise. D = +.007 [+.002, +.012]; a .731 against C's .724.
    - Rule A: level. Δ_A = −.008 [−.014, −.002].
  - **Arm T (softer InfoNCE): COSTS ANATOMY.**
    - Rule B: no difference. Δ_B = +.035.
    - Rule S: agree more. D = +.071 [+.064, +.079]; a .795 against .724.
    - Rule A: costs anatomy, a hair past the margin. Δ_A = −.0303 [−.0372, −.0232] against −.03. The interval is well below 0, so the loss is real, but its size is at the margin. Just short of it, A would have read "unresolved"; T would still not fight memorisation, since B reads no difference.
  - **Described.**
    - Anatomy on held-out subjects: Δ M −.003 [−.016, +.013], T −.024 [−.036, −.011]. On the measures' own parts (k = 5, the table's top five components removed): C .105, M .093, T .058; Δ M −.012 [−.020, −.007], T −.047 [−.056, −.039]. T loses most where the anatomy is finest.
    - Rule M on each arm alone: both memorised. T's memorised shares are lower (.57, .51, .56 against C's .68, .78, .74). Its own parts agree more across views on new subjects (.33–.38 against .13–.23), but also on training subjects (.75–.78 against .57–.72), so the drop stays.
    - Whole-code agreement on new subjects: C .81–.82, M .82–.84, T .87–.88.
    - The 64-unit autoencoders onto each arm (a, kernel | ridge): C .739 | .596, M .712 | .503, T .724 | .315. They predict T no better than C, and far worse linearly.
    - Step 20,000: T's cross-view top-1 is .22–.53 among new subjects (C .65–.93) and .32–.67 among training subjects (C .88–1.00). T's training loss is 1.69 against C's .02, but losses are not comparable across temperatures; top-1 is.
  - **Against the expectations.** M: wrong. I expected Δ_B about .10–.15 and D about +.05; it gave +.070 and +.007. Doubling the moves did not repeat stage 187's 0 → 3 gain. T: wrong. I expected less memorisation and no gain in agreement; it gave the reverse, and cost anatomy.
  - **Plain explanations.**
    - Seed noise: M's Δ_B falls inside stage 188's simulated margin; T's D is more than twice stage 184's.
    - A coarser code fits T: its seeds agree more, it tells subjects apart far less well, and it reads less anatomy, the finest most. Its memorisation (B) did not change. "Coarser" here does not mean closer to the autoencoders, which predict T no better than C.
    - The box edge (M): ruled out by rule A; anatomy is level.
  - **What it means.** Neither remedy fights memorisation by the rules. At 1,121 training subjects, doubling the moves leaves memorisation and seed agreement where they were. A softer loss (0.3) raises seed agreement but reads less anatomy, and memorises as much. Each run's checkpoints (every 2,000 steps) stay on the cluster in `adni/runs/`.
