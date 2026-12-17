### Stage 220: does cross-view reconstruction (each view's code rebuilds the other view's scan) make the 2 mm 20-unit contrastive seeds agree more without letting scan-specific content in, and does stage 206's R hold against a reference trained on the same GPUs? (training; rules written 15 Dec, before this stage's code exists or any of its runs; the user said "letr's do 1 and 2", multiview-crl-b9)

- **Why.**
  - Stage 206's R raised seed agreement (+.051) with anatomy level. But its T1 and FLAIR codes match each other less
    (new subjects .70–.72 against .81–.82). Each view rebuilds its own scan, so its code gains from carrying what is
    specific to that scan.
  - If each view's code rebuilds the other view's scan, the code gains only from what predicts the other scan, which
    is the shared content. The anchor to the image stays; the reward for scan-specific content goes.
  - The recipe already predicts the other view's backbone features (`--predict-weight 1`), and C still memorises. This
    asks whether rebuilding the image itself matters.
  - Stages 205 and 206 trained every arm on V100s; C (stage 131) trained on A100s. W's gain (+.030) sat exactly at the
    margin. A reference trained on V100s settles the GPU question for R and W.
  - **Known before these rules:** stages 205 and 206's results; stage 219 not yet read.
- **Arms.** Stage 131's 2 mm recipe (as stage 205 lists it) with:
  - **X, cross-view reconstruction:** `--recon-weight auto --recon-target other`. As R (stage 144's decoder per view;
    stage 120's foreground-weighted loss; the weight set once, at step 1, to equal the global InfoNCE term), except
    that the T1 code rebuilds the clean FLAIR scan and the FLAIR code the clean T1 scan.
  - **CV, the reference on V100s:** stage 131's recipe unchanged.
  - Seeds 42, 1, 2 for each; a checkpoint every 2,000 steps; the rules read step 20,000.
  - All six jobs run on V100-32GB (the four A100 nodes excluded), like stages 205 and 206's twelve. The job logs record
    each GPU.
  - **The trainer** is a copy of stage 205's `warm.py` (74ad37258a12) with `--recon-target` added (default `same`).
    Checked before submission:
    - flags off leave the cluster original's model exactly;
    - `--recon-weight auto` alone leaves stage 205's copy's R exactly;
    - X trains and reloads for export.
  - Six V100 jobs, then one CPU scoring job. A preempted run restarts from step 0 (stage 205's job script). Each needs
    the user's OK.
- **Scoring:** stage 205's `remedies.py` with arms C, CV, W, R and X, its modules and settings unchanged. Rule V's
  measure is stage 188's whole-code cross-view agreement, from the same memorisation run.
- **Gates:** G and A as stage 205's (C reproduces stages 188 and 187); T (at least two seeds per arm).
- **Rules, X against CV.**
  - **S** (seed agreement: D, margin .03), **A** and **F** (anatomy: margins .03 / .01): stage 205's words.
  - **V (the T1–FLAIR match):** Δ_V = X's median whole-code cross-view agreement on new subjects minus CV's (stage
    188's measure, three seeds each). C's three seeds span .810–.820; R's sat about .10 below.
    - **Matches less:** Δ_V ≤ −.03.
    - **Level:** |Δ_V| < .03.
    - **Matches more:** Δ_V ≥ .03.
  - B (memorisation) described.
- **Rules, R against CV:** S, A, F and V, as for X. Does stage 206's reading hold against the same-GPU reference?
- **Reading (fixed before results).**
  - **X:**
    - **The clean version:** S agree more, V level or more, A and F each level or gains. X replaces R in the method.
    - **Scan-specific, like R:** S agree more and V matches less.
    - **The anchor alone does not steady the code:** S no difference or agree less, with V level or more and A and F
      level or gains. Then R's gain needed scan-specific content.
    - **Costs anatomy:** A or F costs anatomy, whatever S and V read.
    - Anything else is described as it comes.
  - **R against CV:**
    - **R's reading holds on the same GPUs:** S agree more, A and F each level or gains.
    - **R's gain was the GPU:** S no difference.
    - Anything else is described.
- **Plain explanations, named before the results.**
  - **Seed noise:** three seeds; the margins come from stages 184, 187 and 188.
  - **The weight:** one weight set by a rule, not tuned. A miss may be the weight.
  - **The other scan is too hard to rebuild:** if the T1 code cannot rebuild FLAIR beyond a population average, the
    term pushes little. Described: the reconstruction loss at step 20,000 against R's.
- **Described:**
  - CV against C: the GPU's effect on D, Δ_A, Δ_F, Δ_B and Δ_V;
  - W against CV: S, A and F;
  - B for X and R against CV;
  - the 64-unit autoencoders onto each arm;
  - each run's step-20,000 log lines and reconstruction loss.
- **Expectation (before results), low confidence:**
  - X agrees more (D about +.04 against CV), V level, A and F level, memorises less;
  - R against CV still agrees more (about +.05);
  - CV against C small (|D| under .02).
- **Built (15 Dec, multiview-crl-b9; no run).**
  - `warm.py` (f7e9b6412679): stage 205's copy (74ad37258a12) with `--recon-target same|other` (default `same`).
    - With `other`, view v's code rebuilds view 1 − v's clean scan through view v's decoder.
    - `--recon-target other` without `--recon-weight` is refused.
    - The log line names the target.
  - **`check_copy.py`, run on the PC 13:43–14:15, passes** (`check_copy.txt`):
    - flags off leave the cluster original's model and report exactly (largest difference 0);
    - `--recon-weight auto`, with and without `--recon-target same`, leaves stage 205's copy's R exactly: model, decoders,
      weight and report (difference 0);
    - X trains, differs from R, logs its weight and the other-view target, saves its decoders and reloads for export;
    - `--recon-target other` alone is refused.
  - `export220.py`: stage 205's export with this copy (no backbone scale here).
  - `job_train.sh ARM SEED` (X or CV; runs `..._xrecon_sS` and `..._v100_sS` under `adni/stage220/`): stage 205's
    preemption-safe job script.
  - `remedies220.py`: stage 205's `remedies.py` with arms C, CV, W, R and X; comparisons X−CV and R−CV (rules S, A,
    F, V) and CV−C and W−CV (described); B described; the step-20,000 lines with each reconstruction loss.
    `test_remedies220.py`: 11 tests pass.
  - `job_s220_score.sh`; `submit_s220.sh` (six V100 jobs `burden-s220-{x,cv}-s{42,1,2}`, the four A100 nodes
    excluded); `wait_s220.sh` (scores and reads the rules into `rules.txt`; retries the scoring submission for up to
    12 hours if Run:ai refuses it, e.g. a lapsed login).
  - The dry run passes: tests, the copy check, the cluster's `warm.py`, `adni_width.py`, `code_audit.py` and
    stage 187's modules, all inputs present, no stage 220 run or job, Run:ai logged in. Not submitted: needs the
    user's OK.
- **Submitted 15 Dec 14:31 (multiview-crl-b9), on the user's "yes".** Six V100 jobs, `burden-s220-{x,cv}-s{42,1,2}`
  (four running and two queued at 14:33). `wait_s220.sh` (PID in `wait.pid`, log `wait.log`) submits
  `burden-s220-score` when they end and reads the rules into `rules.txt`. Stage 219 was read at 14:36, after these
  rules and the submission: R's extra agreement is scan-specific and displaces shared content. That makes rule V and
  X's reading the deciding test.
- **Trained and scored (16 Dec; read 09:13, desktop session af482f27).** All six runs reached step 20,000 by 05:25
  (`DONE_*` for each). The Run:ai login had lapsed, so `wait_s220.sh` retried the scoring submission from 05:30 until
  the user logged in; `burden-s220-score` ran 08:31–08:43 with 0 errors and the watcher wrote `rules.txt`,
  `rules.json` and `score.json`.
  - **Gates G, A and T pass** (C's drops and M reproduce stages 188 and 187 exactly; three seeds per arm).
  - **X against CV: described as it comes.** None of the readings fixed before results fits.
    - S: no difference beyond seed noise (D +.005 [−.000, +.011]; a X .738, CV .733).
    - A: level (Δ_A +.006 [−.000, +.012]).
    - F: unresolved (Δ_F +.013 [+.004, +.022]). Above the .01 "level" bound and under the .03 "gains" bound: a small
      gain, not a cost.
    - **V: matches less** (Δ_V −.098; whole-code T1–FLAIR agreement on new subjects X .713, CV .810).
    - B (described): less memorisation (Δ_B +.240; own-part drops .16–.20 against CV's .42–.44).
    - So X gets none of R's seed agreement, and its T1–FLAIR match falls as far as R's (−.098 against −.094). Rebuilding
      the other view's scan does not keep the shared match. The drop in V comes with the reconstruction term itself,
      whichever scan it rebuilds, not only with the reward for scan-specific content.
  - **R against CV: S agrees more** (D +.041 [+.036, +.047]; a R .775, CV .733), A level (+.005 [−.003, +.012]),
    F unresolved (+.011 [+.003, +.021], a small gain as for X), V matches less (Δ_V −.094; R .717). The reading "R's
    reading holds on the same GPUs" asks for F level or gains, and F is unresolved, so by the letter it is described;
    S agrees more on the same GPUs (+.041, against +.051 against C), so the gain was not the GPU.
  - **Described:**
    - CV against C (the GPU): D +.009 [+.004, +.014], Δ_A −.005, Δ_F −.005, Δ_V −.002, Δ_B +.035: all level.
    - W against CV: D +.021 [+.016, +.026] (no difference beyond seed noise), A and F level, V +.017. Against C, stage
      205 read W at +.030; about a third of that was the GPU.
    - P (variance-weighted seed agreement): C .810, CV .805, W .818, R .857, X .844.
    - The 64-unit autoencoders predict R best (kernel a .808) and X like C (.736; CV .722).
    - Reconstruction loss at step 20,000: X .318–.322, R .308–.311. The other scan is rebuilt nearly as well as the
      own scan, so "the other scan is too hard to rebuild" does not explain X's lack of gain.
    - Step 20,000, top-1 new / training subjects: X .63–.83 / .88–1.00, R .73–.82 / .97–.99, CV .74–.92 / .95–1.00.
  - **Expectation** (X agrees more, about +.04; V level; R about +.05 against CV; CV against C under .02): wrong on X
    (no gain, V lower); right on R (+.041) and on the GPU (+.009).
