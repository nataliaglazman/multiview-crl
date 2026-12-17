### Stage 205: does a smaller backbone (N), stronger weight decay (W) or dropout in the head (D) make the 2 mm 20-unit contrastive code memorise less, and its seeds agree more, without costing anatomy? (training; rules written 14 Dec, before this stage's code exists or any of its runs; the user said "can we test: 1, 5,6 and 7 please" to the memorisation options, multiview-crl-b9)

- **Why.**
  - Stage 188: each 2 mm contrastive seed's own part is memorised. The training loss ends near .02, with top-1 .88–1.00
    among the 1,121 training subjects against .65–.93 among new ones (stage 184's log reading).
  - Meehan et al. 2023: memorisation in self-supervised learning grows with the model's size and training length.
  - Tried: uniform batches (189), stronger moves and a softer InfoNCE (196), i-Mix and a linear head (201), a cycling
    temperature (202, running). Not tried: the backbone's size, or ordinary regularisation.
  - The linear head (201) shrank the head, not the backbone, and memorised more.
  - **Known before these rules:** stages 184, 187–189, 193, 196 and 201's results; stage 202 not yet read.
- **Arms.** Stage 131's 2 mm recipe (`bank_n4_96 cold 20000 2000 --pool tail --t1key t1 --real --residual --jitter 3
  --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --content-units 20 --code-batches 500
  --code-neighbours 31 --seed S`) with one change each:
  - **N, a smaller backbone:** `--backbone-scale 0.5`: the conv backbone's hidden and residual channels halved (64 → 32
    and 32 → 16; reference/flags.txt). About a quarter of its weights. TailCode's statistics and the prediction
    target follow the map's 32 channels.
  - **W, stronger weight decay:** AdamW's weight decay 0.1 in place of PyTorch's default 0.01, on every trained
    parameter.
  - **D, dropout in the head:** dropout 0.2 on TailCode's gauged pooled vector and on its head's hidden layer, in
    training only.
  - Seeds 42, 1, 2 per arm; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read step 20,000.
  - The trainer is a copy of stage 202's `warm.py` with three flags, off by default. With them off, the copy must
    leave the original's model exactly (checked before submission, as stage 201's `check_copy`).
  - Nine A100 jobs, then one CPU scoring job. Each needs the user's OK.
- **Reference.** C: stage 131's codes, seeds 42, 1, 2 (not retrained).
- **Scoring:** stage 202's `remedies.py` with the arms changed, and its modules and settings unchanged:
  - memorisation: stage 188's own-part drop;
  - seed agreement: stage 184's a, every ordered pair within an arm;
  - anatomy: stage 187's readout, M over the readable measures, whole table and the measures' own parts (k = 5).
- **Gates** (stage 202's): G (C's own-part drops equal stage 188's within .005), A (C's M equals stage 187's c20
  within .002), T (an arm is read only with at least two seeds trained to step 20,000 and exported).
- **Rules, each arm against C** (stage 202's words and margins):
  - **Rule B (memorisation), a rule here:** Δ_B = C's median own-part drop − the arm's, margin .08: memorises less
    (Δ_B ≥ .08), memorises more (Δ_B ≤ −.08), no difference otherwise.
  - **Rule S (seed agreement):** D, margin .03: agree more, agree less, no difference beyond seed noise, unresolved.
  - **Rule A (whole table)** and **Rule F (the measures' own parts):** Δ_A and Δ_F, margins .03 / .01: costs anatomy,
    gains anatomy, level, unresolved.
- **Reading, per arm (fixed before results):**
  - **A remedy:** B memorises less, S agree more, A and F each level or gains.
  - **Less memorisation only:** B memorises less, S not "agree more", A and F each level or gains (i-Mix's pattern).
  - **Costs anatomy:** A or F costs anatomy, whatever B and S read.
  - **No effect:** B no difference, S no difference, A and F level.
  - Anything else is described as it comes.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds; the margins come from stages 184, 187 and 188.
  - **Under-training (N):** a smaller network may simply learn less in 20,000 steps. Described: the step-20,000 log
    lines (training and held-out top-1 and loss) and the checkpoints' anatomy.
  - **A weaker push, not a different code (W, D):** if training top-1 falls toward chance, the arm trains less, not
    differently. Described: the same log lines.
- **Described:** rule M on each arm alone; P and the per-direction agreement; anatomy on held-out subjects; the
  autoencoders' a onto each arm; each run's step-20,000 lines.
- **Expectation (before results), low confidence:** N memorises less (Δ_B about +.10) with no gain in agreement and a
  small cost to the own parts; W no effect; D memorises a little less, below the margin.
- **Built (14 Dec, multiview-crl-b9; no run).**
  - `warm.py` (74ad37258a12): stage 202's copy (9cfc714e6a5f) with four flags, off by default: `--backbone-scale` (the
    backbone's hidden and residual channels scaled before it is built; TailCode takes the map's channels),
    `--weight-decay` (AdamW's), `--head-dropout` (dropout on the gauged pooled vector and after the head's LeakyReLU, so
    the Linear layers keep their state keys), and stage 206's `--recon-weight`. One copy serves both stages
    (`stage206/warm.py` is the same file).
  - `export205.py` (9bcef493d139): stage90/adni_width.py's export with the copy imported as warm; for a scaled run it first
    sets `warm.run_args` and TailCode's default channels from the run's report, so code_audit.load_run rebuilds it.
  - `check_copy.py`: flags off and the neutral settings (scale 1, decay .01, dropout 0) must leave the cluster
    original's model exactly; each arm must train and reload for export. Running on the PC (CPU, slow under another
    session's load); `submit_s205.sh` refuses until `check_copy.txt` says it passes for this copy.
  - `remedies.py` (19bbd6f91eab): stage 202's with arms C, N, W, D, R and each stage's reading; rule B is a rule for N, W and D.
    `test_remedies.py`: 12 tests pass (stage 202's, adapted).
  - `job_train.sh ARM SEED`, `job_s205_score.sh` (one scoring job for both stages), `submit_s205.sh` (twelve A100
    jobs: `burden-s205-{n,w,d}-s{42,1,2}`, `burden-s206-r-s{42,1,2}`), `wait_s205.sh` (scores and reads the rules into
    `causal/stage205/rules.txt`). Dry run passes; submitted 14 Dec 12:27 (below).
- **Submitted 14 Dec 12:27 (multiview-crl-b9), with the user's "sure let's submit".** `check_copy.txt` passes (flags off and the neutral settings: largest difference from the cluster original 0; N, W, D and R each train and reload for export; R's weight is logged and its decoders saved). The dry run passes. Twelve A100 jobs: `burden-s205-{n,w,d}-s{42,1,2}` and stage 206's `burden-s206-r-s{42,1,2}`. `wait_s205.sh` (PID in `wait.pid`, log `wait.log`) submits `burden-s205-score` when they end and reads the rules into `rules.txt`.
- **14 Dec 17:40:** N s1, N s2, W s1 and W s42 were preempted at 14:29 by another project's job; the retries refused the partial folders and the watcher marked them failed. N s42 and D s1 run; the rest wait for GPUs. A restart needs the user's OK.
- **Resubmitted 14 Dec 17:50 (user's "yes" and "maybe dont require them to run on an a100"):** `job_train.sh` (f92a571b4cba) now moves a preempted run's partial folder to `adni/preempted/` and trains again from step 0. `resubmit_s205.sh` resubmitted the ten jobs not running, with any GPU (A100 or V100-32GB; ~10 GB used); N s42 and D s1 continue on A100. Deviation, named before results: C (stage 131) trained on A100, so some arm seeds may run on a different GPU type; floating-point differences between GPUs are of the order of run-to-run noise, not a change of recipe. Each run's GPU is in its job log and will be listed with the results.
- **23:42:** N s42 and D s1 were also preempted (17:39); resubmitted with any GPU from step 0 on the user's OK. All twelve now run with the job script that restarts a preempted run.
- **Scored 15 Dec 13:21 (`burden-s205-score`), read 13:30 (multiview-crl-b9).** `rules.txt`, `score.json`, `finals.txt` (0 ID-shaped lines each). Gates G, A and T pass (C reproduces stages 188 and 187 exactly). All twelve arm seeds trained on V100-32GB; C (stage 131) on A100 (the deviation named before results).
  - **N (backbone halved): described as it comes** (B more memorisation, S agree less, A unresolved, F level). D −.098 [−.103, −.093] (a .626 against .724); Δ_B −.086; Δ_A −.023 [−.028, −.016]; Δ_F −.007. The smaller network memorises more and its seeds agree less. Expectation (memorises less) wrong.
  - **W (weight decay 0.1): described as it comes** (B no difference, S agree more, A level, F unresolved). D +.030 [+.025, +.035], exactly at the margin (the lower end below it); Δ_B +.020; Δ_A −.003; Δ_F −.011 [−.017, −.005]. Expectation (no effect) about right; the agreement gain is borderline and could be the GPU change.
  - **D (head dropout 0.2): COSTS ANATOMY.** Δ_F −.040 [−.048, −.031] (held-out −.018); Δ_A −.020 (unresolved); memorises less (Δ_B +.200); agreement no difference (D +.002). The 64-unit autoencoders predict D's code much less (.44 against C's .74): a different code, not a steadier one. Expectation (a little less memorisation, below the margin) wrong.
  - Described: the variance-weighted agreement P is C .81, N .72, W .82, D .92, R .86; training top-1 at step 20,000 is .93–1.00 for N and W (as C), .70–.99 for D.
