### Stage 193: does the 2 mm 20-unit contrastive code read less anatomy as it memorises during training? A learning curve from stage 189's checkpoints (no training; rules written 12 Dec about 22:08, before this stage's code exists or any of its results; the user said "Let's do 1 and 2", multiview-crl-e0)

- **Why.**
  - Stages 187–189: with 1,121 training subjects, each seen about 570 times in 20,000 steps, the contrastive task
    (match each subject's two scans) can be solved by memorising who is who.
    - Training longer costs anatomy: 512 units, 20,000 → 40,000 steps, ΔL −.040.
    - Without shifts and rotations, the 64-unit code memorises almost completely and reads less anatomy (Δ −.085).
    - Stage 189: the 20-unit code memorises with uniform batches as with code batches (rule M on the uniform arm at
      step 20,000: memorised).
  - Not shown: when anatomy peaks during training, and whether the code reads more anatomy before it memorises.
  - Stage 189's uniform (U) and replica (R) runs kept a checkpoint every 2,000 steps. So the curve needs only
    exports and scoring, no training.
  - **Limit, stated before results.** At 20 units the contrastive code already reads about as much anatomy as the
    autoencoder at step 20,000 (whole .185 against .193; held-out subjects .186 against .180; stage 187).
    - So this stage can show anatomy falling as memorisation grows, but not a gap to the autoencoder closing.
    - That gap is at 512 units (.199 against .259). Testing it needs new 512-unit runs that keep checkpoints.
  - **Plain explanations, named first:**
    - (1) overfitting: anatomy peaks early and falls as memorisation grows;
    - (2) anatomy levels off early and stays level while memorisation grows, so memorising costs this code nothing;
    - (3) anatomy is still rising at step 20,000 (under-trained at 20 units).
  - **Known before these rules:** stages 187, 188 and 189's results above, and the U runs' step-20,000 log lines
    (top-1 on new / training subjects .778/.949, .909/.995, .933/.991). No intermediate checkpoint or intermediate log
    line of these runs has been read.
- **Codes.**
  - **U:** `adni/runs/adni_n4_96_uniform_predict1_c20_20k_j3_s{42,1,2}/model_{02000,…,20000}.pt`, 30 checkpoints.
  - **R (described):** `adni/runs/adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42/model_*.pt`, 10 checkpoints. It is
    stage 131's code-batch recipe, one seed.
  - Each checkpoint gets its own folder under `adni/stage193/ckpt/`. It holds a link to its run's `report.json` and a
    link named `model.pt` to the checkpoint.
  - It is exported by the cluster's `stage90/adni_width.py export` (04369a9e05ec), as stage 189 exported its runs.
    The gauge is recomputed over the clean training images at that checkpoint.
  - One A100 job per run.
  - **References at step 20,000 (described):** stage 131's code-batch codes (c20, three seeds), the 20-unit 2 mm
    autoencoders (ae20, three seeds) and the image.
- **Readout.** Stage 187's, unchanged (`retrain.read`, from the cluster's `stage187/` copies).
  - Stage 181 part B's cross-fitted ridge-first kernel K′ over the 982 subjects with FreeSurfer anchors (five
    folds).
  - Per measure, the seeds' median of the view-averaged R².
  - M is the mean over the readable measures: those the 2 mm image reads at .10 or more.
  - The whole table (k = 0) for the rule; own parts (k = 5) described.
  - R² comes from the same cross-fitted predictions, computed three ways:
    - over all 982 subjects;
    - over the 710 readout-training subjects alone (all were contrastive training subjects);
    - over the 272 held-out subjects alone (new to the contrastive model).
  - Resamples: 1,000 over held-out subjects (stage 181's seed), the same draws for every code and step, so the
    comparisons are paired.
- **Memorisation.** Stage 188's measure, unchanged (`memorisation.py` ae0cecd5ed06), on U's three seeds at each step.
  - A seed's own part is what the other two seeds at the same step do not predict.
  - Rule M is read at each step with d* = .027 (stage 188's simulation, 20-unit codes at this n).
- **Training logs (described):** each U and R run's evaluation lines every 2,000 steps (validation and training
  top-1, held-out loss).
- **Gates.**
  - **E, export replica:** each run's step-20,000 checkpoint, exported here, matches stage 189's export of its
    `model.pt`: same IDs, codes within 1e-4. Otherwise not read.
  - **A, readout replica:** c20's and ae20's M (whole and own, all subjects) equal stage 187's within .002 (stage
    187's replica tolerance). Otherwise not read.
  - **G, memorisation replica:** U's own-part drops at step 20,000 equal stage 189's (.3626, .3982, .4150) within
    .005. Otherwise not read.
  - **T:** all 30 U checkpoints are exported. Otherwise not read.
- **Rule F: does anatomy fall after its peak?**
  - s* is the step (2,000 … 20,000) at which U's M over the 710 readout-training subjects is highest (the earliest on
    a tie).
  - Δ_F = M(s*) − M(20,000) over the 272 held-out subjects, with paired resamples.
  - s* is picked on other subjects, so the choice cannot flatter Δ_F. If s* is 20,000, Δ_F is 0.
  - **Falls:** Δ_F ≥ .03 with its interval above 0.
  - **Level:** |Δ_F| ≤ .01 with its interval inside ±.03.
  - **Unresolved:** otherwise.
  - The margins are stage 187's rules J and L's (.03, .01, .03), on the same readout and statistic.
- **Rule M at each step:** stage 188's, unchanged (memorised / partly / not memorised). The first step that reads
  "memorised" is reported.
- **Reading the two together (fixed before results):**
  - "Falls" with memorisation present at step 20,000 but not at s* is plain explanation (1): anatomy falls as the
    code memorises.
  - "Level" while memorisation grows is explanation (2). "Grows" means the seeds' median own-part drop at step
    20,000 is at least d* above step 2,000's. (Made precise at 22:18 while writing the code, before any result.)
  - s* = 20,000 is explanation (3).
  - Any other combination is described as it comes.
- **Described:** the M curves (whole and own parts; all, training and held-out subjects) for U and R, beside the
  references; the drops and memorised shares per seed and step; the logs' top-1 per step; s*.
- **Expectations (before results).**
  - Rule F: level. At step 20,000 the 20-unit code reads as much anatomy as its autoencoder, which leaves little
    room above it.
  - Rule M: memorised by step 10,000. The drops at 20,000 are .36–.42, ten times d*.
- **Built and submitted (12 Dec 22:23, multiview-crl-e0).** `curve.py` (score on the cluster, rules on the PC); its 10 tests pass on stand-ins, including that its readout reproduces stage 187's `retrain.read` exactly. The dry run's checks passed: the cluster's `stage187/` modules match the PC's, its `warm.py` and `adni_width.py` are stage 189's, and all 40 checkpoints, the four runs' reports, exports and logs, and the references are there. Four A100 export jobs (`burden-s193-export-{u42,u1,u2,r42}`) were submitted at 22:23. `wait_s193.sh` (PID 3301201, `wait.pid`) submits `burden-s193-score` once all four are done, then reads the rules.
- **Read (12 Dec 23:13–23:15, multiview-crl-e0).** Exports ran 22:23–22:42 (four A100 jobs, 13–19 minutes each);
  scoring 22:42–23:13 (`rules.txt`, `rules.json`, `score.json`, `logs/`).
  - **Gates T, E, A and G pass, every replica exact.** The step-20,000 exports equal stage 189's (largest gap 0). c20's
    and ae20's M equal stage 187's (gaps .0000). U's drops at 20,000 equal stage 189's (.0000).
  - **Rule F: LEVEL.** s* = 20,000, so Δ_F is 0 by construction.
  - **Rule M:** partly at step 2,000; memorised from 4,000 on. Own-part drops (seeds 42/1/2): +.04/+.02/+.06 at
    2,000, +.07/+.09/+.11 at 4,000, +.18/+.20/+.23 at 10,000, +.36/+.40/+.42 at 20,000.
  - **Reading by the rules: explanation (3), anatomy still rising at step 20,000.** This rests on a near-tie.
    - On the training subjects, step 20,000's M (.17659) beat step 18,000's (.17655) by .00004.
    - Had s* been 18,000, Δ_F would be +.003, and the same rules would read explanation (2): level while memorisation
      grows.
    - Either way, anatomy does not fall while the code memorises.
  - **Described:**
    - **U's whole-table M:**
      - all subjects: .162 at 2,000, .161–.163 to 10,000, then .169, .171, .177, .182 and .181 at 12,000–20,000;
      - training subjects: .156–.157 to 10,000, then up to .177;
      - held-out subjects: .171 at 2,000, .168–.175 to 10,000, then up to .192 at 18,000 and .189 at 20,000.
    - **Paired, held-out subjects:**
      - whole table: 20,000 − 2,000 +.018 [+.003, +.033]; 20,000 − 10,000 +.018 [−.002, +.042]; 10,000 − 2,000
        −.000 [−.016, +.016];
      - own parts: +.027 [+.013, +.041], +.015 [+.003, +.029] and +.012 [+.002, +.020].
    - **Own parts' M** (all subjects) rises steadily, .063 → .095.
    - **R (code batches, seed 42):** whole M (all subjects) .161 → .179, the same shape.
    - **Memorisation:**
      - the own part's cross-view agreement among training subjects goes from .02–.07 at 2,000 to .47–.68 at
        20,000; among new subjects from about 0 to .11–.26;
      - the whole code's agreement among training subjects goes from .83–.84 to .94; among new subjects it is
        .75–.76 at 2,000 and .74–.77 at 20,000, with no gain after step 2,000.
    - **The training logs' own top-1** (validation / training, U median) swings mid-training, then ends at .91/.99.
      - Between 4,000 and 10,000 it is .28–.49 / .34–.62.
      - Single seeds swing more: seed 2 reads .67 at 8,000 and .16 at 12,000.
      - These are the trainer's running evaluations; described only.
    - **References at 20,000** (whole, all subjects): c20 .185, ae20 .193, the image .199.
  - **Expectations:**
    - F "level" held by the letter but not for the expected reason: I expected a plateau, and anatomy rose in the
      second half.
    - M "memorised by step 10,000": memorised already at 4,000.
  - **Plain reading.**
    - At 20 units the code starts memorising its training subjects within the first 4,000 steps, and the memorised
      part keeps growing to the end.
    - Anatomy does not fall meanwhile. It holds level for 10,000 steps, then rises about .02 on held-out subjects.
    - So at this width, memorising does not crowd out anatomy within 20,000 steps, and stopping early would not help.
  - **Not shown:** stage 187's cost of longer training was at 512 units, from 20,000 to 40,000 steps. Whether the
    20-unit code would lose anatomy after 20,000 steps, or whether the cost comes with width, is not shown here.
