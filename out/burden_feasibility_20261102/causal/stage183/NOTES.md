# Stage 183: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked
where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 183: on ADNI at 2 mm, where does the 20-unit contrastive network lose the own parts of FreeSurfer's measure groups: in the backbone during training, after it, or nowhere? And does a 64-unit code recover what the 20-unit code drops? (no training; rules written 11 Dec about 15:45, after the readout simulation; the posterior-fossa target PF added about 15:48, after reading stages 185 and 186's rows; both before any of this stage's ADNI code ran or any result; the user said "Draft it" to "Should I draft the where-is-it-lost check on ADNI?"; the Run:ai job needs the user's OK)

- **Why.**
  - The user's two explanations for ADNI's missing contrastive gain are feature suppression (a feature the code
    could hold is pushed out by easier ones) and too little width. Where a feature is lost tells them apart:
    - **suppression:** training removes the feature from the backbone itself;
    - **width:** the backbone keeps it, the narrow code drops it, and a wider code gets it back;
    - **neither:** the scan does not show it at 2 mm, or the code keeps what the scan shows.
  - This split was done once on the synthetic bank (`section_readout.py`): the backbone held the lesion's section at
    .97–.98, and the code lost about .04, a little at the pooling and a little at the head. It has never been done
    on ADNI.
- **Known before these rules** (earlier stages; none of this stage's results):
  - Stage 158 (k = 1 own parts, image crops, lower view): VENT shows in V, PV, DG and CB; MTL in MT (.19) and LT
    (.14); ASYM, read as one group, in V (.34) and PV (.26); DGM in every crop; THICK and WMH nowhere.
  - Stage 165: the crop readout is the weak link, not misalignment (V reads raw VENT at .64, a person's own crops
    .90). So the image control is a floor, not a ceiling.
  - Stage 150: label-free width at 2 mm is about 15–16 from 32 to 1,024 units.
  - Stage 181 (read 11 Dec 09:41, ridge-first readout K′, replacing stage 175): width helps the contrastive code's
    own parts at 2 mm (+.060 at 64 units, +.052 at 512) and the autoencoder's more (+.072, +.106). Stage 175's
    earlier "width buys nothing" no longer stands.
  - Stage 185 (another session, read 13:08): the 512-unit autoencoder's lead over the contrastive code sits on
    measures both scans show (+.062 [+.054, +.071]), the pattern suppression predicts. The largest leads are in the
    posterior fossa: cerebellar cortex, brainstem, fourth ventricle.
  - Stage 186 (read 13:42): the posterior fossa is a contrastive blind spot at every width (+.092 at 20 units,
    +.142 at 512; cerebellar cortex +.22/+.21 at 20), while the rest is level at 20 units (+.008). TailCode's
    interior-cell restriction is not the cause (E2). Untested plain explanation: the posterior fossa differs between
    each subject's two scans (FLAIR coverage, skull-strip level). Stage 187 (pending) retrains 64 units without the
    recipe's shifts and rotations.
  - So this stage adds a posterior-fossa target (PF), the one place a contrastive deficit is known.
- **Data.** Stage 156's 1,019 subjects (bank 1,552; a same-visit FreeSurfer row; every measure finite), its measures
  (log volumes, residualized on the acquisition one-hots, standardized) and its image-crop components, read from the
  cluster's caches (`adni/stage156/work`, `adni/stage158/work`, read only). Every reading is cross-fitted over all
  1,019 subjects in stage 156's five folds.
- **Targets, fixed now.** Own parts at stage 158's k = 1: each column minus its cross-fitted kernel prediction from
  the first shared score (the first principal component of the group-balanced columns, mostly atrophy and size). Each
  target has a home crop, chosen by anatomy:
  - **VENT** (6 columns: lateral and inferior lateral ventricles, 3rd, 4th) in V;
  - **MTL** (12: hippocampus, amygdala, entorhinal and parahippocampal volume and thickness) in MT;
  - **DGM** (8: thalamus, caudate, putamen, pallidum) in DG;
  - **WMH** (1: WM hypointensities, ST128SV) in PV;
  - **THICK** (4: the lobes' mean thickness) in CX;
  - **ASYM_H** (hippocampal asymmetry) in MT, and **ASYM_V** (lateral-ventricle asymmetry) in V. Stages 156 and 158
    read these two as one group; here each is read in its own structure's crop.
  - **PF** (6: cerebellar cortex and white matter, left and right, brainstem, fourth ventricle; ST17, ST76, ST18,
    ST77, ST1, ST9 SV) in CB. Built as stage 156 builds its columns (log, residualized on the same acquisition
    one-hots, standardized). Its own parts are taken against the same first shared score, which still uses stage
    156's columns only. If any of the 1,019 subjects lacks one of these values, PF is not read (said).
    - Checked on the cluster's FreeSurfer table before any result (counts only): every row whose cerebellum or
      brainstem is blank (16 of 12,151) also lacks the hippocampus or the fourth ventricle, which stage 156
      requires. So PF is read for all 1,019.
    - The fourth ventricle (ST9SV) is also one of VENT's six columns, so its own part is the same column in both.
- **Sources**, per seed (42, 1, 2) and view:
  - **IMG:** the crop's image, stage 156's 64 components (as stage 158 read them).
  - **MAP0:** the run's untrained twin (its architecture at its own initial weights), the backbone's map over the
    crop's cells. The map is a 24³ grid of 64 channels; a 4³ block of the 2 mm grid is a cell of the crop when at least
    half of it is in the crop (MT 24 cells, V 63, DG 52, PV 111, CX 288, CB 302). Every feature (cell × channel) is
    standardized on the bank's training split, then reduced to 64 components fitted on that split.
  - **MAP:** the trained backbone's map, the same way.
  - **CODE:** the 20-unit code, as stage 156 read it (stage 131's export, gauge recomputed).
  - **C64:** stage 150's 64-unit 2 mm code with the same seed number (a separate training run).
  - Described: **POOL** (the head's input: TailCode's gauged pooled vector, 448 features, 64 components), **GAP**
    (the map's average, 64), **FLOOR** (the untrained code, if stage 156 built it), **REF** (the first shared score
    itself, from every source), and a cross-validated linear ridge on 256 components of every map and pooled vector.
- **Readout.** Stage 156's kernel R² (`crop_gate.kernel_r2`: RBF kernel ridge, penalty and width by 3-fold CV inside
  each of 5 folds, seed 0) on standardized features. A target's reading is the variance-weighted mean of its
  columns' R² (stage 156's u).
- **The simulation, run before these rules** (`sim.json`, `where_lost.py simulate`; synthetic only).
  - n = 1,019, 25 draws at each of three levels (readout R² about .10, .23 and .42). Each draw: two equally
    informative 64-column sources of the same target, read on the same folds; lossy sources; and a 20-column source
    against the same 20 columns plus 44 of unrelated structure.
  - The paired null's SD is .019–.024; 95% of its draws lie within ±.034 to ±.040; the largest is .043–.060.
  - **m = .05:** the smallest of .02–.06 at which the null falls to −m or below in at most 5% of draws at every
    level, and exceeds m in size in at most 5%.
  - Power at m: a true loss of about .09 is detected in 92–96% of readings, one of .05 in 40%, and .13 or more
    always.
  - Width charge: at the same signal, a 64-column source reads .020–.029 below a 20-column one. So A (CODE, 20
    columns, minus MAP, 64) leans toward "keeps", and W (C64 minus CODE) toward "does not", each by about that much.
    Both are conservative for the call they would make.
  - At the rule's 2 of 3 seeds, a target is falsely called lost with probability at most .0047 (the worst level,
    the two views treated as one).
- **Gate.** A target is tested only if IMG reads it at .10 or more in both views (stage 156's line). Otherwise it is
  "not in the scan at 2 mm, by this control".
- **Calls per gated target**, from each step's difference per seed and view, with m = .05:
  - a step **loses** the target when its difference is −m or below in both views in at least 2 of the 3 seeds;
    **keeps** it when the difference is above −m in both views in at least 2 of 3; otherwise **unresolved**.
  - **B** (the backbone): MAP − MAP0.
  - **A** (after the backbone): CODE − MAP.
  - **W** (width; only where A loses): C64 − CODE. It **recovers** the target at +m or more in both views in at least
    2 of 3 seeds, **does not** below +m in both views in at least 2 of 3; otherwise unresolved.
- **Rules**, over the gated targets:
  - **S183 (suppression).** B loses at least half of them (and at least one): **training removes them from the
    backbone**. B keeps every one: **no suppression**. Otherwise **partly**.
  - **A183.** A loses at least half: **the 20-unit code drops what its own backbone holds**. A keeps every one:
    **the code keeps what its backbone holds**. Otherwise **partly**.
  - **W183 (width).** Among the targets A loses: W recovers at least half: **width**. W does not recover any of them:
    **not width (the pooling or the objective)**. Otherwise **partly**. Not read if A loses no gated target.
  - Described: P (POOL − MAP) and H (CODE − POOL), which split A into the pooling and the head; IMG against CODE
    (does the code keep what the scan shows?); REF; FLOOR; the ridge check; every per-seed difference.
- **Parity, all required; if any fails, no rule is read.**
  - The recomputed subjects and measures equal stage 156's to 1e-9 (otherwise the job stops before reading).
  - The own parts equal stage 158's cached `own_k1.npy` to 1e-6.
  - IMG's readings of VENT, MTL, DGM, WMH and THICK equal stage 158's step A to 1e-6.
  - The export's codes reproduce stage 131's: every unit's correlation with itself at least .999, per seed and view
    (stage 131 exported on A100s, whose convolutions use TF32; this job runs on CPUs). Otherwise the export stops.
- **Plain explanations, said before any result.**
  - A trained and an untrained map spread their variance differently, so 64 components could keep a feature in one
    and drop it in the other with no information lost. The ridge on 256 components is the check (described).
  - About 740 of the 1,019 subjects trained the network, as in stages 141–158. A memorised feature would read
    better on them; this stage does not split them.
  - C64 is a separate training run, so W mixes width with a different backbone.
  - The image control is weak (stage 165): a target that fails the gate may still be in the scan.
  - For PF, "training removes it from the backbone" fits suppression and stage 186's untested explanation alike: the
    objective drops content that differs between the two scans, as the theorem says it should. This stage cannot
    tell them apart; stage 187's retrain without shifts and rotations, and a check of how alike the two scans' posterior
    fossae are, would.
- **Expectation** (written before any result):
  - Gate: VENT, MTL, DGM and ASYM_V pass; THICK and WMH fail, as in stage 158; ASYM_H is a toss-up (confidence
    moderate). PF passes (confidence low: the cerebellum's own part after atrophy may be mostly size).
  - PF: B loses it (training removes the posterior fossa from the backbone), the only target where I expect that
    (confidence low).
  - S183 **no** or **partly**: random convolutional features already hold most of what a crop shows, and training
    for identity is unlikely to remove ventricle or deep grey matter shape, which tell people apart (confidence low).
  - A183 **partly**: the code keeps VENT and ASYM_V, which are large and ventricle-shaped, and drops MTL and DGM,
    which are local and diluted by whole-brain pooling (confidence low).
  - W183 **partly**: stage 181 found width helps own parts at 2 mm (+.060 at 64 units), but some of the loss is the
    pooling, which width cannot fix (confidence low).
  - Overall I expect "lost after the backbone, mostly at the pooling", not suppression. That would point to the
    readout (TailCode's whole-brain pooling) rather than the objective.
- **Code and run** (`causal/stage183/`).
  - `where_lost.py` (452ed571211a): `simulate` (PC), `export` (cluster), `score` (cluster), `rules` (PC).
  - `test_where_lost.py` (6ba0ba5e16ad): 17 tests pass at one and four threads. They cover the real 2 mm
    architecture end to end on a fake bank, where the export's codes reproduce `adni_width.export`'s exactly
    (largest difference 0.0).
  - The pinned modules are stage 156's (every hash matches) and stage 158's `shared_atrophy.py`.
  - `job_s183.sh` (ecc71e1a9322; it writes "stage 183 FAILED" to its log on any error), `submit_s183.sh`
    (ade32c2d1a94), `wait_s183.sh` (acd158d8b0f0).
  - `DRY=1 bash submit_s183.sh` passed every check on 11 Dec at 15:53, with PF in the code: every input is on the
    cluster (stage 150's three 64-unit exports included, the same array layout as stage 131's: 1,121 / 275 / 156
    subjects) and runai is logged in.
    - The cluster's `warm.py` (69506dc92387) differs from the PC's (24d2c6355401) only in training additions
      (Projector, RunningMoments, Sufficiency). Every function the export calls is identical.
    - `training/main_conv_synthetic.py`, `models/multiview_encoder.py` and `data/cluster_batches.py` match.
  - One Run:ai CPU job, `burden-s183` (16–32 cores, 64–128 GB): the export, then the score; about an hour in all.
    It is **submitted only with the user's OK**. `wait_s183.sh` copies back `score.json` and the logs after the
    subject-ID check and writes `rules.txt`.
