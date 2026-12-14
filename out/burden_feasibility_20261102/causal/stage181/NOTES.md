### Stage 181: cross-fitted re-reads with stage 177's ridge-first readout (no training; rules written 11 Dec about 08:56, after stage 177 A1 was read and before this stage's code exists or any of its results; the user said "Ok let's do it" to "(a) re-read stages 154 and 157's both-scan gaps with cross-fitting … (b) re-read stage 175's 64- and 512-unit codes the same way")

- **Why.**
  - Stage 177 A1 found that stage 105's kernel readout fails in two ways.
    - With the two near-duplicate views of a contrastive code side by side, it reads *less* than from one view.
    - With 512 columns, its unpenalized least squares overfits (stage 175: R² −0.8 to −1.8).
  - K′, the same kernel with ridge as its first stage, passes check S (side by side ≥ best single view − .02) when
    cross-fitted over all subjects (stage 177's V2), but not when fitted on the bank's training subjects and read on
    new ones (V3: four of five contrastive codes fail).
  - Stage 154's V, stage 157's both-scan gap and stage 175 were all read training → new subjects. Under K′ in that
    design, stage 154's V stands only as a lower bound (64³ .069), and stage 157's 1 mm gap moved from −.053 to −.001.
  - **This stage knows those results.** Its readings replace stage 175's W and M (whose readout was defective), and
    sit beside stage 154's V and stage 157's described gap without replacing them.
- **Readout (every part).**
  - K′ (stage 177's `predict_prime` "kernel"; the ridge readout as "linear"), cross-fitted over all subjects (the bank's
    training, validation and test subjects together).
  - Five folds (`code_to_code.fold_list`, seed 141), with x and y standardized on each fold's fitting rows.
  - R² pooled over all subjects. Intervals from 1,000 resamples of subjects (seed 181), the same for every
    representation.
  - Described: the same predictions scored on the held-out subjects only.
- **Part A: stage 154's V and stage 157's both-scan gap.**
  - Pairs exactly as before:
    - stage 154's part A: the three 3 mm 20-unit seeds as targets; partners are the other two seeds cut to 14
      components; predictors are the 64³ and 16³ autoencoders;
    - stage 157's both-scan gap at 2 mm and at 1 mm: contrastive seeds 1 and 2 as targets; partners are the other
      cut to 20 components; the predictor is the 20-unit seed-42 autoencoder at that resolution.
  - Modes: "same" (each partner and predictor on the target's view) and "both" (both views side by side). G is
    `code_to_code.gap_block`'s, as before.
  - **Check S:** for every partner and predictor x, every target and every view, P(t | x both) ≥ P(t | x on t's
    view) − .02. Any failure in a design means its "both" G is not read.
  - **Rule V′ (stage 154's V, thresholds unchanged).** G_both per autoencoder, against its own cross-fitted same-view G.
    - **Survives:** for both autoencoders, G_both ≥ .05 with its interval above 0 and ≥ half of its same-view G.
    - **Per scan only:** for both, G_both ≤ .02 with its upper bound ≤ .05.
    - **Partly:** otherwise.
    - **Not read:** check S fails.
  - Described: stage 157's G (same and both) at 2 mm and 1 mm (1 mm provisional, two contrastive seeds); the held-out
    versions; stages 154, 157 and 177's earlier values beside them.
- **Part B: stage 175's width comparison at 2 mm.**
  - Stage 175's codes (contrastive and autoencoder at 20, 64 and 512 units, three seeds, plus each wide code's top 20
    components), its targets, and its readable set (the 2 mm image reads ≥ .10, now cross-fitted).
    - The targets are FreeSurfer's whole table and own parts at k = 5, both built on the training subjects as stage
      175 built them.
  - Its statistics (M, ΔW, D) and rules W and M are unchanged, as is precondition C (stage 175's training records).
  - **Check S_w:** for each model and wide width, M of the whole code ≥ M of its top 20 components − .02 (whole and
    own parts separately). If it fails, that model's W and that width's M are not read.
  - These readings **replace stage 175's W and M**; stage 175's are kept, its 512 rows withdrawn.
  - Described: the ST128SV values per seed and view.
- **Expectation** (low confidence):
  - Part A: S passes; V′ partly, with G_both at 64³ between .07 and .10 and at 16³ under .03. Stage 157's 1 mm G_both
    is near 0.
  - Part B: S_w passes; the 512 codes no longer collapse. W: no gain or unresolved for the contrastive code, helps or
    unresolved for the autoencoder at 64. M at 64 partly or better.
- **Run.** One Run:ai CPU job, no training. Only aggregates come back (`score.json` and the logs), each checked for
  anything shaped like a subject ID.
- **Built, and submitted 11 Dec 09:03 as `burden-s181`** (Run:ai CPU), under the user's "Ok let's do it". Files in
  `causal/stage181/`:
  - `recross.py` (857090ee660a):
    - `predict_k`: K′ for every target column at once (`kprime_columns`: ridge with a penalty per column, then each
      column's kernel setting by leave-one-out in stage 177's order);
    - `cross_predict`, `cross_pair`, `gap_design` (G in both modes, check S, the held-out G), `part_a`, `part_b`;
    - `verdict_v_prime`, `check_sw`, and `rules`, which runs stage 175's `width.rules` unchanged, then applies
      S_w.
  - Pinned: stage 177's `verify.py` (2a21e3adeca0) and its modules; stage 175's `width.py` (ffd8cc89842d: 61d6c7b46408
    as run, plus its docstring fix).
  - `test_recross.py` (84dfa222287d): 4 tests pass.
    - The vectorized K′ equals stage 177's per-column K′ to 1e-6.
    - Cross-fitted, both views side by side pass check S on stage 177's stand-in pattern.
    - Rule V′.
    - The rules end to end, with S_w overriding W and M and precondition C read from training records.
  - **A smoke run on stand-ins** (`scratchpad/smoke181.py`, loaders mocked) ran parts A and B and the rules end to
    end, with precondition C read from stage 175's real training records.
    - Seen there, not a defect: on stand-ins whose extra columns are pure noise, the 512-unit codes read low. The
      RBF's gamma scales with 1/width, so noise columns dilute the kernel. On real codes, check S_w compares each
      wide code with its own top 20 components.
  - `job_s181.sh` (a447978321ad); `submit_s181.sh` (39032cd8af38), whose checks all passed (including stage 150's and
    stage 175's wide codes on the cluster); `wait_s181.sh` (bc7dc4cbee60, log `causal/stage181/wait.log`).
- **Read 11 Dec 09:41; recorded 12:45.** The job ran 09:09–09:38 (`rules.txt`, `rules.json`). Check S passes in
  every design and S_w for every wide code.
  - **Part A, rule V′: survives.**
    - Autoencoder given both scans: 64³ G .117 [.110, .126] (same view .139); 16³ .056 [.049, .063] (same view .096).
      Both are above .05 with intervals above 0, and above half of their same-view G.
    - Held-out subjects alone agree: .107 and .049.
    - **Stage 154's "partly" (.062/.005) was mostly the readout defect.** Giving the autoencoder both scans
      removes a sixth of the 64³ gap and about two fifths of the 16³ gap, not most of either.
  - **Stage 157's both-scan gap (described):**
    - 2 mm .082 [.077, .088] (same view .133);
    - 1 mm .069 [.063, .075] (same view .130; provisional, two contrastive seeds);
    - held-out alone .092 and .079.
    - The 1 mm "−.053" (old kernel) and "−.001" (K′, training → new) were the defect. With both scans, the
      autoencoder still misses content the contrastive seeds share, at every resolution.
  - **Part B** (192 readable whole measures, 37 own parts; precondition C holds). These readings replace stage 175's
    W and M.
    - **W.**
      - Contrastive: whole 64 +.027, 512 +.014, unresolved; own 64 +.060, 512 +.052, helps.
      - Autoencoder: whole 64 +.044, 512 +.066, helps; own +.072, +.106, helps.
    - **M** (D = autoencoder − contrastive):
      - whole: 20 no difference (+.008); 64 partly (+.025); 512 better (+.061 [+.053, +.070]);
      - own: 20 partly (+.017); 64 partly (+.028); 512 better (+.070 [+.061, +.080]).
    - Top 20 components (described): the contrastive wide codes' top 20 read less than the 20-unit codes (−.03/−.04
      whole); the autoencoders' are flat. What width adds lies beyond the top 20 directions.
    - **ST128SV own part** (described; T1 | FLAIR, seeds 42/1/2):
      - 20 units: contrastive .12/.10/.08 | .12/.10/.09; autoencoder −.01/.02/.01 | .01/.02/−.00;
      - 64: contrastive .25/.11/.17 | .29/.18/.21; autoencoder .07/.06/.08 | .16/.23/.14;
      - 512: contrastive .19/.28/.25 | .27/.31/.28; autoencoder .10/.09/.16 | .35/.29/.25;
      - the 2 mm image .10 | .30.
      - **The contrastive lead on the lesion's own part is a narrow-code effect.** It is clear at 20 units, smaller
        at 64, and gone in FLAIR at 512, where the autoencoder reaches the image.
  - **Reading.** At 20 units the objectives read FreeSurfer's anatomy about equally. The contrastive code keeps the
    lesion's own part and content the autoencoder cannot predict even from both scans (G .08–.12). Given more units,
    the autoencoder reads more of the whole table than the contrastive code (+.06 at 512) and catches up on the
    lesion.
    - This fits the capacity account (described, not tested here). A narrow reconstruction code spends its units
      on high-variance pixels and drops small-footprint factors. A wide one keeps them.
- **Expectation against result.**
  - Part A: V′ survives, where "partly" was expected (G_both .117, above the expected .07–.10). The 1 mm gap is .069,
    not near 0.
  - Part B: S_w passes. W for the autoencoder helps everywhere. The contrastive code helps on own parts, more than
    expected. M at 512 is better, not partly.
