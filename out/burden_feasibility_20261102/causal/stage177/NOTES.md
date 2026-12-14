### Stage 177: the triple check of stages 173 and 174 and of stage 157's lesion lead (no training; rules written 10 Dec about 19:35, after stages 173 and 174 were read and after the independent review, before this stage's code ran and before any of its results; the user asked "can you triple check all the results above; make sure the measurement method is correct and the redout is too", then said "Yes, build and run")

- **Why.**
  - The independent review (stages 173 and 174's notes, 10 Dec about 19:25) found no coding bug that changes a
    verdict. It did find a flaw in stage 174's rule: pooled out-of-fold AUC mixes five folds' differently scaled
    scores, by up to about .04, on the scale of X's .03.
  - It also found that stage 174's FreeSurfer comparison was unpaired, and that the resolution "pattern" had no
    interval.
  - Not raised by the review: stage 173's WMH comparison is per view, and each per-view autoencoder sees one scan.
    That is stage 154's confound, which explained the earlier code-to-code gap.
  - **This stage knows the results it checks.** Its verdicts confirm or fail to confirm them. They do not replace
    the original readings, except **X′, which replaces stage 174's X** because the method was wrong. Both are kept.
- **Part V1, diagnosis.** Stage 174's labels, tasks (CN/AD, CN/MCI, MCI/AD; conversion is left out, with too few
  converters) and representations (both views side by side), with the AUC corrected.
  - **AUC by ranks within folds.** Each outer fold's held-out scores are turned into ranks within that fold, scaled
    to (0, 1].
    - Five repeats with outer seeds 174–178 (stratified, shuffled). The inner CV is stratified and shuffled with
      the same seed.
    - Each subject's score is the mean of its five within-fold ranks. AUC is computed on those means.
    - The same L2 logistic regression with 10 penalties chosen on AUC.
    - 1,000 bootstrap resamples of subjects, the same for every representation.
  - **Rule X′.** Stage 174's rule X (thresholds .03, .01 and ±.03, and its stage-level aggregation) on these AUCs.
    It replaces X.
  - **Described:**
    - each representation's mean per-fold AUC, and whether every contrastive seed lies above (or below) every
      autoencoder seed;
    - the 3 mm contrastive codes at full width (20 units);
    - an RBF support-vector classifier (C and gamma by inner CV on AUC; one repeat) in place of the logistic;
    - a held-out test: the logistic fitted on the bank's training subjects, AUC on its validation and test subjects;
    - FreeSurfer's seven anchors (icv-adjusted as stage 105's, with icv) **paired with every code on the subjects
      that have all seven**: Δ(code − anchors) with intervals (two repeats);
    - each model's 1 mm − 2 mm and 2 mm − 3 mm differences (3 mm at full width), with paired intervals;
    - a label check: the manifest's group against DXSUM's diagnosis nearest the scan within 180 days (counts only).
- **Part V2, WMH** (stage 173's `wmh_ucd`, acquisition-adjusted as written). Five variants of its 2 mm comparison,
  each with paired intervals:
  - (a) **both views side by side for both models** (40 units against 40);
  - (b) a linear readout (ridge, penalty by leave-one-out) in place of the kernel;
  - (c) five fold repeats (`fold_list` seeds 141, 1, 2, 3, 4), predictions averaged;
  - (d) a held-out test: the readout and the acquisition adjustment fitted on the bank's training subjects, R² on
    its validation and test subjects;
  - (e) same-visit subjects only (T1 and FLAIR at most 30 days apart).
  - **Rule C: is stage 173's 2 mm WMH result confirmed?**
    - **Confirmed:** in (a) Δ ≥ .05 with its interval above 0, and in each of (b)–(e) Δ > 0 with its interval above
      0 in both views.
    - **Not confirmed:** (a)'s interval includes 0 or lies below it. The both-scan autoencoder then reads WMH as
      well, and the result was stage 154's confound.
    - **Partly:** otherwise.
  - Described:
    - the same five variants at 1 mm (provisional, two contrastive seeds);
    - FreeSurfer's whole table (stage 138's measures, standardized) as a reference, paired on its subjects.
- **Part V3, the lesion lead** (described; its confirmation waits for seed 42). FreeSurfer's T1 hypointensity
  (ST128SV), whole and own part (stage 139's construction, training against held-out subjects, as stage 157's C3).
  - At 1 mm and 2 mm, for every contrastive seed and **all three 20-unit autoencoder seeds**.
  - Per view and with both views side by side, for both models.
- **Expectation** (low confidence; these results are already known in part):
  - X′: mixed. The 3 mm autoencoder lead and the 1 mm contrastive leads shrink or vanish.
  - C: partly. The both-scan autoencoder narrows the WMH gap but does not close it, because the FLAIR autoencoder
    alone already trails.
  - V3: the autoencoder seeds agree with seed 42 (own part about .02).
- **Run.** One Run:ai CPU job. Only aggregates come back (`score.json` and the log), each checked for anything shaped
  like a subject ID.
- **Built, and submitted 10 Dec 19:36 as `burden-s177`** (Run:ai CPU), after the user said "Yes, build and run".
  Files in `causal/stage177/`:
  - `verify.py` (db99aab7219e). It imports stage 174's `diagnosis.py` (f8d68219d7dd) and stage 173's `new_labels.py`
    (44c450facc6a), pinned unchanged, with their modules.
  - `test_verify.py` (b52630cc0a02): 4 tests pass.
    - Within-fold ranks lie in (0, 1] and track separability; noise gives .5.
    - On a constructed two-fold case where one fold's scores are shifted and stretched, pooled raw scores lose more
      than .1 of AUC and the within-fold ranks recover the per-fold AUC.
    - Rule C's logic.
    - The both-views representation.
  - **A smoke run on stand-ins** with the readers mocked (`scratchpad/smoke177.py`) ran V1, V2 and the rules end to
    end, with no errors.
  - `job_s177.sh` (8ccaf573f547); `submit_s177.sh` (2876dac20a1e), whose checks all passed; `wait_s177.sh`
    (67702648cefe, log `causal/stage177/wait.log`).
- **Crashed 10 Dec 20:24, part way (read 20:43–20:48).** The job ran from 20:15. The label check and V3 were
  written; then V2 failed at its FreeSurfer reference (`verify.py` line 298: `SM.raw_measures` returns a dict per
  subject, not a vector). V1 never ran. No rule is read. The aggregates came back in `score.json` (label check and
  V3 only) and `logs/score.log`.
  - **Label check:** the manifest's group agrees with DXSUM's diagnosis nearest the scan for 1,330 of 1,393 subjects
    with a DXSUM row within 180 days (CN 735/760, MCI 462/500, AD 133/133); 19 have none.
  - **V2 (a) logged before the crash:** 2 mm Δ −.058 [−.096, −.015]; 1 mm +.054 [+.011, +.097]. **Not usable (next
    item).**
  - **V3 shows a measurement defect.** For every contrastive code, both views side by side read ST128SV *worse*
    than either view alone: whole 2 mm s42 .33/.31 → .04; s1 .26/.30 → .12; s2 .27/.26 → .17; 1 mm s1 .49/.47 →
    .29; s2 .33/.39 → −.25. Own part: every contrastive "both" is ≤ 0. For the autoencoders, "both" is at or
    above the single views in 5 of 6. A representation that contains a single view cannot hold less about a
    target, so the readout is failing.
- **The defect (found 20:45, before anything was rerun).** Stage 105's kernel readout (`panel_check.LooKernel`) starts with **unpenalized** least squares
  on the standardized code. The contrastive views are trained to agree, so side by side they give 20 near-duplicate
  column pairs, and least squares weights their small T1 − FLAIR differences heavily. Those differences are smaller on
  the bank's training subjects, which the code was trained on, than on new subjects, so held-out predictions break.
  - **Stand-in check** (`scratchpad/dup_readout.py`, no ADNI data; 700 training / 280 new subjects, 20 units,
    nonlinear target): one view .34 → side by side −.44 when the views are 0.05 apart on training subjects and 0.30
    on new ones; .43 → .43 when equally close everywhere; .23 → .25 when far apart (autoencoder-like). The real pattern is reproduced.
  - **With the least-squares stage replaced by ridge** (penalty by leave-one-out; the kernel stage unchanged): single
    views are unchanged (.341 vs .341; .433 vs .434), and side by side gives .37, .43 and .30, never below one view.
    Keeping the code's top 20 components (fitted on training subjects) also works (.39, .43, .30).
  - **Results that used the same construction, flagged as suspect, not withdrawn.** They read a code with both
    views side by side through `adni_anchors.predict` and fit on training subjects:
    - stage 154's V, the autoencoder given both scans: .062 at 64³ against stage 141's .140. There both-view
      contrastive partners are read the same way, which would understate them and shrink the gap;
    - stage 157's described both-scan gap (2 mm +.045, 1 mm −.053);
    - this stage's V2 (a) and V3 "|both".
    Per-view readings (stages 141, 144, 157's T1/K1/G1, 173's per-view WMH) do not concatenate and are unaffected.
    Stage 174 and V1 use L2 logistic regression with the penalty chosen by inner CV, so they are not exposed to the
    unpenalized step.
  - **Not done:** the rerun needs a Run:ai submission and the user's choice.
- **Amendment A1 (rules written 10 Dec about 20:49; nothing has been rerun).** The user chose "Fix and rerun, + recheck 154".
  - **Readout K′:** stage 105's kernel with its unpenalized least-squares stage replaced by ridge (RidgeCV,
    `RIDGE_ALPHAS`, leave-one-out). The kernel stage is unchanged. Every V2 and V3 reading uses K′ for both models,
    single view and side by side alike. The old kernel is kept as a described column.
  - **Sanity check S:** for each code, the side-by-side K′ R² must be ≥ its best single view − .02.
    - Any failure is listed.
    - If any code at a resolution fails S, rule C at that resolution is "not read".
  - **Rule C** is unchanged, on K′.
  - **Crash fix:** V2's FreeSurfer reference builds each subject's vector from `raw[s]` by `cols`.
  - **V4, a recheck of stages 154 and 157 (described).**
    - First a replica with the old readout. It must reproduce stage 154's V (64³ .062, 16³ .005) and stage 157's
      both-scan gap (2 mm +.045, 1 mm −.053) within .005, or V4 is not read.
    - Then the same with K′ (A.predict swapped in-process).
    - If V under K′ rises above .062 with an interval excluding .062, stage 154's "the one-scan confound explains much of the gap" is withdrawn.
  - V1 runs as written (logistic, not exposed).
- **A1 built, and submitted 11 Dec 08:02 as `burden-s177a1`** (Run:ai CPU), under the user's "Fix and rerun, + recheck
  154". Outputs go to `adni/stage177/a1/` (PC: `causal/stage177/a1/`). The crashed run's aggregates are kept as
  `score_crash_20261210.json` and `logs/score_crash_20261210.log`.
  - `verify.py` (2a21e3adeca0):
    - `predict_prime`: K′, with the old kernel computed from the same eigendecompositions as `kernel_old`;
    - `readout`, which swaps `adni_anchors.predict` while V2 and V3 run (all modules share one module object);
    - `cross_read_all`; check S (`check_s`; rule C returns "not read" on any failure);
    - `freesurfer_vectors`, the crash fix: icv and the columns finite for at least 90% of subjects, then complete
      subjects;
    - V4: `both_views.part_a` and `both_scans157`, each with the old readout and then with K′;
    - `rules_v4`, whose replica gate compares against stage 154's `score.json` and stage 157's
      `out/step4/described.json`.
  - `test_verify.py` (fba6022ffc87): 8 tests pass. They include K′ on near-duplicate stand-in views (the old kernel
    drops more than .2 side by side; K′ passes S; K′ moves a single view by at most .03; `kernel_old` equals
    `adni_anchors.predict`), the readout swap, check S with rule C, and the FreeSurfer vectors.
  - **A smoke run on stand-ins** (`scratchpad/smoke177.py`, now with the FreeSurfer table in its real structure) ran
    V1, V2 under K′, V4 and the rules end to end. The replica "fails" there only because the stand-ins are compared
    with the real stage 154 and 157 numbers.
  - `job_s177a1.sh` (fd880cb4cef4); `submit_s177a1.sh` (8e8501a3d9ad), whose checks all passed (including that
    the cluster's `stage90/panel_check.py` has the LooKernel attributes K′ uses); `wait_s177a1.sh` (87eba4c5d999, log
    `causal/stage177/wait_a1.log`).
- **A1 read 11 Dec 08:36** (`a1/rules.txt`, `a1/rules.json`; the job ran 08:02–08:34).
  - **V4, replicas exact** (largest gap .0000). With K′:
    - stage 154: G with both scans 64³ .069 [.053, .085] (was .062), 16³ .014 [.001, .026] (was .005). The rule
      reads **"stage 154's V reading stands"**.
    - stage 157: 2 mm .070 [.061, .080] (was .045); **1 mm −.001 [−.013, +.012] (was −.053)**. The 1 mm negative
      gap was the readout defect.
    - Same-view G is unchanged under K′ (.140/.103; .136/.122): K′ leaves single views alone.
  - **Check S: K′ fixes the cross-fitted design but not training → new subjects.**
    - V2 (cross-fitted over all subjects): every code passes at both resolutions.
    - V3 (fitted on training subjects, read on new ones) fails for four of five contrastive codes (whole: 2 mm s42
      .33 → .18, s1; 1 mm s1, s2 .39 → .00) and one autoencoder (own: ae96u20_s2).
    - So V4's side-by-side contrastive partners (also fitted on training subjects, read on new ones) may still be
      understated. **V4's G with both scans is a lower bound.** Stage 154's V stands as a lower bound: the gap with
      both scans is at least .069 at 64³.
    - The likely cause is the kernel stage itself. New subjects' T1 − FLAIR differences make them look farther
      from every training subject, so the kernel shrinks their predictions toward the mean. Not tested.
  - **V2: rule C not confirmed.** Check S passes for every code.
    - 2 mm, both views: contrastive .223, autoencoder .277, Δ **−.054 [−.090, −.014]**; the old kernel gives −.058.
      The autoencoder given both scans reads WMH *better*.
    - Per view, every variant has the contrastive code ahead: linear +.056/+.037; fold repeats +.062/+.045;
      held-out +.055/+.058; same visit +.064/+.058 (T1/FLAIR), all intervals above 0. That is stage 173's
      per-view result, reproduced.
    - The autoencoder's two views complement each other (single .14–.18, both .27–.29); the contrastive code's
      repeat each other (single .19–.26, both .22–.25). **Stage 173's 2 mm WMH result was stage 154's one-scan
      confound.**
    - 1 mm (described, provisional, two contrastive seeds): both views .346 vs .285, Δ **+.061 [+.019, +.102]**.
      Every variant is positive, with per-view Δ +.16 to +.20, and it reads "confirmed" by C's formula. At 1 mm
      the contrastive code keeps more WMH than an autoencoder given both scans.
    - FreeSurfer's whole-table reference: **not read, a bug in this stage.** `raw_measures` returns its columns as
      (code, family) pairs and `freesurfer_vectors` looked them up as codes, so only icv was kept ("1 columns", R²
      −.001). The test used plain codes. Described only; no rule uses it.
  - **V1: rule X′ reads "the contrastive code classifies better"**, from one cell. X′ replaces stage 174's X.
    - CN/AD at 1 mm: .852 vs .812, +.040 [+.009, +.073]; seeds apart. It **does not survive**: SVM +.028
      [−.006, +.058], held-out +.005 [−.061, +.071].
    - Every other cell is level or unresolved:
      - CN/AD 3 mm +.002 (stage 174's −.049 autoencoder lead was the pooled-AUC flaw), 2 mm +.008;
      - CN/MCI −.001, +.003, 1 mm +.022 [+.002, +.044] unresolved;
      - MCI/AD −.001, −.008, +.023.
    - Described: the SVM at CN/AD 3 mm favours the autoencoder, −.068 [−.115, −.021]; MCI/AD 1 mm SVM +.058
      [+.009, +.107].
    - **Reading: on diagnosis the objectives are level.** The one rule cell depends on the classifier and the
      split.
    - FreeSurfer's seven anchors, paired:
      - CN/AD AUC .925; every code is below by .06–.13, intervals below 0;
      - MCI/AD .817; every code is below by .10–.17;
      - CN/MCI .664; the codes at 2 mm and 1 mm are level with the anchors (intervals include 0), at 3 mm −.03.
      The earlier "FreeSurfer beats every code" holds paired for CN/AD and MCI/AD, not for CN/MCI.
    - Resolution, CN/AD: contrastive 1 mm − 2 mm +.022 [+.001, +.045]; autoencoder 1 mm − 2 mm −.011 [−.022, −.001];
      autoencoder 2 mm − 3 mm +.022 [+.008, +.037]. The other tasks are within ±.02. Small effects.
  - **Label check:** the manifest's group agrees with DXSUM at the scan for 1,330 of 1,393 (95.5%). 20 CN were
    MCI at the scan and 18 MCI were demented; 5 CN were demented.
  - **V3 per view under K′** (described): ST128SV own part. Contrastive 2 mm .05–.14, 1 mm .11–.29; the autoencoders, all
    three seeds at both resolutions, −.02 to .03. Stage 157's lead holds per view across every autoencoder seed. The
    side-by-side readings fail S and are not read.
- **Expectation against result.**
  - X′ as expected: the 3 mm lead vanished and the 1 mm lead shrank.
  - C was worse than expected: not "partly" but "not confirmed".
  - V3 as expected.
