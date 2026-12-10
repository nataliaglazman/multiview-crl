# Stage 159: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11004–11360 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 159: at 2 mm, does each code carry marker information beyond FreeSurfer's whole table, and in which regions? (no training; rules written 8 Dec about 14:30, before any of its code and before any result; the user said "essentially what i also want to see is whether the contrastive model is able to retain features that are more response to different blood biomarkers/other tabular features in a causal way, and to be able to connect different regions of the image to these tabular features", then "i suspect that at high resolution we will be able to find features that are not just volumes from freesurfer", then "Yes, draft rules")

- **Why.** On ADNI, every analysis so far reads the markers against anatomy that FreeSurfer also measures, or
  against the whole code.
  - No plasma marker is adjacent to the image block in any graph (stages 115b–129).
  - The codes relate to p-tau217 and NfL beyond age and sex, but NfL and MMSE together explain p-tau217's link, and
    the autoencoder matches the contrastive code on every marker result (stage 124).
  - The contrastive-only content (stage 143, 3 mm) is diffuse, read by the whole FreeSurfer table at only .14–.18,
    and maps to deep white matter above the corpus callosum. Under a strong base its fluid and PET marker links do
    not survive (stage 148).
  - Regions on ADNI (stage 156) separate almost nothing, because atrophy moves every FreeSurfer group together.
  - The user's hypothesis: at high resolution the codes hold marker-relevant features that are not volumes
    (signal, texture, contrast). If so, FreeSurfer is the wrong ceiling, and it should be removed instead. Removing
    the whole table also removes the shared atrophy that tied stage 156's regions.
  - "Causal" here means what one visit per subject allows: dependence that remains after the confounders (age, sex,
    APOE4, acquisition) and everything FreeSurfer measures are removed. Direction is not identified.
- **Resolution and data.** 2 mm only (the user's default from 8 Dec): `adni/bank_n4_96`. Inputs are on the cluster:
  stage 131's exports, stage 157's 2 mm autoencoders, stage 156's floors and cached crop features, stage 138's
  `freesurfer.csv`, and the stage 112b, 115 and 146 tables. Per-subject data stays there.
  - **Subjects:** stage 156's same-visit subjects with both views and a UCSFFSX7 row (1,375). Kept: those with
    every column of the base below finite. The count is reported.
  - Readings are cross-fitted over stage 141's five folds on all kept subjects. Image components are fitted on the
    bank's training split, as stage 156.
- **The base, F (what is removed).**
  - Every numeric measure column of stage 138's `freesurfer.csv`: volumes (CV, SV), thickness (TA) and area (SA).
    QC, status and ID columns are left out. Kept: the columns finite in at least 95% of the 1,375 subjects.
  - Volumes are log-transformed and WM hypointensities log(1 + x), as stage 156. Every column is standardized.
  - Plus age, sex and APOE4 count (stage 112b's tables), and stage 148's acquisition one-hots (site, T1 and FLAIR
    protocol families, ADNI4 protocol, phase, field strength).
  - The column count is reported.
- **Content beyond FreeSurfer (per arm and view).** Y's columns minus their cross-fitted kernel-ridge prediction
  from F (stage 105's readout and grid). The acquisition one-hots enter the kernel as columns, and Y is also
  residualized on them linearly first. The two views' residuals are put side by side and reduced to their top
  **K = 5** principal directions, L (stage 147's construction, with F in place of the autoencoders).
- **Arms (Y):**
  - **C20:** stage 131's 2 mm 20-unit contrastive codes, seeds 42, 1 and 2.
  - **AE20:** stage 157's 2 mm 20-unit autoencoders (`ae96_u20_s{42,1,2}`, `trained.npz`), the seeds that meet
    stage 157's precondition C. If fewer than 2 do, rule V is described only and stage 144's 14-unit AE96 is added
    as described.
  - **FLOOR:** stage 156's untrained 2 mm contrastive exports (seeds 42, 1, 2). If none exist, the untrained AE20
    exports stand in, and this is said.
  - **IMG (the positive control):** the image itself, as the top 64 principal components of each view's 2 mm
    brain voxels (training split; both views, 128 columns).
  - Described: stage 150's 2 mm codes at 32 and 64 units; stage 144's 14-unit AE96.
- **Targets: ten markers.**
  - Plasma p-tau217, Aβ42/40, NfL and GFAP (stage 115's UPenn table).
  - CSF Aβ42, t-tau, p-tau and p-tau/Aβ42 (stage 146's tables).
  - Tau PET entorhinal and meta-temporal (stage 146's tables).
  - Each is built by stage 147's pinned code, unchanged, and read on every kept subject that has it (visit rules as
    stage 147). Its count is reported.
  - Described, as context: MMSE, ADAS13, CDR-SB and diagnosis.
- **The test, per arm, seed and target** (stage 147's pinned `leftover_tests.py`):
  - Partial R² of L given the **strong base:** F's top 10 principal components, the acquisition one-hots, age, sex,
    APOE4, and the target's cross-fitted kernel prediction from F in full (stage 148's strong base, with F in place
    of the other codes). Plus an intercept.
  - p from 2,000 Freedman–Lane permutations of L's rows.
  - Benjamini–Hochberg at q = .05 across the ten markers, within each arm and seed.
- **Power (the spike-in),** stage 147's design per arm, seed and target: 100 draws with 500 permutations at true
  partial R² .01, .02, .03 and .05. The minimum detectable effect (MDE) is the smallest level detected in at least 80%
  of draws.
- **Leak check** (stage 148's): how much of each arm's L the base F predicts (cross-fitted kernel, pooled R² over the
  five directions). Clean under .03; leaking over .10. A strong base shrinks a leak but cannot erase it (stage
  148's tests), so every association here is an upper bound on information beyond FreeSurfer. All arms share that
  limit.
- **A marker is carried by an arm** if it is associated (q < .05) in at least 2 of the arm's seeds. IMG has one
  seed: there, associated means carried.
  - A marker carried by FLOOR is marked wherever it is quoted: the untrained network's features hold it, so
    training did not make it.
- **Rule P (the positive control): does the 2 mm image carry marker information beyond FreeSurfer?**
  - **It does** if IMG carries at least one marker.
  - **None, to within the measured power** if it carries none and IMG's median MDE over the ten markers is at most
    .03.
  - Otherwise **none found, underpowered**, listing the markers whose MDE exceeds .05.
- **Rule H (the hypothesis): does the contrastive code carry marker information beyond FreeSurfer?**
  - **It does** if C20 carries at least one marker that FLOOR does not carry.
  - **It does not** if C20 carries none and C20's median MDE is at most .03.
  - Otherwise **unresolved**.
  - If P is not "it does", H is quoted with P beside it: no code can carry what the image does not show.
- **Rule V: is it the contrastive objective, or any trained code?** C20 against AE20 (stage 148's W, with markers
  for labels). n is the number of markers an arm carries; m is the arm's mean partial R² over the ten markers,
  averaged over its seeds.
  - **Contrastive-specific** if n_C ≥ max(2, 2 n_A) and m_C ≥ 2 m_A.
  - **Not specific** if n_A ≥ .75 n_C and m_A ≥ .75 m_C, with n_C ≥ 1.
  - **Neither** if neither arm carries a marker.
  - Otherwise **partly**.
- **Part B: where (regions).** It runs for every marker carried by IMG or by C20 (after P, H and V are written).
  - **Crops:** stage 156's ANAT set (MT, V, PV, LT, CX, DG, CB) and its cached features: 64 principal components per
    crop and view (`adni/stage156/work/inputs.npz`, read only, checksum recorded). GEO8 is described.
  - Per crop: its content beyond F (as above, from its 128 columns), and L_r, its top 5 directions.
  - **Marginal:** the partial R² of L_r given the strong base.
  - **Own:** the partial R² of L_r given the strong base plus every other crop's L. This is the crop's information
    on the marker that no other region holds.
  - Both are tested by stage 147's permutations, with BH across crops × carried markers, at q = .05.
  - **Rule G, per marker:**
    - **Regional** if at least one crop is associated on its own part. Those crops are the marker's regions.
    - **Diffuse** if crops are associated marginally but none on its own part.
    - **Absent** if no crop is associated marginally.
  - **Described: does the code hold the region's marker part?** For each regional (marker, crop) pair:
    - the crop's marker direction: L_r's cross-fitted linear prediction of the marker;
    - how much of that direction each arm's L predicts (cross-fitted kernel R²), for C20 (each seed), AE20 and FLOOR.
    - This links a region of the image to a marker through the code. It is described, not ruled.
- **Synthetic control (on the PC, before anything is submitted). The answer is known.**
  - Stage 149's M10 codes (seeds 66–75) and stage 137's four crops, on the bank's test subjects.
  - F stands in as the factors brain, ventricle, thickness, lr and sulcal, standardized (the "volumes"). Burden and
    temporal are left out of F (the "not volumes").
  - Three markers, each with standard normal noise and a fixed seed (159):
    - m_burden = .35 · burden + noise: hidden from F;
    - m_brain = .35 · brain + noise: inside F;
    - m_null = noise.
  - IMG is each view's top 64 principal components of the whole volume (stage 137's `crop_features`, with every
    voxel as the mask).
  - **The control passes** only if all of these hold:
    - m_burden is associated in at least 8 of 10 M10 codes and in IMG;
    - m_brain in at most 1 of 10 and not in IMG;
    - m_null in at most 1 of 10;
    - part B calls m_burden regional with L among its regions.
  - If it fails, nothing is submitted, and the stage reports what failed.
- **Replicas** (otherwise part A is not read):
  - stage 147's target-building code, pinned, reproduces stage 147's subject count for every one of the ten markers
    on stage 147's subjects, exactly;
  - stage 156's cached inputs match its recorded checksum and subject count (1,019 complete on its 37 columns).
- **Described:**
  - every arm × seed × target cell (partial R², p, q, MDE), and each arm's leak;
  - the share of each code's variance beyond F, per view;
  - K = 3 and K = 10;
  - a weak base (F's top 10 components and acquisition, with no kernel prediction);
  - stage 156's 37 columns in place of the whole table;
  - the context targets (MMSE, ADAS13, CDR-SB, diagnosis);
  - stage 150's 32- and 64-unit codes, stage 144's AE96, and GEO8 in part B.
- **Expectation** (written before any result; confidence low):
  - P: it does, for NfL and perhaps GFAP. White-matter signal on FLAIR is what FreeSurfer's hypointensity volume
    summarizes worst.
  - H: unresolved. C20 carries one marker or none; plasma has about 400–600 subjects here, so MDEs of .03–.05.
  - V: not specific or partly. Stages 124 and 148 found the autoencoder close behind on every marker.
  - G: NfL diffuse, or regional in PV. Tau PET, if carried, regional in MT. CSF, if carried, diffuse.
  - The synthetic control passes.
- **Run.** One CPU-only Run:ai job (`burden-s159`), submitted only with the user's OK. It runs after stage 157's
  2 mm autoencoders have trained (it checks their `training.json` and precondition C) and after the synthetic
  control passes. Only `score.json` and `rules.txt` (aggregates) come back. Code in `causal/stage159/`, with stage
  147's, 148's and 156's modules pinned sha-identical.
- **Amendments, 8 Dec about 14:45, while building, before any code ran on data or on the synthetic bank.**
  - **Subjects:** stage 156's cached subjects (1,019, complete on its 37 columns), because its crop features exist only
    for them; minus those lacking a kept whole-table column or the covariates. Age, sex and APOE4 come together from
    stage 117's covariate tables (1,129 of stage 147's 1,412 main subjects have them), so the count falls; it is
    reported. Row identity: the C20 codes loaded from the exports, in the rebuilt subject order, must equal stage 156's
    cached codes to 1e-6, or nothing is read.
  - **The readout for "predicted from F".** F has about 350 columns against about 600–800 fitting rows, so stage 105's
    readout (least squares, then a kernel on its residual) would overfit its linear step. Instead, within each of stage
    141's folds: ridge (RidgeCV over `name_content.ALPHAS`, a penalty per target) on all of F's measure columns, then
    stage 105's kernel readout (`panel_check.LooKernel`) on F's top 20 principal components plus age, sex and APOE4,
    fitted to the ridge's residual. The same readout gives the content, the strong base's target prediction and the
    leak check. On the synthetic control F is the five factors, and the components are those five.
  - **Acquisition:** the measure columns and every Y are residualized on the acquisition one-hots first (stage 154's
    `residualized`, as stage 156 did for its measures). The one-hots then enter the strong base linearly, not the
    kernel. "F's top 10 principal components" in the strong base are those of the residualized measure columns.
  - **Volumes:** CV, SV and SA columns are logged; TA (thickness) is left as measured; WM hypointensities (ST128SV)
    are log(1 + x). ICV (ST10CV) enters logged.
  - **IMG:** each view's 64 scores on the 2 mm bank's stored basis (`adni_anchors.image_scores`, fitted on the
    training split), which is stage 156's `image` uncut, in place of a new PCA.
  - **The ten markers' replica:** the marker counts on the 2 mm exports' subjects (1,552, stage 156's bank) must equal
    stage 147's `n` for each marker. Stage 147 read the 3 mm exports, also 1,552 subjects. If the two banks' subjects
    differ, the replica fails and part A is not read, as written.
- **Built 8 Dec about 15:10; the synthetic control FAILS, so nothing is submitted** (the rules' own line). Files in
  `causal/stage159/`:
  - `beyond_fs.py` (77c19019f29d): the readout from F, the content, stage 147's test and spike-in with a
    rank-trimmed residualizer (one-hots beside an intercept), the leak check, rules P, H, V and G, part B, the control,
    the ADNI score and the rules. Stage 156's modules and stage 147's `leftover_tests.py` are pinned sha-identical.
  - `test_beyond_fs.py` (f525580438ca): 14 tests pass (`test.txt`).
    - The readout removes a function of F and keeps the rest.
    - A marker on a hidden variable is found, and one linear in F or pure noise is not.
    - Part B places a hidden marker in its crop.
    - The verdicts on constructed cases, the whole table's columns, and the rules on stand-in reports.
  - **A limit found by the tests, before any data** (stage 148's): when the code and a marker share a curved function of
    F, the readout's misfit (about 16% of it at n = 500 with unit noise) leaks into both, and the strong base shrinks
    but does not erase it. Measured: under .4 of a hidden marker's partial R2 of the same size. Adding L's own
    prediction from F to the base did not help (tried on the toy). So every association remains an upper bound.
  - `job_s159.sh` (8b5708fedb8f), `submit_s159.sh` (3d64ca36924a; it refuses unless `control.json` passes),
    `wait_s159.sh` (9af657843164). The cluster has every input: stage 156's cache (1,019 subjects, `inputs.npz`) and
    floors (3 seeds); stage 157's three 2 mm 20-unit autoencoders, all stopped on patience.
- **The control (on the PC, 14:25–14:45; `control.json` 54649d5c7a15, `rules.txt`): FAILS.**
  - m_burden is associated in 2 of 10 M10 codes (need 8) and not in IMG. In 7 of 10 its q is .03–.08, partial R2
    .012–.015.
  - m_brain is in 0 of 10 and m_null in 0 of 10 (both checks pass): no false positives.
  - Part B: absent for all three markers.
  - **Why (diagnosed after the result; described):**
    - **The planted signal is too small.** F predicts .71 of burden (the bank's causal graph ties burden to brain and
      ventricle), so burden's own part is .29 of it. Even that own part, tested directly, gives m_burden a partial R2
      of only .024. The codes hold about .6 of it (linear R2 from L at K = 5: .59), so .013 is expected, at the edge of
      detection with n = 1,000 and BH over three markers.
    - **L (the top 5 directions by variance) loses focal signal, worst for the image.** The whole volume's top 5
      residual directions hold .01 of burden's own part (top 20: .04; top 40: .09).
    - Exploratory (`explore_ridge_probe.py`, not ruled): a targeted test (cross-fitted ridge from all the content,
      permutations) does no better. r is .03–.07 for M10 and .04 for the whole image, and .09 (p .047) for the four
      crops' components side by side.
  - **What it says for ADNI.** At the effect sizes the spike-in calls detectable (.01–.03), a null from this design
    would not show that the image or the code lacks the marker. The spike-in measures power only for signals inside
    L's span, and the control shows that span misses a focal, weakly held factor. Rule P's positive control (the
    whole image's components) is the weakest arm, not the strongest.
  - **Options for the user** (a rule change after a result, so theirs to decide):
    - (a) Plant the control's marker on burden's own part (what F does not predict), at a partial R2 like the
      spike-in's top level (.05). Then the control tests the pipeline, not the bank's causal ties.
    - (b) Replace the whole-image IMG by the crops' components side by side, so the positive control can see focal
      features.
    - (c) Keep K = 5 for comparability with stage 147, or read each marker from every content direction (a ridge
      score). The exploratory check found no gain from (c) on this bank.
- **Amendments (a) and (b), 8 Dec about 15:20: the user chose "Both (a) and (b)" after the control failed.** Written
  before the control is rerun and before anything runs on ADNI. K = 5 stays, as stage 147.
  - **(a) The control's marker.** m_burden = c · burden's own part + unit noise, where the own part is burden minus its
    cross-fitted prediction from F (the same readout), standardized, and c = √(.05/.95), so its true partial R2 given F
    is about .05 (the spike-in's top level). m_brain and m_null are unchanged, with the same seed. The pass criteria
    are unchanged.
  - **(b) IMG is the crops' components side by side.**
    - On ADNI: stage 156's seven ANAT crops, 64 components each per view (448 per view, from the cache).
    - On the synthetic control: stage 137's four crops (256 per view).
    - The whole image's components (stage 156's `image`, and the synthetic whole volume) stay as a described arm,
      IMGWHOLE, in no verdict.
  - Everything else is unchanged.
- **The control rerun with (a) and (b) (15:01–15:15; `control.json`, `rules.txt`; the first run kept as
  `control_v1.*`): still FAILS, now only on the image.**
  - The codes pass: m_burden in 9 of 10 M10 codes (partial R2 .014–.024), m_brain 0 of 10, m_null 0 of 10.
  - IMG (the four crops side by side) does not find m_burden (q .38); the whole image does not either (.60). Part B:
    absent (the L crop's q .31).
  - **Why (diagnosed after the result; exploratory, not ruled).** The L crop holds burden's own part, but spread
    over many directions: cross-fitted linear R2 .26 from its top 5 residual directions by variance, .43 at 20, .58
    at all 128. V, T and C hold none of it.
  - **Exploratory fix** (`explore_cca.py`): take each crop's 5 directions from what its two views share, a
    regularized CCA between the T1 and FLAIR content beyond F (ridge .1 of the mean variance), with no label. Then:
    - the L crop holds .53 of burden's own part, and m_burden is detected (p .004; ridge .5: .47, p .006);
    - V, T and C stay at about 0 (p .26–.60).
    The lesion is in both scans; most of the crop's top-variance directions are not.
  - **Proposed (c'), for the user to decide.** Image arms only (the codes keep stage 147's K = 5 by variance, which
    passes):
    - each crop's L_r = its top 5 cross-view canonical directions of the content beyond F (regularized CCA, .1);
    - rule P reads part B's marginal tests: the image carries a marker if any ANAT crop is associated with it, with
      BH across crops × the ten markers. So part B runs for all ten markers. On the control, BH runs across four
      crops × three markers.
    - The control is then rerun, unchanged otherwise, before any ADNI job.
- **Amendment (c'), 8 Dec about 15:20: the user said "Yes, adopt (c') and rerun the control".** Written before the
  control is rerun and before anything runs on ADNI.
  - **Crop directions.** In part B (ANAT and GEO8, ADNI and the control), each crop's L_r is the top 5 cross-view
    canonical directions of its content beyond F. Per view, the content is the crop's components standardized minus
    their prediction from F, as before. Then a regularized CCA between the T1 and FLAIR content: each view's covariance
    plus .1 × its mean variance on the diagonal, fitted on all subjects, with no label. The score is the mean of the
    two views' canonical variates.
  - **Rule P reads part B.** The image carries a marker if at least one ANAT crop is associated with it marginally,
    with BH across the crops × the ten markers.
    - "None, to within the measured power" uses the median MDE of those marginal cells. Stage 147's spike-in runs
      per crop and marker on the ADNI ANAT cells only.
    - Part B now runs for all ten markers. Rule G is unchanged, read on the same cells.
  - **The IMG arm (crops side by side) is dropped.** The whole image stays described (IMGWHOLE).
  - **The codes are unchanged:** stage 147's top 5 by variance (C20, AE20, FLOOR; rules H and V).
  - **The control's checks, read the same way.**
    - "m_burden … and in IMG" means m_burden is associated marginally in at least one crop.
    - "m_brain … not in IMG" means m_brain in no crop marginally.
    - The part B check is unchanged.
- **The control rerun with (c') (15:20–15:40, the PC at load about 18; `control.json` b33a8ab8ed3a, `rules.txt`;
  earlier runs `control_v1.*`, `control_v2.*`): FAILS on one check of four, narrowly.**
  - **Code.** `beyond_fs.py` 6050f1a54740, `test_beyond_fs.py` 0fbd0b490936: 15 tests pass, including a new one that
    the cross-view directions pick a small shared signal over a larger private one.
  - **Passing checks:**
    - m_burden in 9 of 10 M10 codes, and in the image (the L crop, marginal partial R2 .018, p .002, q .024);
    - m_brain in 0 of 10 and in no crop;
    - m_null in 0 of 10 and in no crop.
  - **Failing check: part B calls m_burden "diffuse", not regional.**
    - The L crop's own test (given the other three crops' 15 directions): partial R2 .017, p .0045. BH across 4 crops
      × 3 markers gives q .054, against the .05 line.
    - V, T and C: p .23–.55 on both tests.
    - So the region is right, and the miss is the correction's cost across 12 own tests, 11 of them null.
  - **Nothing is submitted.** Options for the user:
    - (d) Test the own part only where the marginal test passed (hierarchical: rule G's question is which of the crops
      that carry a marker carry it alone), BH across those cells. On this control that is 1 cell, so q = p = .0045:
      regional, in L.
    - (e) Keep G as written, and make it described on ADNI, with rules P, H and V ruled (their checks pass).
- **Amendment (d), 8 Dec about 15:45: the user chose "(d) hierarchical".** Written before the control is rerun and
  before anything runs on ADNI.
  - In part B (ADNI ANAT, GEO8 and the control), the own test, given every other crop, runs only on the (marker, crop)
    cells whose marginal test is associated (q < .05, BH across crops × markers as before).
  - BH for the own tests runs across those cells only.
  - Rule G is unchanged otherwise: regional if at least one crop is associated on its own part; diffuse if crops
    are associated marginally but none on its own; absent if none marginally.
  - The control's checks are unchanged.
- **The control rerun with (d) (15:26–15:34; `control.json` 227e0a00f759, `rules.txt`; earlier runs `control_v1.*` to
  `control_v3.*`): PASSES, 4 of 4.**
  - **Code.** `beyond_fs.py` 966e0b62eda5, `test_beyond_fs.py` 688724c2cd13: 15 tests pass, including that the own test
    runs only on cells associated marginally.
  - **The checks:**
    - m_burden in 9 of 10 M10 codes and in the image (the L crop, marginal q .042);
    - m_brain in 0 of 10 and in no crop;
    - m_null in 0 of 10 and in no crop;
    - part B: m_burden regional in L (own q .004), the others absent.
  - The L crop's marginal q moved from .024 to .042 because the permutation stream changed (the own tests no longer
    draw between the marginal ones).
  - **The user asked whether the synthetic factors should be less causally tied, to match ADNI** (answered in the
    session, nothing changed):
    - ADNI's FreeSurfer groups are more tied than the bank's factors, not less: their own parts after the other
      groups are under .10 (stage 156), against burden's .29 here.
    - Since amendment (a), the planted marker's size no longer depends on that coupling.
    - Rebuilding the bank would mean retraining every code on it.
    - What does differ from ADNI is the number of subjects with each marker (about 290–630 against 1,000).
- **Submitted 8 Dec 15:38 as `burden-s159` after the user said "Yes, submit"; stopped by this session at about 15:48,
  before any test ran.**
  - The job's first line: 826 subjects kept (bank 1,552; stage 156's 1,019 rebuilt exactly, rows identical to its
    cache); marker counts equal to stage 147's. But **F kept 1 column of 255** (ICV, which is added separately).
  - The cause: the 95% line was read on the 1,375 same-visit subjects. UCSF's QC blanks whole families for about a
    quarter of them, so no measure column reached it. F would have been ICV, age, sex and APOE4: "beyond head size",
    not "beyond FreeSurfer".
  - The job (Run:ai `delete`) and `wait_s159.sh` were stopped. Only those counts were seen; no association was
    computed.
- **Amendment, 8 Dec about 15:50, before any test result (the user had approved submitting the rules as written).**
  - The 95% line is read on stage 156's 1,019 subjects (who passed the QC its 37 columns need), and subjects are kept
    when every kept column is finite.
  - New guard: F must keep at least 128 of the 255 columns, or nothing is read.
  - Code: `beyond_fs.py` 2d434f7d0ff5, `test_beyond_fs.py` f592185a5e80 (15 tests pass, one new case). The control is
    unaffected (it does not use the table).
  - Resubmitting needs the user's OK. The first run's `adni/stage159/` and `stage159/` on the cluster (code, the log,
    no `score.json`) must be removed first, because `submit_s159.sh` refuses when they exist.
- **Resubmitted 8 Dec about 15:43 as `burden-s159`, after the user said "Yes, resubmit".**
  - The first run's job log and score log were kept on the cluster as `adni/logs/stage159_run1.log` and
    `stage159_run1_score.log`. Its `adni/stage159/` and `stage159/` (code copies, caches, the score log; no
    `score.json`) were removed.
  - Every copied file checksum-matched.
  - **First line:** 792 subjects kept (stage 156's 1,019 rebuilt exactly; 573 in the training split). F keeps 253 of
    the 255 measure columns, plus ICV (the guard passes). Marker counts equal stage 147's.
  - `wait_s159.sh` is watching (`causal/stage159/wait.log`; the first run's is `wait_run1.log`).
- **Read 8 Dec about 18:25** (the job ran 15:43–15:52; `score.json` 69df9d993bfe, `rules.txt` fafcba9c9736). Replicas and
  the column guard pass. 792 subjects; with each marker: plasma 389, CSF 267–272, tau PET 472.
  - **P: none found, underpowered.** No ANAT crop is associated with any marker (every marginal q ≥ .14). The
    median MDE is .05; it is over .05 for CSF Aβ42, t-tau and p-tau/Aβ42.
  - **H: unresolved.** C20 carries no marker: every cell has q ≥ .75 in all three seeds. The median MDE is .05, not
    the .03 that "it does not" needs.
  - **V: partly, the autoencoder ahead.** AE20 carries NfL in 3 of 3 seeds (partial R2 .057–.058, q .02–.03), and
    stage 144's 14-unit AE96 also has it (.057). C20 carries nothing (n 0 against 1; mean partial R2 .017 against
    .024). FLOOR s2 alone has CSF p-tau and p-tau/Aβ42 (q .04), so they are not carried.
  - **G: absent for all ten markers** (no crop marginally associated, so no own test). GEO8 (described): absent for
    all.
  - **Leak:** negative in every arm (-.10 to -.20), so F predicts none of any arm's L.
  - **Described.**
    - AE20's NfL holds with the weak base (.060–.062, q ≤ .015), but not at K = 10 (.06–.07, q .10–.17).
    - The whole image (IMGWHOLE) carries nothing.
    - Cognition beyond F: C20 relates to ADAS13, CDR-SB and MMSE in 2 of 3 seeds (partial R2 .017–.027, q
      .006–.057), and AE20 to ADAS13 and CDR-SB in 3 of 3 (.020–.027). But FLOOR s2 also reaches MMSE (.022, q
      .048), so these are small and not clearly learned.
    - Contrastive 32 and 64 units: nothing.
  - **Against the expectation.**
    - P "it does, for NfL": wrong (nothing in any crop).
    - H unresolved: right.
    - V not specific or partly: partly, but the other way round (only the autoencoder has NfL).
    - G NfL diffuse or in PV: wrong (absent).
  - **Reading.**
    - At 2 mm, beyond everything FreeSurfer measures, age, sex, APOE4 and acquisition, the contrastive code shows no
      marker information that this test could detect.
    - The detection limit is about 5% of a marker's remaining variance, because only 270–470 subjects have each
      marker here. So the user's hypothesis is neither supported nor ruled out below that size.
    - The one detectable signal is the autoencoder's NfL (about 6%). It appears in no crop and not in the whole
      image's components. So it may be global intensity or acquisition left over from the linear residualization
      (stage 148 found the autoencoder's content carries scanner variance), not a localized feature. Untested.

