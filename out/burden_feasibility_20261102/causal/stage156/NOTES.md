# Stage 156: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 10347–10627 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 156: on ADNI at 2 mm, which groups of FreeSurfer measures do brain regions separate, can the read map find them from the measures themselves, and do the contrastive and autoencoder codes carry them? (no training; rules written 8 Dec about 09:45, before any of its code and before any result; the user asked "can you create a plan for the region-based idea for ADNI", then said "sure let's do that" to writing it as rules, and asked "also maybe we could use more region-agnostic crops/more general ones?", which became the second crop set)

- **Why.** Stages 145–155 asked whether regions split a content code into sub-blocks. On synthetic data:
  - hand-drawn crops separate 5 pieces;
  - stage 149's read map recovers 4 of them from the true factors (its ceiling);
  - the method's 10-unit codes carry 2 of the 4 in at least 8 of 10 codes (thickness + lr + sulcal 10, temporal 9),
    while the 10-unit autoencoders carry temporal and burden in none.
  - Geometric parcels separate as many pieces (stage 151), but the map fails its ceiling on them. Its "common to
    every crop in the signature" step breaks when a piece shows in many parcels.

  ADNI has no true factors. This stage substitutes FreeSurfer's measures for them, fixes the crops before reading
  anything, and keeps stage 149's map unchanged. Under partial observability (Yao et al. 2024), a region seen in both
  views identifies the block of what it shows. So a piece the map recovers from the codes is a sub-block named by
  anatomy, and the contrast with the autoencoder is the synthetic result's ADNI counterpart.
- **Resolution and data.**
  - 2 mm only (the user's default from 8 Dec): `adni/bank_n4_96`, stage 131's 2 mm codes and stage 144's 2 mm
    autoencoder.
  - Subjects: stage 144's same-visit subjects with both views and a UCSFFSX7 row. The count is reported.
  - As stages 141–154, readings are cross-fitted over 5 folds on all of them. Crop components are fitted on the
    bank's training split.
- **Crop set ANAT (primary): seven anatomical crops**, from the PC's per-subject Neuromorphometrics labels
  (`/data/natalia/ADNI_synthseg_segs_mni`, 2,592 subjects). These are on the bank's 1 mm MNI grid (181×217×181, the
  same affine as `ADNI_registered`). Names come from SPM's `labels_Neuromorphometrics.xml`. The label numbers are
  written into `crops.json` before step A.
  - **MT**, medial temporal: hippocampus, amygdala, entorhinal area, parahippocampal gyrus.
  - **V**, ventricles: lateral ventricles, inferior lateral ventricles, 3rd ventricle.
  - **PV**, periventricular white matter: voxels within 6 mm of V's mask that lie in no other labelled structure's
    mask and not in CSF. The labels have no cerebral white matter, so white matter is the unlabelled interior. This
    is the crop for white-matter hyperintensities.
  - **LT**, lateral temporal cortex: ITG, MTG, STG, temporal pole, fusiform gyrus, planum polare, planum temporale,
    transverse temporal gyrus.
  - **CX**, frontal, parietal and occipital neocortex: every other cortical label except the cingulate gyri (ACgG,
    MCgG, PCgG), the insula (AIns, PIns) and the central operculum.
  - **DG**, deep grey matter: caudate, putamen, pallidum, thalamus, accumbens.
  - **CB**, cerebellum (exterior, white matter, vermis) and brain stem.
  - **Population masks:**
    - a voxel is in a crop if one of its labels holds there in at least half of the subjects' segmentations;
    - the mask is reduced to the 2 mm box as `adni_bank.py` reduces scans: 2³ blocks, a block in the crop when at
      least half of it is, then the centre 96³ box;
    - a crop under 100 voxels at 2 mm is dilated by one voxel; if still under, it is dropped (said).
    - The bank's training split is used if its list is on the PC. Otherwise all 2,592 segmentations are used: a
      majority vote leaks no single subject. Which one was used is said.
  - Only the masks (population aggregates) go to the cluster. No subject's segmentation leaves the PC.
- **Crop set GEO (second, region-agnostic):** k-means (seed 156) on the coordinates of the 2 mm voxels whose sd
  across training-split subjects is above 2% of the maximum in either view (stage 151's construction).
  - **8 parcels** are ruled. Synthetic passed the map's ceiling with 4 crops and failed it with 16.
  - 16 parcels are described only.
  - Built in the job from training-split images only, before anything is read. No label places a parcel.
- **Measure groups (in place of the factors), fixed now.** UCSFFSX7 keys as `measure_names.json`. Volumes are
  log-transformed; WM hypointensities are log(1 + x); every column is standardized and residualized on stage 148's
  acquisition one-hots (stage 154's `residualized`).
  - **GLOBAL:** ICV (ST10CV), total GM (ST154SV), supratentorial (ST155SV), cortical WM (ST152SV).
  - **VENT:** lateral ventricles (ST37SV, ST96SV), inferior lateral ventricles (ST30SV, ST89SV), 3rd (ST127SV), 4th
    (ST9SV).
  - **MTL:** hippocampus (ST29SV, ST88SV), amygdala (ST12SV, ST71SV), entorhinal volume and thickness (ST24CV/TA,
    ST83CV/TA), parahippocampal volume and thickness (ST44CV/TA, ST103CV/TA).
  - **THICK:** area-weighted mean thickness (TA weighted by SA, both hemispheres) of four lobes:
    - frontal: superior frontal, rostral and caudal middle frontal, pars opercularis, triangularis and orbitalis,
      lateral and medial orbitofrontal, precentral, paracentral, frontal pole;
    - parietal: superior and inferior parietal, supramarginal, postcentral, precuneus;
    - occipital: lateral occipital, lingual, cuneus, pericalcarine;
    - lateral temporal: superior, middle and inferior temporal, banks of the STS, transverse temporal, temporal
      pole, fusiform.
  - **DGM:** thalamus, caudate, putamen, pallidum (left and right; ST61/120, ST16/75, ST53/112, ST42/101 SV).
  - **WMH:** WMHypoIntensities (ST128SV).
  - **ASYM:** (L − R)/(L + R) of hippocampus and lateral ventricle volume.
  - A group's **unique part:** each column minus its cross-fitted kernel-ridge prediction from every other group's
    columns.
- **Step A (per crop set), stage 145's, with groups for factors.**
  - Per crop and view: 64 principal components of the crop's voxels (training split), standardized.
  - u(g, r): the kernel R² (`crop_gate`'s readout) of g's unique part from crop r's components, averaged over g's
    columns weighted by variance.
  - g **shows** in r if u ≥ .10 in both views. Signatures, pieces and lattice targets are as stage 145.
  - **Rule A156:**
    - 4 pieces or more: **the regions separate sub-combinations of the measures**;
    - 2 or fewer: **they do not**, and that set ends at step A;
    - 3: unresolved, and the set goes on.
  - Described: the raw R² beside u; stability at lines .08 and .12.
- **Gate (per crop set): stage 149's read map, unchanged except for crops and code.**
  - (a) the measure columns themselves as the code;
  - (b) those columns plus three independent standard normal columns, rotated by a fixed random orthogonal matrix
    (seed 156).
  - **The map passes** if it recovers every piece but at most one (and at least 3) in both views, in both (a) and
    (b). A piece missed in either is dropped from the rules below, and this is said wherever they are quoted.
  - **Otherwise the map fails its ceiling for that set.** No code is read with that set, and the stage gives a
    diagnosis. There is no tuning and no second version in this stage.
  - Described: (c), (b) passed through an elementwise tanh and whitened again.
- **Codes** (only through a crop set whose gate passes):
  - **C20:** stage 131's 2 mm 20-unit contrastive codes, seeds 42, 1, 2;
  - **AE96:** stage 144's 2 mm autoencoder (one seed);
  - **FLOOR:** the untrained 2 mm network's export on the same subjects (an existing one if any; otherwise built in
    the job, no training);
  - described: stage 150's 2 mm codes at 32 and 64 units (seeds 42, 1, 2), and the image itself (the first 20
    principal components of both views' 2 mm voxels) as a positive control.
- **Rule B156 (does the 2 mm contrastive code carry the pieces?):** a gate-recovered piece is carried if it is
  recovered in both views in at least 2 of the 3 C20 seeds.
  - Every piece: **the contrastive code carries the anatomical pieces, found from the images without labels**.
  - Half or fewer: **it does not**.
  - Otherwise unresolved.
  - A piece recovered in every FLOOR code counts in no verdict (said).
- **Rule R156 (does the contrastive code carry a piece the autoencoder lacks?).** With one AE96 seed this is
  described only: per piece, carried by C20 and recovered or not by AE96.
  - If the user approves two more 2 mm autoencoder seeds (stage 144's trainer unchanged, seeds 1 and 2, one A100
    job), the rule applies:
    - a piece carried by C20 and recovered in 0 of the 3 autoencoders: **the contrastive code carries a piece the
      autoencoder does not**;
    - every C20 piece recovered in at least 2 of 3 autoencoders: **no piece the autoencoder lacks**;
    - otherwise unresolved.
- **Step C, what the pieces mean** (only for pieces C20 carries).
  - Each piece's code (per seed and view, the code projected onto the piece's directions) against stage 148's labels:
    - linear partial R² given acquisition, age and sex;
    - 1,000 permutations;
    - BH-FDR over pieces × labels, per seed.
  - The memory label is stage 148's memory measure: its ADNI-Mem composite if it has one, otherwise ADAS-Cog 13. The
    job's log names it before scoring.
  - **Rule M156 (only if MT's piece is carried):**
    - MT's piece has the larger partial R² for memory than every other carried piece, with paired-bootstrap lo > 0
      (2,000 resamples, seed 156), in at least 2 of 3 seeds: **the medial-temporal sub-block carries memory over the
      others**;
    - it is below another piece's with hi < 0 in at least 2 of 3 seeds: **it does not**;
    - otherwise unresolved.
  - Described:
    - every piece against every label, with FDR;
    - each piece's R² from stage 154's scan geometry, C20 and AE96 alike;
    - the region-to-code table (stage 149's), per family;
    - per piece, the crops' voxel maps;
    - GEO's pieces against ANAT's, by canonical correlation between their codes, where both sets pass.
- **Part D, crop training with shared slots** (added 8 Dec about 10:40, before any of its code and before any
  stage 156 result; the user said "also add in the training each crop idea" to a proposal that makes the crops'
  overlaps part of the objective rather than read afterwards, as stage 145's step C did, then "and then run all of
  it").
  - **Slots.** One block of slots per step A piece, as wide as the piece's factors. Each crop outputs the blocks of the
    pieces whose signature contains it, in the same layout in both views.
  - **Losses.** For every pair of crops (r, s), including r = s, an InfoNCE between r's view-1 output and s's view-2
    output (and, for r ≠ s, r's view-2 and s's view-1), on the blocks both crops output.
    - The logit is minus the squared Euclidean distance (temperature 1), since cosine reduces a one-unit block to
      its sign.
    - **SAME** uses the same-region pairs only. **ALL** uses every pair.
    - Everything else is held fixed: the encoders (one MLP per crop and view, 64 → 128 → 128 → the crop's slots,
      SiLU), Adam at 1e-3, batches of 256, 4,000 steps, the subjects and the seeds.
  - **D-synthetic (ruled; on the PC).**
    - Stage 145's crops (V, L, T, C at revision 1), their 64 training-fitted components (training subjects to train,
      the 1,000 test subjects to score) and step A's five pieces.
    - Blocks: brain 1 (V L T C), ventricle 1 (V L), thickness + lr + sulcal 3 (T C), burden 1 (L), temporal 1 (T).
      That gives V 2 slots, L 3, T 5, C 4, with 4 same-region and 6 cross-region pairs.
    - Seeds 156–160 for both arms. The untrained initializations are described.
    - **Recovery** of a block: the kernel R² (`crop_gate`'s readout) of its piece's lattice targets from one crop's
      copy of the block, the median over the crops that output it and the two views.
    - **Rule D1 (do the cross-region losses improve the shared blocks?).** Per seed, Δ = the mean over the three
      shared blocks (brain, ventricle, thickness + lr + sulcal) of ALL's recovery minus SAME's.
      - Median Δ ≥ .05 with Δ > 0 in at least 4 of 5 seeds: **the cross-region losses improve the shared blocks**;
      - median Δ ≤ .01: **they do not**;
      - otherwise unresolved.
    - **Rule D2 (do the local slots add beyond the shared ones?).** In ALL, per local block (burden in L, temporal in
      T): the gain in kernel R² of the block's factor from the crop's shared blocks plus the local block, over the
      shared blocks alone, as the mean of the two views.
      - Both gains ≥ .10 in at least 4 of 5 seeds: **the local slots add information beyond the shared ones**;
      - either gain < .05 in at least 3 of 5 seeds: **they do not**;
      - otherwise unresolved.
      - The same for SAME is described.
    - Described:
      - per block and arm, the recovery and purity (the block's R² from its piece's and the pieces above's factors,
        over the same from all seven);
      - the agreement between crops' copies of a shared block (the first canonical correlation);
      - stage 145 C1's blocks for reference.
    - **Expectation** (confidence low): D1 improves (ALL ties V's and L's weak brain to T's and C's); D2 adds (burden
      u .50 in L, temporal .68 in T).
  - **D-ADNI (described only; in the cluster job; only if ANAT's step A gives at least 3 pieces).**
    - The same two arms on ANAT's crops and pieces, two slots per measure group in a piece.
    - 5-fold cross-fitting over the subjects (trained on four folds, the held fold embedded), seeds 156–158.
    - Recovery as above against the measure groups' lattice targets.
    - D1's and D2's numbers are reported without a verdict.
    - **Ruled, 8 Dec 13:28, before any D-ADNI result** (the job was running; nothing had come back). The user
      asked "run the crop training on ADNI too"; it was already in the job as described only, so it is now ruled,
      with D1 and D2 scaled to 3 seeds and a third rule from the synthetic lesson (temporal's slot raised the raw
      factor's R² without holding its unique part):
      - **D1-ADNI:** median ALL − SAME on the shared blocks ≥ .05 with every seed > 0: improves; ≤ .01: does not;
        otherwise unresolved.
      - **D2-ADNI:** every local piece's gain in ALL ≥ .10 in ≥ 2 of 3 seeds: adds; any local piece < .05 in ≥ 2 of
        3: does not; otherwise unresolved.
      - **D3-ADNI, per local piece:** its own slot's recovery of its lattice target (its unique part) in ALL ≥ .10
        in ≥ 2 of 3 seeds: holds its own part; < .05 in ≥ 2 of 3: does not; otherwise unresolved. On synthetic
        (described, written after that result): burden holds its own part (.20–.37), temporal does not (about 0).
      - There is no untrained arm on ADNI (the synthetic one sat at .00–.04), so a recovery near .10 is read with
        that in mind.
      - Code: `verdict_d1_adni`, `verdict_d2_adni`, `verdict_d3` in `region_adni.py` (tested); `wait_s156.sh`'s
        `rules` call uses the PC's copy, so the running job needs nothing new. (A guard was added for D-ADNI's
        targets; it was not needed: in the job's copy D-ADNI already sits inside the branch that needs at least 3
        pieces, so with fewer it does not run.)
- *Implementation notes (8 Dec about 11:40, before parity, before any ADNI or part D result):*
  - **PV.** No subject's file has the named cerebral white matter labels (44/45; 0 of 40 sampled). White matter
    carries labels that are not in SPM's list (43, 81–95), so "labelled" in the rule means a **named** structure.
    - The first build counted every non-zero label as labelled, which left PV 146 stray voxels near the brain stem.
    - A second build used 44/45 and left PV empty.
    - PV is therefore built as the rule reads: within 6 mm of V's 1 mm mask, not V, and in no named structure (CSF
      included) in at least half the subjects.
  - **Masks.** All 2,592 segmentations are used, because the bank's split list is not on the PC. Two crops claiming
    one 2 mm block are resolved by the larger share. Sizes and sha256 are in `crops.json`, and a render is in
    `render/crops_anat.png`.
  - **Memory label.** Stage 148's labels have no ADNI-Mem composite, so it is ADAS-Cog 13 (`more_labels`), the rules'
    fallback.
  - **MT's piece** is the carried piece that holds the MTL group.
  - **Base and subjects.** Step C's base is the acquisition one-hots plus age and sex. The bank's `bank_n4_96`
    manifest is used throughout. The subjects are the bank's same-visit subjects with every one of the 37 measure
    columns finite after QC.
  - **Floors.** FLOOR is `adni_anchors.py floor` (the untrained run calibrated on the training subjects) on stage
    131's three 2 mm runs, built in the job. If it fails, FLOOR is left out and this is said. AE96's untrained twin
    (`stage144/ae96/untrained.npz`) is described as AE96_UNTRAINED.
  - **Parity** compares step A (regions, signatures, pieces, above, unseen), the lattice targets, stage 149's ceiling
    (a, b, c) and all 23 codes of `read_map_codes.json` (recovered and every view's numbers) to 1e-6.
  - **Code.** `causal/stage156/region_adni.py`, `slots.py`, `crops.py` and `test_region_adni.py` (13 stand-in
    tests pass). The pinned modules are sha-identical to stages 137, 145, 149 and 154. Run order:
    - `run_pc.sh`: the tests, parity, `submit_s156.sh` only if parity passes, then part D-synthetic and its rules;
    - `job_s156.sh`: the floors, then `region_adni.py score`;
    - `wait_s156.sh`: copies back `score.json` and the logs after the subject-ID check, and writes `rules.txt`.
  - **8 Dec, about 10:45: the first parity failed; the submission was stopped.**
    - The first parity run (1 BLAS thread) printed "passes" through a bug: its check took "matches" inside
      "46 mismatches" as a pass. `run_pc.sh` started `submit_s156.sh`, which was stopped during its input checks,
      before anything was copied or submitted. Checked on the cluster: no `stage156/`, no `adni/stage156`, no job.
    - The check is now `parity_passed` (each line must read "matches", not contain it), with a test.
      `parity_1thread/parity.txt` keeps the first run's lines; its last line was corrected by hand to FAILS.
    - Cause: stage 149 ran with 2 BLAS threads (`score_codes.sh`). At 2 threads, ceiling (a) reproduces stage 149
      exactly (0 mismatches). At 1 thread, only piece 2 (thickness, lr, sulcal, 3 units) differs: the same subspace
      (principal-angle cosines 1, 1, 1) with its basis rotated, so own and purity move by up to 1.4e-5; every other
      number matches to about 1e-13 and every recovered flag is the same.
    - `run_parity2.sh` reruns the tests and parity at 2 threads per process once part D frees `run.lock`, and
      submits `burden-s156` only if parity passes (log `run2.log`).
  - **8 Dec, 11:17: parity passed at 2 threads (every line "matches"; lattice targets identical); `burden-s156`
    submitted** (every copied file checksum-matched; Running at 11:18; `wait_s156.sh` watching, log `wait.log`).
  - **Part D on the synthetic bank, read (8 Dec about 11:20; `rules_synthetic.txt`, 5 seeds).**
    - Recovery (median over seeds; lattice targets): SAME brain .13, ventricle .10, thickness+lr+sulcal .13,
      burden .19, temporal .01; ALL .77, .13, .40, .28, .00; untrained .03, .00, .04, .01, −.01.
    - **D1: the cross-region losses improve the shared blocks.** ALL − SAME on the shared blocks +.33 +.29 +.29
      +.21 +.32 (median +.29, 5 of 5 > 0). Crop copies agree far more under ALL (first canonical correlation:
      brain .12 → .76, ventricle .34 → .86, thickness+lr+sulcal .45 → .98).
    - **D2: the local slots add information beyond the shared ones** (ALL: burden gains .17 .12 .21 .17 .12;
      temporal .16 .15 .11 .12 .09, 4 of 5 at ≥ .10).
    - **Caution on D2.** Its gain is in the raw factor column (shared + local slot vs shared blocks alone), not in
      the piece's unique part: temporal's own slot recovers its lattice target at about 0 in both arms. The local
      slot raises the raw factor's R², but by this reading it does not hold what is temporal's own. Burden's slot
      does (.28 under ALL).
    - SAME barely trains beyond the untrained floor (as stage 145C's per-crop InfoNCE); ventricle stays weak in
      both arms.
- **Read, 8 Dec 14:00 (`causal/stage156/rules.txt`; the job ran 11:17 to 13:54; every file copied back
  after the subject-ID check). The regions do not separate the measure groups on ADNI at 2 mm.**
  - 1,019 subjects (bank 1,552; same visit with FreeSurfer 1,375; every measure finite 1,019).
  - **A156 (ANAT): 1 piece: they do not.** VENT shows in V (+.13) and CB; every other group shows nowhere. Nearest
    the line: GLOBAL in CX +.094, VENT in PV +.079. At line .08: 2 pieces (VENT, GLOBAL); at .12: 1.
  - **A156 (GEO8): 2 pieces (GLOBAL in three parcels, VENT in two): they do not.** The same at lines .08 and .12.
  - **GEO16 (described): 1 piece (VENT, in two parcels).** At .08: GLOBAL and VENT.
  - The gate, codes, step C, M156 and D-ADNI did not run (fewer than 3 pieces in every gated set).
  - Raw, the crops read the measures well (V reads VENT at .64, CX GLOBAL at .65; MT reads MTL at only .26). The own
    parts after all six other groups are almost all under .10: atrophy ties the groups. Stage 158 asks the less
    strict question.
- **Parity, before any ADNI read.** The generalized code, given stage 137's four crops and the synthetic factors,
  must reproduce stage 145's `factor_map.json` and stage 149's `ceiling.json` and `read_map_codes.json` to 1e-6, on
  the PC. If it does not, nothing is submitted.
- **Expectation** (written before any result):
  - ANAT, step A gives 5–7 pieces (confidence low):
    - GLOBAL in every crop;
    - VENT in V and PV;
    - MTL in MT (perhaps LT);
    - WMH in PV;
    - THICK in LT and CX;
    - DGM in DG;
    - ASYM perhaps nowhere.

    The main risk is that atrophy ties MTL, THICK and VENT so closely that their unique parts fall under .10.
  - ANAT's gate is at risk from GLOBAL showing in every crop, the failure mode of stage 151 (confidence low that it
    passes). GEO's gate fails as stage 151's did (confidence moderate).
  - B156 unresolved: C20 carries VENT and MTL, and WMH is the likely miss (InfoNCE's known weakness with burden).
    AE96 lacks MTL (confidence low), as synthetic AE10 lacked temporal.
- **Code and run.** `causal/stage156/`:
  - `crops.py` (masks, on the PC); `region_adni.py` (step A, gates, codes, step C; reusing stage 149's `read_map.py`
    and stage 145's intersection, peeling and scoring);
  - `test_region_adni.py` (stand-in tests, before parity);
  - `job_s156.sh`, `submit_s156.sh`, `wait_s156.sh` on stage 154's pattern: pinned hashes, aggregates only, each
    file checked for anything shaped like a subject ID before it is copied back.
  - Masks, tests and parity run on the PC at `nice -n 10`, one heavy report at a time. ADNI runs as one Run:ai CPU
    job, **submitted only with the user's OK**.

