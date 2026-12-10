# Stage 161: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11415–11509 of `HANDOFF_archive_20261210.md`).
It holds Stage 161, Stage 161 follow-up.
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 161: without labels, how many dimensions does each pair of crops share, image to image, and is that sharing structured beyond one global direction? (no training; rules written 8 Dec 15:07, before any of its code and before any result; the user asked "could this not be pointing to the fact that freesurfer segmentations may also not be the underying true latent factors?", then said "run the kernel CCA check between crop pairs")

- **Why.** Stages 156 and 158 ask whether crops separate FreeSurfer's groups; if the image's factors cut across those
  groups, that question cannot see them. This check uses no labels to find structure: it asks how much of one crop's
  image another crop's image predicts.
- **Measure.** For an ordered pair of crops (r, s), r ≠ s: r's features in one scan read s's features in the other
  scan (T1 → FLAIR and FLAIR → T1), so nothing within one scan (bias, intensity scaling) is counted as shared. s is
  its top 16 principal components, whitened. Stage 149's `read_subspace` (kernel ridge, 5-fold cross-fitted) gives
  the held-out R² of every direction of s; **d(r → s)** is the number of directions at R² ≥ .10 (at .30 described),
  averaged over the two scan orders and rounded down. A pair's **shared count** is min(d(r → s), d(s → r)). The same
  crop across scans (r = s) is the reference.
  - ADNI features are first residualized on the acquisition one-hots (least squares).
  - **Null:** s's subjects permuted (seed 161); a pair whose null count is above 0 is flagged.
  - **Two passes:** raw, and after removing a label-free global direction (the first principal component of all the
    crops' standardized features, both scans) from every crop by least squares.
- **Rule K161 (ANAT, after the global direction is removed):** at least one pair shares 1 or more dimensions and at
  least one pair shares none: the crops hold subset-shared structure, found without labels; every pair shares none:
  they do not; every pair shares the same nonzero count: unresolved (sharing that looks global).
- **Described:** the raw pass; the .30 counts; GEO8 the same way; and, for every pair that shares a dimension after
  the global removal, which FreeSurfer groups s's shared directions read (kernel R², stage 156's columns, groups
  weighted as in step A), so the blocks can be named without having been defined by FreeSurfer.
- **Synthetic reference (PC, first):** stage 145's four crops (stage 137's features, 1,000 test subjects), no
  acquisition step, described. Its truth: brain in all four, ventricle in V and L, thickness + lr + sulcal in T and
  C, burden in L, temporal in T.
- **Expectation** (before any result): synthetic, after the global removal, V–L and T–C share and V–T, V–C, L–T,
  L–C share little (confidence moderate). ADNI raw: every pair shares several dimensions; after the removal, V–PV,
  MT–LT and DG–PV share, and CB shares little with the cerebrum (confidence low).
- **Run.** The ADNI part reads stage 156's cached features on the cluster (one CPU Run:ai job; the user's "run the
  kernel CCA check" is the OK); only aggregates come back after the subject-ID check.
- **Amendment, 8 Dec 15:23 (before any synthetic or ADNI result; only the stand-in toy had run).** The global
  removal changes; the measure, the null and rule K161 do not.
  - *Why.* The toy test (a in crops A, B, C; b in A and B; c in C) failed with the removal as written: after it, A–C
    shared as many dimensions as A–B (2 and 2), and on a toy where a dominates, A–C rose from 1 raw to 2. The
    direction built from every crop carries r's and s's own noise, so removing it from both makes their residuals
    share that noise. A kernel-ridge removal of the same direction did not help (2, 2, 2).
  - *Now.* For each pair (r, s), the global direction is the first principal component of the **other** crops'
    standardized features (both scans), so it holds none of r's or s's noise; for the reference r = s, of every crop
    but r. It is removed from r and s by least squares on a cubic B-spline basis of it (6 knots), so curved functions
    of the global factor go too.
  - *Toy check of the amended removal* (a dominant, 3 seeds): with 4 other crops, A–B 2 and A–C, B–C 0 in every seed;
    with 1 other crop, A–B 2 or 3 and A–C, B–C 1 (the one-crop direction leaves some of a). The synthetic reference
    has 2 other crops per pair, ANAT 5, GEO8 6.
  - *Also described* (added 15:34, before any result): the synthetic reference names each shared pair's directions
    with the true factors, the same way ADNI names them with FreeSurfer's groups, as a check of the naming step.
- **Synthetic reference, read 8 Dec 15:43** (described; `stage161/rules_synthetic.txt`, `synthetic/s161.json`; tests
  4 of 4 pass). Shared dimensions at R² ≥ .10, raw → after the global removal: T–C 10 → 9 (it reads brain .74, lr
  .70, thickness .67); V–L 0 → 1; V–T, V–C, L–T, L–C 0 → 0. No null above 0. So the expected pattern appears (T–C and
  V–L share, the rest do not), but V–L only weakly: L reads V well (top R² .38 and .24 in the two scan orders), while
  V's T1 reads nothing of L's FLAIR (.00), and the pair count takes the lower order. Brain, which is in all four crops,
  is not seen between the small crops (V 964, L 91 voxels) and T or C (V → T top R² .10 and .01). The check is
  therefore conservative: it misses sharing that a small crop carries faintly or in one scan only.
- **Submitted 8 Dec 15:45** as `burden-s161` (one CPU Run:ai job; checks passed, code copied with checksums matched);
  `stage161/wait_s161.sh` copies back `pairs.json` after the subject-ID check and writes `stage161/rules.txt`.
- **ADNI read, 8 Dec 18:21 (`causal/stage161/rules.txt`, `pairs.json`; 1,019 subjects; 0 lines shaped like a subject
  ID). Rule K161 (ANAT): the crops hold subset-shared structure, found without labels.** Shared dimensions at
  R² ≥ .10 after the global removal (at .30 in brackets); the same crop across scans shares 12–16:
  - V–PV 9 (2), V–DG 6 (1), PV–DG 6 (1): a block of the ventricles, the periventricular crop and deep grey. Its
    directions read VENT (.34, .24, .25) and some DGM and WMH.
  - CB shares 0 with V, PV and DG, and 2–3 with MT, LT and CX.
  - MT shares exactly 2 with every other crop, cerebellum included, and those directions read almost nothing
    FreeSurfer names (best group .02–.14).
  - LT shares 0–4, CX 3–4. Many pairs' shared directions are named weakly by FreeSurfer (MT's, LT–DG .03, LT–CB .02,
    CX–CB .08); this check cannot say whether those are anatomy FreeSurfer does not measure or a nuisance (position,
    intensity, a non-linear acquisition effect) that the linear acquisition step leaves.
  - The global removal changes no count by more than 2: across scans, the crops share little that one global
    direction explains. No null is above 0.
  - GEO8 (described): every pair shares 1–8 dimensions, raw and after the removal; no pair is at 0 before the
    removal and few after.
  - Against the expectation: V–PV and DG–PV share, as expected; MT–LT shares only 2 (expected a block); CB shares
    little with the cerebrum, as expected.

### Stage 161 follow-up: does ventricular sharing survive a one-voxel gap?

- **Question.** The original ventricles (V) and periventricular crop (PV) shared nine image directions at
  R² ≥ .10 after removing the global signal. Test whether the same signal extends beyond the immediate boundary.
- **Arms.** Keep V fixed. Compare the original PV, PV outside a one-voxel layer around V on the 2 mm grid,
  and three equally sized random subsets of the original PV (seeds 161–163) that still include boundary voxels.
  The gap excludes face, edge and corner neighbors. Report retained voxel and boundary counts for each arm.
- **Readout.** Rebuild the Stage 156 cohort in bank order and verify the cached acquisition rows and original
  per-view PV features before scoring. Refit the same training-only crop PCA for each new PV mask. Use Stage
  161's acquisition adjustment, cross-scan kernel prediction, shuffled control and pair count, before and after
  removing the shared signal from the other five crops. The original pair must reproduce Stage 161.
- **Primary reading.** At R² ≥ .10 after global removal, a nonzero gap count within one of the median control
  or higher means sharing remains at roughly the size-matched level. Two or more directions below every
  control means less sharing with the gap. Otherwise unresolved. A nonzero shuffled count in any arm leaves
  the primary result unresolved. Report the two scan orders and the stricter .30 threshold as context.
  Expect some sharing to remain, with a possible drop if the ventricular boundary contributes several directions.
- **Run.** One CPU Run:ai job, `burden-s161-gap`. Files are in `causal/stage161_gap/`. Place `job.sh`
  and `ventricle_gap.py` in `out/burden_feasibility_20261102/stage161_gap/` on the cluster and run
  `job.sh` from the cluster checkout root. It uses the existing Stage 161 files and Stage 156 cache.
  Only the aggregate `adni/stage161_gap/gap.json` is meant to leave the cluster.
- **Submitted 8 Dec about 17:50 as `burden-s161-gap`** with the user's go-ahead. Read-only input checks
  passed and the two uploaded files matched their local checksums. Run:ai listed it as Creating on the
  first confirmed check.

