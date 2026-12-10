# Stage 163: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11621–11662 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 163: what are the directions MT shares with every other crop: scan nuisance, FreeSurfer anatomy, or neither? (no training; rules written 8 Dec 18:25, before any of its code and before any result; stage 161 found MT sharing exactly 2 dimensions with each of the six other ANAT crops, cerebellum included, that FreeSurfer barely names; the user said "Yes, write rules" to checking what they are)

- **Why.** Stage 161's unnamed sharing could be anatomy FreeSurfer does not measure (the user's question) or a
  nuisance common to the crops. MT sits at the skull base beside the cerebellum and the temporal lobes, where
  coverage, skull stripping and position vary most, so a nuisance is plausible. This asks which removal takes the
  sharing away.
- **Labels, aligned to stage 156's cached rows** (`adni/stage156/work/inputs.npz`, read only). The cache holds no
  subject order, so the job recomputes every bank subject's brain-mask size and centroid in both scans
  (`name_content.geometry_of`, as stage 156 did) and matches each cached `geometry` row to exactly one bank subject
  (exact equality). Any row with no match or more than one stops the job.
  - **NUIS** (scan nuisance, 26 columns): POS, each scan's brain-mask centroid (6); SCAN, each scan's noise, spread
    and skewness (`nuisance.scan_stats`, stage 125's statistics; 6); COVER, the fraction of each ANAT crop's voxels
    that are non-zero in each scan (14).
  - **FSD** (what FreeSurfer and demographics measure): every FreeSurfer column (`z`), each scan's brain-mask size,
    age and sex (missing values set to the median, counted).
- **Measure.** Each crop's features (stage 156's, residualized on acquisition as in stage 161) minus their
  cross-fitted kernel-ridge prediction from NUIS, or from FSD (`crop_gate.residual`, each column); then stage 161's
  pipeline unchanged (pair-wise global removal, shared counts at R² ≥ .10, the permutation null). Baseline: stage
  161's counts (MT 2 with each of six crops; V–PV 9, V–DG 6, PV–DG 6).
- **Synthetic control S163 (PC, first; must pass before the ADNI job).** Stage 161's synthetic crops with the true
  factors as the removed labels: removing T–C's factors (brain, thickness, lr, sulcal) takes T–C from 9 to 2 or
  fewer, and removing the others (ventricle, burden, temporal) leaves it at 7 or more. Both: passes. Otherwise the
  removal does not do what it should and nothing is submitted.
- **Over-removal check (ADNI).** After the NUIS removal, the ventricle block keeps at least half its count (V–PV
  ≥ 5, V–DG ≥ 3, PV–DG ≥ 3). If not, NUIS takes anatomy with it and M163 is "unresolved (the nuisance labels carry
  anatomy)".
- **Rule M163 (MT's six pairs).** "Gone" = MT shares 0 with at least 4 of the 6 crops.
  - gone after NUIS, not after FSD: **MT's shared directions are scan nuisance**;
  - gone after FSD, not after NUIS: **they are anatomy FreeSurfer measures, spread across its groups**;
  - gone after both: **unresolved (nuisance and FreeSurfer overlap there)**;
  - gone after neither: **neither the listed nuisances nor FreeSurfer explain them** (anatomy FreeSurfer does not
    measure, or a nuisance not listed).
- **Described:** every ANAT pair's counts after each removal; for each MT pair and each other pair that stage 161
  named weakly (best group < .15), how much of its shared directions (as stage 161's naming builds them) POS, SCAN,
  COVER and FSD each explain (kernel R² of the directions from the family, variance-weighted); how many columns
  needed a median.
- **Expectation** (before any result): MT's sharing is scan nuisance, most of it from COVER (confidence moderate);
  the ventricle block survives NUIS and falls after FSD.
- **Run.** The synthetic control on the PC; the ADNI part as one CPU Run:ai job reading stage 156's cache and the 2 mm
  bank on the cluster (read only); only aggregates come back after the subject-ID check. Submitting needs the user's
  OK.

