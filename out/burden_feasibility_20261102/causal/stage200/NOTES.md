# Stage 200: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 200: on ADNI, do stage 197's stretch maps still read the medial temporal and deep grey own parts when they are pooled in agnostic grid parcels instead of anatomical crops? (no training; one CPU job; rules written 13 Dec 20:27, before any of its code and before any result; the user said "I also think we should stick to using agnostic parcels. This makes more sense if we want to discover features beyond the freesurfer segmentations", I proposed this check, and the user said "Sure")

- **Why.**
  - From 13 Dec the method is to use agnostic parcels: boxes drawn without FreeSurfer or any atlas. FreeSurfer stays a yardstick only.
  - Stage 197: the stretch maps of a label-free warp read MTL's own part at .17 and DGM's at .39, against the T1 intensities' .08 and .14. They were pooled in anatomical crops (MT, DG) drawn around those structures. The warp itself uses no labels; only the crops did.
  - Stage 156: through its grid parcels (k-means on voxel coordinates), the T1 intensities read less. The best parcel read MTL at .03 (GEO8) and .07 (GEO16), and DGM at .05 and .03.
  - Stage 197's larger anatomical crops also read less from the stretch maps. LT (10,452 voxels), next to MT, reads MTL at .05. V and PV read DGM at .13 and .11. Crop size may matter as much as crop placement. GEO16's parcels are about 18,000 voxels, against MT's 2,051 and DG's 3,633.
  - So this stage adds a finer grid of 64 parcels (about 4,500 voxels each). A failure there cannot be put down to oversized boxes alone.
  - If the stretch maps read this anatomy through agnostic parcels, the information is in the warp, not in where the boxes were drawn, and a model that learns the warp with grid parcels is worth building. If they do not, the anatomical crops were doing part of the work.
- **Maps:** stage 197b's stretch maps (`adni/stage197b/maps`: log Jacobian determinant of each 2 mm T1 scan's affine plus nonlinear warp to the population template, every subject of every split), unchanged. They are on the bank's grid, which is the template's.
- **Parcels** (no labels in any of them):
  - **GEO8, GEO16:** stage 156's (`adni/stage156/work/parcels.npz`).
  - **GEO64 (new):** stage 156's `geometric` with k = 64 on the same domain (`parcels.npz`'s `domain`: voxels whose intensity varies across the training subjects), the same seed (156).
- **Features**, as stage 197: for each parcel, its stretch-map voxels reduced to 64 components fitted on the training subjects' maps (stage 156's `pcs`) and applied to stage 156's 1,019 subjects.
- **T1 intensity features for GEO64:** the bank's T1 voxels in each GEO64 parcel through the same `pcs`, as stage 156 made its GEO features (`crop_voxels`). GEO8 and GEO16's T1 features are stage 156's cached ones.
- **Reads:** stage 156's `read_crop`, the cross-fitted kernel R² of each FreeSurfer group's raw measures and unique parts, on stage 156's subjects and targets, rebuilt exactly (stage 179's `subjects_156`).
- **A set's read of a group** is the read of its best parcel for that group, the statistic stage 156 reported for GEO8 and GEO16. Both the stretch maps and the intensities take their own best parcel, so both get the same kind of selection.
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - the parcels are stage 156's: `geometric(domain, 8)` and `geometric(domain, 16)` reproduce `parcels.npz`'s GEO8 and GEO16 voxel for voxel. This also checks the k-means on the cluster.
  - stage 156's GEO8 and GEO16 step A (T1 and FLAIR) recompute from its cached features within .02, as stages 179 and 190 checked GEO16;
  - the maps are stage 197's: the maps hold the bank's subjects in the bank's order, and stage 197's ANAT stretch reads recompute within .02 of its `score.json`.
- **Rule R200** (GEO64, unique parts). The baseline is the anatomical crops' T1 intensity read (stage 156's MT–MTL .083 and DG–DGM .137), the reads the current codes are compared with and stage 197's baseline.
  - An own pair **improves** when GEO64's best parcel reads its unique part from the stretch maps at least .05 above that baseline (the gain line of stages 179, 190, 197 and 198).
  - **Agnostic parcels are enough:** both pairs improve.
  - **Partly:** one does (named).
  - **They do not:** neither does.
- **Described:**
  - for GEO8, GEO16 and GEO64: each group's best-parcel read (raw and unique) from the stretch maps and from the T1 intensities, with the parcel's size;
  - for each own pair, the share of stage 197's anatomical-crop stretch read (.17, .39) that each grid keeps;
  - the read of the GEO64 parcel holding the most of MT's (and DG's) voxels. The anatomical crop picks this parcel, so it carries no best-of-64 selection. It is chosen only for this description.
  - **a selection null:** each parcel's stretch features with the subjects shuffled once (seed 200), then the best parcel per group, for GEO64. This shows how high the best of 64 parcels reads by chance;
  - VENT's raw and unique reads, as a sign that the pipeline sees anatomy through grid parcels;
  - stage 191's two-segmenter references (.32, .51).
- **What follows.**
  - **Enough or partly:** the anatomy is in the warp and reachable through boxes drawn without labels. A model that learns the warp itself, with its code pooled over grid parcels and the T1 and FLAIR warps made to agree, becomes worth building. Its rules would come first, and the user decides.
  - **They do not:** at this grid the agnostic parcels lose what the anatomical crops keep. Next would be parcels learned from the data or carried by the warp, or one readout over all parcels together. The user decides.
- **Expectation** (before any result; confidence low): **partly, DGM.**
  - The deep grey nuclei are large and central, so a 4,500-voxel parcel can sit mostly on them.
  - The medial temporal structures are thin and lie against the temporal lobe and the ventricles' horns. A grid parcel there mixes them with other tissue, as LT does.
- **Limits (before any result):**
  - One registration (stage 197's: NiftyReg defaults, affine then nonlinear, 2 mm T1 only), one template.
  - One k-means grid per size, one seed. Grid boundaries cut structures arbitrarily, and a structure split between two parcels is read from one.
  - A best-of-parcels read is selected on the targets. The rule's baseline (the anatomical intensity read) has no such selection, so the gain is favoured by up to the selection null's best read. That null is reported beside it.
  - 64 components per parcel, a fixed readout, as stages 156 and 197.
- **Run and data.**
  - One CPU-only Run:ai job (`burden-s200`, 32 cores, 64–128 GB), submitted only with the user's OK after the build.
  - Per-subject maps and features stay on the cluster. Only `score.json`, `rules.txt` and the log come back, each checked for subject IDs.
  - `main()` returns nothing, and the job script always exits 0 (stages 197 and 198's crash loop).
  - Files go under `causal/stage200/`.
- **Built 13 Dec 21:07, before any ADNI data was touched.** Hashes: b8f1eaf30b23 score200.py; 278e1ab6220d test_score200.py; 5a328cc96177 job_s200.sh; b4ef6f44ec8d submit_s200.sh; fffd41d9fa0b wait_s200.sh; bdc90e3757a0 stage156_score.json and 32af669f4873 stage197_score.json (stage 156's and stage 197's score.json, unchanged).
  - **One addition to the checks, needed by the code rather than a new rule:** the job also stops if a stretch map is not finite inside a crop or parcel, as stage 197's did. The components cannot be computed otherwise. Stage 197 found every map finite in its crops.
  - `test_score200.py` passes (`test_score200.log`) with no ADNI data:
    - **Helpers:** the best parcel per group, the parcel holding most of a crop, and R200's verdicts on either side of the .05 gain.
    - **End to end** on stage 197's stand-in builder (112 fake subjects, 40³ grid), extended with grid parcels from stage 156's `geometric`, their cached features and step A, fake stretch maps and stage 197's scorer run on them. Every check passes and every part of the report prints, with no ID-like string. The reads at n = 112 mean nothing.
    - **The parcel check bites:** with two GEO8 labels swapped, the job stops before any read.
  - The first run failed at import: the test could not find `test_score197` until stage197 was put on its path.
  - **The job** (CPU only, 32 cores, `--jobs 30`) reads about 270 parcels. At 3.3 s per kernel readout on the PC at n = 1,019, that is about an hour.
  - **The submit script** checks that the cluster's `adni/stage197b/score.json` equals the PC's copy of stage 197's result, so the maps read are the ones stage 197 read. It also checks that stage 156's crops and modules and stage 197's `score197.py` match the PC's.
- **Submitted 13 Dec 21:39** as `burden-s200` (32 CPU cores) after the user renewed the cluster login ("I've logged in"), on my stated plan to check and submit both stages. The read-only checks passed first (`DRY=1`). Copied with checksums: score200.py (b8f1eaf30b23), job_s200.sh (5a328cc96177), stage156_score.json (bdc90e3757a0), stage197_score.json (32af669f4873). `wait_s200.sh` watches it.
- **Reading, 14 Dec 00:02 (job finished 13 Dec 23:57; `score.json`, `rules.txt` and the log came back with no subject ID).**
  - **Verdict: partly (DG-DGM).**
    - **DG–DGM improves.** GEO64's best parcel (GEO64_35, 5,144 voxels) reads DGM's own part at .35 from the
      stretch maps, against the anatomical T1 intensity's .14: gain +.22.
    - **MT–MTL does not.** GEO64's best parcel (GEO64_03) reads MTL's own part at .11, against .08: gain +.03,
      below .05.
  - **Checks:** all passed. Subjects and targets rebuilt exactly. GEO8 and GEO16 reproduced stage 156's parcels voxel
    for voxel. Their step A recomputed within .02, and so did stage 197's anatomical stretch reads. Every map was
    finite.
  - **Selection null:** with the subjects shuffled, the best of the 64 parcels reads about zero for every group
    (MTL −.00, DGM +.00). Picking the best parcel adds nothing measurable at n = 1,019. So the .35 and .11 are not
    selection effects.
  - **Grid size** (unique, best parcel, stretch maps; anatomical crops MT .17, DG .39):
    - MTL: GEO8 .10, GEO16 .10, GEO64 .11. That keeps 58%, 59% and 67% of the anatomical read.
    - DGM: GEO8 .22, GEO16 .29, GEO64 .35. That keeps 56%, 75% and 90%.
    - The finer the grid, the more it keeps, steeply for DGM and slowly for MTL.
  - **The stretch maps beat the T1 intensity in every grid** for MTL (.10–.11 against .03–.07) and DGM (.22–.35
    against .03–.13), and for VENT (.26–.31 against .20–.22).
  - **The parcels holding most of each crop read less than the best ones.** GEO64_02 holds 25% of MT's voxels and
    reads MTL at .08. GEO64_46 holds 32% of DG's and reads DGM at .07. Two parcels read DGM at .35 and .35 (GEO64_35
    and GEO64_62, likely the two hemispheres; not checked), and the next reads .12. Where exactly they sit has not
    been looked at.
  - **Not in the rules, seen in the table:** WMH's own part reads .37–.43 from the stretch maps' best parcel in every
    grid, against .03–.16 from the T1 intensity. Not tested here.
  - **References:** two segmenters agree at .32 (MTL) and .51 (DGM). GEO64's stretch reads are .11 and .35.
  - **Expectation** (partly, DGM): met.
  - **What follows** (as the rules say): the deep grey anatomy is in the warp and reachable through boxes drawn
    without labels. A model that learns the warp, its code pooled over grid parcels and the T1 and FLAIR warps made
    to agree, becomes worth building. Its rules come first, and the user decides. MTL is not reached by a 64-box grid.
    A finer grid, a readout over all parcels together, or parcels carried by the warp are the options for it.
- **Figure, 14 Dec 08:50 (the user asked to see the parcels on 1 mm and 2 mm images).** `render_parcels.py` draws GEO8, GEO16 and GEO64 on the public MNI152 template (templateflow's tpl-MNI152Lin, the 181 × 217 × 181 1 mm grid the ADNI scans were registered to; at 2 mm, put through the bank's own block mean and centre box). No ADNI scan is used. `render/parcels_1mm_approx.png` and `render/parcels_2mm_approx.png`. **Approximate:** the cluster's domain is not on the PC, so the domain is every voxel any of stage 156's 2,592 segmentations labels (286,482 voxels, against 290,818). Box sizes come out close (GEO64 4,036–5,018 against 3,982–5,144), but the box numbers need not match the job's. The anatomical crops sit on the template's hippocampi and deep grey nuclei, which checks the grid mapping. `--exact` would use the cluster's `parcels.npz` if it is fetched.
