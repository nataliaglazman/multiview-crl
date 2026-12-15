# Stage 212: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 212: on ADNI, do parcels learned from the T1 scans themselves (no labels, no warping) read the medial temporal and deep grey own parts better than grid boxes of the same number, and as well as the anatomical masks? (no training; one CPU job; rules written 14 Dec 19:51, before any of its code and before any result; the user asked "so how do improve the parcel idea?", then said "Let's try that")

- **Why.**
  - Stage 200 read the T1 intensities through grid boxes (k-means on coordinates), best box per group, own parts:
    8 boxes MTL .034, DGM .048; 16 boxes .066, .032; 64 boxes .057, .132. The anatomical masks read MTL .083 (MT) and
    DGM .137 (DG).
  - Where the 64-box reads come from (this session, from stage 156's domain and crops; aggregates only):
    - the two best deep-grey boxes sit on the left and right striatum (GEO64_35 .132, GEO64_62 .108);
    - the box holding most of the thalamus (GEO64_46, 32% of DG) also holds ventricle and cerebellum, and reads .029;
    - the medial temporal crop is spread over four or more boxes, at most 25% in one; the best reads .057.
  - Plain explanation: a box mixes structures and cuts thin ones, so parcels that follow the anatomy should read
    more. They must come without labels (agnostic parcels only; FreeSurfer only scores) and without warps (no stretch
    maps).
  - A second plain explanation for the 64-box gain: the best of many parcels is favoured by chance. Stage 200's
    selection null (subjects shuffled) read about zero, but that null has no signal anywhere. When several parcels
    carry some signal, the best one's read is lifted. Here the rule's read picks the parcel on training folds only.
- **Parcels**, all on stage 156's domain (290,818 voxels at 2 mm; `adni/stage156/work/parcels.npz`). Each set
  divides the whole domain.
  - **GEO (boxes):** stage 156's `geometric` (k-means on the voxels' coordinates, seed 156) with k = 64 (stage 200's
    GEO64), 128 and 256.
  - **WARD (learned):** Ward clustering of the domain's voxels.
    - It joins only neighbouring voxels (6-connectivity). The domain's small islands are joined by scikit-learn's
      completion.
    - Each voxel is described by its T1 values over the bank's training-split subjects, centred and scaled per voxel.
      Voxels therefore group by how they rise and fall together across subjects, not by brightness.
    - One tree, cut at 64, 128 and 256.
    - No labels, templates or warps. It is fitted on training-split scans only, as stage 156's components are.
  - **TIS64 (described):** each GEO64 box split by tissue. The training subjects' mean T1 is sorted into three classes
    by k-means on its values in the domain (dark, middle, bright: about fluid, grey and white; seed 212).
  - Parcels under 256 voxels are not read; they are listed.
- **Features and readout,** as stages 200 and 211:
  - each parcel's T1 voxels from `adni/bank_n4_96` go to stage 156's `pcs`: 64 components, fitted on the training
    split and applied to stage 156's 1,019 subjects;
  - then stage 156's readout: crop_gate's cross-fitted kernel ridge (its five folds, its inner grid search, per-column
    R², columns weighted by variance within a group);
  - groups VENT, MTL and DGM, raw measures and own parts. Stage 156's subjects and targets are rebuilt exactly (stage
    179's `subjects_156`);
  - the readout is computed with one eigendecomposition per kernel width and fold. The algebra is exact and much
    faster, so about 1,500 parcel reads fit in one job. The checks below tie it to the original.
- **The rule's read: the parcel chosen on the training folds.**
  - In each of the readout's five folds, every parcel of a family is scored on the four training folds only: its
    inner grid search's best mean R², columns weighted as above.
  - The top parcel predicts the held-out fold. The five held-out folds together give the family's read.
  - A family is one kind at all three sizes (GEO: up to 448 parcels; WARD: up to 448), so the size is chosen the same
    way as the place.
  - The plain best parcel of each set (as stages 200 and 211) is described.
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - `geometric(domain, 16)` reproduces stage 156's GEO16 voxel for voxel;
  - **the fast readout equals the original:**
    - on stage 156's anatomical T1 components (MT, DG, V), every column's R² (VENT, MTL, DGM; raw and own) lies
      within .001 of crop_gate's `kernel_r2`, run in the same job;
    - MT-MTL and DG-DGM lie within .005 of stage 156's `score.json` (.0832, .1372);
  - **GEO64 reproduces stage 200:** every GEO64 parcel's T1 reads (VENT, MTL, DGM; raw and own) lie within .002 of
    stage 200's `score.json`;
  - **the learned parcels see the scans:** WARD's chosen-parcel read of VENT's raw measures is at least .50 (boxes read
    .64 in stage 200);
  - each WARD cut has exactly k parcels and covers the domain;
  - every feature is finite.
- **Rule R212** (own parts of MTL and DGM; each family's chosen-on-training-folds read):
  - **Learned parcels beat boxes** for a group when WARD reads at least .02 more than GEO and the 95% interval of the
    difference (1,000 subject resamples, paired) lies above zero.
  - **They reach the mask** when WARD reads at least the anatomical mask's T1 read minus .02 (MTL at least .063; DGM
    at least .117).
  - **Verdict per group:**
    - "learned parcels beat boxes and reach the mask";
    - "beat boxes, short of the mask";
    - "no better than boxes" (with "both reach the mask" when GEO reaches it too);
    - "worse than boxes", when WARD reads at least .02 less and the interval lies below zero.
- **Noise, before the rules.**
  - Paired differences at n = 1,019: stage 211's paired gains had 95% intervals about ±.016 wide. A .02 gain with
    the interval above zero is about the smallest this can see.
  - Selection: the rule's reads choose on training folds, so neither family is favoured by its number of parcels.
    The mask has no selection. A selection null is measured again (below).
  - Own parts are built on the same folds as the readout (stage 208), so absolute reads are a few hundredths low.
    Comparisons are like for like.
- **Described:**
  - per set (GEO64, GEO128, GEO256, WARD64, WARD128, WARD256, TIS64): its chosen-on-training-folds read and its plain
    best parcel (name, size, read), raw and own, every group;
  - which parcel each fold chose, its size, and how much of the anatomical crops MT, DG and V it holds (share of the
    crop's voxels; share of the parcel). Used only to describe, never to choose;
  - **a selection null:** WARD's features with the subjects shuffled once (seed 212), chosen the same way;
  - 95% intervals (1,000 subject resamples, seed 212): each family's read, WARD − GEO, WARD − mask;
  - parcel sizes per set. The parcel maps themselves (one label per voxel; aggregates, no subject's values) come back
    to the PC for figures.
- **What follows.**
  - **Beat boxes and reach the mask (either group):** use the learned parcels to pool our own encoders' feature maps,
    label-free (rules first; the user decides).
  - **Beat boxes, short of the mask:** the parcel maps show what is captured and what is cut. Finer cuts or other
    voxel descriptions next (the user decides).
  - **No better than boxes:** the box count is the lever. The GEO family's chosen sizes say which count to use.
- **Run.** One CPU-only Run:ai job (32 CPUs, 64–128 GB), about an hour, submitted only with the user's OK. Only
  `score.json`, `rules.txt`, the log and the parcel maps come back, each checked for a subject ID.

#### Stage 212 built and stand-in tested (14 Dec 20:24, this session; not submitted: needs the user's OK)

- **Files:** `score212.py` (7f2c4d3fe3f9), `test_score212.py` (299b89de5365), `job_s212.sh` (a218ff9c285a),
  `submit_s212.sh` (7f799ae7511c), `wait_s212.sh` (93890ee20326); `stage156_score.json` and `stage200_score.json`
  are byte-for-byte copies of those stages' aggregate reports.
- **`test_score212.log` passes** (run with every library on one thread, as the cluster job runs):
  - the fast readout equals crop_gate's `kernel_r2` column by column on five targets, from strong signal to pure
    noise (largest prediction difference 4e-17);
  - the tree cut gives scikit-learn's Ward clusters at 2, 5, 17 and 40, an island included;
  - end to end on stage 197's stand-ins (n = 112; the reads mean nothing): every check passes (fast readout against
    `kernel_r2` on 156 columns, 2e-15; GEO64 against a stage 200 report made by stage 156's own readout, 2e-10);
  - the checks bite: a changed GEO16 label, a stage 200 read moved by .01 and a wrong ridge each stop the job.
- **Selection at the real n (stand-in parcels, n = 1,019):** ten parcels share one signal, thirty carry none.
  - The ten read .077 on average. The plain best of the forty reads .114, lifted .04 by the choice alone.
  - The parcel chosen on training folds reads .084. The best empty parcel reads .006.
  - So best-of-many reads like stage 200's (GEO64 DGM .132, best of 64) may be lifted by a few hundredths when
    several parcels carry signal. This stage measures GEO64's chosen read directly.
- **Time and memory, measured on the PC:**
  - Ward on the real domain's size (290,818 voxels × 1,100 stand-in subjects) takes 5 minutes and 7 GB;
  - k-means boxes at 128 and 256 take 83 s and 249 s on one thread, sizes 1,888–2,511 and 989–1,295 voxels;
  - one parcel's reads (52 targets, n = 1,019) take about 6 s, against about 10 minutes for the original column by
    column.
  - The job should take about half an hour.
- **To watch:** on the stand-ins Ward made very uneven parcels (64 parcels of 28–4,797 voxels; 75 of 256 under 8
  voxels). The stand-in images are smooth fakes, so this says little about real scans. The job reports every set's
  sizes, and parcels under 256 voxels are not read (rules).

#### Stage 212 submitted (14 Dec 20:37, this session; the user chose "Check and submit")

- The read-only checks passed (dry run, then again before copying). Copied with checksums into the cluster's
  `stage212/`: `score212.py`, `job_s212.sh`, `stage156_score.json`, `stage200_score.json`. No ADNI data moved.
- Submitted 20:37 as `burden-s212` (CPU only: 32 CPUs, 64–128 GB). `wait_s212.sh` polls every 5 minutes and
  copies back `score.json`, `rules.txt`, `parcels212.npz` and the log, each checked for a subject ID.

#### Stage 212 read (14 Dec 20:58; `burden-s212` ran 20:37–20:52)

- **Checks passed:**
  - subjects rebuilt; GEO16 reproduces stage 156's;
  - the fast readout equals `kernel_r2` on 156 columns (largest difference 7e-15); the masks recompute (.0832,
    .1372); GEO64 reproduces stage 200 (3e-5);
  - WARD's VENT raw read is .66 (need .50);
  - no subject ID in `score.json`, `rules.txt` or the log.
- **R212: MTL: no better than boxes (both reach the mask); DGM: worse than boxes.** Own parts, each family's read
  chosen on training folds:

  | Group | Boxes (GEO) | Learned (WARD) | WARD − GEO | Mask |
  |---|---|---|---|---|
  | MTL | .094 [.077, .109] | .082 [.064, .099] | −.012 [−.029, +.004] | .083 |
  | DGM | .136 [.113, .156] | .075 [.054, .092] | −.061 [−.083, −.039] | .137 |

- **Size is the lever.** Both groups chose a 256-box parcel in every fold:
  - **MTL:** GEO256_214, 1,170 voxels centred at (−21, −16, −20) mm, the left hippocampus and amygdala. Half the box
    is the MT crop, and it holds 29% of the crop.
  - **DGM:** GEO256_121, 1,271 voxels centred at (23, 1, 7) mm, the right putamen and pallidum. 42% of the box is DG,
    and it holds 15% of the crop.
  - Chosen reads by box count (own parts, MTL / DGM): 64 boxes .057 / .114; 128 .067 / .107; 256 .094 / .136.
- **Learned parcels did not help.**
  - Ward's parcels were very uneven: 64 parcels of 277–30,095 voxels. The largest is centred near the midline and
    holds a third of the MT crop.
  - Its deep-grey parcels were purer than the boxes (49–61% DG, against 42%) but read less (.075).
  - One plain explanation, not tested: a structure's size shows at its edge. Parcels that follow co-variation cut
    along the edges, while boxes straddle them.
  - The tissue-split boxes (TIS64) read like GEO64 (.057, .113).
- **Selection was real.**
  - Stage 200's best of 64 boxes read DGM .132; chosen on training folds the 64 boxes read .114.
  - The plain best of 256 reads .146 (GEO256_028); chosen, .136.
  - The selection null reads about zero (−.016 to −.003).
- **What follows (the rules):** "no better than boxes", so the box count is the lever. 256 boxes (about 9 cm³ each),
  label-free, read both own parts from plain T1 at the anatomical masks' level. Next, rules first and the user
  decides: pool our encoders' maps within the same 256 boxes, with these reads as the bar.
