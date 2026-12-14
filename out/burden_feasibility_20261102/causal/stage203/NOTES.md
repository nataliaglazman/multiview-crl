# Stage 203: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 203: on ADNI, do stage 197's stretch maps read the medial temporal and deep grey own parts better when several grids are read together than when one 64-box grid is read alone at the same width? (no training; one CPU job; rules written 14 Dec 09:05, before any of its code and before any result; the user asked "What about combining the different resolutions of parcels somehow in one training?", I proposed this readout-only check first, and the user said "Yes sure")

- **Why.**
  - Stage 200: different own parts read best from different grid sizes (best parcel, stretch maps, GEO8 / GEO16 /
    GEO64): DGM .22 / .29 / .35, VENT .26 / .31 / .28, GLOBAL .18 / .19 / .17, MTL .10 / .10 / .11.
  - A model that pools its code over several grid sizes at once (a spatial pyramid) would not have to choose one. But
    a big box's average is the average of its small boxes, so pooling at several sizes adds nothing by itself. A gain
    has to come from summaries that differ by scale.
  - The hippocampus is thin and curved, and one 64-box grid cuts it across boxes. Several grids drawn differently put
    the cuts in different places. On the PC's approximate domain, k-means with seeds 156, 157 and 158 gives 64-box
    grids that agree only partly (adjusted Rand index .52–.57).
  - This check uses fixed features and no training. If neither combination reads more here, building it into a
    trained model is not worth it.
- **Maps:** stage 197b's stretch maps (`adni/stage197b/maps`), unchanged, as stage 200.
- **Grids** (no labels in any):
  - **GEO8, GEO16:** stage 156's (`adni/stage156/work/parcels.npz`).
  - **GEO64:** stage 200's (`geometric(domain, 64)`, k-means seed 156).
  - **GEO64b, GEO64c:** the same k-means on the same domain with seeds 157 and 158.
- **Features.** For each box, its stretch-map voxels reduced by stage 156's `pcs` (fitted on the training subjects'
  maps, applied to stage 156's 1,019 subjects), keeping the first m components (the largest).
- **Sets**, each read as one block of features:
  - **P (pyramid):** GEO8 + GEO16 + GEO64, m = 8 per box: 88 boxes, 704 features.
  - **S (several grids):** GEO64 + GEO64b + GEO64c, m = 8 per box: 192 boxes, 1,536 features.
  - **W704:** GEO64 alone, m = 11 per box: 704 features, P's width.
  - **W1536:** GEO64 alone, m = 24 per box: 1,536 features, S's width.
  - **G512 (described):** GEO64 alone, m = 8 per box: 512 features.
- **Readout.** Stage 156's cross-fitted kernel ridge (`kernel_r2`'s folds, inner search and R²) for every FreeSurfer
  column's raw value and own part, grouped as `read_crop` does (columns weighted by their variance).
  - **One change, needed by the width:** the kernel's width grid (γ from .003 to 1) was set for 64 features. With
    d features the typical squared distance between standardized subjects grows as d, so the grid is multiplied by
    64 / d. At 64 features it is stage 156's grid unchanged.
  - The out-of-fold predictions are kept (in memory only), so the gains get intervals.
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - `geometric(domain, 8)` and `geometric(domain, 16)` reproduce `parcels.npz`'s GEO8 and GEO16 voxel for voxel;
  - the maps hold the bank's subjects in the bank's order, and every map is finite in every box;
  - **stage 200's reads recompute:** GEO64_35's DGM own part and GEO64_03's MTL own part, from 64 components with
    stage 156's readout, within .02 of stage 200's `score.json` (.353 and .112). This checks the maps, the GEO64
    labels and their numbering, and the features;
  - **the three 64-box grids differ:** each pair's adjusted Rand index is below .9. Otherwise S is one grid three
    times.
- **Rule R203** (own parts of MTL and DGM, kernel readout):
  - **The pyramid helps** a group when P reads its own part at least .05 above W704.
  - **Several grids help** a group when S reads its own part at least .05 above W1536.
  - Each gives its own verdict: **helps (MTL, DGM)**, **helps (MTL)** or **helps (DGM)**, or **does not**.
- **Described:**
  - every set's raw and own-part reads for every group;
  - 95% intervals for each rule gain from 1,000 subject resamples of the out-of-fold predictions (folds and fits held
    fixed);
  - G512 against stage 200's best single parcels (MTL .11, DGM .35): whether reading every box together loses or
    keeps what the best box reads;
  - every set read with a linear ridge (the same outer folds, ridge strength chosen inside each training fold).
    A kernel over many features weighs them all alike, so a signal in a few boxes can be drowned. A linear readout
    can weight the boxes. Described only, as the readout rule says (non-linear rule, linear described);
  - beside stage 197's anatomical-crop stretch reads (.17, .39) and stage 191's two-segmenter references (.32, .51).
- **What follows.**
  - **Either helps:** the learned-warp model pools its code that way, nested grids for a pyramid, written into its
    rules. The user decides.
  - **Neither helps:** one 64-box grid at that width does as well. The learned-warp model uses one grid. MTL then
    needs boxes that move with the warp or are learned, not more fixed grids.
- **Expectation** (before any result; confidence low): **neither helps.** More components per box should carry what
  a coarser box's components carry. For MTL, two more grids may help a little, but less than .05.
- **Limits (before any result):**
  - One registration (stage 197's), one template, as stage 200.
  - GEO8, GEO16 and GEO64 are not nested. A trained pyramid would nest them; for a fixed readout it should matter
    little.
  - m = 8 components per box. Widths are matched, but not how the components are spread over boxes.
  - The kernel's width grid scaled with the width, as above. A kernel over many features may still drown a sparse
    signal; the linear read is reported beside it for this reason.
  - Fixed features from a fixed registration, not a trained code.
  - The intervals resample subjects, not folds or seeds.
- **Run and data.**
  - One CPU-only Run:ai job (`burden-s203`, 32 cores, 64–128 GB), submitted only with the user's OK after the build.
  - Per-subject maps, features and predictions stay on the cluster. Only `score.json`, `rules.txt` and the log come
    back, each checked for subject IDs.
  - `main()` returns nothing, and the job script always exits 0 (stages 197 and 198's crash loop).
  - Files go under `causal/stage203/`.
