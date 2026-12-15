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
- **Built 14 Dec 10:21, before any ADNI data was touched.** Hashes: 3a03b55a122b score203.py; 431da98f33c7 test_score203.py; b0e8896c00dc job_s203.sh; 9a915b71d919 submit_s203.sh; e0b9caf33e8d wait_s203.sh. The parity values are read from stage 200's `score.json` (ea369678c36f) on the cluster, which the submit script checks equals the PC's copy.
  - `test_score203.py` passes (`test_score203.log`) with no ADNI data:
    - **Helpers:** the scaled kernel readout at scale 1 is `kernel_r2` exactly, and its group reads on a 64-wide block are `read_crop`'s; `geometric_seed` at seed 156 is stage 156's `geometric`; identical grids are flagged; every set has the rules' width (704, 1,536, 704, 1,536, 512); R203's verdicts fall on either side of .05.
    - **End to end** on stage 200's stand-in builder (112 fake subjects, 40³ grid), with stage 200's own scorer run first for the parity reads. Every check passes, every part of the report prints, with no ID-like string. The stand-in's three 64-box grids agree at adjusted Rand index .42–.46. The reads at n = 112 mean nothing.
    - **The parity check bites:** with stage 200's GEO64_35 read moved by .1, the job stops before reading the sets.
  - The first run (`test_score203_run1_timeout.log`) was stopped by my 30-minute time limit while stage 200's stand-in scorer was still reading. No failure. The rerun took 42 minutes.
  - **Timing at the real size** (random data, one thread, PC busy): one kernel read takes 12 s at 512 features and 16 s at 1,536; a linear read takes 1–2 s. The job makes 370 kernel and 370 linear reads over 30 workers, about 5 minutes. With the k-means and the stretch features (about 30 minutes in stage 200), about an hour in all.
  - **Seen in the timing, not a result:** on random data with a signal in 5 features, the kernel read .66 among 512 features and .29 among 1,536. That is the dilution the rules name. The linear read is reported beside it for this reason.
- **Submitted 14 Dec 10:24** as `burden-s203` (32 CPU cores) with the user's OK ("yes", to the read-only checks and the submission). The read-only checks passed first (`DRY=1`). Copied with checksums: score203.py (3a03b55a122b), job_s203.sh (b0e8896c00dc). `wait_s203.sh` watches it.
- **Withdrawn 14 Dec 10:39, no result read.** The user said "i dont understand why you are so hung up on stretch maps or warping. i dont want to use either", so the learned-warp model this stage was choosing a layout for is dropped. With the user's OK ("yes") the job was deleted while it was reading the sets. It had passed every check: subjects rebuilt; the three 64-box grids differ (adjusted Rand index .44); stage 200's GEO64_35 and GEO64_03 reads recomputed within .02. R203 gives no verdict. Nothing came back from the cluster except the watcher's progress lines.
