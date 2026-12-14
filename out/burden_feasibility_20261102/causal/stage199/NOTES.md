# Stage 199: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 199: on ADNI, can stage 131's 2 mm encoder read the medial temporal and deep grey own parts when it is trained with them as labels? (one GPU job; rules written 13 Dec 17:40, before any of its code and before any result; the user asked "There has to be a way to improve the model without stretch maps", I proposed this test first, and the user said "Ok")

- **Why.**
  - The label-free codes and the T1 crop components read MTL's own part at .08 and DGM's at .14 (stage 156). Stretch
    maps read .17 and .39 through the same readout (stage 197). Two segmenters agree at .32 and .51 (stage 191).
  - Changing the objective can only help if the network can compute this anatomy from rigid 2 mm scans at all. A
    network trained with the answers is the most it can do. If even that stays near .08 and .14, no label-free
    objective will get further on these inputs. If it reads clearly more, the network can, and the objective is what
    misses it.
  - This is a diagnostic with labels. It is never the method.
- **Subjects and targets.**
  - Stage 156's 1,019 subjects and its FreeSurfer table, rebuilt exactly (stage 179's `subjects_156`, as stage 198).
  - Targets: the own parts of the MTL (12 columns), DGM (8) and VENT (6) groups, from stage 156's `unique_parts`
    (each column minus its cross-fitted prediction from every other group's columns), computed once on all 1,019 as
    stage 156 does. VENT is the control.
- **Network** (stage 131's 2 mm 20-unit recipe, T1 view only):
  - warm.py's backbone (`T.build_encoder` on warm.py's `run_args()`), widened for the normative residual channel
    (`widen_input`), the T1 backbone only.
  - TailCode pooling (`interior_cells` of the bank, the recipe's tail thresholds and batch gauge), its head widened
    to the recipe's 20 code units. The code is the head's first 20 outputs.
  - A linear map from the 20 code units to the 26 targets. No other path from the image to the targets.
  - Input: each subject's 2 mm T1 (`t1`) and its normative residual (`t1_res`), from `adni/bank_n4_96`, any split.
- **Training, per fold.**
  - Folds: `KFold(5, shuffle=True, random_state=0)` over the 1,019 rows in `subjects_156` order (the folds of stage
    156's readout).
  - Within each training fold, 10% of subjects (seed 199) are an inner validation set; the rest train.
  - Each target column is standardized on the fold's training subjects. Loss: mean squared error, each group's columns
    weighted so the three groups count equally.
  - The recipe's optimizer (AdamW, learning rate 1e-4), gradient clip (2.0), batch size (32, drawn uniformly from the
    training subjects), and augmentation (shifts up to 3 voxels and rotations up to 3° about each axis). Model seed 42.
  - Up to 4,000 steps. Every 250 steps the inner-validation loss is computed without augmentation, and the state with
    the lowest one is kept. That state predicts the held-out fold, without augmentation.
- **Readout.** Out-of-fold predictions for all 1,019 subjects. Per column, R² = 1 − Σ(t − p)² / Σ(t − t̄)² on the own
  part t. Per group, the mean of its columns' R² weighted by their variances, as stage 156's `read_crop`.
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - **the network trains:** VENT's own part reads at least .13 out of fold (the V crop's T1 components read .13).
- **Rule R199** (T1). For each own pair, gain = the trained network's read − the T1 crop components' read (stage 156's
  score.json: MT–MTL .083, DG–DGM .137).
  - A pair **reads more** when its gain is at least .05 (stages 179, 190, 197 and 198's line for a gain).
  - **The network can read this anatomy:** both pairs read more.
  - **Partly:** one does (named).
  - **It cannot:** neither does.
- **Described:**
  - every column's out-of-fold R² (each hippocampus, amygdala, thalamus and so on), VENT's read;
  - 95% intervals from 1,000 subject resamples of the out-of-fold predictions, for each group's read and gain (the
    component reads held fixed);
  - each fold's kept step and its training-subject R², to show over- or under-fitting;
  - beside stage 197's stretch maps (.17, .39) and stage 191's two-segmenter references (.32, .51).
- **What follows.**
  - **Can, or partly:** the network can compute this anatomy from rigid 2 mm scans; the label-free objective is what
    misses it. Objective changes become worth a GPU run: each view scaled by its own random amount (overall size then
    useless for matching the views), and a term that rewards T1's own detail. The user decides.
  - **Cannot:** with these inputs and this much data, even labels do not get the network there, so objective changes
    alone will not. Stretch maps, or the bending learned inside the model, remain the route.
- **Expectation** (before any result; confidence low): **partly (DGM).** The deep grey nuclei border white matter with
  visible edges. The hippocampus borders the amygdala and cortex, which look the same at 2 mm.
- **Limits (before any result):**
  - One seed, T1 only, a 20-unit code (the label-free code's width), at most 4,000 steps.
  - About 730 training subjects per fold. With more labelled subjects the network might read more, so "cannot" means
    "not at this size".
  - The own parts are themselves estimates (cross-fitted residuals), as in every stage that reads them.
  - The intervals resample subjects, not seeds or folds.
- **Run and data.**
  - One Run:ai GPU job (`burden-s199`), submitted only with the user's OK after the build.
  - Per-subject predictions stay on the cluster (`adni/stage199/`). Only `score.json`, `rules.txt` and the log come
    back, each checked for subject IDs.
  - `main()` returns nothing, so the job exits 0 (stages 197 and 198's crash loop).
  - Files go under `causal/stage199/`.
- **Built 13 Dec 19:53, before any ADNI data was touched.** Hashes: b4d36bcf5d00 supervise199.py; 70ff3ea7eaf0 test_supervise199.py; bdea6add0100 job_s199.sh; 95e33e6dad9a submit_s199.sh; 178af28cf8b1 wait_s199.sh; bdc90e3757a0 stage156_score.json (stage 156's score.json, unchanged).
  - `test_supervise199.py` passes (`test_supervise199.log`) with no ADNI data, on a PC copy of the cluster's warm.py (69506dc92387):
    - **Readout:** column R² equals `kernel_r2`'s formula; group reads weight columns as `read_crop` does.
    - **Verdicts:** pass on either side of the .05 gain.
    - **Images:** each subject's T1 and residual land in its own row, whatever its split.
    - **End to end** on stage 197's stand-in builder (112 fake subjects, 40 steps): targets rebuild exactly, every part of the report prints, no ID-like string. The reads mean nothing (the stand-in's own parts are sub-voxel by design).
    - **The network learns:** three targets read straight off the stand-in images (brain voxels, bright and dark voxel sums) reach held-out R² .96, .94 and .97 in one fold within 400 steps (needs .80).
  - Two earlier runs failed, and the test changed after each:
    - **Run 1** asserted that 40 steps lower the batch loss; it did not. The stand-in's own parts turned out unlearnable (training R² .04 after 400 steps), while easy image targets reach .94–.97. The assertion was replaced by the "network learns" test.
    - **Run 2** (`test_supervise199_run2.log`) failed the warm.py hash check: `test_score197.py` puts the repository's own warm.py (24d2c6355401) first on `sys.path`. The test now imports warm before `test_score197`. The job is unaffected: its PYTHONPATH has no stage197 entry, and `job_s199.sh` asserts the module's path and hash before training.
- **Submitted 13 Dec 21:39** as `burden-s199` (one A100) with the user's OK ("Sure", after the cluster login was renewed: "I've logged in"). The read-only checks passed first (`DRY=1`). Copied with checksums: supervise199.py (b4d36bcf5d00), job_s199.sh (bdea6add0100), stage156_score.json (bdc90e3757a0). `wait_s199.sh` watches it.
- **Reading, 13 Dec 23:41 (job finished 23:39; `score.json`, `rules.txt` and the log came back with no subject ID).**
  - **Verdict: stopped on a check. R199 gives no verdict.** The "network trains" check failed: VENT's own part reads
    −.09 out of fold (needs .13). MTL reads −.12 and DGM −.19. All three are below zero: worse than predicting the
    mean. The stage does not answer its question.
  - Stage 156's subjects and targets rebuilt exactly (the job got past that check).
  - **What training did, per fold** (batch loss on augmented training batches in training mode; inner loss on the
    inner-validation subjects in evaluation mode; 1.0 is about what predicting the mean scores):
    - The batch loss fell steadily in every fold, from about 1.0 to .31–.34 by step 4,000.
    - The inner loss was never clearly below 1.0 (best 1.05–1.21). After step 250 to 750 it swung between 1.2 and
      14.6 from one check to the next.
    - The kept steps were 750, 3000, 750, 250 and 250. Four folds kept a state from before the batch loss had moved.
    - Scored in evaluation mode, the training subjects themselves read about zero or below in those four folds. In
      fold 1 (step 3,000) they read MTL .08, DGM .12, VENT .30, while that step's batch loss was .52.
  - **Likely cause (not verified):** the network computes differently in training and evaluation mode. TailCode's
    default gauge is a BatchNorm: each batch's own statistics in training, running averages in evaluation (warm.py's
    `--gauge running` help names this difference). The backbone uses GroupNorm, which has no such difference. The
    linear map to the targets is fitted only on batch-normalized codes and then applied to running-normalized ones.
    Stage 131's label-free runs refit their readouts on the exported codes, so the difference did not matter there.
    Smooth batch losses next to inner losses that swing tenfold fit this. Plain over-fitting would make the inner loss
    rise smoothly, and would not leave the training subjects themselves near zero. Over-fitting may still add to it.
  - The stand-in test did not catch it: there the targets were large image sums, which read .94–.97 whatever the
    normalization's small errors.
  - **Expectation** (partly, DGM): not tested.
  - **What follows.** Nothing is learned about the anatomy from this run. A rerun with TailCode's `gauge="running"`
    (the same normalization in training and evaluation) would test the question as written. It needs a dated
    amendment here first and the user's OK. A stand-in check that training-mode and evaluation-mode predictions agree
    would go into the test. The user decides.
