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
    alone will not. Stretch maps, or the bending learned inside the model, remain the route. *Superseded 14 Dec by the user's decision: no stretch maps and no warping in the model ("i dont want to use either"); stage 211 tests pretraining on far more scans instead.*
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
- **Amendment A1, 14 Dec 10:40, before any code for it and before any result of the rerun** (the user said "yes" to rerunning stage 199 with the normalization fix; stretch maps and warping are out of the method from 14 Dec, so this stage's question is now the main one).
  - **One change: TailCode's gauge is `"running"`** (warm.py's RunningGauge: a running mean and SD, updated only in training, applied the same way in training and at test), in place of the default BatchNorm gauge. The first run's reading named the BatchNorm gauge as the likely cause of its failed check: batch statistics in training, running ones at test, with the linear map to the targets fitted only on the first kind. Nothing else changes: network, targets, folds, inner validation, steps, augmentation, seeds, readout, the VENT check (.13), rule R199, the described items, the expectation (partly, DGM) and the limits.
  - The trainer gets a `--gauge batch|running` option, default `batch`, so the first run's command still means what it meant.
  - **Run 2** writes to `adni/stage199b/` (job `burden-s199b`); its files come back to `causal/stage199/run2/`. The first run's files stay as they are.
  - **One addition to the stand-in test, not to the rules:** after training on the stand-in's easy targets, the network's predictions in training mode and in evaluation mode must agree with the running gauge (largest difference under 5% of the predictions' SD). The same gap with the BatchNorm gauge is printed, to show whether the stand-in reproduces the first run's mismatch.
  - **Described, added:** each fold's training-mode batch loss beside its evaluation-mode inner loss (already in the curve), now read as the sign that the two modes agree.
  - If run 2 also fails the VENT check, the stage stops again without a verdict, and the cause is looked for before anything else is run.
- **A1 built 14 Dec 10:59.** Hashes: 1eeadc8d00c2 supervise199.py (adds `--gauge`, default `batch`; the first run's copy b4d36bcf5d00 stays on the cluster in `stage199/`); 02dbcfdd50a4 test_supervise199.py; 9f525e5f67cd job_s199b.sh; f26c2ad79c17 submit_s199b.sh; cb748a82d838 wait_s199b.sh; bdc90e3757a0 stage156_score.json (unchanged).
  - `test_supervise199.py` passes (`test_supervise199_a1.log`): readout, verdicts, images, end to end with `--gauge running` (the report and rules name the gauge), and the network learns the stand-in's easy targets with either gauge (held-out R² .83–.86 running, .94–.97 batch; needs .80).
  - **The modes check:** with the running gauge, predictions in training mode and in evaluation mode agree exactly (largest gap 0.0000 SD). With the BatchNorm gauge they differ by up to 0.86 SD. The stand-in reproduces the first run's suspected mismatch, and the fix removes it.
  - **The first A1 test run failed this check** (`test_supervise199_a1_run1.log`: 0.117 SD with the running gauge, 0.847 with BatchNorm). Its training-mode pass also made the 1% update a training step makes to the running averages, and the tail features (log1p(100·…) of rare values) magnify small changes. The backbone has no layer that acts differently by mode (GroupNorm only; its one training-mode branch is gradient checkpointing). The check now freezes the averages (momentum 0) on the copy it runs in training mode, so it compares how the two modes normalize. The 5% limit is unchanged.
  - **Run 2 submitted 14 Dec 11:00** as `burden-s199b` (one A100) with the user's OK ("yes" to rerunning stage 199 with the fix). The read-only checks passed first (`DRY=1`). Copied with checksums into `stage199b/`: supervise199.py (1eeadc8d00c2), job_s199b.sh (9f525e5f67cd), stage156_score.json (bdc90e3757a0). `wait_s199b.sh` watches it.
  - **Resubmitted 14 Dec 11:52 on any GPU type** (the user: "yes"). The first submission started on dgxa100-b at 11:02 and was preempted at 11:05 by another project's job: this project was over its 1-GPU quota. It then waited: every working A100 was full, and the job was limited to A100 nodes. That job was deleted and its watcher stopped. `submit_s199b.sh` (now 9699efed96ef) no longer asks for `--node-type A100`, so the V100 32 GB nodes can take it. The GPU type is not in the rules. The job and its inputs are unchanged (the cluster copies matched).
- **Amendment A2, 14 Dec 12:33, before any code for it and before any result of run 2 or run 3** (the user asked "wait why are we pooling instead of doing a dense readout?", then said "yes" to adding a dense-readout run on the CREATE cluster). Run 2 goes on unchanged.
  - **Why.** Runs 1 and 2 copy stage 131's model, pooling included: each feature averaged over the whole brain (plus tail means), then one 20-unit code. That tests the current model, not what the scans carry. Averaging over the brain throws away position, which small structures need. `models/dense_readout.py` keeps it, and on the synthetic data it passed where pooling failed (stage 172: D80 5 of 5, the pooled arm 0 of 5 on burden).
  - **Run 3: one change.** TailCode's pooling and head are replaced by `DenseReadout3d` on the same backbone map (64 channels, 24³ at 96³ input): two stride-2 convolutions (4³ kernel, GroupNorm, ReLU) to 6³, flattened (64 × 216 inputs) with no averaging (grid 6), then Linear (100) → LeakyReLU → Linear to the same 20 code units, then the same linear map to the 26 targets. About 1.9M readout weights, against the backbone's 0.47M. The code width (20) is unchanged, so runs 2 and 3 differ only in how the map reaches the code.
  - Everything else as written: backbone and its widened input, targets, folds, inner validation and state selection, steps, augmentation, seeds, optimizer, readout of the predictions, the VENT check (.13), rule R199, the described items.
  - The trainer gets `--readout pooled|dense`, default `pooled`, so runs 1 and 2 still mean what they meant. The dense head has no running statistics, so training and evaluation modes compute the same thing.
  - **Described, added:** run 3's reads beside run 2's, each with its own intervals (their predictions sit on different clusters, so there is no paired interval).
  - **Where:** CREATE (Slurm, partition `biomed_a100_gpu`, one A100 80 GB), the user said "yes". The job's inputs are copied from the Run:ai cluster to the user's CREATE scratch folder, beside the raw ADNI scans already there: the 2 mm bank (T1, residual, FLAIR, IDs, manifest), stage 156's work folder and the inputs that rebuild its subjects. Per-subject files and predictions stay on CREATE. Only `score.json`, `rules.txt` and the log come back, each checked for subject IDs. A copy that cannot go cluster to cluster is asked about first.
  - **Test additions:** the dense network learns the stand-in's easy targets (held-out R² at least .80), and its training-mode and evaluation-mode predictions agree.
  - **Expectation for run 3** (before any result; confidence low): **partly (DGM)**, and above run 2 for DGM and MTL. Dense keeps where things are. But it starts from random weights with about 730 training subjects per fold, so over-fitting may cap it.
  - **Limits, added:** 1.9M readout weights on about 730 subjects, held in check only by the inner validation's state selection and AdamW's default weight decay; a different GPU and cluster from run 2.
- **A2 built 14 Dec 12:43.** Hashes: e79372dd02f8 supervise199.py (adds `--readout`, default `pooled`; run 2 runs the A1 copy 1eeadc8d00c2 on Run:ai, unchanged); 42fbaa6d600c test_supervise199.py; 354bf94fb652 job_s199c.sh (Slurm); 8f37afccaf46 submit_s199c.sh; e31cdeec6e96 wait_s199c.sh.
  - `test_supervise199.py` passes (`test_supervise199_a2.log`): everything A1's passed, plus the dense readout end to end (the report and rules name it), learning the stand-in's easy targets (held-out R² .98–.99) and computing the same in both modes (gap 0.0000 SD). The stand-in flattens a 2³ grid (40³ input); the job flattens 6³.
  - **CREATE working copy**, `/scratch/users/k24058220/crl199`, laid out as the Run:ai repository:
    - code: 307 files (6.2 MB; `training`, `models`, `utils`, `data`, `eval`, the regional pilot's shim, the top-level modules including `warm.py` and `batch_price.py`, `reference/`, and stages 90, 156 and 179), copied from the Run:ai checkout, none holding an ID-like string;
    - inputs: 33 files (7.9 GB): the 2 mm bank (T1, residual, FLAIR, IDs, PCA bases, manifest, meta), stage 156's work inputs, and what rebuilds its subjects (stage 131's exports, stage 156's floors, stage 150's C32 and C64 exports, ae96, anchors, the FreeSurfer table). Streamed 14 Dec 12:39–12:40 from Run:ai to CREATE through the PC's memory, nothing written on the PC (the user said "yes it's ok"; the Run:ai head node cannot log in to CREATE, which asks for multi-factor approval).
    - Rebuilding stage 156's subjects reads the FLAIR bank and its PCA bases (`adni_anchors.image_scores`), so those came too.
  - **GPU:** CREATE's `biomed_a100_gpu` (A100 80 GB) was full. The job asks the general `gpu` partition for an A100, H200 or L40S, the repository's CREATE settings; idle L40S cards were there. The environment is `multiview-env` (torch 2.3.1, CUDA 12.1, scikit-learn 1.7.2, numpy 1.26.4).
  - **Run 3 submitted 14 Dec 12:59** on CREATE as Slurm job 39300075 (`s199c`, partition `gpu`), the user said "yes". The read-only checks passed first (`DRY=1`): all 33 inputs equal to Run:ai's by SHA-256, warm.py 69506dc92387, stage 156's modules, score179.py and dense_readout.py equal to the PC's. Copied with checksums into `stage199c/`: supervise199.py (e79372dd02f8), job_s199c.sh (354bf94fb652), stage156_score.json (bdc90e3757a0). `wait_s199c.sh` watches it; results to `causal/stage199/run3/`.
  - **14 Dec 13:13:** run 3 was still pending on `gpu` (reason Priority; 512 jobs waiting there, idle L40S cards held for others). The user asked about `biomed_a100_gpu`, so the pending job's partitions were changed to `gpu,biomed_a100_gpu` (`scontrol update`; 90 jobs waiting there, all its GPUs in use). It starts in whichever frees a GPU first. `job_s199c.sh`'s header still names `gpu` only.
- **Run 2 stopped 14 Dec 13:14 at fold 2 of 5, no verdict** (the user: "ok stop run 2"). Job deleted and watcher stopped. Nothing came back except the watcher's progress lines and these two fold summaries, read from the job log on Run:ai:
  - fold 0: kept step 1,750 of 4,000; held-out MTL −.03, DGM .00, VENT .05; the training subjects (evaluation mode) MTL .06, DGM .03, VENT .11;
  - fold 1: kept step 1,750; held-out MTL −.01, DGM −.02, VENT .03; the training subjects MTL .06, DGM .06, VENT .12.
  - The fix did what it should: the inner loss no longer swings (0.95–1.18 in every check, against 1.2–14.6 in run 1). But after step 1,750 the batch loss went on falling (to about 0.66) while the inner loss rose. The pooled network fits its training batches and does not carry that to new subjects. Both folds' held-out VENT (.05, .03) sat below the .13 check.
  - Two of five folds are not a rule reading. They are described here because they are why the run was stopped: run 3 (dense) asks the more useful question.
- **Run 3 also on Run:ai, 14 Dec 14:16, before any result of run 3** (the user: "okay actually can you also submit to runai because create seems to be very slow"; CREATE's job 39300075 had waited 75 minutes). The same run 3, a second copy: supervise199.py e79372dd02f8, `--readout dense`, the same inputs, folds, seeds and everything else in A2. Only the place differs: Run:ai job `burden-s199d`, one GPU of any type, files in `stage199d/` and `adni/stage199d/` there, results back to `causal/stage199/run3_runai/`; readout workers `--jobs 16` (CPU threads for the kernel readout; they do not change its numbers).
  - **Which copy counts:** the first to finish (DONE in its log) is run 3's reading. When one finishes, I ask the user whether to stop the other. If both finish, the second is described only, beside the first: the two differ by GPU type and GPU arithmetic, not by design.
  - **Submitted 14 Dec 14:16** with the read-only checks passed first (`DRY=1`). Copied with checksums into `stage199d/`: supervise199.py (e79372dd02f8), job_s199d.sh (845cd8e59d3c), stage156_score.json (bdc90e3757a0); submit_s199d.sh 535acc4cb5ef, wait_s199d.sh 8802b7afa928. Started 14:16 on a V100 32 GB; its module checks passed.
  - Run:ai at submission: the project is over its 1-GPU quota (another session's stages 202, 205 and 206 hold 7 GPUs and have 8 jobs pending), so this job is preemptible and may wait or be stopped. A preempted job restarts from the beginning.
- **Note, 14 Dec 15:50, post hoc to the rules but before run 3's result (no rule changes).** The own-part targets are built as stage 208's were: stage 156's `unique_parts` residualizes each column on the other groups' columns, cross-fitted with `KFold(5, shuffle=True, random_state=0)` (`crop_gate.residual`), the same five folds this stage trains and scores on. Stage 208 found that construction biases every R² down (its synthetic check: −.053 for a code with nothing beyond the table; −.019 when residualized inside each readout fold). Here the residualizer has 18–25 columns rather than 200, so the bias is probably smaller, but it is not measured. It hits stage 156's T1-component reads (.083, .137) the same way, so R199's gains compare like with like. The absolute own-part reads (runs 2 and 3, and the .13 VENT check) may be a few hundredths low.
- **Note, same time: what a "cannot" from run 3 would mean.** The rules' "What follows" says a "cannot" means "even labels do not get the network there". Runs 2 and 3 memorise their training subjects by step 500–750 (training-subject R² .3–.8 against held-out about 0). So run 3 is one supervised recipe at about 730 training subjects per fold, not an upper bound on what the network could represent. A "cannot" says that recipe at that n does not learn these parts; it does not say the 2 mm scans lack them.
  - **CREATE copy deleted 14 Dec 16:32, never started** (I recommended it, the user said "yes"). Job 39300075 had waited 3½ hours (reason Priority) and was cancelled while pending; its watcher was stopped first. The Run:ai copy (`burden-s199d`, fold 4 of 5 at 16:30) is run 3's reading.
- **Run 3 read 14 Dec 16:53** (the Run:ai copy, `burden-s199d`, one V100, 14:16–16:47; dense readout, amendment A2). No subject ID in `score.json`, `rules.txt` or the log; copied to `run3_runai/`.
  - **Check passes:** VENT's own part reads .244 [.211, .276] out of fold (needs .13).
  - **R199: IT CANNOT.**
    - MT-MTL: the trained network reads −.032 [−.065, +.001] against the T1 components' .083: gain −.116 [−.148, −.082].
    - DG-DGM: +.027 [−.008, +.058] against .137: gain −.110 [−.145, −.079].
    - Both read less than the T1 crop components, not more.
  - **It memorises.** Every fold kept an early state (step 500, 500, 750, 750 and 2,000 of 4,000). On its training subjects it reads MTL .32–.79, DGM .50–.89 and VENT .65–.94; on its held-out fold, MTL −.14 to +.03, DGM .00 to .07 and VENT .20 to .32.
  - **Per structure** (own parts, out of fold): hippocampus .00 and −.02; amygdala .08 and .13 (left, right); entorhinal and parahippocampal −.11 to +.03; thalamus .04 and .05; caudate .03 and .02; putamen .05 and .06; pallidum −.02 and .00. Ventricles: lateral .27 and .27, third .14, fourth .53, inferior lateral −.04 and .04.
  - **Against the expectation** (partly, DGM; above run 2): wrong for DGM. DGM is above run 2's two folds (.00, −.02) by only about .03. VENT is far above (.24 against .05 and .03), so keeping position helps the large structure.
  - **Beside stage 179's label-free dense parcel code** (128 units: VENT .32–.35, MTL .04–.05, DGM .01–.03): trained on the answers, this network reads no more of MTL or DGM.
  - **What follows**, read with the note of 15:50: this is one supervised recipe at about 730 training subjects per fold, and it memorises, so it is not an upper bound on what the network could represent. What it does say: trained directly on FreeSurfer's own parts, stage 131's backbone does not learn the MTL or DGM parts from 2 mm T1 at this sample size, and reads them less well than the plain T1 components of an anatomical crop. The objective is not the only thing missing, so changing the label-free objective alone is unlikely to help. The rules' next step (stretch maps or learned warps) is superseded by the user's decision; stage 211 tests pretraining on far more scans instead.
  - The own-part construction note (15:50) applies: absolute reads may be a few hundredths low; the gains compare like with like.
