### Stage 180: at 1 mm, does the contrastive code's lead on lesion load's own part survive a wider autoencoder? (stage 157's 1 mm autoencoder trained at 64 units, against stage 157's 20-unit 1 mm codes; rules written 11 Dec about 08:10, before this stage's code exists and before any result; the user said "Yes, write rules" to "Write rules for a 64-unit 1 mm autoencoder run?")

- **Why.**
  - At 1 mm and 20 units, the largest gap between the objectives on ADNI is the own part (k = 5) of FreeSurfer's
    T1 hypointensity (ST128SV).
    - The contrastive codes read it at .29 and .19 in the FLAIR view, and .29 and .10 in the T1 view (seeds 1 and 2).
    - All three 20-unit autoencoders read about .02 in both views (stage 157's post-hoc look; stage 177's V3, single
      views, which stage 177's readout defect does not touch).
    - The 1 mm FLAIR image reads .30.
  - That is the synthetic pattern (stage 123: the autoencoder drops burden's own part). But at 2 mm, stage 175 found
    that width moves the autoencoder.
    - Its FLAIR own part went from .01 at 20 units to .16 at 64, read at full width (contrastive .10 → .20).
    - Through each code's top 20 components it went only to .07 (contrastive .16).
  - A 1 mm scan has 8 times the voxels of a 2 mm one, so a 20-unit 1 mm autoencoder is squeezed harder. If the lead is
    a width effect, a 64-unit autoencoder should close much of it.
  - No 64-unit 1 mm contrastive code is trained (about 38 A100 hours per seed on CREATE). If a 64-unit autoencoder
    still falls short of the 20-unit contrastive codes, the lead is not width. If it catches up, who leads at matched
    width is a later question, for the user.
- **The readout must not charge for width** (found 11 Dec while reading stage 175; a simulation at stage 175's split,
  no ADNI data: `readout_sim.py`, `readout_sim2.py`, results in `readout_sim.txt`).
  - Stage 105's kernel (`panel_check.LooKernel`) starts with unpenalized least squares. A target with true R² .20,
    carried by 3 columns, reads .150 with 20 columns, .054 with 64 (44 pure-noise columns added) and −1.87 with 512.
  - With ridge first (stage 177's K′) it reads .151, .079 and −.015. Widening the kernel's penalty grid does not
    remove the gap.
  - So either readout charges a 64-unit code about .07–.10 against a 20-unit one, for its columns alone.
  - **Here every code is read at 64 columns.** Each 20-unit code is padded with 44 columns of independent standard
    normal noise.
    - Three draws (seeds 0, 1 and 2). Within a draw, one noise matrix pads every 20-unit code.
    - Each measure's R², and each of its resamples, is averaged over the draws.
    - A 64-unit code and a padded 20-unit code then pay the same price for their columns.
- **Part A, the autoencoders** (one Run:ai job on an A100, 40 GB).
  - Stage 157's `train_ae.py` (d78e55d1917a), unchanged, on `adni/bank_n4_192` with `--edge 192 --units 64`, seeds
    42, 1 and 2.
  - The 20-unit 1 mm runs needed about 30 GiB allocated (34 reserved), so a 32 GB V100 is too small. They took about
    66 minutes per seed on the A100.
  - **Precondition C:** every view of every seed stops on patience before the cap. Otherwise no rule is read.
- **Part B, the readouts** (CPU, in the same job after part A).
  - **Representations at 1 mm:**
    - the contrastive codes of seeds 1 and 2 (stage 157 step 3:
      `adni/stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{1,2}.npz`);
    - the 20-unit autoencoders (`adni/stage157/ae192_u20_s{42,1,2}/trained.npz`);
    - part A's 64-unit autoencoders.
  - **Seed 42's 1 mm contrastive export is not read here,** so that stage 157's confirmation can still be written
    before anyone sees it.
  - **Targets:** FreeSurfer's whole table (k = 0) and its own parts (k = 5, stage 139's construction) on the 982 main
    subjects (710 training, 272 held-out), as in stages 157, 175 and 177, with stage 139's resamples (1,000; seeds 100
    and 105).
  - **Readout K′** (stage 177's amendment A1): stage 105's kernel with its least-squares stage replaced by ridge
    (RidgeCV over `RIDGE_ALPHAS`, penalty per target by leave-one-out), the kernel stage unchanged.
    - It is written in this stage's own module. Stage 177's code is not imported, since it is being rebuilt.
  - **Readable measures:** stage 175's set. The 2 mm image's 64 PCA scores must read the measure at ≥ .10 under stage
    105's kernel, in some view (190 whole measures, 38 own parts). So 1 mm and 2 mm are compared on the same measures.
  - **Replica gate.** Under stage 105's kernel, unpadded:
    - the single-view ST128SV readings (whole and own part) of the two 1 mm contrastive codes and the three 20-unit
      1 mm autoencoders equal stage 177's V3 (`causal/stage177/score.json`) within .001;
    - the readable counts are 190 and 38.
    - Otherwise nothing is read.
- **Rule L: does the lead on lesion load's own part survive a 64-unit autoencoder?**
  - The statistic is ST128SV's own part, FLAIR view (the view whose image holds it: .30, against .08 in T1), under
    K′ at 64 columns.
  - G = the contrastive seeds' median R² − the 64-unit autoencoders' median R². Its interval is paired over stage
    139's resamples, with the medians taken within each resample.
  - **Verdicts:**
    - **Holds:** G ≥ .10 with its interval above 0. (.10 is about half the 20-unit gap, which is .22 under stage
      105's kernel.)
    - **Partly:** G above .03 and below .10, with its interval above 0.
    - **Closes:** |G| ≤ .03 with its interval within ±.10.
    - **Reverses:** G ≤ −.03 with its interval below 0.
    - Otherwise **unresolved**.
  - Described beside it:
    - G20, the same gap against the padded 20-unit autoencoders, and the share of it the extra width closes,
      (G20 − G) / G20;
    - each seed's R², the T1 view, and ST128SV whole (k = 0).
- **Rule W1: does width help the 1 mm autoencoder on FreeSurfer's table?**
  - This is stage 175's rule W with this stage's readout. Per model and width, M = the mean over readable measures
    of the seeds' median R² (views averaged), under K′ at 64 columns.
  - ΔW = M(64-unit autoencoders) − M(20-unit autoencoders, padded), with a paired interval.
  - **Helps:** ΔW ≥ +.03 with its interval above 0. **No gain:** |ΔW| ≤ .01 with its interval within ±.03.
    **Hurts:** ΔW ≤ −.03 with its interval below 0. Otherwise unresolved.
  - It is read for whole measures and for own parts separately.
- **Described.**
  - **The 64-unit autoencoders against the 20-unit contrastive codes on the table:** D = M(64-unit autoencoders) −
    M(contrastive, padded), labelled with stage 175's rule M thresholds. It is not a matched-width comparison.
  - **Stage 175's two readings, for L's and W1's statistics:**
    - stage 105's kernel at full width (20-unit codes at 20 columns, 64-unit codes at 64);
    - the 64-unit autoencoders through their top 20 components.
  - **At 2 mm, the same readout on stage 175's codes:**
    - the codes are stage 131's and stage 150's contrastive codes at 20 and 64 units, and stage 157's and stage 175's
      autoencoders at 20 and 64 units (seeds 42, 1 and 2);
    - it reports L's G at 64 against 64, W for both models, and D at 64;
    - it gives the 1 mm result a 2 mm reference read the same way. It does not replace stage 175's own re-read,
      which belongs to multiview-crl-e0.
  - K′ against stage 105's kernel on each unpadded 20-unit code (stage 177's stand-ins say they agree at 20
    columns).
  - Part A's training records.
- **Expectation** (written before any result; confidence low).
  - C holds.
  - L: partly. At 2 mm, 64 units moved the autoencoder's FLAIR own part from .01 to .16 at full width. At 1 mm I
    expect a smaller move, with the 20-unit contrastive codes still ahead.
  - W1: helps on own parts; unresolved or helps on whole measures.
  - At 2 mm, read with padding:
    - W is positive for both models;
    - the autoencoder is ahead at 64 on the table;
    - the lesion gap at 64 is smaller than at 20.
- **Run.**
  - One Run:ai job on an A100 (40 GB): part A (about 3.5 hours), then part B on the job's CPUs (about 30 minutes).
  - Only aggregates come back (`score.json`, the training records and the logs), each checked for subject IDs
    before copying.
  - It needs the user's OK to submit.
- **Files.**
  - To be built here: `wide1mm.py` (score and rules), `test_wide1mm.py`, `job_s180.sh`, `submit_s180.sh` and
    `wait_s180.sh`.
  - Pinned: stage 157's `train_ae.py` (d78e55d1917a) and stage 175's modules.
  - Already here: `readout_sim.py`, `readout_sim2.py` and `readout_sim.txt` (the simulation above).
- **Built 11 Dec about 08:30** (the user: "Yes, build and run"). Files in `causal/stage180/`:
  - `wide1mm.py` (24c032464448): score (cluster) and rules (PC). K is `adni_anchors.predict`'s kernel, unchanged. K′
    is `TwoStage(..., "ridge")`, whose `"ols"` first stage is stage 105's own; all targets in one pass.
  - `test_wide1mm.py` (653509b482c2): 10 tests pass on stand-ins (monai_env, about 90 s).
    - The `"ols"` first stage reproduces `panel_check.LooKernel` (from the pinned file's own source, 92e7c6423f08)
      to 1e-8. The `"ridge"` first stage matches a per-target K′ reference to 1e-6. `pool_check`'s kernel grid is
      this stage's copy.
    - Padding: one noise matrix per draw for every code and both views, the same on every call, the code's own
      columns untouched. A 64-unit code is refused.
    - Rule L reads holds, partly, closes and reverses on stand-ins built for each; W1 reads helps and no gain; the
      share closed reads .5 where it is .5.
    - The gates stop the rules: a view stopped on the cap, a record with the wrong unit count, a replica off by .01.
    - `plan()` makes 59 readouts, covers every reading the statistics use, and never reads seed 42's 1 mm export.
  - `job_s180.sh` (5703c8e3ba21), `submit_s180.sh` (67c6e93aa17c) and `wait_s180.sh` (0c139959b951; QUIET 240
    minutes, since a 1 mm view writes nothing for about half an hour; its PID goes to `wait.pid`).
    - The submit checks: the pinned files, the tests, every input on the cluster, the cluster's
      `stage90/panel_check.py` (92e7c6423f08), no `adni/stage180` yet, the runai login and the job name.
    - Its dry run passed every check.
  - `v3_reference.json` (a265b6a0933c): stage 177's V3 values for the five codes the replica reads (from
    `causal/stage177/score_crash_20261210.json`).
  - Pinned: stage 175's modules (the same hashes) and stage 157's `train_ae.py` (d78e55d1917a).
  - **Smoke run of the whole part B on the PC** (no ADNI data; the loaders replaced by synthetic arrays of the real
    shapes: 710/272 subjects, 30 measures, 64-unit codes holding the 20-unit codes' latent with more columns).
    - `score()` ran all 59 readouts, averaged the draws and wrote the report. `rules()` read it, and the gates
      refused it as they should: replica off by .23, readable 30/5.
    - It shows the bias the padding removes. Stage 105's kernel at full width gives ΔW −.047 for the wider codes,
      while K′ at 64 columns gives +.040.
    - It took 1,313 s on the overloaded PC (load about 45); about 10–15 minutes is expected on the job's 16 CPUs.
- **Submitted 11 Dec 08:43 as `burden-s180`** (Run:ai, `--node-type A100`, 1 GPU, 16 CPUs requested, limit 32, 64G
  memory requested, limit 128G), under "Yes, build and run".
  - Every check passed and every copied file matched.
  - `wait_s180.sh` is watching (PID 1748060, log `causal/stage180/wait.log`).
  - **Pending at 08:45: every Run:ai A100 is in use.** dgxa100-b, -c and -d each have 8 of 8 GPUs allocated, and
    dgxa100-a is unschedulable. The job starts when one frees up.
  - A 32 GB V100 is too small for the 1 mm autoencoder (about 34 GiB reserved), so the job was not moved to one.
- **Read 11 Dec 11:25** (`rules.txt`, `rules.json`). The job started 08:56 (13 minutes after submission) and ended
  11:24: part A took 2 h 22 min for three seeds, part B 6 min.
  - **Gates hold.**
    - C: every view of every seed stopped on patience (77–98 epochs). Validation loss: T1 .277–.285 and FLAIR
      .337–.346, against .294–.299 and .356–.361 at 20 units (stage 157).
    - The replica matches stage 177's V3 to 3e-15. Readable counts are 190 and 38.
  - **Rule L: unresolved.** G = +.017 [−.072, +.108]. The top of the interval is .008 past the "closes" window.
    - FLAIR own part, per seed: contrastive .24/.12 (seeds 1, 2); 20-unit autoencoders −.02/−.05/−.02; 64-unit
      autoencoders .17/.02/.16 (seeds 42, 1, 2).
    - Seed 1's wide autoencoder holds almost none of it, with a validation loss like the other two seeds'.
    - G20 = +.199 [+.111, +.284]. Width closes .92 [.54, 1.56] of it.
    - Described:
      - T1 view: G +.086 [−.008, +.165] (contrastive .23/.04; 64-unit .06/.05/.04).
      - Whole ST128SV, FLAIR: G +.032 [−.054, +.117]; G20 +.227.
  - **Rule W1: helps, on whole measures and on own parts.** ΔW is +.091 [+.082, +.102] whole and +.132
    [+.113, +.149] own.
    - M, whole/own: contrastive 20 .171/.042; autoencoder 20 .140/.042; autoencoder 64 .232/.173.
    - D (64-unit autoencoder − 20-unit contrastive; not matched width): +.060 whole, +.132 own. At 20 units: −.031
      [−.044, −.016] whole (contrastive ahead) and .000 own.
  - **Expectation against result.**
    - C held, and W1 helped as expected: on own parts, and on whole measures too.
    - L was wrong. I expected a smaller move at 1 mm, with the contrastive codes still ahead. The wide autoencoder
      moved as far as at 2 mm (FLAIR own part −.02 → .16; 2 mm −.03 → .16).
  - **Described.**
    - **Stage 105's kernel at full width:** G +.062 [−.029, +.169], share closed .72 [.33, 1.17]; ΔW +.030 whole,
      +.070 own.
      - This readout charges the 64-unit code for its columns.
      - The padding may charge the 20-unit codes more than a wide code's own extra columns cost it: noise columns
        dilute the kernel's distances (gamma scales with 1/width; stage 181 saw this on stand-ins). Padding cost the
        20-unit codes about .05 (own-part M .092 → .042; lesion .29/.19 → .24/.12).
      - The two readouts lean opposite ways and bracket the answer. L is unresolved and W1 helps under both. The
        remaining lesion gap is +.02 to +.06, and width closes 72–92% of the 20-unit gap.
    - **The 64-unit autoencoders through their top 20 components:** G +.201 [+.110, +.284]; ΔW −.006 whole, .000 own.
      Its top 20 components hold what the 20-unit autoencoder holds, and none of the lesion's own part. The gain
      lies in components 21–64.
    - **At 2 mm, padded, held-out** (stage 175's codes; stage 181 is that stage's own re-read):
      - Width helps both models: autoencoder +.086 whole, +.128 own; contrastive +.059, +.090.
      - At 64 against 64, where no padding is involved, the autoencoder is ahead on the table: +.026 [+.003, +.050]
        whole, +.040 [+.023, +.062] own.
      - On the lesion's FLAIR own part the contrastive code is ahead, +.069 [−.022, +.162], unresolved; at 20 units
        it is +.092 [+.030, +.145].
      - Stage 181 (cross-fitted, unpadded, read 09:41) has smaller width gains (autoencoder +.044/+.072; contrastive
        +.027/+.060) and the same D at 64 (+.025/+.028).
    - **K′ − K on the unpadded 20-unit 1 mm codes:** within .003.
    - **Resolution:** the paired intervals on these lesion gaps are about ±.09 (L; 2 mm at 64). With 272 held-out
      subjects, only a gap of about .10 or more can resolve.
  - **Reading** (mine, post hoc, not a rule):
    - The 1 mm lead on the lesion's own part at 20 units is mostly width. With 64 units the autoencoder keeps it too
      (two seeds of three), outside its top 20 components. The contrastive code keeps it within 20 units. This is
      stage 181's "narrow-code effect", now at 1 mm.
    - Matched width at 1 mm is untested: there is no 64-unit 1 mm contrastive code (about 38 A100 hours per seed).
      At 2 mm, matched at 64, the lesion gap is +.07 and unresolved, and below what this held-out set can resolve.
    - On the synthetic bank, 16 units did not close the gap (stage 136); no wider synthetic autoencoder was trained.
  - Seed 42's 1 mm contrastive export was not read, so stage 157's confirmation stays blind.
  - **Files:**
    - `score.json` holds aggregates only (each measure's R² to 5 decimals); also `rules.txt`, `rules.json`,
      `training/` (three records) and `logs/` (the job, training and scoring).
    - Every file was checked on the cluster for subject IDs before copying.
