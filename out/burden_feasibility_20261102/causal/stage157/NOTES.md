# Stage 157: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 10628–10933 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 157: does a 1 mm ADNI image carry fine anatomy that 2 mm does not, and at 1 mm does the autoencoder miss more of the contrastive content? (a 1 mm bank and its check, then a 1 mm autoencoder, the recipe trained at 1 mm and stage 144's comparisons at 2 mm against 1 mm; rules written 8 Dec about 09:35, before its code ran and before any result; the user asked "can we train a contrastive model on 1mm and an autoencoder on 1mm and then run some of the comparisons again", then said "Yes, write rules" to a plan whose first step's check gates the training)

- **Why.**
  - The user set 2 mm or 1 mm as ADNI's default (8 Dec), because the fine information is there.
  - From 3 mm to 2 mm, nothing showed a trend for 1 mm to extend:
    - the 2 mm image carried no more thickness or hippocampus (stage 130, every difference under .02);
    - the recipe trained at 2 mm read them no better (stage 131: T unresolved);
    - the gap shrank (stage 144 G2: +.140 → +.069);
    - own parts showed no difference (O2), and the clinical readout was partly (J2).
  - So stage 144's gate proposed no 1 mm. The user chooses to look anyway. 1 mm is the scans' native grid: nothing is
    averaged away before the network.
  - What 1 mm costs: about 8 times stage 131's training per seed (2 mm ran 1.15–1.55 s/step on the A100s, 6–9 hours),
    so about 50–70 A100 hours per seed. Stage 144's 2 mm autoencoder trained in about six minutes, so 1 mm costs
    about an hour.
- **Step 1, the bank and the check** (one CPU-only Run:ai job, `burden-s157-bank1mm`; no training).
  - **The bank:** `adni/bank_n4_192`, from the cluster's `adni_bank.py` (the one that built `bank_n4_64` and
    `bank_n4_96`), with `--spacing 1 --res 192`.
    - The same data, labels, split check, N4 and exclusion rule as stages 68 and 130.
    - At 1 mm each block is one voxel, so the scan is used as registered (N4-corrected, zero outside the brain mask),
      in the centre 192³ box: the same 192 mm field as the 2 mm and 3 mm banks.
    - The scans' grid is 181 × 217 × 181 at 1 mm (the 2 mm bank's log). The box pads the two short axes and trims the
      217-voxel anterior–posterior axis to 192: voxels 12–203, the same field the 2 mm box keeps, where the largest
      brain volume outside the box was 1.8 mL. On the public MNI152 1 mm template it cuts off no brain (0 of 1,827
      mL). The bank's manifest records the cut per scan; the job prints the largest.
    - Then `residual_bank.py` (t1, flair), which step 3's `--residual` input needs.
    - **Identity check:** every split must hold the 2 mm bank's subjects in the same order (1,121 / 275 / 156), or
      the job stops.
    - Size: about 44 GB of scans and 44 GB of residuals, all on the cluster. Before submitting, the cluster's NFS must
      have at least 150 GB free.
  - **The check:** stage 130's `resolution_check.py`, with the banks' labels 2 mm and 1 mm instead of 3 mm and 2 mm.
    Nothing else changes:
    - stage 105's targets and subjects (`adni_anchors.groups_of`: icv and the six anchors adjusted for it, same visit);
    - fitted on the training subjects and read on the held-out ones (validation and test);
    - the readout: ridge on every voxel of each bank's population brain mask, solved in the dual, the penalty per
      target from 5-fold cross-validation on the training subjects;
    - the paired difference, 1 mm − 2 mm held-out R², with a 95% interval from 1,000 bootstrap draws of the
      held-out subjects (the same subjects in both banks).
  - **Replica:** the 2 mm side must reproduce stage 130's 2 mm R² (`causal/stage130/out/check.json`, whole image,
    linear) within .005 in every cell. Otherwise rule R1 is not read.
  - **Rule R1, the gate for steps 2 and 3** (stage 130's rule R, one step finer):
    - **Gain:** for thickness or the hippocampus (adjusted), the difference is at least .05 with its interval above
      0, in both views. Steps 2 and 3 are proposed.
    - **No gain:** for both thickness and the hippocampus, the difference is under .02 in both views. Steps 2 and 3
      are not proposed. The user can still choose them, as with stage 131 after stage 130.
    - Otherwise unresolved, and steps 2 and 3 are the user's call.
  - **Described only:** every target, including icv, brain, the ventricles, wmh and asymmetry; the raw anchors; the
    64 PCA scores' readouts; the banks' brain-voxel counts and the largest brain volume the box cuts off.
  - **Expectation** (confidence moderate): no gain.
    - Stage 130's 3 mm → 2 mm differences were all under .01. A linear readout on about 1,100 subjects leans on the
      largest image directions, which are coarse at any resolution.
    - A small gain for thickness (.02–.05) is possible: at 2 mm the cortex (about 2.5 mm) still spans only one or
      two voxels, and 1 mm separates it.
  - Only `check.json` and the job's log come back, each checked for subject IDs. The bank's own log names excluded
    subjects and stays on the cluster.
- **Step 2, the 1 mm autoencoder** (one A100 job, after step 1; submission needs the user's OK).
  - Stage 144's `train_ae.py` (stage 120's network) with the edge 192: the four stride-2 convolutions end at 12³, and
    the linear maps take and give 64 × 12³ = 110,592 values. Each final cell spans 16 voxels, 16 mm (32 mm at 2 mm).
  - **The one other change:** the training split is held on the GPU as stored (float16) and turned into float32 one
    batch at a time. At 1 mm the float32 split is about 32 GB per view.
  - 14 units, one network per view, the loss, AdamW at 1e-3, batch 32, at most 1,000 epochs and patience 50, as
    stage 144. The untrained network is exported too.
  - Seeds 42, 1 and 2 (about an hour each). Seed 42 is the comparisons' autoencoder; 1 and 2 serve as partners for
    stage 148's swapped arm (described).
  - **Precondition C** (stage 144's): each view of seed 42 stops on patience before the cap. Otherwise step 4 is not
    read.
- **Step 3, the recipe trained at 1 mm** (Run:ai A100 jobs, after step 1; each submission needs the user's OK).
  - Stage 131's recipe unchanged (`--pool tail --t1key t1 --real --residual --rotate 3 --patch-weight 0
    --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units 20`,
    20,000 steps, evaluating every 2,000), seeds 42, 1 and 2, on `adni/bank_n4_192`.
  - **The one change besides the bank:** `--jitter 6` instead of 3, so the random shift stays at most 6 mm.
  - **What changes with the bank, unavoidably:** the same network sees a field twice as fine. TailCode's map is 48³,
    with cells of 4 mm.
  - **Resume:** jobs this long are likely to be preempted (stage 136 lost a run that way), and `warm.py` cannot
    resume. Step 3 runs a pinned copy of the cluster's tracked `warm.py` with one addition: at each evaluation it saves
    everything a run needs to continue (network, TailCode, optimizer, every random generator, the batch samplers and
    the code-batch neighbourhoods), and restarts from that.
    - A test on the PC must show that a run stopped after an evaluation and resumed reaches the same weights, to
      1e-6, as the same run uninterrupted, on a stand-in bank. Otherwise step 3 is not submitted.
    - Without a stop, the copy must train the same weights as the tracked `warm.py` (the same test, on stage 131's
      flags at 96³).
  - **Smoke job first** (one A100, 200 steps of seed 42): seconds per step and peak GPU memory.
    - If the peak is above 90% of the card's memory, step 3 stops and returns to the user. No change of batch size,
      precision or network without new rules.
    - Expected: about 9–12 s/step and about 50 GB (stage 131's 6.5 GB at 96³ on the 3090, times 8), so it needs an
      80 GB A100.
  - **The seeds:** a seed counts if its run logged DONE after 20,000 steps. Step 4 needs at least 2 of 3.
- **Step 4, the comparisons at 2 mm against 1 mm** (one CPU job, after steps 2 and 3).
  - Stage 144's part C (`high_res.py`), unchanged except that the reference side is now 2 mm and the new side 1 mm:
    - at 2 mm: stage 131's three seeds, stage 144's 2 mm autoencoder and the 2 mm image's 64 PCA scores;
    - at 1 mm: step 3's seeds, step 2's seed 42 and the 1 mm image's 64 PCA scores.
  - Every representation must hold the same subjects in the same order, or the job stops. Each statistic is computed
    at both resolutions on the same held-out subjects with the same 1,000 resamples, so each 1 mm − 2 mm difference
    has a paired interval.
  - **Rule T1, the fine anatomy** (stage 131's rule T; Δ = the median over seeds at 1 mm − the median at 2 mm, kernel
    R², held-out same-visit subjects):
    - **Gain:** for thickness or the hippocampus, Δ ≥ .05 in both views, apart (1 mm above) in both views.
    - **Loss:** for thickness or the hippocampus, Δ ≤ −.05 in both views, apart (1 mm below) in both views, and
      neither target gains.
    - **No gain:** for both targets, |Δ| < .03 in both views.
    - Otherwise unresolved.
  - **Rule K1, the rest** (stage 131's rule K: icv, brain, ventricle, wmh, asymmetry, adjusted): keeps if Δ > −.05 in
    all ten cells; loses if for some target Δ ≤ −.10 in both views, apart (1 mm below) in both views; otherwise
    unresolved.
  - **Rule G1, the gap** (stage 144's C1): G is the median over seeds of the seed's ceiling (its partners cut to 14
    components) minus P(seed | autoencoder). ΔG = G(1 mm) − G(2 mm).
    - **The gap grows** if ΔG ≥ +.03 with its interval above 0; **shrinks** if ΔG ≤ −.03 with its interval below 0;
      **level** if |ΔG| ≤ .01 with its interval within ±.03; otherwise unresolved.
  - **Rule J1, clinical** (stage 142's statistic and targets, stage 144's C2): the seed-42 code added to the
    autoencoder at 1 mm; Ā is the mean ΔR² over the seven targets.
    - **The code adds** if Ā ≥ .02 with its interval above 0; **adds nothing** if |Ā| ≤ .01 with its interval
      within ±.02; otherwise partly. The 1 mm − 2 mm difference in Ā is described.
  - **Rule O1, own parts** (stages 139–140's targets at k = 5, stage 144's C3): D is the mean over readable own parts
    of R²(autoencoder) − the seeds' median R², averaged over the views, at 1 mm.
    - **Reconstruction falls behind** if D ≤ −.03 with its interval below 0; **better** if D ≥ +.03 with its interval
      above 0; **no difference** if |D| ≤ .01 with its interval within ±.03; otherwise partly. The 1 mm − 2 mm
      difference in D is described.
  - **Rules D and N at 1 mm** (stage 143's construction, stage 144's C4): Y is seed 42, E the 1 mm autoencoder, the
    partners seeds 1 and 2, all at 1 mm, in stage 143's wording. The 2 mm reference is stage 144's C4. The maps are
    192³ aggregates and come back only after the job's own check (keys, dtype, shape).
  - **Replicas** (otherwise step 4 is not read):
    - the 2 mm side reproduces stage 144's 2 mm G, J2's ΔR² per target and view, and O2's own-part R², each within
      .005;
    - stage 131's anchors at 2 mm (`causal/stage131/out/score.json`, kernel, same visit) within .005.
  - **Described only:**
    - stage 154's both-scan gap (V) at 1 mm, with the 1 mm autoencoder given both scans;
    - stage 148's swapped arm at 1 mm (the autoencoder's content against the contrastive codes, step 2's seeds 1
      and 2 as partners);
    - TwoNN of the 1 mm 20-unit codes (stage 150's estimator and calibration) beside the 2 mm ones;
    - each seed's R², the cross-view top-1 at step 20,000, and training time.
  - **Expectation** (confidence low): T1 no gain or unresolved, K1 keeps, G1 level or shrinks, J1 partly, O1 no
    difference. The step from 3 mm to 2 mm showed no trend in any of these; the one place 1 mm could differ is
    thickness.
- **What comes back:** aggregates only (`check.json`, `score.json`, checked maps and the jobs' logs), each checked on
  the cluster for anything shaped like a subject ID. The banks, runs and exports stay on the cluster.
- **Cost:** step 1 about 2–4 CPU hours; step 2 about 3 A100 hours; step 3 one smoke hour, then about 150–210 A100
  hours (about 3 days if three GPUs run side by side, longer if preempted); step 4 a few CPU hours.
- **Files** (`causal/stage157/`): step 1 first: `resolution_check.py` (stage 130's, labels made general), `summary.py`
  (rule R1), `job_s157a.sh`, `submit_s157a.sh` (`DRY=1` makes only the checks), `wait_s157a.sh`, tests, and stage
  130's pinned `adni_anchors.py`. Steps 2–4's files are built after step 1 is read, under these rules unchanged.
- **Step 1 ready, 8 Dec 09:36. Submitted 8 Dec 09:38 as `burden-s157-bank1mm`** (CPU only, 32 cores), after the user
  said "Yes, submit". The job started at 09:38 and began the 1 mm bank. `wait_s157a.sh` watches from the PC every 10
  minutes (up to 12 hours; log `causal/stage157/wait_s157a.log`) and writes `causal/stage157/out/summary.txt`.
  - `resolution_check.py` differs from stage 130's only in the banks' labels (`--banks 2mm=… 1mm=…`); with 3mm and
    2mm it gives stage 130's cells key for key. `summary.py` reads the replica of stage 130's 2 mm side first, then
    rule R1. `adni_anchors.py` is stage 130's pinned copy (da8b2c4ebbc8).
  - `test_stage157a.py` passes (8 tests): on toy banks whose stripes (period 2 voxels) carry "thickness", the check
    finds the 1 mm gain and none for an anchor with no image signal; no subject ID reaches the report; the replica
    holds against itself and refuses a reference off by .01 (R1 then not read); other subjects' order stops the
    check; the dual ridge equals primal ridge; the rule's thresholds; stage 130's real `check.json` has the shape the
    replica reads.
  - `DRY=1 bash causal/stage157/submit_s157a.sh`: runai login current, no job of that name, no 1 mm bank or stage
    157 output yet, about 14 TB free on the NFS, every input present. The 2 mm bank with its residuals is 11 GB, so the
    1 mm one should be about 90 GB.
- **Step 1 read, 8 Dec 10:38 (`causal/stage157/out/summary.txt`, `rules.json`). Rule R1: no gain; steps 2 and 3
  are not proposed (the user can still choose them).**
  - The job: bank 09:38–10:12, residuals to 10:20, identity check passed (1,121 / 275 / 156 in the same order),
    check 10:20–10:29, DONE. Largest brain volume outside the 192³ box 1.6 mL. The 1 mm bank with residuals is 83 GB
    (`adni/bank_n4_192`, on the cluster). Banks: 2 mm 96³ with 187,091 brain voxels, 1 mm 192³ with 1,485,624.
  - **Replica holds:** 26 of 26 whole-image linear 2 mm cells equal stage 130's (largest difference .0000).
  - **R1** (whole image, linear, adjusted for icv; 2 mm → 1 mm, difference [95%], T1 | FLAIR):
    thickness .16 → .16, +.004 [−.003, .012] | .19 → .19, +.001 [−.005, .007];
    hippocampus .45 → .44, −.004 [−.009, .001] | .46 → .45, −.003 [−.009, .003]. Every cell under .02: no gain.
  - Described (whole image, linear): every target within ±.013. Intervals excluding zero are all losses at 1 mm:
    FLAIR brain −.003, ventricle −.003, wmh −.013 [−.019, −.007]; raw brain −.005 | −.005, raw ventricle −.002 |
    −.002, raw FLAIR wmh −.011. On the 64 PCA scores (ridge) brain falls −.017 | −.016 and FLAIR wmh −.030; no
    target gains with an interval above zero except raw T1 ventricle (+.003 [.000, .005]). Kernel readout not in
    the report.
  - With stage 130 (3 → 2 mm, every difference under .01), neither step finer adds FreeSurfer anatomy to a whole-image
    linear readout. 2 mm stays the default; the 1 mm bank is kept on the cluster for now.
- **8 Dec, about 12:00: the user chose steps 2 and 3 anyway** ("Train at 1 mm anyway", after R1 read no gain); at
  about 12:30 they **set the autoencoder at 20 units** ("i want the autoencoder trained at 20 units"), after being shown that stage
  150's calibrated TwoNN at 2 mm is about 15–16 from 64 units up, above the planned 14. Amendments, written before any
  step 2, 3 or 4 result:
  - **Step 2:** 20 units instead of 14, at 1 mm (`adni/bank_n4_192`) **and at 2 mm** (`adni/bank_n4_96`), seeds 42,
    1 and 2 each, so that every 1 mm − 2 mm difference compares autoencoders of one width. Otherwise stage 144's
    network and training, with the 192 edge and float16 storage as written. Precondition C applies to seed 42 at
    both resolutions.
  - **Step 4:** every autoencoder side uses the 20-unit autoencoders (2 mm and 1 mm). G1's ceiling cuts the partners
    to 20 components instead of 14. J1, O1, D and N use the 20-unit autoencoders the same way. The replicas of stage
    144's 2 mm G, J2 and O2 are read with stage 144's own 14-unit 2 mm autoencoder, unchanged; the 2 mm 20-unit
    values are new, with no reference.
  - Step 3 stays at 20 units, as written.
- **Steps 2 and 3 built, 8 Dec about 12:45; nothing submitted** (`causal/stage157/`).
  - `train_ae.py`: stage 144's with `--edge 192|96`, `--units` (default 20) and float16 storage. At one edge and 14
    units it trains stage 144's weights and codes exactly (`test_train_ae.py`, 5 tests). `job_s157b.sh` trains the
    six 20-unit autoencoders (2 mm first); `submit_s157b.sh` (`DRY=1`, `ONLY=ae|smoke`) and `wait_s157b.sh`.
  - `warm157.py` (315be72dabe4): the cluster's tracked `warm.py` (69506dc92387, commit 1bf7c96) plus `--resume` (a
    whole snapshot at each evaluation, written beside and renamed) and the tests' `--stop-at`. **The gate passes**
    (`test_warm157.py`, 6 tests, CPU, stand-in 32³ bank, stage 131's flags with 12 steps, evaluations every 4 and
    code batches every 6): a run stopped at 4 and 8 and resumed ends at the uninterrupted run's weights and history
    (to 1e-6; the stops fall between neighbourhood rebuilds, so the sampler's own state carries the run), and
    without a stop it equals the tracked `warm.py`. Breaking the random generators' restore makes two tests fail.
    The cluster's `stage90/adni_width.py export` (04369a9e05ec) reads a `warm157.py` run.
  - `job_s157c.sh SEED|smoke` (restart-safe, logs appended), `smoke.py` and `smoke_read.py` (the 90% rule and a
    projected time per seed; `test_stage157bc.py`).
  - **Memory, measured on the PC's RTX 3090 with stand-in banks (no ADNI data):**
    - Step 3, stage 131's recipe, peak allocated: 6.66 GiB at 96³ (stage 131's 6.5 GB), 15.71 GiB at 128³, out of
      memory at 160³. Proportional to the voxels (intercept 0.06 GiB), so about **53 GiB allocated and 62 GiB
      reserved at 192³**, as the rules expected.
    - **Run:ai's A100s are all 40 GB** (`dgxa100-a` to `-d`; `runai node list`), not 80 GB as the rules assumed. The
      smoke rule (peak above 90% of the card) would stop step 3 on them. SLURM's `biomed_a100_gpu` has 80 GB A100s,
      but the ADNI banks are on the Run:ai NFS. The backbone uses GroupNorm, so activation checkpointing would compute
      the same numbers; it needs new rules. For the user to decide.
    - Step 2 at 1 mm, 20 units: one training step peaks at 15.3 GiB allocated (19.1 reserved), plus the float16
      training split on the GPU (14.8 GiB): about 30 GiB allocated, about 34 reserved, within a 40 GB card. 0.49
      s/step on the 3090.
- **Step 2 submitted 8 Dec 13:27 as `burden-s157-ae`** (one A100, `ONLY=ae`), after the user said "Yes, submit step
  2". The smoke job was not submitted: step 3's route is open. The submit's checks all passed (the PC tests, the
  pinned files on the cluster, both banks, no output yet); it copied `train_ae.py` (d78e55d1917a), `job_s157b.sh`
  (e845506b68d6), `job_s157c.sh`, `smoke.py`, `smoke_read.py` and `warm157.py` (beside the tracked `warm.py`). The
  job started 13:28 on an A100-SXM4-40GB with `ae96_u20_s42`. `wait_s157b.sh` watches (log
  `causal/stage157/wait_s157b.log`) and copies back the six `training_ae{96,192}_u20_s*.json` and the logs, then prints
  precondition C. Expected about 3–4 hours.
- **8 Dec, about 13:40: step 3's route, CREATE's 80 GB A100s** (the user: "Use SLURM 80 GB", after being told it means
  copying ADNI data off the Run:ai NFS). Amendments, written before anything is copied or any step 3 result:
  - **Where:** CREATE HPC, partition `biomed_a100_gpu`, constraint `a100_80g`, one GPU, 8 CPUs, 64 GB. Python from
    `multiview-env` (torch 2.3.1+cu121 and numpy 1.26.4, as Run:ai's image; Python 3.10 there, 3.12 on Run:ai).
    The code is Run:ai's own: the `.py` files of `models`, `training`, `data`, `utils`, `eval` and the `lpips` shim
    from Run:ai's checkout (3b83c41) are copied into the stage folder, every file's sha256 checked on both sides
    (CREATE's own checkout, 0a782e1, differs in an imported file, `eval/causal/latent_causal_discovery.py`). The
    pinned files (`warm157.py`, the tracked `warm.py` 69506dc92387, `reference/flags.txt`,
    `code_audit.py`, `batch_price.py`, `stage90/adni_width.py` 04369a9e05ec, `job_s157c.sh`, `smoke.py`,
    `smoke_read.py`) are copied into a stage folder on CREATE scratch laid out as on Run:ai, so `job_s157c.sh` runs
    unchanged.
  - **The data:** the 1 mm bank's 15 arrays (scans, residuals, ID lists of the three splits; about 82 GiB; no
    manifest, no logs, no PCA bases) are streamed from the Run:ai NFS to `/scratch/users/k24058220/stage157/` through
    the PC without being written on the PC, and each file's sha256 must match on both sides. Scratch has 158 GB free
    of its 200 GB quota. The copy is deleted once the three seeds' exports are back on the Run:ai NFS and checked.
  - **Time:** the partition's limit is 48 hours, a seed about 50–70; each seed runs as a chain of jobs (each starts
    after the last ends, whatever its state), every link resuming from `resume.pt`. A seed counts as before (DONE
    after 20,000 steps).
  - **The smoke run first, on the same card type,** under the rule as written (stop above 90% of the card's memory:
    72 GiB on an 80 GB card). The PC's measurement predicts about 62 GiB reserved.
  - **Back to Run:ai:** each seed's export (per-subject codes) is streamed from CREATE to `adni/stage157/exports/` on
    the Run:ai NFS through the PC, not written on the PC, sha256 checked. Only the logs, `smoke.json` and the GPU
    samples come to the PC, each checked for anything shaped like a subject ID. Step 4 runs on Run:ai as written.
  - **Not changed:** the recipe, `--jitter 6`, seeds, steps, evaluation, the resume gate and the export.
  - **A practical limit:** CREATE's ssh needs the user's portal MFA from time to time, so the PC's watcher may stall
    until the user authenticates again.
- **CREATE route built, 8 Dec about 13:46; nothing copied or submitted.** `transfer_s157.sh` (b82c8a616c5c), `slurm_s157c.sh` (12226ae32409), `submit_s157c.sh` (4158c09b464a), `wait_s157c.sh` (db8c307e1391).
  - `transfer_s157.sh`: checks, then Run:ai's code tree and the pinned files to CREATE (every sha256 compared), then
    the bank's 15 arrays streamed through the PC (sha256 compared on both sides; the list goes to
    `out/create_bank_sha256.txt`). `DRY=1` passed: both logins work, every input is on Run:ai, CREATE scratch has 41
    of 200 GB used and the bank needs 87 GB.
  - `slurm_s157c.sh`: the sbatch file (`a100_80g`, 8 CPUs, 128 GB, 48 hours), running `job_s157c.sh` unchanged in the
    stage folder. `submit_s157c.sh`: `ONLY=smoke` (4 hours' limit) or `ONLY=seeds` (three chained 48-hour links per
    seed, only after the smoke passes). `wait_s157c.sh smoke|seeds`: the watcher; for the seeds it streams each export
    to Run:ai and compares sha256.
- **Copied to CREATE and the smoke run submitted, 8 Dec** (the user: "Yes, copy and smoke").
  - The first transfer (13:48) stalled: the code list reached the remote shell on several lines, so `tar` got one file
    and the other lines ran as commands (each refused: not executable). One code file landed, no data; it was
    stopped and the folder deleted. Fixed (one-line lists) and tested in a throwaway folder (235 files, every sha256
    equal; deleted).
  - **Second transfer 13:59–14:35:** code 235 files, every sha256 equal; **the bank's 15 files** (five per split; the
    "18" written earlier was a miscount) streamed 14:00–14:24 at about 130 MB/s, every sha256 equal on both sides
    (`causal/stage157/out/create_bank_sha256.txt`). Nothing was written on the PC.
  - The smoke submit stopped on the miscount (18 expected), then twice on CREATE's logins: it resets quick repeated
    connections, and refuses the key once the MFA lapses. Nothing had been submitted (checked). The CREATE scripts
    now share one authenticated connection (`ControlMaster`, kept 24 hours, opened detached first); six quick calls
    then all passed.
  - **Submitted 15:15 as SLURM job 39155731 (`s157-smoke`), pending.** `wait_s157c.sh smoke` watches (log
    `causal/stage157/wait_s157c_smoke.log`).
- **Step 2 so far:** the three 2 mm 20-unit autoencoders and 1 mm seed 42 are trained (seed 42: t1 best epoch 72 of
  122, flair 69 of 119, both stopped on patience); 1 mm seed 1 started 14:59, about 66 minutes per 1 mm seed.
- **Step 2 done; precondition C holds at both resolutions** (read 8 Dec 18:25; `causal/stage157/out/training_ae*_u20_s*.json`).
  All six 20-unit autoencoders stopped on patience before the cap. Best epoch of epochs run, validation loss, t1 | flair:
  - 1 mm: s42 72/122 .2943 | 69/119 .3607; s1 65/115 .2946 | 64/114 .3555; s2 104/154 .2989 | 51/101 .3566.
  - 2 mm: s42 104/154 .2607 | 71/121 .3156; s1 47/97 .2593 | 33/83 .3146; s2 80/130 .2614 | 79/129 .3143.
  - The job ran 13:28 to about 17:10. Both watchers first failed to copy anything: `grep -c` exits 1 when it counts
    0, so the ID check read "0 missing". Fixed in `wait_s157b.sh` and `wait_s157c.sh`; rerun 18:22–18:25.
- **The smoke run: the rule says stop** (job 39155731, NVIDIA A100 80GB PCIe, ran 15:36–16:54; read 8 Dec 18:25;
  `causal/stage157/out/smoke.json`). **The peak is 73.63 of 80.0 GiB (92%, nvidia-smi every 5 s, 808 samples), above
  90%: step 3 returns to the user.**
  - torch's own peaks: **allocated 50.7 GiB**, reserved 73.1 GiB, in both parts. The PC's extrapolation was 53 and
    62. The 22 GiB between allocated and reserved is the caching allocator's held blocks: the card sat at 32.6 GiB
    through the first training steps, jumped to 73.6 at 16:01 and stayed there; part 2's fresh process reached
    73.6 within a minute of training.
  - Described: 5.3 s/step (part 2, no rebuild), a neighbourhood rebuild about 122 s, an evaluation about 22 minutes
    (estimate), export 505 s, `resume.pt` 0.03 GiB; **projected 34.9 hours per seed**, so a seed fits one 48-hour link.
    The resume ran at 1 mm on the GPU (stopped at 100, resumed, reached 200, exported).
- **8 Dec, about 18:26: the user chose to rerun the smoke run with the allocator setting** ("Rerun smoke, allocator
  fix"). Amendment, written before the rerun: every step 3 job on CREATE (the smoke run and every seed link) runs with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set in `slurm_s157c.sh`. It changes only how PyTorch's caching
  allocator maps GPU memory: no computation, batch, precision or network changes. The rerun is read under the same
  90% rule as written (nvidia-smi peak against the card's memory). The first smoke run's outputs are kept as
  `*.attempt1` on CREATE and on the PC; its stop stands as the first reading.
  - **Resubmitted 18:27 as SLURM job 39159152 (`s157-smoke`)**, `slurm_s157c.sh` 8093796ab93b on both sides;
    `wait_s157c.sh smoke` watches (its ID check fixed). The seeds still need this reading and the user's OK.
- **The smoke rerun: the rule says passes** (job 39159152, NVIDIA A100 80GB PCIe, ran about 18:35–20:01; read 8 Dec
  20:07; `causal/stage157/out/smoke.json`, logs in `out/logs/smoke_*`; no subject IDs in any copied file).
  - Peak 57.42 of 80 GiB on nvidia-smi (918 samples every 5 s; 72%, under the 90% limit). torch peak allocated 50.7
    GiB (as before), reserved 56.9 (73.1 before): the allocator setting removed the held blocks, as expected.
  - Described: 5.71 s/step (part 2's step-200 rate), a neighbourhood rebuild about 106 s, evaluation about 29 minutes
    (estimate), export 525 s, `resume.pt` 0.03 GiB; **projected 38.4 hours per seed**, inside one 48-hour link (the
    three-link chain is the margin). Stopped at 100, resumed from 100, reached 200 and exported codes of shape
    (2, 1121 / 275 / 156, 20).
  - The seeds (42, 1, 2; `ONLY=seeds bash causal/stage157/submit_s157c.sh`) need the user's OK.
- **Seeds submitted 8 Dec 23:26** (the user: "Yes, submit seeds"), `ONLY=seeds bash causal/stage157/submit_s157c.sh`
  after a dry run; all checks passed (bank hashes, pinned code, no queued s157 job, smoke passes). Each seed is a chain of
  three links, `--dependency=afterany`: seed 42 39163180 / 39163182 / 39163183, seed 1 39163184 / 39163186 / 39163187,
  seed 2 39163188 / 39163189 / 39163190. `wait_s157c.sh seeds` (log `causal/stage157/wait_s157c_seeds.log`) streams
  each export to Run:ai's `adni/stage157/exports/` and checks its sha256. Step 4 is built under the rules after this.
  - The watcher's first start stopped after one poll (`${#done_[@]}` of the empty array is unbound under `set -u`);
    no job was affected. Fixed to count the seeds directly (`wait_s157c.sh` 52a78a6fe318) and restarted 23:27; the
    first log is kept as `wait_s157c_seeds.attempt1.log`.

- **10 Dec, about 12:00: seed 42 never trained; seeds 1 and 2 are done** (read by multiview-crl-e0 when the user asked
  "can you check create"; SLURM `sacct` and the job logs on CREATE, read-only).
  - Seed 2 trained to step 20,000 (job 39163188, arc-hpc-comp203, 8 Dec 23:33 to 10 Dec 09:40) and seed 1 (job
    39163184, arc-hpc-comp202, to 11:19). Both exports are on Run:ai, sha256 checked by `wait_s157c.sh`: seed 1
    20271d2dbd85, seed 2 6b5c8d7e350d.
  - **Seed 42's three links (39163180 / 39163182 / 39163183) all failed on 8 Dec between 23:28 and 23:38, before
    any training**, with `RuntimeError: No CUDA GPUs are available` on arc-hpc-comp202.
    - SLURM gave the job a GPU slot that CUDA could not see. Seed 1 trained on another GPU of the same node.
    - Seed 2's two spare links failed the same way there on 10 Dec at 09:41.
  - **The watcher did not see it.** `job_s157c.sh`'s GPU line fails under `set -e` before the script can write
    `FAILED_s42`. `wait_s157c.sh` therefore logged "seed 42: not started" every 10 minutes for 36 hours. Neither
    script is changed (one is running, one is pinned).
- **10 Dec, about 12:05: seed 42 resubmitted, after the user said "yes let's do it"** to resubmitting it and to
  running step 4 now on seeds 1 and 2.
  - Seed 1's two unused links (39163186 / 39163187) were cancelled; they would only have re-exported seed 1 on
    CREATE.
  - `resubmit_s42.sh` (795d1edce2e7) runs `submit_s157c.sh`'s checks for seed 42 alone (the pinned files, the
    sbatch file 8093796ab93b, smoke passed, no seed 42 job, no DONE, no marker). It submitted three chained 48-hour
    links with `--exclude=arc-hpc-comp202` at 12:04: jobs 39205266 / 39205267 / 39205268.
  - The running `wait_s157c.sh seeds` watches seed 42 by name and streams its export to Run:ai. A background check
    from multiview-crl-e0 also reports when training starts or a link fails.
- **10 Dec, 12:31: step 4's amendments, written before step 4's code ran on data and before any step 4
  result** (the rules' clause "Step 4 needs at least 2 of 3" applies: seeds 1 and 2 are done).
  1. **Seeds.** Every 1 mm − 2 mm comparison uses the seeds present at both resolutions: seeds 1 and 2 now. Stage
     131's rule T already does this (`seeds_of`).
     - G1's targets and partners, O1's seed median, and T1 and K1 use seeds 1 and 2 at both resolutions.
     - Each target in G1 has one partner, so its ceiling is that partner's R² (the median of one).
     - G at 2 mm over stage 131's three seeds, with the 20-unit autoencoder, is described.
  2. **Seed 42's role is taken by seed 1, with seed 2 its only partner.** This covers J1's added code and D and N's Y.
     - J1's described 2 mm side uses seed 1 at 2 mm.
     - D and N's 1 mm construction is Y seed 1 at 1 mm, E the 1 mm 20-unit autoencoder, partner seed 2 at 1 mm.
     - A 2 mm reference with the same construction (seed 1, the 2 mm 20-unit autoencoder, seed 2) is described.
       Stage 144's C4 stays the published 2 mm reference.
  3. **This reading is provisional.** When seed 42's export is on Run:ai, step 4 runs again unchanged, with seeds
     42, 1 and 2 at both resolutions and seed 42 in its written role. That three-seed reading is the stage's reading.
     Both are reported, and any verdict that differs is named.
  4. **Unchanged.** The replicas (stage 144's 2 mm G, J2 per target and view, and O2's own-part R², all with stage
     144's 14-unit 2 mm autoencoder; stage 131's 2 mm anchors) are as written. So are every threshold and interval
     of T1, K1, G1, J1, O1, D and N, and the 20-component partners of G1.
  5. **O1's readable own parts** are those the 2 mm or the 1 mm image reads at ≥ .10 (stage 144's rule with its two
     images replaced by these two).
  6. **The described parts run as a second CPU job, beside the first:**
     - stage 154's both-scan gap at 1 mm and 2 mm (20-unit autoencoders, seeds 1 and 2);
     - stage 148's swapped arm at 1 mm and 2 mm: the 20-unit autoencoder seed 42 against the contrastive code in
       seed 42's role cut to 20 components, with autoencoder seeds 1 and 2 as partners. Only the strong +
       acquisition base, with 1,000 permutations. The 17:45 (7 Dec) Cox caveat applies to its conversion test;
     - TwoNN of the 20-unit codes at both resolutions (stage 109's `adni_twonn.py score`, as stage 150 ran it), with
       no calibration;
     - each seed's cross-view top-1 at step 20,000 and its seconds per step, from the run logs.
- **Step 4 built, 10 Dec about 12:20.** Files in `causal/stage157/`:
  - `compare157.py` (130ad98ff307). It is stage 144's `high_res.py` comparisons with the resolutions, autoencoders,
    seeds and roles as parameters, stage 131's anchor cells with 1 mm as the new side, the replicas and the rules.
  - Pinned copies, unchanged: `high_res.py` (4c9401e5ba55), stage 154's `both_views.py`, stage 148's `swap_tests.py`,
    `leftover_tests.py` and `more_labels.py`, stage 144's ten modules (`adni_anchors.py` was already here),
    `measure_names.json`, stage 131's `score_codes.py` (e70cf6334aaa) and its `summary.py` as
    `stage131_summary.py` (2187f0d05af6).
  - `test_compare157.py` (df6d6cf6ed67): 9 tests pass, on stand-ins.
    - The parameterized C1 gap, C2 cell, D statistic and C4 (families, directions and maps) equal `high_res.py`'s
      own functions exactly, given stage 144's labels.
    - The anchor cell equals stage 131's with 1 mm as the new side; T1 reads a planted gain, and "unresolved" on
      noise.
    - The seed roles, and the 1 mm seeds found from the exports.
    - The rules end to end, including the provisional line. A replica off by .011 stops every verdict ("not read").
  - `job_s157d.sh core|described` (d33e8eb99ab8): Run:ai CPU, 16–32 cores, 64–128 GB.
    - Core: anchors, then C1–C4. The 1 mm maps come back only after the job's own check (keys, float16, 192³).
    - Described: both scans, the swapped arm, TwoNN.
  - `submit_s157d.sh` (7572d9ae0769; `DRY=1` passed at 12:17: tests, pinned hashes, replica sources, every input,
    the 1 mm exports' sha256, runai login).
  - `wait_s157d.sh` (0148bceffa69). It reads the rules into `causal/stage157/out/step4/rules.txt` once the core part
    is done, and again once the described part ends.
- **Step 4 submitted 10 Dec 12:31** as `burden-s157-step4` (core) and `burden-s157-step4d` (described), Run:ai CPU,
  after the 12:31 amendments. `submit_s157d.sh`'s checks all passed, and every copied file matches the PC's
  (`compare157.py` 130ad98ff307, `job_s157d.sh` d33e8eb99ab8). `wait_s157d.sh` (PID 1136232, log
  `causal/stage157/wait_s157d.log`) reads the rules into `causal/stage157/out/step4/rules.txt`.
- **Step 4 read, PROVISIONAL (seeds 1 and 2 only, seed 1 in seed 42's role; 10 Dec 12:31 amendments).** The core job
  ran 12:32–13:44 and the rules were read at 13:45. The described job ran 12:32–16:03, and the rules were read again
  at 16:05. Files are in `causal/stage157/out/step4/` (`rules.txt`, `rules.json`, `score.json`, `anchors.json`,
  `described.json`, `twonn.json`, the checked 1 mm maps and `figures/`). No subject IDs are in any copied file.
  - **Replicas hold, all exactly:** stage 131's 2 mm anchors 78/78; stage 144's 2 mm G 1/1; J2 20/20; O2's own-part
    R² 5,060/5,060 (largest difference .0000).
  - **T1: unresolved.**
    - Thickness: +.023 in T1; −.031 in FLAIR, with the 1 mm seeds below.
    - Hippocampus: +.009 in T1; +.029 in FLAIR, with the 1 mm seeds above.
    - Neither target gains or loses .05, and one cell exceeds .03, so it is not "no gain".
  - **K1: keeps** (no anchor drops by .05).
    - **FreeSurfer's T1 hypointensity (wmh) is read better at 1 mm:** +.113 in T1 and +.110 in FLAIR, with every 1 mm
      seed above every 2 mm seed (.48/.35 and .46/.38 against .30/.30 and .32/.29). The same holds linearly, raw and
      on all subjects.
    - Brain: +.061 in T1, apart. Ventricle: −.043 in both views, apart below.
  - **G1: unresolved.** G is +.136 [+.126, +.146] at 2 mm and +.122 [+.111, +.133] at 1 mm. ΔG is −.014 [−.026, −.003]:
    below 0, but not .03 below.
    - Stage 144's 14-unit 2 mm G is reproduced (.069).
    - With the 20-unit autoencoder, the 2 mm G over stage 131's three seeds is +.126.
  - **J1: partly.** Ā at 1 mm is +.015 [−.010, +.040] and at 2 mm −.007. The difference is +.022 [+.001, +.048].
  - **O1: no difference.** D at 1 mm is +.003 [−.014, +.020] over 44 readable own parts; the 1 mm − 2 mm difference
    is −.001.
  - **D: partly; N: the views differ.**
    - The shares are T1 .114 and FLAIR .137, with the top three directions at .47 and .50.
    - In T1 the first direction is unnamed. In FLAIR it is named by anatomy (.35; acquisition .21).
    - The same construction at 2 mm is unnamed in both views.
  - **Described.**
    - **Stage 154's both-scan gap, with the autoencoder given both scans:**
      - 2 mm: +.045 [+.035, +.056] (+.136 on the target's view alone);
      - **1 mm: −.053 [−.067, −.038]** (+.122 alone). With both scans, the 1 mm autoencoder predicts each contrastive
        seed better than the other seed does.
    - **Stage 148's swapped arm** (strong base with acquisition, 1,000 permutations):
      - 2 mm: shares .33/.35, leak .049, 15 of 29 associated;
      - 1 mm: shares .25/.27, leak .108, 7 associated.
    - **TwoNN** (no calibration): 1 mm seeds 12.0 and 13.0; 2 mm seeds 11.4–11.6.
    - **Training:** cross-view top-1 at step 20,000 is .969 and .962 at 1 mm (6.0–6.3 s/step), against .953–.978 at
      2 mm.
  - **Against the expectation:**
    - T1 unresolved, K1 keeps, J1 partly, O1 no difference and D/N not anatomy-dominated, as expected.
    - G1 was expected level or shrinking: it shrinks, by too little to count.
    - Not foreseen: the 1 mm codes read FreeSurfer's WMH anchor about .11 better, and the both-scan gap vanishes at
      1 mm.
  - **Reading (provisional until seed 42).** At 1 mm, as at 2 mm, nothing separates the objectives on anatomy, own
    parts or clinical labels. The contrastive-only content that a one-scan autoencoder misses (G about .12–.14) is
    fully recovered by the 1 mm autoencoder given both scans. The one resolution effect is that 1 mm reads white
    matter hypointensity better, for both codes.
- **10 Dec about 16:55: a post-hoc look, not a rule result.** The user suggested that the synthetic gap comes from
  factors read through their own parts, and from more small-scale features than the autoencoder can resolve. This
  breakdown was made after step 4's reading, over all 253 measures, so it is a lead to confirm, not a finding. It uses
  step 4's per-measure R² (`score.json` C3; AE seed 42; contrastive seeds 1 and 2; kernel; 982 subjects).
  - **The autoencoder falls behind more at 1 mm.** On whole measures, AE − contrastive over the readable measures
    is −.010 at 2 mm (190 measures; behind by ≥ .05 on 23, ahead on 10) and −.027 at 1 mm (194; behind on 60, ahead
    on 5).
  - **The largest deficit at 1 mm is FreeSurfer's T1 white-matter hypointensity (ST128SV): −.20 whole and −.20 own
    part.** Per view (contrastive seeds 1 / 2, AE, image):
    - whole, 2 mm: T1 .26/.27, .25, .26; FLAIR .30/.26, .21, .48;
    - whole, 1 mm: T1 .49/.33, .23, .29; FLAIR .47/.39, .21, .50;
    - own part (k = 5), 2 mm: T1 .05/.05, .01, .05; FLAIR .08/.07, .03, .29;
    - own part, 1 mm: **T1 .29/.10, .02, .08; FLAIR .29/.19, .02, .30.**
  - **Reading (provisional).** This is the synthetic pattern: a shared, small factor whose own part the contrastive
    code keeps at 1 mm and both per-view autoencoders drop.
    - The FLAIR autoencoder drops it too (.02), although the FLAIR image holds it (.30).
    - The T1 contrastive code reads it above the T1 image's components (.29 against .08).
    - The seeds differ (.29 against .10). The autoencoder side is one seed, and no both-scan autoencoder has read it.
  - **To be confirmed** under rules written before seed 42's 1 mm export exists.
- **12 Dec, 09:21–09:34 (multiview-crl-e0): seed 42's spare links cancelled; the three-seed rerun of step 4 built**
  (the user said "Yes" on 12 Dec to cancelling the links and submitting the rerun; the rerun itself was approved on
  11 Dec, "Ok let's do it").
  - Seed 42 trained in its first link (job 39205266, 10 Dec 12:31 to 11 Dec 20:49, arc-hpc-vm063). Its export reached
    Run:ai at 20:59 (sha256 c7ad31f66026, checked by `wait_s157c.sh`). The two spare links (39205267, 39205268) would
    only have redone the export; both were cancelled at 09:21, as seed 1's were.
  - Amendment 3 says step 4 runs again unchanged. `compare157.py` (130ad98ff307) finds the 1 mm seeds from the exports
    and puts seed 42 in its written role when it is there, so nothing in it changes.
    - `job_s157e.sh` (69d6919921b8) is `job_s157d.sh` with only its output folder changed (`adni/stage157/step4_3seeds`),
      so the provisional two-seed reading stays in `step4`.
    - `submit_s157e.sh` (5b1ca3247bd5) is `submit_s157d.sh` with all three 1 mm seeds required (seed 42's sha256 as
      recorded), the new folder, and the jobs `burden-s157-step4r` (core) and `burden-s157-step4rd` (described).
    - `wait_s157e.sh` (6949abd4ac7c) is `wait_s157d.sh` with the new folders; the rules go to
      `causal/stage157/out/step4_3seeds/rules.txt`.
  - The described part reruns unchanged too, so its both-scan gap again uses the readout that stage 177 A1 found
    defective for side-by-side views. Stage 181's cross-fitted reading (seeds 1 and 2 at 1 mm) remains the reference
    for that gap.
  - Dry run at about 09:25: every check passes up to the Run:ai login, whose token had expired. Not submitted yet.
- **12 Dec 12:59 (multiview-crl-e0): the three-seed rerun of step 4 submitted**, under the user's "Yes" of 09:34, once
  the user had renewed the Run:ai login.
  - `submit_s157e.sh` passed every check again: the tests, the three 1 mm exports' sha256, the inputs and the pinned
    files. It copied the files to the cluster with checksums.
  - `burden-s157-step4r` (core) and `burden-s157-step4rd` (described) were both running at 13:00.
  - `wait_s157e.sh` watches (PID 3037396 in `wait_s157e.pid`, log `wait_s157e.log`). It writes
    `causal/stage157/out/step4_3seeds/rules.txt`. Expected: core about 1 h 10 min, described about 3.5 h.
- **Step 4 read with all three seeds: the stage's reading (12 Dec 16:41–16:43, multiview-crl-e0).** The core job ran
  12:59–14:18 and the described job 12:59–16:40. `wait_s157e.sh` read the rules after each. Files are in
  `causal/stage157/out/step4_3seeds/`. Every copied file passed the subject-ID check, and the maps passed their own
  check (8 maps, 192³ float16). Seeds 42, 1 and 2 at both resolutions, seed 42 in its written role (`provisional:
  false`).
  - **Replicas hold, all exactly** (stage 131's anchors 78/78; stage 144's G 1/1, J2 20/20, O2 5,060/5,060; largest
    .0000).
  - **T1: unresolved**, as provisional. Thickness +.032 in T1 and −.035 in FLAIR; hippocampus +.039 in T1 and +.035
    in FLAIR (apart, 1 mm above). Nothing reaches .05 in both views.
  - **K1: keeps**, as provisional. Brain +.073 in T1, apart; ventricle −.043 | −.046, apart below.
    - **The 1 mm WMH lead shrinks with seed 42:** +.080 in T1, no longer apart (seed 42 reads .38 at 1 mm and .37
      at 2 mm), and +.096 in FLAIR, still apart (1 mm .42/.46/.38 against 2 mm .34/.32/.29). Provisional: +.113 and
      +.110, both apart. The linear, raw and all-subject readings agree: FLAIR apart, T1 not.
  - **G1: LEVEL** (provisional: unresolved). G is +.126 [+.116, +.137] at 2 mm and +.120 [+.110, +.131] at 1 mm;
    ΔG −.006 [−.018, +.007].
  - **J1: partly**, as provisional. Ā at 1 mm +.013 [−.012, +.038], at 2 mm −.012; difference +.024 [−.001, +.049].
  - **O1: no difference**, as provisional. D at 1 mm +.004 [−.013, +.019]; 1 mm − 2 mm +.001.
  - **D: partly; N: the views differ**, as provisional, but T1's part of N changes. With seed 42 as Y, T1's first
    direction is weakly named by anatomy (.22; acquisition .09), where seed 1 standing in left it unnamed. FLAIR's
    first is named by anatomy (.33; acquisition .19), as before. Shares T1 .166 and FLAIR .193 (provisional .114 and
    .137); top three .45 and .44. The same construction at 2 mm: shares .114 and .124, first directions unnamed in
    both views.
  - **Verdicts that differ from the provisional reading (amendment 3):** G1 (unresolved → level) and N's T1 view
    (unnamed → weakly named by anatomy). N's verdict, "views differ", is unchanged.
  - Described:
    - **Stage 154's both-scan gap:** 2 mm +.040 [+.030, +.051], 1 mm −.052 [−.065, −.038]. This reran the readout
      that stage 177 A1 found defective for side-by-side views, so it is not quoted. Stage 181's cross-fitted reading
      (2 mm .082, 1 mm .069; seeds 1 and 2) stays the reference: the gap survives both scans.
    - **Stage 148's swapped arm:** 2 mm shares .315 | .310, leak .074, 13 associated; 1 mm .240 | .279, leak .107,
      14 associated.
    - **TwoNN** (no calibration): 1 mm 12.0, 13.0, 12.7 (seeds 1, 2, 42); 2 mm 11.4, 11.5, 11.6.
    - **Training:** seed 42 at 1 mm reached cross-view top-1 .958 at step 20,000 (5.69 s/step, on CREATE).
  - **Reading.** The provisional reading stands, with one rule now settled. Going to 1 mm gains no fine anatomy (T1
    unresolved) and loses nothing elsewhere (K1 keeps). Both objectives read own parts alike (O1), the contrastive
    code adds partly to the clinical labels (J1), and the contrastive-only content a one-scan autoencoder misses is
    the same size at both resolutions (G about .12; G1 level). The one resolution effect, the WMH lead, is smaller
    with seed 42 (+.08 to +.10) and holds seed by seed only in FLAIR. The provisional reading's "fully recovered with
    both scans" was withdrawn after stage 177 A1 and stays withdrawn.
