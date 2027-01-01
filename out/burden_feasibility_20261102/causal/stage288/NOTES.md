### Stage 288: E512's best setup at narrower codes, beside the autoencoder at the same widths (training; claimed 21 Dec 10:58, rules written 21 Dec about 11:20, before this stage's code or any of its runs; desktop session 11a281fe; the user's words: "can we run a width comparison; find the best setup of e512 (no residual, early stopping etc) and run in at increasingly smaller widths of the dense code to see if the loss is optimised or any other metric improves. run an autoencoder comparison alongisde these")

- **Why.**
  - E512 is the contrastive model adopted after stage 260: the recipe's InfoNCE on the autoencoder's encoder (four
    stride-2 convolutions to a 64-channel 6³ map, flatten, one linear map 13,824 → 512). The **dense code** is that
    linear map's output, 512 units. It has only ever been trained at 512 units on ADNI.
  - **The best setup so far is stage 272's R_stop:** the scan alone as input (stage 267's R: no residual channel) and
    stage 267's early stopping (the checkpoint with the lowest held-out InfoNCE). It memorises least of the variants
    that cost nothing (median own-part drop .180 against E512's .467), reads the most held-out anatomy (M .281 whole,
    .232 own against .228 / .187) and agrees most across seeds (top-20 a .969 against .917). Nothing tried since beats
    it: G's coarser grid adds nothing (stage 280), C's extractor is not decided and memorises earlier (stage 273),
    strong augmentation costs anatomy (stage 266), VICReg costs, a shared encoder is no help (stage 267), TailCode and
    the prediction term are left out (stage 265).
  - Its code uses few of its 512 units: effective rank 30–37 on validation people at its stopping points, participation
    ratio 24–49. ADNI's held-out shared width reads about 25 (finding 9). So the question is whether a code trained
    narrower reaches a lower loss, or reads better on anything else, and whether the autoencoder changes with width
    the same way.
- **Known before these rules:** every result in HANDOFF and the stage notes by 21 Dec 10:58 (stages 272, 280, 281 and
  287 included). Nothing of this stage. In particular, known now: R's validation curves (stage 272's table: flat at
  .047–.060 from about 4,000 steps); stage 175's autoencoders' validation losses (512 units: T1 .2397–.2405, FLAIR
  .2911–.2945; 64 units: T1 .2430–.2449, FLAIR .2924–.2986; every view stopped on patience after 94–122 epochs).

#### Arms

- **C_w, the contrastive ladder, w = 256, 128, 64, 32, 16, 8.** Stage 267's R job with one change, `--content-units w`
  in place of 512: stage 267's trainer copy (`warm.py` cee2a4d38d02), `cold 20000 2000`, `--pool tail --t1key t1 --real
  --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units w
  --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual`. So: the scan alone, code
  batches (an anchor and its 31 nearest people in the run's own code, rebuilt every 500 steps), each view moved on its
  own by up to 3 voxels and 3°, AdamW at 1e-4, batches of 32, no prediction term, a checkpoint every 2,000 steps.
  Seeds 42, 1, 2; 20,000 steps; V100-32GB, one run per job. Runs
  `adni_n4_96_codebatch_predict0_c{w}_20k_j3_aeenc_scanonly_s{seed}`.
  - Every checkpoint (2,000 to 20,000) is exported on clean scans with stage 228's export (`export228.py`
    e39d2e2c8bc3), as stage 272 exported R's, and the run's validation curve is written.
- **C_512 is stage 267's R,** not retrained: its runs, stage 272's exports of all ten checkpoints and its curves. The
  ladder's only difference from it is the width.
- **The stopping point** of every run (C_512's included): stage 267's rule, unchanged. Among checkpoints 2,000 to
  20,000, the one with the lowest held-out loss in the trainer's evaluation (the training InfoNCE on consecutive
  batches of 32 of the 275 validation people's clean codes), the earlier on a tie. **C_w** below means each seed's code
  at its stopping point (C_512 = R_stop: 8,000 / 16,000 / 8,000 steps). **C_w,20** is its code at step 20,000
  (described).
- **A_w, the autoencoder ladder, w = 512, 256, 128, 64, 32, 16, 8.** Stage 175's `train_ae.py` (stage 157's,
  d78e55d1917a), unchanged: `bank_n4_96 --edge 96 --units w --seed s`, one network per view (the same encoder layers as
  E512, a mirrored decoder), AdamW at 1e-3, batches of 32, no moves. **Its own early stopping:** each view stops 50
  epochs after its lowest validation reconstruction loss (cap 1,000 epochs) and keeps the weights of that epoch.
  Seeds 42, 1, 2. A_512 and A_64 are stage 175's (the same trainer on a V100-SXM2-32GB); the other fifteen are trained
  here in one V100 job, in turn.
  - Each of the 21 autoencoders' reconstruction losses is recomputed from its saved weights on every split.

#### Measures (each read on C_w and on A_w)

- **Loss L, one number per seed, on the 156 test people** (they play no part in training, in the stopping point or in
  the autoencoder's patience):
  - **C:** the trainer's InfoNCE (each view standardised over the batch, cosine, the other view's codes as negatives,
    both directions summed, temperature .1) on the test people's clean codes, the mean over 100 fixed random splits of
    them into four batches of 32 (28 left out each time).
  - **A:** the trainer's reconstruction loss (squared error weighted 1.1 inside the brain and .1 outside, averaged
    within each person, then over people) on the test people, the mean of the two views.
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`, as stages 267 and 272 read it: the
  seeds' median view-averaged kernel R², averaged over the measures the image reads (192 of the whole table; 37 own
  parts), on the 272 held-out people; intervals from stage 181's shared subject resamples.
- **Memorisation (w ≥ 32):** stage 188's measure (stage 222's `memorisation.py`, ae0cecd5ed06) on each code's top 20
  principal components fitted on the training people (d* = .027), each seed's own part against the other seeds of its
  own width and family. At 16 and 8 units the same measure on all of the code's components is described only: d* and
  rule B's margin were set at 20 components.
- **Seed agreement a (w ≥ 32):** stage 260 S's top-20 a (kernel; stage 222's `seed_stability.py`, daf32adad324). At 16
  and 8 units, top-w a, described only (rule S's margin was set at 20 components).

#### Rules, for each family (C, A) and each width w against 512 in the same family

- **Rule L (loss):** **lower loss** if each of the three seeds at w is below each of the three at 512; **higher loss**
  if each is above; otherwise **no clear difference**. With no effect of width the six runs are exchangeable, so either
  word comes by chance with probability 1/20 at one width. It needs three seeds on both sides; with fewer, L is
  described. Each word is given with the median relative change.
- **Rule A (anatomy), each table (whole, own), held out:** stage 267's. Δ_A = M(w) − M(512), paired resamples.
  **costs anatomy:** Δ_A ≤ −.03, interval below 0; **gains anatomy:** Δ_A ≥ .03, interval above 0; **level:**
  |Δ_A| ≤ .01, interval inside ±.03; **unresolved:** anything else.
- **Rule M (w ≥ 32, each width alone):** stage 188's words. **not memorised:** every seed's drop under d* (.027);
  **memorised:** every seed's drop ≥ d* and memorised share (1 − new agreement / training agreement) ≥ .5; **partly:**
  anything else.
- **Rule B (w ≥ 32):** Δ_B = the median drop at 512 − the median drop at w; margin .08. **less memorisation:**
  Δ_B ≥ .08; **no difference:** |Δ_B| < .08; **more memorisation:** Δ_B ≤ −.08.
- **Rule S (w ≥ 32):** D = a(w) − a(512); margin .03. **agrees less:** D ≤ −.03, interval below 0; **agrees more:**
  D ≥ .03, interval above 0; **no different:** |D| < .03; **unresolved:** anything else.
- **Reading of each width.** Gains: rule L "lower loss", rule A "gains anatomy" on a table, rule B "less
  memorisation", rule S "agrees more". Costs: rule L "higher loss", rule A "costs anatomy" on a table, rule B "more
  memorisation", rule S "agrees less". **better:** a gain and no cost; **worse:** a cost and no gain; **mixed:** both
  (named); **no different:** neither. At 16 and 8 units the reading uses rules L and A only, and says so.
- **The answers, per family:**
  1. **The loss:** **optimised at a narrower width** if rule L reads "lower loss" at some width (named); **not
     optimised by narrowing** if no width reads "lower loss" and some read "higher loss"; **no width changes it
     clearly** otherwise.
  2. **Other measures:** the widths that read better, mixed and worse, with their words.
- **Contrastive against autoencoder, at each of the seven widths:** rule A's words on D_w = M(C_w) − M(A_w), paired
  resamples, each table: **the contrastive code reads more** (rule A's "gains"), **reads less** ("costs"), **level**,
  **unresolved**. Memorisation, agreement and loss are not comparable across the families by rule; their numbers are
  given side by side.

#### Gates (if R fails, nothing is read)

- **R (the references, from this stage's job):** C_512's stopping points re-derived from the curves are 8,000 / 16,000 /
  8,000; R_stop's own-part drops equal stage 272's (.179809, .234971, .113000), its held-out M equals stage 272's
  (.280704 whole, .232381 own) and its median top-20 a equals .968716; A_512's held-out M equals stage 251's (.240432,
  .184586) and its drops stage 272's (.017227, .008160, .006073); each within .002.
- **G_C (the contrastive loss code):** on the 275 validation people in the trainer's consecutive batches of 32, the
  scorer's InfoNCE at every exported checkpoint of every run equals the loss the trainer logged there within 1e-4. If
  it fails, rule L is not read for C.
- **G_A (the autoencoder loss code):** each view's recomputed validation loss equals the value its `training.json`
  records within 1e-4. If it fails, rule L is not read for A.
- **T (trained):** a contrastive seed counts if its curve holds all eleven evaluations (0 to 20,000, finite) and all ten
  checkpoints are exported, each holding E512's people in E512's order and recording its step. An autoencoder seed
  counts if both views stopped on patience before the cap (stage 175's precondition C) and its export holds E512's
  people in order. A width needs at least two seeds; with two, its reading says so.
- **L (trained, C):** for every seed, the training InfoNCE's 50-step average at step 20,000 is at most half its step-50
  value (stage 222's L1). A seed that fails is dropped and gate T reapplied.
- **A (stage 188's):** A_512's own part drops by d* or more in at most one seed; otherwise rule M reads "unresolved".

#### Plain explanations, named before the results

- **The InfoNCE's floor rises in fewer dimensions.** In a narrow code two random people's codes lie closer by chance
  (the cosine of random directions spreads as about 1/√w), so the negatives crowd the positive and the loss rises even
  for a code that separates people as well. A "higher loss" at 8 or 16 units need not mean a worse code. Read with
  anatomy, and with top-1 among the test people (described).
- **Less room to memorise.** A narrower code has fewer directions to spend on each person's identity, so it may
  memorise less for that reason alone. Rule A reads what it costs.
- **The readout at small widths.** The kernel readout fits 1,121 people; a narrow code has fewer directions to overfit,
  so it may read a little more for that reason. Stated, not measured.
- **The stopping point picks by noise** where the curve is flat (stage 272: R's seed 1 stopped at 16,000 steps by the
  fourth decimal). Every width uses the same rule on the same checkpoints.
- **The 512-unit rung is another submission** (stage 267, 19 Dec). A rerun moves a median drop by about rule B's
  margin (stage 267: K20 against E512, .083). Narrower rungs differ from it by that noise as well as by width.
- **Six widths, six comparisons.** Each word at one width can come by chance (rule L: 1 in 20 per direction); a word
  that stands alone between neighbours that read otherwise is weak evidence.
- **The autoencoder is limited by its decoder,** which blurs (stage 175: 512 and 64 units differ by .004 in validation
  loss). It may change little with width until the code is very narrow.
- **The starts differ by width only in the linear map.** Each seed's convolutions start from the same draw; the linear
  map's shape follows the width.

#### Described (no rule)

- Every seed's loss on test, validation and training people (the trainer's loss, the same random batches of 32 for
  training people), and the gap between training and test; cross-view top-1 among the 156 test people; each width's
  logged validation curve (held-out loss, top-1, effective rank) at every 2,000 steps, and its stopping points.
- Memorisation and agreement at 16 and 8 units; each code's participation ratio; every seed's training and new
  agreement, drop and memorised share.
- **Early stopping at each width:** C_w,20 against C_w (drops, held-out M).
- M on all 982 people with FreeSurfer anchors, both tables, every code.
- Each autoencoder's stopping epoch and epochs run per view.

#### Expectation (before results, low confidence)

- **C, loss:** no width reads "lower loss". 256 and 128 no clear difference; 64 no clear difference or higher; 32, 16
  and 8 higher (the floor above, and fewer directions than ADNI's shared content). So "not optimised by narrowing".
- **C, other measures:** 256 and 128 no different; 64 and 32 less memorisation (median drop under .10) with anatomy
  level or unresolved, so better or mixed; 16 and 8 cost anatomy, so worse. Agreement no different at 32–256 (R_stop's
  a .969 is near its ceiling).
- **A:** loss higher at 32 and below, no clear difference or higher at 64–256 (the decoder limits it); anatomy level
  at 64–256, costs at 16 and 8; not memorised at any width.
- **Contrastive against autoencoder:** the contrastive code reads more at 512 (R_stop .281 / .232 against ae512's
  .240 / .185) and down to 64; unresolved or level at 32 and below.

#### To build

- `job_train.sh WIDTH SEED` (stage 267's, arm R only, with the width; all ten checkpoints exported through links, as
  stage 272 did; the curve file), `job_ae.sh` (the fifteen autoencoders in turn, restart-safe, then the loss
  recomputation for all 21), `ae_loss288.py`, `score288.py` (cluster scoring and PC rules; stage 272's scorer
  adapted) and `test_score288.py`, `job_s288_score.sh`, `submit_s288.sh` (with `DRY=1`), `wait_s288.sh` (stage 267's
  watcher: a job runs while a pod of it runs; three terminal polls in a row).
- **Checked before submission:** the trainer copy at 8 and 16 units on the synthetic stand-in bank (`--real
  --cut-residual`, a few steps), exported with `export228.py` (finite codes of the right width, equal to the trained
  encoder on clean scans); gate G_C on that run; `train_ae.py` at 8 units for a few epochs on a stand-in and gate G_A;
  the tests; a dry run of the submission.

#### Runs as

- Eighteen V100 jobs (8 cores each; R trained at about .84 s a step, so about 5–5.5 hours with the exports), one V100
  autoencoder job (about 3.5–4 hours: stage 175 took about 14 minutes per autoencoder), then one CPU scoring job.
  Only aggregates come back. Each submission needs the user's OK, and Run:ai's login had expired at 11:00.

#### Built (21 Dec, 11:00–11:45; no rule above changed)

- Files (first 12 hex digits of sha256): `job_train.sh` b872623274ca, `job_ae.sh` 5fd8ab9e6e7f, `ae_loss288.py`
  d6041bd4d067, `score288.py` ad4a01d71ae4 (named in `job_s288_score.sh` 449308f9f6d7), `submit_s288.sh` ecffafd4145f (a88cdcd30af1 at the dry run; it now starts the watcher from memory),
  `wait_s288.sh` 8ebb31447af4, `check288.py` 8b5f3cbd3190, `test_score288.py` 2c8ed6b151fe. They use stage 267's trainer
  copy (`stage267/warm.py` cee2a4d38d02), stage 228's export (e39d2e2c8bc3) and stage 175's `train_ae.py`
  (d78e55d1917a), each checked on the PC and the cluster before submission.
- **Check (`check288.py`, record `check288.txt`): passes.** On the synthetic stand-in bank
  (`bank_causal_nofield_fixedpos`, 64 training and 64 validation people, its own T1 key `t1_04`; the jobs use `t1` as
  stage 267 did) the trainer ran with the job's flags at 8, 16 and 512 units for 6 steps, checkpoints every 2: the
  scan-only line printed; `report.json` records the width, `cut_residual` and the `ae` backbone; the curve file holds 4
  evaluations with effective rank. Every checkpoint's export records its step and holds finite codes of the right
  width, equal to the trained encoder's on clean scans (largest difference 0), in ID order. Gate G_C: the scorer's
  held-out loss and the trainer's logged one differ by at most 1.5e-06. `train_ae.py` at 8 units (3 epochs, a 96³
  stand-in) exits 0; gate G_A: `ae_loss288.py`'s recomputed validation loss equals `training.json`'s (gap 0, both
  views); `trained.npz` holds 8-unit codes for all three splits with IDs.
- **Tests (`test_score288.py`): the 9 word, loss and path tests pass** (the scorer's InfoNCE equals the trainer's torch
  loss within 1e-5 at 8, 16 and 512 units; the stopping rule equals stage 272's; the job scripts write where the scorer
  reads). The end-to-end test (stand-in exports, curves and autoencoder losses in the real layouts; anatomy faked)
  failed once on the stand-in itself: a noise ramp left 256 units' lowest validation loss at 2,000 steps by chance, not
  at the intended 6,000 (the scorer picked 2,000 correctly from that curve). The stand-in now places its draws by
  validation loss; with that change all 14 tests pass (run by the dry run).
- **Dry run (`DRY=1 bash submit_s288.sh`, 11:25): passes every check up to Run:ai's login**: the tests; `check288.txt`
  for these files; the trainer copy, export, autoencoder trainer, `adni_width.py`, the measures, `code_audit.py` and
  `stage187/` on the cluster are the expected ones; every input is on the cluster (stage 272's curves and 30
  exports, stage 267's logs, stage 175's six autoencoders, the bank, anchors, FreeSurfer table and manifest); no
  stage 288 run or folder exists. It stops at Run:ai: the login token has expired (since 11:00), so the user must
  run `runai login` on aicheadnode before submitting.
- Choices made in the build: the 512 rung reads stage 272's curves and checkpoint exports of stage 267's R runs;
  autoencoders at 512 and 64 are stage 175's, their losses recomputed in the autoencoder job beside the 15 new ones
  (gate G_A covers all 21); the 15 new autoencoders train one after another in one job, skipping any already finished;
  a pre-empted training job moves its partial run to `adni/preempted/` and retrains from step 0 (stage 267's rule);
  memorisation and agreement use the top min(20, w) components, so all components at 16 and 8 units (described only);
  the scoring job is CPU only (16 cores, 32 limit).

#### Submitted (21 Dec, 12:00–12:01; the user: "Logged in, submit")

- The user's Run:ai login landed at 11:54 (from 11:52 the token file on aicheadnode was still yesterday's). The
  submission (`submit.log`) passed every check again (tests, `check288.txt`, cluster checksums, inputs, free names),
  copied `job_train.sh`, `job_ae.sh`, `ae_loss288.py`, `job_s288_score.sh` and `score288.py` to the checkout's
  `stage288/` (checksums equal), and created nineteen jobs: `burden-s288-c{256,128,64,32,16,8}-s{42,1,2}` and
  `burden-s288-ae`. By 12:03 every one had a running pod on a Tesla V100-SXM2-32GB and had logged its start
  (Run:ai's list still said "Creating").
- `wait_s288.sh` runs from memory (PID 340728, log `wait.log`): it polls every 5 minutes, submits
  `burden-s288-score` (CPU) once all nineteen are done or gone, copies back the aggregates and reads the rules into
  `rules.txt`. Its first poll (12:01) found `burden-s288-ae` not yet listed; that job had a pod a minute later.
- At 12:05 all eighteen training runs had printed the scan-alone line once and passed step 100, at .92–1.05 s a step
  (R took about .84), so about 6 hours each with the evaluations and exports, if none is moved; the autoencoder job
  was training its first (256 units, seed 42). No error in any log.
- 21 Dec 14:57, watcher restarted (desktop session a9d51284, on the user's "Restart the watcher"). From 13:25 Run:ai's
  describe said "workload not found" for 9 of the 19 jobs; six of them (`ae`, `c256_s42`, `c256_s2`, `c128_s42`,
  `c128_s2`, `c64_s42`) got it three polls in a row and PID 340728 marked them failed at 13:37–13:43, while
  `runai training standard list` showed all nineteen Running 1/1 and their logs kept stepping. It would have
  submitted the scorer once the other thirteen were done, and `score288.py` scores whatever exports exist (listing
  the rest as missing), so those runs could have been left out. `wait_s288.sh` now takes each job's status from the
  list (Unknown, and not counted, when the list does not come back) and never counts a job as gone while its training
  log is still growing; everything after the wait loop is unchanged. New checksum fb7e7c398c97 (was 8ebb31447af4).
  Stopped 340728, started the fixed script from memory as before, appending to `wait.log`: PID 445299. Its first poll
  (14:58) has all 19 running, trainers at 11,850–13,500 steps, the autoencoder job 12 of 15. No DONE file yet.
- 21 Dec 16:48, two runs moved (reported by desktop session f6b2d08a at the user's request; checked here at 17:00):
  Run:ai stopped `burden-s288-c256-s1` at step about 19,200 and `burden-s288-c128-s2` at about 19,300 and started
  each again on a new V100 pod. `job_train.sh` moved the partial runs to `adni/preempted/<run>_1221_164836`
  (checkpoints 2,000–18,000, `model.pt`, `report.json`, the log) and trained from step 0 (stage 267's rule). The
  retrains are the same computation: their loss lines equal the first runs' to every printed digit through step 750,
  so the moves cost time only. At .82 s a step they should finish about 21:30–22:00; the watcher (PID 445299) then
  submits the scorer. By 17:00 the other seventeen jobs were done (15 DONE files) or exporting at step 20,000
  (`c256_s2`, `c128_s42`). No rule changed; nothing is read before all nineteen are in.

#### Interim read (rules written 21 Dec about 17:05, before the interim scoring ran; the user: "Score the rest now")

- **Why:** two contrastive runs (256 units seed 1, 128 units seed 2) were moved at 16:48 and finish about 22:00. The
  user chose to score what is finished now rather than wait.
- **What is scored:** the same scorer, unchanged (`score288.py` ad4a01d71ae4), on every export present when the job
  starts: C512 (stage 272), C64, C32, C16 and C8 (three seeds each), the finished seeds of C256 and C128 (two each),
  and all 21 autoencoders. One CPU job, `burden-s288-interim` (`job_s288_interim.sh`, a copy of the scoring job that
  writes to `adni/stage288/interim/`; the final scoring job and its files are untouched).
- **What is read:** the gates as written above, and the rules as written above at 64, 32, 16 and 8 units for the
  contrastive code and at every width for the autoencoder; contrastive against autoencoder at 512, 64, 32, 16 and 8
  units. **C256 and C128 are not read in the interim**, not even on their two finished seeds. Their third seeds are
  only late, not failed, so a two-seed reading now would give those widths two verdicts. `interim288.py` drops them
  from a copy of `score.json` before `score288.rules` reads it (codes, curves, losses, memorisation, agreement cells,
  anatomy rows, and the cross comparisons at 256 and 128). The interim read goes to `causal/stage288/interim/rules.txt`.
- **What the interim answers can say:** the autoencoder's answers are complete. The contrastive loss answer is
  provisional. "Optimised at a narrower width" would stand if one of 64 to 8 units has a lower loss, but 256 or 128
  could add to it. "Not optimised by narrowing" and "no width changes it clearly" can still change. The same holds for
  the lists of better, worse and mixed widths.
- **The final read replaces it.** The watcher's scoring job (all nineteen jobs) is read as planned. The autoencoder's
  numbers, and the contrastive numbers at 512 and 64 to 8 units, should come out the same in both reads (the same
  codes, folds and resamples). Any word that differs between the two is reported, and the final word counts.
- No rule above changes.
- **Built (17:00–17:09):** `interim288.py` 8d072accd93e, `test_interim288.py` c8c85672eedb, `job_s288_interim.sh` 171eaeca6fe2, `submit_s288_interim.sh` 984cdb4fe3a7, `wait_s288_interim.sh` 1192d26432bd, `test_score288.py` 2c8ed6b151fe. `test_interim288.py` (6 tests) passes: on test_score288's stand-in with the two
  moved runs' curve and exports removed, the scorer runs end to end; the interim read gives 256 and 128 units no reading
  ("not read in the interim"), names neither anywhere below its header, and gives every other width, both families,
  the same words as a plain read of the same scores (which would have read 256 and 128 on two seeds); the contrastive
  answers carry "PROVISIONAL", the autoencoder's do not. `job_s288_interim.sh` differs from `job_s288_score.sh` only in
  its output folder, its messages and its subject-ID check (its own three files). Dry run (17:09): every check passes;
  the seventeen jobs other than the two moved runs are DONE.
- **Submitted 17:11** (the user's "Score the rest now"): `burden-s288-interim` (CPU, 16 cores) started at 17:11:26 with
  `score288.py` ad4a01d71ae4; `wait_s288_interim.sh` runs from memory (PID 547302, log `wait_interim.log`). Its first
  lines: 59 codes loaded, missing only the moved runs' step-20,000 exports (`C128at20_s2`, `C256at20_s1`); 1,121
  training and 431 new people (275 validation); gate G_C's largest gap 7.5e-08 over every checkpoint loaded; C512's
  stopping points 8,000 / 16,000 / 8,000 (gate R's). The final watcher (PID 445299) is unaffected.

#### Interim read: results (21 Dec 17:56; contrastive 256 and 128 units held out; the final read replaces it)

- The job ran 17:11–17:55. Its read is `interim/rules.txt` (and `rules.json`, `score.json`, `finals.txt`; aggregates
  only, each checked for subject IDs). **Every gate passes.** Gate R: C512's stops (8,000 / 16,000 / 8,000), own-part
  drops, M and agreement a, and A512's M and drops, all equal the stage 272 and 251 values within 1e-6 (the rule
  allows .002). Gate G_C: largest gap 7.5e-08 over 150 checkpoints. Gate G_A: largest gap 6.9e-09 over 42 views. Gate
  T kept all three seeds at every width read. Gate A passes.
- **Contrastive code, against C512** (test InfoNCE .0534 / .0565 / .0508 for seeds 42 / 1 / 2):
  - 64 units: loss **no clear difference** (median 1.19 times C512's; seed 2's .0562 sits below C512's highest, .0565).
    Anatomy **costs** on the own measures (Δ −.031 [−.041, −.020]) and is unresolved on the whole table (−.024).
    Memorisation **no difference** (own-part drop .180 against .180). Agreement **no different** (a .959 against .969).
    Reading: **worse**.
  - 32 units: **higher loss** (1.20 times). Anatomy **costs** in both tables (−.057 whole, −.078 own). Memorisation **no
    difference** (.189 against .180). **Agrees less** (a .932 against .969). Reading: **worse**.
  - 16 units: **higher loss** (2.34 times); anatomy **costs** (−.095 / −.122). Reading: **worse** (rules L and A only).
  - 8 units: **higher loss** (6.82 times); anatomy **costs** (−.118 / −.160). Reading: **worse** (rules L and A only).
  - Answers, provisional until 256 and 128 are read: the loss is **not optimised by narrowing**; on the other
    measures 64, 32, 16 and 8 are worse, and no width is better.
- **Autoencoder, against A512** (test reconstruction loss .2728 / .2715 / .2713): 256 and 128 units **no different**
  (loss 1.001 and 1.013 times, no clear difference; anatomy unresolved, −.011 to −.016; memorisation no difference;
  agreement no different). 64 units **worse** (anatomy costs on the own measures, −.032; loss no clear difference).
  32, 16 and 8 units **worse** (higher loss, 1.04, 1.11 and 1.18 times; anatomy costs in both tables). No autoencoder
  memorises at any width (largest own-part drop .024). Answers, complete: **not optimised by narrowing**; worse at 64
  to 8 units, no different at 256 and 128.
- **Contrastive against autoencoder** (held-out M, contrastive minus autoencoder): the contrastive code **reads more**
  at 512 units (whole +.040, own +.048) and at 64 units (+.035, +.049). On the own measures it also reads more at 32
  (+.032) and 16 units (+.040), where the whole table is unresolved (+.023, +.017). At 8 units both are unresolved
  (+.026, +.015).
- **Against the expectation written before results:** right that no width lowers the contrastive loss, that 32, 16
  and 8 units raise it, that anatomy costs at 16 and 8, and that the contrastive code reads more down to 64 units.
  Wrong on memorisation: narrowing to 64 or 32 units does not reduce it. Anatomy costs start earlier than expected,
  at 64 units on the own measures and at 32 on both tables.
- Described (no rule): the participation ratio (roughly, how many dimensions carry the code's variance) is 36–45 at
  512 units, 33–36 at 64, 28–30 at 32, 14–15 at 16 and 7–8 at 8; the trainer's effective rank at the stop is 28–31,
  24–26, 13–14 and about 7. So E512's code spreads over about 40 dimensions: 64 units barely constrain it, 32 and fewer
  do. The autoencoder's ratio falls with every halving (39–43 at 512, 28–36, 22–25, 19–21, 12–14, 10–11, 6 at 8).
  Training on to step 20,000 raises the contrastive code's memorisation at every width (own-part drops .305, .281,
  .358, .523 and .391 at 512 to 8 units, against .180, .180, .189, .183 and .219 at the stop) and moves held-out M by
  less than .01 in either table.
- Plain explanation for the loss (not tested here): when the code has fewer dimensions than the content that tells
  people apart, InfoNCE cannot separate them as well, so its floor rises. That fits 16 and 8 units; it says nothing
  about 64. "Less room to memorise" is not borne out at 64 or 32 units.

#### Final scoring (21 Dec 21:51–; no rule above changed)
- c128_s2 finished 21:23 and c256_s1 21:48; `wait_s288.sh` submitted `burden-s288-score` at 21:51. From 22:22 Run:ai's
  list no longer showed that job, and the watcher's scoring loop, which still counted list absence as lost (the 14:57
  log-growth fix covered only the training jobs), took three polls of it as the end. At 22:27–22:29 it copied back a
  `score.json` written at 22:05, before anatomy, and read nothing ("score.json is missing or incomplete"). The job was
  still running: its own log had no restart, and `score.log` had written the anatomy "whole" line at 22:25:56 (the
  anatomy step reads every code twice, about 20 minutes each). The three runs that list showed "Running 0/1"
  (c256_s1, c128_s1, c64_s42) had all finished, with DONE files and no new log lines.
- `finish_s288.sh` (3c9e4bfe2667, PID 700547, started 22:34 from memory; it submits nothing) waits for the job's log
  to say "scoring DONE", copies back the same files with the same subject-ID check and reads the rules, as the
  watcher's last part does. It reads nothing if neither log changes for 50 minutes.
- Finished: the job wrote "scoring DONE" at 22:43:19 (no restart); `finish_s288.sh` copied 110 files (none held back
  for a subject ID) and read the rules at 22:46 (`rules.txt`, `rules.json`).

#### Final read: results (21 Dec 22:46; all 19 jobs; replaces the interim read)
- **Gates:** all pass. R: C512's stops (8,000 / 16,000 / 8,000), own-part drops, M and agreement, and A512's M and
  drops, equal stages 272 and 251 within 1e-6. G_C 7.5e-08 over 210 checkpoints; G_A 6.9e-09 over 42 views; gate T
  keeps all three seeds of every code; gate A passes. 63 codes loaded, none missing; 1,121 training and 431 new people
  (275 validation); anatomy on 710 training and 272 held-out people with FreeSurfer anchors.
- **Against the interim read:** every line for the autoencoder, for contrastive 64 to 8 units and for contrastive
  against autoencoder at 512, 64, 32, 16 and 8 units is the same, word for word and digit for digit. Gate R's drops
  differ from the interim's in the 15th decimal place. The only new lines are those for 256 and 128 units.
- **Contrastive, 256 units: no different.** Rule L no clear difference (test loss .0582 / .0516 / .0517 against
  .0534 / .0565 / .0508; median −3.2%: two seeds below 512's median, none below all three of 512's). Anatomy: whole
  level (−.0046 [−.0094, −.0002]), own unresolved (−.0165 [−.0232, −.0090]). Memorised; rule B no difference (median
  drop .120 against .180, Δ_B +.059, under the .08 margin). Agreement no different (a .973 against .969).
- **Contrastive, 128 units: no different.** Rule L no clear difference (.0589 / .0609 / .0520; median +10.3%).
  Anatomy unresolved in both tables (whole −.0147 [−.0206, −.0075], own −.0155 [−.0240, −.0045]). Memorised; rule B
  no difference (.232 against .180, Δ_B −.052). Agreement no different (a .960).
- **Answers, final.** Contrastive: the loss **not optimised by narrowing**; other measures: better none, mixed none,
  worse 64, 32, 16 and 8 units, no different 256 and 128. Autoencoder (as in the interim read): **not optimised by
  narrowing**; worse 64 to 8 units, no different 256 and 128.
- **Contrastive against autoencoder at 256 and 128 units:** the contrastive code **reads more** in both tables (256:
  whole +.0464, own +.0444; 128: +.0381, +.0487). So it reads more at every width from 512 to 64 units in both tables,
  and on the own measures also at 32 and 16.
- **Against the expectation written before results:** right on the contrastive loss at every width (256, 128 and 64
  no clear difference; 32, 16 and 8 higher; not optimised by narrowing), on 256 and 128 reading no different, on the
  costs at 16 and 8, on the autoencoder's loss and memorisation, and on the contrastive code reading more down to 64
  units. Wrong on memorisation at 64 and 32 (no less), so on 64 and 32 being better or mixed (both worse); on
  agreement at 32 (agrees less); on the autoencoder's anatomy at 256 and 128 (unresolved, not level) and at 64 (costs
  on the own measures); and on the own table at 32 and 16, where the contrastive code still reads more.
- Described (no rule): at 256 and 128 units every anatomy interval lies below zero, in both families (contrastive
  −.015 to −.017, except 256's whole table at −.005; autoencoder −.011 to −.016), but inside the .03 margin. So each
  halving costs a little anatomy and none gains. The contrastive memorisation medians do not follow width (512 to 32
  units: .180, .120, .232, .180, .189). Participation ratio 32–36 at 256 units and 38.5–46.4 at 128 (36–45 at 512);
  the trainer's effective rank at the stop 28–31 and 32–38. Stopping points 6,000 / 8,000 / 8,000 at 256 units and
  12,000 / 18,000 / 12,000 at 128. Training on to step 20,000 raises memorisation there too (own-part drops .310 and
  .288, against .120 and .232 at the stop) and moves held-out M by less than .01 (largest +.0086, 256 units' own
  table).
- **Verdict:** narrowing E512's dense code lowers no held-out loss and improves no other measure; the autoencoder
  behaves the same. 256 and 128 units are no different from 512 by every rule, with small anatomy losses inside the
  margin. From 64 units down anatomy costs, and from 32 down the loss rises. At every width from 512 to 64 the
  contrastive code reads more anatomy than the autoencoder.
