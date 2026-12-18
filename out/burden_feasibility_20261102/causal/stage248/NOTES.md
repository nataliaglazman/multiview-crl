# Stage 248: rules and readings

Claimed 17 Dec 10:28 by session c9201e90, started by desktop session 772b0187 for the normalization issue of the
17 Dec audit of a Codex review. The user's words to this session: "Submit it" (11:46, to submitting `burden-s248`).
Read 13:05: R248a "partly different", ~~R248b "near"~~ [withdrawn 17 Dec 22:28: correction 1, at the end]; the
training arm is the user's choice.

**The issue.** The recipe rebuilds its batches every 500 steps (`--code-batches 500 --code-neighbours 31`): each
batch becomes an anchor and its 31 nearest training subjects in the current code. The rebuild computes that code with
`features()`, which puts TailCode in evaluation mode. TailCode's BatchNorm gauge (the per-feature standardization of
the 448 pooled features before the head) then uses its stored running statistics, not the statistics of the subjects
being coded. Those statistics are a running average (momentum .1, so about the last 10–20 batches) over training
batches that are themselves neighbourhoods of jittered images. On ADNI they are far off: stage 131 seed 42 at step
20,000 reads held-out cross-view top-1 .645 with them and .978 with the gauge recomputed on the clean training images
(`warm.recalibrated_pool`, stage 73), and across 25 ADNI runs' final checkpoints the gap is +.08 to +.40. Exports
recompute the gauge (stage 73), so no stage's scores are affected. Only training's choice of neighbours is. The same
code is in the cluster's trainer copies (stage 220's `warm.py`, lines 1997–2000).

### Stage 248: do the ADNI recipe's code batches pick other neighbours under the stored gauge than under the recomputed one? (no training; one CPU job; written 17 Dec 10:40, before any code or result)

- **Terms.**
  - **Stored gauge:** TailCode's BatchNorm running statistics as the checkpoint holds them. This is what the rebuild
    used.
  - **Recomputed gauge:** the same BatchNorm with each view's mean and variance recomputed over the clean images of
    all training subjects, the network frozen (`recalibrated_pool`). Every export uses it.
  - **Neighbours:** a subject's 31 nearest training subjects, found exactly as the rebuild finds them:
    `cb.nearest_neighbours` on the subject's T1 and FLAIR codes side by side (40 columns, each standardized over the
    training subjects, Euclidean distance, the subject itself excluded).
  - **Overlap O:** for one subject, the share of its 31 stored-gauge neighbours that are also among its 31
    recomputed-gauge neighbours (0 to 1; by chance 31 / 1,120 = .028). O is the median over the 1,121 training
    subjects.
  - **Rank K:** for one subject, the median rank of its 31 stored-gauge neighbours in the recomputed code (rank 1 =
    its nearest other subject, distances as the rebuild computes them). K is the median over subjects. If training's
    batches were the intended ones, K = 16 (ranks 1–31). If they were uniform random batches, K ≈ 560.
- **Checkpoints.**
  - **A (the rules): stage 220's CV seeds 42, 1, 2.** Stage 131's recipe trained on V100s by stage 220's trainer copy,
    which with its flags off trains exactly as the cluster's original (stage 220's copy check). They kept a checkpoint
    every 2,000 steps. A checkpoint at step t is exactly the state the rebuild at step t + 1 used (the loop saves after
    step t's update; evaluation changes no state; rebuilds run at steps 1, 501, 1,001, …). So the nine checkpoints at
    2,000–18,000 are the states of the rebuilds at steps 2,001–18,001. Step 20,000 had no rebuild after it and is
    described.
  - **B (described): stage 131's seeds 42, 1, 2** (the C seeds stages 187–240 read; A100). Only step 20,000 was kept.
  - **C (described; PC, synthetic, no ADNI data): stage 97's ten 10-unit main-bank recipe runs** (seeds 66–75, the
    paper's fresh seeds; 2,000 training subjects), step 20,000 only. Stage 78 found the stored statistics barely matter
    for evaluation on the synthetic banks. C asks whether that holds for the neighbours too, which bears on how the
    paper describes code batches.
- **References** (computed at every checkpoint; the rules read the first):
  - **Gauge noise, N_b and K_b.** The recomputed gauge from 20 bootstrap resamples of the training subjects (seed
    248). For each resample, O and K of its neighbours against the full recomputed gauge's. N_b is the lowest of the
    20 overlaps and K_b the highest of the 20 ranks. This is how far the neighbours move under the smallest honest
    change of the gauge: its own estimation noise, about what a running gauge would carry if its batches were uniform.
  - **Training's drift, T:** the overlap between the recomputed-gauge neighbours at a checkpoint and at the next one
    (2,000 steps, four rebuilds, later).
  - **Gauge offsets:** per pooled feature, |stored mean − recomputed mean| / recomputed SD, and stored SD / recomputed
    SD; median and 90th percentile per view.
  - **Cross-view top-1 on training subjects** under each gauge, and the share of subjects with O ≤ .5.
- **Rule R248a, overlap (A, the nine rebuild checkpoints):**
  - **"same"**: O ≥ N_b − .05 at all nine checkpoints in all three seeds. The stored gauge moves the neighbours no
    more than the gauge's own noise, give or take about 1.5 of 31.
  - **"mostly different"**: O ≤ .50 at 5 or more of the nine checkpoints in at least 2 of 3 seeds. Most of a batch's
    31 were not the intended subjects at most rebuilds.
  - **"partly different"**: anything else.
- **Rule R248b, closeness (A, the same checkpoints):**
  - **"near"**: K ≤ 31 at all nine checkpoints in all three seeds. Training's typical neighbour still sat inside the
    intended neighbourhood's size, so the swaps were at its edge.
  - **"far"**: K ≥ 112 (a tenth of the training subjects, about four times the intended size) at 5 or more of the
    nine checkpoints in at least 2 of 3 seeds. The batches were loose regions, not neighbourhoods.
  - **"in between"**: anything else.
- **What follows** (fixed now):
  - R248a "same": the stored gauge does not change training's batches on ADNI. No training arm. The rebuild is fixed
    in new trainers as hygiene.
  - R248b "far", whatever R248a reads: training's batches were not neighbourhoods of the code the exports read. The
    training arm below is proposed with written rules, for the user to decide. The ADNI recipe's description gets a
    note: its batches were built in the stored gauge.
  - Anything else: described. The arm is the user's choice.
- **Plain explanations, named now:**
  - **Neighbour sets are fragile.** With about 15 effective dimensions (ADNI's held-out width, stage 244), a
    subject's 31st and 60th nearest sit at nearly the same distance: the k-th neighbour's distance grows about as
    k^(1/15), and (60 / 31)^(1/15) ≈ 1.045. So any small change can swap many neighbours at the edge. N_b and K_b
    measure this, and R248a reads O against N_b.
  - **CPU against GPU arithmetic.** Training rebuilt on a GPU; this job recomputes on CPUs. Gates G1 and G2 bound it.
  - **Training's own drift between rebuilds:** T, described.
  - **The stored statistics as plain estimation noise:** the bootstrap's noise. Anything beyond it comes from what
    the stored statistics average: neighbourhood batches (their mean is the neighbourhood's, their spread smaller than
    the population's where the code separates subjects) of jittered images.
- **Gates** (A and B; any failure stops the job with no reading):
  - **G1, the training logs.** At every checkpoint, three cross-view top-1 values the training log printed are
    recomputed, each within .01 (about 3 of 275 subjects):
    - "val top-1": the 275 validation subjects, stored gauge;
    - "(train …)": the first 275 training subjects, stored gauge. These are the rebuild's own codes;
    - "recalibrated top-1": the validation subjects, recomputed gauge.
  - **G2, the exports** (step 20,000; stage 220's and stage 131's exports): the stored and recomputed gauge statistics
    match the export's (largest mean difference ≤ .001 recomputed SD; largest variance ratio within 1 ± .001). The
    neighbours from the export's training codes overlap this job's recomputed-gauge neighbours at mean ≥ .99.
  - **G3, before submission:** the stand-in test passes (below).
- **The stand-in test** (PC, CPU, synthetic, before any ADNI run) must show:
  - the one-pass computation (one backbone pass per checkpoint, both gauges applied to the same pooled features)
    equals `features()` with the stored pool and with `recalibrated_pool` (largest difference ≤ 1e-5);
  - on a tiny `--real` run trained for a few steps with `--keep-checkpoints` and a rebuild every 2 steps, the stored-gauge
    neighbours this stage computes from the checkpoint at step t equal, exactly, the neighbours training built at step
    t + 1 (recorded by wrapping `cb.nearest_neighbours` in the training process);
  - G1 and G2 pass on that run's own log and export, and fail on a log value off by .02 and on an export gauge off by
    1%;
  - a code compared with itself reads O = 1 and K = 16; a planted gauge offset lowers O;
  - the rules behave as written on made-up overlaps;
  - no subject ID (stand-in IDs in ADNI's format are planted) reaches the outputs.
- **Expectation** (written now, low confidence): R248a "mostly different", R248b "in between" (K about 40–150). The
  lowest overlaps where the log's stored-gauge training top-1 was lowest (CV seed 42 at step 6,000 reads .26 there;
  recalibrated .889 on validation). B like A. C "same", or O ≥ .8, as stage 78 found the stored statistics barely
  matter there.
- **Described:** step 20,000 of A; B; C; N_b, K_b, T; the offsets; top-1 on training subjects under each gauge; the
  share with O ≤ .5; and how O follows the log's stored-gauge training top-1 across checkpoints (if it does, the
  existing logs of all 25 ADNI runs show where their batches were off).
- **The job.** One CPU-only Run:ai job, `burden-s248` (32 cores), about 1–3 hours. It reads the 33 checkpoints,
  `adni/bank_n4_96`'s training and validation images, the training logs and the exports. Each batch of images is read
  once and passed through every checkpoint. It writes `adni/stage248/score.json` and `rules.txt`; only those and the
  job log come back, each checked for a subject ID. C runs on the PC (`run/synthetic.json`).
- **Amendment A1 (17 Dec 11:25, from the stand-in test, before any ADNI result).**
  - **Found.** The stand-in run's own export, made on the PC's RTX 3090, missed G2. Its recomputed gauge differs from
    this job's CPU recomputation by up to .009 SD in a mean and 3% in a variance. Its training codes still give the
    same neighbours (mean overlap .9995).
  - **The cause is cuDNN's TF32 convolutions,** which PyTorch turns on by default on Ampere GPUs (RTX 3090, A100). On
    the same GPU with TF32 off, the recomputed gauge matches the CPU's to 5e-6 SD and 6e-5 in variance
    (`tf32_check.txt`). Stage 220's CV exports were made on V100s, which have no TF32. Stage 131's were made on A100s,
    so their gauge statistics, and stage 131's own rebuilds, carry TF32 rounding.
  - **G2 from now on:**
    - the stored statistics match exactly (largest difference ≤ 1e-6; both come from the same checkpoint file);
    - the export's training codes give the same neighbours as this job's recomputed gauge (mean overlap ≥ .99, as
      before);
    - the recomputed statistics keep the old tolerances (≤ .001 SD, variance within 1 ± .001) for exports made without
      TF32 (A, stage 220's). For B's A100 exports they are described, not gated.
  - **Scope of the gates.** A's gates decide the reading: any failure there stops it. A failure in B withholds only
    B's description, since B is described anyway. (As first written, any failure stopped everything.)
  - **The stand-in test** now makes the run's export twice: on the CPU (strict G2 must pass, as for A) and on the GPU
    with TF32 on (strict G2 must fail on the recomputed statistics, and the TF32 form must pass, as for B). "An export
    gauge off by 1%" becomes three checks: a recomputed variance off by 1% fails the strict form; stored statistics off
    by 1% fail both forms; training codes of other subjects (rows shuffled) fail both forms.
  - Nothing else changes.
- **Built (17 Dec 11:40, session c9201e90; not submitted).**
  - Files (`causal/stage248/`):
    - `overlap248.py` (5801877854e0): `measure` and `rules`;
    - `record_rebuilds.py` (20b9075b64b3): the test's wrapper that saves each rebuild's neighbours;
    - `test_overlap248.py` (2d779aea264e);
    - `tf32_check.py` (d2327fc3f021) with `tf32_check.txt`;
    - `job_s248.sh` (b786ea7beba1), `submit_s248.sh` (2ba85d5b0996), `wait_s248.sh` (7aaf26b293cb, stage 247's
      watcher with the stage number changed).
  - **The stand-in test passes, 36 of 36 checks** (`test_overlap248.log`). Its run trained once (12 steps, about 35
    minutes on the loaded PC). The amended checks were rerun on that same run with `--keep`, so the log shows the
    rerun.
    - The one-pass codes equal `features()` with the stored pool and with `recalibrated_pool` exactly (difference 0),
      and so do the recomputed gauge statistics.
    - **The stored-gauge neighbours computed from the checkpoints at steps 4 and 8 equal, row for row (64 of 64), the
      neighbours training built at steps 5 and 9.** So the measurement reproduces training's batches exactly when the
      arithmetic is the same.
    - G1 passes on the run's own log (largest difference .0005, the log's rounding).
    - Strict G2 passes on the CPU export (every difference 0). The GPU export (TF32 on) fails strict G2 and passes its
      TF32 form (neighbour overlap .9995).
    - G1 fails on a log value off by .02. G2 fails on a recomputed variance off by 1% (strict form), on stored
      statistics off by 1% (both forms) and on shuffled training codes (both forms; neighbour overlap .47).
    - A gate failure in a described group withholds only that group. One in group cv stops the reading.
    - A code against itself reads O = 1 and K = 16. A planted gauge change lowers O to .81–.87 (chance at 64 subjects
      is .49).
    - The rules read made-up overlaps as written, including the edges.
    - No planted subject ID reaches score.json or rules.txt.
  - The modules the job imports are identical on the PC and the cluster: stage 220's copy (f7e9b6412679),
    `code_audit.py`, `batch_price.py`, `reference/flags.txt`, `data/cluster_batches.py`,
    `training/main_conv_synthetic.py`, `training/encoder_args.py`, `eval/adni/encoder_modality_gap.py`.
  - **`DRY=1 bash submit_s248.sh` passes (11:38).** Every input is on the cluster: 30 CV checkpoints, 3 stage 131
    checkpoints, 6 logs, 6 exports and the bank's training and validation arrays. Run:ai is logged in, and there is
    no `burden-s248` job, no `adni/stage248` and no `logs/stage248.log`. Nothing was copied or submitted.
  - **Timing.** On the PC's CPU (load about 10), one 96³ subject pair through one checkpoint takes 0.19 s at 8 threads,
    with peak memory about 3 GB per batch of 32. The job passes 1,396 subjects (1,121 training, 275 validation) through
    33 checkpoints, about 46,000 pair-checkpoints: roughly 1–2 hours on 32 cores.
  - **To submit (needs the user's OK):** `bash out/burden_feasibility_20261102/causal/stage248/submit_s248.sh` from
    the repo root. It repeats the checks, copies `overlap248.py` and `job_s248.sh` to the cluster's `stage248/`,
    submits `burden-s248` and starts `wait_s248.sh` (PID in `run/wait.pid`), which copies back `score.json`,
    `rules.txt` and the log.
- **Submitted 17 Dec 11:46 on the user's "Submit it"** (`burden-s248`, CPU; checks repeated and passed; `overlap248.py`
  and `job_s248.sh` copied with matching checksums). Running at 11:46 on 32 threads (80 CPUs visible, torch 2.3.1):
  33 checkpoints, 1,121 training subjects. `wait_s248.sh` (PID in `run/wait.pid`, log `run/wait.log`) copies back the
  aggregates.
- **C read (17 Dec 11:43; PC, synthetic, described only; `run/synthetic.json`, `run/synthetic.txt`).** Stage 97's
  ten 10-unit recipe runs at step 20,000 (no other checkpoint was kept), 2,000 training subjects, on the PC's GPU.
  TF32 does not enter this comparison: both gauges are applied to the same pooled features.
  - **O .48–.68 (median .60).** Training's batches shared about 60% of their 31 with the intended neighbours. Gauge
    noise keeps 30 of 31 in every run (N_b .968), so the neighbour sets are not fragile here: the change is the stored
    gauge's. Share of subjects with O ≤ .5: .02–.55 (median .13).
  - **K 20–33 (median 23.5; intended 16; gauge noise 16).** ~~The swapped-in subjects sat just beyond the intended
    neighbourhood. By R248b's words, "near" in 9 of 10 runs (seed 67: K 33).~~ [withdrawn 17 Dec 22:28: correction 1.
    In the 9 runs whose median subject keeps 16 or more of its 31, K is set by the kept neighbours. In seed 67
    (median O .484), K 33 is the rank of one of the median subject's nearest swapped-in subjects, not of the rest.]
  - Gauge offsets: median mean shift .15 SD in each view (90th percentile .53 T1, .42 FLAIR); median SD ratio .90 /
    .84 (10th percentile .43 / .40, 90th 1.68 / 1.37).
  - Cross-view top-1 among all 2,000 training subjects: stored .42–.92, recomputed .62–.82, with no consistent
    direction.
  - **Expectation** (C "same", O ≥ .8): wrong. The paper's synthetic code batches were built in the stored gauge too.
    At step 20,000 about 60% of each batch was the intended 31 nearest~~, and the rest sat just beyond them~~
    [withdrawn 17 Dec 22:28: correction 1]. So "an
    anchor and its 31 nearest subjects in the current code" describes them only approximately. Whether that changes
    any synthetic finding is not measured here; stage 78 found the stored statistics change one evaluation verdict of
    55.

### Reading (17 Dec 13:05, session c9201e90; `run/rules.txt`, `run/score.json`; the rules of 10:40 with A1)

- **The job** ran 11:46–12:49 on 32 CPU threads (torch 2.3.1): 33 checkpoints, 1,121 training and 275 validation
  subjects. Only `score.json`, `rules.txt` and the log came back, each checked for subject IDs.
- **Gates pass.**
  - G1: all three log values are reproduced at all 33 checkpoints (largest difference .0005 in A and .0019 in B,
    against .01).
  - G2 for A (strict form): stored statistics exact (difference 0). Recomputed means are within 5.5e-6 SD and
    variances within 5e-6 of the exports'. The exports' training codes give the same neighbours (overlap 1.0).
  - G2 for B (TF32 form): stored statistics exact; neighbour overlap .998–.999. The recomputed statistics differ by
    .004–.013 SD in a mean and about .15% in a variance, TF32's size (A1; described).
- **R248a: "partly different."** At the 27 rule checkpoints O is .71–.81. The median subject's stored-gauge batch
  shares 22–25 of its 31 with its 31 nearest in the recomputed code. The gauge's own noise keeps 29–30 (N_b
  .935–.968), so the change comes from the stored statistics, not from the fragility of 31-neighbour sets. No
  checkpoint comes near "mostly different": the share of subjects with O ≤ .5 is at most .021 (median .002).
- **R248b: "near" by its letter; withdrawn as a reading (correction 1, 17 Dec 22:28).** K is 16–19 (mean rank
  17.0–19.9; 75th percentile 17–22), against 16 for the intended batches and 16 under gauge noise. ~~The swapped-in
  subjects sat just beyond the intended 31, in the next few ranks.~~ [withdrawn 17 Dec 22:28: correction 1. Once a
  subject keeps 16 of its 31, K lies between 16 and 47 minus the number kept wherever the swapped-in subjects sit.
  K 16–19 says only that the intended neighbours that dropped out were mostly the outer ones.]
- **What follows (fixed at 10:40):** described; the training arm is the user's choice.
- **Expectation** ("mostly different", K about 40–150): wrong [17 Dec 22:28, correction 1: its K part cannot be read
  apart from O]. On ADNI the stored gauge moves the batches less than
  it does on the synthetic bank (C: O .48–.68, K 20–33).
- **Described.**
  - Step 20,000 of A: O .742 and K 18 in all three seeds. B (stage 131's finals): O .71, .81, .74; K 19, 17, 17. B
    reads like A.
  - **O does not follow the stored-gauge top-1 collapse.** Over A's 30 checkpoints, Spearman ρ between mean O and
    the log's stored-gauge training top-1 is −.11 (+.08 over the 27 rule checkpoints). Between mean O and the top-1
    gap on all training subjects it is +.06. CV seed 42 at step 6,000 reads training top-1 .139 stored against .983
    recomputed, with O .774; at step 10,000 it reads .997 against .998, with O .806. So the logs of the 25 ADNI runs
    do not show where batches were off: their running-gauge top-1 swings say nothing about the batches.
  - **O falls slowly over training** (ρ −.75 with the step; K +.70): medians .77–.81 at 2,000–12,000 and .71–.81 at
    14,000–20,000.
  - **Training's drift T** (recomputed-gauge neighbours from one checkpoint to the next, 2,000 steps and four
    rebuilds later): .61–.84. The stored gauge moved each batch about as far as 2,000 steps of training did.
  - Gauge offsets (A): median mean shift .12–.40 SD (T1) and .12–.38 (FLAIR); median SD ratio .67–1.05 and .66–1.02.
  - Cross-view top-1 among all 1,121 training subjects: stored .128–.999 with no trend; recomputed .61–.67 at step
    2,000 and .98 or more from step 6,000 in every seed.
- **What it means.** ~~On ADNI the recipe's code batches were close to the intended ones.~~ About three quarters of
  each batch was the subject's 31 nearest in the exported code~~, and the rest came from just beyond them~~. The
  stored gauge's large effect is on the logs' running-gauge evaluation lines. Its effect on which subjects trained
  together is smaller and steady: about a quarter of each batch~~, swapped for the next few ranks~~. [withdrawn
  17 Dec 22:28: correction 1. Where the swapped quarter came from is not measured here; stage 258 measures it.]
  Why a gauge error that
  collapses cross-view top-1 leaves the batches nearly in place is not tested here. Top-1 is a fine match between the
  two views (each subject's T1 code must be nearer its own FLAIR code than all 1,120 others' FLAIR codes), while a
  batch is a coarse neighbourhood in both views' codes joined. Whether rebuilding in the recomputed gauge changes any
  ADNI result is not measured: that is the arm.

### The training arm (described; not built, not run)

If the reading calls for it, the arm that rebuilds the neighbours from the recomputed gauge:

- **Trainer:** a copy of stage 220's `warm.py` (f7e9b6412679) with `--rebuild-gauge stored|recomputed` (default
  `stored`). With `recomputed`, each rebuild codes the training subjects with `recalibrated_pool(model, pool, train,
  device)`, the export's gauge at that moment, in place of the stored statistics. Nothing else changes: the loss still
  standardizes each batch by its own statistics, the stored statistics still update (so the evaluation lines read as
  before), and the extra pass draws no random numbers, so the random stream is untouched.
- **Copy check** (as stages 201 and 220; PC, CPU, synthetic stand-in):
  - flag off leaves the cluster's original (69506dc92387) and stage 220's copy exactly: model, TailCode, prediction
    maps and report (largest difference 0);
  - flag on trains, differs, and logs that its neighbourhoods come from the recomputed gauge;
  - with the flag on, the neighbours built at each rebuild equal `cb.nearest_neighbours` of the recomputed-gauge codes
    at that state (recorded through the wrapper this stage's test uses).
- **Arm G:** stage 131's recipe with `--rebuild-gauge recomputed`, seeds 42, 1, 2, on V100s like CV, 20,000 steps, a
  checkpoint every 2,000. CV is reused from stage 220 (same trainer, same GPUs). Three V100 jobs of about 11 hours
  (CV took 10.5; the extra pass over the 1,121 training subjects every 500 steps adds a few minutes per rebuild), then
  one CPU scoring job. Each needs the user's OK.
- **Scoring:** stage 220's `remedies220.py` comparisons with G in X's place: S (seed agreement), A and F (anatomy), V
  (the T1–FLAIR match), B (memorisation) described. Its rules and expectation would be written after stage 248 is
  read and before anything is built.

### Correction 1 (17 Dec 22:28, desktop session 25b1445a; the user: "Correct and measure")

A Codex review said this stage's conclusion that the swapped-in neighbours sat nearby has a mathematical flaw. Desktop
session 25b1445a checked it; the flaw is real.

- **Why K cannot see the swapped-in subjects.** K is, per subject, the median of the recomputed-code ranks of its 31
  stored-gauge neighbours: the 16th smallest of 31 ranks (`median_rank_per_subject`). The kept neighbours (those also
  among its 31 recomputed-gauge neighbours) have ranks 1–31; the swapped-in ones have ranks of 32 or more. So when a
  subject keeps s ≥ 16, its 16th smallest rank is a kept neighbour's, between 16 and 47 − s, wherever the 31 − s
  swapped-in subjects sit (rank 32 or rank 1,100). With 31 neighbours, O ≤ .5 means s ≤ 15.
- **On ADNI that held for nearly every subject.** At each of the 33 checkpoints at most 2.1% of subjects kept 15 or
  fewer (`share_overlap_le_half` .000–.021), and every K (16–19) lies inside the range the median overlap alone allows
  (16 to 22–25). So K ≤ 31 followed from R248a's overlaps. "Far" (K ≥ 112) could have read only if more than half
  the subjects kept 15 or fewer, close to R248a's "mostly different": R248b was not a separate test. The gauge noise's
  K_b (16) and the mean rank and 75th percentile above (over subjects, of the same per-subject median) are bound the
  same way.
- **Checked** with `median_rank_per_subject` on made-up ranks: 23 kept at ranks 1–23 and 8 swapped-in placed at 32–39,
  40–47, 100–107, 560–567 or 1,100–1,107 read 16 every time; 23 kept at ranks 9–31 with 8 at 1,000–1,007 read 24
  (47 − 23).
- **What K does show:** the median subject kept 16 of its nearest 16–19, so the intended neighbours that dropped out
  were mostly the outer ones.
- **Synthetic C:** the same in 9 of 10 runs. In seed 67 (median O .484; 55% of subjects keep 15 or fewer), K 33 is the
  rank of one of the median subject's nearest swapped-in subjects, not of the rest.
- **Withdrawn where they stand:** R248b's reading and "the swapped-in subjects sat just beyond the intended 31"
  (Reading); "close to the intended ones", "the rest came from just beyond them" and "swapped for the next few ranks"
  (What it means); C's "near in 9 of 10 runs" and "the rest sat just beyond them"; the same claim in section 8's row
  and in stage 253's notes (its background and the reason behind its expectation, before any stage 253 result). The
  13:05 entry of `HANDOFF_log.md` keeps its words; a dated entry records this correction.
- **Stands:** R248a "partly different" (22–25 of 31 kept; gauge noise 29–30), the gates, O against the top-1
  collapse, training's drift T and the gauge offsets.
- **What follows does not change:** fixed at 10:40, it was "described; the arm is the user's choice" for any reading
  but "far", and the user chose the arm (stage 253). Where the swapped-in quarter sat is stage 258's question.
- **The same review's other figure** (scan matching 13.9% to 98.3% from recomputing the statistics, with identical
  weights) is this stage's CV seed 42 at step 6,000 on all 1,121 training subjects (`run/score.json`), described
  above. ADNI exports recompute the gauge (G2), so it touches the logs' evaluation lines and the batches, not exports.
- **Measured by stage 258 (read 17 Dec 23:39): R258 "near".** The swapped-in subjects sat at median rank 41–48 at
  the 27 rule checkpoints (nine in ten within 64–94), 1.035–1.051 times the subject's 31st-nearest distance; the
  gauge's own noise swaps at 33, training's drift over 2,000 steps at 40–55. So the withdrawn sentence holds, now
  measured: three quarters of each batch kept, the swapped-in quarter from just beyond the intended 31.
