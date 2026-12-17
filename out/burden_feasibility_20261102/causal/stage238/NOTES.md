# Stage 238: rules and readings

Claimed 16 Dec 14:56 by multiview-crl (session 774476b4). The user asked whether using other boxes in other people's
scans as negatives would help the parcel model's problems. The answer was no: a box from elsewhere is told apart by
where it is, which teaches nothing about how people differ inside a box. Harder negatives were proposed instead, and
the user said "yes" to writing the rules for a code-batch version of the box model.

### Stage 238: the per-box code with code batches (rules written 16 Dec 14:57, before any code or result)

- **Why.** The per-box T1–FLAIR code (stage 213) trains on plain batches: each step draws 64 training subjects at
  random, and box b's negatives are box b in the other 63. The main recipe uses *code batches* instead: every 500
  steps each batch is rebuilt as an anchor and its nearest subjects in the model's current code, with no labels, so
  the loss pays for differences the code does not yet separate. On the synthetic banks code batches beat uniform
  batches on everything, and without them no 10-unit code was complete, the weakest own part suffering most
  (HANDOFF findings 3 and 10; stage 116: plain batches 0 of 20). Stage 213 left them out (plain InfoNCE, the user's
  choice then). This stage asks what they do for the boxes.
- **Questions.**
  - R238a: does the code-batch box code read the MTL and DGM own parts better than the plain box code at the same
    length (20,000 steps)?
  - R238b: is each box's leading shared direction less predictable from the other boxes' leading directions? (Stage
    226 found each box about 85% predictable from its graph neighbours, which left PC little to test.)
- **Trainer:** `box_infonce_cb.py`, a copy of stage 213's `box_infonce.py` with one change, `--code-batches K`
  (K = 500) with `--code-neighbours 63`.
  - At steps 1, 501, 1001, … (the recipe's schedule), every training subject's code for every box is computed
    (both views, unshifted, evaluation mode).
  - For each box, the two views' codes side by side (64 numbers per subject) give each subject's 63 nearest other
    training subjects: `data/cluster_batches.nearest_neighbours`, the recipe's function (columns standardized,
    Euclidean, the subject itself excluded).
  - Each step draws 16 boxes as before. Each box's batch is an anchor and its 63 nearest, from that box's
    `NeighbourhoodBatchSampler` (the recipe's: anchors in shuffled passes, balance 0), seeded by (seed, step, box).
  - The InfoNCE is unchanged: per box, the other view's other subjects in that box's batch are the negatives.
  - Everything else is stage 213's: window 26³, shifts up to 3 voxels per view, 32 units, temperature .1, Adam at
    1e-4, gradient clipping 2.0, float16 autocast, 20,000 steps, seeds 42, 1 and 2, and the bank `adni/bank_n4_96`.
    The aligned bank changes no box read (stage 227), so stage 213's own exports serve as the reference.
  - The untrained network is kept and exported as each run's random-weight twin. Every rebuild logs the
    neighbourhoods' spread: the mean SD of the box's code among a subject's neighbours over its SD across all
    subjects (1 = no matching), median over boxes.
  - **Copy check (before any ADNI run):** with `--code-batches 0` the copy gives stage 213's trainer's weights
    exactly after 30 steps on a stand-in bank (CPU, float32).
- **Reference:** stage 213's plain codes at 20,000 steps (`adni/stage213/exports/s{seed}_trained.npz`, same seeds).
  Described beside it: stage 218's 160,000-step plain codes and the boxes' T1 components.
- **Readout:** stage 235's corrected readout (`core235.py`: honest targets and `corrected_reads`), because the
  original targets share the readout's folds, and the resulting bias depends on the representation.
  - Each box's T1-view code (32 units), stage 156's subjects and five folds, the MTL and DGM own parts.
  - In each outer fold the box with the best training-fold score is chosen (`core235.chosen` with its per-fold
    weights).
  - The paired 95% interval is `core235.paired_interval` (1,000 resamples over subjects).
  - The original readout (stage 212's) is described beside it.
- **Rules.**
  - **R238a**, per group (MTL, DGM): for each seed s, d_s = the code-batch read minus the plain read of seed s, with
    its paired interval.
    - **"more"**: d_s at least .035 with the interval above zero in at least 2 of 3 seeds.
    - **"less"**: d_s at most −.035 with the interval below zero in at least 2 of 3 seeds.
    - **"no different"**: otherwise.
    - The margin .035 is stage 235's: twin representations with equal information pass .02 in about 10% of
      simulated worlds and .035 in at most 5%. Calls at .02 are described.
  - **R238b**, per arm and seed: each box's first shared direction is computed as in stage 225 (`first_direction`:
    the paper's width rule's directions on the box's two-view codes, fitted on the training subjects, held out on
    validation plus test; the kept direction with the highest held-out agreement, T1 view), for all bank subjects.
    - A box's redundancy is the cross-fitted R² of its first direction from the other boxes' first directions
      (ridge, alpha by inner 5-fold search, outer KFold(5, shuffle, seed 238) over the bank's subjects).
    - The arm's value is the median over boxes. Boxes with no shared direction are left out and counted.
    - Margin m_b = max(.05, twice the largest difference between the three plain seeds' medians).
    - **"less redundant"**: the code-batch median at least m_b below the plain median of the same seed in at least 2
      of 3 seeds.
    - **"more redundant"**: at least m_b above it in at least 2 of 3 seeds.
    - **"no different"**: otherwise.
- **Gates** (any failure stops the job with no verdict):
  - G1: the plain reference's original reads reproduce stage 213's published reads within .002 per seed (MTL, DGM,
    VENT; `causal/stage213/run/score.json`).
  - G2: all three code-batch runs reach 20,000 steps with a finite loss, and their exports hold every bank subject,
    finite.
  - G3: the code batches matched people. At every rebuild after the first, the median spread over boxes is below
    .80.
- **Described:** VENT; both rules under the original readout; the code-batch codes against stage 218's 160,000-step
  codes, the boxes' T1 components and the untrained twins; held-out cross-view top-1 (memorisation); the spread at
  each rebuild; how often each subject is drawn.
- **Expectation (before results), low confidence.**
  - R238a: "more" for MTL, "no different" for DGM. Stage 223 places the codes at or above what FLAIR's components
    read, and deep grey shows weakly on FLAIR, so harder negatives cannot add much there.
  - R238b: "no different". Matching people on a box's code makes its leading differences less useful inside a
    batch, but the code keeps them.
- **Limits.**
  - 20,000 steps only. The plain code gained about .02–.03 between 20,000 and 160,000 steps (stage 218), and code
    batches may need longer.
  - The reference may have trained on another GPU type. Stage 220 found the GPU level on anatomy.
  - Stage 235's ADNI results are pending. If its corrected readout changes, this stage follows it.
- **Cost:** three GPU Run:ai jobs (about 1–1.5 hours each at 20,000 steps, plus about 15–25 minutes of rebuilds) and
  one CPU scoring job.

#### Built (16 Dec 16:07): trainer, scorer, tests and cluster scripts; not submitted

- **Files** (sha256, first 12): `box_infonce_cb.py` d043ee26907d, `score238.py` b23ff65f1f0d, `test_box_infonce_cb.py`
  bcc3f42aa9ff, `test_score238.py` 9e7aab0047f9, `job_train238.sh` 4dc9e88ffb4a, `job_score238.sh` 846b0efbd492,
  `submit_s238.sh` 150c9b8c5e3b, `wait_s238.sh` 9144ed505dc5.
- **Trainer.** Stage 213's trainer with `--code-batches` and `--code-neighbours` added as the rules say. A rebuild
  computes the codes without gradients in evaluation mode under the training's float16 autocast. With code batches
  off, every line of stage 213's path runs unchanged.
- **`test_box_infonce_cb.py` passes** (`test_box_infonce_cb.log`, rerun 15:56 after a docstring fix):
  - the copy check: with code batches off the copy gives stage 213's trainer's weights and log records exactly after
    30 steps (CPU, float32);
  - windows cut for per-box subjects equal one call per box;
  - each box's neighbourhoods equal a direct nearest-neighbour search on its two views' codes, and each batch is an
    anchor and its 31 neighbours;
  - too few neighbours for the batch stops before training;
  - a toy run with code batches: 12 rebuilds, median spread .80 → .23, every box's latent R² .94–.97 (random weights
    −.03 to .20).
- **The toy check was changed at 15:30, before any ADNI run.** As first written it asked for stage 213's retrieval
  bar (val top-1 above 4/64 and .05 above the random network's). With code batches the toy reached only .04 after 600
  steps. Both arms on the same toy and seed:

  | toy run | val top-1 | training-subject top-1 | each box's latent R² |
  |---|---|---|---|
  | plain, 600 steps | .19 | .22 | .95–.97 |
  | code batches, 600 | .05 | .04 | .94–.97 |
  | plain, 3,000 | .27 | .78 | .88–.94 |
  | code batches, 3,000 | .13 | .20 | .93–.98 |

  Code batches learn each box's latent as well as plain batches and memorise their training subjects less; retrieval
  of random strangers rises more slowly, because the loss never sees strangers. The check now asks for top-1 above
  chance and above the random network's, and every box's latent R² above .5 (stage 213's bar).
- **Scorer.** Gates, R238a and R238b as the rules say, reusing stage 235's `Layout`, `read_both`, `family` and
  `compare` and `core235`, stage 225's `first_direction`, stage 221's `load_export`, stage 218's `load_view` and the
  stage 156/179/212/223 helpers unchanged. Two additions at build, before any result:
  - G1 also requires the boxes' T1 components to reproduce stage 213's PCA reads, and the plain codes' corrected reads
    to reproduce stage 235's published ones, each within .002. Stage 235 finished 15:25 with all 16 verdicts
    standing, so its corrected readout is the one to follow.
  - The exports are checked (G2) before any reading, so a bad export stops the job at once.
- **`test_score238.py` passes** (`test_score238.log`, about 30 minutes): the rules' calls at .035 and .02 and R238b's
  margin are as written; a column built with R² .60 reads .584 and noise −.002; end to end, as a script, on stage
  235's stand-ins with stage 213's and 235's reports made by their own scorers, every gate passes exactly (21
  published reads), the code-batch reads equal the stand-in 160k reads exactly (their comparison is 0 with interval
  [0, 0]), R238a's gains are the reads' differences and R238b's medians equal a direct run; a stopped report, a run
  without DONE, a missing rebuild, a spread of .80, a non-finite export, a moved stage 213 read and a moved stage 235
  read each stop the job. The stand-in verdicts mean nothing.
- **Cluster scripts.** `submit_s238.sh` runs read-only checks first (both tests pass; stages 213 and 235's score.json
  and the parcel maps on the cluster are the PC's; every input exists; the scoring job's modules, the width rule's
  copies in `stage221/` and the repo's `data/cluster_batches.py` are the PC's; no burden-s238 job, folder or log
  yet), then copies the trainer, scorer and job scripts (checksums checked), submits burden-s238-s42, -s1 and -s2
  (one GPU each, stage 213's resources) and starts `wait_s238.sh`, which submits the CPU scoring job once all three
  are DONE and copies back only score.json, rules.txt and the logs, each checked for a subject ID.
- **Waiting for the user's OK to submit.**

#### Submitted (16 Dec, by 16:14; the user: "Check and submit")

- `submit_s238.sh`'s checks passed; the four files were copied with matching checksums; burden-s238-s42, -s1 and -s2
  submitted; `wait_s238.sh` watches them (PID in `run/wait.pid`) and submits burden-s238-score when all three say DONE.
- ~~Seed 42 started 16:14:03 on an NVIDIA A10 (24 GB); stage 213's seeds all ran on 32 GB V100s, so its time (61
  minutes of training) is only a guide.~~ (withdrawn 16 Dec 16:31: the waiter's 100-character cut had clipped
  "A100-SXM4-40GB" to "A10"; seeds 42, 1 and 2 all started 16:14 on 40 GB A100s.)
- Seeds 1 and 2 were pre-empted at 16:25:45 (Run:ai: "preempted and rescheduled due to bin packing") and restarted
  16:25:59 on 32 GB V100s; the job script moved their unfinished runs aside (`runs/s1_partial_20261216162601`,
  `runs/s2_partial_20261216162601`) and trained them again from step 0, as built. Seed 42 ran on.
- The toy comparison's script (`toy_arms.py`) is kept in `build_checks/`.
- Seed 42 was pre-empted the same way at 16:34:02, after 20 minutes on its A100, and restarted 16:34:13 on a 32 GB V100
  from step 0 (`runs/s42_partial_20261216163415`). All three seeds now run on V100s, as stage 213's did.

#### Read (16 Dec 19:01): code batches change nothing the rules can see

- burden-s238-score finished 18:54:23 (2,500 s). `run/score.json`, `run/rules.txt` and the four logs were copied back
  18:59 and hold no subject ID.
- **Gates pass.**
  - G1: 21 published reads reproduced exactly (largest difference 0).
  - G2: all three runs DONE (s1 18:00:26, s2 18:00:35, s42 18:08:31, all on 32 GB V100s after the pre-emptions). Every
    export holds 1,552 subjects × 256 boxes × 32 units, finite.
  - G3: the median spread was .78 at the first rebuild and .32–.68 at every later one (below .80).

  | rule | result (corrected readout; seeds 42, 1, 2) | verdict | expectation |
  |---|---|---|---|
  | R238a MTL | +.020 [+.006, +.033], −.004 [−.016, +.007], +.009 [−.001, +.019] | no different (at .02: no different) | "more": wrong |
  | R238a DGM | −.006 [−.020, +.008], −.021 [−.039, −.001], −.001 [−.021, +.018] | no different (at .02: no different) | "no different": right |
  | R238b | median redundancy .781, .785, .782 against plain .781, .787, .788 (differences −.000, −.002, −.006; m_b .05) | no different | "no different": right |

- **Described.**
  - VENT (corrected): +.001, −.002, +.010; no different.
  - Original readout: MTL and DGM no different at .035. At .02, DGM reads "less" (s42 −.023 [−.039, −.008], s1 −.023
    [−.040, −.002]); under the corrected readout only s1 passes −.02.
  - Against stage 218's 160,000-step plain code: DGM −.042, −.046, −.032 (every interval below zero); MTL −.002, −.023,
    −.015; VENT −.005, .000, +.039. On DGM, training length matters more than the batches.
  - Against the boxes' T1 components: VENT +.052, +.038, +.057 (above); MTL +.012, −.006, −.001 (level); DGM −.067,
    −.084, −.073 (below).
  - Against the untrained twins: VENT +.099, +.081, +.122 and MTL +.091, +.065, +.085, but DGM only +.007, +.008, +.002
    (every interval spans zero). Stage 213's plain training added .01–.03 on DGM.
  - Held-out cross-view top-1: .719, .724, .719, against the plain code's .749, .746, .737 (fit rows .691, .635, .695
    against .720, .661, .722). The training loss on code batches (3.63–3.67) is not comparable with the plain one
    (2.70–2.75): harder batches.
  - Matching: the spread fell to .32–.42 at the second or third rebuild, then loosened steadily to .67–.68 by the end.
  - Draws per subject: median about 18,600 (mean 18,269), 5th–95th percentile about 10,200–25,300, range 2,619–31,598.
- **A plain reading (not tested).** As training spreads each box's code over more directions, a subject's 63 nearest
  out of 1,121 training subjects are only about a third less spread than everyone (spread .67), so late batches were
  close to random ones. Stage 239 read most boxes as wider than 5, which fits.
- **Reading.** Code batches were essential on the synthetic banks (HANDOFF findings 3 and 10). For the ADNI box codes
  at 20,000 steps they change nothing measurable: neither own part nor redundancy. The DGM shortfall against the T1
  components is not a matter of which people share a batch. Limits as written: 20,000 steps only. Matching weakened
  as training went on.
