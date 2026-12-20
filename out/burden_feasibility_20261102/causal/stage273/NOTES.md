### Stage 273: does C's higher-resolution feature extractor improve the spatial encoder on the scan alone? (rules written 19 Dec about 22:40, before this stage's code or any of its results; claimed 22:26; the user: "can you also test this", on a pasted "Improve the spatial encoder using scan-only inputs"; a desktop session forked from 2861382a)

- **Why.**
  - The user's design, pasted: "Raw scan → C's higher-resolution feature extractor → Local averaging to 6³ → Flatten →
    512 → Contrastive learning. Stage 260 suggests that C's spatial features retain useful anatomy. Now we can test
    that hypothesis with a substantially better input configuration."
  - Stage 260 part L: TailCode's pooling drops anatomy that C's map holds (Δ_pool +.053 whole, +.057 own). At 100
    components, C's map averaged to 6³ read more than E512's map (Δ_maps −.029 on both tables), though the cut kept
    74–76% of C's map's variance and only 55–58% of E's. Its fix: "a readout of the map that keeps its layout". E512 is
    one. This stage puts C's map under that same readout.
  - Stage 267 R: E512 on the scan alone (no residual channel) memorises less (median drop .305 against .467), reads
    more anatomy (held-out M .276 whole and .231 own, against .228 and .187) and its seeds agree more (a .966). That is
    the "better input configuration".
  - **Known before these rules:** every result in HANDOFF and the stage notes by 19 Dec 22:25 (stage 267's included),
    and the two networks' sizes in the table below (measured on the PC on an empty scan). Nothing of this stage.

#### The arm

- **H (the hybrid) is stage 267 R's job with one change: the network before the flatten.** R's job: stage 267's
  trainer copy, `cold 20000 2000 --pool tail --t1key t1 --real --cut-residual --jitter 3 --rotate 3 --patch-weight 0
  --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31
  --keep-checkpoints --backbone ae`.

  | | R (stage 267) | H (this stage) |
  |---|---|---|
  | network per view | E's: four stride-2 convolutions (16, 32, 64, 64 channels, GELU) to 64 channels on 6³ | C's backbone, its layers unchanged (two stride-2 convolutions of 32 and 64 channels to 24³, a 3³ convolution, two ReZero residual blocks, GroupNorm, ReLU): 64 channels on 24³; then each 4 × 4 × 4 block averaged: 64 channels on 6³ |
  | readout | flatten (13,824 values), one linear map to 512 units | the same |
  | weights before the flatten | 427,184 | 465,762 |
  | multiply-adds per scan | 0.85 G | 6.62 G (7.8 times) |

  - **Start:** C's backbone as the recipe draws it for the seed, with one input channel (the trainer's own build,
    before any residual widening). The linear map is drawn from the seed in a separate random stream, as R's network
    was, so the build leaves the global random stream where R's left it. Both views start from the same weights.
  - **Everything else is R's:** the scan alone everywhere (training, code-batch rebuilds, evaluations, export); 512
    units; InfoNCE (temperature .1, cosine on codes standardized per batch, the other view's codes as negatives); code
    batches (an anchor and its 31 nearest people in the arm's own code, rebuilt every 500 steps); each view moved on
    its own by up to 3 voxels and 3° per axis; AdamW at 1e-4 with the recipe's clip (2.0); batches of 32 people;
    20,000 steps, an evaluation and a kept checkpoint every 2,000; seeds 42, 1, 2; V100-32GB.
  - **Runs:** `adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s{seed}`. The final checkpoint and step
    10,000 (described) are exported. Each seed's validation curve is written (aggregates), so an early-stopping read
    can follow from the kept checkpoints without training.

#### Readings (stage 267's, unchanged)

- **Reference: R** (stage 267's exports, seeds 42, 1, 2). Described beside it: E512 (stage 251's exports).
- **Memorisation:** stage 188's measure as stage 267 read it (stage 222's `memorisation.py`, ae0cecd5ed06), each
  512-unit code entering as its top 20 principal components fitted on the training people, so that d* = .027 applies;
  each seed's own part against the other seeds of its own arm. 1,121 training people; 431 new.
- **Seed agreement a:** stage 260 S's top-20 a (stage 222's `seed_stability.py`, daf32adad324): each seed's whole code
  predicts each other seed's top 20 components, K′ over five folds of all 1,552 people, views averaged, the median over
  the six ordered pairs; intervals from 1,000 shared subject resamples.
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`: the seeds' median view-averaged
  kernel R², averaged over the measures the image reads (whole table and own parts), on the 272 held-out people;
  intervals from stage 181's shared subject resamples.

#### Rules, H against R (stage 267's words and margins)

- **Rule M (H alone):** **not memorised:** in every seed d < d* (.027); **memorised:** in every seed d ≥ d* and the
  memorised share ≥ .5; **partly:** anything else.
- **Rule B:** Δ_B = R's median drop − H's median drop; margin .08. **less memorisation:** Δ_B ≥ .08; **no
  difference:** |Δ_B| < .08; **more memorisation:** Δ_B ≤ −.08.
- **Rule A (anatomy), each table (whole, own), held out:** Δ_A = M(H) − M(R), paired resamples. **gains anatomy:**
  Δ_A ≥ .03, interval above 0; **costs anatomy:** Δ_A ≤ −.03, interval below 0; **level:** |Δ_A| ≤ .01, interval
  inside ±.03; **unresolved:** anything else.
- **Rule S:** D = a(H) − a(R); margin .03. **agrees more:** D ≥ .03, interval above 0; **agrees less:** D ≤ −.03,
  interval below 0; **no different:** |D| < .03; **unresolved:** anything else.
- **Reading (fixed before results):**
  - **better:** rule A "gains anatomy" on at least one table and "costs anatomy" on neither; rule B not "more
    memorisation"; rule S not "agrees less";
  - **more anatomy, at a cost:** rule A as for "better", but rule B "more memorisation" or rule S "agrees less" (each
    named);
  - **worse:** rule A "costs anatomy" on at least one table and "gains anatomy" on neither;
  - **no better:** rule A "level" on both tables (rules M, B and S named beside it);
  - **unresolved:** anything else (the points named).
- **The answer:**
  - better: **C's extractor improves the spatial encoder on the scan: its finer map holds anatomy that E's encoder
    loses, read end to end;**
  - more anatomy, at a cost: **C's extractor reads more anatomy, at a cost** (named);
  - no better: **C's extractor adds no anatomy over E's encoder on the scan;**
  - worse: **E's encoder reads more anatomy than C's extractor on the scan;**
  - unresolved: **not decided at three seeds.**

#### Gates (if R_R or T fails, nothing is read; if L fails for a seed, that seed is dropped and gate T reapplied)

- **R_R:** R's own-part drops recomputed in this job equal stage 267's (.273788, .309993, .304695), its median top-20 a
  equals stage 267's (.965500), and its held-out M equals stage 267's (.276294 whole, .230751 own), each within .002.
- **A (stage 188's):** ae512's own part (stage 175) drops by d* or more in at most one seed; otherwise rule M reads
  "unresolved".
- **T:** at least two H seeds trained to step 20,000 and exported, every export holding E512's people in E512's order;
  R's three seeds loaded. With two H seeds, the reading says so.
- **L:** for every H seed, the training InfoNCE's 50-step average at step 20,000 is at most half its step-50 value.
- **N (the network):** each H run's log names the hybrid with 465,762 weights per view before the flatten and a
  13,824 → 512 linear map (the job exports nothing otherwise, so gate T covers it), and its export loads every weight
  strictly.

#### Plain explanations, named before the results

- **More compute at the same size.** C's extractor has about as many weights as E's (465,762 against 427,184), but it
  works on 48³ and 24³ grids: 7.8 times the multiply-adds per scan. A gain says "compute on a finer grid, then
  average" helps. It does not single out C's particular layers.
- **Per-scan normalization.** C's extractor normalizes every layer within each scan (GroupNorm); E's has no
  normalization. That removes each scan's overall brightness and contrast at each layer. It could lower memorisation
  (less scan-specific intensity) or lower anatomy. Rules B and M are read beside rule A.
- **Fixed averaging.** The 4 × 4 × 4 average cannot choose which fine positions to keep, while E's last two
  convolutions learn their downsampling. A loss in anatomy would point at the averaging as much as at the layers.
- **The residual blocks start as the identity** (ReZero's scale starts at 0), so early training runs a shallower
  network. Described: H's step 10,000 beside R's.
- **Rerun noise.** On anatomy, an identical rerun (stage 267's K20k against E512) moved held-out M by +.004 (whole)
  and −.001 (own), well inside rule A's margins. On memorisation, it moved the median drop by .083, rule B's margin, so
  rule B's word is weak evidence either way.
- **The code is simply fitted less.** A weaker code memorises less for that reason alone. Rule A reads the anatomy.
  Described: participation ratios; each run's training InfoNCE and top-1 among training and new people.
- **The GPU:** H trains on V100-32GB, as R did. A job on another GPU is described and enters no rule.

#### Described (no rule)

- Every seed's own-part training and new agreement, drop and memorised share; the whole code's and shared part's drops.
- H at step 10,000 against R at step 10,000 (drops, held-out M).
- H against E512 (held-out M, a, drops); R against E512 (it reproduces stage 267's).
- Cross-arm top-20 a, H → R and R → H; participation ratios; validation curves; time per step.

#### Expectation (before any result)

- Rule A level or unresolved on both tables (Δ_A between −.01 and +.03), so "no better" or "unresolved". A gain on one
  table would not surprise me; a cost would.
- Rule M memorised or partly (median drop .20–.40); rule B no difference; rule S no different (a .94–.97).

#### Runs as

- Three V100-32GB training jobs (about 8–11 hours each: C's network took 10.5 hours on a V100 in stage 220, with the
  prediction term's extra pass, which H does not have), then one CPU scoring job (about an hour). Only aggregates come
  back. The submission needs the user's OK.

#### Built (19 Dec, 23:02; nothing submitted)

- **Files** (sha256, first 12 characters): `warm.py` df8a8a58ebc4 (stage 267's copy plus `--hybrid`; `diff` against
  stage 267's shows only it), `export273.py` acbec2fc5278 (stage 228's export with this stage's `warm.py`, whose loader
  rebuilds the hybrid and loads every weight strictly), `job_train.sh` 81fd3633095e (refuses any other `warm.py` or
  `export273.py`; exports nothing unless the log names the hybrid at its sizes), `job_s273_score.sh` 72171ab1778c,
  `score273.py` 9b47e4c37d69, `submit_s273.sh` ba60b0807c74, `wait_s273.sh` 4a395d04c3ed, `check_copy273.py`
  5e09a0467281, `test_score273.py` dcfe77996854.
- **Tests: 17 pass.** The rule words and the reading (every word); gate R_R's values against stage 267's
  `score.json`; gate L; the paths against stages 251, 260 and 267 and the job script; end to end on stand-in exports
  (the cluster's `score()` with a stand-in anatomy block, then the rules at the stand-in's own gates, the real gates
  refusing the stand-in, gate T with one H seed, gate L dropping a seed, gate R_S's fallback).
- **Copy check** (`check_copy273.txt`: CHECK COPY 273 PASSES; synthetic stand-in bank at 64³, 64 training rows, 6
  steps):
  - With R's flags and with E512's, this copy and stage 267's leave the same weights (difference 0) and the same
    report history.
  - H's start: both views' backbones are C's untrained backbone for the seed, with one input channel; the linear map
    is the seed's draw; every other tensor is the trainer's usual build; the build moves no global random state.
  - The block average equals `nn.AvgPool3d` exactly in float64; in float32 it differs by 1.4 × 10⁻⁶ (3 × 10⁻⁷ of the
    largest average), from the order of summation. The first try compared float32 within 10⁻⁶ absolute and failed on
    that line alone; the check now compares in float64, and float32 relative to the averages' size.
  - The trainer's line names the network; at edge 96 it prints "465762 weights … 13824 -> 512", which the job's
    pattern matches.
  - Batches carry one channel; the InfoNCE trains at every step; the weights move.
  - `--hybrid` is refused without `--backbone ae` and with `--residual`, `--cut-residual`, `--shared-encoder`,
    `--vicreg` or `--recon-only`.
  - H's final export and a checkpoint's equal the trained encoders on clean scans (difference 0), IDs in order. An R
    run exported by `export273.py` equals its export by stage 228's `export228.py`, array for array. The curve script
    writes every evaluation.
- **Dry run** (`DRY=1 bash submit_s273.sh`, 23:00): every check passes (tests; checksums; the cluster's `warm.py`,
  `adni_width.py`, the measures, `code_audit.py`, `stage187/`; R's, E512's and ae512's exports; no stage 273 run, folder
  or job; Run:ai logged in). It would copy five files to the cluster's `stage273/`, submit `burden-s273-h-s{42,1,2}`
  (V100, 8 cores each) and start `wait_s273.sh`.
- **Choices made in the build, not in the rules above:**
  - the 4 × 4 × 4 average is a reshape and a mean (equal to `nn.AvgPool3d`; its gradient sums in a fixed order);
  - gate R_S reads R's a from the H–R cell, or from the R–E512 cell if H has fewer than two seeds;
  - the watcher scores only if two H seeds are done (gate T).

#### Submitted (19 Dec 23:53, again 23:59; the user: "Submit it")

- **First try refused (23:53).** `submit_s273.sh` passed every check, copied the five files and submitted the three
  jobs, but Run:ai's admission webhook refused all three at creation: "failed calling webhook
  anyworkload-controller.runai.svc … context deadline exceeded" (phase Failed, pods 0/-, no pod, no log). Nothing ran.
  This is the cluster's fault, not the job's; it differs from 19 Dec's false "Failed" (stage 267), where the pod ran
  (Running Pods 1/1). The watcher (PID 3615388) was stopped after one poll (its log is `wait_first.log`).
- **Resubmitted (23:59)** with `resubmit_s273.sh` (16b474b0bbbe; stage 205's resubmit, adapted): it checked that the
  cluster's `stage273/` files are the PC's, that the old watcher was stopped, that the three jobs were the refused ones
  and that nothing of stage 273 existed (no run folder, log or DONE file); deleted only those three; resubmitted the
  same three commands; restarted `wait_s273.sh` (PID 3618195, log `wait.log`).
- **First check (00:08):** all three run on V100-SXM2-32GB (one pod each) with `warm.py` df8a8a58ebc4. Each log has the
  hybrid line gate N wants ("465762 weights … one linear map 13824 -> 512; edge 96 code units 512"). 1.5 s a step after
  the first 50 (1.95), so about 8.5 hours of training: done about 08:30–09:00, the rules read about 10:00.
- Described, from the logs: the untrained hybrid already matches the two views of a validation person at top-1
  .81–.86 at step 0. The training InfoNCE is 2.20–2.32 at step 50 and .74–.76 at step 100.

#### Results (read 20 Dec 07:48; `rules.txt`, `rules.json`, `score.json`)

- **Run:** three V100-SXM2-32GB jobs, 23:59 to 07:28: one pod each, each log's single start at 23:59:54, steps never
  went back. Speed: 1.95 s a step for the first 50, then 1.07–1.09 s (seed 1, done 06:02) or 1.33 s (seeds 42 and 2,
  done 07:28), against R's 0.79–0.83 s in stage 267. That is 1.3–1.7 times slower, not the 7.8 times the multiply-adds
  suggest. Scoring took one CPU job, 07:29–07:47. No file copied back holds a subject ID (the scoring job checks).
- **Gates: all pass.**
  - L: training InfoNCE 2.23 / 2.32 / 2.20 at step 50, .005 / .007 / .005 at step 20,000.
  - T: three H seeds, three R seeds.
  - N: each log names the hybrid (465,762 weights; 13,824 → 512) and each export loaded strictly.
  - R_R exact: drops .273788 / .309993 / .304695, a .965500, held-out M .276294 / .230751.
  - A: ae512 not memorised (median drop .008).
- **Rule M: memorised.** Own part, training people → new people: .471 → .193, .454 → .196, .488 → .204. Drops .278 /
  .257 / .284; memorised shares .59 / .57 / .58.
- **Rule B: no difference.** Δ_B = .305 − .278 = +.027.
- **Rule A: unresolved on both tables.**
  - Whole table: Δ_A = +.0118 [+.0007, +.0229] (M .288 against .276).
  - Own parts: Δ_A = +.0205 [+.0043, +.0386] (M .251 against .231).
  - Both intervals sit above 0, but neither point reaches .03. The whole table misses "level" by .002.
- **Rule S: no different.** D = −.0035 [−.0047, −.0027] (a .962 against .966).
- **Reading: unresolved. Answer: not decided at three seeds.** As expected: Δ_A between −.01 and +.03 on both tables;
  memorised at a median drop of .278 (expected .20–.40); B no difference; a .962 (expected .94–.97).

Described (no rule):

- **Per seed, held out.** Whole table: H .285 / .288 / .291, R .279 / .272 / .278. Own parts: H .245 / .256 / .254,
  R .235 / .229 / .230. Every H seed reads more than every R seed on both tables. No rule counts this; it only says
  the small gain does not come from one seed.
- **Against E512 (scan plus residual channel).** H − E512 is +.061 [+.042, +.079] whole and +.064 [+.046, +.084] own.
  R − E512 is +.049 / +.043 (stage 267's). The two parts add up exactly: of H's gain over E512, 80% (whole) and 68%
  (own) come from dropping the residual channel (stage 267), and the rest from the network.
- **Memorisation beyond rule M.** H's own part is larger on training people (.45–.49 against R's .39–.45) and keeps
  more on new people (.19–.20 against .11–.14), so its memorised share is lower (.57–.59 against .69–.73). Its whole
  code keeps more on new people (.876–.882 → .751–.769, against R's .883–.910 → .726–.733).
- **Step 10,000.** H already reads as at step 20,000 (held-out M .286 / .248); so does R (.279 / .231). H_10k − R_10k
  is +.007 [−.010, +.023] whole and +.017 [+.003, +.033] own. But H memorises earlier: its median drop at step 10,000
  is .249 (partly; seed 42's share .48), against R's .123. From step 10,000 to 20,000, R's drop climbs to H's level and
  H's hardly moves (.249 → .278).
- **Seed agreement.** a: H .962, R .966, E512 .917. Cross-arm top-20 a: H → R .930, R → H .899.
- **Participation ratio.** H 61–63, R 47–49, E512 74–81.
- **Training.** Held-out InfoNCE at step 20,000: H .030 / .030 / .033, against R's .055–.057 and E512's .175–.190.
  Top-1 among new people is 1.0. The lowest held-out loss falls at steps 16,000 / 18,000 / 18,000. At step 0, before
  any training, the hybrid matched a validation person's two views at top-1 .81–.86.
- **The plain explanations named before the results:**
  - Rerun noise: the anatomy gains (+.012, +.021) are larger than an identical rerun's change (+.004, −.001) but
    smaller than rule A's .03. Δ_B (+.027) is well inside the rerun's .083.
  - "The code is simply fitted less" does not apply: H fits more, with a lower held-out InfoNCE and a higher
    participation ratio than R.
  - Fixed averaging and per-scan normalization: neither cost anatomy, and memorisation is unchanged.
  - The ReZero start: H at step 10,000 already reads as at step 20,000.
  - More compute at the same size: the gain is small. Whatever its size, it would not single out C's layers.

## Check P: memorisation without the near-twin pairs (post hoc; definitions written 20 Dec 10:44, before any code or result of the check)

The user: "Run the check". The question was whether stage 262's near-twins "could have an effect on memorisation".
They had been told: check B's five ADNI near-twin pairs (two subject IDs, very similar scans) are still in the training
data and in the memorisation scoring. Three pairs lie among the new people, two join a training and a new person, and
none lies among the training people. They could move the drop by about .001 to .007 at most.

- **Pairs, as stage 262's check B found them,** through its own code (`bank262.one`), in each E512 seed's code that
  check B read (`adni/stage262/codes/E512_s{seed}.npz`):
  - m is the views' mean, each view standardized on the kept training people;
  - a person is close if r2/r1 ≥ 2, where r1 and r2 are the distances to their first and second nearest neighbours
    among all 1,552 people;
  - a close person and their nearest neighbour make a pair;
  - the pairs found in all three seeds are kept.
- **Gate Q:** 5 pairs, 3 new–new and 2 train–new, as check B counted (new = validation and test). The codes check B
  read must also hold stage 273's people in stage 273's order. Otherwise nothing is read.
- **Removed:** for each new–new pair, its member later in the bank's order; for each train–new pair, its new member.
  That is 5 of the 431 new people (426 left). No training person is removed.
- **The measure:** stage 273's memorisation (`score273.memorised`'s route: stage 222's `memorisation.py` on each code's
  top 20 components, fitted on the training people; each seed's own part against its side's other seeds), on the
  same six sides: H, R, E512, ae512, H_10k and R_10k.
  - **Only the new agreement changes.** The shared-part fits use training people only, so every person's own part
    stays as it was. The training agreement keeps stage 273's five random sets of 431 training people. (The measure
    draws them as large as the new set; redrawing at 426 would add sampling noise unrelated to the pairs.)
  - The new agreement is measured the same way on the 426 people left (5 folds within the set).
- **Gate G:** with all 431 new people, this job reproduces stage 273's `score.json` within 1e-6 for every side and
  seed: the own part's training agreement, new agreement and drop. Otherwise nothing is read.
- **Rule P (do the near-twins move memorisation?).** For each side and seed, Δd = the own part's drop without the
  near-twins − with all 431.
  - **not moved:** every |Δd| < .01, and no rule word changes. The words are rule M on each of the six sides (gate A
    is ae512's), rule B for H against R (stage 273) and rule B for R against E512 (stage 267's lever R).
  - **moved:** any |Δd| ≥ .027 (d*), or any of those words changes.
  - **slightly:** anything else.
- **Described (no rule):**
  - a null: 5 new people removed at random from the 423 new people in no pair (200 draws, seed 273, the same draws for
    every side), measured the same way. For each side and seed it gives where the near-twin removal's drop falls
    among the 200, and the null's 5–95% range;
  - the whole and shared parts' drops; the memorised shares; the median drops and Δ_B with and without the
    near-twins.
- **Expectation:** every |Δd| < .005, most of them positive (memorisation reads a hair larger without the near-twins,
  since the two new people whose twin was trained on are gone); each inside the null's 5–95% range; rule P "not
  moved".
- **Not done:** the anatomy readout without the near-twins; stage 267's arms V, K and W; stage 272's stopped R.
- **Run:** one CPU job, `burden-s273-pairs` (8 cores, 32G; not h1–h3), aggregates only (`adni/stage273/pairs.json`).
  It writes counts by location and agreements, never a person, a row or an ID. The user's "Run the check" covers it.

### Built and run: check P (20 Dec 10:44–10:57)

- **Files** (sha256, first 12 characters): `pairs273.py` 4dbdfe3dd1bc, `test_pairs273.py` 8b509e81676b (13 tests pass: the
  removal and the null's pool; the rule words, a word change and gate A; gates G and Q; end to end on stage 262's
  stand-in with five planted pairs, where check B's code finds exactly them, the "with" values equal
  `score273.memorised`'s, and "without" and the null are the measure on the subsets; a failing gate Q measures
  nothing; no ID-shaped text in any output), `job_s273_pairs.sh` 1447605ce73f, `submit_s273_pairs.sh` 3262ea4e2d68,
  `wait_s273_pairs.sh` 2ba3bad5f1a2.
- **Run:** dry run passed (10:51; Run:ai logged in). `burden-s273-pairs` (CPU) was submitted at 10:52 and ran
  10:53–10:56 (about 28 s per side). The watcher copied back the aggregates and read the rules at 10:57
  (`pairs.txt`, `pairs_rules.json`). No file holds a subject ID.

## Read: check P (20 Dec 10:57; `pairs.txt`, `pairs_rules.json`, `pairs.json`)

- **Gate Q passes.** The pairs in all three E512 seeds are 3 new–new and 2 train–new, as check B counted. Each
  seed's own count also matches check B's. Check B's codes hold stage 273's people in its order. 5 of the 431 new
  people were removed.
- **Gate G passes.** With all 431 new people, the job reproduces stage 273's `score.json` (largest difference
  1.9e-14).
- **Rule P: not moved.** The largest |Δd| is .0096 (R seed 1), under .01. The next largest is −.0067 (H_10k seed 42);
  the other 16 seeds are within ±.005. No rule word changes:
  - rule M is unchanged on every side (H, R, E512 and R_10k memorised; H_10k partly; ae512 not memorised, so gate A
    passes);
  - rule B for H against R: Δ_B +.027 → +.031, no difference;
  - rule B for R against E512: Δ_B +.162 → +.161, less memorisation.
- **Median drops, with → without the pairs:** H .278 → .278, R .305 → .309, E512 .467 → .470, ae512 .008 → .008,
  H_10k .249 → .250, R_10k .123 → .125.
- **The null (described).** Removing 5 random new people who are in no pair moves each seed's drop by up to about
  ±.009 (5–95% ranges). The near-twins' Δd lies inside that range in 16 of 18 seeds. R seed 1 lies above it (place
  .99) and H_10k seed 42 below it (place .01). Two of 18 outside a 90% range is what chance gives (1.8 expected).
- **Against the expectation:** rule P "not moved", as expected. But two seeds moved more than the expected .005,
  and the changes are not mostly positive: 10 up, 7 down, 1 unchanged. Removing the two new people whose twin was
  trained on did not visibly raise the drop. At this size the measure's own noise (dropping any 5 people) is as
  large as the pairs' effect.
- **Whole and shared parts (described):** they move by at most .007 (ae512's whole part), most by under .003.
- **Answer to the user's question:** the near-twins do not drive or distort the memorisation measure. The training
  people hold no pair, and removing the pairs from the new people changes the drops by under .01 (against drops of
  .26–.49 at step 20,000, and .11–.13 for R at step 10,000), with no verdict changed.
