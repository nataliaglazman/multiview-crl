# Stage 300: the regional code with E's network in every parcel (rules written 21 Dec 18:49, before any code or result)

Claimed 21 Dec 18:44 by desktop session a2ff1eda. While stage 299 (C's g10 block alone) was being set up, the user
asked: "wait can we use the e encoder for all the parcels? i want to see how that would do". Stage 299 is paused.

## Question

Stage 293 put E's network on two parcels' masked scans and found it reads burden's own part where C's blocks did not.
Swapping those two blocks into stage 275's regional code made it complete in 5 of 5. What does a regional code made
only of E's blocks do? Does it hold the seven own parts as well as the best whole-brain code (E10), at the same width
(G128), and against C's regional code (R)?

## Known before these rules

- **Stage 286** (stage 96's kernel readout, weaker view, medians): R (C's 16 × 8 units, stage 275) is complete in 1
  of 5; E10 10 of 10; G128 (E's network, whole brain, 128 units) 5 of 5. R against G128: whole brain more on
  ventricle (−.065) and burden (−.448); regional more on thickness (+.056: R .94 in every seed, G128 .87–.89); the
  rest level.
- **Stage 293:** E's g10 block holds burden .41–.43 (lower view), thickness .32 (C's .64), brain .46 (C's .63). E's
  g09 block (random batches) holds ventricle .46, brain .28, burden .37. The swapped code (R with those two blocks)
  is complete in 5 of 5: burden .646, ventricle .826 (R .861, G128 .926), thickness .942, sulcal .851 (G128 .904).
- Stage 293's ten runs exist (V100s, seeds 166–170). Only 14 parcels need new runs.

## Arms

- **ER (E's regional code):** per seed, 16 blocks of 8 units side by side in parcel order g00–g15 (128 units a view),
  read on the main bank's 1,000 test subjects.
  - g09: stage 293's Eg09 bundle (random batches). g10: stage 293's Eg10 bundle. Both as they stand.
  - The other 14 parcels (g00–g08, g11–g15): stage 293's Eg10 command unchanged except the bank. That is stage
    277's E10 command run by stage 267's `warm.py` (sha256 cee2a4d38d02) on a copy of the main bank masked to the
    parcel (stage 293's `mask293.py`, unchanged), 8 units, E's 31-neighbour code batches, 20,000 steps, records
    every 2,000, seeds 166–170. 70 runs: `ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_gNN_codebatch_predict0_c8_20k_s{seed}`.
  - Each run is bundled, trained and untrained, by stage 277's `bundle277.py`, unchanged.
- **Partners, as they stand** (stage 286's reads at 15:32, `causal/stage286/run/reads_1532.json`): E10 (10 seeds),
  G128 (5), R (5). Stage 293's swapped code and stage 286's R285 (if read by then) are described beside.

## Reader

Stage 286's reader, unchanged (`read286.one`: stage 96's kernel readout; per code and view, the own-parts spectrum's
last value, the ventricle–burden plane's worst direction, and each own part's R² from the same predictions).

## Rules (stage 286's `rules286.py` functions, unchanged)

- **Rule Q (completeness):** complete when both values are at least .40 in both views. ER complete in at least 4 of
  5: **complete**; at most 1: **not complete**; otherwise **mixed**.
- **Rule F10 (ER against E10):** per own part, each seed's weaker view; Δ = ER's median minus E10's.
  - Δ at least .05 and every ER seed above every E10 seed: **the regional code reads more**;
  - Δ at most −.05 and every E10 seed above every ER seed: **the whole-brain code reads more**;
  - |Δ| below .05: **level**; otherwise **unresolved**.
- **Rule F128 (ER against G128):** the same against G128.
- **Rule FR (ER against R):** the same against C's regional code; the words read **E's network reads more**, **C's
  network reads more**, level, unresolved.
- **The answer for ER:** stage 286's words from F10 and F128 ("holds more…", "it holds less", "each holds what the
  other misses", "level", or the words as they stand); and FR's parts on each side.

## Gates (if one fails, nothing it covers is read)

- **M (the banks):** each new masked bank passes `mask293.py`'s own check when written on the PC (inside equal,
  outside zero, the latents linked, nothing else in the folder). On the cluster each scan and the manifest have the
  PC's checksums and each link points to the cluster's main bank, whose latents, cells and graph have the PC's.
- **W (the code):** `warm.py` and `bundle277.py` unchanged (sha256), and every repo file each imports the same on the
  cluster as on the PC. Each new run's recorded arguments equal stage 293's Eg10 run's for the same seed except the
  bank (and the output folder).
- **T and L (training):** every log ends in DONE after step 20,000; training InfoNCE at step 20,000 at most half its
  step-50 value (stage 222's L1, `summary277.log_gates`). A run failing L is named; its block stays in the code as it
  is. A crash is run again from step 0 (the job moves the partial run aside).
- **X (rows):** every bundle's test rows match the main bank's test factors, and all 16 blocks of a seed match each
  other.
- **G (the reader):** stage 293's swapped code for seed 166, re-read, gives stage 293's values within 1e-9.

## Described

- Each block's seven own parts (stage 145's per-block reader, as stage 293), per parcel; extra and missing entries
  against stage 151's step A with its band (as stages 275 and 293).
- ER's untrained floor (the untrained bundles joined the same way); stage 96's linear values beside.
- ER against the swapped code (what E's blocks in the other 14 parcels change) and against R285.
- **An early read** of seed 166 alone when its 14 runs are done (one seed; no rule is read from it).

## Plain explanations, named first

1. **The network:** E's four convolutions, flatten and one linear map keep position; C's TailCode pools over the
   parcel's cells.
2. **Training alone:** each E block trains alone; C's 16 trained together (one gradient clip). Stage 299 would test
   it; paused.
3. **Steps:** E 20,000, C 40,000. This favours C.
4. **Batches:** E's 31 code neighbours on 15 parcels and random on g09; C's 31 on all 16 (which stalled g09).
5. **Width:** matched (128 units); G128 is E's network at the same width on the whole brain.
6. **Hardware:** ER on V100s, R on A100s, E10 and G128 on the PC's 3090.
7. **Seeds:** 5 (ER, R, G128) and 10 (E10).

## Expectation (before any result)

- ER complete (moderate): the swapped code was complete in 5 of 5, and E's blocks keep their step-A factors.
- F128: burden level (moderate: the swapped code was −.044); ventricle, the whole brain reads more (moderate, as the
  swapped code); thickness level or whole brain more (low: E's g10 block held half of C's thickness); answer "it
  holds less" (low).
- FR: burden, E's network reads more (high); thickness, C's network reads more (low to moderate).

## Run

- **Banks:** the PC has 9.7 GB free and a masked bank takes 3.4 GB, so the 14 banks are written one at a time on the
  PC (`mask293.py write`, gate M at writing), copied to the cluster checkout with every checksum compared, and then
  removed from the PC. Their manifests are kept in `banks/`.
- **Jobs (after the user's OK):** 70 Run:ai V100 jobs `burden-s300-gNN-s{seed}`, seed 166's 14 first. Each trains
  (stage 293's job, its command unchanged but the bank), then bundles the run trained and untrained on the cluster
  (the PC cannot hold the banks), then writes a done mark.
- **Scoring on the PC:** `wait300.sh` copies runs, logs and bundles back with checksums; reads seed 166 early; reads
  everything when all 70 are done.

## Built (21 Dec 19:10; no rule change)

- `banks300.sh` 978d7c1b9fe9 writes each bank on the PC with `mask293.py` (unchanged), copies it, compares, and
  removes the PC copy. Started 18:51 (PID in `banks.pid`, log `logs/banks.log`). g00–g08 were copied by 19:08, about
  2 minutes a bank, each passing gate M as written.
- Files: job300.sh 53abee158daf (one parcel and seed on Run:ai: stage 293's command but the bank, then `bundle277.py`
  trained and untrained on the cluster, then a done mark), `submit300.sh` 5b4702e9b0ba, `wait300.sh` 3d5e0ba79aed,
  `score300.sh` be7caa701b35, `read300.py` e4feda9b4859, `rules300.py` 3975251e3ae5, `test_rules300.py` 5594492cab6c.
  12 tests pass: names, block order, rows, floors and other runs refused, FR's words, gates M and W, the early read
  prints no rule, the full read prints every rule, a failed gate stops the read.
- **Mock** (scratch folder, not a result): the cluster's layout on the PC, 40 steps, with stage 293's g10 bank
  standing in for g00. It found one bug, fixed before any submission: under `set -e`, the bundling line's `$(...)`
  ended the script silently after training. After the fix:
  - the job trains, writes both bundles (1,000 rows, 8 units, each naming its run and whether it is trained) and
    the done mark;
  - a finished job is skipped;
  - a parcel or seed outside the stage is refused;
  - a run whose log lacks DONE is moved aside and trained again from step 0;
  - a run that trained but was not bundled is bundled again.
  The mock run's arguments differ from stage 293's Eg10 s166 only in bank, out, steps and records.
- **Smoke** (not a result): the mock's bundles stood in for all 14 parcels at seed 166, through `read300.py` and
  `rules300.py --early`. Gate G passes (stage 293's swapped code re-read to 2.6e-13). The code is joined, read and
  described; every line prints.
- **Submission waits for the user's OK:** 70 V100 jobs, 8 cores and 16 GB each, seed 166's 14 first. Stage 293's
  runs took about 1.5 h each on V100s. Other stages hold or wait for V100s, so all 70 should finish overnight. The
  early read (seed 166) comes when its 14 are done.

## Gate W amendment (21 Dec 19:12, before any result)

- **Found** while checking the bundler's imports: the cluster's `bank.py` is the 24 Nov version. The PC's (in git
  since 2 Dec) adds only the `--lesion-position sections` option (stage 87), which builds banks. The bundler imports
  `bank.py` through `causal_bundle` and reads only its `CAUSAL_FACTORS` and `CAUSAL_EDGES`, which are equal in both.
  The trainer does not import it (stage 293's check of its 36 files passed on the same cluster copy).
- **Change:** gate W accepts this one difference, and only after those two constants are found equal:
  `submit300.sh` fetches the cluster's copy and compares them before it submits. Nothing on the cluster is changed.
  Every other imported file must still be identical. The file checksums above are the amended ones.

## Dry run (19:18; `logs/submit_dry.log`)

`DRY=1 submit300.sh` passes every check: the tests; all 14 banks on the cluster with the kept manifests; the trainer
and its 36 imported files the same on the cluster; the bundler and its 41 the same, but for `bank.py` as amended
(constants equal); no stage 300 run, mark or job. It would copy the 14 manifests, `bundle277.py` and `job300.sh`, and
submit 70 jobs, `burden-s300-g00-s166` first and `burden-s300-g15-s170` last. The dry run found one bug in the
submit script's own check, fixed: the mapping of `causal/stageN` paths to the cluster's layout missed the checksum at
the start of each line. `submit300.sh` is now 5b4702e9b0ba.
- **Waits for the user's OK** to submit.

## Approved (19:26)

The user, asked "Submit stage 300's 70 V100 jobs to Run:ai?", answered "Submit the 70 jobs". `submit300.sh` runs now
(log `logs/submit.log`).

## Submitted (21 Dec 19:30)

- `submit300.sh` exit 0 at 19:30:17: every check passed again, the manifests, `bundle277.py` and `job300.sh` were
  copied and compared, and all 70 jobs were created (`logs/submit.log`), `burden-s300-g00-s166` first.
- 19:31: 18 are training, all on V100-SXM2-32GB at 0.27–0.34 s a step: all 14 of seed 166 and g00–g03 of seed 167.
  The other 52 have Pending pods. The job list says "Training" for all 70, so trust the pods and logs, not the list.
- At about 0.3 s a step, seed 166's 14 finish training about 21:15 and then bundle (about a minute each). The
  watcher then copies seed 166 and runs the early read (described only). The other 52 start as V100s free up, so all
  70 should finish overnight.
- Watcher: `wait300.sh` started from memory, PID 623237 (`wait.pid`), log `logs/wait.log`, polling every 10 minutes.
- The watcher's "logs started" count reads 5 high: its name pattern also matches stage 293's five g10 logs (23 at
  19:30 meant 18). Its traceback scan covers those five too, and they have none. It acts on neither count: copying
  and scoring go by the done marks, which only `job300.sh` writes, and only for the 14 new parcels. Left as is
  because the script is running.

## Early read (seed 166 only; described, no rule read; 21 Dec 21:35)

- The watcher found seed 166's 14 done marks at 21:11, copied them back (checksums match the cluster's) and scored
  at 21:28 (`run/rules_early.txt`). Every gate passes: G (2.6e-13), M, W (with the amendment), T and L (InfoNCE at
  step 20,000 is 3.07–4.69 over the 14 parcels), X. No restarts.
- **ER s166 is complete** (kernel last value / pair: T1 .66 / .66, FLAIR .68 / .68); not complete linearly.
- Own parts, weaker view (ER: seed 166 alone; the others: medians of their seeds, as stage 286 read them):

  | code | brain | ventricle | burden | thickness | temporal | lr | sulcal |
  |---|---|---|---|---|---|---|---|
  | ER (s166) | .984 | .853 | .676 | .900 | .932 | .960 | .827 |
  | E10 | .986 | .930 | .644 | .860 | .949 | .955 | .888 |
  | G128 | .987 | .926 | .690 | .886 | .954 | .952 | .904 |
  | R (C's network) | .989 | .861 | .242 | .942 | .949 | .965 | .858 |
  | swapped (stage 293) | .989 | .826 | .646 | .942 | .951 | .964 | .851 |
  | ER untrained | .962 | .733 | −.074 | .560 | .688 | .927 | .506 |

- Against G128: ventricle −.073, sulcal −.077, temporal −.022, burden −.014, thickness +.014. Against E10:
  ventricle −.077, sulcal −.061, thickness +.040, burden +.032. Against R: burden +.434, thickness −.042, sulcal
  −.031. Against the swapped code: thickness −.043, sulcal −.024, ventricle +.028, burden +.029.
- Blocks: outside g09 and g10, no E block reads burden or ventricle (|R²| ≤ .02). lr reads .87–.95 in 11 of the 14
  new blocks (about .50 in g02, g12 and g15). Temporal reads .68–.84 in g03, g06, g11, g12, g14 and g15, as in step
  A. One missing entry against step A: temporal in g00 (−.01).
- So far each item is as expected: complete; F128 burden level, ventricle whole brain more, thickness level; FR
  burden E more, thickness C more by .042 (below the .05 cut). One seed cannot pass a rule: rules Q, F10, F128 and FR
  wait for all five.
- 21:31: 18 done, 19 training (steps 1,600–9,000, 0.25–0.28 s a step), 33 pending, no restarts. At this pace all 70
  are done about 02:00–03:00 if V100s stay free.

## Readings (22 Dec 02:58, against the rules above; `run/rules.txt`, `run/rules.json`)

- **Runs:** all 70 trained by 01:20, 5 h 53 min after the first started. No restarts, no tracebacks. Every copy matches the
  cluster's. Scored 02:50. Seed 166 reads exactly as in the early read.
- **Gates:** G (2.6e-13), M, W (with the `bank.py` amendment made before any result), T, L and X all pass.
- **Rule Q: complete, 5 of 5.** The lowest kernel value over views is .62–.66 per seed (cut .40).
- **Rule F10 (against E10):** ventricle −.090 and sulcal −.066, the whole-brain code reads more. The other five are
  level (burden +.007, thickness +.026, temporal −.019, brain −.003, lr +.004).
- **Rule F128 (against G128, same width):** ventricle −.086 and sulcal −.082, the whole-brain code reads more. The
  other five are level (burden −.039 with the seeds overlapping, thickness +.000, temporal −.024).
- **Rule FR (against C's regional code R):** burden +.409, E's network reads more. Thickness −.056, C's network
  reads more: only .006 past the cut, but every ER seed is below every R seed (gap .037). The other five are level
  by the cut, though ER is below R in every seed on sulcal (−.036), temporal (−.019), brain and lr (−.006 each).
- **ANSWER: it holds less (ventricle, sulcal).** (The reader check of 22 Dec 07:29 keeps sulcal; most of the ventricle gap was
  the reader's.) Against C's regional code: E's network reads more on burden, C's on
  thickness.

| own parts, weaker view, medians | brain | ventricle | burden | thickness | temporal | lr | sulcal | complete (kernel, linear) |
|---|---|---|---|---|---|---|---|---|
| ER | .983 | .840 | .650 | .886 | .930 | .959 | .822 | 5 and 2 of 5 |
| E10 | .986 | .930 | .644 | .860 | .949 | .955 | .888 | 10 and 8 of 10 |
| G128 | .987 | .926 | .690 | .886 | .954 | .952 | .904 | 5 and 5 of 5 |
| R (C's network) | .989 | .861 | .242 | .942 | .949 | .965 | .858 | 1 and 1 of 5 |
| swapped (stage 293) | .989 | .826 | .646 | .942 | .951 | .964 | .851 | 5 and 1 of 5 |
| ER untrained | .962 | .702 | −.104 | .565 | .669 | .919 | .523 | 0 and 0 of 5 |

- **Described, against the swapped code** (C's blocks with E's in g09 and g10 only): E's network in the other 14
  parcels gains nothing. Burden is the same (+.004) and ventricle overlaps (+.014). Thickness is lower in every seed
  (−.055; paired by seed −.043 to −.070), as are sulcal (−.029) and temporal (−.021).
- **Described, blocks:** no extra entry. One missing: temporal in g00, 4 of 5 seeds. C's g00 block lacks it too (3 of
  5, stage 275), so it is not E's network.
- **Expectations:** every one held (complete; burden level, ventricle lower, thickness level, "it holds less"; burden
  E's network, thickness C's). The sulcal shortfall was not predicted.

**Post hoc: is the ventricle shortfall from cutting the brain up?** (`where300.py` 605ff424eea0, `run/where.txt`; on 21 Dec
at 21:36 I offered the user "the ventricles cross parcel borders" as an untested idea.) **No.**
- On T1, 98% of the voxels the ventricle changes (at 5% or more of the strongest) are in g09, and 100% at 20% or
  more. On FLAIR 64% of the strongest are in g09 and the rest is spread evenly, which looks like a brain-wide effect
  (perhaps intensity normalisation; not checked). Stage 151's step A also read ventricle in g09 alone.
- So one 8-unit block has to hold the ventricle, and with either network it holds it weakly (own part alone: E's
  .45, C's .32 in stage 275). ("Weakly" is withdrawn 22 Dec 07:29: a block read alone lacks the other factors that an own part
  needs taken away. In the whole code it reads .90 with either network; see the reader check.) Every regional seed (.81–.91) is below every whole-brain seed (.92–.94).
- Not known: whether g09's training is why. E's g09 used random batches; C's stalled on 31-neighbour ones. Stage 285
  (C's network, random batches everywhere) is being scored now and tests part of this.
- Sulcal is different: it changes every parcel about equally (at most 9% of its effect in any one), so each block
  sees a small part of it. Whether that is why it reads lower is not tested.

**What this does not separate.** ER and R differ in more than the network: E's blocks trained alone, for 20,000 steps
against C's 40,000 together, on V100s against A100s, and with random batches on g09. The thickness gap could come from
E's shorter training. "Alone against together" is stage 299's question, still paused.

**Added 05:54 (stage 285's block reads).** C's g09 block on random batches reads ventricle at .45, as E's does. So on random
batches the network makes no difference to g09's ventricle. E's network on g09 with 31-neighbour batches was not tried.

## Planned check of the reader (22 Dec 07:13, before running; described, no rule, no training): `reader300.py`

(Run 07:14-07:24, after its tests. The script's header says 07:40, a wrong clock time; it is left as run.)

- **Why.** Stage 286's post hoc (22 Dec 07:13) found that g09's random-batch blocks hold the ventricle in a curved form, and
  that the whole-code reader loses part of it. ER has such a g09. So "it holds less (ventricle, sulcal)" may be the reader
  and not the code. Two weaknesses of that reader on a 128-unit code: its smallest kernel setting (gamma .003) is already
  local at 128 units (the same grid stopped early on ADNI, stage 254), and its one kernel gives every block the same say.
- **Readers**, each with its own setting per part, chosen by 3-fold CV inside each of the same 5 folds, on stage 286's targets:
  - **wide:** stage 286's kernel with the grid scaled to the code's width (gamma = c / units, c .01–10; penalty 1e-4–10);
  - **blocks:** the same choices, plus one kernel per block of 8 units averaged over blocks, alone or mixed half and half
    with the whole-code kernel. The whole-brain codes get the same choices (G128 cut into 16 groups of 8 units, E10 into 2
    of 5), so no arm has a reader the others lack.
- **Codes:** E10 (10 seeds), G128, R, swapped, ER, R285, R+g09 random and R+g09 E (5 each).
- **What each outcome means.** Rule F's numbers under "blocks", part by part: if ER comes within .05 of E10 and G128, the
  shortfall was the reader's and "it holds less" is not shown for that part. If every seed is still below by at least .05, it
  stands. Otherwise unresolved. The verdicts above stay as the rules gave them; this only says how far to trust them.
- **Expectation:** the ventricle gap shrinks (moderate), perhaps under .05 (low); sulcal's stays (low); burden's gap between the
  two networks stays (high).

### Readings of the reader check (22 Dec 07:29; `run/reader.txt`, `reader300.py` 72c148660654)

Its tests pass: with stage 145's grid it equals the per-block reader (5e-15); on made-up data a curved signal in one block of
16 reads .01 with one kernel and .31 with a kernel per block, and noise reads 0. Weaker view, medians, as the rules' reader /
wide / blocks:

| code | ventricle | sulcal | burden | complete (blocks) |
|---|---|---|---|---|
| ER | .840 / .870 / .897 | .822 / .820 / .820 | .650 / .652 / .669 | 5 of 5 |
| E10 | .930 / .930 / .930 | .888 / .887 / .889 | .644 / .629 / .633 | 10 of 10 |
| G128 | .926 / .934 / .933 | .904 / .915 / .914 | .690 / .704 / .713 | 5 of 5 |
| swapped (stage 293) | .826 / .852 / .907 | .851 / .859 / .856 | .646 / .647 / .670 | 5 of 5 |
| R | .861 / .865 / .902 | .858 / .867 / .866 | .242 / .319 / .323 | 1 of 5 |
| R+g09 random | .753 / .810 / .915 | .847 / .853 / .852 | .410 / .422 / .443 | 5 of 5 |

- **Ventricle: most of ER's shortfall was the reader's.** −.090 and −.086 become −.033 and −.036, level by the .05 line. A small
  gap is left: every ER seed (.88-.91) is still below every whole-brain seed (.92-.94).
- **Sulcal: the shortfall stands** (−.069 against E10, −.094 against G128, every seed).
- So with this reader the answer for ER is **"it holds less (sulcal)"**.
- **E's network still reads more burden than C's:** +.35 against R, and +.23 against the batch-matched C code (R+g09 random),
  every seed above. So the batches are not why. C's still reads more thickness (−.06 in both).
- **The swapped code comes out best:** by stage 286's words it now "holds more than the best whole-brain code (thickness), and not
  only through its width" (+.08 against E10, the other six level). Against G128 it is lower on sulcal (−.057).
- **The settings' ends do not matter:** a third of the fits sat at the smallest kernel setting; extending the grid tenfold and
  the penalty a hundredfold moves no value by more than .013 (`reader300_ends.py`, `run/reader_ends.txt`, one seed per arm).
- **Expectations:** all held, including the low ones (the ventricle gap falls under .05; sulcal's stays).
- **Limits.** The check was planned after stage 300 was read. A kernel per block fits the way the regional codes are built, so it
  may favour them; the whole-brain codes were only cut into arbitrary groups. It says what a code holds, not how easily it is
  read: by the one-kernel criterion the rules' words stand.
- **For later stages:** read codes joined from blocks with a kernel per block. Ten-unit codes do not need it (E10 moves by .015
  at most).

## Planned check of seed stability (22 Dec 12:03, before running; described, no rule, no training): `seeds300.py`

- **Question** (the user, after the chart of stage 300's results: "what about seed stability ?"): do the five seeds learn the
  same code in each parcel?
- **Already stored, tabulated first (12:02):** every parcel reads the same factors in all five seeds, but how strongly varies.
  Over the 70 parcel–factor cells that read (median ≥ .10) the range over seeds is .04 at the median and .40 at most (thickness
  in g03 .30–.70 and g06 .25–.64). The whole code varies little: burden .64–.68, against .13–.47 for C's network (R).
- **Measure:** stage 184's agreement a(j | i), its functions unchanged (`causal/stage184/seed_stability.py`, daf32adad324):
  seed i's code predicts seed j's in the same view on subjects the readout was not fitted on (K′, ridge beside; five folds over
  the 1,000 test subjects), every direction of the target counted once; views averaged; 20 ordered pairs.
- **Codes, seeds 166–170:** per parcel, E's 8-unit block (ER), C's (R, stage 275) and E's untrained. Beside them each
  block's other view from the same seed. Whole codes: ER, R and G128 (128 units; all directions and the top 20), and E10.
- **Reference:** stage 184's whole-brain contrastive codes on this bank agree at .94 (8 units) and .93 (10).
- **Named first:** an untrained block can agree between seeds too, since random maps of one image keep its strongest
  variation, so trained is read against untrained. a does not say which directions are anatomy. One kernel over 128 joined
  units understates what a joined code holds (the reader check above), so the blocks are the main read.
- **Expected:** trained blocks agree at .80 or more in most parcels and above untrained; g03 and g06, whose reads vary most,
  agree least; C's blocks level with E's (within .05) but lower in g09.
- **One change, before any result (12:04):** each target code is first turned to its principal components, all kept, by stage 184's
  `reduce()`. The script's own test (a code sharing 4 of 8 directions, so a should be .50) read .24 on raw units that nearly repeat
  each other, because the readout picks a penalty per unit. With the components first it reads .48–.49 in 12 of 12 made-up
  cases, whatever the mixing. Stage 184's 8–16-unit reads used raw units, so they may be slightly low.

**The seed check ran 12:05–12:09** (`run/seeds.txt`, `run/seeds.json`). C's blocks agree more than E's in 15 of 16 parcels (.98 against
.88 at the median), against the expectation. **Post hoc, written 12:10 before running: two plain explanations** (`seeds300_why.py`):
1. **Near-empty directions.** a counts every direction once, so E's gap could sit in components that hold almost no variance. Read:
   each target component's agreement by its rank and share of variance, and P (variance-weighted); three source seeds.
2. **Something other than the factors.** Read: a from the seven true factors, from both views' style and from both together (stage
   184's `truth_shares`), for E's, C's and untrained blocks.

**Readings of the seed check (22 Dec 12:15).** Described, post hoc, no rule. Files: `seeds300.py` 22d17ea80250, `seeds300_why.py`
86d6f5faa339; `run/seeds.*`, `run/seeds_truth.*`, `run/seeds_ranks.*`. The user got the per-parcel map with every seed's reads.
- **What the parcels read is stable.** Of the 112 parcel–factor cells, 70 read (≥ .10) in all five seeds, 42 in none, none in some.
  How strongly varies: .04 at the median, most for thickness (g03 .30–.70, g06 .25–.64). In the whole code no factor moves by more
  than .036 over seeds; in C's (R) burden runs .13–.47.
- **E's blocks are less alike between seeds than C's.** a, median over the 20 pairs (K′, every direction once):

  | | median of 16 parcels | lowest | g09 | same seed's other view | from the seven factors | from the scans' style |
  |---|---|---|---|---|---|---|
  | E (ER) | .88 | .83 (g01) | .97 | .63 | .63 | .09 |
  | C (R) | .98 | .64 (g09) | .64 | .95 | .88 | −.02 |
  | E untrained | .67 | .61 (g11) | .66 | .37 | .30 | .11 |

  C's agree more in 15 of 16 parcels (by .01–.15; every C pair above every E pair in 9). E's are above untrained in all 16.
- **The gap sits in small directions.** Weighted by variance the seeds agree at .99 for both. In E's blocks components 5–8 agree at
  .89–.71 and each holds under .5% of the variance. Small is not empty: burden is a small effect itself. Not tested whether the
  part that differs matters.
- **Part of the reason:** E's blocks keep some scan style (gain, bias, noise), nearly as much as untrained ones; C's keep none.
  Why: see the last section (unfinished training). ER and R differ in the network, the steps (20,000 against 40,000) and training alone or together. E's g09, the
  one block trained on random batches, keeps none (−.01) and its views agree at .90.
- **The joined codes hide this.** On their top 20 directions ER, R and G128 agree at .960, .964 and .965 (E10, 10 units, .961). For a
  code joined from blocks, read agreement per block.
- **C's blocks with only E's g09** agree at .93 or more in every parcel; that code is complete in 5 of 5, burden .57 (ER .65).
- **Expectations:** trained above .80 and above untrained: held. g03 and g06 lowest: no (g01, g05, then g03). C's level with E's:
  **wrong**; C's lower in g09: held.
- **Next, on ADNI:** the user asked for the per-parcel seed check in stage 305 too ("Add it there", 22 Dec 12:17). Sent at 12:19 to the
  session that runs it (db0ddce2), which owns its plan, code and job.

## Why are E's blocks less alike between seeds? (22 Dec 12:29; the user: "why do you think the E - trained parcels have lower seed stability?"; post hoc, described, no training)

**Read first, from the training logs** (InfoNCE summed over both directions, chance 2 ln 32 = 6.93; mean of the last 500 steps, median
over seeds). Both networks' batches here are an anchor and its 31 nearest neighbours in the parcel's own code, except E's g09 (random).

| | step 5,000 | 10,000 | 20,000 | 40,000 | seed agreement a |
|---|---|---|---|---|---|
| E, one parcel (15 without g09) | 5.9–6.5 | 5.3–6.0 | 3.4–4.8, still falling | | .83–.92 |
| C, one parcel (15 without g09) | 5.3–6.4 | 3.3–5.4 | 1.7–3.8 | .9–2.5 | .93–.98 |
| C, g09 | 7.1 | 7.0 | 6.7 | 6.4 | .64 |
| E, g09 (random batches, an easier task) | 3.0 | 2.5 | 1.5 | | .97 |
| E, whole brain, 10 units (E10) | 2.7 | 1.1 | .5 | | .96 |

- Within E's 75 runs without g09 the final loss goes with the block's own cross-view agreement (rank correlation −.47; −.39 with each
  parcel's mean removed), but hardly with its agreement with other seeds (+.33; −.18).
- C's network has 14 GroupNorm layers, which divide a scan's gain out; E's has no normalisation.

**Planned, before running** (`seeds300_steps.py`):
1. C's blocks from its saved step-20,000 models: seed agreement, cross-view agreement and style at E's step count.
2. Stage 236's split on E's and C's blocks: s (another seed, other scan) against w (same seed, other scan). If s ≈ w, everything
   both scans show is reproduced by other seeds, and what differs is seen by one scan only.
3. Style in E10, E's network once its loss is low.
- **Expected:** (1) between E's and C's own 40,000-step values, nearer C's; no style. (2) s within .03 of w for both. (3) style under .03.

**Readings (22 Dec 12:36).** Gate: the export repeats stage 286's stored step-40,000 code exactly (gap 0). `seeds300_steps.py` 7a43ca332590
for the reads (two source seeds; the PC was busy); `run/seeds_split_*.json`, `run/seeds_style20k.json`.

| 15 parcels without g09, medians | final loss (chance 6.93) | seed agreement a | own other scan w | from the seven factors | from scan style |
|---|---|---|---|---|---|
| E, 20,000 steps | 4.4 | .88 | .63 | .63 | .09 |
| C, 20,000 steps | 2.2 | .94 | .84 | .79 | .02 |
| C, 40,000 steps | 1.3 | .98 | .95 | .88 | −.02 |
| E whole brain, 10 units, 20,000 steps | .5 | .96 | .92 | .89 | −.01 |

- **Reading: E's single-parcel networks had not finished learning.** Every measure follows the final loss, across networks and
  within C between its two step counts. The same network on the whole brain, with the same batches and steps, gets to .5, keeps no
  style and agrees at .96, so E's network is not unstable in itself.
- **What E's seeds disagree about is seen by one scan only.** s = .64 against w = .63: another seed reproduces everything a seed's two
  scans share. The rest (a .86 against s .64 here) is scan-specific.
- **Steps explain part of it.** At E's 20,000 steps C is at .94, so about 40% of the gap goes with C's extra steps. The rest is that
  E learns a single parcel more slowly: at 10,000 steps the losses are 5.6 and 4.2.
- **g09 fits:** C's never left chance there (6.4 of 6.9) and agrees at .64; E's, on easier random batches, got to 1.5 and .97.
- **Does not fit neatly:** among E's own 75 runs a lower loss does not go with higher seed agreement (+.33; −.18 within parcels),
  only with higher cross-view agreement (−.39 within parcels). The evidence is between set-ups, not within E.
- **Not tested, my guesses at why E is slower on a parcel:** no normalisation, so it has to learn to ignore each scan's gain (C's
  GroupNorm divides it out); one weight per position instead of pooling, on a sixteenth of the brain. The direct test is to
  train E's parcels for longer, or with normalisation.
- **Expectations:** all three held.
- **Tested (23 Dec 11:48, stage 316):** four parcels trained to 80,000 steps close about half of the gap (.52), and their thickness and brain reads reach C's.
  Every read in these notes is at 20,000 steps.
