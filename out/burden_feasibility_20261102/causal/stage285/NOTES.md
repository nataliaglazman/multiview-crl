# Stage 285: stage 275 with random batches (rules written 21 Dec 08:25, before any result)

Claimed 21 Dec 08:24 by desktop session a2ff1eda; the user: "Set it up" (to: a new stage retraining with wider
batches and rerunning the pairwise heads).

## Question

Stage 275 dropped the residual channel and the parcel blocks became local (R275a), but g09's block barely trained
(ventricle .32, brain, burden and lr lost) and stage 271's pairwise heads came out unresolved (R275b). Stage 275's
post hoc traced g09 to its batches: each batch was the anchor and its 31 nearest subjects on g09's own code, so once
the code held ventricle size, nothing in the batch told the subjects apart. With random batches, g09 trained alone
learned ventricle in both scans. Does random batching repair g09 in the full model, keep the blocks local, and do the
pairwise heads then recover what pairs of parcels share?

## Known before these rules

- Stage 171 (with the residual, 31 neighbours): 10 extra entries per seed, 0–1 missing.
- Stage 275 (no residual, 31 neighbours): 0 extra, 3–5 missing (g09 brain, burden, lr in all seeds; g00 temporal in
  3; g10 burden in 2). R275b: a_all .80/.64/.71/.67/.62, a_U .70/.41/.55/.48/.41 (seeds 166–170), unresolved.
- Stage 275 post hoc (g09 alone, seed 166, 5,000 steps): 31 neighbours, ventricle T1/FLAIR .89/.61, cross-view r .19;
  1,999 neighbours .90/.89, .96; with the residual and 31 neighbours .68/.55, .15.

## Arm

Stage 275's runs exactly (its `parcel_warm.py`, sha256 22520b9ab5dd; `--untied --parcel-batches --no-residual`,
GEO16, 8 units per parcel, 40,000 steps, records every 2,000, the step-20,000 model kept, seeds 166–170) with
`--code-neighbours 1999` in place of 31. Each parcel's batch is then its anchor and 31 subjects drawn uniformly from
the other 1,999 training subjects (`NeighbourhoodBatchSampler` draws uniformly from the pool): random batches, drawn
per parcel. Runs `ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100_s{seed}`.

## Reads

Stage 275's, unchanged: `export275.py` (trained and untrained), `reads275.py` (each block's seven factor own parts
per view on the 1,000 test subjects, stage 145's C1 readout), statuses with stage 271's band (in at least .13 in both
views, out below .07 in both, else borderline), against stage 151's step A.

## Rules

- **R285g (does g09's block train?):** g09's step-A entries that are in: brain, ventricle, burden, lr. Per seed,
  **g09 missing** = how many of these four are out in g09's block (stage 275: 3 in every seed).
  - At most 1 in at least 4 of 5 seeds: **g09's block trains with random batches**.
  - At least 3 in at least 4 of 5 seeds: **it does not**.
  - Otherwise **unresolved**.
- **R285a (are the blocks local?):** R275a's rule. Extra (out in step A, in in the block) at most 2 in at least 4 of
  5 seeds: **the blocks hold only what their scans show**; at least 6 in at least 4: **they hold more than their scans
  show**; otherwise unresolved.
- **R285b (the pairwise heads):** stage 271's method H unchanged (as R275b) on the new codes, with R271's rule and
  words: a_all and a_U both at least .80 in at least 4 of 5 seeds: **the heads recover the codes' intersections**;
  either at most .50 in at least 4 of 5: **they do not**; otherwise **unresolved**.

## Described

- Missing entries per seed against stages 275 and 171; each factor's reads per parcel against both.
- Each block's cross-view r and loss from the training records, against stage 275's.
- For R285b: shares per seed against stages 275 and 271; pair kinds; missing and leaking factors; exclusion reads;
  I (InfoNCE alone) and F (untrained heads).

## Expectation (before any result)

- R285g: trains (moderate: the post hoc is one seed, 5,000 steps, g09 alone).
- R285a: local (high: each encoder still sees only its parcel's scan).
- Missing elsewhere may grow: the hard negatives may have pushed weak factors such as sulcal into the blocks (low).
- R285b: unresolved (low: stage 275's heads failed mostly by leaking temporal and missing sulcal, which g09 does not
  cause; g09 is in 15 of 120 pairs).

## Run

Five jobs on CREATE's `biomed_a100_gpu` (one A100 each, 12 cores, 48 GB; stage 275's took 4 h 14 min), the job
script `create/job.sbatch` (stage 275's with the new name and `--code-neighbours 1999`), the trainer already
there (stage 275's copy, same sha256). `wait.sh` polls, copies back, exports, reads, runs the heads and writes
`run/rules.txt`, as in stage 275. Synthetic only.

## Amendment 1 (21 Dec 08:40, before any result; no rule changes)

A fact about the rules, found while checking `score285.py` on stage 275's results: a pair whose two blocks share no
factor is not readable (stage 271), so stage 275's 15 pairs with g09 (a block holding only ventricle) were left out
of R275b, which scored 105 pairs. If g09 trains here, those pairs become readable (brain, burden and lr are shared
with other blocks) and all 15 have ventricle in U, which the heads must leave out. R285b's shares may then move for
that reason alone. Described as well: R285b's shares over the 105 pairs without g09, beside the full shares.

## Built (21 Dec 08:28)

- `score285.py` (R285g, R285a, R285b and the described items; the heads run with stage 275's `score275.py heads`),
  `test_score285.py` (6 tests pass: g09's step-A entries; stage 275's g09 misses 3 in every seed, stage 171's 0;
  the words; the training record parses; amendment 1's shares equal the full ones on stage 275). On stage 275's own
  results it gives stage 275's verdicts.
- `create/job.sbatch` (stage 275's with the name and `--code-neighbours 1999`), `create/submit.sh` (copies the
  job script, checks sha256 on CREATE: stage 275's trainer, the parcels, crop_warm.py, the job script), `wait.sh`.
- No GPU smoke: the PC's GPU was in use by another session, and the flag changes only the batch pools. A CPU check at
  full size: 16 pools of 1,999 neighbours build in 4.9 s, the samplers in 4.9 s, and batches have 32 distinct
  subjects; the spread over 1,999-neighbourhoods costs .7 s a parcel. About 21 s a rebuild, 80 rebuilds: about 30
  minutes added to a run. (The g09 post hoc's slower steps came with other jobs on the PC's GPU.)
- **Submitted 21 Dec 08:28** (job array `39443507`, `s285`, seeds 166–170). `wait.sh` (PID in `wait.pid`, log
  `logs/wait.log`) watches, copies back and scores into `run/rules.txt`.

## Considered after the rules, before any result (21 Dec 13:45; no rule change)

Stage 286's early read and its post hoc found that the parcel encoders are C's network (the recipe's backbone and a
TailCode per parcel; InfoNCE alone, no prediction term), which on the whole brain loses burden's own part without
the residual (stage 50, item 41). With the residual, stage 171's g09 and g10 blocks read burden's own part at
.42–.56 in every seed; without it, stage 275's read −.03 to .41. Stage 285 keeps that network and has no residual.
So if g09 now trains (R285g), its ventricle, brain and lr may return while burden's own part stays near 0. The
rules and expectations above are unchanged; this is recorded so the reading can name it.

## Seeds 168–170 to move to Run:ai (21 Dec 15:58, before any result; no rule change)

- **Why:** the user asked, in another session, "same for stage 285" (after asking to move stage 293 to Run:ai). At
  15:35 seeds 166 and 167 were running on CREATE (3 h 25 min and 1 h 29 min in). Seeds 168–170 were pending
  ("Resources"), with Slurm's guessed start at 22 Dec 01:31. Only the pending seeds move. Moving 166 and 167 would
  restart them from step 0.
- **What changes:** only where seeds 168–170 train: Run:ai's A100 nodes (A100-SXM4-40GB) instead of CREATE's A100
  80GB PCIe. The command, the trainer, the rules and the scoring stay the same. All five seeds stay on A100s, as does
  stage 275, this stage's reference. Stage 279 found the frozen recipe byte-identical on CREATE's and Run:ai's A100s.
  The run names keep `a100`.
- **Checked (15:40–15:50):**
  - The code is the same on CREATE and in the Run:ai checkout: every `.py` under training/, data/, models/, utils/,
    eval/ and the shim, the stage folder's `*.py`, `runai_warm.sh` and stage145/. Only stage275/ is missing on Run:ai.
    `submit285.sh` copies stage 275's `parcel_warm.py` (22520b9ab5dd) and the parcels (51c60fb303c7) there, which are
    CREATE's files by checksum.
  - The main bank (all 24 files) is the same on CREATE and Run:ai.
- **Files:** runai/job285.sh 564e813bcf5a (one seed: `create/job.sbatch`'s command unchanged through `runai_warm.sh`;
  a restarted run is moved aside with its log, then trains from step 0), runai/submit285.sh c60acf9d90d0, wait2.sh
  d152d844d9b5 (replaces `wait.sh`: polls CREATE for 166–167 and Run:ai for the moved seeds, copies back from both,
  runs `wait.sh`'s PC part unchanged, then adds R285 to stage 286 with `run286.sh score`).
- **Waits for the user's OK** to cancel CREATE tasks 39443507_168–170 and submit three A100 jobs (`burden-s285-s168`
  to `s170`, 12 cores and 48 GB each). Run:ai's A100s had a 7-hour wait in stage 259. Cancelling gives up CREATE's
  queue place.
- **More checks (15:40–15:46):**
  - Stage145/ on Run:ai also holds `crop_masks.npz` and `job.sh`, which CREATE lacks. The parcel arm never reads
    them (`parcel_masks` uses stage 145's crop masks only when `--parcels` names stage 145).
  - A 40-step mock of the Run:ai layout on the PC (scratch folder) ran `job285.sh` for seed 168 from a partial run.
    The partial run was moved aside, training finished with DONE, and the step-20 model was kept. Seed 166 was
    refused.
  - `DRY=1 submit285.sh` passes: 168–170 are still pending, the code (280 files) and the bank (24 files) are the same
    on both clusters, and nothing of these names exists on Run:ai.

## Approved (21 Dec 15:46)

The user, asked "Approve both moves: stage 293 on V100s, and stage 285's seeds 168–170 cancelled on CREATE and run
on A100s?", answered "Approve both". `runai/submit285.sh` runs now (log `logs/submit_runai.log`).
- **Submitted 15:48** (`logs/submit_runai.log`, exit 0). CREATE tasks 39443507_168–170 were cancelled; 166 and 167
  still run there. Stage 275's trainer, the parcels and `job285.sh` were copied, with checksums matched. All three
  jobs (`burden-s285-s168` to `s170`) started at once on NVIDIA A100-SXM4-40GB. `wait.sh` (PID 223515) was stopped.
  `wait2.sh` (PID in `wait.pid`, log `logs/wait2.log`) watches both clusters.
- **16:49, one restart:** Run:ai moved seed 169 to another node at 16:49, so it began again from step 0. The job
  moved the partial run aside (`stage285/preempted/` on the cluster). A restart repeats the same computation, so only
  time is lost. At 18:35 seed 166 was done on CREATE and 167 was still running there. On Run:ai, seeds 168 and 170
  were at steps 20,250 and 20,450, and 169 at 12,750, about 0.49 s a step. Expected: 168 and 170 about 21:15, 169
  about 22:15, then the PC part and stage 286's re-score (about 23:00–23:30).

## Readings, part 1 (22 Dec 05:54): R285g and R285a, from the block reads

The block reads were final at 03:06 (`run/code_reads.json`, all five seeds); the pairwise heads are still running (three
of five seeds done). R285g and R285a need only the block reads, so `score285.py` was run on them with an empty heads folder,
into `run/rules_blocks.txt`. The watcher's own `run/rules.txt` follows with R285b.

- **Training:** all five reached step 40,000 and wrote DONE, no tracebacks (166–167 on CREATE, 168–170 on Run:ai).
- **R285g: g09's block trains with random batches.** Missing 0, 0, 0, 1, 0 of its four step-A factors (stage 275: 3 in
  every seed). Lower view: brain .24–.33, ventricle .45–.46, burden .25–.29, lr .06–.09. Cross-view r .89–.93 (stage 275
  .54–.73).
- **R285a: the blocks hold only what their scans show.** 0 extra in every seed.
- **Described: random batches cost every other parcel.** Missing 6–8 entries per seed (stage 275: 3–5). Counting falls of
  at least .05 with every seed on one side: sulcal in all 15 other parcels (g06 .70 to −.00, g15 .69 to .04), thickness
  in 13, brain in 9, temporal in 7. Burden's own part in g10 is −.02 to −.00 in every seed (stage 275: −.02 to .41).
  Nothing rises outside g09.
- So with C's network g09 needs random batches and the other 15 need 31-neighbour ones. Stages 293 and 300 used that
  mix for E's network.
- **g09's ventricle is no better:** .45, the same as E's block on random batches (stage 293). Stage 151's step A reads
  .59 from the scan itself. (Corrected 22 Dec 07:29, part 2: this compares blocks read alone. In the whole code the
  ventricle is as good as before, or slightly better.)
- The expectations for these two rules (g09 trains; local) held.

## Readings, part 2 (22 Dec 07:29): the pairwise heads (R285b) and the whole code

The watcher ended 07:03 with no failure (`run/rules.txt`); its block lines equal the 05:54 run's.

- **R285b: they do not** (the heads do not recover the codes' intersections). Both shares are at most .50 in at least 4 of 5
  seeds:

  | seed | 166 | 167 | 168 | 169 | 170 |
  |---|---|---|---|---|---|
  | a_all (stage 275) | .36 (.80) | .40 (.64) | .29 (.71) | .36 (.67) | .53 (.62) |
  | a_U (stage 275) | .21 (.70) | .33 (.41) | .16 (.55) | .29 (.48) | .46 (.41) |
  | without g09's pairs: a_all, a_U | .41, .26 | .46, .41 | .33, .21 | .41, .36 | .61, .57 |

- **Not only because g09's pairs became readable** (amendment 1). All 15 of them fail in every seed, but the other 105 give
  the same words.
- **How they fail:** the heads miss shared factors (sulcal in 12-23 pairs, brain in 5-12) and leak others (temporal in
  17-27, sulcal in 11-27; ventricle and burden in g09's pairs). The plain reason for the misses: random batches left less
  sulcal, thickness and brain in the blocks (part 1).
- Expectation "unresolved" (low): wrong, it is a clear no.
- **The whole code** (stage 286's rules): not complete in any seed (stage 275's: 1 of 5).
- **Stage 285's use:** random batches on g09 alone repair C's regional code; everywhere, they damage it. With stage 285's g09
  block put into stage 275's code and each block given its own kernel, the code is complete in 5 of 5, with ventricle .92
  (stage 275's own .90) and burden .44 (.32). See stage 286's post hoc and stage 300's reader check.
