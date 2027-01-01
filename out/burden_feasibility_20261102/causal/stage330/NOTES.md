# Stage 330: regional networks on the 1 mm ADNI scans

Claimed 23 Dec 2026 12:51, rules written 23 Dec 12:55, before any of this stage's code, runs or results (desktop session 71325f58).
The user: "can we plan and run reginoal networks for 1mm images? consider whether the size/number of parcels should change here and
if the networks should change as well."

**Status: finished 23 Dec 21:53.** First round read 17:24 (`rules_r1.txt`, `score_r1.json`; submitted 13:49 on the user's "Submit the jobs"). Second round read 21:42 (`rules_r2.txt`, `score_r2.json`) and shift check read
21:53 (`rules_shift.txt`, `score_shift.json`), both on the user's "Submit both" (18:18). The cut scans (74 GB, `adni/stage330/boxes`) are still on the cluster; `job_cut.sh` makes them again in four minutes.
Run:ai's list shows some finished jobs as "Failed" or "Running"; their own logs end in "JOB DONE".

**In short.** 1 mm by region reads more than 2 mm by region (three copies each: .342 against .329, own parts .302 against .283). The fine detail has no part in it. It is two small steps of about equal size: smaller random
moves in training, and a closer look at each region. By the rule only the first counts; the second misses the line by .00002. Keep 16 regions.

## Results of the first round (one copy of each arm)

All gates pass. All 160 runs finished, every training loss halved, no arm is unfinished (at most 19 of 64 regions stop at the last step). Sixteen runs of B64 (g48 to g63) were
stopped by Run:ai and continued from their last save; a few jobs of other arms were moved within two minutes of starting and began again.

| code | numbers | all measures (192) | own parts (37) |
|---|---|---|---|
| 2 mm, whole brain (R_stop) | 512 | .285 | .233 |
| 1 mm, whole brain (stage 290) | 512 | .304 | .258 |
| 2 mm, 16 regions (ER, stage 305) | 512 | .329 | .283 |
| **1 mm, 16 regions (F16)** | 512 | **.345** | **.300** |
| the same, blurred to 2 mm detail (B16) | 512 | .344 | .302 |
| 1 mm, 64 regions (F64 at 512) | 512 | .317 | .267 |
| 1 mm, 64 regions (F64) | 2,048 | .355 | .304 |
| the same, blurred to 2 mm detail (B64) | 2,048 | .350 | .296 |

| question | by the rules | all measures | own parts |
|---|---|---|---|
| 1. Does the fine detail help? 16 regions | **no: the same** | +.001 [−.005, +.007] | −.002 [−.011, +.008] |
| the same with 64 regions | **no: the same** | +.004 [−.001, +.009] | +.009 [+.000, +.017] |
| 2. Should the regions be smaller? 512 numbers | **no: reads less** | −.028 [−.038, −.018] | −.033 [−.048, −.020] |
| the same with all 2,048 numbers | the same | +.010 [+.001, +.019] | +.004 [−.010, +.017] |
| 3. Does the closer look help by itself? | **yes: reads more** | +.016 [+.008, +.026] | +.019 [+.008, +.031] |
| 4. Does 1 mm by region beat 2 mm by region? | **yes: reads more** | +.016 [+.008, +.028] | +.017 [+.003, +.033] |

So: keep 16 regions, and train two more copies of F16. In question 2 the +.010 is .0097, just under the line of .01. Above it the answer would have been "more numbers, not better ones": 16 again.

**What it says.** The whole gain over 2 mm is there without the fine detail. What the 1 mm arms share is the closer look (a cell covers 16 mm instead of 32) and smaller random moves
(3 mm instead of 6; plain explanation 2). **This stage does not tell those two apart.**

- **An oversight of mine:** stage 314 had written on 22 Dec that `--jitter` counts voxels and that a new 1 mm run should use 6. I set 3, as stage 276 did, and had not read that line.
- For the moves: the 1 mm whole-brain code also gained (+.019, +.024) with the same smaller moves and no closer look (its cells cover 32 mm).
- Against them: with an earlier network at 2 mm, no moves at all cost .085 (stage 187) and moves twice as large changed little (−.008, stage 196). No stage has compared 3 mm with 6 mm.
- Questions 1 and 2 are not touched: all four arms move alike.
- **A check that would settle it:** stage 305's 2 mm networks with moves of 3 mm (one flag, 16 runs, 4 V100 jobs). If they read as much as B16, smaller moves are all it takes and nobody needs
  the 1 mm scans; if they read as ER does, it is the closer look.

**Described, no rule**

- The fine detail makes the matching easier and adds no anatomy (plain explanation 5): the lowest held-out loss is .190 against .204 at 16 regions (lower in 11 of 16) and .464 against .519 at 64 (59 of 64).
- F16 reads more than ER on 147 of the 192 measures. By kind: cortical thickness +.035 [+.016, +.053], other volumes +.020 [+.011, +.033], cortical volume +.016 [+.008, +.027], cortical area +.004 [−.008, +.019].
- **Medial temporal measures go against question 2** (11 of them: hippocampus, amygdala, entorhinal, parahippocampal). 64 regions read them better at either length: .397 with 2,048 numbers and .361 with 512, against
  F16's .323 (at 512: +.038 [+.013, +.060]) and ER's .297. The ventricles go the other way (.680 with 512 numbers against .740). Seen after the fact, in three groups.
- Effective rank at the stop 24.7 of 32 (ER 19.2): the codes fill more of their numbers, but not all. The untrained networks read .131 (16 regions) and .179 (64).

**Against the expectations.** Right: question 4's word ("more", 65%), though +.016 is under the +.02 to +.03 I expected. Wrong: the fine detail (expected +.01 to +.02, most of it in thickness; there it is −.004 [−.017, +.009]),
smaller regions (expected +.01 to +.03 on own parts with 2,048 numbers) and the closer look (expected within .01).

## Results of the second round (three copies of F16)

Read 23 Dec 21:42 (`rules_r2.txt`, `score_r2.json`). Trained 18:19 to 21:36, scored by 21:42; no job was moved. All gates pass, and every code of the first round reads exactly as before.

**The lead over 2 mm by region stands with three copies:** every copy of F16 is above every copy of ER in both tables.

| code | all measures (192) | its three copies | own parts (37) | its three copies |
|---|---|---|---|---|
| 1 mm, 16 regions (F16) | .342 | .345, .343, .338 | .302 | .300, .302, .303 |
| 2 mm, 16 regions (ER) | .329 | .328, .328, .330 | .283 | .283, .281, .287 |
| F16 − ER | +.013 [+.005, +.023] | | +.018 [+.009, +.030] | |

- F16 reads more on 143 of 192 measures and on 27 of 37 own parts. By kind: thickness +.028 [+.012, +.044], other volumes +.016 [+.009, +.028], cortical volume +.015 [+.008, +.026], cortical area +.001 [−.011, +.014].
  Medial temporal +.024 [+.008, +.040], deep grey +.020 [+.004, +.039], ventricles +.024 [+.011, +.039].
- Question 1 keeps its word: the fine detail adds nothing (−.002 [−.006, +.002], own parts −.001 [−.007, +.007]).
- Question 2 with all 2,048 numbers now says "reads more" (+.013 [+.005, +.021]; own parts +.003, the same), because F16's mean fell by .003 with its two new copies; F64 has one copy. With 512 numbers 64 regions still read less
  (−.025, −.034). By the rule: more numbers, not better ones. Keep 16.
- The report's 22 means were recomputed from its per-measure numbers: equal.

## Results of the shift check (S16: 2 mm, 16 regions, moves of 3 mm; one copy)

Trained 18:28 to 21:44, scored by 21:53; no job was moved. All gates pass: ER, R_stop, B16 and F16 read as before, all 16 regions are whole and name their moves of 1.5 voxels. Before training, all 16 networks scored exactly
as stage 305's on unmoved scans, so only the moves differ. The report's 22 numbers were recounted from its per-measure numbers: equal.

| comparison | all measures (192) | own parts (37) | over both |
|---|---|---|---|
| the moves alone, S16 (.334, .295) − ER (.329, .283) | +.006 [−.002, +.014]: the same | +.012 [+.002, +.023]: more | **reads more** |
| the closer look alone, B16 (.344, .302) − S16 | +.00998 [+.002, +.017]: the same | +.007 [−.002, +.016]: the same | **the same** |

**By the rule: the smaller moves explain it. It hangs on .00002:** at +.01000 the reading would have been "both help".

**Beside the rule (seen after the fact): two small steps of about equal size.**

- Copy by copy, in both tables: S16 (.334; .295) lies above all three copies of ER (.328 to .330; .281 to .287) and below all four copies with the closer look (F16 three times and B16: .338 to .345; .300 to .303). F16's three
  copies lie .008 and .007 above S16 on average.
- **They help different measures.** The closer look: cortical thickness (33 measures), .228 to .242 with it, .199 to .211 without (S16 .209); B16 − S16 +.033 [+.020, +.046]. The moves: the other volumes (44), .476 to .485 with
  small ones, .462 to .467 with large ones; S16 − ER +.012 [+.005, +.023], deep grey +.021 [+.005, +.037], ventricles +.017 [+.004, +.033]. Cortical area gains from neither.
- That is why the tables differ: 29 of the 37 own parts are other volumes, 4 are thickness.
- With small moves the networks match new people better: lowest held-out loss .229 against .258 (seed 42, lower in 15 of 16 regions); effective rank at the stop 22.3 against 19.4.

**What follows**

- The best regional code is F16 (three copies). Its input need not hold 1 mm detail: B16 reads as much.
- A 2 mm regional network should get `--jitter 1.5`: about half the gain for one flag (one copy).
- The whole-brain 1 mm code's lead over R_stop (+.019 [+.008, +.029], own parts +.024; stages 276 and 290) carries the same difference in moves, 3 mm against 6.
  **Tested 24 Dec in stage 333:** the smaller moves give about two thirds of it (.65 [.24, 1.09]).
- No more copies: the rule asks for none, and nothing above depends on which step is larger.

**Against the expectation.** Wrong: I gave the closer look 60% and the moves 10%, and expected S16 to read as ER does or a little less.

## What we know

- At 2 mm, sixteen regional networks (stage 305's ER) read more held-out anatomy than one whole-brain network of the same 512 numbers:
  .329 against .285 over all measures, .283 against .233 on own parts.
- On the whole brain, 1 mm scans read more than 2 mm scans: .304 against .281, own parts .258 against .232 (stage 290).
- No regional network has been trained on 1 mm scans.
- Principal components of small boxes gain nothing from 1 mm (stages 243 to 247). They keep only 8% of the fine detail, so this says
  little about a trained network.

## What changes, and why

- **The scans:** `bank_n4_192` (1 mm) instead of `bank_n4_96`. The same people and splits.
- **The network's layers do not change; what it looks at does.** At 1 mm a scan is eight times larger, and a region fills a few percent
  of it. So each region is cut out in a window. The largest of the 16 regions is 90 mm long and fits a window of 96 voxels, exactly
  the size the network already takes. Its weights stay the same in number, and a step costs the same. Each of its cells now covers
  16 mm instead of 32 mm: a closer look.
- **The regions: 16 as before, and 64 smaller ones.** At 1 mm a region holds eight times as many voxels. A network trained to recognise
  a person stops learning once that is easy, and finer scans make it easier. Smaller regions keep it hard. The 64 regions (stage 212's
  GEO64, about 41 mm across, at most 54 mm long) fit a window of 64 voxels: the same four layers and the same 16 mm cells. A step costs .29 as much.
  If 64 reads more, 128 regions (at most 42 mm long, a window of 48) are the next step; if not, there is no reason to go smaller.
- **32 numbers a region stay.** At 2 mm the regional codes filled about 19 of their 32 dimensions (effective rank at the stop, 14 to 23), so width was not the limit.
- **Everything else is stage 305's recipe:** the scan alone, zero outside the region, look-alike batches (31 neighbours in the region's
  own code), InfoNCE, AdamW at 1e-4, 20,000 steps, a checkpoint every 2,000, 32 numbers a region, stage 267's stopping rule. Moves of up
  to 3 voxels and 3 degrees, as in the 1 mm whole-brain runs (stage 276): that is 3 mm here and was 6 mm at 2 mm.

## The four arms (first round: one copy of each, seed 42)

| arm | scans | regions | window | numbers per scan | runs |
|---|---|---|---|---|---|
| **F16** | 1 mm | 16 | 96 | 512 | 16 |
| **F64** | 1 mm | 64 | 64 | 2,048 | 64 |
| **B16** | the same, blurred to 2 mm detail | 16 | 96 | 512 | 16 |
| **B64** | the same, blurred to 2 mm detail | 64 | 64 | 2,048 | 64 |

- **Blurred:** every 2 x 2 x 2 block of the 1 mm scan is replaced by its mean over brain voxels (0 where under half the block is brain),
  which is how the 2 mm bank was made. Same windows, network and moves, so F minus B is the fine detail and nothing else.
- F64 and B64 are also read at **512 numbers:** each region's top 8 principal components (units standardized, fitted on the training people,
  in their natural proportions).
- **Reused:** ER (three seeds), R_stop, and the 1 mm whole-brain code R1_stop (stage 290's exports).

## The measure

Stage 305's M with its reader: 253 FreeSurfer measures of 982 people read from each scan's code, the mean held-out R² over the measures the
image reads (192 whole, 37 own parts), 272 people no network trained on. One kernel per region among the reader's choices.

## Rules

**One comparison, one table:** the difference Δ with its 95% interval (1,000 resamples of people).
- **more:** Δ ≥ .01 and the interval above 0. **less:** the mirror.
- **the same:** |Δ| < .01 and the interval inside ±.02. **cannot tell:** anything else.

**One comparison, both tables:** "reads more" if one table says more and none says less; "reads less" the mirror; "mixed" if one of each; "the same" if
both say so; otherwise "cannot tell".

| question | comparison |
|---|---|
| 1. Does the fine detail help? | F16 − B16, and F64 − B64 |
| 2. Should the regions be smaller? | F64 − F16, with all 2,048 numbers and with 512 |
| 3. Does the closer look help by itself? | B16 − ER |
| 4. Does 1 mm by region beat 2 mm by region? | the chosen 1 mm code − ER |

- **Question 2** says "smaller regions" only if F64 reads more both ways. If only the 2,048 numbers read more: "more numbers, not better ones".
  Anything else: keep 16 regions.
- **The chosen code** is F64 if question 2 says "smaller regions", otherwise F16. In question 4 F64 stands at 512 numbers, as many as ER has.
- **Second round.** If the chosen code reads more than ER, it gets two more copies (seeds 1 and 2), and question 4 is read again with three copies
  against ER's three: it stands if the word is still "more" and every copy is above every copy of ER in a table that says so. If the
  chosen code does not read more than ER, no more is trained and 2 mm stays the default for regions.

**Why one copy first, and why .01.** Three copies of ER read .3278, .3281 and .3300 over all measures, and .2809, .2829 and .2869 on own parts. So copies
differ by at most .006, and the uncertainty comes from the people, who are the same in every arm. .01 is above the noise of training.

**Unfinished runs** (added 23 Dec 13:25, before any run). On simulated scans regional networks needed 50,000 steps (stage 316). On ADNI at 2 mm 20,000 were
enough: 33 of 48 runs had their lowest held-out loss earlier, and the mean was level from step 14,000 (.288, .280, .278, .277). Small regions at 1 mm may
be slower. So if more than half of an arm's regions have their lowest loss at step 20,000, the arm is marked unfinished: its reading is a lower bound, and
longer runs are put to the user before anything is said against that arm.

## Gates (if R or M fails, nothing is read; an arm that fails T is not read)

- **R:** ER's and R_stop's M come out as in stage 305 (.328524 / .283182 and .284570 / .233423) within .002; 192 and 37 measures.
- **M, before each run trains:** its windows equal the bank's scans inside the region (for the blurred arms, their block means) and are 0 outside. And
  their block means correlate at .99 or more with the same region of the same person's 2 mm scan. The two banks' grids are one 1 mm voxel apart along two axes.
- **T:** every region of the arm finished with all 11 evaluations; its exports hold R_stop's people in R_stop's order at the step named.
- Runs whose training loss does not halve are named; their blocks stay in.

## Plain explanations, named before the results

1. **The yardstick is a 1 mm one.** FreeSurfer measures the 1 mm T1 scan. A gain in its measures need not mean a gain in everything.
2. **Smaller moves.** 3 mm instead of 6 mm. The same in all four arms, but part of B16 − ER.
3. **T1 and FLAIR are not aligned** (1.4 mm apart at the median, over 4 mm in one person of ten). At a region's border they show different tissue, more so in
   small regions. Stage 227 found that this changes nothing for boxes of 26 mm.
4. **More numbers.** F64 has four times as many as F16. Hence the reading at 512.
5. **An easier cue.** Both scans of a person come from one session and one scanner. Finer scans may show that more clearly, and a network may match on it.
   This would lower the matching loss without raising M.
6. **The same 272 people** have judged many stages. A pick between two codes on them flatters the winner a little.

## Described, no rule

- M by kind of measure (cortical thickness, area, volume; other volumes) and by stage 305's three groups. Fine detail should show in thickness first.
- The untrained networks of F16 and F64; the 1 mm whole-brain code; the stopping points, the held-out matching loss and the effective rank of every region (near 32: more numbers are needed); after the second round, memorisation and seed agreement.

## Expectation (before any result; low confidence)

- Fine detail: +.01 to +.02 over all measures at 16 regions, largest in cortical thickness; less certain at 64.
- Smaller regions: own parts +.01 to +.03 with 2,048 numbers; with 512, "cannot tell" is likeliest.
- Closer look: within .01.
- The chosen code against ER: +.02 to +.03 over all measures ("more", 65%).

## Cost

First round: one CPU job to cut the regions, then 160 runs in 24 V100 jobs. Sixteen-region jobs hold four runs, about 3.4 hours; 64-region jobs hold eight, about 2 hours (from stage 305's step time on
a V100 and the ratio of .29 measured on the PC). Then one CPU job. Second round: 8 or 16 jobs more.

## Additions while building (23 Dec, 13:17 to 13:37; no run had started)

- **The regions are cut out once, by a CPU job of their own, before any training** (480 files, 79 GB, in `adni/stage330/boxes`; deleted when the stage ends).
  Otherwise 160 runs would each read a large part of the 1 mm scans from the shared disk, about 4 TB in all. Gate M checks each run's windows
  against the scans themselves, so a fault in the cut cannot pass.
- **The windows hold the regions:** with the biggest move (3 degrees and 3 voxels) at most .02% of a region leaves its window. The 64 regions hold 32,000 to
  41,000 voxels at 1 mm, twice as many as the 16 did at 2 mm (16,000 to 20,000); the 16 hold 131,000 to 159,000.
- **How small a gain can show:** two 1 mm whole-brain codes were told apart to about ±.011 (stage 290: +.016 [+.006, +.028]). So a gain under
  about .01 will come out as "cannot tell" or "the same", not as "more".
- Question 4 at 512 numbers, and "anything else: keep 16 regions" in question 2, were left open above and are now written into the rules.
- **Gate M lets a few scans lack the region.** 11 of the 1,552 people have at least one of the 64 regions empty in a scan (9 training, 2 test people; the
  worst lacks nine in T1, those looked at all at the front of the brain; counted on the cluster, totals only). Such scans are counted, not compared; more
  than 8 of the 32 checked is refused. These people stay in every arm, as in stage 305.

## The shift check (rules written 23 Dec 18:21, after the first round was read, before any code or run of the check)

The user: "Submit both" (23 Dec, 18:18), to two more copies of F16 and this check.

**Question.** Is the gain of the 1 mm arms the closer look, or only their smaller random moves (3 mm instead of 6)?

**One new arm, S16:** stage 305's 2 mm regional networks and job, with `--jitter 1.5` instead of 3: moves of up to 3 mm, as in the 1 mm arms. Rotations stay at 3 degrees. Seed 42, 16 runs
in 4 V100 jobs, then one CPU job. Stopping rule, reader, people and measure as above.

**Two comparisons**, each read with this stage's words over both tables:

- **The moves alone:** S16 − ER (the same scans and network; ER has three copies).
- **The closer look alone:** B16 − S16 (the same detail and the same moves in mm; the windows with their 16 mm cells are what differs).

| the moves alone | the closer look alone | reading |
|---|---|---|
| anything else | reads more | **the closer look explains the gain** |
| reads more | anything else | **the smaller moves explain it:** 2 mm scans with moves of 3 mm will do, and nothing shows that the closer look adds to them |
| reads more | reads more | **both help** |
| anything else | anything else | **not settled:** no more runs without the user's word |

**Gates.** R as above, read again in this job. T: all 16 regions with their 11 evaluations and exports, each run's own report naming moves of 1.5 voxels, 3 degrees and the 2 mm bank. B16 and F16, read again here,
come out as in the first round within .002.

**Plain explanations, named beforehand.** (1) S16 and B16 are one copy each; copies differ by up to .006. (2) A moved scan is a little blurred, more so on a 2 mm grid than on a 1 mm one: here that counts as part of the closer look. (3) Added 23 Dec 18:28, before
any run of the check: **the moves are not quite equal.** The 2 mm networks turn the scan about the middle of the whole brain, the 1 mm windows about the region's own middle, so at 2 mm a turn also carries a region along.
Measured with the trainer's own function (`moves330.py`, no scans): a region's centre moves 6.6 mm on average in ER, 3.9 in S16, 3.1 in the 1 mm windows. S16 closes 78% of the gap. If S16 reads as ER does, the
last .8 mm will hardly explain the gain; if S16 gains, a lead of B16 over it may in part still be moves.

**Described:** F16 − S16; the kinds of measure; stopping points, matching loss and effective rank beside ER's.

**Expectation (low confidence):** the closer look explains it 60%, not settled 20%, the moves 10%, both 10%. S16 reads as ER does or a little less, because smaller moves make people easier to memorise.

The second round's own rule (three copies of F16 against ER's) is not changed by this check.

## Files

- `window330.py`: the cut, the windows, gate M; runs stage 301's trainer and stage 228's export unchanged. `maps330.npz`: both region maps.
- `job_cut.sh`, `job_train.sh`, `job_score.sh`: the three kinds of job. `curve330.py`: a run's curve and stopping point. `score330.py`: joins, reads, rules.
- `submit330.sh` (`DRY=1`: checks only), `wait330.sh`: submission and watcher. `cluster_files.txt`: the reused files' checksums. `bank_grids.json`: the two banks' grids.
- Tests on made-up scans and codes: `standin330.py`, `test_window330.py`, `check330.sh`, `mock330.sh`, `test_score330.py`, `mock_job330.sh`, `mock_wait330.sh`. Results in `checks.txt`.
- The shift check: `job_shift.sh` (stage 305's training job with the smaller moves), `shift330.py`, `job_shift_score.sh`, `submit_shift330.sh`, `wait_shift330.sh`, `cluster_files_shift.txt`; tests `test_shift330.py`, `mock_shift330.sh`, results in
  `checks_shift.txt`. `moves330.py`: how far a region really moves in each arm. On the cluster everything of it is in `adni/stage330/shift/`.

## Not in this stage

A bias test with the new codes (stage 323's); aligned T1 and FLAIR scans; other layers or wider networks; components of the 64 regions at 1 mm.
