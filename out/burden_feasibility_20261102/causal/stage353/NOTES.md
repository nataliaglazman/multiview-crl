# Stage 353: does the contrastive model still lead a well-tuned 2 mm autoencoder?

**Status:** rules written 26 Dec 2026, before any code or run of this stage. The user chose "Train a stronger autoencoder (2 mm)" (26 Dec 2026, 18:03 GMT) on a card that said: "I tune its batches and train it up to
3 times longer, rules written first. Roughly 12 GPU hours. Shows if contrastive still leads a well-tuned one." The project's assistant fixed the design below from my survey. This covers six GPU runs, their exports and
the CPU jobs that prepare and score them. Not covered: more seeds or set-ups, commits, pushes.

## Question

Stage 344's autoencoder (Q) was the contrastive job with only the loss changed. Its batches, learning rate and length were never tuned for it. Would a tuned one, trained longer, close the gap?

## Round 1: tuning, three runs

Seed 42, 20,000 steps, stage 344's Q command except as stated. **180 of the 710 training people with usable FreeSurfer measures are left out** of the training scans.

| set-up | batches | learning rate |
|---|---|---|
| A | look-alike (Q's own: 31 neighbours, codes read again every 500 steps) | 1e-4 |
| B | random (`--uniform`) | 1e-4 |
| C | random | 3e-4 |

- **The draw:** `numpy.random.default_rng(353)`, 180 of the 710 without replacement. The bank has one scan pair a person (checked: no ID twice). ADNI's files here record no relatives. Stage 273 found no near-twin pair among
  the training people; the preparation job checks again (T1 correlation of .80 or more, stage 276's line) and stops if the draw splits a pair.
- **Left out of everything:** the tuning runs read a separate copy of the 2 mm scans whose training part holds the other 941 people. Its validation and test parts hold the 180 (120 and 60), so nothing in round 1 reads the 272
  test people, not even the losses in the log. Look-alike batches and the codes' scaling are made from the 941 alone. The files with patterns fitted on all 1,121 people are not copied, so a run that asked for them would crash.
- **The choice:** the set-up with the highest mean reading. Stage 344's reader and its 84 measures, five folds over the 710, scored only on the 180, codes at step 20,000; the mean of the one-scan score (T1 and FLAIR averaged) and the
  both-scans score (side by side). On a tie (within .002 of the highest) the earlier letter is taken.
- **The trainer.** A and B use stage 301's trainer as Q did. C needs a copy with one new option, `--lr`. On made-up scans the copy at 1e-4 must give the same weights as the original to the last bit.

## Round 2: the final autoencoder, three runs

The chosen set-up, all 1,121 training people, seeds 42, 1 and 2, 40,000 steps from step 0, a checkpoint every 2,000 steps. The code is called **T**: T40 (step 40,000, the main one), T30 and T20.

## Scoring

Stage 344's reading, bias and graph tests, unchanged, on the 272 test people, with one scan and with both. T40, T30 and T20 against stage 344's saved Se (contrastive, step 20,000) and Qe (its autoencoder, step 20,000).

- **Main question:** Se minus T40, in reading, bias and graph, with one scan and with both (six rows).
- **Second:** T40 minus Qe. Did the tuning help?
- **Generous check:** Se minus T again, with T in each row at whichever of the three steps gives the contrastive model the smallest lead. This peeks at the test people, in the autoencoder's favour, and its interval does not count the picking. A
  lead that is real at 40,000 and still real here is called **robust**. One that is real at 40,000 but not here is reported as such.

**Words, sizes and intervals are stage 344's.** Gaps are signed so that above 0 is better for the first named. **Real difference:** at least .01 (reading), .02 (bias) or .05 (graph), and the 95% interval on one side of 0. **No difference that
counts:** the whole interval within that size of 0. **Cannot tell:** anything else. Reading and bias: the middle of three runs, 1,000 draws of people and runs. Graph: the mean of three runs, the spread over 400 subsets of 80% of the people and over
the runs added as squares, Student's t.

## Gates: if one fails, nothing after it is run or read

1. Every old code file and saved part has its named checksum. Every new code has the named step, 512 units, and the same people in the same order.
2. Each new run's settings differ from Q's only as listed here. The final runs start as the same network as Q (held-out matching loss at step 0 within .002); the three tuning runs start as one another.
3. Each new run's training loss at its last step is at most half the first logged one.
4. The 180 are absent from the training part of the tuning scans and from the training people in every round 1 code.
5. Four parts of stages 328 and 331 are run again and repeat the saved numbers within 1e-6. "Nothing adjusted" is the same for every code.
6. With people shuffled, T40 leaves the bias of nothing adjusted within .02, and its graph score is at most .10.
7. A second program counts every gap again from the part files.

**Dropped from stage 344's gates:** the held-out rebuilding loss of .364 or less. In stage 344 that loss was lowest at step 4,000 and then rose, while reading kept improving to step 20,000. So it does not say which autoencoder is
better. It is printed, not used.

## Expected, written before the runs

- Contrastive still ahead with one scan, called real, in reading and in the graph: 80%.
- With both scans, the graph: "cannot tell", 75%.

## Limits

- One seed per set-up in the tuning. A difference between set-ups can be chance.
- Three set-ups only. Decoder size, an L1 loss, other shifts and more than 40,000 steps are not tested.
- The contrastive model stays at 20,000 steps and gets no tuning here.
- The results of Q and of ae512 (stage 175) on the 272 were already known when these set-ups were picked.
- The same 272 people have judged many stages.

## Running

At most six GPU runs, each on one V100, submitted by a watcher on the PC (`auto353.sh`). It submits a new GPU run only if fewer than three of this stage's are unfinished, or fewer than two while stage 350 or 352 has a job waiting. A run that has started is not
stopped for them. A run that Run:ai moves goes on from its last save. The watcher never submits a job a second time and stops at the first failed gate. Per-person data stays on the cluster.

## Tests before any run (26 Dec 2026, on made-up data, all on the PC's processor)

- `check_copy353.log`: the trainer copy leaves the same weights to the last bit as stage 301's, without `--lr` and with `--lr 1e-4`, for random and look-alike batches. At 3e-4 it differs.
- `trial353.log`: parts, join, rules and recount on made-up people. Stage 344's own answer comes back exactly. The recount notices a changed number and a changed word, and every gate stops the reading.
- `mock353.log`: both job scripts in a folder laid out like the cluster's: tuning scans, three tuning runs (B killed and started again), choice, one final run, and the refusals (another set-up, seed or shift; a loss that does not halve; a
  left-out person who was trained on). **Two of my checks were wrong at first and I changed them after seeing them fail.** (1) B, killed and started again, had to equal an unbroken run to the last bit. It differs by 7e-08 at most, with the
  same losses: rounding, since one wrong batch would move weights by about 1e-4. The limit is now 1e-6. (2) Codes after 100 steps had to read the made-up measures. They cannot yet. Instead, codes made of the measures' own causes must read them
  (.94) and the same codes given to other people must not (-.03 and -.04). An earlier rehearsal (`mock353_first.log`) failed because the test loaded the wrong trainer for C, which the job refused.
- `test_auto353.log`: the watcher on a pretend cluster: order, limits on jobs at once, a failed run, a lost login, a submission that breaks off, a second start, a seventh GPU run.
- The scoring job (`job_score353.sh`) is stage 344's with this stage's files; it was not rehearsed as a whole. On the cluster, 154 of the files it names have the named checksum; the other two are this stage's own.

## Round 1 submitted (26 Dec 2026, 19:18 GMT)

- Jobs `burden-s353-prep` (done), `burden-s353-tune-a`, `-tune-b` and `-tune-c`. The watcher's log is `wait.log`, its process number is in `wait.pid`.
- **The preparation found 5 near-twin pairs among the 1,121 training people (largest r .943); the draw splits none of them.** So my line above, that stage 273 found none there, does not hold for this check. It changes nothing in the
  tuning: both people of every pair are on the same side.
- The watcher was restarted at 19:25 GMT with one repair (`wait_1.log` is the first part). Run:ai lists a waiting job as "0/-" at times, and the first version looked only for "0/1", so it could have missed a waiting job of stage 350 or
  352. Neither stage had a job in the list at 18:43 or 19:25 GMT. `test_auto353.log` now covers this.

## Result (read 27 Dec 2026, 00:41 GMT; out/rule.txt, out/result.json, out/logs/recount.log)

**With one scan the contrastive model still leads the tuned autoencoder in reading, bias and graph; with both scans in reading only. All four leads are robust. The tuning and the longer training gave the autoencoder no gain that counts.**

**The choice:** C (random batches, 3e-4). Mean reading on the 180: A .332, B .336, C .342. The three final runs ended on 26 Dec at 23:22 GMT and the scoring at 23:42. No run was interrupted.

**Gates: all pass.** Saved numbers repeat within 5e-14, stage 344's own answer exactly. People shuffled: bias .633 (nothing adjusted .630), graph .005. Training loss .653 / .635 / .635 to .129 / .129 / .130 (seeds 42, 1, 2). The
final runs start as Q does. The 180 are absent from every round 1 code. The second program gets the same 40 gaps and the six main lines; no close calls.

Se minus T (above 0: contrastive better):

| | T at 40,000 (the answer) | T at the step kindest to the autoencoder |
|---|---|---|
| reading, one scan | +.089 [+.049, +.117] real | 20,000: +.081 [+.041, +.105] real, **robust** |
| reading, both scans | +.048 [+.009, +.080] real | 20,000: +.041 [+.001, +.066] real, **robust**, only just |
| bias, one scan | +.029 [+.009, +.045] real | 30,000: +.028 [+.008, +.042] real, **robust** |
| bias, both scans | +.010 [-.008, +.029] cannot tell | 20,000: +.005 [-.011, +.021] cannot tell |
| graph, one scan | +.136 [+.084, +.189] real | 30,000: +.132 [+.079, +.185] real, **robust** |
| graph, both scans | +.033 [-.033, +.099] cannot tell | 20,000: +.019 [-.044, +.081] cannot tell |

T at 40,000 minus Qe (did the tuning help?):

| | one scan | both scans |
|---|---|---|
| reading | -.014 [-.038, +.012] cannot tell | -.017 [-.046, +.011] cannot tell |
| bias | +.006 [-.007, +.019] no difference that counts | +.002 [-.017, +.015] no difference that counts |
| graph | +.043 [-.002, +.088] cannot tell | +.025 [-.027, +.077] cannot tell |

1. **C's gain in the tuning did not carry over to the 272.** There T at 20,000 reads .333 and .370 (one scan, both), Qe .339 and .380. With one seed a set-up, its win on the 180 may have been chance.
2. Longer training did not help reading: .333, .329, .325 at 20,000, 30,000 and 40,000 steps with one scan; .370, .365, .363 with both. The held-out rebuilding loss was lowest at step 2,000 (.301 to .304) and rose to .372 to .376.
3. Described only: lesion load reads better in T than in Qe (one scan .33 to .45, both .51 to .61), grey matter worse (.48 to .45, .55 to .50).
4. Both expectations came true: contrastive ahead with one scan in reading and graph; the graph with both scans "cannot tell".

**Limits.** Those listed with the rules. The tuning covered three set-ups with one seed each; decoder size, an L1 loss and more than 40,000 steps are untested. So these changes do not close the gap, which does not show that no autoencoder could.

**Correction.** The rules above say that stage 273 found no near-twin pair among the training people. This stage's own check found 5 (T1 correlation of .80 or more, largest .943). The draw splits none, so the choice is not affected. In round 2 all
training people are used, as in stage 344.
