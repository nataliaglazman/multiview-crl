### Stage 318: does adjusting for the regional code leave less lesion bias than the whole-brain code? (real ADNI scans, no training; claimed 22 Dec 15:00, rules written 22 Dec 15:00, before this stage's code or any of its results; desktop session efd5f499, a fork of db0ddce2; the user: "can we also run the lesion bias test using these regional codes?")

**The question.** Stage 304 let each person's real lesion load drive a simulated treatment and a simulated outcome, so lesion load is the
only confounder and the true effect is 1. It then adjusted for a code learned from the scans instead of for the lesion load. The
whole-brain code (R_stop) left a bias of .277 with both scans and .290 with one. Adjusting for nothing leaves .628. Does stage 305's
regional code leave less?

**What changes from stage 304: only the code.** The 982 people (results on the 272 held out), lesion load (FreeSurfer's ST128SV), the 84
measures, the 100 simulated studies per measure, the folds, the reader, the estimator and the 1,000 resamples of people are stage 304's,
run by its own script (`stage304/quick/bias304.py`). For R_stop and ae512 its saved results are used, resample by resample, so every
code meets the same people and the same studies.

#### The codes

- **Regional:** stage 305's code at its stopping points, 16 regions × 32 units a scan, seeds 42, 1 and 2.
- **Whole-brain:** R_stop, 512 units a scan, the same three seeds.
- **Both scans:** the T1 and FLAIR codes side by side (1,024 units). **One scan:** T1 alone and FLAIR alone, the two biases averaged.
- *Described only:* ae512; three R_stop seeds joined (stage 305's C1536: more networks, no regions).

#### Known before these rules

- Stage 305's file holds the regional code's reads **one scan at a time**, looked at 14:58. Lesion load: R² .647, against .544 (R_stop) and
  .381 (ae512). Right lateral ventricle: .786 against .812 and .803, so the regional code reads it *less* well. Mean of the 84 measures:
  .431, .396, .340.
- No bias has been computed with the regional code, and it has not been read with both scans side by side.
- *Added 22 Dec 15:26, before any result here:* the same one-scan reads of lesion load for each seed (last section): regional .663, .632, .647;
  R_stop .543, .571, .544. The rules were not changed.

#### The rules (margins are stage 304's, unchanged)

**A, the question (lesion load).** Δ = bias left by the regional code minus bias left by R_stop; each is the median of three seeds.

- "The regional code leaves less bias" if Δ is −.06 or lower, its 95% interval lies below 0, and all nine pairs of seeds agree.
- "The regional code leaves more bias" is the mirror image. Anything else is "no clear difference".
- Read twice: with both scans (**the main answer**) and with one scan (the second).

**B, is bias still left?** (stage 304's R1; both scans) "Clear bias is left" if the regional code's whole interval lies above .10, "little bias
is left" if it lies below, otherwise "unclear".

**C, the cost rule** (stage 304's R2; both scans, 84 measures). It says: bias left = the bias with nothing adjusted × the share of the
measure that cannot be read from the code. "The rule gives the size" if the average miss has its whole interval at or below .05, "it does
not" if the whole interval lies above .05, otherwise "unclear".

**Always reported, no verdict:** the right lateral ventricle; the average bias over the 84 measures, with its interval; UC Davis lesion
volume; ae512; three R_stop seeds joined; the regional code read with one kernel per region among the reader's choices (stage 305's reader).

#### What the test can see

Stage 304 saved 80 made-up data sets with no true gap (one scan, `gate4/r3_none*.json`). Rule A fires in 0 of the 80. At a margin of .05 it
would fire in 3, at .04 in 8, so the margin stays. Adding a true gap to the same data sets, A finds .06 in about half of them, .08 in 83%
and .10 in 95%. With both scans stage 304's intervals were a little narrower (±.030 against ±.035). So **"no clear difference" will not
mean that the codes are equal**, and Δ is always given with its interval.

#### Gates (any failure: nothing is read)

1. By checksum: stage 304's scripts and inputs, and the four joined code files of stage 305.
2. The regional code's one-scan reads of lesion load and of the ventricle, with stage 305's reader, equal stage 305's own within .002.
3. Same studies and people: the bias with nothing adjusted equals stage 304's on every resample, for every part; and stage 304's saved parts,
   joined again here, give its published numbers within 1e-6.
4. Group results only. No subject ID and no per-person value leaves the cluster.

#### Plain explanations, named before the results

- **Sixteen networks, not regions.** Stage 317 tests this for reading. Here only three R_stop seeds joined are shown beside.
  *(22 Dec 15:26, before any result here: stage 317 has reported. Regions without training do not explain the reading gain; many networks do not
  for own parts, and are not settled over all measures.)*
- **The 84 measures were chosen because R_stop and ae512 read them well,** which favours those two codes in the average.
- **More lesion signal in one scan than in the other.** Shown by giving T1 and FLAIR apart.

#### Expected (before any result; low confidence)

- **A, both scans:** the regional code reads lesion load at about .70, so the cost rule gives .19 and the bias comes out near .24. Δ about −.04:
  "no clear difference" is more likely than not.
- **A, one scan:** the cost rule gives .22 against .29. Δ about −.06, a coin toss for the word.
- **B:** clear bias is left. **C:** the rule gives the size.
- **Ventricle:** .01 to .02 *more* bias with the regional code. Average of the 84 measures: about .02 less.

If A passes, the paper may say: on real scans, with a simulated treatment and outcome, a regional code leaves less bias than a whole-brain
code when lesion load is the confounder. If it does not, it may give the two biases and Δ, without a claim about which is better.

### Are the 16 regions stable from seed to seed? (22 Dec, 15:26; the user: "can we also test these parcels for cross-seed stability?"; described, no rule; on this PC, no job, no training)

**Yes, in all three senses of "seed".** The first was already measured, the other two were worked out now from saved results.

1. **The code learned in each region** (stage 305's seed check, `stage305/agree.txt`; 431 people not trained on). One training seed's code
   predicts another's with R² .81 to .91 over the 16 regions, median .83. Untrained networks: .05 to .23. A whole-brain network of the
   same width: .91. The 16 regions together: .94, against R_stop's .95.
2. **What can be read from each region** (stage 317's saved reads; 272 held-out people, one scan at a time; `seeds318.py`, `seeds.json`,
   `seeds.csv`). For a typical measure two seeds differ by .009 to .015 in R², depending on the region (192 measures). Lesion load:

   | lesion load, held-out R² | seed 42 | seed 1 | seed 2 |
   |---|---|---|---|
   | g05, right front | .558 | .541 | .568 |
   | g11, right back, top | .507 | .487 | .478 |
   | g03, left front | .402 | .457 | .463 |
   | g07, left front, top | .426 | .427 | .477 |
   | all 16 regions together | .663 | .632 | .647 |
   | whole-brain code | .543 | .571 | .544 |

   These four regions lead in every seed. The largest gap between seeds in any region is .066 (g15). The order of the 16 regions hardly
   changes (rank correlations .95 to .98). Every regional seed reads lesion load better than every whole-brain seed.
3. **The cut itself** (`cuts318.py`, `cuts.json`). The regions are k-means on voxel positions, cut once, from one random start. Ten other starts
   on the same voxels: one gives the same regions (Dice .98), nine give their **left-right mirror image** (Dice .93 to .98 with the mirrored
   cut, .58 to .65 with the cut as it is). All eleven fit equally well (within .04%). So there is one cut and its mirror image.

**What this does not show.** Nothing was trained on the mirror image, so results for one named side rest on this cut. The seeds share the same
272 people, so their gaps leave out the uncertainty from people. The bias itself is given for each seed by the job below.

### Built and rehearsed (22 Dec, 15:29; nothing is submitted, no result exists)

- **Files:** `bias318.py` eb2d752aa960 (stage 304's script does the studies, reads and estimates; this one swaps the code, joins and says the rules),
  `job_s318.sh` ad6105cf4085, `wait318.sh` 37d563d0247c, `submit_s318.sh`. Tests: `test_bias318.py`, `world318.py` (made-up people), `mock318.sh`.
- **Tests on made-up people:** with R_stop's own codes in the regional files every difference is 0, so both sides meet the same people, studies,
  folds and reader. A regional code that holds more of the lesion gets "leaves less bias". A changed reference number, other studies or a
  missing part stop the reading.
- **Rehearsal** (the real submit script, job and watcher with stand-ins for the cluster): killed after 6 of 15 parts, then one failing part, then
  finished; the 6 parts were kept and the report equals the uninterrupted run's. A wrong code file, a second submission and a subject ID in a
  log are each refused.
- **Real dry run passes:** 37 files on the cluster are the named ones, logged in, no such job or folder.
- **The job:** one CPU job (`burden-s318`, 16 cores, no GPU). Stage 304's took 7 minutes; the cluster may restart it, and it then goes on from the
  parts that are done.

**Next, only on the user's word:** `bash out/burden_feasibility_20261102/causal/stage318/submit_s318.sh`. It submits the job and starts the watcher, which
copies the group results to `causal/stage318/out/` and prints the rules.

### Result (22 Dec, 15:37; job `burden-s318` 15:30 to 15:34, one start; the user: "Submit the job")

All gates pass: stage 305's reads come back within 1e-6, stage 304's 186 numbers exactly, same people and studies in every part.
`check318.py` recomputes the rules from the saved parts without this stage's or stage 304's code: the same within 1e-15 (`out/check.txt`).

| lesion load: bias left (true effect 1) | regional | whole-brain (R_stop) | difference Δ | word |
|---|---|---|---|---|
| **A, both scans (main)** | .272 [.220, .329] | .277 [.223, .332] | −.006 [−.035, +.023] | **no clear difference** |
| A, one scan | .269 [.217, .325] | .290 [.235, .349] | −.022 [−.049, +.003] | no clear difference |

- Nothing adjusted: .628. The regional code removes 57% of that, R_stop 56%, ae512 52% (.304).
- **B: clear bias is left. C: the rule gives the size** (average miss .032 [.025, .040]).
- **Seeds:** .272, .275, .270 for the regional code; R_stop .277, .285, .272.
- **Average of the 84 measures, both scans:** .375 against .396, Δ −.021 [−.031, −.014], lower in 75 of 84. Small but steady.
- **Right lateral ventricle:** .170 against .144, Δ +.026 [+.008, +.045]: a little *more* bias with the regional code.
- **UC Davis lesion volume:** .323 against .342, Δ −.018 [−.045, +.008]. Three R_stop seeds joined: .271 for lesion load, as the regional code.
  Stage 305's reader (a kernel per region) changes nothing (.271).
- By scan: T1 alone .288 against .328; FLAIR alone .254 against .253.

#### The better reading hardly lowers the bias (found after the result; described, no rule; `gap318.py`, `out/gap.txt`)

With one scan the regional code reads lesion load at R² .647, R_stop at .544. By the cost rule that should save .065 of bias. It saves .022.
The gap between the two, +.043 [+.014, +.065], has the same sign in all nine seed pairs. The 84 measures say the same with both scans: the
rule says −.044, found −.021, gap +.022 [+.013, +.028].

So the cost rule gives the *level* of the bias (within .03 on average), but overstates what a better-reading code gains. **It should not be
used to rank codes.** The regional code leaves more than the rule says (+.030 on average; R_stop +.010, ae512 +.017).

Two explanations, neither tested:

1. **Noisy targets.** R² is read with lesion load itself as the target. The adjustment has to be learned from treatment and outcome, which are
   noisy, with about 790 people. Signal spread over 16 networks may be harder to pick up that way.
2. **The wrong people.** R² counts the people with the heaviest lesions most. The simulated treatment levels off there, so reading them better
   helps the bias less.

A test that separates them: the same studies, adjusting for the lesion load *predicted from the code* (one number a person) instead of the code.
If the regional code then leaves clearly less bias, it is (1), otherwise (2) is left. One short CPU job, no training. Not started.

#### Against what was expected

Bias expected near .24, found .272; Δ expected −.04 with both scans and −.06 with one, found −.006 and −.022. The words for B and C, the
ventricle's direction and the average of the 84 measures (about −.02) came out as expected.

#### What may be said

On real scans, with a simulated treatment and outcome, the regional and the whole-brain code leave about the same bias when lesion load is the
confounder (.272 and .277). No claim about which is better: a true gap of .06 would have been found only about half the time, but with both
scans the interval leaves out a gain larger than .035.

## Part 2: why does the better reading hardly lower the bias? (rules written 22 Dec 15:41, before the code or any result of this part; the user: "Set it up")

**The question.** The regional code reads more than R_stop, but its bias falls by less than the cost rule says. Lesion load, one scan: the rule says
−.065, found −.022, a **shortfall** of .043. Mean of the 84 measures, both scans: −.044, −.021, .022. Two explanations:

1. **Noisy learning.** The reader learns the adjustment from a drawn treatment (yes or no) and a noisy outcome, with about 790 people. The cost
   rule uses the reading of lesion load itself, which has no such noise.
2. **The wrong people.** R² rose for people whose treatment hardly depends on their lesion load. *Less likely from the start:* lesion load is
   already the logarithm of the volume, so heavy lesions do not dominate R².

**The test.** Everything stays as it was: people, codes, folds, reader, the 100 drawn studies. Only what the reader *learns from* changes: the
treatment's probability and the outcome without its noise, in place of the drawn ones. The bias is then measured on the same drawn studies.
This needs the true lesion load, so it explains the result; it is not a method. The shortfall then splits exactly:

- **noise** = Δ found − Δ without noise;
- **rest** = Δ without noise − Δ the rule says (explanation 2, and whatever else the rule leaves out).

**The rule** (medians of three seeds, 1,000 resamples of the 272 people). Read for the mean of the 84 measures with both scans (**main**: the most
precise) and for lesion load with one scan:

- "**mostly noisy learning**" if noise − rest has its 95% interval above 0;
- "**mostly the rest**" if it lies below 0;
- otherwise "**both, or unclear**".

**Shown beside it, no verdict:** each code's bias without noise; lesion load with both scans; T1 and FLAIR apart; the right ventricle; the test as first
described to the user (adjusting for one number, the lesion load predicted from the code); and the reading error in the lightest, middle and
heaviest third of lesion load (90 or 91 people each).

**Gates:** the new run's reads equal the saved ones on every resample within .002 (stage 304's tolerance); the bias with nothing adjusted within 1e-9;
files by checksum; group results only. *(Changed 15:53, before any result: the reads' limit was 1e-6, but rounding ties between the reader's settings
have broken so strict a gate before, in stage 257.)*

**Known before:** everything in the result above. The shortfall was found after the fact in these same people, so this explains it here; it does
not confirm it anywhere else.

**What follows.** If it is noisy learning, the extra lesion signal is in the regional code and more people, or a more compact code, should turn it into
less bias (testable next). If it is the rest, the better R² is of little use for this kind of adjustment.

**Expected:** mostly noisy learning over the 84 measures; for lesion load the same direction, but perhaps "unclear" (one measure is noisy).

**Can the test tell? Checked on made-up data (22 Dec 15:54, third row 16:04, before any real result; `worlds318.py`).** One measure, one scan, three
seeds of each code, the real numbers of people, units and studies. Reads are .61 to .68 for the regional code and .48 to .60 for the whole-brain one
(real: .65 and .54). Ten data sets of each world:

| made-up world | the rule says | found | noise | rest | the test's word |
|---|---|---|---|---|---|
| **spread:** the regional code holds the measure in 16 regions, a sixteenth in each | −.060 | −.025 | +.040 | −.005 | mostly noisy learning, 10 of 10 |
| **extremes:** the regional code is better only for people more than 1 SD from the mean | −.045 | −.045 | +.001 | .000 | unclear, 10 of 10 (there is no shortfall) |
| **heavy**, a control built to give the other answer: a heavy-tailed measure, and the regional code is better only for the highest 7% | −.057 | −.024 | −.011 | +.045 | mostly the rest, 7 of 10; unclear, 3 of 10 |

- Signal spread thinly over many regions is **enough to make a shortfall like the real one** (real: −.065 and −.022).
- **The test never gave the wrong word** in these 30 data sets.
- **Explanation 2 makes a shortfall only for a heavy-tailed measure.** With a measure shaped like the logarithm of lesion load, better reading at the
  extremes lowers the bias as the rule says (row 2). So "mostly the rest" for lesion load would point to something not yet named; for the mean of the
  84 measures it could also come from heavy-tailed ones. *(Corrected 16:04: this line first said that explanation 2 cannot make one at all.)*
- The control's first two versions did not make the regional code read better, so they could not serve; only their reads were looked at.
- One measure is enough for a shortfall of this size: made-up ones of about .035 were explained rightly in 17 of 20 data sets, the real one is .043.
  The interval of noise − rest was ±.02 to ±.05. The mean of 84 measures should be more precise.

**Built and rehearsed (22 Dec 16:04).** One CPU job, `burden-s318w`, 16 cores, nothing trained. Submitted 16:05 (the user: "Submit the job").

- `why318.py` in 8 parts: each code on the 84 measures with both scans, and on two measures (lesion load, right ventricle) with both scans, T1 and FLAIR.
  `job_w318.sh`, `wait_w318.sh`, `submit_w318.sh` (`DRY=1` = checks only). Checksums: `checks_w.txt`.
- Tests (`test_why318.py`) pass: the true measure leaves no bias, a useless code leaves the full one, noise + rest = shortfall, a changed read fails the gate.
- Rehearsal (`mock_w318.sh`, made-up people) passed: submitted, finished, copied back; killed after two parts, one part made to fail, then finished with
  the same report; a wrong code file and a subject ID in a log are refused.
- Dry run 15:59: the 53 input files on the cluster are the named ones; no such job or folder exists.
- `check_why318.py` works out gate, split and words a second time without the scorer; on the rehearsal's results it gives the same numbers.

### Result of part 2 (22 Dec 16:06, written 16:10): mostly noisy learning

The job ran from 16:05:36 to 16:06:40, one start; every gate passes (reads within 1e-14 of the saved ones). `check_why318.py` gives the same numbers
within 1e-15. Results: `out_why/rule.txt`, `check.txt`, `noise.txt`.

**By the rule, "mostly noisy learning" both times.** Regional minus whole-brain code:

| | the cost rule says | learned without noise | found | shortfall | noise | rest | noise − rest |
|---|---|---|---|---|---|---|---|
| mean of the 84 measures, both scans (**main**) | −.044 | −.042 | −.021 | +.022 [+.013, +.028] | +.021 [+.013, +.026] | +.001 [−.002, +.005] | +.020 [+.009, +.026] |
| lesion load, one scan | −.065 | −.061 | −.022 | +.043 [+.014, +.065] | +.040 [+.010, +.061] | +.003 [−.006, +.013] | +.036 [+.005, +.061] |

noise − rest is above 0 in all nine seed pairs of both rows (+.015 to +.019; +.021 to +.045).

**What noise costs each code** (looked at after the result, `noise318.py`). Over the 84 measures: the regional code +.030 [+.020, +.040], in 83 of 84
measures; the whole-brain code +.009 [−.001, +.021], in 65 of 84. The regional code pays more in 78 of 84. Without noise the cost rule is right on
average for both (.345 against .345; .387 against .389).

**Lesion load alone does not show the simple story.** Its noise part of .040 is only to a third the regional code's own cost (+.012 [−.019, +.041]). The
other two thirds are the whole-brain code getting *worse* without noise: .290 → .318, a change of +.027 [−.003, +.051], in all three seeds and with T1 and
FLAIR alike. **Not explained.** The made-up data never show it (at most +.007). Part of it may be chance: this shortfall was noticed because it was
large, and among the 84 measures the same change reaches +.030. So the conclusion rests on the 84 measures.

**Shown beside it, no verdict:**
- **One number a person** (lesion load predicted from the code) gives the regional code the whole gain the cost rule promised: one scan .229 against
  .294, Δ −.065 [−.094, −.036]; both scans .207 against .242, Δ −.035 [−.070, .000]. The signal is in the code and can be used once it is boiled down.
  This needs people whose lesion load is known.
- **Not the wrong people.** The better reading is not a matter of the heaviest loads: the regional code gains most in the middle third, and least, or
  nothing, in the heaviest. Squared error saved in the lightest, middle and heaviest third: T1 .15, .18, .09; FLAIR .03, .11, −.06; both .05, .13, −.10
  (minus = the regional code reads worse).
- **Right ventricle:** part 1 found .026 more bias with the regional code. That is noise too: without it the codes are level (−.003 [−.020, +.019]).

**What it means.** The cost rule says what a code *holds*. A study also pays for learning the adjustment from its own noisy data, and pays more when the
signal is spread over many units. With about 790 people that cost the regional code half of its gain (mean of the 84 measures). So do not rank codes
by the cost rule alone.
Same people as part 1: this explains that result and confirms nothing elsewhere.

**Next, if wanted:** can the regional code be made compact *without labels* and keep the lesion signal? Then this test again. Saved codes, one CPU job.
