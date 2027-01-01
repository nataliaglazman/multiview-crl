# Stage 333: is the whole-brain 1 mm lead only its smaller moves?

Claimed 24 Dec 2026 00:16, rules written 24 Dec 2026 00:16, before any of this stage's code, runs or results (desktop session 71325f58, the session of stage 330).
The user, 24 Dec, to "Do you want me to test the whole-brain case, by training three copies of the 2 mm whole-brain network with the smaller moves on Run:ai
(3 GPU jobs of about 5 to 6 hours each, then one CPU scoring job)?": "Submit it".

**Status: finished 24 Dec 2026 01:41.** Submitted 00:34 (`burden-s333-s42`, `-s1`, `-s2`, GPU), trained by 01:19, scored by 01:40 (`burden-s333-score`, CPU). Report `score.json`, readings `rules.txt`.
Two changes to the rules between writing them and the submission, both before any run or result: the share's interval draws the copies again as well as the people, and gate P allows 2% of a loss where that is more than .005.

**In short.** Both. The smaller moves give about two thirds of the 1 mm lead, the 1 mm scans (with the extra layer they need) the rest. The two thirds are a best guess; that smaller moves help is sure.
What the 1 mm scans add sits in the deep structures. New networks get moves of up to 3 mm: `--jitter 1.5` at 2 mm, `--jitter 3` at 1 mm.

## Results (read 24 Dec 01:41)

All gates pass. Each job's repeat of R's first 500 steps gives R's losses in every printed digit, and S scored exactly as R before training, so only the moves differ. Run:ai moved the runs of seeds 1 and 2 at about 01:15; both went on
from their saves at step 18,000. It moved the scoring job twice; the second and the third pod print the same numbers. `recount333.py` worked out 52 numbers again from the per-measure values and against the reports of stages 330 and 290: all equal.

| held-out M | where training stops: all (192) | own parts (37) | at step 20,000: all | own parts |
|---|---|---|---|---|
| R, 2 mm, moves up to 6 mm | .285 | .233 | .278 | .231 |
| **S, 2 mm, moves up to 3 mm** | .293 | .247 | .300 | .257 |
| R1, 1 mm, moves up to 3 mm | .304 | .258 | .308 | .266 |
| S − R, the moves alone | +.009 [−.001, +.019] | +.013 [+.004, +.023] | +.022 [+.016, +.030] | +.026 [+.015, +.040] |
| R1 − S, the 1 mm scans | +.011 [+.005, +.015] | +.011 [+.005, +.019] | +.008 [+.003, +.012] | +.009 [+.001, +.016] |

**Rule 1: both, about half each; a best guess.** The moves give .65 [.24, 1.09] of the lead (S − R +.018 [+.005, +.030] of R1 − R +.027 [+.017, +.036]), a hair under the line at two thirds. Copies: .71, .94, .38.

- Sure: smaller moves help.
- Not sure: that the 1 mm scans add anything over all measures. With people alone drawn again all four differences lie above zero; with copies drawn again as well the interval reaches just past "the moves give everything".
- Most of the doubt comes from where training stops (.51 [−.50, 1.23]); at step 20,000 the moves give .75 [.57, 1.05].

**Rule 2: S reads more than R. New 2 mm whole-brain networks get `--jitter 1.5`.** Where training stops they memorise more: median drop .288 against R's .180, about as much as R1 (.294). So stage 314's guess was right: the 1 mm network's larger
drop comes with its smaller moves. At step 20,000 S and R are equal (.307, .305).

### Described (no rule; the patterns were seen after the fact)

**The two changes help different parts of the brain** (all measures, mean of both readings):

| kind of measure | S − R, the moves | R1 − S, the 1 mm scans |
|---|---|---|
| cortical thickness (33) | +.015 | +.005 |
| cortical area (60) | +.014 | +.007 |
| cortical volume (55) | +.022 | +.008 |
| ventricles (6) | +.018 | +.015 |
| medial temporal (11) | +.005 | +.019 |
| deep grey (7) | +.015 | +.032 |

- The 1 mm scans help deep grey, medial temporal measures and ventricles in all three copies at both readings, the cortex in two copies of three (seed 1: −.004 to −.012).
- From S to R1, mean of left and right: hippocampus .462 → .504, amygdala .431 → .460, caudate .189 → .224, putamen .267 → .309, thalamus .422 → .447. All ten rise at both readings (medians of the three copies).
- At step 20,000 the moves help every kind of measure in every copy. Where training stops the gain is uneven: medial temporal measures gain in one copy of three, and seed 2, which stopped at step 6,000, loses thickness and deep grey.
- In stage 330's regions the moves helped the deep structures and the closer look the cortex: another second step (cells of 16 mm instead of 32), so the two patterns need not agree.

**With small moves, train to the end.** The held-out loss of S is flat from step 6,000 on (.037 to .049), so its lowest point is chance (steps 14,000, 12,000, 6,000). The codes still improve: all six networks with small moves (S and R1)
read more at step 20,000 than where training stops, in both tables (+.003 to +.020). R reads less over all measures (−.002 to −.009). S at step 20,000 (.300, .257) reads about what R1 reads where it stops.

**The matching says the same.** Held-out loss at step 20,000: R .056, S .040, R1 .031; the moves give .65 of that lead too. Agreement between copies is alike (.969, .975, .973).

### What follows

- **Moves of up to 3 mm for new ADNI networks:** `--jitter 1.5` at 2 mm, `--jitter 3` at 1 mm. This replaces the line in stage 314's notes "a new 1 mm run should use `--jitter 6`": that would make 1 mm and 2 mm equal, but at the size that reads less (shown at 2 mm only).
- Comparisons of a 1 mm with a 2 mm whole-brain code before this stage (276, 290, 314) mix the two causes. The pairs of stages 305, 313, 315, 319 and 328 had equal moves and stand.
- The best ADNI code of 512 numbers is still stage 330's 1 mm one by region (.342, own parts .302).
- **Not told apart:** the finer scans and the fifth layer. In stage 330's regions 1 mm scans blurred to 2 mm read as much, so the layer may be what helps.
- Whether still smaller moves read more was not known here. No moves and no turns at all did much worse with an older network (stage 187: .213 → .128). **Tested 24 Dec in stage 334:** they do not. Up to 1.5 mm shows no clear difference, none reads worse.
- **For other runs:** with the scans in the GPU's memory (`whole333.py`) 20,000 steps take 42 minutes on a V100, not about five hours.

**Against the expectation:** as expected ("both" had 45%; S − R about +.01 where training stops; memorisation between R and R1).

## What we know

- On the whole brain the 1 mm network (R1, stages 276 and 290) reads more held-out anatomy than the 2 mm one (R): .304 against .285 over all measures, .258 against .233 on own parts, each
  where its training stops (stage 330's reader). At step 20,000 the lead is larger: .309 against .276 and .267 against .231 (stage 276's older reader).
- In training each scan is moved a little at random. `--jitter 3` counts voxels: up to 6 mm in R, but up to 3 mm in R1. So R1 had smaller moves as well as finer scans (stage 314 noted it).
- With regional networks at 2 mm, smaller moves alone gave +.006 over all measures and +.012 on own parts (stage 330's shift check, one copy).

## The question

How much of R1's lead over R comes from its smaller moves, and how much from its 1 mm scans?

## One new arm

**S:** R's recipe and scans (stage 267's arm R: E's network on the whole 2 mm scan, 512 units, look-alike batches, 20,000 steps, a checkpoint every 2,000) with `--jitter 1.5` instead of 3: moves of up to 3 mm, as in R1.
Turns stay at 3 degrees. The box and its middle are the same in all three arms, so S moves exactly as R1 does. Seeds 42, 1 and 2, as in R and R1.

| arm | scans | moves | copies |
|---|---|---|---|
| R | 2 mm | up to 6 mm | 3 (stages 267, 272) |
| **S** | 2 mm | up to 3 mm | 3, new |
| R1 | 1 mm, one more layer | up to 3 mm | 3 (stages 276, 290) |

S − R is the moves alone. R1 − S is the 1 mm scans, with the extra layer they need.

## The measure

Stage 330's M with its reader: 253 FreeSurfer measures of 982 people read from each scan's code, the mean held-out R² over the measures the image reads (192 over all, 37 own parts), 272 people no network trained on.
Every network is read twice: **where its training stops** (stage 267's rule: the checkpoint with the lowest held-out loss, the earlier on a tie) and **at step 20,000**, where all have trained equally long.

## Rule 1, the answer: one number

**The share of the lead that the moves give = (S − R) / (R1 − R),** each difference averaged over both tables and both readings (four numbers). Its 95% interval comes from 1,000 resamples of people and of copies
(three seeds drawn again, the same three in every arm). With people alone it would hold the truth in 91 of 100 simulated cases, with both in 95.

| share | the answer | sure if its interval |
|---|---|---|
| two thirds or more | **mostly the smaller moves** | lies above one third |
| between | **both, about half each** | lies between 0 and 1 |
| one third or less | **mostly the 1 mm scans** | lies below two thirds |

If it is not sure, the answer is called a best guess.

**Why not stage 330's two words.** Its shift check compared each step with a line of .01, and its verdict hung on .00002. Here the whole lead is known, so the only question is how it splits.

**Can three copies tell?** Simulated with the real sizes of the noise (people; copies paired by seed), before these rules. If the moves give everything or nothing, the right row comes out in 99 of 100 cases; if they give
half, in 73. With the reading at the stop alone it would be 94 and 57. That is why both readings are used.

## Rule 2, what to use from now on

S against R where training stops, with stage 330's words over both tables, and memorisation (stage 188's drop, margin .08):

- **S reads more:** new 2 mm whole-brain networks get `--jitter 1.5`. If S also memorises more (its median drop .08 or more above R's), that is said beside it.
- **S reads less:** keep 3. **Anything else:** no reason to change.

## Gates (if R, P or T fails, nothing is read)

- **R:** R's and R1's M where training stops come out as in stage 330 (.284570 / .233423 and .303997 / .257706) within .002; 192 and 37 measures.
- **P, the same training but for the moves.** The new runs use a later copy of the trainer (stage 301's, which can go on after a stop) and keep the scans in the GPU's memory (stage 305's loader). So each job first repeats the
  first 500 steps of R's own run of that seed, with R's moves. Its ten printed losses must be within .005 or 2% (whichever is more) of the ones in R's log of 19 December;
  moves of half the size change them far more (stage 330: 2.62 against .69 at step 500). And S's own network must score as R's did before training (held-out loss within .002).
- **T:** all three runs have their 11 evaluations; each run's report names moves of 1.5 voxels, 3 degrees and the 2 mm bank; the exports hold R's people in R's order at the step named.
- If two or three of the new runs have their lowest held-out loss at step 20,000, S is called unfinished and its reading a lower bound.

## Plain explanations, named before the results

1. **Copies differ.** R's three copies span .014 over all measures, R1's .019. Copies of one seed share their start, and paired by seed they differ less (by .002 to .006). Hence the pairs, and the seeds' own differences beside the answer.
2. **When training stops.** R stopped at steps 8,000, 16,000 and 8,000, R1 at 16,000, 10,000 and 12,000. Where S stops is part of its reading at the stop, not of the one at step 20,000.
3. **The extra layer.** R1 has a fifth convolution, because a 1 mm scan is twice as wide in voxels. What R1 has over S is both together.
4. **A moved scan is a little blurred,** more on a 2 mm grid than on a 1 mm one. R and S are blurred alike; it counts as part of the 1 mm scans here.
5. **The same 272 people** have judged many stages.

## Described, no rule

The seeds' own differences and shares; the share at each reading and in each table; kinds of measure (thickness, area, volume; other volumes) and stage 305's three groups; stopping points, held-out matching loss and effective rank;
memorisation and seed agreement of the three arms at both readings (stage 314 suspected that R1 memorises more, .294 against .180, because of its smaller moves).

## Expectation (before any result, low confidence)

"Both, about half each" 45%, "mostly the smaller moves" 30%, "mostly the 1 mm scans" 25%. S reads more than R by about .01. S memorises more than R, less than R1.

## Cost

Three V100 jobs, one run each: about an hour or two each, not five to six, because the scans stay on the GPU. Then one CPU job of about 15 minutes.
