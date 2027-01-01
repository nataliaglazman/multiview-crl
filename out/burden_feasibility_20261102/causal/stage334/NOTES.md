# Stage 334: are still smaller random shifts better, and do they cost memorisation?

Claimed 24 Dec 2026 08:34, rules written 24 Dec 2026 08:36, before any of this stage's code, runs or results (desktop session 71325f58, the session of stages 330 and 333).
Wording made more exact by 08:47 (rule 2's description, gate R, explanation 2), before the submission; no rule changed.
The user, 24 Dec, to "Do you want me to run that test on Run:ai, with 6 GPU jobs of about 45 minutes each and then 1 CPU scoring job?": "Test it". And, while it was being set up: "does this hurt memorisation though?".

**Status: finished 24 Dec 2026 09:53.** Submitted 08:55 (`burden-s334-h-s42`, `-z-s42`, `-h-s1`, `-z-s1`, `-h-s2`, `-z-s2`, GPU), trained by 09:40, scored by 09:52 (`burden-s334-score`, CPU). Report `score.json`, readings `rules.txt`.
No rule changed after the submission.

**In short.** No. Shifts of up to 1.5 mm read no better than shifts of up to 3 mm, and no shifts read worse. Keep 3 mm (`--jitter 1.5` at 2 mm). Memorisation is about the same by the rule, but it creeps up as the shifts shrink.

## Results (read 24 Dec 09:53)

All gates pass. Each job's repeat of S's first 500 steps gives S's losses in every printed digit, and every new run scored exactly as S before training, so only the shifts differ. No job was moved.
`recount334.py` worked out 170 numbers again from the per-measure values and stage 333's report: all equal.

| arm | shifts | at step 20,000: all (192) | own parts (37) | mean of both | median drop | where training stops: mean of both | median drop |
|---|---|---|---|---|---|---|---|
| R | up to 6 mm | .278 | .231 | .255 | .305 | .259 | .180 |
| **S** | up to 3 mm | .300 | .257 | **.279** | .307 | **.270** | .288 |
| H | up to 1.5 mm | .291 | .255 | .273 | .333 | .258 | .328 |
| Z | none | .271 | .246 | .258 | .377 | .250 | .341 |
| R1, 1 mm scans | up to 3 mm | .308 | .266 | .287 | .345 | .281 | .294 |

| difference, mean of both tables | at step 20,000 | copies | where training stops | copies |
|---|---|---|---|---|
| H − S | −.006 [−.020, +.005] | −.014, +.001, −.003 | −.012 [−.020, −.000] | −.012, −.016, −.004 |
| Z − S | −.020 [−.031, −.011] | −.020, −.019, −.023 | −.020 [−.031, −.008] | −.024, −.025, −.013 |
| Z − H | −.015 [−.025, −.002] | −.006, −.020, −.020 | −.009 [−.018, −.004] | −.012, −.009, −.009 |

**Rule 1.** H, shifts of up to 1.5 mm: **no clear difference**; a gain of more than .005 is unlikely, and where training stops it reads worse. Z, no shifts: **worse**, in every copy at both readings.

**Rule 2.** Both memorise **about the same** as S by the rule. But the drop grows as the shifts shrink, and Z's (+.070 at step 20,000) stays only .010 under the margin; it lies above the same-seed copy of S in all three copies at both readings.
Neither arm "hurts" by the rule. Still, there is nothing to win: neither reads better.

**Rule 3.** Keep 3 mm, `--jitter 1.5` at 2 mm.

### Described (no rule)

- **The four sizes form a hump with its top near 3 mm.** A parabola through them peaks at 2.8, 2.8 and 3.0 mm in the three copies at step 20,000 (3.3 to 5.1 where training stops, where the reading is noisier). No shifts read about as much as shifts of up to 6 mm.
- **The loss is spread over the brain.** Z − S at step 20,000: cortical thickness −.017, area −.030, volume −.032, other volumes −.034, medial temporal −.027, deep grey −.019, ventricles −.014. Explanation 3 (the turns protect the cortex, so the deep
  structures should show most) does not hold.
- **No sign of the shortcut either** (explanation 2): without shifts the held-out matching loss does not fall. At step 20,000: R .056, S .040, H .041, Z .056, R1 .031.
- **More fitted to the training people.** The part of the code that only one copy holds agrees between T1 and FLAIR, in training people, .501 (S), .539 (H), .612 (Z); in new people .188, .212, .229. So the drop grows because the training people fit
  better, not because new people fit worse.
- **No learning by heart as in stage 187.** All six new networks match the two scans of every new person (275 of 275), as S does. Stage 187's network, without shifts and turns, managed 11 to 17%; it was also smaller (64 units) and of the older kind, so
  the turns alone may not be what helps.
- The code spreads over more directions as the shifts shrink (effective rank 47, 53, 60) without holding more anatomy. Copies agree a little less without shifts (.971, .968, .953).
- **With shifts of 3 mm or less, the end of training reads better than the lowest held-out loss:** in all 12 networks (S, H, Z and R1) and in both tables; +.004 to +.023 for the mean of both. S's and R1's six were known from stage 333; H's and Z's six are new. Not so with 6 mm (−.007, +.002, −.008).

### What follows

- Shifts stay at up to 3 mm for new ADNI networks: `--jitter 1.5` at 2 mm, `--jitter 3` at 1 mm.
- Read such networks at the end of training (step 20,000) as well as where they stop.
- **Not read yet:** stage 330's best code (1 mm, 16 regions, shifts of up to 3 mm; .342) at the end of training. It was read only where each region stopped. Its codes at step 20,000 are on the cluster, for all 16 regions and three copies.
- **Not known:** other sizes between 1.5 and 6 mm; whether smaller turns would help; whether the hump sits at the same place at 1 mm or by region.

**Against the expectation:** H as expected (no clear difference had 60%, about +.005 was the guess). Z worse had 35%. Memorisation as expected for H; Z had 45% to memorise more, and came close.

## What we know

- In training each scan is shifted and turned a little at random, T1 and FLAIR separately, so that the two cannot be matched point by point. Halving the shifts of the 2 mm whole-brain network, from 6 to 3 mm, made
  its code read more (stage 333): +.024 [+.015, +.034] at step 20,000 (mean of both tables), +.011 [−.007, +.028] where training stops.
- It also memorised its training people more where training stops (median drop .288 against .180), but not at step 20,000 (.307 against .305).
- No shifts and no turns at all did much worse with an older network (stage 187: .213 → .128). It learned its training people by heart: it matched the two scans of all of them, but of only 11 to 17% of new people. Each training
  person is seen about 570 times in 20,000 steps, and the moves are what makes the scans look new each time.

## The question

Is there more to gain below 3 mm, and what does it cost in memorisation?

## Two new arms

Both are stage 333's arm S (the whole 2 mm scan, 512 units, look-alike batches, 20,000 steps, a checkpoint every 2,000) with smaller shifts. Seeds 42, 1 and 2, as in S. Turns stay at up to 3 degrees in every arm, so "no shifts" is not
"no movement": the turns alone move the cortex by almost 3 mm.

| arm | shifts | `--jitter` | mean move, deep structures (20 mm from the middle) | mean move, cortex (70 mm) | copies |
|---|---|---|---|---|---|
| R | up to 6 mm | 3 | 5.8 mm | 6.3 mm | 3 (stage 333's report) |
| S | up to 3 mm | 1.5 | 3.0 mm | 3.9 mm | 3 (stage 333) |
| **H** | up to 1.5 mm | 0.75 | 1.6 mm | 3.1 mm | 3, new |
| **Z** | none | 0 | 0.8 mm | 2.8 mm | 3, new |

## The measure

Stage 333's M with its reader: 253 FreeSurfer measures of 982 people read from each scan's code, the mean held-out R² over the measures the image reads, 272 people no network trained on; the mean of its two tables (192 measures over all, 37 own parts).

**The main reading is at step 20,000,** not where training stops. With small shifts the held-out loss is flat, so the stopping point is chance, and the reading there is twice as noisy (error .009 against .0046 in stage 333).
All arms have then trained equally long. The reading where training stops is given beside it.

## Rule 1, for H and for Z: does it read more than S?

The difference to S at step 20,000, with a 95% interval from 1,000 resamples of people and of copies (three seeds drawn again, the same three in every arm).

| the interval | the answer |
|---|---|
| lies above zero | **better** |
| lies below zero | **worse** |
| holds zero | **no clear difference**, and the interval says how large one could still be |

If the interval where training stops lies wholly on the other side of zero, the two readings disagree, and the answer says so.

**Can three copies tell?** Simulated with stage 333's noise, before these rules: a true gain of .015 is called better in 88 of 100 cases, .010 in 54, .005 in 19; no gain at all is called better in 3. The last halving gave .024.
So another gain of that size would be seen, one of .005 most likely not.

## Rule 2: does it memorise more than S?

Stage 188's drop. It takes the part of a copy's code that the other two copies do not hold and sees how well its T1 and FLAIR values agree: in training people minus in new people. Median of three copies, given at both readings.

- **Memorises more:** the median drop is .08 or more above S's (stage 188's margin). **Less:** .08 or more below. Otherwise **about the same.**
- **Does that hurt?** M is read on people no network has seen, so harm shows up in rule 1. "Hurts" is said only if an arm memorises more and reads worse.

## Rule 3: what to use from now on

- The better arm's shifts; if both are better, the one that reads more, and the larger shifts if they are within .005.
- If neither is better, keep 3 mm (`--jitter 1.5`).
- If the arm to use memorises more, that is said beside it.

## Gates (if R, P or T fails, nothing is read)

- **R:** R's, S's and R1's M and median drops come out as in stage 333's report within .002 at both readings; 192 and 37 measures. S's three codes at step 20,000 are read again; the other old reads are stage 333's own.
- **P, the same training but for the shifts.** Each job first repeats the first 500 steps of S's own run of that seed. Its ten printed losses must be within .005 or 2% (whichever is more) of those in S's log, and the new run must
  score as S did before training (held-out loss within .002). The new run's own first ten losses must differ from S's by more than that at one step at least, or the shifts did not change.
- **T:** all six runs have their 11 evaluations; each run's report names its own shifts, turns of 3 degrees and the 2 mm bank; the exports hold S's people in S's order at the step named.

## Plain explanations, named before the results

1. **Copies differ.** S's three copies span .0075 at step 20,000 (mean of both tables). A gain under .01 can stay unseen.
2. **A shortcut.** Each scan was lined up with the template on its own, so T1 and FLAIR of one person lie a median 1.4 mm apart (stage 224), in every arm. What the two still share in position or tilt, a network without
   shifts can use to match them. Then the held-out matching loss falls without the code holding more anatomy.
3. **Turns limit it at the cortex.** From S to Z the cortex's mean move falls from 3.9 to 2.8 mm only, that of the deep structures from 3.0 to 0.8. So a gain, or a loss, should show most in the deep structures.
4. **The same 272 people** have judged many stages.

## Described, no rule

All four sizes of shift side by side at both readings; kinds of measure and stage 305's three groups; H and Z against R1 (the 1 mm network of stage 276, shifts of up to 3 mm); held-out matching loss, stopping points and effective rank; agreement between copies.

## Expectation (before any result, low confidence)

- H: no clear difference 60%, better 32%, worse 8%; the difference about +.005.
- Z: no clear difference 40%, worse 35%, better 25%; about 0.
- Memorisation at step 20,000: H about the same as S (85%); Z more (45%, because of stage 187).

## Cost

Six V100 jobs, one run each, about 45 minutes each, then one CPU job of about 25 minutes.
