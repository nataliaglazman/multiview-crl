# Stage 480: do the repaired codes hold more of what one region shows by itself in both scans?

Written 30 Dec 2026, before any repaired code was read for this question. The time and checksum are in `written_at.txt`. Natalia, 30 Dec 2026, 18:01 GMT: "Write the rules". **Only the rules are approved. No job is sent before Natalia says yes.** No training; saved codes; one processor job.

## Why

The draft has two tests, without labels or measures, that the usual code lacks things both scans show (Section 4). After the repair only the first was done again: "With LD, the test of Section 4 no longer detects missing detail" (Section 6.1). But that test predicts the very local detail that LD is trained to say, so it had to come out well. **The second test is independent of the task.** It compares a whole-brain code with networks trained on one region each: of what a region shows by itself and the other scan confirms, how much does the whole-brain code reach?

## Known before (all of it)

- **Share** = that part, whole-brain code against a second run of the region networks (stage 388, version 2, program `check2.py`). Usual code at 1 mm: .169, .187, .181. Tuned autoencoder at 2 mm: .096, .099, .104. The second region run itself predicts .229, .229, .224 of the regions' own parts.
- A related look without a check that it can find anything (300 directions of the whole brain, stage 418's part N): where the scans half agree, the usual code reads .28, LD .42, RC .27, sixteen region networks .21. Its notes say that a fair test needs directions made region by region. This is that test.
- **No repaired code has been put through this measure, nor the usual 2 mm code.**

Stage 388's rule said "there is no third version". This is not one: its answer about the usual code stands, and its program is used unchanged. The question here is another one.

## Stage 388's words cannot be used for repaired codes. Checked on made-up data before writing this

In repaired codes a person's T1 and FLAIR numbers match less (.63 to .66 against .82 for the usual code, at 2 mm, stage 474), because they also hold things that only one scan shows. Does that lower the share by itself? `calibrate480.py`, 24 made-up worlds like stage 388's (`worlds.jsonl`); codes that hold all, half or a quarter of the factors, with and without things only one scan shows:

| made-up code | T1 and FLAIR numbers match | share: lowest, mean, highest | stage 388's words call it lacking | the stricter line below does |
|---|---|---|---|---|
| holds all | .81 | .64, 1.04, 1.55 | 0 of 24 | 0 of 24 |
| holds all + things only one scan shows | .63 | .48, .96, 1.45 | **1 of 24** | 0 of 24 |
| holds half | .81 | .29, .51, .85 | 11 of 24 | 1 of 24 |
| holds half + things only one scan shows | .63 | .27, .48, .79 | 16 of 24 | 4 of 24 |
| holds a quarter | .81 | .18, .27, .42 | 24 of 24 | 21 of 24 |
| holds a quarter + things only one scan shows | .63 | .17, .26, .41 | 24 of 24 | 21 of 24 |

- **Stage 388's words can be wrong here:** they called one complete code lacking that also held things only one scan shows. They are not used. The stricter line never did that in 24 worlds (error rates up to about 12% can't be excluded; all three runs must agree).
- **A rise is safe:** things only one scan shows never raised the share (at most +.003). A code that regained a quarter of the factors rose in every world (by .06 to .42).
- **A fall is not:** things only one scan shows lowered the share by up to .04 in codes that hold a quarter, by up to .18 in complete ones.

So the main question is the rise, and the second question has a stricter line.

## Codes (all saved)

- **Regions:** sixteen region networks at 1 mm, 32 numbers each, three runs (stage 330), as in stage 388.
- **1 mm:** usual (stage 276), **RC** (stage 421, 256 small matches with the other scan). Three runs each, 512 numbers.
- **2 mm:** usual (stage 333), **LD** (stage 418). Three runs each, 512 numbers. LD was never trained at 1 mm, so it is compared with the usual code of its own resolution.
- Described: RC at 2 mm (415), LD after NP (stage 418's cleaned codes), autoencoder + LD, and the numbers LD asks for, without a network.
- People: 1,121 training people; scored on the 431 others. Pairs of runs 42-1, 1-2, 2-42.

## Questions, for RC at 1 mm and for LD at 2 mm

**1. Main: does the repair raise the share?** Share of the repaired code minus share of the usual code of the same resolution, same pair of runs, same 1,000 draws of people.
- **RAISES IT:** at least +.05 on average, interval above 0, all three pairs above 0. **LOWERS IT:** the mirror image (no proof that content was lost, see above). **NO RISE THAT COUNTS:** the interval's top is below .05. Else **CAN'T TELL**.
- .05 is almost three times the largest difference between two runs of the usual code (.018).

**2. Does the repaired code still lack much of it?**
- **STILL LACKS MUCH:** in all three pairs the share is at most .35, its interval ends below .40, and the code predicts less than the scrambled second region run (stage 388's control for a form that is only harder to read). **NO SIGN OF IT:** at least .75 in the middle pair. Else **IN BETWEEN**: the test cannot say how much is missing.
- NO SIGN OF IT does not mean complete: a made-up code with half of the factors reached .85.

## Checks; if one fails nothing is read until it is explained

1. Stage 388's numbers for the usual 1 mm code and the tuned autoencoder come back within .001.
2. The second region run predicts at least .05 of the own parts in every pair; with people shuffled every code predicts below .01.
3. Every file has the checksum it was saved with, and the same people in the same order.
4. A second program, written without the first, agrees within .005 of a share and in every word.

## Plain explanations, named before the results

1. **A rise can also mean an easier form.** A repaired code may hold the same things in a way that a straight line reads better. The share against the scrambled second run is shown beside it.
2. The region networks see 1 mm scans, LD 2 mm scans. So LD's share is held down by its resolution; only its rise over the usual 2 mm code counts.
3. What both scans show in one region need not be anatomy: the scanner, or how a scan was lined up, shows in both too.
4. More training signal of any kind may raise the share. RC and LD both add some; this stage cannot tell the two apart.

## Expected (mine)

Question 1: RC RAISES IT 55%, LD RAISES IT 75%. Question 2: RC STILL LACKS MUCH 70%, LD 50%.

## What the paper will say

Now: "the whole-brain representation captures only about one sixth (0.17 to 0.19)" (Section 4).
- **LD raises it:** Section 6.1, after the sentence on the first test: "The second test, which does not involve the targets of LD, agrees: the share of region-specific shared variation rises from x to y." With STILL LACKS MUCH: "most of it remains missing".
- **LD does not raise it:** the paragraph's title "The missing information is recovered" becomes "Local detail is recovered", and: "The second test does not improve (x against y). LD recovers the detail that it predicts, not region-specific shared variation in general." Also in the Limitations.
- **RC raises it / does not:** the same sentence with its numbers at 1 mm. If not: "in line with Appendix G.7".
- **CAN'T TELL:** the numbers in the appendix, no claim.
- The first test after LD is told with this addition in every case: "(the test predicts the features that LD was trained on)".

## Cost and limits

One processor job, about an hour (stage 388's took 17 minutes for fewer codes). Codes stay on the cluster; only averages and intervals come back.
The regions are a grid of sixteen boxes; what is smaller than a box or spans several does not count as a region's own part. One ADNI split; the 431 people have judged many stages.
