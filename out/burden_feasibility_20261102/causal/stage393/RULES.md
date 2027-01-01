# Stage 393, left-right pilot: rules (28 Dec 2026)

**Approved** by Natalia at 10:30:37 GMT on 28 Dec 2026, by choosing "Run the pilot" on this card: "Six networks on the two memory areas, three for each way of matching, and one CPU job to read them. Rules first, group results only. Result tonight or tomorrow, depending on the queue." (about 6 GPU hours). Nothing beyond that is approved. The time of freezing and the checksum are in `frozen_at.txt` and `rules.sha256`; nothing was trained before.

**Question.** Does matching T1 of one side of the brain with FLAIR of the OTHER side teach a region network something about the memory areas that today's region codes and one more ordinary run do not hold?

**Why it might.** On made-up pictures with sides as alike as ADNI's, left-right matching read the faint sizes at .52 (own part, R2), today's matching at .08, an ordinary autoencoder at .41 and an autoencoder that must draw the other side at .12 (one run each). On ADNI today's matching and the autoencoder tie, so those pictures exaggerate. Expected chance of a pass, said to Natalia before any run: 1 in 4.

## What is trained
- Stage 330's F16 network and recipe on the 1 mm scans: window of 96, moves up to 3 mm and 3 degrees, temperature .1, 32 numbers, batches of 32, look-alikes from the networks' own two codes, refreshed every 500 steps, 20,000 steps. 1,121 training people, 275 validation people.
- One region, g09 (left; it holds 64% of the left hippocampus, 95% of the amygdala, 99% of the entorhinal cortex). The right side is the scan flipped about the midline (voxel j to 190 - j, no resampling) and cut with the same mask. One network per scan type reads both sides.
- Two arms, seeds 42, 1 and 2, same start weights:
  - **usual:** T1 of a side with FLAIR of the same side.
  - **left-right:** T1 of a side with FLAIR of the person's other side.
- In both arms a batch holds one side and nobody twice, so neither the side nor a person's other side is ever a wrong answer. Look-alikes are searched within a side.
- **How it is drawn:** a batch's side is its anchor's, and anchors run through all 2 x 1,121 person-sides in random order: half left, half right.

## What decides
- **Step:** the LAST, 20,000, in both arms. (On longer made-up runs the matching loss of new people was lowest at step 2,000 while the faint sizes went on improving to the end.) Checkpoints every 5,000 steps.
- **Codes:** one scan at a time, as stage 368. Today's F16 code (512 numbers, stage 330's own steps) + the arm's 64 (32 of the left side, 32 of the right), seed with seed.
- **Main measure:** mean own-part R2 of stage 368's 12 medial temporal measures on the 272 people, mean of T1 and FLAIR and of three seeds; stage 330's reader; 1,000 paired resamples of people.
- **PASS** if both hold:
  1. [today + left-right] minus [today + usual] is at least .015 with its 95% interval above 0;
  2. [today + left-right] minus [today alone] is above 0. (Added by Claude before freezing, after 64 weak numbers lowered a reading by .01 to .02 on made-up data: without it, a usual arm that does harm could make the left-right arm pass.)
- Otherwise stop. No second try without a new yes from Natalia.
- A pass allows only: "adding left-right codes of one region read the memory areas better than adding one more ordinary run, on these 272 people".

## Described only
1. The same with the step of the lowest held-out loss; each arm's code alone; the hippocampus own part and whole; the 16 memory measures (the 12, and entorhinal and parahippocampal area); the 37 own parts.
2. Bias left for the 16 measures, stage 371's method, one scan, usual and gentler adjustment.
3. Left minus right of the 8 pairs, where left-right should LOSE.
4. Memorising: how often a person's partner is found among all training people and among all validation people, for every pair of the four codes.
5. **Left and right check each other.** Stage 304's studies for the 16 measures. The outcome is read from the left codes (a) and from the right codes (b), ridge, five folds over all people. With t the treatment and o the outcome, centred:
   effect = [cov(t,o) - (cov(t,a)cov(b,o) + cov(o,a)cov(b,t)) / (2 cov(a,b))] / [var(t) - cov(t,a)cov(b,t) / cov(a,b)].
   Used where a and b correlate at least .15 in the people scored on and the lower part is above 0; elsewhere the plain adjusting for a and b together. Compared by bias, spread and error (root of bias squared plus spread squared), for both arms and for today's F16 (left g09 g03 g07 g04 g12 g15; right g10 g05 g00 g06 g14 g11; the midline g01 g02 g08 g13 left out).

## Checks; if one fails nothing is trained, or nothing is read
- At the start of each GPU job: the right side's boxes are cut; left and right volumes agree within 5% in every split and scan type; no box is empty; both arms start from the same weights and take 5 steps with a finite, changing loss. If this fails, the job stops itself.
- At the start of every run: the left boxes are stage 330's and agree with the 2 mm scans (its gate M); the right boxes are the flipped scans (16 people). A guard stops a run whose batch mixes sides or holds a person twice.
- Before reading: stage 330's three saved codes read their saved numbers within .002; every code names its arm, seed and step; the people are the same, in the same order. The two numbers that decide are counted again by a second program (`recount393.py`) from each code's kept read; if it disagrees, no result is given.

## Known limits
- The 173 validation people among the 272 choose nothing here: the step is fixed. They only appear in the described lowest-loss step.
- Each network sees twice as many scans in the same 20,000 steps, so each scan half as often as in stage 330. The usual arm is the fair control; today's F16 is not.
- The usual arm partly repeats what today's g09 code holds, and 64 more numbers can lower a reading a little (it did on made-up data, by .01 to .02). That is why condition 2 is there.
- The right side is cut with g09's mirrored mask, not with g10: the two overlap at Dice .83.
- With three seeds and 272 people the interval of the main measure should be about +-.008 (stage 368, one copy each), so .015 can be seen. For the hippocampus alone (+-.020) it cannot.

## Cost
Two V100 jobs (four networks; two networks) and one CPU job. The GPU jobs end themselves at 270 and 150 GPU minutes, counted over all their starts: 7 hours at most in all. After a technical failure a job may be fixed and sent again within that limit; beyond it, stop and ask. Only group-level numbers leave the cluster; scans, codes and exports stay there.
