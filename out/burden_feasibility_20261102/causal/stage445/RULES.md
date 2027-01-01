# Rules: is a code safe to adjust for when its two training scans showed different damage?

Written 29 Dec 2026, 18:37 GMT, before any code and before any result. Approved by Natalia at 18:32 GMT ("Test it, decide on 2 January": three training jobs and one scoring job on the cluster, rules first, at most 4 GPU hours). The lab PC session freezes a copy (sha256) before it writes code.

## Question
A scan taken after an exposure shows the damage the exposure did. Adjusting for its code then hides the exposure's effect. If a network was trained on pairs whose damage differs, does its code leave the damage out, so that a study keeps the effect, with no more confounding left? On real scans.

## Material
- Stage 364's scans at FOUR TIMES real lesions' contrast (at real contrast no network reads the spots from both scans, so there is nothing to hide). 2 mm, whole brain, 32 spots of 8 mm at the same white matter places in everybody. Each person has one amount from 0 to 1.
- S, same damage in both scans: stage 364's three saved contrastive networks (seeds 1, 2, 3). Nothing trained again.
- D, different damage: three new networks, same seeds and settings. One change only: a training person's FLAIR shows another amount than their T1, namely the amounts of the 1,121 training people in a shuffled order (one fixed shuffle for all three; one pair per person for the whole training, as in a group of people scanned twice). T1 scans unchanged. 20,000 steps.

## The study (the paper's ADNI test, Appendix A.6, with damage added)
- People: the 982 with all measures; only the 272 new people are scored.
- Study scans: everybody's T1 and FLAIR drawn again with ONE new amount per person, the same in both scans, drawn at random from 0 to 1 and unrelated to anything. d = that amount, standardised.
- Each of the 253 measures M (head size out, variance 1) is the confounder in turn, 100 studies each, the same draws for every code. Chance of exposure: .1 + .8/(1 + exp(-(M + 3 d))). That is the same data as an exposure that depends on M and then causes the damage.
- One outcome: M + d + standard normal noise. The code (T1 and FLAIR side by side) predicts exposure and outcome with the paper's reader and the gentler adjustment (the settings picked for the outcome are used for both, every penalty divided by ten; five folds over the 982). The estimate is the slope of what is left of the outcome on what is left of the exposure, in the 272.
- With the settings fixed, the adjustment is linear in the outcome. So the same adjustment is applied to its two parts, and the estimate splits exactly: the part from M + noise is only confounding (its true value is 0), the part from d is only the exposure's effect through the damage.
- left = |confounding part, averaged over the studies|, averaged over the measures as in the paper, divided by the same with nothing adjusted.
- kept = damage part, averaged over studies and measures, divided by what perfect adjustment for M gives: the mean over M of Cov(d, exposure | M) divided by the mean over M of Var(exposure | M), both computed from the formula for the chance.

## Verdict (means of three networks unless it says each)
- Room: S keeps at most 70%. If it keeps more, the test cannot decide.
- PASS: D keeps at least 80% on average and at least 70% in each network; D keeps at least 25 points more than S in each of the three pairs; and D leaves at most 5 points more confounding than S.
- FAIL: D keeps less than 60%, or less than 10 points more than S.
- Anything else: IN PART. Numbers go to Natalia as they are.
- One try. No other amount, contrast, length or seed afterwards.

## Described only, no rule
1. S cleaned without training: take out the 1, 4, 16 or 64 directions in which codes change most between two amounts (main directions of the differences, T1 and FLAIR separately, 500 training people drawn with two new amounts).
2. Stage 364's autoencoder at the same contrast, as it is and cleaned.
3. How well each code reads the amount, the 253 measures and the real lesion load.
4. The check without labels: for the straight-line reader of the amount, its R2 must stay below the squared gap between T1 with one amount and FLAIR with another in that direction, divided by that direction's variance (new people).
5. The usual adjustment; one scan alone; a weaker exposure (1 d instead of 3 d); the two halves of the 272.

## Checks before anything is read
- Between two amounts only voxels inside the spots change. The training T1 scans are stage 364's. T1 and FLAIR amounts of the training people correlate by less than .06.
- Settings of the new runs equal stage 364's saved ones except the data folder and output names (print only the names of settings that differ).
- The saved S networks give their saved codes again on stage 364's own scans (largest difference below .001).
- D reads brain volume with R2 of at least .90.
- The study program on made-up numbers: a code that is M gives left near 0 and kept near 1; a code that is M and d gives kept near 0; pure noise gives left near 1.
- A second, separately written program gives left and kept within .02.

## My guess, before anything is read
S keeps about 35%. D keeps about 85%. PASS 45%, IN PART 35%, FAIL 20%. The main risk: on ADNI, brightness that was changed separately in the two scans can still be read from the code (.61).

## What each answer means for the paper
- PASS: I recommend the switch; the new idea leads, today's draft becomes its second half.
- FAIL or no room: today's draft goes in as it is, and the idea is a line under future work.
- IN PART: Natalia decides with the numbers.
