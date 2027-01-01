# Stage 343: several tiny spots planted in real 1 mm scans, step 1: can the scans show them?

Claimed 26 Dec 2026 10:20 GMT. Rules written then, before any of this stage's code, jobs or results. The cluster job waits for the user's yes; steps 2 and 3 train networks and each needs its own. Full rules: https://claude.ai/artifact/BhcFZtPuGvJTVRqrvk2qLj

**Why.** Stage 340's single spot, as strong as a typical small lesion, read .77 in FLAIR but only .30 in T1 (bar .50), twice, so it stopped. The user was confused that work had stopped. This is a new factor, not a
third try of the old one. Every report says that the single-spot version stopped first.

## Rules

- **The factor:** several spots, each stage 340's 3 mm ball and never stronger than a typical real small lesion (T1 -.22, FLAIR +.89, stage 340's measurement in training people). All spots of a person share one amount p, 0 to 1, in both
  scans: the normal distribution's share below 0.6 x brain volume + 0.8 x random noise (both standardized). Only the noise, its **own part**, counts. New draw, seed 343. Real people have 5 small lesions at the median, a quarter 10 or more.
- **Places:** centres at least 9.5 mm inside a region, every voxel within 2.5 mm white matter in at least 95% of training people (then 90%, 85%), and the 9 mm cubes around any two spots share no voxel. The region with room for
  the most spots is used (300 random fillings each); it must hold 8. The first 1, 2, 4, 6 or 8 places in the order drawn are used, so the sets are nested.
- **Reader:** ridge on raw voxels of the 9 mm cubes, brain volume given as a free term. Three views of them, mixed: the average cube (the same weights at every spot), each cube with its own weights, and the whole region at a tenth of the
  weight. Mix and strength by 5-fold cross-validation in the 1,121 training people; scored as R2 of the own part on the 431 others, 1,000 resamples.
- **Pick** the smallest number of spots that reads at least **.60** in both sharp scans. **Stop** if 8 do not. The bar was .50; it is higher because a network without labels must then reach .40.
- **Blurred against sharp**, at the picked number: stage 340's words (.10 more with the interval above 0: blurring removes it; interval inside +-.10: still there; else cannot tell).
- **Gates:** cuts equal the bank's scans; every voxel outside the spots unchanged; nothing planted reads at most .05 (all 8 cubes looked at). If one fails nothing is read.
- **Second program:** `recount343.py`, written apart: from the bank's scans, its own planting and blurring, plain ridge on the average cube. Shown beside.

## Expected, worked out from stage 340's single spot before any run

If the noise at different places is independent and every place is as good as the first one (ceiling .912; signal to noise grows with the number of spots):

| Spots | T1 sharp | T1 blurred | FLAIR sharp | FLAIR blurred |
|---|---|---|---|---|
| 1 (measured) | .30 | .14 | .77 | .61 |
| 2 | .46 | .24 | .83 | .73 |
| 4 | .61 | .38 | .87 | .81 |
| 6 | .68 | .48 | .88 | .84 |
| 8 | .73 | .54 | .89 | .86 |

So 4 spots should be picked, 6 if the reader cannot use the extra spots fully. Medium confidence.

## Trial (26 Dec, 10:20 to 10:23 GMT, `trial.log`)

On stage 340's 160 made-up people: the mixed ridge equals one written out feature by feature; eight places found in one region; reads rise with the number of spots; both safety checks in the code hold; `recount343.py` gives every read
with spots within .04. The job (`job_s343.sh`, `submit_s343.sh`) is ready and waits for the user's yes.

## Approval and result (added 26 December 2026)

- Approved by Natalia on 26 December, 10:29 GMT (card "Yes, all three"): this visibility check only, one CPU job (burden-s343), nothing trained. Run:ai lists the finished job
  as "Failed" although its pod "Succeeded"; that is harmless.
- All gates pass: with nothing planted the reader gets at most -.005 (gate .05), the second program is within .015, the ceiling is .92.
- **4 SPOTS ARE PICKED**, the first number that reads .60 or more in both sharp scans. Region g02.

| spots | T1 sharp | T1 blurred | FLAIR sharp | FLAIR blurred |
|---|---|---|---|---|
| 1 | .21 | .07 | .68 | .52 |
| 2 | .49 | .18 | .82 | .77 |
| 4 | .61 [.53, .67] | .36 [.20, .47] | .86 | .79 |
| 6 | .65 | .46 | .88 | .83 |
| 8 | .72 | .56 | .89 | .85 |

- Sharp minus blurred at 4 spots: T1 +.247 [.167, .358], BLURRING REMOVES IT; FLAIR +.069 [.045, .095], THE INFORMATION IS STILL THERE.
- This is about the scans (a reader with labels that is told the places), not about any model.
- **Limit of step 2, written down before it runs:** in blurred T1 even the labelled reader gets .36, under step 2's "kept" bar of .40. So a model on blurred scans can hardly keep
  the factor by that rule, and the verdict "1 mm detail helps the model keep it" would partly follow from the scans themselves. Step 2 can still show whether a model without labels
  keeps the factor at 1 mm, and what happens in FLAIR. Its report also gives each score as a share of the labelled reader's, described only.
- Step 2 (20 runs of region g02, about 17 GPU hours) needs a separate yes; the card was posted on 26 December. Rules: claude.ai/artifact/BhcFZtPuGvJTVRqrvk2qLj
