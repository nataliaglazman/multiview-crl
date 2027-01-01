# Stage 340: a 3 mm spot planted in real 1 mm scans, step 1: can the scans show it?

Claimed and rules written 25 Dec 2026, before any code, job or result. Full rules (approved by the user, 25 Dec 14:46 GMT, "Yes, step 1 only"):
https://claude.ai/artifact/V7rX2n797orCjiU67CjmQj. Steps 2 and 3 train networks and are NOT approved.

**From the approved rules.** Spot 3 mm wide, same place in everyone, darker in T1 and brighter in FLAIR. Its strength follows 0.6 x brain volume + 0.8 x random noise (both
standardized), the same value in both scans. Only the random noise (its **own part**) counts. A reader trained with labels looks for it at five strengths.
- **Pick** the weakest strength that reads at least .50 in both sharp scans.
- **Stop** if none does, or if the spot would have to be brighter than real lesions in the same people.
- **Report** the blurred read too.

## Filled in before any result

- **Shape:** a ball 3 mm across, centred on a voxel, each voxel weighted by the share of it inside the ball.
- **Place:** centre at least 9.5 mm inside its region (so the whole spot is 8 mm inside), and every voxel within 2.5 mm of the centre is white matter in at least 95% of the training people (if no region
  has room: 90%, then 85%). A fixed draw (seed 340) picks the region among those with room, then the voxel. White matter: the brightest of three classes of each T1 scan (k-means).
- **Real small lesions:** in white matter (90% of people, 2 voxels in from its edge), FLAIR voxels more than 3 robust SDs above the scan's own white-matter median, in connected groups of 8 to 60
  voxels (a 3 mm ball has 14). Contrast: the group's mean against the scan's white-matter median, in FLAIR and at the same voxels in T1. One median per person, then the median over people.
  Training people only.
- **Strengths:** 20, 40, 60, 80 and 100% of that contrast. A person's spot is strength x contrast x p, p from 0 to 1: the normal distribution's share below the person's value. So the strongest spot anyone gets
  equals a typical real small lesion, and "brighter than real lesions" is the same as "none of the five is enough".
- **Brain volume:** the scan's own brain mask (`mask_ml_t1`), the only one every person has.
- **Reader:** stage 279's ridge on raw voxels, on two views at once: the region's voxels and a 9 mm cube around the spot (weights 0, .5, .9, .99, 1 on the cube). Weight and ridge strength by 5-fold
  cross-validation in the 1,121 training people. It knows where the spot is, so it is a ceiling, not a method. Scored as R2 of the own part on the 431 validation and test people, which no network
  trained on. Intervals: 1,000 resamples of them. The read from the region alone, without the cube, is shown beside.
- **Blurred against sharp:** "blurring removes it" if sharp reads at least .10 more with the interval above 0; "the information is still there" if the interval is inside +-.10; else "cannot tell".
- **Gates:** cut scans equal the bank's at the spot; every voxel outside the spot is unchanged; with nothing planted the own part reads at most .05. If one fails, nothing is read.
- Expectation: the reader finds the spot in both kinds of scan, a little better in the sharp ones (the approved rules' words; low confidence).

## Trial and the place (25 Dec)

- Trial on 160 made-up people (`trial.log`): place found, planted lesions recovered at .88 / .48 (true ball 1.0 / .6 at its centre), reads rise with strength, both safety checks inside the code hold.
- Place job (15:04 to 15:06 GMT, `out/place.json`): six regions have room at 95%; the draw gives **g00, voxel (127, 111, 99)**, white matter in 98% of training people.
- **A typical real small lesion:** FLAIR +.89 (middle half .77 to 1.06), T1 -.22 (.12 to .35), in SDs of the scan's brain voxels; 1,036 of 1,121 people have one, 5 each at the median.
  T1 is measured at the FLAIR lesion's voxels, and the two scans are not aligned (1.4 mm at the median), so the true T1 contrast is probably larger. The rule is kept as written.

## Result (reader job 25 Dec 15:16 to 15:25 GMT, read 23:52; `out/read.json`, `out/read.log`)

**STOP, by the rule: no strength up to a typical real small lesion reads .50 in both sharp scans.** FLAIR gets there from 60% on; T1 never does. All gates pass (nothing planted: at most .00).

| Strength | T1 sharp | T1 blurred | FLAIR sharp | FLAIR blurred |
|---|---|---|---|---|
| 20% | .00 | .02 | .08 | .04 |
| 40% | .06 | .05 | .36 | .19 |
| 60% | .17 | .10 | .50 | .31 |
| 80% | .28 | .17 | .59 | .43 |
| 100% | .38 [.31, .44] | .24 [.16, .31] | .63 [.56, .70] | .51 [.41, .60] |

- **Sharp against blurred, described only** (the verdict was tied to the picked strength, and none was picked): the sharp scans read more at 60% and above in both views; intervals in `out/read.json`.
- **Two weaknesses of the design, both mine.**
  1. The T1 contrast (.22) is measured at the FLAIR lesion's voxels, and the scans are not aligned, so it is probably too low. Written down before the read.
  2. The bar is close to the most that is possible: someone who knew the spot's value exactly, but not brain volume, would read .55 [.48, .61] of the own part (.92 with brain volume). The region hardly shows
     brain volume to this reader. Noticed when the result was read.
- Read from the region alone, without the cube, nothing is found at any strength (below 0): with this many voxels the linear reader needs to know where to look.
- The numbers come from one program; no independent recount yet.
- Steps 2 and 3 do not run. Any second try needs new rules and the user's yes, and must say it came after this result.

# Second and last check (rules written 25 Dec 23:58 GMT, after the first result, before any new code or job)

The user chose "Yes, one more check" on "Fix two weak points in the spot test and check once more?" (23:55 GMT). CPU jobs only; steps 2 and 3 still need their own yes.
**This try comes after a failed first one, and every report of it says so. There is no third.** Only these things change:

1. **T1 contrast, allowing for the two scans not being aligned.** Each small FLAIR lesion's shape is moved over the person's T1 by up to 3 mm, inside white matter, and its darkest position counts. The same search is
   done from 10 random lesion-free places in the same person's white matter, and their mean is subtracted. Searching also finds chance dark spots; the subtraction removes that gain, and what is left does
   not overstate a lesion on average. The median per person, then over people (training only). If it is below the first value (.22), .22 stays. FLAIR's contrast stays .89.
2. **The reader is given each person's brain volume** (a free, unpenalized term). Someone who knew the spot's value exactly could then read about .92, not .55. Brain volume alone reads nothing of the own part.
3. **A new random draw of the own part** (seed 341), so that chance in the first draw is not used twice.

Same place, people, strengths (20 to 100%), reader, bar (.50 in both sharp scans), gates, stop rule and sharp-against-blurred words. If it passes, step 2's bar for "kept" must be read with brain volume given too.
Expectation: T1 contrast between .25 and .45; T1 passes at 60 to 100%; blurring removes some of it. Medium confidence.
- Trial (`trial_b.log`, 00:11 GMT 26 Dec): the new ridge equals one written out feature by feature. On made-up lesions moved by up to 1 voxel per axis the T1 contrast comes out at .28; unmoved .22, the truth about .48. So it
  corrects only part of the loss when T1 is noisy (the made-up scans are noisier than real white matter). It errs low, as the rule intends. Kept as written.

## Result of the second and last check (job 26 Dec 00:12 to 00:21 GMT; `out/again_read.json`, `out/again_place.json`)

**STOP again, by the rule: T1 does not reach .50 at any strength. The spot test ends here; steps 2 and 3 do not run.** Gates pass (nothing planted: at most -.04).

| Strength | T1 sharp | T1 blurred | FLAIR sharp | FLAIR blurred |
|---|---|---|---|---|
| 20% | -.03 | -.04 | .08 | .01 |
| 40% | .01 | -.02 | .43 | .19 |
| 60% | .07 | .01 | .62 | .37 |
| 80% | .20 | .07 | .72 | .51 |
| 100% | .30 [.21, .38] | .14 [.05, .22] | .77 [.71, .81] | .61 [.53, .67] |

- **The T1 contrast did not rise:** allowing 3 mm of movement gives .20 [.19, .23], so the first value (.22) stays. My expectation (.25 to .45, T1 passes) was wrong. On made-up scans this estimate errs low, so a
  stronger true contrast is not excluded, but the data give no sign of it.
- With brain volume given, someone who knew the spot exactly would read .91. So the bar was reachable this time, and T1's low read is about the spot's visibility.
- **Sharp minus blurred, described only** (no strength was picked): FLAIR +.25 [.17, .32] at 60% and +.16 [.11, .22] at 100%; T1 +.16 [.11, .24] at 100%. Same direction as in the first try, with a new draw of the own part
  but the same people. It says what a labelled reader finds in the scans, not what a contrastive network keeps.
