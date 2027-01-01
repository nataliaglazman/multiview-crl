# Stage 342: does each region's code hold something of its own?

Rules written 26 Dec 2026 (project thread "Test for region-specific brain codes"), before any ADNI code or measure was opened for this stage. No training.

The user, on training codes that are individual to a region with other regions as negatives, was offered this check first: "yes", then "Yes, plus one Run:ai CPU job".

## Question
Remove from each region's code what the other 15 regions predict of it. Does what is left still read that region's own brain measures?

## Known before
- Stage 178 (made-up scans): a label-free map finds the content only one region holds.
- Stage 179 (ADNI, 2 mm, older 8-unit region codes): most of what a region read was whole-brain, not regional. Stage 178's final measure was never run on ADNI.
- Stage 148: a "leftover" can keep shared signal, because the prediction that removes it is never perfect. Hence the guard in K below.

## What is used
- Main: F16 (1 mm, 16 regions of 32 units, seeds 42, 1, 2), T1 and FLAIR side by side. Beside, no verdict: the 2 mm regions (stage 305's R512), and each scan alone.
- Only people the networks did not train on. Stage 328's 84 measures. Group results only.

## How (`own_region.py`, `own342.py`)
Five folds over people; everything is fitted on four and scored on the fifth, with ridge regression.
1. **A measure's own region:** the region whose code reads it best, chosen on the four fitting folds only.
2. **Leftover:** a region's code minus what the other 15 predict of it.
3. **Kept share K:** [own region's leftover R2 minus the average leftover R2 of the other 15 regions] / own region's full R2. Shared signal left by accident is in every region's leftover, so the subtraction takes it out.
4. **Own loss L:** how much more R2 drops when the own region is removed from all 16 than when another region is.

Averages: the measures all 16 regions read at R2 of .10 or more, and the three runs. Intervals: 95%, 1,000 resamples of people.

## Verdict
- **Promising:** K at least .25 and L at least .02, both intervals above 0.
- **Probably not worth training:** the top of K's interval is under .25, or the top of L's is under .02.
- **Unclear:** anything else.

"Promising" says only that regional content is there. It does not show that a new loss would learn it better, or that it lowers bias.

## Checks first
- Made-up data, 431 people, 20 tries each: regions with content of their own must come out promising in at least 16; two worlds with only shared content (equally clear in all regions; clearer in some) in at most 1 each. Otherwise no ADNI run.
- On ADNI, with people shuffled, all regions must read the measures at R2 of .02 or less in every run. Otherwise nothing is read.
- Described, no bar: a world where only a fifth of each measure's readable part is regional; K and L of each run; how well leftovers read age.

## Changes before any ADNI data
- The first practice tries showed a bug: shuffled people read at -.6 instead of 0, because the penalty choice ignored the intercept. Fixed, and checked against leaving people out one at a time. No line changed.

## Practice run (26 Dec, before the ADNI job)
- **Passes.** Regions with content of their own: promising in 20 of 20 (K .52 to .57). Only shared content: 0 of 20 in both worlds (K at most .10).
- **A limit it shows:** when only a fifth of each measure's readable part is regional, K is .16 to .21 and the word is "probably not worth training" in 20 of 20. So that word means "small", not "none".
- `trial342.py`: the whole path runs on made-up people, and a failed shuffle check stops the reading.

## Result (job `burden-s342`, 26 Dec, under a minute; every number in `out/rule.txt` and `out/result.json`)

(Read "Looked at again" at the end first: this was not a fair test of the idea.)

**By the rule: probably not worth training, but by a small margin.** 1 mm, both scans: K .192 [.161, .230] (line .25), L .020 [.016, .024] (line .02). 272 new people, 84 measures, three runs (K .207, .192, .177). Shuffled people read below 0.

- Each scan alone (K .195, .171) and the 2 mm regions (.148) say the same.
- One region's leftover reads no age (R2 -.007), while all regions together read .391. This follows partly from how the leftover is made: what other regions share is taken out.

**Seen after the result, no rule**

- **The regional part is uneven.** 26 deep, ventricle, cerebellum and lesion measures: K .305, L .049. 48 cortical measures: K .087, L .008. 10 whole-brain measures: K .027. Best: fourth ventricle, left amygdala, third ventricle, left hippocampus, cerebellum. The groups were chosen after seeing the list.
- **Fewer people than in the practice** (272, not 431). `size342.py` repeats the practice at 272: K about .15 when a fifth of what can be read is regional, .29 at three tenths (promising in 6 of 6), .53 at half. So the size does not explain the verdict; ADNI looks like between a fifth and three tenths.

**What it does not show.** That a new loss could not find more: this looks only at what the present codes already hold. The leftover is taken out with a straight-line prediction.

## Looked at again (26 Dec 2026, 19:55 to 21:40 GMT)

The user, 19:55 GMT: "can you re-evaluate what you did here and consider if there is a wya to improve upon the regional idea".

### The word above should not be used to drop the idea

The numbers stand. The test leaned against the idea, and it could not answer the question:

1. **The 84 measures were picked by two whole-brain codes** (stage 304's quick check Q: R_stop and ae512). In stage 305's table (`regional_r2.csv`) regions gain .035 over the whole brain on these 84 (.431 against .396) and .045 on the 169 left out (.199 against .154, nearly a third more). Only 11 of the 40 measures that gain most from regions are among the 84, and 1 of the 68 cortical thickness measures. (Part of that is chance: the 84 were chosen for reading well with the whole brain.)
2. **Too few people to learn the readings from:** the 272 only. The study's reader learns from 982 and gets .465 [.426, .493] from the same codes, scans and measures (stage 339), against .356 here. Weak signals of a single region suffer most.
3. **The line of .25 had no ground.** I never worked out what a perfect code would score. Most of a measure is shared with the rest of the brain, so its own part is small whatever the code holds; the ten whole-brain totals cannot have a region at all.
4. **It looked at what today's codes hold, not at what a new training could add.** "Not worth training" does not follow.
5. **"A region's leftover reads no age" is mostly how the leftover is made:** what the other regions share has been taken out, and age is shared. It is no warning about bias.
6. Straight-line removal only, and each measure's region was chosen from the data, not from anatomy.

Known before and missed: regional codes read the measures' own parts well (stage 330: .302 on 37 own parts at 1 mm, one whole-brain network .258).

### A better version of the idea

**Subtract, from each region's scan, what the person's other regions predict of it, and train the region's network on what is left,** with the whole-brain code kept beside it. The other regions are not negatives; they say what is not special about a region. As negatives they should add nothing: two regions never look alike, so the network only learns which region it is looking at.

**1. Made-up people** (small networks on numbers, no scans; rules, every result and the code in the project's files, `region-own-check/toy/`). A region's four own features, against today's recipe; in brackets the smallest and largest seed:

| way | difference |
|---|---|
| other regions as negatives | .000 [-.003, +.006], and again -.001 [-.003, +.002] |
| batches alike on the whole-brain code or on the other regions | +.01 to +.02 |
| the whole-brain code's prediction taken out of the code | -.12 |
| the same taken out of the scan | +.080 [+.075, +.082] |
| **the other regions' prediction taken out of the scan** | **+.142 [+.137, +.145]** |

The faint feature: today's recipe .00, the last way .40, a reader with labels .56. Also ahead in four harder worlds (+.11 to +.17).

**2. Stage 326's made-up scans** (saved scans and codes, nothing trained, no rule, described only; `depth342.py`, `depth342.txt`, `leftover342.py`, `leftover_g01.json`). List what T1 and FLAIR share in a region, strongest agreement first, without labels, and read the tiny spot from the first 32 on the list:

| | g01, with labels | g01, first 32 | g09, with labels | g09, first 32 |
|---|---|---|---|---|
| the scan as it is | .75 | below 0 | .77 | .68 |
| minus the other regions' prediction | .67 | .42 | .74 | .70 |
| control: other people's scans | .75 | below 0 | | |
| minus the whole-brain code's prediction (seed 6) | .39 | .05 | | |

- Five random draws of 1,500 of the 2,000 people, g01, first 32: below 0 in all five as it is, .29 to .38 after the subtraction.
- **The list fits what stage 326's networks found:** the spot in g09 (4 of 5 with look-alike batches), never in g01 (0 of 10). Two regions only.
- The way and the number of components (100) were chosen on these same people. The draws of `first 32` move by about .1 with rounding, because many pairs agree almost equally.

**A warning from ADNI:** stage 267 gave the whole-brain network a leftover channel (the scan minus 16 components). It memorised people more and read less anatomy than the scan alone. Real brains hold many small personal details that both scans share, and a subtraction brings those forward too. The made-up scans have none (`--synthetic-clean-content`), so they cannot settle this.

**Tried before, near this:** stage 23's "remainder units" (batches alike on the first units' code, whole brain, made-up scans) learned what the first units had dropped, brain size, not the burden. Published near it: Zhang et al. 2024 (arXiv 2402.11816), negatives only from people alike on what earlier networks learned.

**Not done and not approved:** any training, and any further cluster job. Drafts of the two next tests (ADNI without training; ten runs on these scans) are in the project's files, `region-own-check/next-test-draft.md`.
