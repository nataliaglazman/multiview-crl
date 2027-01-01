# Stage 324: tau by place

Desktop session db0ddce2 (stages 305, 317, 320, 322), 22 Dec 2026. The user: "what if i want to test the biomarker-region causal links
more though", then "Tau by place". Rules written 16:52 GMT, before any link between a code and PET by place was computed. Nothing runs on
the cluster until the user says so.

**The question.** Stage 322 could not say whether a biomarker acts on a region: age, the scanner and how ill someone is move everything
at once. This test compares **the two sides of the same head**. Age, genes, scanner, head size and overall severity are the same for
both sides, so they cancel. Does the side with more tau hold less tissue, as the regional codes see it? Is it tau rather than amyloid?
Is it the same place, or the whole side?

## What was seen before the rules

The form of the test was chosen on **direct measurements only**: PET against FreeSurfer's cortex volumes. No code was involved. Sums over
people came from the login node (`login324.py`, standard Python, totals only); `direct.json` keeps the covariances of the final form.

| left minus right, five pairs | people | tau | amyloid | tau minus amyloid | tau beside amyloid | amyloid beside tau | same place beyond the side |
|---|---|---|---|---|---|---|---|
| everyone with all three | 443 | +.35 (.28 to .41) | +.09 (.04 to .15) | +.26 (.19 to .32) | +.34 | -.03 (-.08 to .03) | +.045 (.020 to .068) |
| amyloid positive | 192 | +.44 (.36 to .52) | +.14 (.05 to .22) | +.30 | +.42 | -.02 | +.037 |
| amyloid negative | 249 | +.17 (.08 to .24) | -.01 (-.07 to .07) | +.18 | +.18 | -.05 | +.062 (-.018 to .102) |
| volumes of the PET pipeline | 607 | +.38 (.32 to .43) | | | | | +.049 (.027 to .069) |

(+ means more marker with less tissue.) So with FreeSurfer's volumes the link is there, it is tau's and not amyloid's, and tau explains
amyloid's small link away. **These are findings about the brain that FreeSurfer gives; the job asks whether the regional codes show the
same.** The FreeSurfer row in the job's report is a reference, not a new result.

Dropped on the way, all on direct measurements:
- *Own place against every other place, 14 regions* (what the user was first told): needs a model of the brain-wide causes, and its size
  falls with how many are removed (.034, .019, .011, .004 for one to four). The two sides of one head need no model and it is twice as clear.
- *Area by area, left minus right*: amyloid showed a link in people without amyloid (.14). White matter is bright on that scan (1.94
  against 1.03 in cortex), so thin cortex looks brighter. Over whole regions this is gone (-.01), so the test uses regions.
- *Tau here once tau elsewhere is adjusted for*: says "place" in 11-67% of made-up studies where a cause only hits the whole side.
- *PET up to three years from the scan* (696 people): no clearer (+.34).
- What the user was told on 22 Dec about blur ("shrunken cortex looks dimmer, which works against a link") holds roughly for tau PET
  (cortex 1.10-1.27, white matter 1.14-1.20, fluid .95-.97) but **is the wrong way round for amyloid PET**.

## The test

- **People:** stage 322's (both scans at one visit, age, sex, APOE4). Tau PET (FTP, quality flag 2) within a year of the scan with all
  28 cortical areas a side: 607 expected. Amyloid PET too: 556. FreeSurfer: 826.
- **Pairs:** the ten regions that form five left-right pairs and hold cortex: front (g03|g05), side (g04|g06), top front (g07|g00), bottom
  (g09|g10), top back (g15|g11). An area counts by its share in the pair's regions, with **the same weight on both sides**, so that a cause
  that hits both sides alike cancels although the regions are not exact mirror images.
- **Tissue:** log(cortex on the left / on the right), FreeSurfer's volumes. Each pair's two codes (32 units each, stage 305's trained codes,
  T1) are fitted to it by ridge regression in nine tenths of the people who have it; the other tenth, and people without FreeSurfer, get
  the fit's reading. Nobody's reading uses their own volumes. The three networks' readings are averaged into one number a pair.
- **Tau:** mean log PET value on the left minus on the right, same areas, same weights. Amyloid likewise.
- **Link:** minus the correlation of the two, given age, sex, APOE4 and the person's overall tau (and overall amyloid where amyloid is used),
  averaged over the five pairs. 95% interval from 4,000 resamples of people.

## The rules

Yes = the 95% interval lies above 0. T1, trained codes, the three networks averaged.

1. **Side:** does the side with more tau hold less tissue? (607 people)
2. **Marker:** is tau's link larger than amyloid's? (556 people)
3. **Place:** is the same-pair link larger than one cause of the whole side would make it? If one cause drives everything, then for any two
   pairs (tissue 1 with tau 1) x (tissue 2 with tau 2) = (tissue 1 with tau 2) x (tissue 2 with tau 1), Spearman's rule for one hidden
   cause. The number told is the root of the first product minus the root of the second, averaged over the ten pairs of pairs: in units
   of correlation, what the same place adds.

If not yes: **"no"** only when a link of the size expected (FreeSurfer's link x how well the codes follow FreeSurfer) is larger than what
the test finds four times in five (2.8 standard errors); otherwise **"cannot tell"**. An interval below 0 is **"reversed"**.
**Caution** if the link of 1 is not found once scan site, protocol, phase and field strength are adjusted for, or with ranks in place of values.
**Not read** if tau shuffled between people gives a yes in more than 6% of 200 shuffles (1 or 3).

Told beside them, never deciding: each network alone; FLAIR; the same networks untrained; the regions' plain components; the tau difference
guessed straight from the codes, with no FreeSurfer anywhere; tau and amyloid beside each other; people with and without amyloid; pairs.

## What it can find

`sim324.py direct.json`: made-up people with the direct measurements' structure, codes that follow the tissue with r .2-.6; share saying yes:

| the codes follow the true difference with r | .2 | .3 | .4 | .5 | .6 |
|---|---|---|---|---|---|
| 1 side | .90 | .99 | 1.00 | 1.00 | 1.00 |
| 2 tau, not amyloid | .44 | .86 | .97 | 1.00 | 1.00 |
| 3 place | .10 | .23 | .41 | .62 | .80 |

False alarms (600 studies each, r .4): nothing linked .027 / .028 / .007; a cause of the whole side only, question 3: .022; amyloid linked
as strongly as tau, question 2: .020.

**One change to the rules, 16:56 GMT, before any result:** question 3 first fitted row effect x column effect to the other cells. On made-up
people with a purely local link those cells are near zero, the fit had nothing to hold on to, and it missed the planted link. The product
rule asks the same thing without a fit, finds as much, and gives no more false alarms.

## What a yes means, and what it does not

- 1 yes: no cause that acts on both sides alike (age, genes, scanner, overall severity) explains the link between tau and the codes.
- 2 yes: and it is not a property of PET scans or of the disease's proteins in general.
- 3 yes: and it is not only that one whole side is hit harder.
- Still open after three yeses: something local that brings both tau and damage to the same place, and damage that brings tau. Order in time
  needs scans years apart.
- The codes' numbers are read with FreeSurfer's help, so they cannot show more than FreeSurfer about cortex volume. The version without
  FreeSurfer has no direction: it shows a link, not that there is less tissue.

## Expectation

The codes follow FreeSurfer's difference with r about .4. 1: yes (95%). 2: yes (80%). 3: cannot tell (yes 35%).

## Built and tested (16:56 GMT)

- `place324.py`: the scorer and the rules. Uses stage 322's people and dated tables, stage 320's answer key of places, stage 305's codes.
- `test_place324.py`: `parts` (reading, links in each resample, the product rule and the left-right measures equal plain versions), `words`
  (every word of the rules), `world` and `run`: 1,552 made-up people in the cluster's file formats with PET by area, dates, failed quality
  checks, missing areas and another tracer, in four cases. A local tau link: yes, yes, yes. A cause of the whole side only: yes, yes, not
  place. Amyloid linked as strongly: yes, not tau's, yes. Nothing linked: no yes. A recount written separately (csv module, sklearn's
  ridge, one person at a time) agrees to 5e-05 in all four.
- `job_place.sh`, `submit324.sh`, `wait324.sh`, tested by `mock324.sh` in a mock checkout: the job killed and started again gives the
  in-process report exactly, a second start changes nothing, a planted subject ID is refused, the watcher brings the report back.
- Dry run on the cluster, 16:58 GMT: all 27 inputs are there, the shared scripts are the tested ones, nothing copied or submitted.
- One CPU job (16 cores, 32 GB); the scorer takes about ten seconds on made-up people, the job a minute or two.

## Submitted

22 Dec, 17:01 GMT, after the user's "Submit the job": `burden-s324-place`, one CPU job. `wait324.sh` follows its log.

## Result (job 17:01:35 to 17:01:51 GMT, read 17:04)

**Gates:** 1,129 people, 826 with FreeSurfer, 607 with tau PET, 556 with both, 28 areas a side, all as counted beforehand. Tau shuffled between
people: a yes in 1.0% (link) and 0.0% (place) of 200. No subject ID in the files that came back.

| question | word | trained codes, T1 | expected | FreeSurfer's volumes |
|---|---|---|---|---|
| 1 side (607 people) | **yes** | +.142 [+.095, +.189] | +.079 | +.346 [+.283, +.408] |
| 2 tau, not amyloid (556) | **yes** | +.070 [+.014, +.123] | +.059 | +.256 [+.185, +.324] |
| 3 the same place, beyond the whole side | **cannot tell** | +.019 [-.008, +.042] | +.010 | +.045 [+.021, +.069] |

1 and 2 are yes in each of the three T1 and three FLAIR networks alone; 3 in none. No caution: +.131 with site, protocol, phase and field
strength adjusted for, +.118 as ranks. The codes follow FreeSurfer's left-right difference with r .23, not the .4 expected, which is why
question 3 could not be settled (the test finds +.037 four times in five).

**Beside the rules:**
- *Amyloid has a small link of its own, and tau explains it away:* amyloid +.064 [+.019, +.105], beside tau +.018 [-.026, +.059]; tau beside
  amyloid +.120 [+.069, +.169]. With FLAIR amyloid has none (+.036 [-.009, +.079]). FreeSurfer's volumes say the same.
- *Only in people with amyloid:* +.197 [+.127, +.263] in 239; +.034 [-.061, +.111] in the 313 without. Amyloid PET in people without amyloid
  shows nothing (-.002), so PET blur does not make the links.
- *It is a temporal-lobe result.* Bottom +.27 [+.18, +.35] and side +.28 [+.19, +.38]; top back +.08 [+.01, +.15], front +.07 [-.02, +.17], top
  front .00 [-.09, +.08]. FreeSurfer's volumes show it in all five (+.45, +.49, +.34, +.31, +.14). The codes follow FreeSurfer's difference
  with r .41 and .36 in the two temporal pairs and .07-.15 in the others: they are nearly blind to it there.
- *Training is not what shows it.* The regions' plain components give +.146 [+.097, +.192], as much as the trained codes; the same networks
  untrained +.072 [+.029, +.114]. (In stage 317 the plain components read less anatomy than the trained codes; this link does not need what training adds.)
  Added 22 Dec, 23:14: the reader here scales each column, which holds plain components back a little (stage 323, part 2); read in natural proportions they could only do better, so this line stands.
- *Without FreeSurfer anywhere* (the tau difference guessed from the codes in other people): +.137 [+.086, +.185].
- *A lead, not a finding:* the codes' link is 1.8 times what their r with FreeSurfer predicts. Plain reasons: FreeSurfer's left-right
  differences are partly measurement noise; the codes may read the part that disease makes better than the part people are born with.

**What it says.** The side of the head with more tau is the side where the regional codes see less cortex, in the temporal lobes and in people
with amyloid. Age, genes, scanner and overall severity cannot make this. It is tau's link, and it accounts for amyloid's. Whether it holds
region by region or for the whole side, these codes cannot say (FreeSurfer's volumes: mostly the side, a little the place). **Not proof:**
something local that brings both, and damage that brings tau, are open.

**Expected against found:** 1 yes (95%): yes. 2 yes (80%): yes. 3 cannot tell: cannot tell. The codes' r with FreeSurfer was guessed too high.

**Counted a second way** (`recount324.py`, written apart from the scorer): the same words from the raw numbers; FreeSurfer's row equals what the
login node gave before the job from its own script (largest difference of a pair .0004). Picture: `sides.png` (numbers in `sides.csv`).

## Counts for order in time (login node, 17:04; totals only)

People of this stage with two good tau PET scans (all 56 areas, each with cortex volumes from its own MRI): 295 at least 1 year apart, 268 at
least 1.5 (median 4.1 years, quartiles 2.9 and 6.1), 245 at least 2. So "does the side with more tau now lose more cortex later, and not the
other way round?" can first be asked of the tables alone, without a job; the codes would come after, for the 316 people whose second visit
is prepared at 2 mm (stage 319's bank, on the PC only).
