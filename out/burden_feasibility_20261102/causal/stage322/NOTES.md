### Stage 322: biomarkers and later cognition with the 16 regional codes (no training; one CPU job; rules written 22 Dec 16:07, after the counts and the simulations below and before any result; the user: "what about biomarkers? why are they not here. and yes set up that test")

**Why stage 320 had no biomarkers.** I kept an older requirement: everyone had to have all blood markers, tau PET, the ten scores and every
FreeSurfer measure at once. That leaves 303 people, too few for the graph. It was too strict. One marker at a time there are 607 to 914.

**Questions**

- **A1.** Which regions link directly to each biomarker?
- **A2.** With the biomarker as one more node: does it link to cognition, and does the left bottom region (g09) keep the link stage 320 found?
- **B.** Does that region's code also go with a worse change *after* the scan, beyond today's scores?

#### People (counted on the login node, totals only)

1,412 of the bank's people have both scans on one visit; 1,129 of them have age, sex and APOE4; 1,000 also have all ten scores within 180
days. 701 of the 1,000 were in stage 320; 299 are new, because no FreeSurfer measure is needed here.

| biomarker, within 365 days of the scan | people | also with the ten scores |
|---|---|---|
| amyloid PET (centiloids) | 914 | 818 |
| plasma Aβ42/40 | 831 | 737 |
| plasma p-tau217 | 831 | 737 |
| tau PET (meta-temporal) | 607 | 542 |
| plasma NfL | 607 | 536 |
| plasma GFAP | 607 | 536 |
| all six at once | | 379 |

CSF is left out (under 300 people). **Later scores are scarcer:** 437 people have at least five of the ten scores again, 9 months to 5 years
after the scan (the last such visit; median 2.7 years). Of the 1,129 scans, 501 are from 2024 and 2025, too recent for one. Today's scores already explain
86% of the later ones, so little is left to predict.

#### A: the graph

Stage 320's rule, unchanged: each region's T1 code (seeds 42, 1, 2) cut to 10 components; age, sex and APOE4 adjusted for; a link must survive
adjusting for up to three other nodes at p .01; 100 random 80% subsets; **linked** = kept in at least 70% of them in at least two
of three seeds. Each biomarker is turned into ranks, then normal scores, and is a node of one number.

- **A1:** the regions linked to the biomarker, in everyone who has it. A link is called **firm** if it is kept in at least 99% of the subsets
  in all six codes (T1 and FLAIR, three seeds): in stage 320, 35 of 39 such links went to the right region, but only half of all links did.
- **A2,** in the people who also have the ten scores, with the biomarker as a 17th node. g09's link to cognition:
  *stays* (linked without and with the biomarker), *explained by the marker* (linked without it, not with it), or *too few people to
  tell* (not linked without it).
- **Gate:** the biomarker shuffled among people 100 times. If a region is named in more than 5, that biomarker is not read.
- **Caution on the scanner** (added 16:12, before any result). Blood and PET batches follow ADNI's phases, and so do the scanners. A
  link that is gone once site, scan protocol, phase and field strength are also adjusted for carries the words "the scanner could explain
  it". Firmness does not protect from this: on made-up people a link made by the scanner alone came out firm.
- **Planted links** (4, 8, 16% of the outcome) in the largest and a smallest group, amyloid PET and tau PET.
- Described: all six biomarkers at once (379 people).

#### B: later cognition

437 people are too few for blocks of 10 numbers, so each region becomes **one number**: its pattern of poor cognition. That pattern is
learned in the 563 people without a later visit (today's mean score fitted on the region's 10 components, given age, sex and APOE4). It is
then applied to the 437. The outcome is the change in the scores since the scan, adjusted for age, sex, APOE4, the years between and today's ten scores. The
nodes are the 16 numbers, the rule is the same.

- *yes, directly:* g09 is linked to a worse change, also after up to three other regions are adjusted for.
- *yes, but no more than other regions:* linked only before other regions are adjusted for.
- *no link found:* neither.
- *not read:* if g09's number does not link to *today's* scores in the same 437 people (control), or if g09 is named in more than 5 of
  100 shuffles.
- **Caution on noise.** Today's scores are not perfectly repeatable, and that alone can make a region seem to predict the later ones. A year
  apart the mean score repeats at r = .94 (64 people). If the link is gone when today's score is taken as only 94% reliable, the
  answer carries the words "noise in today's scores could explain it".
- Described: the same with the scan protocol also adjusted for.
- Planted effects of g09 (2, 4, 8% of what is left of the change) say how small an effect would be found.

#### Also described

Cognition with all 1,000 people (also with the scan protocol adjusted for); and in the 299 people new to stage 320, with each region's number learned in stage 320's 701: is g09 linked
there too?

#### Gates

On stage 320's 701 people, age, sex, APOE4 and the cognitive score equal stage 320's to 1e-9, and its links to cognition come out exactly
again. No subject ID in any file that leaves.

#### Simulations done before these rules (made-up people)

| A: 10 numbers a region | a region explaining 4% is found | 8% | 16% | a wrong region named |
|---|---|---|---|---|
| 607 people | .12–.21 | .46–.79 | .96–1.00 | at most .04 |
| 914 people | .21–.33 | .92–1.00 | 1.00 | at most .08 |

| B: 437 people, one number a region | g09 linked before others | directly |
|---|---|---|
| adds nothing; today's scores 94% reliable | .04–.06 | .01–.02 |
| adds nothing; 90% reliable | .12 | .05 |
| a brain-wide cause adds 4% | .17 | .03 |
| g09 adds 2% / 4% / 8% of the change | .70 / .92 / 1.00 | .57 / .90 / 1.00 |

So a direct link in B is false in 1 to 5% of cases, and an effect of 4% is found nine times in ten. A correction for noise that is
too strong makes false links of its own (.09), so it is only a caution here, not part of the rule.

#### Expectation

- A1: tau PET links to g09 or g10 (75%), p-tau217 to one of them (45%); amyloid PET and Aβ42/40 to no region (70%); NfL to the centre (50%); GFAP
  to none (65%).
- A2: g09 stays linked to cognition beside every marker (75%); tau PET links to cognition itself (85%).
- B: directly 45%, no more than other regions 35%, no link 20%.

#### What this cannot show

- A link is not a proven cause. B adds time order, which A does not have.
- Region links are right only about half the time unless they are firm (stage 320).
- A marker measured with noise explains less than it should, so "stays" does not prove the region acts on its own.
- People who come back differ from those who do not.

#### Built and tested (22 Dec 16:12; nothing submitted)

- `graph322.py score` makes about 14,000 graphs, a few minutes on 16 cores. It uses stage 320's code for the people, the codes and the
  tests; only nodes of different widths and part B are new.
- `test_graph322.py`, on made-up people: the rule with nodes of mixed widths equals a plain version, one test at a time, for 80 outcomes; with
  equal widths it gives stage 320's rule. The noise correction removes a false link made by noise in today's scores. Every word of the
  rules appears where it should.
- A made-up cluster folder with dated visits, blood draws and PET scans, read by the project's own loaders: the regions that drive tau
  PET, p-tau217 and NfL are named and no others; tau links to cognition and amyloid does not; the later change follows g09; the link the
  scanner makes for GFAP is found and named as the scanner's. Stage 320's shares come out exactly again.
- `mock322.sh`: the real job, killed once and started again, gives the same report; a file with a subject ID stops it; the watcher brings back
  only the aggregates.
- `submit322.sh` without `go` only checks the cluster. `bash submit322.sh go` submits **one CPU job** (16 cores, 32 GB) and needs the user's yes.

#### Submitted (22 Dec 16:15; the user: "Submit the job")

`burden-s322-bio`, one CPU job, with the scorer tested above (checksum 6ce140ecf5ff).

While it ran, before any result was seen (16:17): could decline that simply speeds up in people already impaired fake a "yes" in B? On made-up
people, with 0 to 30% of the later change made by such a curve and no region behind it, g09 is linked to a worse change in 0 to 7% of
40 runs before other regions are adjusted for, and directly in 0 to 3%. So no.

#### Results (22 Dec 16:18, `rules.txt`; job 16:15 to 16:18, one pod; words recounted from `score.json` by a separate plain script)

All gates pass: people, age, sex, APOE4 and cognition equal stage 320's, its shares come out exactly again, the numbers of people equal
the ones counted before, no subject ID in what came back. With a biomarker shuffled, a region is named in at most 1 of 100.

**A1: no region has a firm link to any biomarker.**

| biomarker | people | regions linked before others are adjusted for | directly | firm |
|---|---|---|---|---|
| amyloid PET | 914 | 0 of 16 | none | none |
| plasma Aβ42/40 | 831 | 0 | none | none |
| plasma p-tau217 | 831 | 10 | none | none |
| tau PET | 607 | 9 | g04 (left) .97/.92/.51 | none |
| plasma NfL | 607 | 13 | none | none |
| plasma GFAP | 607 | 6 | none | none |

- The one direct link, tau PET to g04, is not there with FLAIR (.55/.01/.11), and it is gone with the scan protocol adjusted for
  (.53/.81/.13): the scanner could explain it. g04 holds most of the left supramarginal, superior temporal and middle temporal gyri.
- Two kinds of "none". For amyloid the regions hold next to nothing, alone or directly. For p-tau217, tau PET, NfL and GFAP many regions go
  with the marker, but none more than the others.
- Planted links of 8% are found in 83% (amyloid, 914 people) and 60% (tau, 607). Links under about 8% can be missed.

**A2: g09 keeps its link to cognition beside every biomarker.**

| biomarker | people | g09 without it | g09 with it | the biomarker itself |
|---|---|---|---|---|
| amyloid PET | 818 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | linked, 1.00 ×3 |
| plasma Aβ42/40 | 737 | .95/1.00/.97 | .95/1.00/.97 | not linked, .09/.09/.11 |
| plasma p-tau217 | 737 | .93/1.00/.99 | .90/1.00/.99 | linked, 1.00 ×3 |
| tau PET | 542 | .59/.87/.94 | .59/.87/.94 | linked, 1.00 ×3 |
| plasma NfL | 536 | .36/.98/.71 | .29/.97/.71 | linked, 1.00 ×3 |
| plasma GFAP | 536 | .37/1.00/.76 | .34/1.00/.76 | linked, 1.00 ×3 |

- No biomarker lowers g09's share by more than .07 in any seed. It falls with fewer people, not with the marker. With FLAIR it is .86 or
  more in every seed.
- Described, all six at once (379 people): tau PET (1.00 ×3) and g04 (.85/1.00/.44) are linked; g09 .48/.71/.66 is not. No other biomarker
  is linked beside tau PET.

**B: yes, but no more than other regions; and noise in today's scores could explain it.**

- In the 437 people g09's number goes with a worse change (partial r .17/.15/.18; 2 to 3% of what today's scores leave). It is linked before other
  regions are adjusted for (.78/.57/.95; FLAIR .99/.82/.99), not after (.02/.02/.24). g07, g01, g11 and g04 go with the change nearly as
  much (r .15). No region is linked directly.
- With today's scores taken as 94% reliable g09 falls to .40/.26/.72. With the scan protocol adjusted for it stays (.90/.93/.97).
- The control holds: the number, learned in other people, links g09 directly to *today's* cognition (.33/.96/.99; FLAIR .87/1.00/1.00).
  Shuffled: 0 of 100.
- **The test is too weak for an effect of this size.** Planted direct effects of 2, 4 and 8% are found in 18, 64 and 94%, less often than in the
  simulation, because the real regions look more alike.

**Cognition with all 1,000 people: g09 and now also g04.** g09 1.00/1.00/1.00, g04 1.00/1.00/.95; FLAIR both 1.00 ×3, and g07 .09/.95/.92. With the
scan protocol adjusted for, g09, g04 and g07. g09 is the only firm one. So stage 320's "only one region" was partly its smaller number of people
(there g04 had .83/.39/.08).

**The 299 people new to stage 320:** the left temporal side again, but the two views name different regions: T1 g04 (.71/.87/.39; g09 .31/.78/.09),
FLAIR g09 (1.00 ×3).

**Expectation:** right that g09 stays beside every marker, that tau PET links to cognition, and that amyloid, Aβ42/40 and GFAP have no
region. Wrong on tau PET (g09 or g10 expected; it was g04), on NfL (centre expected; none), and on B (a direct link was my first guess).

##### What it means

- The left temporal regions and the biomarkers each say something about cognition that the other does not. That is a link, not a cause. A biomarker
  measured with noise explains less than it should, so part of g09's link could still be the disease the markers track.
- These regional codes hold the location of the damage that goes with cognition. They do not hold a location for any biomarker.
- B is not settled. An effect of 2 to 3% needs about 1,300 people with later scores (by the planted table: the same chance as 8%
  with 437). Counted after the result (16:21): earlier scans that are already on disk would add 100 people, 537 in all, so they would not settle it.

Figure: `links.png` (`links.csv` has every share by seed); `plot322.py` draws it from `score.json`.

##### Counts for a stronger test (22 Dec 16:28; the user: "what if i want to test the biomarker-region causal links more though"; nothing set up)

A1 asked which one region explains a biomarker. If a biomarker harms many regions at once, "none more than the others" is what comes out even when
every link is real. So the biomarker should be the cause and the region the effect.

- (Done as stage 324, comparing the two sides of one head.) **By place:** the tau and amyloid PET tables hold a value for each of 34 cortical areas a side. 607 people have tau PET within a year of the scan, all with
  every area; 556 of them amyloid PET too; 436 tau, amyloid and p-tau217. 14 of the 16 regions hold most of at least one cortical area
  (not g01 and g14).
- **By time:** 432 people have two scans at least 2 years apart already prepared at 2 mm (stage 319's bank, on the PC). 316 of them have age, sex, APOE4 and
  tau PET within a year of the first scan (median 2.7 years to the second), 338 amyloid PET, 292 both. About one in six will drop out for a tilted visit.
- Biomarkers measured again 1 to 5 years later are few: tau PET 166 people, amyloid PET 249, p-tau217 84.
