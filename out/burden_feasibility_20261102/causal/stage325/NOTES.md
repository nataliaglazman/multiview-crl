### Stage 325: all six biomarkers, the brain and cognition in one graph (no training; one CPU job; rules written 22 Dec 17:46 and changed at 18:00, both before any result; the user: "wait can we not do a causal discovery-like job that does conditional independence tests with all the biomarkers?")

**Why it was not done before.** In stage 322 each biomarker met the 16 regions, which are so alike that they explained each other away.
Stage 324 compared the two sides of one head, which blood does not have. Neither let the six biomarkers compete for the link to the brain.

**Questions**

1. Which biomarkers link directly to the brain's regional codes, once the other five are accounted for?
2. In which regions?
3. What links directly to cognition?

#### The graph

- **Nodes:** APOE4; amyloid PET, plasma Aβ42/40, plasma p-tau217, tau PET, plasma NfL, plasma GFAP; the brain (stage 305's T1 codes of all 16
  regions, 10 components each, as in stages 320 and 322); cognition (stage 322's score). Age, age squared, sex and age x sex are adjusted for everywhere.
- **A link is direct when no set of the other nodes explains it:** its p value is the largest over every set of the others (64 sets for a
  biomarker and the brain), and even that must be small. No limit on the size of the sets. The middle one of the three networks counts.
- **Cognition is a result,** so it is never adjusted for.
- **Where:** the same again with one region at a time in the brain's place. The regions do not compete, because in stage 322 that hid everything.
- **Tests, all linear.** Two single numbers: partial correlation. The whole brain: do people with alike codes also have alike leftover values (a
  ridge score test with 40 effective numbers; exact null by saddlepoint)? One region: the F test of its 10 components.
- **No arrows.** On made-up people PC's arrows between biomarkers came out wrong, one of them every time (p-tau217 to tau PET): the blood and
  PET numbers are noisy readings of the disease. The scorer draws links only.

#### The rules

**1. Each biomarker's link to the brain** gets one word:

| word | when |
|---|---|
| *direct* | no set of the other nodes takes it away: largest p under .01 |
| *perhaps direct* | largest p between .01 and .05 |
| *explained by X* | it links alone (p under .05); beside X by itself it is gone (.05 or more), and X keeps its own link beside it |
| *cannot tell* | it links alone and goes, but whatever takes it away goes too, or only several together take it away |
| *no link even alone* | p .05 or more with nothing but age and sex adjusted for |

**2. Where** is read only for biomarkers that are direct or perhaps direct in 1: the regions with a largest p under .01. By chance at most 0.16 regions a
biomarker.

**3. Cognition:** the same five words for APOE4, the biomarkers and the brain.

**Caution** on a direct link: gone (largest p .05 or more) when one more thing is adjusted for: (a) site, scan protocol, phase and field strength, (b)
curved relations between the nodes (their squares), (c) body mass, which thins the blood markers.

**Not read** if made-up biomarkers with the real ones' ties to the other nodes, but no link of their own to the brain, come out under .01 in more than 3%
of 600, or under .05 in more than 7%.

**Told beside, never deciding:** only the people whose six biomarkers are all within one year; FLAIR; the networks untrained; plain components; FreeSurfer's volumes in the codes' place; each network alone; 100 random 80%
subsets; how large a direct link would have been found; whether four links that are known come out (amyloid PET with Aβ42/40, amyloid PET with
p-tau217, p-tau217 with tau PET, APOE4 with amyloid).

**Changed at 18:00, before any result.** The first version (17:46) took biomarkers within one year of the scan and called a link explained as soon as p
passed .01. Made-up people with links as strong as the real codes show them said: (a) a true direct link would be found about 4 times in 10
with the 420 people of one year and 6 times in 10 with the 512 of two, with no more false ones; (b) a p of .02 is a weaker link, not an explained one. Hence two years
and the word "perhaps".

#### People (counted on the login node, totals only)

1,129 people have both scans, age, sex and APOE4. **About 512 have all six biomarkers within two years of the scan** (exact number from the job), about 420
within one. Tau PET, NfL and GFAP are what limits it (607 people each within a year; amyloid PET 914, Aβ42/40 and p-tau217 831). Most are close: half of
the PET scans and blood draws within a year lie within 27 to 35 days. Left out: CSF (178 people). Body mass is known for nearly all, 8 impossible values are
dropped; FreeSurfer's volumes come with the tau PET table.

#### What was known before the rules

- Alone, one region at a time (stage 322): amyloid PET and Aβ42/40 go with no region (914 and 831 people), p-tau217 with 10, tau PET with 9, NfL with
  13, GFAP with 6. So question 1 is open for four biomarkers and nearly answered for the amyloid pair.
- Beside all six and the regions, cognition linked to tau PET and to the left region g04 (stage 322, 379 people).
- Left against right (stage 324): tau's link stays beside amyloid, amyloid's does not stay beside tau.
- No link of this graph and no correlation between two biomarkers across people has been looked at.

#### How far the words can be trusted (512 made-up people, `sim325.py`)

The links are as strong as in the real codes: the codes predict tau PET with r about .3 and NfL with .15 to .2. 24 studies for each world.

| what truly reaches the brain | tau PET: direct + perhaps | NfL | p-tau217 |
|---|---|---|---|
| tau | .58 + .33 | none, rightly | none; "explained by tau PET" .67 |
| tau, and tau PET reads it poorly | .25 + .42 | none | none; explained by tau PET .67 |
| tau and another loss that raises NfL | .67 + .12 | .38 + .17 | none; explained by tau PET .88 |
| the same, with curved relations | .62 + .29 | .54 + .33 | none; explained by tau PET .79 |
| all three | .38 + .21 | .62 + .21 | .75 + .21 |

- **"Direct" can be trusted:** without a link of their own, biomarkers came out direct in 3 of 648 cases and perhaps direct in 6.
- **"Explained" is weaker:** it says that no link of its own is seen. With all three at work tau PET's true link was called explained by p-tau217 in 1 study of 4.
- A region is named only where a link is strong there: 0.3 to 0.8 of 16 regions, though the made-up links reach all of them. The map shows the peak, not the extent.
- The job measures on the real people how weak a direct link it would still find.

#### Plain reasons for a direct link that is not a cause

- **A rival measured badly.** What the rival misses, another biomarker can still show. "Direct" means: not explained by the others *as measured*.
- **Something not measured** that moves both: kidney function (blood markers), other brain disease, education.
- **The other way round:** damage raises NfL; it does not follow from NfL.
- Age that acts in a curve, the scanner, body mass: adjusted for, or a caution.

#### What I expect (written 18:00, before any result)

| link to the brain | direct | perhaps | explained | cannot tell | no link even alone |
|---|---|---|---|---|---|
| tau PET | 65% | 15% | 5% | 10% | 5% |
| NfL | 55% | 15% | 5% | 10% | 15% |
| p-tau217 | 12% | 10% | 45% (by tau PET) | 15% | 18% |
| GFAP | 12% | 10% | 33% | 10% | 35% |
| amyloid PET | 4% | 3% | 15% | 5% | 73% |
| Aβ42/40 | 2% | 2% | 6% | 2% | 88% |

Regions, if tau PET is named: a left or right temporal one first (60%). Cognition: tau PET direct 92%, the brain direct or perhaps 85%, p-tau217 20%. All
four known links 80%.

#### Built and tested (18:01)

- `graph325.py`: the scorer and the rules; `test_graph325.py`: every test against a plain version of it, every word of the rules, two made-up clusters whose
  truth is known (links of their own; p-tau217 that only follows tau PET; NfL's link made by body mass; GFAP's by the scanner; blood and PET between one and two
  years, beyond two, and wrong values further off), and a separately written recount of people, brain tests and region tests.
- `mock325.sh`: the job killed halfway and started again gives the same report; a subject ID in a file or a changed script stops it; the watcher brings the
  report back.
- Dry run on the cluster: all 27 inputs are there and the shared scripts are the tested ones. One CPU job with 16 cores, about a minute of work.

#### Submitted

22 Dec, 22:30 GMT, after the user's "Submit the job": `burden-s325-graph`, one CPU job. `wait325.sh` followed its log.

#### Result (job 22:30:32 to 22:31:04 GMT, read 22:32)

**People:** 510 with all six biomarkers within two years, 458 of them with cognition, 424 with everything within one year; volumes for all 510, body
mass for 500. **Read:** biomarkers without a link of their own came out under .01 in 0.0% and under .05 in 2.3% of 600 (allowed 3% and 7%). All four
known links are found. No subject ID in the files that came back.

**1. Links to the brain**

| biomarker | word | p alone | largest p | how well the codes predict it (r): alone, beside all others | within one year (424): r, largest p |
|---|---|---|---|---|---|
| tau PET | **direct** | 9e-13 | 2e-04 | .35, .19 | .13, .016 |
| NfL | **direct** | 2e-12 | 5e-04 | .34, .21 | .08, .22 |
| p-tau217 | **cannot tell** (only several together take it away) | 3e-13 | .13 | .37, .09 | .04, .27 |
| GFAP | **explained by p-tau217** | 5e-07 | .28 | .24, .06 | .05, .41 |
| amyloid PET | **explained by tau PET** | 5e-05 | .27 | .19, .07 | -.02, .71 |
| Aβ42/40 | **no link even alone** | .17 | .88 | .06, -.05 | -.09, .94 |

Tau PET and NfL are below .05 in each of the three T1 and three FLAIR networks and in 99% and 97% of random 80% subsets. **No caution:** both stay
below .01 with site, protocol, phase and field strength (7e-04, 1e-03), with curved relations (1e-03, 6e-04) and with body mass (3e-04, 2e-04).

**2. Where:** tau PET in no region by itself (alone in 14 of 16; five come close, .014 to .022: g02 centre, g03 left front, g15 left back top, g10
right bottom, g04 left). NfL in g13 (middle, front, top; .005). So both links are spread over regions rather than held by one.

*Drawn on the brain* (22 Dec, 23:20; the user: "can you show me what regions connect to tau pet and nfl?"; `regions325.py`, `regions.png`, `regions.csv`). Share of the biomarker's
variation that goes with one region alone, worked out from its saved F test, less chance, good to 2 to 3 points: tau PET most with the left temporal region (g04, 11%), then the right
hippocampus region (g10, 7%), 2 to 6% elsewhere; NfL with all sixteen, 3 to 9%, most with the left hippocampus region (g09, 9%), the left front (g03, 8%) and the upper front (g13, 7%). Seen
in T1, FLAIR and FreeSurfer's volumes alike with the others accounted for (each below .05): tau PET g03, g04, g15, all on the left; NfL g10 and g12. Within one year tau PET links alone with 12 regions, NfL with 6.

**3. Cognition:** the brain **direct** (1e-13; 15 of 16 regions), tau PET **direct** (2e-04), p-tau217 **perhaps direct** (.043; caution: gone with
curved relations). Amyloid PET explained by tau PET; NfL by p-tau217; APOE4 and Aβ42/40 by the amyloid and tau markers; GFAP cannot tell.

**NfL's link is shaky.** Within one year it is weak alone (9e-05) and gone beside p-tau217 by itself (.19), while a random group of about that size keeps it 97
times in 100. Asked after the result (login node, FreeSurfer's volumes, totals only: `login325.py late`, `late.txt`): the 86 people with a biomarker one
to two years from the scan, for 64 of them the blood, are more often ill (MCI or AD 62%, the others 44%), have more NfL (+.42 against -.08 SD) and a link
to shrinkage about twice as strong (temporal cortex r -.40 against -.18, hippocampus -.41 against -.25). Of 200 random groups of 424 only 1% to 4% have a link as
weak as the 424. Going from one year to two brought in more people, and different ones. Tau PET does not depend on them (-.36 against -.33).

**Beside the rules**

- *p-tau217 carries both.* Beside tau PET alone it keeps its link (1e-05), beside NfL alone too (2e-05), beside both little is left (.029), with GFAP as well
  nothing sure (.07). A link of its own worth 10% of what is left would have been found 5 to 7 times in 10.
- *GFAP is not settled either.* With body mass adjusted for, which thins the blood markers, its link comes back to .019 (perhaps direct).
- *Here training matters.* The same networks untrained show no direct link (tau PET .65, NfL .10), plain components only NfL's, weakly (tau PET .38, NfL .036).
  Not a test of the difference; in stage 324 plain components did as well for tau. The components keep their natural proportions here (only whole regions are scaled), so
  the scaling that held them back in stage 317 plays no part.
- *FreeSurfer's volumes* read tau PET far better (r .48 alone, .31 beside all others; 2e-08; in ten regions), NfL .019. Whoever only wants tau's link should use them.
- *Amyloid PET keeps a link to FreeSurfer's volumes (1e-04), but the wrong way round for damage:* more amyloid goes with slightly larger areas (66 of 80
  volumes; most of all the cerebellar cortex, +.20 and +.19, the area the amyloid scale is measured against); without the four cerebellar volumes .010. Tau PET goes
  with smaller ones (67 of 80). A plain reason is how PET reads thin tissue, as in stage 324.

**What it says.** Among six biomarkers that all move together, tau PET is the one with a firm link of its own to what the regional codes hold, and it also links
to cognition beside the brain. Amyloid's link goes through tau, as in stage 324, now with p-tau217, NfL and GFAP in the graph too. NfL may be a second, separate one (nerve
damage from any cause), but that rests on the people measured later. **Not proof of cause, and no direction:** damage may raise NfL, and something not
measured may move both.

**Expected against found:** tau PET direct (65%): yes. NfL direct (55%): yes. p-tau217 explained by tau PET (45%): no, tau PET alone does not take it away; cannot
tell (15%). GFAP explained (33%): yes. Amyloid PET no link even alone (73%): no, a weak one that tau PET explains (15%). Aβ42/40 no link (88%): yes. Tau PET named in a
temporal region (60%): no region named. Cognition as expected; p-tau217 (20%) perhaps. Four known links (80%): yes.

**Counted a second way** (`recount325.py` and `login325.py`, written apart from the scorer; report in `recount.txt`): the same 14 words from the raw p values; the same people from the tables (standard library, login
node); 1,120 tests between biomarkers, APOE4 and cognition equal to .0002 in log10 p; FreeSurfer's brain test, 335 sets by numerical integration, within 0.7% of p.
The codes' own row was recounted only on made-up people. Picture: `graph.png` (numbers in `graph.csv`).

**Would PC itself give the same links?** (23 Dec, 13:13; the user: "was this run using a causal discovery tool like PC?"; `pc325.py`, `pc.txt`.) The scorer is our own code: PC's kind of
test, over every set of the others instead of the sets PC picks, and without PC's arrows. causal-learn's own PC search, run on the p values the job saved, keeps the same 14 of 36 links
at .01 in each of the three networks (to the brain: tau PET, NfL, cognition). At .05 the same in two networks and two more in the third (APOE4 and cognition, each with p-tau217). Cognition may not explain a link in either.
For the regions one at a time only the p alone and the largest p were saved; their tests are worked out again below.

**PC on single regions** (23 Dec, 16:08; the user: "run PC on the single regions too"; `pcregions325.py`, reports `pcregions.txt` and `pcregions.json`, picture `regions_pc.png`). No job: the login node gave correlations over
people (`login325.py codes`, 17 seconds, `codes.json`), and the tests of graph325.py were worked out again from them. Cutoffs .01 and .05; a link counts when 2 of the 3 networks keep it.

*One region at a time in the brain's place.* Regions PC leaves linked; after the +, those that only the looser cutoff adds:

| | tau PET | NfL |
|---|---|---|
| T1 | g02, g15 + g01, g03, g04, g07, g10 | g03, g12, g13 + g02, g07, g08, g09, g10, g11 |
| FLAIR | g03 + g01, g02, g04, g15 | g02, g03, g13 + g00, g05, g07, g10, g12, g15 |
| FreeSurfer's volumes | g00 to g04, g06, g09 to g12, g15 + g08 | g10 + g03, g12 |
| T1, the 424 people within one year | none + g01, g03, g15 | none, at either cutoff |

- PC tries fewer sets than the rule above, so it keeps a few more regions with T1 (tau PET 2 instead of 0, NfL 3 instead of 1; at .05 7 and 9 instead of 5 and 6). It is no looser for it: of 320 made-up studies without a link
  to the region, PC leaves one in 0.0% (tau PET) and 0.3% (NfL) at .01, and in 1.6% at .05, a quarter of a region out of 16.
- *Firmest for tau PET:* g01, g03 and g15 (left upper parietal, left front, left back top), kept at .05 in all four rows. Left against right was not tested, and the volumes link both sides.
- *NfL's regions rest on the 86 people measured later* (looked at after the first results). One year's people keep 1.3 regions a network at .05; random groups of 424 keep 6.4 (nine in ten 3 to 10), none of 42 as few. Tau PET's drop (6.3 to 3.3) is what
  fewer people give (4.9, nine in ten 2 to 8). The random groups were drawn from the correlations, taking the values as normal.
- The other biomarkers and APOE4 keep no region at .01 with the codes. Cognition keeps nearly every region.

*All 16 regions as nodes of one graph* (a link is tested beside at most three others, as in stage 320): no region keeps a link to tau PET or NfL in more than one network, T1 or FLAIR, at .01 or .05. About 100 of the 120 pairs of
regions are linked: they are alike, and each is explained by others. That is not "no link": with the brain as one node PC keeps both. Cognition keeps g09 (FLAIR 3 of 3 networks at .01, T1 1 of 3 and 2 of 3 at .05), as in stages 320 and 322.

*Checks:* 160 region graphs give back the job's p values (within .0002 in log10 p, its rounding). A second PC written apart from the package (`checkpc325.py`) gives the same graphs (96 of 96 one region at a time, 3 of 3 with all regions). The
wide tests equal plain regressions. `login325.py` without an argument still gives `direct.json` byte for byte.
