# Stage 433: the newer networks on the causal graph test, and on blood markers and tau PET

Rules: `RULES.md` (frozen 29 Dec 2026, 13:19 GMT; `frozen_at.txt`), `AMENDMENT.md` (13:26). Results opened 13:45 GMT. No training; two processor jobs (`burden-s433-graph`, `burden-s433-read2`), about 25 minutes. All gates pass.
Approved by Natalia, 29 Dec 2026, 12:45 GMT ("Yes"). R2 and F1 are written .xx; intervals are 95%.

## In short

1. **Graph:** the two additions help both kinds of network, and the autoencoder more. With the same addition in both, contrastive and autoencoder give equally good graphs (gaps -.007 and -.001).
2. **Blood markers and tau PET:** with the same addition in both, no clear difference either (+.011 and +.005). The additions raise the contrastive network's readings by .03 to .04; for the autoencoder the rise (.016, .018) can't be told from none.
3. **Links beyond age and sex:** only the networks with small matches show links with p-tau217, NfL and entorhinal tau that hold with site and scan settings taken out. That is so for contrastive and autoencoder alike.

## A. Causal graph (F1; measured values .934; codes with shuffled people .004 and .010)

| network | both scans | one scan |
|---|---|---|
| contrastive | .584 [.517, .652] | .587 |
| autoencoder | .526 [.460, .592] | .408 |
| contrastive + fine detail | .682 [.627, .738] | .658 |
| autoencoder + fine detail | .690 [.638, .742] | .638 |
| contrastive + small matches, own scan | .641 [.580, .701] | .592 |
| autoencoder + small matches, own scan | .642 [.575, .709] | .572 |
| contrastive + small matches, other scan | .648 [.583, .712] | .599 |
| *1 mm, described:* contrastive | .622 | .615 |
| autoencoder | .535 | .437 |
| contrastive + small matches, other scan | .657 | .632 |
| 16 regions | .635 | .622 |

| main comparison | both scans | word | one scan (second reading) |
|---|---|---|---|
| contrastive - autoencoder, fine detail in both | -.007 [-.034, .019] | no clear difference | +.020 [-.004, .043] |
| contrastive - autoencoder, small matches (own scan) in both | -.001 [-.038, .035] | no clear difference | +.020 [-.012, .051] |
| autoencoder + fine detail - autoencoder | +.164 [.102, .225] | REAL DIFFERENCE | +.230 [.182, .279] |
| autoencoder + small matches - autoencoder | +.116 [.063, .170] | REAL DIFFERENCE | +.164 [.120, .208] |

With people and seeds drawn again together the two real differences stay ([.098, .229], [.060, .172]). Described: contrastive - autoencoder without additions +.058 [.004, .113], with seeds drawn too [-.023, .139]; one scan +.179. The interval doesn't cover the draw of the 400 studies or the choice of seven measures.

## B1. How well each marker is read (R2; reader fitted on everyone with the marker, scored on people no network saw; both scans)

People: p-tau217 and Abeta42/40 831 (238 scored), NfL 607 (177), tau PET 607 (175).

| network | p-tau217 | Abeta42/40 | NfL | tau, entorhinal | tau, meta-temporal | mean | mean beyond age and sex |
|---|---|---|---|---|---|---|---|
| contrastive | .189 | .035 | .288 | .170 | .177 | .172 | .069 |
| autoencoder | .188 | .037 | .289 | .192 | .213 | .184 | .093 |
| contrastive + fine detail | .266 | .050 | .324 | .210 | .203 | .211 | .107 |
| autoencoder + fine detail | .265 | .041 | .298 | .191 | .201 | .199 | .103 |
| contrastive + small matches, own | .248 | .039 | .328 | .207 | .210 | .206 | .109 |
| autoencoder + small matches, own | .233 | .046 | .325 | .199 | .204 | .202 | .104 |
| contrastive + small matches, other | .230 | .042 | .333 | .201 | .217 | .205 | .106 |
| age and sex alone | .124 | .035 | .244 | .049 | .050 | .101 | - |
| *1 mm:* contrastive | .193 | .024 | .293 | .188 | .184 | .177 | .074 |
| autoencoder | .177 | .032 | .289 | .186 | .204 | .178 | .085 |
| contrastive + small matches, other | .246 | .039 | .359 | .221 | .229 | .219 | .119 |
| 16 regions | .245 | .048 | .354 | .205 | .223 | .215 | .117 |

FreeSurfer's 253 measures, in the 130 to 156 scored people who have them: .188, .035, .374, .338, .338, mean .255; the seven 2 mm networks there .131 to .194, 1 mm with small matches .209. No test of that gap was planned.

| pair (mean of the five) | gap | word | found 4 times in 5 | fitted on unseen people only |
|---|---|---|---|---|
| contrastive - autoencoder, fine detail in both | +.011 [-.006, .028] | CAN'T TELL | .024 | +.010 [-.011, .031] |
| contrastive - autoencoder, small matches in both | +.005 [-.014, .022] | CAN'T TELL | .026 | +.017 [-.005, .038] |
| autoencoder + fine detail - autoencoder | +.016 [-.024, .054] | CAN'T TELL | .056 | **-.021** [-.056, .015] |
| autoencoder + small matches - autoencoder | +.018 [-.004, .039] | CAN'T TELL | .031 | +.015 [-.010, .041] |
| contrastive - autoencoder | -.012 [-.040, .015] | CAN'T TELL | .040 | -.029 [-.066, .006] |
| contrastive + fine detail - contrastive | +.039 [.004, .072] | REAL DIFFERENCE | .048 | +.019 [-.008, .046] |
| contrastive + small matches, own - contrastive | +.035 [.006, .062] | REAL DIFFERENCE | .039 | +.061 [.027, .096] |
| contrastive + small matches, other - contrastive | +.033 [.005, .060] | REAL DIFFERENCE | .038 | +.056 [.026, .088] |

Single markers with a star (99% interval): p-tau217, fine detail against the same network without it, contrastive +.077 and autoencoder +.076. One order turns round when the reader is fitted on unseen people only: autoencoder + fine detail against autoencoder. The gain of fine detail in contrastive isn't shown there either (beyond age and sex -.000), so it leans on a reader fitted mostly on training people; the gain of small matches is shown both ways.
With age, sex, site and scan settings in the model, the usual contrastive code adds .032 [.004, .063] less than the autoencoder's (not a main reading); the two like-for-like pairs stay level (-.002, +.006).

## B2. Links beyond age and sex (only people no network saw; Holm over 35 tests; corrected p, both scans)

| network | p-tau217 | NfL | tau, entorhinal | tau, meta-temporal | with site AND settings |
|---|---|---|---|---|---|
| contrastive | .33 | .70 | .33 | .67 | none |
| autoencoder | .33 | .33 | .22 | .30 | none |
| contrastive + fine detail | .14 | .57 | **.035** | .42 | none |
| autoencoder + fine detail | .12 | .33 | .058 | .33 | none |
| contrastive + small matches, own | **.012** | **.038** | **.007** | **.046** | all four |
| autoencoder + small matches, own | **.014** | **.038** | **.015** | .10 | all four |
| contrastive + small matches, other | **.010** | **.013** | **.023** | .095 | all four |

Abeta42/40: no network (.42 at best). With site alone: p-tau217, NfL and entorhinal tau stay for the three small-match networks. With settings alone, and with both: all four markers. The test is weak: a planted link spread over the code as the code spreads people must be .32 to .8 of the marker's leftover to be found 4 times in 5. "Not linked" is therefore never "no link", and that one network is linked and another is not is not a tested difference between them.

## C. The marker as one more node (described; agreement with FreeSurfer's graph, not accuracy)

Share of 400 subsets (unseen people with FreeSurfer, 130 to 156) with a link from the marker to the hippocampus:

| | p-tau217 | NfL | tau, entorhinal | tau, meta-temporal |
|---|---|---|---|---|
| FreeSurfer values | .91 (and thalamus .98) | 1.00 (ventricle .50) | 1.00 (entorhinal thickness .40) | 1.00 |
| contrastive | .26 | .56 | .08 | .01 |
| autoencoder | .32 | .41 | .74 | .31 |
| contrastive + fine detail | .14 | .95 | .99 | .95 |
| autoencoder + fine detail | .08 | .98 | 1.00 | .98 |
| contrastive + small matches, own | .14 | .76 | .67 | .27 |
| autoencoder + small matches, own | .48 | .85 | .49 | .22 |
| contrastive + small matches, other | .14 | .71 | .51 | .07 |

Abeta42/40 has no steady link. With everyone (networks saw most of them) p-tau217 goes with the hippocampus in .93 to 1.00 for all networks. FreeSurfer's links to the thalamus and to entorhinal thickness are never found again by a code in more than .22 and .11 of the subsets. The codes hold no regions, so this doesn't say where in the brain.

## Checks

Saved graph scores of c, e, q, w and the measured values: difference 0. Shuffled markers: mean R2 -.019 to -.001 in every setting; smallest ridge penalty in at most .2% of fits. Numbers of people equal stage 322's. `again433.py` (second program): R2 the same to 1e-15, the same eight words, the same links (p values within .021, different shuffles). No subject ID in what came back; answers kept a person stay in `adni/stage433/` on the cluster.

## Departures from the plan

1. **Amendment 1**, before any score was opened: with scan settings in the model one person alone told two rare settings apart and the job stopped at its guard. 1 to 3 of 24 to 76 label columns are left out in the readings with settings (none with site alone). Main readings and link tests don't use it.
2. The planned 1/group-size repair isn't needed: groups are in the model and count in the leave-one-out error (stage 384's repair).
3. Before the freeze, after the trial on made-up people: 5,000 draws instead of 1,000, larger planted links, and a rule for a word that hangs on the luck of the draws.

## Against what was expected

Right: additions well above the autoencoder (+.164, +.116); no clear difference in the like-for-like pairs; Abeta42/40 not linked. Wrong: the graph gaps between like-for-like networks are 0, not +.02 to +.03; contrastive isn't ahead on the markers (-.012, expected +.02); links with site and settings taken out were expected to go, and stayed.

## What it means, and doesn't

- The contrastive lead on the graph test belongs to the plain networks. It isn't there when the autoencoder gets the same addition. In the small-match pair the autoencoder's addition is itself contrastive learning; fine detail is not, and closes the gap as well.
- "No clear difference" isn't "the same": the marker readings still allow a contrastive lead of up to .03 and an autoencoder lead of up to .014.
- The same 272 people judged earlier stages, and both additions were kept because they read well in them.

Files: `back/result.txt`, `back/result.json`, `back/again.json`, `back/record.json` (files, checksums, steps, seeds), `back/people.json`; programs `bio433.py`, `again433.py`, `job433.sh`.

## Added for the figures, 29 Dec 2026, about 13:58 GMT (described only)

Natalia, 13:52 GMT: "Can I see the graphs for these". `figures433.py` collects the saved numbers (`figures433.json`); `links433.py` (job `burden-s433-links`, processor only) redraws the same graphs from the saved readings and counts the links that weren't kept (`back/figures_links.json`). All saved scores and shares come out again, difference 0.
False links are rare for every measure (at most .033 of the studies), so the gaps in F1 come from true links that are missed. Every code links the ventricle to the thalamus in all repeats of the marker graphs, FreeSurfer's values in .14 to .56: readings from one code share errors, so extra links among measures are expected.
