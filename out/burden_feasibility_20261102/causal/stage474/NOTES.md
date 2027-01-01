# Stage 474: can the T1 and FLAIR codes agree better without losing anatomy? Results

Read 30 Dec 2026, 15:55 GMT. Rules: `RULES.md` (frozen 15:32 GMT, before any code of the stage was made) and `RULES_STEPS.md` (15:39 GMT, before any result was opened). Saved 2 mm networks, lab PC, nothing trained, no cluster job.
**Gates pass:** stage 471's six kinds (both old agreement numbers, reading) and the cluster's readings come out again. `recount474.py` and `recount474b.py` (own code, another reader) agree with every main number. Group numbers only.
Files: `results/answer.txt` (rules), `steps.txt`, and, looked at after the results and described only, `more.txt`, `extra.txt`, `rescans.txt`, `number_by_number.json`, `quoted.json`, `count.json`.

## Answers by the rules

Agreement here = share of one scan's code that a line guesses from the other's, the line fitted on new people only, so it is lower than the .68 / .54 / .46 quoted for the paper.

**Part 1. Small matches answered by the OTHER scan (415) against by the own scan (420): not better aligned.** Agreement -.007 [-.013, -.001], with 64 directions -.032, as quoted -.067; reading -.010 [-.018, -.001]: BETTER ALIGNED NO; CAN'T TELL on the cost. (I had expected +.03 to +.06.)

**Part 2. A finished code can be aligned afterwards, without labels** ("there and back": a line T1 to FLAIR, a line back, each direction multiplied by its squared agreement).

| small + big (420), three copies | agreement (new people) | as quoted for the paper | number by number | reading, both scans |
|---|---|---|---|---|
| usual network (333), untouched | .605 | .676 | .82 | .266 |
| untouched | .435 | .540 | .65 | .321 |
| a quarter trip | .588 | .656 | .74 | .316 |
| half a trip | .666 | .717 | .79 | .309 |
| one trip | .747 | .782 | .83 | .298 |

- **Q1 YES.** At the usual network's agreement small + big reads .314, the usual network .266: +.048 [.041, .057], three of three. The other-scan version: YES, +.033 [.023, .045].
- **Q2 NO COST THAT COUNTS** at that point: -.007 [-.010, -.004]. (Other-scan version: CAN'T TELL, -.012.) One full trip costs -.023 [-.030, -.017].
- **Q3 NO DIFFERENCE.** Turning down a code's faint directions WITHOUT looking at the other scan (`loud`) does nearly the same: .310 against .314 (+.004 [.002, .006]). Cutting directions off is worse (.297 by agreement, .290 by strength).

## What it means

1. **The agreement number is easy to raise**, so it says little alone. With one trip an UNTRAINED network goes from .126 to .68 (as quoted), and reads .134. Always show it beside the reading. What the step cannot raise is how much is shared: the 64-direction agreement of small + big stays at .43 (usual .51), and the sum of squared correlations over pairs of directions in new people (any turning up or down leaves it as it is) is 85 for the usual network, 72 small + big, 66 small only, 57 autoencoder + small, 49 autoencoders, 18 untrained; fine detail 99, tuned contrastive 100.
2. **The match in training adds nothing once this step is used.** At the same agreement small + big and small matches only read the same: +.001 [-.003, .004] at .605, -.002 [-.007, .002] at .70. The match alone reads .265 at .605. So a stronger big match in training is not worth its hours; I did not propose one. A direct pull was not tested; I expect the same.
3. **Contrastive keeps its lead over the matched autoencoder** at the same agreement: small + big minus autoencoder + small +.020 [.014, .028] at .605, +.017 [.009, .026] at .70, three of three.
4. **During training agreement falls while reading rises** (small + big, steps 4,000 to 20,000: .542 to .435; reading .301 to .321). Stopping early is worse than the step. The usual network learns its training people by heart: agreement .93 in them, .61 in new people. In small + big the two are level (.45, .44) with all numbers, not with 64 directions (.63, .41).
5. **The step also steadies the code** (`rescans.txt`; volunteers no network and no step has seen; squared distances): other scanner .275 to .166 (usual .152), moving .436 to .314 (usual .230), smaller in every volunteer. Not compared with `loud`.
6. **A reader learned on one scan type works on the other** after one trip: learned on FLAIR, used on T1 .291 (T1's own reader .298; before .267 against .310); learned on T1, used on FLAIR .266 (FLAIR's own .266; before .249 against .275).
7. **What is muted is not lost if it is kept beside the code:** both parts together .320 (-.001 [-.002, .001]). Lesion load falls most in one trip (.790 to .735; usual .644), then thickness (.202 to .177; usual .143).

**Fine detail (418 L2) with one trip** is above the usual network in all three: agreement +.035 [.026, .045], 64 directions +.023 [.009, .038], reading +.037 [.029, .046], three of three. But number by number .80 (usual .82), it is no better than small + big at the same agreement (-.007 [-.017, .002] at .605), and moved scans cost this network .09 of its reading (stage 418, style out).

**A lead, found after looking:** the usual network's code with its left-over part beside it as a second block of equal weight reads +.021 [.016, .027] more (.287). Its faint directions hold anatomy the reader does not reach. Small + big gains nothing that way.

## Every network as it is

| three copies (one where said) | as quoted for the paper | new people only | 64 directions | number by number | reading, both scans |
|---|---|---|---|---|---|
| usual contrastive (333) | .676 | .605 | .513 | .82 | .266 |
| small + big, own scan answers (420) | .540 | .435 | .413 | .65 | .321 |
| usual + shared part of its fine detail (418, attempt 25, one copy) | .533 | .392 | .510 | .70 | .319 |
| tuned contrastive (404) | .517 | .432 | .480 | .75 | .283 |
| ordinary autoencoder (344) | .516 | .392 | .281 | - | .247 |
| usual + own fine detail (418 L2) | .475 | .346 | .471 | .66 | .320 |
| small + big, other scan answers (415) | .473 | .428 | .380 | .63 | .311 |
| small only (462) | .463 | .338 | .306 | - | .320 |
| autoencoder + small (462) | .457 | .328 | .293 | - | .298 |
| tuned autoencoder (353) | .278 | .167 | .246 | - | .238 |
| usual + other scan's fine detail (418, attempt 24, one copy) | .213 | .187 | .293 | .53 | .293 |
| untrained | .126 | .091 | .119 | .37 | .139 |

Asking a code for the OTHER scan's detail never aligned the codes better.

Picture of how the "shared part of its fine detail" network is trained (drawn for Natalia, 30 Dec, 16:29 GMT, checked against stage 418's `l9/aim418.py` and `shared418.py`): `../stage471/diagram/shared-detail-network.pdf`, made by `shared_detail.py` there. Each code's answer is worked out from its own scan by the fixed line; the other scan is not used for it.

Technical version (30 Dec, 16:45 GMT, for Natalia): `../stage471/diagram/shared-detail-network-technical.pdf`, made by `shared_detail_ml.py` and `render_ml.sh`. `check_shared_detail.py` runs the training code itself on made-up volumes: total loss, targets, gradients and sizes are as drawn. From stage 418's saved curves (`l9/back/1242.json`, one copy, held-out people): everyone matched at step 1,250; effective rank at the end 74.6 / 74.1 (T1 / FLAIR) against 47.8 / 46.6 for the usual network.

## Limits

- Straight lines only. The step mutes everything one scan shows alone, also real disease.
- The measures are FreeSurfer's, made from T1. The same 272 people have judged many stages. 2 mm, whole brain, ADNI.
- `loud` borrows its penalty from the paired lines, but any strength along its path is allowed, so this matters little.
- Bias left in a study, AMIGO and 1 mm are not tested. AMIGO is offered to Natalia (30 Dec, 16:13 GMT).
- For the paper: 64 directions (.547 / .443 / .339 / .302, stage 471) is the safer agreement number, because turning directions down does not raise it.
- The codes and the networks of the earlier steps were deleted from the lab PC after reading (30 Dec, 16:15 GMT). `align474.py codes`, `steps474.py fetch` and `codes` make them again.
