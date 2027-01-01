# How much of a code is about the scan: definitions for the table

Group numbers only. Nothing was trained or run again for this file. It covers the third part of stage 471 (30 Dec 2026), and since 15:10 GMT also how well T1's and FLAIR's codes agree (section 6).

**What to lean on.** The big match asks for the same code from a person's T1 and FLAIR scans. It does not ask the network to ignore the scanner. So the agreement between the two codes (section 6) is the main evidence, and the scanner and movement rows below are a side note.

| | Ordinary autoencoder | Usual contrastive | Small matches only | Small + big match |
|---|---|---|---|---|
| Part of the code that only one scan shows | .571 | .430 | .568 | .493 |
| Code change on another scanner (squared distance) | .282 | .152 | .335 | .275 |
| Code change when the person moves (squared distance) | .272 | .230 | .559 | .436 |
| Scanner maker told right (chance .33) | .823 | .882 | .946 | .962 |

**Two corrections to what I posted at 14:42 GMT**

1. The two "code change" rows are shares of the **squared** distance between two people. I had written "distance". Section 1 gives both.
2. The first row is not a clean measure of scan information. It also goes up when a network learns its training people by heart (section 5). Among the rows of this table, please trust the two "code change" rows more than the first row.

## 1. How the rows are computed

All rows use saved 2 mm networks. Each scan gives one code of 512 numbers, and T1 and FLAIR have their own codes. There are six kinds of network with three copies each (seeds 42, 1, 2), so 18 networks.

**Part of the code that only one scan shows** = 1 − R²(from the other scan) / R²(from the same scan)

- **People:** the 272 ADNI people that no network trained on. Ten folds inside these 272. Each person is predicted by a map fitted on the other nine folds.
- **What is predicted:** the 64 strongest directions (principal components) of a network's code. They are found in the nine fitted folds, on numbers scaled to equal spread, and each direction is made equally large.
- **From what:** the codes of the 17 other networks side by side, once from the person's other scan and once from the same scan. The other two copies of the same kind are among the 17.
- **Method:** ridge regression. The penalty is chosen for each direction by leaving one person out within the fitted folds.
- **Averages:** R² pools the 272 people and 64 directions. T1 and FLAIR are averaged, then the ratio is taken, then the three copies are averaged.
- **Noise:** there is no correction for noise, and no chance level is taken off. Dividing by R² from the same scan removes what the other networks can't predict from that scan either.
- **R² behind it (other scan / same scan):** autoencoder .346 / .808, usual contrastive .444 / .778, small only .377 / .874, small + big .455 / .897.

**Code change on another scanner, and when the person moves**

- **Measure:** the squared distance between the codes of two scans of the same volunteer, divided by the mean squared distance between two different ADNI people. A value of 1 means the second scan is as far away as another person's.
- **Scaling:** each of the 512 numbers is divided by its spread among the 272 ADNI people, so all count alike.
- **Average, not median:** first over a volunteer's scan pairs, then over volunteers, then over T1 and FLAIR (scanners only), then over the three copies.
- **Scanners:** 20 volunteers of ON-Harmony (ds004712), each on 6 of 8 scanners, first session only. That is 15 pairs each and 300 pairs for each scan type.
- **Movement:** 147 volunteers of MR-ART (ds004173), T1 only. One pair each: lying still against strong movement.
- **People:** no network has seen these volunteers. They are not ADNI people, but the yardstick is the spread between ADNI people.

| | Autoencoder | Usual contrastive | Small only | Small + big |
|---|---|---|---|---|
| Scanners, squared (the table) | .282 | .152 | .335 | .275 |
| Scanners, plain distance (square root) | .53 | .39 | .58 | .52 |
| Scanners, median volunteer, squared | .245 | .138 | .295 | .242 |
| Movement, squared (the table) | .272 | .230 | .559 | .436 |
| Movement, plain distance (square root) | .52 | .48 | .75 | .66 |
| Movement, median volunteer, squared | .226 | .173 | .458 | .349 |

**Scanner maker:** logistic regression names Siemens (191 people), Philips (41) or GE (40) from one scan's code. Five folds inside the 272, with the penalty chosen inside each fitted part. The score is the mean share told right over the three makers, averaged over the T1 and the FLAIR code. With shuffled labels it was .27 to .36. T1 and FLAIR come from the same scanner model in all 982 people that we read.

## 2. Intervals and copies

95% intervals from 1,000 draws. Each draw picks the people (or volunteers) and the three copies again, the same ones in both arms.

| Difference | Row | Mean [95%] | Copies 42, 1, 2 |
|---|---|---|---|
| Small + big minus small only | only one scan shows | −.076 [−.084, −.068] | −.082, −.072, −.074 |
| | other scanner | −.060 [−.071, −.050] | −.062, −.058, −.060 |
| | moving | −.123 [−.144, −.103] | −.115, −.117, −.135 |
| Usual contrastive minus autoencoder | only one scan shows | −.142 [−.154, −.128] | −.138, −.146, −.140 |
| | other scanner | −.130 [−.158, −.104] | −.128, −.133, −.130 |
| | moving | −.042 [−.058, −.027] | −.036, −.054, −.035 |

**Volunteers with a smaller change** (mean of the three copies)

- With the big match against without it: 20 of 20 on other scanners, for T1 and for FLAIR, and 147 of 147 when moving.
- Usual contrastive against the autoencoder: 20 of 20 for T1 and for FLAIR, and 125 of 147.

**The first row counted in other ways.** The levels change, the order within each pair does not.

| | Autoencoder | Usual contrastive | Small only | Small + big |
|---|---|---|---|---|
| 64 directions, inside the 272 (the table) | .571 | .430 | .568 | .493 |
| All 512 numbers, inside the 272 | .405 | .300 | .455 | .383 |
| 64 directions, fitted on 710 training people | .447 | .291 | .463 | .388 |
| All 512 numbers, fitted on 710 training people | .369 | .258 | .447 | .374 |
| 32 directions, separate code, other folds | .398 | .248 | .441 | .334 |

## 3. Which networks

| Name | Stage | What it is |
|---|---|---|
| Usual contrastive | 333 | One match of the whole brain, T1 with FLAIR. 20,000 steps. |
| Ordinary autoencoder | 344 | The same job with only the loss changed. |
| Small matches only | 462 | 256 small matches with a second, moved look at the same scan. |
| Small + big match | 420 | The same small matches plus the T1–FLAIR match. |

**Neither the autoencoder nor the usual contrastive network is the tuned one.** The tuned autoencoder is stage 353 and the tuned contrastive network is stage 404. These rows were not measured for them.

The nearest result for the tuned autoencoder is in stage 439: the false shift of the 253 brain readings, in units of the measures' own spread. There the usual contrastive network and the tuned autoencoder are **level**: movement .216 and .215, scanners .225 and .222. So please don't write that contrastive codes depend less on the scan than autoencoders in general.

## 4. Status: described only

"Exploratory" is right. The rules were frozen before these results (30 Dec, 14:32 GMT), but after the first two parts were known, and they set no pass or fail.

They did state what I expected. The first three rows went that way. The scanner maker did not: I expected the match to make it harder to tell.

The recount with separate code, the medians and the volunteer counts were added after the results.

## 5. Limits

- **Learning by heart raises the first row.** Stage 420 found this with a similar check. A network that learned its training people by heart fills its code with odd mixtures of the scan, and on new people only the same scan can predict those.
  - **Usual contrastive against the autoencoder:** the difference holds on training people too. In stage 420's version the part was .01 against .29 on training people, and .12 against .26 on new people.
  - **Small + big against small only:** not checked on training people.
  - The two "code change" rows don't predict one code from another. They show how much a new person's code changes with the scan, whatever the reason.
- **What only one scan shows can be real disease,** such as white matter damage on FLAIR.
- **Contrastive + small matches against the autoencoder + the same small matches:** please don't quote the "code change" rows for this pair. The order depends on how distance is measured: scanners .275 against .332 with each number scaled alike, but .268 against .275 without scaling, and movement .429 against .407. The first row gives .493 against .561, with the limit above.
- **Only 20 volunteers** were scanned on several scanners, and the movement test is T1 only.

## 6. Agreement between a person's T1 and FLAIR codes (added 15:10 GMT, from saved numbers)

| | Usual contrastive | Small + big match | Ordinary autoencoder | Small matches only | Autoencoder + small matches | Untrained |
|---|---|---|---|---|---|---|
| A. Share of FLAIR's code that T1's code predicts, all 512 numbers | .676 | .540 | .516 | .463 | .457 | .126 |
| B. The same for the 64 strongest directions, both ways | .547 | .443 | .302 | .339 | .316 | .132 |
| C. FLAIR code found from the T1 code, among 272 people | 100% | 100% | 98.7% | 96.3% | 97.2% | 58.8% |

**A (.68 / .54 / .46)**

- **Direction:** T1's code predicts FLAIR's code. One direction only.
- **Method:** one ridge regression from T1's 512 numbers to FLAIR's 512 numbers, each number scaled to equal spread. The penalty is chosen for each FLAIR number by leaving one person out.
- **People:** the regression is fitted on 710 ADNI people whom the networks were trained on, and scored on the 272 ADNI people that no network saw.
- **Score:** R² pooled over the 272 people and 512 numbers, then the mean of the three copies. There is no correction for noise.
- **Copies 42, 1, 2:** usual contrastive .671 .682 .675. Small + big .541 .540 .540. Small only .462 .460 .467. Autoencoder .521 .506 .520.
- **Small + big minus small only:** +.077 (copies +.079, +.080, +.073).
- **Small + big minus usual contrastive:** −.135 (copies −.130, −.142, −.135).
- **Usual contrastive minus autoencoder:** +.160 (copies +.149, +.176, +.155).
- No interval over people was saved for A.

**B, the version with intervals**

- The 64 strongest directions of a code, each made equally large, predicted from the same network's code of the other scan. T1 to FLAIR and FLAIR to T1 are averaged. The regression is fitted and scored inside the 272 new people, in ten folds.
- 95% intervals: usual contrastive [.534, .559], small + big [.429, .457], autoencoder [.286, .318], small only [.325, .352].
- **Small + big minus small only:** +.105 [.097, .112] (copies +.105, +.108, +.101).
- **Usual contrastive minus autoencoder:** +.245 [.227, .261] (copies +.230, +.252, +.252).
- **Small + big minus usual contrastive:** −.103 (copies −.100, −.100, −.110). No interval was saved.

**C (100% against 96%)**

- The regression of A comes first. It turns a person's T1 code into a guess of their FLAIR code. The guess is then compared (cosine) with the real FLAIR codes of all 272 new people, and counts as right if the person's own is the closest. Chance is 1 in 272.
- People found, of 272: usual contrastive and small + big 272 in every copy. Small only 267, 260, 259. Autoencoder 269, 267, 269.

**The autoencoder (stage 344)** was in the same run, so its numbers are not added later. **Its place depends on the version:** in A it is just below small + big and above small only, in B it is the lowest of the trained networks. A is ruled by a code's few strongest directions, such as brain size, which two scans share easily. B gives 64 directions the same weight. (That reason is my reading, not a test.)

**What holds in both versions:** the usual contrastive network agrees most, the big match raises the agreement of the small-match network, and small + big stays below the usual contrastive network.

**Limits**

- Described only. No pass or fail was set. Asked for after the first part of stage 471 was known.
- In A and C the regression is fitted on people the networks were trained on. If a network learned those people by heart, A can come out too low for new people. B does not have this problem.
- High agreement alone is not a goal. A code can agree perfectly by dropping anatomy.
- The tuned autoencoder (353) and the tuned contrastive network (404) were not measured.
- An older measure points the same way: the likeness of the T1 and FLAIR codes among the 272 (debiased CKA, stage 411, six copies) is .83 for usual contrastive, .71 for the autoencoder and .55 untrained.
