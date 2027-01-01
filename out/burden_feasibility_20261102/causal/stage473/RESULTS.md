# One direction removes most of the shared movement error

All three 2 mm models improved on unseen volunteers. One learned direction in T1 reduced the false anatomical change shared across people by **88–89%** under strong movement. Eight learned directions in each of T1 and FLAIR reduced it by **62–64%** across scanners. Random directions had almost no effect. The contrastive model kept its anatomical advantage. Simulated bias rose slightly for every model.

## How much did the same person's predictions change?

A shared error is the average change in predicted anatomy across people exposed to the same scan change. It is measured in standard deviations of the predictions across the 272 held-out ADNI people. A correction removes the contribution of individual noise to the squared mean. Lower is better. Each row averages three training seeds. The interval in the last column resamples volunteers and seeds.

| Change | Model | Intact | Random | Random with equal variance removed | Learned | Drop from intact [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Movement, 1 | Contrastive | .618 | .618 | .607 | .075 | 87.9% [84.8, 90.9] |
| | Local only | .665 | .665 | .645 | .076 | 88.6% [86.1, 91.3] |
| | Autoencoder | .662 | .662 | .640 | .082 | 87.6% [84.6, 90.4] |
| Scanner, 8 | Contrastive | .592 | .591 | .576 | .213 | 63.9% [60.6, 67.2] |
| | Local only | .646 | .646 | .628 | .230 | 64.3% [60.7, 68.1] |
| | Autoencoder | .621 | .621 | .599 | .234 | 62.3% [57.9, 66.3] |

Each learned result beat all 32 ordinary random sets and all 32 sets matched for variance removed. The second control was added after seeing that eight learned directions removed 8–11% of variation between people, compared with 1.6% for eight random directions. It randomly flips signs in the principal axes of the training codes.

**Individual errors remain.** The root mean square change in a person's predictions fell by 46–47% for movement and 39–42% for scanner. The normalized squared distance between the original and repeat codes fell by 56–61% and 37–41%, respectively. These are separate from the shared error. The two changes were tested separately.

## What did it cost?

R² is the share of variation explained in people held out from each fit. Independent anatomy is the part of each of 253 measures left after subtracting five common patterns. The faintest 64 form a prespecified subset. This table uses both scans and the original nonlinear reader for anatomy. In the movement test only T1 was altered. Δ means learned minus intact. Positive bias changes are worse.

| Change | Model | Independent R² before → after | Δ faint R² | Δ whole R² | Δ simulated bias |
|---|---|---:|---:|---:|---:|
| Movement, 1 | Contrastive | .1459 → .1454 | −.0003 | ≈0 | +.0030 |
| | Local only | .1420 → .1416 | −.0002 | −.0003 | +.0031 |
| | Autoencoder | .1237 → .1232 | −.0004 | −.0002 | +.0031 |
| Scanner, 8 | Contrastive | .1459 → .1454 | +.0003 | −.0031 | +.0064 |
| | Local only | .1420 → .1422 | +.0013 | −.0028 | +.0057 |
| | Autoencoder | .1237 → .1226 | −.0002 | −.0039 | +.0056 |

Every 95% interval for the independent and faint changes includes zero. The contrastive advantage over the autoencoder in independent R² was .0222 intact, .0223 [.0184, .0265] after movement removal and .0228 [.0191, .0269] after scanner removal. The lead over local matching alone was .0039, .0038 and .0031. Cleaning helped all three by similar amounts.

Bias is the estimated treatment effect minus its true value of 1, averaged over 25,300 simulated studies. The unadjusted bias was .633. With the intact code, bias was .463–.477 for movement (T1), .459–.468 for scanner (both views). All six increases after learned removal were below the planned .01 margin. Their paired intervals excluded zero. These simulations use a separate linear adjustment fitted on the 710 training people. They test how well the code controls for the measured anatomical factors. They do not establish that removal would improve a study where scanner or movement itself drives treatment assignment.

## Choice and limits

I would start with **one movement direction**. For scanner differences, four directions per view already reduced the shared shift by 57–59%, at a smaller bias cost than eight. Eight was the planned test. Four is an exploratory compromise. For analyses focused on adjustment for anatomical confounding, keep the intact code as the reference.

The movement data cover 147 people. Only 20 people had the scanner comparisons. The test held out people while allowing the same scanners in training and evaluation. It cannot establish transfer to a new scanner. The ADNI sample has been reused in prior comparisons. Intervals reflect held-out people and training seeds, conditional on fitted directions and readers.

![Stability, anatomy and bias by number of directions removed](comparison.png)

[Plan and methods](NOTES.md) · [Sweep](sweep.csv) · [Paired intervals](paired.csv) · [Random controls](controls.csv) · [Model comparisons](leads.csv)
