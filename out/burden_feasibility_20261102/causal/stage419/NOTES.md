# Stage 419. Own variation in four saved 1 mm models

## Rules written on 28 Dec 2026 before scoring

The user asked for autoencoder and contrastive models on the whole brain and on 16 regions. They approved one Run:ai CPU job on the saved ADNI codes. No network training. Only summaries over people may leave the cluster.

- Compare the four matched models from stage 352 at seed 42. Use 512 numbers per scan in each model, 32 from each of 16 windows in the regional ones. Use the same training step as the contrastive partner, 16,000 for the whole brain and the recorded stop for each window. This is a comparison at those steps. It cannot establish stability over training runs or over other choices of checkpoint.
- Own variation is the part of each measure left after removing the top five principal components of the 253 measures, estimated on the training group. This can still include shared influences and measurement error.
- Use stage 330's common kernel reader, five folds and 272 held-out people among 982 with measurements. Score T1 and FLAIR separately and average the two R² values for each measure. Keep negative values. Use stage 314's fixed thirds by scan signal strength, 64 measures each, plus the mean of all 192. No selection by own-part performance.
- Main comparisons in the faint third are contrastive minus autoencoder at each scale, and 16 regions minus whole brain for each training method. Also show the difference between the regional gains, other thirds and overall. Use the same 1,000 resamples of the 272 people throughout, with fixed predictions. Call a gap clear here if its magnitude reaches .010 and its paired 95% percentile interval excludes zero. These are descriptive intervals, without adjustment for multiple comparisons. Count improvements across measures as a description only.
- Expect regions to help both methods, a small advantage for regional contrastive learning and no clear difference in regional gains. Recheck the earlier three-run scores for the three configurations with seeds 42, 1 and 2 separately, using medians per measure. No three-run regional autoencoder is available.
- Check file hashes, split order, distinct people, sizes, finite scores and the five-component setting. Require both three-run contrastive means to match stage 330 within .002 in every group. Shuffle the regional autoencoder's code rows across labelled people with the same permutation for both scans as a negative control. Its mean over 192 must be below .02. Recount point estimates from the returned summaries.

## Results on 28 Dec 2026

One CPU job, `burden-s419`, ran from 20:56:15 to 20:58:50 UTC. It read the ten saved exports and one shuffle. Only scores summarizing groups of people came back. The group and scan means below are R². A score of .100 means the reader explained 10% of the remaining variation on average.

| Signal strength | Whole brain autoencoder | Whole brain contrastive | 16 regions autoencoder | 16 regions contrastive |
|---|---:|---:|---:|---:|
| Faint | .043 | .068 | .100 | .112 |
| Middle | .070 | .098 | .121 | .138 |
| Strong | .144 | .188 | .188 | .217 |
| All 192 | .086 | .118 | .136 | .156 |

All four models read the faint third worst and the strong third best. Both gain from regions in every third. The autoencoder with regions reads the faint third better on average than the whole-brain contrastive model. Output width is fixed across the comparison. The regional setup also changes the input windows and the number of separately trained networks. This comparison cannot isolate which change helped or establish a change to causal estimates.

### Faint third

The intervals below resample people while keeping the fitted networks and predictions fixed. All four planned gaps meet the rule. The contrastive lead is smaller for regional models. Differences use unrounded means.

| Difference | Change in R² | Paired 95% interval | Positive measures |
|---|---:|---:|---:|
| Contrastive minus autoencoder, whole brain | +.0252 | .0174 to .0325 | 52/64 |
| Contrastive minus autoencoder, 16 regions | +.0123 | .0045 to .0221 | 41/64 |
| Gain from regions, autoencoder | +.0576 | .0470 to .0671 | 58/64 |
| Gain from regions, contrastive | +.0446 | .0352 to .0553 | 52/64 |

Regions improved the same 48 faint measures in both models. The autoencoder gained .0129 more than contrastive learning, paired interval .0003 to .0234. That **passes narrowly**, against the expectation of an unclear difference. It warrants caution given one run and an interval endpoint close to zero. For the middle and strong thirds the intervals for the difference in gains span zero. Overall the autoencoder gained .0128 more, interval .0027 to .0214.

Splitting by scan after scoring shows where the regional lead comes from. For the faint third, T1 / FLAIR scores were .123 / .078 for the regional autoencoder and .119 / .106 for regional contrastive learning. The mean contrastive lead comes from FLAIR. This is descriptive, without separate intervals for these scan comparisons.

### Checks and files

The two contrastive three-run columns in the earlier comparison are reproduced to within 0.000001 across all 192 measures individually. With three runs, the means of per-measure medians for faint / middle / strong were .041 / .068 / .139 for the whole-brain autoencoder, .066 / .097 / .182 for whole-brain contrastive learning and .112 / .137 / .217 for regional contrastive learning. The regional autoencoder has only seed 42.

The shuffled control averaged −.0073. The file, people, step and target checks passed. A separate local calculation from scan-level scores reproduced the four means, five paired gaps and positive counts in every group. The local test used synthetic codes to check the score reader and shuffle and known scores to check the differences.

- `design419.py` builds `design.json` from earlier group reports. The fixed design, `score419.py` and `job.sh` match `frozen.sha256`. Program labels P1t, R1, Ap and F16 refer to the four columns above in order.
- `result.json` holds R² by scan and measure, group means, paired intervals and checks. The measure order is the three lists in `design.json` in sequence.
- Run `python check419.py` here to recount and write `comparison.csv`, `paired.csv`, `by_scan.csv` and `by_measure.csv`. Run `python figure419.py` for the PDF and PNG. All CSVs and the figure use seed 42.
