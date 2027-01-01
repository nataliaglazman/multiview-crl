# Stage 483 — Agreement between T1 and FLAIR

[Rules](RULES.md) written before results, frozen with the scorer on 31 Dec 2026 at 09:36 GMT. Natalia approved SSH and one CPU job. Only group summaries leave the cluster. Stage 476 F and stage 333 at 2 mm, seed 42, 20,000 steps.

All five local tests passed. They compare the analytic leave-one-out errors and predictions with direct refits, recover a nonlinear relationship in synthetic data, check the projections and partitions, and rehearse the summary on simulated codes. The first summary test omitted the prespecified 64-component row in its fixture. The corrected fixture passed before submission.

Run:ai refused `burden-s483-agree` at 09:37 GMT on 31 Dec and both authorised retries (`-r1` at 09:41 and `-r2` at 09:43) before allocating any CPUs. The admission service refused the connection. Natalia approved use of spare CPU capacity in the stage 355 allocation. At 09:45 GMT, after two idle checks, I ran the same frozen script at low priority in `burden-s355-recount2` using Run:ai exec. Its original process and files were left alone.

The frozen job reads the original exports and the saved index of the scored people. The shared-direction helper is stage 476's copy of `align474.py`, verified by checksum. The ten fold-by-model fits use one thread each. No individual outputs are written.

## Results on 31 Dec 2026

**The agnostic code spreads its variation much more widely.** Both models score about 43 over their first 64 paired directions. These directions contain 90% of the original code's variance and 35% of the agnostic code's. Nearly all of the agnostic model's advantage on the sum comes after direction 64.

We scored the same 272 people in both directions, T1 predicting FLAIR and FLAIR predicting T1, and averaged the two scores. R² measures how much squared error a predictor saves compared with always predicting the fitting mean. A paired direction is a weighted sum of the numbers from one scan, matched to a weighted sum from the other. The shared score adds the squares of positive held-out correlations, giving a pair the same weight regardless of how much variance it carries. It cannot be read as a number of anatomical factors or a percentage of shared variance.

| Network | Paired ranks | Shared score | Share of code variance | Contribution to full linear R² |
|---|---:|---:|---:|---:|
| Original contrastive | 1–64 | 43.20 | 90.0% | .6232 |
| | 65–512 | 40.52 | 10.0% | .0259 |
| Agnostic | 1–64 | 43.59 | 35.0% | .2126 |
| | 65–512 | 122.25 | 65.0% | .0918 |

The first 64 pairs supply 96% of the original prediction score and 70% of the agnostic score. The remaining pairs contribute more to prediction for the agnostic code, but that contribution is small for the amount of variation they carry. Reaching 90% variance takes 64 pairs for the original and 417 for the agnostic. Directly comparing corresponding coordinates without fitting a predictor also favours the original. The mean correlation is .819 versus .624. After standardising each coordinate on the fitting people, using the other scan as the prediction gives R² .639 versus .247.

The paired directions were learned on 710 people, with the penalty chosen on the other evaluation folds. The prediction columns use the full fit below. For additive contributions each direction has the earlier ones projected out, in the fitted order. Variance is centred within each evaluation fold. R² uses the fitting mean. The two columns therefore have slightly different denominators. The split at 64 here describes the saved curves. The formal comparison at 64 below uses a separate basis.

## More people and a nonlinear predictor

Linear ridge fits a straight line with a penalty on large weights. Gaussian kernel ridge allows a curved relationship. Settings were chosen on each fitting sample only. Everyone was excluded from their own fit. One training seed per network, no retraining.

| People per fit | Original linear | Original Gaussian | Agnostic linear | Agnostic Gaussian |
|---|---:|---:|---:|---:|
| Earlier split, about 218 | .599 | .601 | .231 | .233 |
| 32 | .198 | .201 | .037 | .038 |
| 64 | .352 | .358 | .082 | .082 |
| 128 | .516 | .519 | .157 | .159 |
| 218 | .598 | .600 | .229 | .232 |
| 300 | .631 | .633 | .274 | .276 |
| All available, 370–389 | .649 | .651 | .304 | .306 |

The earlier split uses the other four folds of the 272. The learning curve uses those folds plus 159 more people outside encoder training. Each size below the maximum uses five nested random draws. The small-sample gap grows first. From 218 to about 377, the original gains .051 and the agnostic .075. This closes .024 [.021, .027], **6.5%** of the gap at 218. The evidence supports a modest sample-size effect over this range.

At the maximum, the nonlinear gains are .00196 [.00124, .00263] and .00200 [.00136, .00278]. The gap changes by less than .0001, with a narrowing interval of [−.00074, +.00086]. Both changes together close .024 [.022, .027]. Neither change alone or together meets the majority rule. This tests one nonlinear family at this sample size. For cross-scan prediction, either is reasonable here. For agreement of the actual coordinates, compare them directly since even a perfectly predictable transformation may change every coordinate.

As a separate check, fitting on 710 and 1,121 people used for encoder training gives linear R² .672 and .675 for the original, .324 and .330 for the agnostic. These samples have a different relationship to the encoders and are excluded from the learning curve.

## Keeping fewer dimensions

Principal component analysis (PCA) finds directions with the greatest variance in each scan separately. This table keeps the leading components in both scans, giving them their natural variance. The predictor uses the full pool of about 377 people.

| Components | Original retained R² | Original variance kept | Agnostic retained R² | Agnostic variance kept |
|---|---:|---:|---:|---:|
| 8 | .723 | 21.0% | .610 | 7.8% |
| 16 | .726 | 37.4% | .660 | 13.9% |
| 32 | .704 | 60.7% | .621 | 22.6% |
| 64 | .685 | 90.5% | .573 | 34.7% |
| 128 | .654 | 99.1% | .483 | 50.4% |
| 256 | .651 | 99.6% | .363 | 70.9% |
| Full 512 | .649 | 100% | .304 | 100% |

At 64 the gap shrinks from .345 to .111, a reduction of .234 [.225, .242], **68%**. It passes the majority rule for the retained components. This changes the prediction target. Predicting omitted components at the fitting mean and scoring the whole code gives .620 and .199, below both full-code scores. Using all inputs to predict the top 64 targets gives .693 and .606. The earlier stage 476 comparison used all inputs, equal weights on target components and the smaller fitting set.

## Checks and files

Finished at 09:46 GMT. Both scores from stage 476 reproduced to within .000001. The sums are 83.7256 and 165.8414, with 115 and 285 pairs above correlation .5. Shuffling fitting pairs gives R² between −.004 and −.002. Intervals use 2,000 paired resamples of the 272 people with predictions fixed. They do not measure uncertainty across fitted networks or new fitting samples.

Only three group files came back. Their checksums match the cluster. [verify483.py](verify483.py) checks the saved stage 476 values, both directions, cumulative sums, error contributions, retained variance and contrasts. [report483.py](report483.py) builds the [figure](agreement.png), [score table](agreement.csv) and [rank groups](paired_blocks.csv). The full results are in [results.json](back/results.json). The [original](back/original_directions.csv) and [agnostic](back/agnostic_directions.csv) files have one row per paired rank. In those files, T1 and FLAIR name the prediction target, `variance_share` is the share along the unit direction alone, and `extra_share` is the additional share after removing earlier directions.
