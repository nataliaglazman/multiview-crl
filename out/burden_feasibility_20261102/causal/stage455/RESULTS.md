# What useful advantage can we test with paired T1 and FLAIR scans?

29 December 2026 · Stage 455 · Local analysis of saved codes and group results

**First, combine the strongest existing contrastive and autoencoder codes for each scan and compress back to the original width.** This narrowly passed the project's nonlinear anatomy test in simulation. Test it on the saved real codes before training anything else. The best contrastive model of the three real-data methods below keeps the whole-brain T1–FLAIR match and predicts local detail from an independently moved copy of each scan. The missing control is an autoencoder trained with exactly the same second copy.

**The promising research question is when two models with similar anatomy scores give different answers about association.** In simulation, a marker tied to variation unique to a linked measure was easier to find with contrastive codes. Change the marker to track the whole measure, or test one principal component at a time, and the autoencoder usually wins. Combining them helped the average at 1,000 people. The gain shrank at 272, the size of the held-out patient group. Neither these markers nor the scores below measure a treatment effect or heritability.

## 1. What the real scans say

The Alzheimer’s Disease Neuroimaging Initiative (ADNI) comparison uses the saved [stage 447 resamples](../stage447/RESULTS.md). Each measure’s **own part** is what the other anatomical measures cannot predict. R² is the fraction of variation predicted. These are means over 253 measures and three training runs. The reader used 982 people in five folds and was scored on the same 272 people unseen by the networks. The analysis here used only group results.

| Method at 2 mm | T1 | FLAIR | Both | Added by FLAIR after T1 | Both, faintest 64 |
|---|---:|---:|---:|---:|---:|
| Autoencoder with local matches | .1226 | .1015 | .1325 | .0099 | .0878 |
| Contrastive with local matches across scan types | .1248 | .1106 | .1346 | .0098 | .0914 |
| Contrastive with local matches within each scan type | .1359 | .1138 | **.1459** | .0100 | **.0967** |

- The cross-scan local task leads the autoencoder by .0091 on FLAIR alone. Once T1 is present, the difference in the extra value of FLAIR is −.00007 with a 95% resampling interval of [−.0046, .0050]. The joint difference is +.0021 [−.0040, .0091]. The autoencoder gains more when joining the scans relative to the average single scan, as expected. For the faintest 64 alone, the extra FLAIR gain is +.0078 [.0011, .0150].
- The within-scan local task still has the global T1–FLAIR match. It beats cross-scan local matching by .0113 [.0075, .0150] with both scans. Its lead over the local autoencoder is .0134 [.0090, .0183], below the prior .015 criterion. On the faintest 64 it is .0089 [.0016, .0162]. On whole measures the scores are .321 versus .301. The autoencoder's local targets shared the input's movement, while contrastive had a second random movement. This comparison cannot isolate the loss. See [stage 420](../stage420/AFTER.md) and [the paired differences](out/anatomy.csv).
- **Memorisation remains plausible.** [Stage 440](../stage440/NOTES.md) found a large difference between training and new people. Its estimate of the extra cost to anatomy prediction from training the reader on seen people was +.007 [−.005, .018]. That check cannot tell how much anatomy the encoder failed to learn. It gives little reason to make memorisation the only intervention.
- Smaller boxes [cost .017](../stage430/RESULTS.md), doubling the code from 512 to 1,024 [added .007](../stage428/RESULTS.md), and matching groups of four by similarity [added .0002 over random groups](../stage435/RESULTS.md) on the faint measures. A more useful alternative to include is the [16 regions plus the whole-brain code](../stage453/NOTES.md), with equal width and a second whole-brain model as controls. Those earlier region numbers use a different budget.

## 2. A controlled experiment on simulated brains

**What counts as detection?** Take one of eight anatomical measures. In one experiment, use the independent input that the simulator adds to that measure. In another, use the whole measure including the influence of its causes. Standardise the chosen quantity to get f. Create a noisy continuous marker by adding 0.15 times f to independent Gaussian noise scaled by √(1 − 0.15²). The nominal signal accounts for 2.25% of marker variance. This is a sensitivity experiment for a continuous marker. It does not model genetic variants, population structure or a genome-wide threshold.

For each scan, sum the squared correlations with the 128 standardised features. For transformed codes, keep their fitted relative weights. Apply exactly one rule across factors. A hit requires the same marker to pass the 5% cutoff in **both** scans. The scans share people. The chance of a double hit under no association depends on the model. We also calibrated the weaker of the two standardised scores to a common 5% false-alarm rate under no association in either scan. This removes one source of unequal power. It does not test a null where only one scan has a signal.

Each trial used 12,000 null markers for calibration, 12,000 new null markers for checking, and 4,096 noisy markers per factor. The draws are paired between methods. Across 305 checks the individual and jointly calibrated false-alarm rates were 4.07% to 5.79%. Repeated draws reduce numerical error. They add no people or training runs.

**Models.** The original simulations used the same 2,000 people for training. We used saved enhanced-image models with 128 values per scan, contrastive runs 6–8 and strong autoencoder runs 6–7. For combinations we used the two available pairs. The contrastive batches contained similar-looking people. The autoencoder had different training settings and its checkpoints had been selected on the earlier test sample U using the small spot. The later sample U2 has 1,000 other simulated people. Both samples had been inspected in earlier studies. These are comparisons of training recipes. The real local-match models in section 1 were not used to create these simulations.

### The choice of test changes the winner

In the first test on U2 the contrastive code detected **51.4%** of signals tied to the independent inputs, the autoencoder **34.1%**. Every contrastive run led both autoencoders. The gap was 17.3 points [16.6, 18.0] for marker noise only, conditional on these people, models and cutoffs. The other seven measures excluding the small spot also gained 17.3 points. At correlations .10 and .20 the respective rates were 20.1% versus 15.8% and 81.3% versus 51.6%. The true eight inputs scored 95.2% at .15. Capping the contribution of high-variance directions helped contrastive by 2.4 points, short of five, and reconstruction by 5.0 points rounded. [First test](out/power.csv) · [paired contrasts](out/contrasts.csv)

We tried to break the result with fresh noise and other tests. All entries below are detection percentages, contrastive / autoencoder, averaged across the original runs.

| Follow-up | Independent inputs | Whole measures |
|---|---:|---:|
| Sum of squared correlations, U2 | 49.7 / 34.8 | 43.4 / 70.0 |
| Same test, earlier sample U | 52.4 / 36.5 | 46.7 / 72.9 |
| One scan in U, the other in U2, both orders | 37.1 / 27.9 | 30.2 / 62.1 |
| Features weighted by how well they agree across scans, U2 | 42.4 / 48.9 | 44.7 / 66.1 |
| Strongest single principal component, U2 | 9.5 / 21.6 | 7.7 / 35.3 |

A principal component is a direction of variation in a code. The [paired brain genetics preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC13131856/) tested 128 features separately and used the smallest p-value for each variant. It also adjusted for head size and other covariates. Our strongest-component test is an analogy. Its cutoff, data and outcomes differ. Copying that approach would be a poor bet for a contrastive advantage here. The reversal persists at equal joint false-alarm rates on the independent inputs, 30.2% versus 39.8%, compared with 59.1% versus 42.2% for the sum. [All association tests](out/summary.csv)

**Why it can happen.** For a centred, scaled code X and centred marker y, the summed statistic is proportional to ‖Xᵀy‖² / ‖y‖². It measures whether people similar in the code also have similar marker values. A signal spread over several directions can add up even if no one direction stands out. A large common anatomical pattern can make the whole measure easy to detect while hiding an association unique to that measure. The same signal can remain predictable by a trained reader. These results support that distinction. They do not prove which image cues or training mechanism produced it. Testing several weightings jointly has precedent in [Pluta et al. on adaptive association tests](https://arxiv.org/abs/2103.02156).

## 3. Can we keep both strengths?

After seeing the reversal, I chose the **lower of the two average detection rates** to judge robustness. This gives equal importance to the two kinds of signal. It can hide a weak individual factor. The following tests use the two paired runs with fresh marker draws in U2.

| Method | Independent inputs | Whole measures | Lower average |
|---|---:|---:|---:|
| Contrastive | 50.6% | 42.9% | 42.9% |
| Autoencoder | 34.9% | 70.4% | 34.9% |
| Contrastive with large directions downweighted | 53.2% | 54.4% | 53.2% |
| Contrastive reweighted using a training-only autoencoder | 54.4% | 65.5% | 54.4% |
| Two contrastive models, compressed | 52.5% | 45.1% | 45.1% |
| Two autoencoders, compressed | 36.4% | 72.2% | 36.4% |
| One of each, compressed to 128 | **57.5%** | **74.0%** | **57.5%** |

For each scan type, standardise both codes on training people. Scale each block so its matrix of similarities between training people has the same total squared magnitude. Join the blocks and keep 128 principal directions learned on training people. This needs both encoders at inference. Leaving 256 numbers changed either rate by under .02 percentage points. With one encoder at inference we can instead learn a regularised linear prediction of the autoencoder code from the contrastive code. Combining the original similarity with the predicted one gives an invertible linear transformation. It can change the weight given to existing information. It cannot restore a missing factor. [Reusable maps](combine455.py) · [single-model and mixed results](out/bridge.csv) · [two-model controls](out/copies.csv)

The mixed code beats the better same-family pair by 12.4 points on the lower average. At equal joint false-alarm rates the gap is 10.9 points. The single-encoder version also passes the five-point comparison with each original in both samples. Its advantage over simple downweighting is small on the lower average and reverses on U. With the strongest principal component, the mixed pair loses to two autoencoders for both targets, 13.6% versus 16.0% and 19.6% versus 26.2%.

### The problem at the sample size we have

I repeated the experiment in both samples with fresh draws and the first 272 people in each. This matches only the held-out sample size. The table is for U2. The six-measure split was chosen after seeing individual results. Those six measures depend on other factors in the simulator. Brain size and left–right balance have no parents, so the two target definitions coincide for them.

| Simulated people | Signals evaluated | Contrastive | Autoencoder | Mixed |
|---|---|---:|---:|---:|
| 1,000 | Independent inputs, all eight | 49.2% | 33.8% | 55.4% |
| 1,000 | Whole measures, all eight | 41.5% | 69.0% | 72.0% |
| 272 | Independent inputs, all eight | 10.2% | 9.7% | 12.3% |
| 272 | Whole measures, all eight | 7.7% | 18.0% | 17.0% |
| 272 | Independent inputs, six linked measures | **11.4%** | 4.2% | 9.2% |
| 272 | Whole measures, six linked measures | 8.1% | 15.3% | 15.4% |

**The mixed code misses the five-point rule at 272.** Its improvement on the lower average over the better original is 2.7 points in U2 and 3.2 in U. Taking the stronger of two separately standardised association scores and recalibrating the maximum did not fix this. Giving every principal direction equal variance cut the mixed code from 55.4% to 16.4% on the independent inputs at 1,000. The weighting matters.

Contrastive beats the autoencoder on **each** of the six independent inputs in the 272-person U2 subset. Recalibrating the weaker scan to a 5% joint rate gives 17.2% versus 7.4% across those six. In U the corresponding rates are 18.4% versus 8.4%. The reversal for whole measures holds in both. It would be easy to overstate this result. The same networks appear in both samples and the anatomy generator links the factors in one particular way. “Has parents” is neither a property available in real data nor a rule for choosing a test.

![Detection in both scans by factor, for two sample sizes](out/factors.png)

[Sample-size checks](out/samples.csv) · [every run and factor](out/sensitivity.csv) · [plot data](out/factors.csv)

## 4. The anatomy result changes what I would try first

I expected little improvement with the usual nonlinear reader. The combination **narrowly passed** the rule written in [part D](CONTROLS.md). The reader is kernel ridge regression, which predicts a measure from similarities to examples with known values. We used the existing [stage 413 code](../stage413/wide413.py) unchanged, with five folds and tuning inside each fold. The four original networks reproduced the published local spot and other-seven scores within .001. All models saw the same 1,000 U2 people for this reading. Each scan is read separately, then both scans and all eight independent inputs are given equal weight.

| Code per scan | T1 R² | FLAIR R² | Mean R² | Other seven | Small spot |
|---|---:|---:|---:|---:|---:|
| Contrastive | .8167 | .8323 | .8245 | .8594 | .5805 |
| Autoencoder | .7401 | .8548 | .7974 | .8585 | .3699 |
| Contrastive reweighted using autoencoder at training only | .8195 | .8351 | .8273 | .8625 | .5811 |
| Two contrastive, compressed | .8156 | .8246 | .8201 | .8539 | .5834 |
| Two autoencoders, compressed | .7503 | .8435 | .7969 | .8499 | .4261 |
| One of each, compressed to 128 | **.8245** | **.8561** | **.8403** | **.8717** | **.6204** |
| One of each, 256 values | .8464 | .8793 | .8629 | .8939 | .6454 |

The equal-width gain over contrastive is +.01575, just .00075 above the rule. The two runs gained .0171 and .0144. Both improved the same six factors. Gains averaged .040 on the spot, .037 on thickness, .026 on sulcal width, .020 on left–right balance and .016 each on brain and ventricle size. Burden fell .020 and the temporal measure fell .008. Even the spot's gain comes from FLAIR. Its T1 reading fell from .508 to .486. Equal width still costs two models at test time. The 256-value result has twice the width and lacks same-family controls at that width.

The reader standardises each feature before prediction. This changes the relative weights of the principal components. The marker test in part C preserves those weights. These are two different uses of the same code. There is no reason to expect an advantage in one to transfer automatically to the other. [Every reading](out/readings.csv) · [means](out/reading_means.csv)

## 5. What would make this a stronger paper?

1. **Run one saved-code comparison on ADNI.** At 2 mm start with stage 420's within-scan contrastive model and its local autoencoder. Check row identity before fitting. Fit one combination per scan type on the 1,121 training people only, using `fit_combined(..., width=512)`. Compare the two originals, the mixed pair, two different runs of each family, and the cross-scan local model. Use all three seeds, cycle through the other seeds for same-family pairs, and preserve the same 512 numbers per scan. Compare all methods with exactly the same reader. Record inference cost. Keep individual data on the cluster.
2. **Choose the success rule before reading the result.** I would use stage 447's joint own-part R² across all 253 measures as primary. Ask for +.015 against the best single method and each same-family pair, positive paired 95% intervals, and the same direction for all three seeds. Report whole measures, the faintest 64, both scans separately and the losses by measure. Keep the repeated 272-person split exploratory. If it fails, stop treating combination as the method.
3. **Separate the reason for the gain from the gain itself.** If it passes, give reconstruction the identical second independently moved look used for the contrastive local targets. Match resolution, training people, number of updates, movement, local task strength and output width. Include a global within-scan contrastive control. A benefit against this set would say more about pairing. If only two networks together win, the evidence is for complementary representations. A compact follow-up would train a single encoder to reproduce both frozen models' similarities between people with equal weight. Check it against two teachers from the same family. The one-encoder linear version gained only .0028 here.
4. **Test a mechanism with a genuine chance to fail.** In an unused simulated setting vary how strongly a measure follows its causes while fixing its total variance, visibility, training set size and marker strength. Freeze the model recipes, association statistic, nonlinear reader and all-factor averages first. Predict a wider contrastive lead on independent inputs as the inherited variation grows, and a reconstruction lead on whole measures. Check a second generator or independent cohort before arguing generality. All factors use the same route. Never choose a representation using the hidden parents.

**ICML assessment.** A small gain from joining two networks is a useful baseline. By itself it is a weak methods claim. The more interesting result would be a reproducible account of when apparently similar representations lose sensitivity to independent changes in anatomy and a fixed-width remedy that survives the controls above. Discovery power, prediction, and adjustment for confounding are separate endpoints. A claim about treatment effects needs a separate test with a known effect and bias measured directly.

## Reproduction

The original questions and subsequent checks were frozen separately in [A](RULES.md), [B](FOLLOWUP.md), [C](BRIDGE.md), [D](CONTROLS.md) and [E](SENSITIVITY.md). Later checks respond to earlier findings. Noise draws and sample or seed counts vary by panel, so compare methods within a panel. Files come from the local stage 413 and 418 simulated banks and stage 447 aggregate resamples. No new neural training or patient-level export. Run here in an environment with NumPy, scikit-learn, threadpoolctl and Matplotlib.

```bash
sha256sum -c *.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python paired455.py
python follow455.py
python bridge455.py
python check455.py
python sensitivity455.py
python report455.py
```
