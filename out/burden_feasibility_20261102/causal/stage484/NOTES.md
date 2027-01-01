# Stage 484 — Entropy and scan effects

[Rules](RULES.md) fixed before scoring on 31 Dec 2026. The five tests passed before running the networks. They cover entropy in known distributions, rescaling, distance normalisation, paired sampling, classification controls and the study design. The lab PC has both repeat-scan studies and 272 held-out ADNI participants already prepared by stage 439. Natalia approved copying the agnostic checkpoint alone by SSH. It contains the network weights at step 20,000. The original was already on this PC. Checkpoints are checksum-verified and loaded with weights_only=True. Codes stay in memory.

## Additional rescan check specified at 09:57 GMT

The first run passed. I saw larger changes for the agnostic network even between sessions on one scanner, with no clear difference in real scanner or motion classification. This motivates two descriptive checks on the same scans. They keep the first run's results and rules intact.

1. For the nine people with both comparisons, subtract their own mean same-scanner squared shift from their mean across-scanner shift. Compare this excess between models. Expect less evidence for an effect specific to changing scanners after accounting for repeat variability. Session spacing and machines still differ.
2. Does changing scans move the two codes together or increase their disagreement? For every pair of visits compute each scan type's change after standardising on ADNI. Half the sum of the two changes is their common movement, half the difference is movement in opposite directions in these coordinates. Square each and use the same reference distance as before. These terms add exactly to the original mean shift of T1 and FLAIR. Expect the latter term to increase for the agnostic model. This describes alignment of changes in the original coordinates. Distinct encodings of a common effect can also cause disagreement.

Use the same 5,000 paired resamples. Independently check the first program's distances by direct pairwise differences, its spectral entropy by singular values, and its four-dimensional entropy using explicit distances. Report both extra checks whatever the outcome.

## Results on 31 Dec 2026

**The agnostic code spreads its variance more widely and changes more across real rescans. It also retains more information about an independently imposed image contrast change.** We cannot assign the added entropy to acquisition effects, or say that the agnostic code identifies real scanner or movement labels more accurately.

[Figure](comparison.png) · [All scores and paired differences](comparison.csv) · [Main results](results.json) · [Follow-up](repeat.json)

### Entropy in the 272 held-out people

The covariance of 512 coordinates in 272 people has at most 271 nonzero eigenvalues. The full continuous entropy in [Yao et al., theorem 3.2](https://proceedings.iclr.cc/paper_files/paper/2024/file/956e5427549a82a7472e02adc88360e9-Paper-Conference.pdf#page=4) cannot be reliably measured here. The codes also have arbitrary scales, so each coordinate was standardised over people within each network and view.

| Quantity | Original T1 / FLAIR | Agnostic T1 / FLAIR |
|---|---:|---:|
| Spectral entropy, bits | 5.952 / 5.937 | 7.333 / 7.331 |
| Effective rank | 61.9 / 61.3 | 161.2 / 161.0 |
| Effective rank with unit-length codes | 63.6 / 63.2 | 164.8 / 165.1 |
| Four-dimensional differential entropy, bits | 7.943 / 7.932 | 8.038 / 8.019 |
| Five binary coordinates, joint entropy out of 5 bits | 4.886 / 4.882 | 4.922 / 4.921 |

Spectral entropy measures how evenly variance is distributed. If p is each principal direction's fraction of the total variance, its entropy H is the sum of −p log₂ p. Effective rank, 2 to the power H, is the equivalent number of directions with equal variance. It is about 2.6 times as high in the agnostic network. In both views all 100 paired half samples also favour it. Effective rank and the earlier sum of squared correlations are distinct, even though both reach about 160 for this network. Neither counts underlying anatomical factors.

The last two rows probe entropy of low-dimensional readings of the code. They use 256 random four-dimensional projections and 512 groups of five coordinates split at their medians. Both differences are small. All three measures are sensitive to non-anatomical variation. No measure here establishes uniformity, sufficiency or a count of bits of anatomy.

### How much does a repeat scan move the code?

A change of 1 is the average squared distance between two independent draws from the ADNI reference group. Each volunteer has equal weight. Differences are agnostic minus original with 95% paired intervals from 5,000 resamples of people. The networks and reference scales are fixed.

| Comparison | People | Original | Agnostic | Difference [95% interval] |
|---|---:|---:|---:|---:|
| ON-Harmony, different scanners | 20 | .1547 | .1802 | +.0254 [.0098, .0424] |
| MR-ART, strong motion vs still, T1 | 147 | .2353 | .2479 | +.0125 [.0023, .0234] |
| Same scanner across visits | 9 | .0398 | .0740 | +.0342 [.0110, .0721] |
| Slight motion vs still, T1 | 141 | .1339 | .1546 | +.0207 [.0130, .0295] |

Both primary shifts are larger by the written rule. The relative increases in **squared** distance are 16.4% [5.9%, 29.5%] across scanners and 5.3% [1.0%, 9.9%] with strong motion. Both signs persist with unscaled coordinates and with differences between people measured within each volunteer study. The scanner shifts are .160 / .149 versus .182 / .178 for T1 / FLAIR. Changes include ordinary repeat variation and preparation differences. They are not percentages of code variance caused by scanning.

### What can we predict from one code?

Among the four scanners used for every volunteer, accuracy in people held out of fitting is 72.5% / 76.3% for original and 80.0% / 72.5% for agnostic. Strong motion versus still gives 85.0% and 86.1%. All three paired intervals for the difference include zero. The codes both carry these labels. More sensitivity does not guarantee easier classification.

For a direct control, change only image contrast with a random intensity curve independent of anatomy and drawn separately for T1 and FLAIR. R² is the fraction of squared error saved against predicting the fitting mean. Predicting the applied log power from the changed code gives **.495 / .065 for original and .729 / .513 for agnostic**. Relative squared changes are small, .0079 / .0033 and .0164 / .0082, even though the applied change is easier to predict. This shows that the agnostic code can carry more of a known scan-specific change. It does not tell us how common or large that change is in unmodified scans.

### Follow-up after the first results

- For the **same nine volunteers**, the different-scanner shifts were .1425 and .1677. After subtracting their own same-scanner shifts, the excesses were .1027 and .0937. The difference is −.0090 [−.0406, +.0116]. We cannot separate increased scanner sensitivity from increased variability across visits. This control is small and the visits were not matched for timing.
- For all 20 volunteers the part of the shift moving T1 and FLAIR together rose from .0931 to .1006, +.0075 [−.0017, +.0173]. The part changing their difference rose from .0616 to .0795, +.0179 [.0108, .0255]. For same-scanner repeats these changes were +.0205 [.0055, .0465] and +.0137 [.0054, .0258]. Different coordinate responses can also arise when the same scanner effect is expressed differently by the two encoders.

### Verification and reuse

Both runs finished on the lab PC. Mean T1–FLAIR coordinate correlations reproduce stage 483 within .000001. Original rescan shifts reproduce stage 471 seed 42 within .000001. A second calculation of spectral entropy by singular values, projected entropy by all pairwise distances and repeat shifts by pair differences agrees. One seed per network. All group tables exclude individual data.

Use the existing monai_env and set WEIGHTS to the agnostic model_20000.pt checkpoint. On the cluster its path relative to adni/runs is adni_n4_96_codebatch_predict0_aimpairs476F_c512_20k_j1p5_aeenc_scanonly_s42/model_20000.pt. The local weight copy is in private temporary storage. The scripts read stage 439's existing scan files, use the GPU for inference, and write aggregate results only.

```bash
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c frozen.sha256 -c extra.sha256
python -m unittest -v test484
python analysis484.py "$WEIGHTS"
python repeat484.py "$WEIGHTS"
python report484.py
```
