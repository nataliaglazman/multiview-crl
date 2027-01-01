# What accounts for the small lead on ADNI?

Stage 461 • 30 December 2026 • [Main findings](RESULTS.md)

The Alzheimer's Disease Neuroimaging Initiative (ADNI) provides two types of magnetic resonance scan, T1 and FLAIR. A **code** is the 512 numbers a network keeps from one scan. The **whole-brain task** either matches one person's T1 to their FLAIR (contrastive) or reconstructs each scan (autoencoder). The **local task** asks the same code to identify the matching person separately in 256 regions. The answers come from an early layer of the other scan type or from the same scan type. Both networks learn by contrast in the local task. Calling the stronger comparator a plain autoencoder would overstate what this comparison isolates.

The study's nonlinear reader predicts 253 anatomical measures from the codes. R² is the share of variance predicted, which can be negative for poor predictions. The four families count equally. A measure's **own part** here is its residual after removing five common patterns learned on training people by principal component analysis ([implementation](../stage186/own_parts.py), [target construction](../stage304/quick/both304.py)). It can still contain shared influences and measurement noise. The faint group is 64 of 192 measures grouped by scan signal before these comparisons. None of these groups changes the model or the route through the code.

## Adding local matches changes the comparison

| Scans and local task | Whole R², contrastive / autoencoder | Lead [95% interval] | Own parts, lead | Faint own parts, lead |
|---|---:|---:|---:|---:|
| 1 mm, none | .2690 / .2508 | +.0182 [.0032, .0313] | +.0181 | +.0215 |
| 1 mm, across scan types | .3300 / .3194 | +.0106 [.0031, .0182] | +.0061 | +.0080 |
| 2 mm, none | .2658 / .2474 | +.0184 [.0057, .0288] | +.0230 | +.0322 |
| 2 mm, across scan types | .3109 / .3014 | +.0095 [−.0016, .0210] | +.0021 | +.0036 |
| 2 mm, within scan type | .3210 / .3014 | +.0196 [.0119, .0274] | +.0134 | +.0089 |

The row names describe contrastive. In every local comparison the autoencoder uses its own scan. Every row uses both codes side by side. The two 2 mm local rows use the same autoencoder. [All scores and seed differences](anatomy.csv)

At 1 mm, comparing contrastive with local matching to a plain autoencoder gives +.0791. Adding local matching to the autoencoder recovers .0685 of that gap. The corresponding 2 mm figures are +.0635 and .0540. That calculation describes two recipes. To isolate the benefit of the whole-brain match, both need identical local training.

The difference in **gains** for whole measures is uncertain at 1 mm (−.0076 [−.0226, .0082]) and 2 mm (−.0089 [−.0232, .0078]). On own parts, the autoencoder gains more at both resolutions. At 1 mm the changes are +.0286 versus +.0407, a difference of −.0120 [−.0193, −.0052]. At 2 mm they are +.0224 versus +.0433, a difference of −.0209 [−.0291, −.0125]. These intervals come from differences within each draw, so the predictions on the same people remain paired.

## The useful change is clearest on T1

For any pair of codes, the lead with both scans equals the lead on T1 plus the difference in how much FLAIR adds beyond T1. These are changes in prediction accuracy. They do not identify unique information in a scan.

| Local contrastive minus local autoencoder | T1 | FLAIR | Mean single | Extra from joining over mean single | Both |
|---|---:|---:|---:|---:|---:|
| 1 mm, across | +.0171 | +.0262 | +.0217 | −.0110 [−.0151, −.0069] | +.0106 |
| 2 mm, across | +.0123 | +.0218 | +.0171 | −.0076 [−.0117, −.0027] | +.0095 |
| 2 mm, within | +.0267 | +.0207 | +.0237 | −.0041 [−.0077, −.0006] | +.0196 |

The average hides an asymmetry. On the 253 own parts at 1 mm, the FLAIR-only advantage is +.0174. Once T1 is present, the difference in what FLAIR adds is −.0008 [−.0062, .0035]. At 2 mm those numbers are +.0091 and −.0001. The local model trained across scans helps when only FLAIR is available. A claim that FLAIR contributes no information would be wrong. Both methods improve when it is added.

**Change just the local targets in contrastive at 2 mm.** Matching a separately moved copy of the same scan instead of the other scan type gives the following changes.

| Outcome | T1 | FLAIR | Both |
|---|---:|---:|---:|
| Whole measures | +.0145 [.0057, .0230] | −.0011 [−.0105, .0076] | +.0102 [.0012, .0183] |
| All own parts | +.0111 [.0074, .0150] | +.0032 [−.0014, .0079] | +.0113 [.0075, .0150] |
| Faint own parts | +.0107 [.0036, .0176] | −.0043 [−.0119, .0021] | +.0053 [−.0011, .0115] |

The T1 gain exceeds the FLAIR gain by .0156 [.0049, .0273] on whole measures and .0079 [.0019, .0142] on own parts. The paired difference is positive in all three seeds for both outcomes. With cortical thickness left out, the whole-measure gain with both scans falls to .0065 [−.0031, .0150]. The reference measures are derived from T1, so some of this may reflect a better match to the reference measurement. [Additional contrasts](differences.csv)

**A key distinction.** Joining scans already works *better* after local training for contrastive. At 1 mm the shortfall relative to the autoencoder in the extra gain from joining falls from .0273 to .0110. At 2 mm it falls from .0273 to .0076. The average single-scan lead falls more, by .0238 and .0286. Thus extra redundancy between scans alone cannot explain why the lead shrinks.

## How general is the effect?

- Using the published rounded scores for each measure, both networks improve with local training on 242 of 253 measures at 1 mm and 230 at 2 mm. The gains correlate .54 at 1 mm and .29 at 2 mm. My expectation that both correlations would exceed the cross-resolution correlation of the remaining differences (.35) held only at 1 mm.
- Across resolutions the contrastive minus autoencoder differences correlate .78 before local matching and .35 after. In the local comparison 117 measures favour contrastive at both resolutions. Of those, 52 favour it by at least .015 at both. Nine favour the autoencoder by that much at both. The most marked reversal by family is thickness, with contrastive ahead on 53 of 68 at 1 mm and 30 at 2 mm. Counts are descriptive. The measures are correlated and the people overlap. [Counts and correlations](measures.csv)
- The local task supplies a large training signal. The geometric mean of its gradient norm at the code relative to the global contrastive gradient is 13.08 at 1 mm and 13.57 at 2 mm. The mean across runs rises from about 9.5 at step 2,000 to 15.0 and 15.6 at step 20,000. The autoencoder targets each reference run's average ratio. These are gradients at the code under the cross-scan setup. Gradients at earlier layers, effects of the optimiser and the ratio for the 2 mm within-scan contrastive run are separate quantities. [Gradients](gradients.csv)
- At 2 mm, cross-scan local accuracy reaches 96.5% on training people and 41.1% on validation people. Within-scan contrastive reaches 90.2% and 72.3%. The tasks have different difficulty. Neither matching accuracy nor the size of its training gap is a valid substitute for anatomy. [Curves](matches.csv) and [earlier caution](../stage420/AFTER.md).

## Does it improve bias?

The study simulates a treatment and an outcome driven by the same measured anatomy. Bias is the estimated treatment effect minus its known value, averaged over simulated studies. The gentler adjustment uses a tenth of the usual regularisation penalty. These estimates concern simulated treatments only. Positive numbers below mean contrastive leaves less bias. [Protocol](../stage371/NOTES.md) and [paired differences](differences.csv)

| Local task | Gentler adjustment | Usual adjustment |
|---|---:|---:|
| 1 mm, across | +.0012 [−.0046, .0063] | +.0048 [.0018, .0078] |
| 2 mm, across | −.0063 [−.0133, .0008] | +.0023 [−.0018, .0067] |
| 2 mm, within | +.0043 [−.0019, .0101] | +.0104 [.0074, .0137] |

Switching the contrastive local task at 2 mm reduces its own remaining bias by .0106 [.0044, .0162] under the gentler adjustment. Its lead against the local autoencoder under that same adjustment remains uncertain.

## Evidence limits

These are reanalyses of aggregate resamples. The reader used 982 people over five folds and scored the same 272 people unseen by the encoders. Intervals use 1,000 resamples of people and the three training seeds with fixed predictions, using each original study's draws. They reflect few training runs, repeated testing of this split and no multiplicity correction. They cannot establish generalisation. In a different comparison of tuned models without local matching, the reported lead shrank from .048 to .019 on two other splits ([stage 438](../stage438/NOTES.md)).

The model comparisons differ in local targets and augmentation. At 2 mm the within-scan contrastive model sees a new random movement for the local answer. The local autoencoder uses the very same moved image. At 1 mm its answer comes from the unmoved image. The contrastive comparisons against these autoencoders do not isolate the loss. See [2 mm training](../stage420/NOTES.md), [1 mm training](../stage427/NOTES.md), [own parts](../stage447/NOTES.md) and [corresponding results](../stage447/RESULTS.md).
