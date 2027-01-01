# Review of the latest findings · 27 December 2026

**Lead with the regional result. Keep the claim about completeness conditional.** Splitting a scan into regions improved adjustment in simulated studies across a broad set of measurements. We still have no reliable way to say that a single model kept everything the two scans share.

## What changed in the evidence

**The regional result survived the broader test.** [Stage 371](../stage371/NOTES.md) used all 253 brain measurements, giving equal weight to four measurement families. This addresses a selection problem with the earlier 84, which were the easiest to read on the same 272 people. The outcome was simulated using actual ADNI scans. Bias here means the error remaining in the estimated effect when the true effect is 1. Positive numbers below mean less bias.

| Comparison | One scan at a time | Both scans together |
|---|---:|---:|
| 16 regions versus whole brain, 1 mm contrastive models | +.047 [.040, .064] | +.051 [.042, .069] |
| Whole brain contrastive versus tuned autoencoder, 2 mm | +.017 [.003, .027] | −.001 [−.013, .012] |

Brackets are the reported 95% intervals. The first column averages results for T1 and FLAIR, the two scan types. Contrastive training rewards agreement between paired scans. An autoencoder learns to reconstruct the input.

- Regions still gained .050 on the other 169 measurements with one scan. That is the strongest evidence against the result being driven by selection. The same people were reused. This is a broader test of measurements, with no independent population replication.
- The contrastive advantage over the tuned autoencoder was small with one scan. Redoing the fits in 100 resamples kept that conclusion, though the mean resampled gain fell to .0105. With both scans, better prediction of measurements did not translate into a measurable improvement in bias. These studies simulate one source of confounding at a time. They cannot establish clinical effects.

**Smaller regions look useful for some anatomy.** [Stage 375](../stage375/NOTES.md) compared adding 64 small regions to adding a second copy of 16 large ones at equal code length. For 12 medial temporal measurements, the average fraction of independent variation explained rose by .0318 [.020, .042]. A second prediction method gave .0296, just below the prespecified .03 target. There was one small-region run. The public network's gain on the hippocampus changed sign across prediction methods (+.011 versus −.043). [Longer training with added data](../stage368/NOTES.md) gave +.002 [−.018, .022] there in one run.

[Stage 376](../stage376/NOTES.md) tests whether the small regions also reduce bias. Its first noise check failed on simulated data and the revised checks were recorded before scoring the study. [Stage 377](../stage377/NOTES.md) asks what the regional contrastive model carries beyond a linear prediction from one autoencoder. Its rehearsal exposed how a weak run can make one region look special. Neither has a real-data verdict in the notes reviewed here. Even a successful result in 377 could reflect different ways of representing the same information.

## What we learned about missing information

We tested [130 saved synthetic models](NOTES.md) one at a time. The scores used the paired scans and the model's outputs. The known factors were reserved for grading and separate checks. This was a retrospective comparison. We knew the earlier outcomes and fixed the rules before computing the new scores.

- **Shared prediction errors failed as a warning.** Predict both scans from the same code and look for matching errors on new people. All 100 original models triggered the warning, including all 33 that passed recovery. Giving the predictor the true seven factors still produced .974 correlation. The method can flag errors in our own prediction step.
- **Volume gave fewer false alarms but missed most failures.** It measures how evenly the output changes in different directions. It caught 25 of 67 failures and flagged one of 33 passes. In the separate wider models it flagged all ten passes.
- **Ranking similar runs is promising.** Predicting each scan's internal features from its own final code ranked the incomplete model as riskier in 114/120 pairs within a training method, compared with 75/120 for volume. Only 55 models contributed, with many repeated comparisons. That variant missed all 20 models which lost the same faint spot. The original scan test and volume flagged all five models in a different group that missed two factors together.

The faint spot exposes a basic limitation. The 64 image patterns used to check the model explained about 93% of image variation. A linear predictor still could not recover the faint spot from them. A detector needs a second way to see a signal that the model might miss. A high percentage of total image variation is a poor guarantee of that.

[Stage 370](../stage370/NOTES.md) gives a reason to look before the final compression. Intermediate spatial maps yielded about .6 of the spot's independent variation and final codes about zero in both training groups. Untrained maps also did well. [Stage 364](../stage364/NOTES.md) found an advantage for contrastive training on planted spots in FLAIR at realistic contrast (.303 versus .005), yet neither method passed both views in any of three new runs. At four times the contrast the count was 3/3 versus 0/3. Keep detectability, relative performance and recovery in both views separate. The [earlier patch test](../stage374/NOTES.md) stopped on artificial codes and supplied no evidence from trained models.

## What to change in the paper

1. **State the exact guarantee.** A code can agree across views while losing content. The two-turn example illustrates why measuring local stretching cannot exclude two distant inputs landing on the same output. In the [theory draft](../../../../paper/theory-matched-width-draft.tex), give the global one-to-one argument and its assumptions separately for the cube and the sphere, or explicitly assume it. A reversible compression preserves what the wider code already contains. It cannot restore a missing factor. These experiments do not resolve the global mathematical question.
2. **Separate the ideal criterion from this measurement.** In the [conditional independence argument](../../../../paper/completeness-test.md), both views must each determine the content, and their private variations must be independent given it. For a code depending only on content, the full views are then independent given that code exactly when it keeps all the content. Our test looks at one correlation after approximate prediction of selected features. The true-input control exposes false alarms. The faint-spot check exposes blind spots.
3. **Align the training steps in Table 1.** The [methods check](../../paper/methods_facts_27dec.md) lists final whole-brain bias .433 / .424 and validation-selected regional bias .389 / .377, a gap of .044 / .047 (one scan / both). Stage 371 uses the validation-selected whole-brain .436 / .428 for its reported .047 / .051 gain. Use that matched comparison for the main claim and label the final-step comparison separately. The regional autoencoder had one run and used its contrastive partner's stopping steps.
4. **Qualify the word “independent”.** Distinguish the simulated variation left after accounting for known causes from the real-data residual after predicting from other measurements. [Stage 369](../stage369/NOTES.md) shows that a model can reproduce a group difference via correlated anatomy while barely retaining the individual measurement's own variation.

## What I would do next

For choosing among available runs, keep [cross-seed prediction](../stage372/NOTES.md). It asks which run can best predict the others on unseen people. If all runs drop the same factor they can still agree. Use within-method rankings as a secondary check. For one model, report that completeness is unresolved.

For a stronger single-model check, first measure which **local** patterns predictably repeat between the two scans. Use the same grid at several scales everywhere, with no location or factor selected by hand. On separate people, test whether adding one scan to the code improves prediction of the other scan beyond what the code alone achieves. Give the code-only predictor the same opportunity to fit nonlinear patterns. Use splits of the existing people. Compare against shuffled pairs and an exactly reversible change of coordinates. Require the procedure to clear intact codes, catch replacement by unrelated noise and detect the same faint omission across runs before interpreting a real-data warning. Report insufficient evidence where neither scan reliably predicts the pattern. This is a proposed experiment.
