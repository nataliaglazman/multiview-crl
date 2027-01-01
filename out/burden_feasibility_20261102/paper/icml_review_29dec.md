# Choosing a representation for causal adjustment

Internal review, 29 December 2026. This reviews the saved evidence and the [theory draft](../../../paper/theory-matched-width-draft.tex). The comparisons across tables below are exploratory. No models were fitted for this review.

**Working title — When Better View Matching Gives Worse Treatment Effect Estimates**

I would submit a focused empirical paper. My current concern is originality. [Chen et al.](https://arxiv.org/abs/2011.02803) already showed that easy features can suppress others. [Xue et al.](https://arxiv.org/abs/2403.11391) explain why earlier layers may keep more. [Schulte et al.](https://proceedings.mlr.press/v267/schulte25a.html) give conditions for valid adjustment with pretrained features. The most interesting contribution here is a controlled example in which **the preferred training method reverses when one shared feature changes its role in the downstream study**. The images and models stay fixed.

## The opening figure

Two models learn to pair T1 and FLAIR, two types of brain scan. One trains in random groups of 32 people. The other groups people whose current representations look similar, making them harder to tell apart. They use the same enhanced simulated scans, 512 output numbers, 20,000 steps and three paired training seeds. Both face the same matching test on 1,000 unseen people.

In the simulated studies a confounder influences both treatment and outcome. Each study is run twice. The faint spot either plays this role or has its direct contribution removed from both equations. The other seven factors stay active. Bias is the mean estimated effect minus the true effect of 1. Lower is better here.

| Measure | Random groups | Similar groups |
|---|---:|---:|
| Correct partner among 1,000 | **96.2%** | 91.7% |
| Bias with spot inactive | **.042** | .056 |
| Bias with spot active | .098 | **.084** |
| Second sample, bias with spot inactive | **.050** | .065 |
| Second sample, bias with spot active | .103 | **.089** |

Plot the two bias lines against the spot's role, with every training pair visible. In the second sample, grouping similar people adds about .015 bias when the spot is inactive. It reduces the extra bias associated with activating the spot by about .029. The net gain when active is about .014. **Reporting only the roughly halved spot contribution would hide the cost elsewhere.** The contrast between study designs measures the effect of changing the equations. It does not identify which part of the network caused the change.

These are approximate means of saved results. Matching averages both directions and seeds 6–8. Bias averages the two separate scan analyses and those same seeds, with 200 studies per sample and the usual adjustment. The directions hold for each seed and scan. The second 1,000 people and study draws are new, the six trained models are reused. The [advance rules](../causal/stage418/bends/RULES_U2.md) cover the reduction with the spot active and its contribution. The combined model ranking above was noticed afterwards. The second adjustment method makes the inactive difference much smaller, about .002.

Sources include [random matching](../causal/stage413/match_steps.txt), [similar-group matching, arm A](../causal/stage413/read30_withB6.txt), [first studies](../causal/stage418/bends/U_table.txt), [second studies](../causal/stage418/bends/U2_result.txt) and the [higher-precision table](../causal/stage418/bends/U2_table.csv). In the last file, subtract “usual missed spot” from “usual total” to get the inactive result.

## What explains the result

1. **Competition for the match.** In [the landscape experiment](../causal/stage387/out/result.txt), the same faint disc and its causes stay shared. Let four more cues agree between images and the number of runs retaining the disc at 50,000 steps drops from 10/10 to 4/10 at fixed width. Median bias using the painted view rises from .14 to .59. Stripes show the same direction. The matching task itself gets easier. Use this experiment to explain competition, and the brain comparison for ranking models on a common test.
2. **What the network keeps depends on where we look.** In [all ten landscape misses](../causal/stage387/inside/out/result.txt) the preceding layer still predicted the factor well. The untrained layer also performed well and was much wider. [Simulated brains](../causal/stage418/bends/inside_W.txt) show an earlier layer can deteriorate too. Report what a specified predictor recovers at a specified step. Avoid claims of permanent loss.
3. **Check the attribution.** In [a separate simulated study](../causal/stage303/out/rules.txt), supplying the true missing anatomical measurement reduced the extra bias difference from .054–.062 to about zero. Repeat that control on the opening figure's models. Measure the change in the gap between active and inactive studies. The inactive cost may remain.
4. **Real scans establish practical limits.** In [1,354 people across four other studies](../causal/stage425/AFTER.md), matching small regions as well as whole scans reduced average simulated bias from .400 to .346. Only 39 of 146 volumes saw at least half the unadjusted bias removed. Networks were frozen, prediction models refitted within those cohorts. Transfer to an entirely held-out cohort sometimes failed. Treatments and outcomes were simulated throughout.

## What would change my review

**First priority.** Specify the comparison above before any new runs. Use new paired training seeds, a fresh simulated sample of the same size and fixed evaluation code. Keep the true effect, scans, training budget and other seven causes fixed. Vary the faint factor's influence from zero to full, with a midpoint. Report the difference in bias between training methods at each level and the difference between those gaps. Show paired uncertainty over training runs separately from uncertainty over simulated studies. Report the spread of estimates and total error as well as bias.

**Most valuable extension.** Predict the result before opening the new treatment estimates. For each factor, measure how much of its variation each model predicts on separate validation images. Use the same features and procedure for every factor. Test whether the factors with the biggest prediction gains also show the biggest drop in extra bias when activated. Compare against predicting the same gain for all factors. Report every factor, including failures. For correlated factors, also test predictions based on the errors that different factors share.

Predicting a change of winner is harder. A gain on one factor must outweigh the bias cost on the others. Estimate that cost from independent development studies, freeze the prediction of which model wins with each factor active, and score it on untouched studies against always picking the better matcher. This is a test with known causes. It cannot certify an unknown confounder in patient data.

**If time allows.** Include a second image family. Use the saved 4,000 and 20,000 step models to test whether selecting by held-out matching loss also picks the worse step for adjustment. If only the spot's contribution changes reliably, narrow the claim to that finding. If the ranking flips, report exactly where and for which adjustment method.

**Controls.** Include the tuned reconstruction model, simple local image statistics, and the layer before the output with the same feature budget and prediction procedure. The [tuned comparison](../causal/stage437/RESULTS.md) and [simple statistics](../causal/stage418/ATTEMPTS.md) limit broad claims of superiority. [A second training task](../causal/stage418/bends/U2_result.txt) helped or hurt total bias depending on the adjustment method. Vary the penalty within the same estimator before assigning a cause. [Memorisation](../causal/stage440/NOTES.md) is measurable, but its contribution to the anatomy gap remains uncertain.

**Writing.** Use [Yao et al., Theorem 3.2](https://arxiv.org/pdf/2311.04056#page=4) to motivate the question. Its population objective and assumptions do not guarantee recovery by this finite training procedure. Treat the rule predicting bias from unexplained variation as an approximation. Distinguish the original time-to-recovery test from descriptive endpoints, respect paired seeds, disclose reuse of the 272-person evaluation set, and put graph discovery and compression in the supplement. The [ICML 2027 evaluation contribution type](https://icml.cc/Conferences/2027/ContributionTypes) fits if the reusable test is central.
