# Text for the draft from experiments 1 to 4 (stages 477 to 480)

Proposals only: both versions of the draft are unchanged. Section numbers are those of the longer draft (`new-text/main-text.md`); the shorter version of this evening (`new-text/short-version/`) has its own part at the end. Section 6.3 waits for stage 470.

## Experiment 1 (stage 477): the implanted factor. Ready.

LD brings the factor back in FLAIR in three of three runs, and not in T1. For RC a gain is not established.

| R² of the implanted factor, 431 held-out participants | T1 | FLAIR | Runs |
|---|---|---|---|
| InfoNCE | −0.10 | 0.30 | 3 |
| + LD | 0.01 | **0.64** | 3 |
| + LD, NP | 0.01 | 0.57 | 3 |
| + RC (other view) | 0.04 | 0.36 | 3 |
| + LD with coarser detail | 0.04 | 0.53 | 1 |
| + LD as on the simulated scans (targets from the scan before its random displacement) | 0.00 | 0.55 | 1 |
| *Contained in the targets of LD, no network* | *0.02* | *0.68* | |
| *Contained in the targets with coarser detail, no network* | *0.47* | *0.83* | |

**Section 6.1, after "instead of 0.00 and 0.14 (Appendix H.3).":** the first two sentences are the wording fixed before the result, with the numbers filled in.

> On the ADNI scans, LD restores the implanted factor from FLAIR (R² = 0.64 instead of 0.30, three of three runs) but not from T1 (0.01), where its targets barely contain it (0.02). Targets that contain the factor are not sufficient (0.04 from T1 with coarser detail added, whose targets contain it with 0.47; one run). For RC, a gain is not established (0.04 from T1 and 0.36 from FLAIR; differences 0.04 [−0.02, 0.10] and 0.05 [−0.03, 0.14]).

- The sentence before it speaks of the simulated scans, where "a variant of LD" restores the lesion in both views. On ADNI the same variant gives 0.00 and 0.55 (one run). That belongs at least in Appendix H.3.
- After NP, LD still reads 0.57 from FLAIR.
- Neither objective costs anatomy on these scans: mean R² over the 253 measures 0.32 with LD and 0.31 with RC, against 0.27.

**Limitations.** Instead of "The repair is partial, with R² of 0.32 to 0.35 for our best representations, and":

> The repair is partial. LD restores the implanted factor in the FLAIR representations but not in those of T1, most of the region-specific variation remains missing, and our best representations reach an R² of 0.32 to 0.35 over the brain measures.

The rest of that sentence (projection tested only with LD) is out of date, see experiment 2.

**Three places that promise more than experiments 1 and 4 show:**

| Place | Now | Proposed |
|---|---|---|
| Abstract | We then restore sufficiency without labels. | We then recover part of the missing information without labels. |
| Introduction, paragraph title | Sufficiency can be restored without labels. | Part of the missing information can be recovered without labels. |
| Section 6.1, paragraph title | The missing information is recovered. | Part of the missing information is recovered. |

The rules asked for "in part" in the abstract only if LD had failed in both views. With one view of two, and most of the region-specific variation still missing, I'd say it all the same.

**Optional, for the Discussion (described, not tested as a cause).** Why does the factor stay out of T1 although the coarser targets contain it? In training participants these targets are predicted from the representation with R² = 0.96, in held-out participants only with 0.18 (T1) and 0.20 (FLAIR). With LD it is 0.95 against 0.65 and 0.70.

> An auxiliary objective can also be solved by memorisation. The targets with coarser detail are predicted with R² = 0.96 in the 1,121 training participants but only with about 0.2 in held-out ones. Like a solved match, a memorised target no longer rewards encoding what is missing.

**LD or RC in bold?** I'd keep LD. It is the only one of the two that is shown to bring back a factor of which we know that it is missing (in simulation in both views, on ADNI in FLAIR). RC holds better on displaced scans and gets its sentence in "Remaining sensitivity".

**Rows for Table 1 (optional).** The R² are above. The retrieval accuracy is missing: the training log counts it among the validation participants only (InfoNCE 100%, LD 100%, RC 99.5%), Table 1 among all 431 (InfoNCE 99.1 to 99.5%), so the two can't be mixed. Counting it takes one more small processor job.

## Experiment 4 (stage 480): region-specific shared variation. Ready.

**Section 6.1, "The missing information is recovered", after the first test:**

> The second test, which does not involve the targets of LD, agrees: the share of region-specific shared variation rises from 0.15 to 0.25 (difference 0.098 [0.085, 0.113]), although most of it remains missing. RC raises it similarly (from 0.18 to 0.25 at 1 mm).

- Section 4 keeps "about one sixth (0.17 to 0.19)". That is the 1 mm encoder; at 2 mm it is 0.15.
- Beside it, in the appendix: autoencoder + LD 0.245, the 512 LD features without a network 0.225, tuned autoencoder 0.100.

## Experiment 3 (stage 479): the repair in the four external cohorts. Ready.

The encoders and the projection were trained on ADNI only. LD with NP leads InfoNCE in each cohort, NP costs nothing, and the change of brightness is less decodable than with InfoNCE.

**Table 4, new last row:**

| | Evaluated on | InfoNCE | + aux. | Difference |
|---|---|---|---|---|
| LD, NP | External, 1,354, 2 mm | 0.350 | 0.406 | 0.056 [0.051, 0.062] |

**Section 6.1, Results.** Instead of "The gain of LD is confirmed on two new splits of ADNI with all encoders retrained, and that of RC at a resolution of 1 mm and in the external cohorts, where it is present in each cohort separately.":

> The gain of LD is confirmed on two new splits of ADNI with all encoders retrained, and that of RC at a resolution of 1 mm. Both gains are also found in the external cohorts, in each cohort separately.

**Section 6.2, after "(Table 5, pre-specified criteria, three of three runs).":**

> The projection learned on ADNI also applies to the external cohorts. LD with NP reaches a mean R² of 0.41 there, against 0.35 for InfoNCE, and the change of brightness is decodable with 0.35 instead of 0.62. The sensitivity thus falls below that of InfoNCE, but less far than on ADNI.

**Abstract,** at the end of the sentence on the projection: "without reducing R², also in four external cohorts". Optional.

**Third contribution:** "replicated on new splits of ADNI and in four external cohorts" is now true of LD as well, not only of RC.

**Section 6.2, "Remaining sensitivity". Worth adding, described only (experiments 2 and 3):**

> RC does not have this weakness. On displaced scans it still reaches 0.30 to 0.31 on ADNI, and 0.37 to 0.41 in the external cohorts, where InfoNCE reaches 0.33 and LD 0.34.

| Mean R², probe fitted on scans as they lie | ADNI, as they lie | ADNI, displaced | External, as they lie | External, displaced |
|---|---|---|---|---|
| InfoNCE | 0.266 | 0.257 | 0.350 | 0.331 |
| + LD | 0.320 | 0.235 | 0.407 | 0.344 |
| + RC, other view | 0.311 | 0.299 | 0.391 | 0.375 |
| + RC, same view | 0.321 | 0.310 | 0.421 | 0.405 |

With NP, RC loses at most 0.005 in any of these columns, its brightness falls to 0.01 on ADNI and 0.30 to 0.31 in the external cohorts, and its position to 0.00 and 0.16 to 0.17. On scans as they lie, RC on the same view with NP reads as much as LD with NP on ADNI (0.316 both) and more in the external cohorts (0.420 against 0.406); RC on the other view reads less (0.307 and 0.390). On displaced scans both kinds of RC read more than LD (with NP: 0.295 and 0.306 against 0.244 on ADNI; 0.373 and 0.403 against 0.337). RC is thus the more robust repair. A return of the implanted factor is not established for it (experiment 1), so I'd keep LD in bold in Table 5.

**Section 6.3 (waits for stage 470):** with LD and NP the contrastive encoder leads the autoencoder by 0.006 [0.004, 0.009] in the external cohorts (0.406 against 0.400), a small lead by the pre-specified criteria.

## Experiment 2 (stage 478): agreement of the two representations. Needs your decision.

By Section 2, invariance means z¹ = z². After LD and NP the two representations of a participant agree less than those of InfoNCE (0.346 against 0.605, difference −0.259 [−0.268, −0.249]), and NP does not change that (+0.001 [−0.001, 0.003]).

**Cut the alignment step** (my recommendation for the longer draft):

| Place | Now | Proposed |
|---|---|---|
| Section 6, title | Restoring Sufficiency Without Giving Up Invariance | Restoring Sufficiency and Reducing Sensitivity to Appearance |
| Introduction | The resulting representations improve on both conditions. | The resulting representations encode more of the shared variation and are less sensitive to simulated changes in appearance. |
| Contribution 3 | A label-free repair that addresses both conditions | A label-free repair of sufficiency that adds no sensitivity to simulated appearance |
| Table 5, caption | Restoring both conditions on ADNI | Auxiliary objectives and nuisance projection on ADNI |
| Section 6.2 | Only their combination improves on both conditions at once. | Only their combination encodes more of the shared variation and is less sensitive to the simulated changes. |
| Limitations, new | | By the definition $z^1=z^2$, the repaired representations are less invariant than those of InfoNCE: a linear map predicts one view's representation from the other's with R² = 0.35 instead of 0.61. |

The abstract can stay: it claims only the sensitivity to appearance.

**Keep the alignment step.** All of the wording above stays as it is now. Table 5 gets one more row, and Section 6.2:

> Projection removes the sensitivity to the simulated changes, but the two representations of a participant agree less than those of InfoNCE (R² = 0.35 against 0.61). A linear map between the views, fitted without labels, restores the agreement (0.66) at a mean R² of 0.295.

It is close to the CCA step that you turned down as the method in November. It costs reading (0.316 to 0.295), and agreement alone is easy to raise: an untrained encoder reaches 0.65 after the same two steps, at a mean R² of 0.13.

**Table 5, in both versions:** the draft's own numbers stay, one column is new (agreement: how well a linear map predicts one view's representation from the other's, in both directions, 272 new participants), and three entries now rest on three runs instead of one or none (in bold).

| Method | Mean R² ↑ | Unique R², weakest third ↑ | Agreement, R² ↑ | Brightness, R² ↓ | Position, R² ↓ |
|---|---|---|---|---|---|
| InfoNCE | 0.266 | 0.075 | **0.61** | 0.60 | 0.26 |
| InfoNCE, NP | 0.263 | 0.075 | **0.60** | 0.00 | −0.01 |
| + LD | 0.320 | 0.101 | **0.35** | 0.73 | 0.68 |
| + LD, NP | 0.319 | 0.102 | **0.35** | 0.07 | 0.00 |
| + LD, NP, aligned (only if the step is kept) | **0.295** | – | **0.66** | **−0.01** | **−0.01** |
| + LD, other view | 0.293\* | 0.09\* | – | 0.62\* | 0.06\* |
| Autoencoder | 0.247 | 0.043 | **0.39** | **0.36** | −0.01 |
| Autoencoder + LD | 0.310 | 0.096 | **0.19** | 0.72 | **0.73** |

For the new column NP was learned from the 783 training participants whose scans are on the lab PC, not from all 1,121 (mean R² 0.316 and brightness 0.04 there, against the draft's 0.319 and 0.07).

**Two sentences of the draft that this result touches, whichever version you choose:**

- *Section 6.3, last sentence:* "only they are nearly invariant across modalities (Section 3)" is true of InfoNCE alone. With LD the contrastive encoder agrees less (0.35) than an ordinary autoencoder (0.39), and RC lies a little above it (0.43). Proposed: "and, without auxiliary objectives, only they are nearly invariant across modalities (Section 3)". It is part of 6.3, so it waits for stage 470.
- *Limitations:* "we tested the projection only with LD and only for brightness and displacement" is out of date. Proposed: "we tested the projection only for brightness and displacement". With RC the change of brightness falls from between 0.68 and 0.73 to 0.01, and the mean R² stays (0.311 to 0.307 with the other view, 0.321 to 0.316 with the same view).

## The shorter version (`short-version/main-text.md`)

It already holds experiment 2 (Table 1, Sections 5.2 and 5.3) and the 2 mm number of experiment 4 (Section 5.1), and it tells the repair as "sufficiency first, invariance afterwards", with a price. The alignment step fits that story: there it shows how much of the price can be repaid, and is not offered as the method. If this version goes on, I'd keep the step in it.

**Section 5.1, after "at a resolution of 1 mm.":**

> LD with the projection of Section 5.3 leads there as well, by 0.056 [0.051, 0.062] at 2 mm, and in each study.

"All four comparisons were pre-specified" then becomes "All five".

**Section 5.1, a new paragraph before "The recovery is partial." (experiment 1):**

> **The implanted factor.** On ADNI, LD brings the implanted factor of Section 4.2 back in FLAIR (R² = 0.64 instead of 0.30, three of three runs) but not in T1 (0.01), where the question hardly contains it (0.02). Containing it is not enough either. If coarser detail is added, the targets contain the factor in both scans (0.47 and 0.83), but it is still missing from the T1 representation (0.04, one run). For RC, a gain is not established (0.04 and 0.36).

By Section 2, a factor counts as retained only if it is decodable from *each* view. So "LD retains the implanted factor" would be wrong.

**Section 5.1, "The recovery is partial."** becomes:

> The recovery is partial. The implanted factor returns in one of the two views, and of the region-specific variation of Section 4.2, the representation captures 25% with LD instead of 15%. Most of it is still missing.

**Abstract:** "recovers part of the missing information without labels" is right as it stands.

**Section 7, after prediction 3 (optional).** The title of Section 5 says that an unsolved task keeps teaching. A task can also be solved by memory, and the same limit then returns:

> With few samples, a question can also be answered from memory. The coarser targets of Section 5.1 are predicted with R² = 0.96 in training participants but only with about 0.2 in held-out ones.

**Section 5.3, end of "Projection":**

> The projection learned on ADNI also carries over to the four further studies. The mean R² stays at 0.41, against 0.35 for InfoNCE, and a change of brightness is decodable with 0.35 instead of 0.62, less than with InfoNCE but not as little as on ADNI.

There the projection was learned from all 1,121 training participants (47 to 51 directions), and in Table 1 from 783 of them (76 to 78 directions). That belongs in the appendix.

**Section 5.3, last paragraph, after "(0.23 against 0.26)":**

> RC avoids this part of the price (0.30).

**Section 5.2, optional.** RC pays less than LD in general: agreement 0.43 (LD 0.35), position 0.03 (0.68), brightness 0.68 (0.73). Its rows for Table 1, same participants and runs:

| Representation | 253 measures | Agreement | Brightness | Position | 253 measures, displaced scans |
|---|---|---|---|---|---|
| InfoNCE | 0.266 | 0.61 | 0.61 | 0.26 | 0.257 |
| InfoNCE + RC | 0.311 | 0.43 | 0.68 | 0.03 | 0.299 |
| InfoNCE + RC, projected | 0.307 | 0.43 | 0.01 | 0.00 | 0.295 |
| InfoNCE + RC, projected, aligned | 0.278 | 0.71 | −0.01 | −0.01 | 0.268 |
| InfoNCE + RC on the same view, projected, aligned | 0.293 | 0.75 | −0.01 | −0.01 | 0.285 |
| InfoNCE + LD, projected, aligned | 0.295 | 0.66 | −0.01 | −0.01 | 0.235 |

By the pre-specified rule, RC on the other view with both steps does *not* read more than InfoNCE (+0.012 [−0.001, 0.027]); LD does, and so does RC on the same view (described only).

**README, "Not claimed, because the results are open":** both are read. Stage 479 holds. Stage 477: LD brings the implanted factor back in FLAIR, not in T1.
