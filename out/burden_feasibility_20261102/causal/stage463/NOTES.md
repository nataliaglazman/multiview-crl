# Stage 463: the tuned pair from two other ADNI splits, on the AMIGO people

Rules by the project's assistant, 30 Dec 2026, 06:53 GMT, written down before any code of this stage and before any AMIGO code of these eight networks existed; its words stand in quotes, what was made exact stands below them. Natalia's own yes (30 Dec 06:52:31 GMT, "Both tests") is in `approved.txt`.

## Networks

> Networks: stage 438's eight (runs in adni/stage438/runs): contrastive ..._codebatch_b64_..., step 20,000, and autoencoder ..._uniform_lr3e4_..., step 40,000; splits a and b, seeds 42 and 1: four pairs (same split and seed).

Exact: letters v (contrastive) and w (autoencoder), pairs a42, a1, b42, b1. Trained on `adni/stage418n2/a/bank_n4_96` and `.../b/bank_n4_96`. The networks of a split and seed 42 share the first weights' seed only; the pairs are counted as four, though two share a split.

## Reading

> Stage 460's export and scoring with another list of networks: same people, volumes, folds, draws, reader, checks. E3 compares with stage 438's saved ADNI codes. As known readings let stage 460's t and u (copies 42, 1, 2) come back within .001. Exchanged people: copy 42 of split a of both, plus t42.

Exact: 1,354 people, 146 volumes. Checks E1 to E5 and C0 to C3 as in stage 460's NOTES.md, with t and u for n, c and a. E1 also asks that a network was trained on the scans of its own split (the whole path is compared). E2: nobody is among the ADNI people of either split. E3's people are each split's own 272 test people. If the left-out formula fails a check for any set, all answers and the bias are read with penalties chosen on people kept apart (stage 431's rule).

## Question

> Question, contrastive minus autoencoder, both scans, mean of the four pairs; the draws take people inside their study and the four pairs. CLEAR LEAD: at least .03, 95% interval above 0, all four pairs ahead. LEAD: at least .015, the same otherwise. SMALL LEAD, LEVEL, THE AUTOENCODER IS AHEAD, CAN'T TELL as in stage 460, with four pairs.

> "Tuned against tuned, contrastive's code reads clearly more in other studies, whichever ADNI people it was trained on" only with CLEAR LEAD.

Exact: in each of 1,000 draws the four pairs are drawn with replacement (stage 425's function, for four). SMALL LEAD: interval above 0 and all pairs ahead, below .015. LEVEL: the interval includes 0 and lies within .015 of zero. The autoencoder ahead: LEAD (at least .015) or SMALL LEAD, the other way round. Sizes unrounded; an end exactly on a line counts as within. Exchanged people above .01 or below -.05: CAN'T TELL.

## Described only

> Described: each split alone, T1 and FLAIR alone, each study, fitted on three studies and used on the fourth, bias (both adjustments), measures.csv.

Also the main structures by name. The bias of t and u is stage 460's saved one (same reader), shown beside.

## Known before

- Stage 460: t .373, u .319, +.055 [.050, .060] in these people. Stage 438, on ADNI: +.019 [.011, .028] in these two splits, against +.048 in the usual split. So the usual split may have flattered the lead; this stage asks whether the AMIGO lead depends on the split too.
- The tuned autoencoder read no more than the plain one in these people (both .319). CLEAR LEAD would not say that contrastive leads an autoencoder with small matches; stage 460's question 2 (+.024) and stage 464 are about that.
- The two splits share 159 validation people and most of their training people. Four pairs are not four independent samples of ADNI.

## Limits

As stage 460's: volumes only, mostly healthier people, GIF most likely worked on the T1 scan. Intervals over four pairs from two splits are too narrow, therefore all pairs must agree. Different lengths of training (20,000 and 40,000 steps).

## Jobs

> One export (at most 3,600 s over all starts), one scoring job without a card.

Each may be sent again after a crash, not after a stop by a check. The export keeps finished networks, the scoring finished readings and biases.
