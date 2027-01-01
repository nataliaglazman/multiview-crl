# Stage 472: the autoencoder's version of our best code in new people (AMIGO, 1 mm)

Claimed 30 Dec 2026, 14:15 GMT. Questions, codes and rules are the project's assistant's (note of 14:14 GMT), after Natalia's "let's do it" (`APPROVED`); lines marked (exact) were made exact here. Written before any AMIGO reading of the autoencoder's parcels. Saved networks, no training.

## Question
The whole brain with small matches + 16 parcels reads .447 in 1,354 people of four other studies (stage 466). Does the autoencoder's version of this code hold there too, and is ours ahead?

## Codes (T1 and FLAIR side by side, 1,024 numbers a scan; s = 42, 1, 2)
- OURS(s) = P'(s) + W(s), exactly as in stage 466's rule 4: stage 330's 16 parcels at their own stopping steps, stage 421's whole brain at step 20,000.
- AE(s) = AP + AW(s). AW(s) = stage 427, step 20,000, saved for AMIGO by stage 460. AP = stage 352's 16 autoencoder parcels, seed 42, **the only copy**, each at the step where stage 352's main reading takes it (the stop of its contrastive partner, stage 330's seed 42 in that region).
- (exact) AP is exported here by stage 425's program, which made P'. Described only: the same 16 networks at step 20,000 (APlate).

## Reader
Stage 466's rule 4 program, plain, unchanged: 146 GIF volumes, study means and head size out, five folds, 1,000 draws of people inside their study and of the three copies, 95% intervals.

## Rule A: does the autoencoder's join hold? AE(s) less AW(s)+AW(t), t the next seed, mean over s
At least +.010, interval above 0 and all three s above 0: **THE AUTOENCODER'S JOIN HOLDS IN NEW PEOPLE**. Else **NOT SHOWN**. The other control, two copies of its parcels, doesn't exist; this has to be said.

## Rule B: OURS(s) less AE(s), mean over s (stage 460's words)
**LEAD**: at least .015, interval above 0, all three s above 0. **SMALL LEAD**: interval above 0 and all three s, but less than .015. **LEVEL**: the interval includes 0 and lies within .015 of zero. The same the other way round: **THE AUTOENCODER IS AHEAD: LEAD / SMALL LEAD**. Else **CAN'T TELL**.

## Described only
AP alone against each P'(s) alone, and how far the three P'(s) differ from each other; P'(42) for all three s on our side; APlate alone and in the join; bias left (gentler, usual) and measures at least halved, for OURS, AE and their parts; T1 alone, FLAIR alone; each of the four studies; both kinds of volume and the main structures (hippocampus, ventricles).

## Checks
In the export, each stops it, E1 to E3 before any AMIGO scan is opened (stage 425's):
- E1 every one of the 32 checkpoints is there, of the right step and seed, trained on ADNI's 1 mm set alone, (exact) as an autoencoder (rebuilding only), and its report names the same run.
- E2 nobody is there twice or in the ADNI set. E3 ADNI's test people get their saved codes again, both scans, within .001 of a unit's spread (AP: stage 352's joined file).
- E4 scans scaled as ADNI's (mean 0, spread 1 within .02), the two scans differ. E5 everything finite, the codes of the two scans differ.
- (exact) The scoring matches every code to the volumes by the person's row, study and the list's checksum, and AP's rows are stage 425's rows in the same order.

In the scoring:
1. Known readings come back within .001, every copy: OURS (.447), two whole-brain copies (.417), two parcel copies (.422), W (.402), P' (.411), all as in stage 466, and AW (.404) as in stage 460. Else no answer is written.
2. Exchanged people (inside each study, OURS(42) and AE(42)) read at most .01 and at least -.05. Smallest denominator above 0, study means left below 1e-9, the two ways of choosing the penalty at most .015 apart. If one fails, both answers are CAN'T TELL (A CHECK FAILED).
3. A second program, written apart, agrees within .0005 on every reading and interval of rules A and B, and gives the same words. Else the job ends with FAILED and no answer is written.
4. Bias: OURS(42) and W(42) come out as saved by stages 466 and 460 (5e-4), and every code meets the same made-up studies (1e-9). (exact) The saved bias of OURS (stage 466), W and AW (stage 460) is used as it is; AE, P' and AP are new. If this fails, only the bias is withheld.

## Limits, to be said with the result
- AP is one trained copy, shared by all three AE(s). So "all three s" is a weaker check, and the intervals don't hold the luck of training it again. How far the three P'(s) differ shows how much one copy can mislead.
- AP stands at the steps chosen for its contrastive partner, not at its own best steps.
- The two whole-brain networks differ in their small matches: ours match T1 with FLAIR, the autoencoder's stay inside one scan.
- The same 1,354 people have judged several stages.

## Privacy
Files with one row a person stay in `adni/stage472/` on the cluster. Only group results come back; the jobs refuse an output that holds a participant's ID.
