# Stage 466: a third, smaller parcel size, and measures that weigh the sizes themselves (1 mm)

Claimed 30 Dec 2026, 07:43 GMT, after Natalia's question of 07:36:59 GMT: "Can we combine multi scale parcels in some smart way to improve the models?" The questions, codes and rules are the project's assistant's (notes of 07:41, 07:43 and 07:47 GMT); lines marked (exact) were made exact here. **Nothing is sent without Natalia's own yes, kept word for word in `APPROVED`.** One job without a graphics card, once. No training. Written before any reading of these joins.

## Question
Does a third, smaller parcel size add to our best 1 mm code, and does it help to let the measures weigh the sizes themselves?

## Codes (saved, T1 and FLAIR side by side; s = 42, 1, 2; numbers a scan)
- W(s): stage 421, whole brain with small matches, 512. P(s): stage 330, 16 parcels at step 20,000, 512.
- Q: stage 330, 64 small parcels, seed 42 only, 2,048. (exact) Joined from the 64 exports of step 20,000, not stage 375's file, which holds each parcel at its own stopping step.
- Best(s) = W(s)+P(s). Three(s) = W(s)+P(s)+Q. Copies = Best(42)+Best(1)+Best(2). Three(s) and Copies hold 3,072 numbers a scan each; nothing is cut.

## Reader
- **Plain:** stage 384's reader as it is (253 measures, 982 people in five folds, 272 people no network trained on are scored, 1,000 resamples of these people, 95% intervals).
- **Judged reader, shares per kind of measure (b2), for every code in rules 1 and 2.** Each size's numbers are scaled so that every size has the same total spread in the fitting people. Each size gets a share; shares add up to 1, in steps of 1/4, 0 and 1 allowed. Then the reader as it is; the penalty stays per measure. For each kind (ADNI: the four families; AMIGO, described only: its two kinds) the shares with the best mean cross-validated R2 of that kind are used. Sizes: Best W, P; Three W, P, Q; Copies the three W together, the three P together.
- (exact) Cross-validated means: the fitting people of a fold are cut into five parts; the whole reader is fitted on four and judged on the fifth. The five parts are the same people for every share and every code. The reader's own left-out error is not used to compare shares, because its second, curved step is judged on leftovers of people the first step has already seen. The 272 people of a fold's scored part never take part in its choice.
- (exact) For Best, plain is the same as shares of 1/2 and 1/2, because W and P have as many numbers. For Three, plain gives Q four times the weight of W or P.
- Described only: plain; shares per measure (b1); one set of shares for all measures.

## Rule 1, reading, both scans: Three(s) less Copies, both with b2, mean over s
**A THIRD SIZE ADDS**: at least +.010, 95% interval over people above 0, all three s above 0. **NOTHING EXTRA**: upper end below +.010. Else **CAN'T TELL**.

## Rule 2, the mix: b2 less plain for Best(s), both scans, mean over s
**THE MIX HELPS**: at least +.010, interval above 0, all three s above 0. **NO GAIN WORTH HAVING**: upper end below +.010. Else **CAN'T TELL**. The same difference for Three(s) is described.

## Rule 3, bias left, both scans, plain codes, stage 454's program: Copies less Three(s), mean over s
An adjustment (gentler, usual) counts if Three leaves at least .010 less, the interval is above 0 and so are all three s. **LEAVES LESS**: both count. **IN PART**: one does. Else **NO CLEAR DIFFERENCE**. Beside it: measures with bias at least halved, of 245.

## Rule 4, new people: AMIGO's 1,354 people, 146 volumes, stage 425's rules, the corrected reader (stage 431's third scoring, as in stage 460), plain
Changed by the project's assistant 30 Dec 2026, 07:47 GMT, before any reading: plain reader on both sides, two controls.
Best'(s) = W(s) + P'(s), the 16 parcels **at their own stopping steps** (stage 425 saved only these; not the step-20,000 parcels of rules 1 to 3). Two controls with as many numbers: W(s)+W(t) and P'(s)+P'(t), t the next seed (42 with 1, 1 with 2, 2 with 42). Mean over s.
A control is beaten if Best'(s) reads at least +.010 more, the interval is above 0 and so are all three s. **JOINING TWO SIZES HOLDS IN NEW PEOPLE**: both are beaten. **IN PART**: only one is. Else **NOT SHOWN**.
- (exact) Intervals are stage 425's: people drawn again inside their study, and the three copies.
- If a check of the corrected reader fails (gate 7), the answer is **CAN'T TELL (A CHECK FAILED)**; the job doesn't change its way of choosing penalties, and rules 1 to 3 stand.
- Described: Best'(s) with shares per kind; the same two differences in ADNI with the same version of the parcels, plain; bias left in AMIGO (plain).

## Described only
Three(s) less Best(s); T1 alone and FLAIR alone; kinds of measure; 12 medial temporal measures, hippocampus, ventricles, lesion load; W+Q without P; the mean shares each kind chose; the mix for the autoencoder's version (stages 352 and 427) and the lead over it with the mix on both sides; Best(42) with a Q whose people are exchanged.

## Gates; if one fails no answer is written
1. Every code: the same 1,552 people in the same order, the size named, finite, step 20,000 where named; no code twice in a join. Q's 19 parcels whose own stopping step was 20,000 equal stage 330's joined file in both scans, and over all 64 parcels each scan is more like its own scan in that file than like the other scan (mean likeness).
2. Plain: Best(42) reads .352 and the mean of Best .348 within .001; Best, the 16 parcels and W come out as in stage 454 (1e-4 in any measure and resample), the autoencoder's join as in stage 457 (1e-4).
3. This program's own way through the products gives the plain reader again, and for Best shares of 1/2 and 1/2 do too (1e-4).
4. Exchanged people: Three(42) with all its people exchanged reads at most .01, plain and b2.
5. Bias of Best(42) comes out as in stage 454 (5e-4), with the same made-up studies (1e-9); the readings saved beside each bias are the reader's own (1e-6).
6. The second program, written apart, agrees within .0005 on every reading of rules 1, 2 and 4 and on their intervals, and gives the same words.
7. AMIGO: W's three readings come out as in stage 460 (.001); smallest denominator above 0; study means left below 1e-9; the two ways to choose the penalty at most .015 apart; exchanged people between -.05 and .01. (exact) A failure here changes only rule 4's answer.

## Limits, to be said with the result
- Q was trained once, and all three Three(s) share it. Copies is one code for all three s. So "all three s" is a weaker check here than with three separate pairs.
- The reader is fitted on people of whom most trained the networks (710 of the 982; only the 272 did not). Their codes are partly learned by heart, so the shares chosen on them may not be the best ones for new people.
- Rule 4 tests W with the 16 parcels at their own stopping steps, and not the third size: the 64 small parcels aren't saved for AMIGO.
- The same 272 people have judged many tests in this study, and stages 375 and 376 had already seen the small parcels help the medial temporal measures there.
- ADNI's intervals hold people, not the luck of training another copy.
- A gain here may help an autoencoder as much: there is no autoencoder with 64 parcels.

## Privacy
Files with one row a person stay in `adni/stage466/` on the cluster. Only group results come back; the job refuses an output that holds a participant's ID.
