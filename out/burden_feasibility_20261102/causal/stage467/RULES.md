# Stage 467: beside the same small-matches code, does contrastive add more than an autoencoder? (2 mm, saved codes, no training)

Claimed 30 Dec 2026, 08:39 GMT. Natalia, about 08:37 GMT: "yes. run the whole test", on the offer to write these rules and, once stage 462 has finished, send one scoring job without a GPU. One job; after a crash it may be sent again, after a failed check it may not. Written while stage 462 was still training: none of its readings existed.

## Why
Contrastive's lead is small with both scans because its T1 and FLAIR codes say nearly the same (usual 2 mm networks: the second scan adds +.005, the autoencoder +.032), and small matches, which mend that, help the autoencoder as much. The idea to test: a code in two halves, a shared half from the T1-FLAIR match and an own half from small matches inside each scan. The autoencoder can be given the same own half. So the idea is only worth training if the match adds more beside that half than rebuilding does. Here the halves come from networks trained apart.

## Codes (2 mm, 512 numbers a scan each, seeds s = 42, 1, 2)
- **t(s)**: tuned contrastive (stage 404, step 20,000). **a(s)**: tuned autoencoder (stage 353, step 40,000). **e(s)**: plain autoencoder (stage 344), because its code reads more than the tuned one's (.247 against .238).
- **k(s)**: small matches only, inside each scan (stage 462's local-only networks, step 20,000).

**Half and half:** each code is cut to its 256 strongest components for each scan, worked out on the 1,121 training people without labels, and turned so that all 256 numbers have the same size (stage 384's `top`). Two halves side by side make 512 numbers a scan.
- **C(s)** = t(s) + k(s). **A(s)** = a(s) + k(s). **E(s)** = e(s) + k(s). The k half is the same file in all three.
- **D(s)** = k(s) + k(next seed): two small-matches networks, no match and no rebuilding.

## Reader
Stage 384's and 447's, unchanged: 253 FreeSurfer measures, the four kinds counted alike, 982 people in five folds, scored on the 272 that no network trained on, 1,000 paired resamples of people and networks, 95% intervals.

## The question: R2 of the 253 whole measures, both scans
**WORTH TRAINING** only if all three hold:
1. C minus A: mean at least .015, interval above 0, all three seeds above 0.
2. C minus E: the same.
3. C minus D: mean above 0. (Otherwise two small-matches networks do as well, and a lead would only come from weaker partners.)

Otherwise **NOT WORTH TRAINING**. Said beside it, for C minus A and for C minus E: LEADS (as in 1), ABOUT THE SAME (whole interval inside -.015 to +.015), AUTOENCODER LEADS (the reverse of 1), CAN'T TELL. Numbers unrounded. Even WORTH TRAINING starts no training; that needs Natalia's yes.

## Described only, no word
Own parts of all 253 and of the faintest 64; T1 alone, FLAIR alone, their mean; the four kinds of measures; bias left by both adjustments for C, A, E and D; the same joins uncut (1,024 numbers a scan); A with the tuned autoencoder at step 20,000; t, a, e and k alone; C against stage 420's one network with both tasks (.321); how much of each code's spread its half keeps.

## Expected
C about .325, A about .315, E about .318, D about .32. WORTH TRAINING 30%.

## Gates; if one fails there is no answer
1. Every code holds the same 1,552 people in the same order, 512 numbers a scan, all finite; saved codes have their known checksums; k is from step 20,000 and has the checksum that its training job wrote.
2. The usual pair (stages 333, 344) and t and a read as in stage 447 (.0005).
3. k reads as in stage 462's own scoring, whole measures and own parts, each choice of scans, all draws (.0001).
4. C with its people exchanged reads below .03.
5. The readings beside each bias are the reader's own for that code (1e-6).
6. A second program works the answer out again from the group draws.

## Limits, to be said with the result
- Two networks trained apart, then cut: it is not the split code itself. Training both halves in one network could do better or worse.
- The same 272 people have judged many tests here. Intervals cover people and three networks, not the search over ideas.
- Tuning was not equal: six set-ups for contrastive, four for the autoencoder.
- Three seeds; one resolution.

## Privacy
Files with a row a person stay in `adni/stage467/` on the cluster. Only group results come back, and the job refuses an output that holds a participant's ID.
