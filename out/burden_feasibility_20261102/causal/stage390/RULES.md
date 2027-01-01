# Stage 390: how should the T1 and FLAIR codes be joined, and what does their difference hold?

Written 28 Dec 2026, before this stage's code and before any score. Natalia, 28 Dec 2026 09:26 GMT: "let's do 1 and 2", to
(1) one reader for both models that splits each pair of codes into average and difference and learns how much to trust each;
(2) reading the difference alone. Saved codes only, nothing is trained.

## Known before
1 mm, 512 units, 84 measures, both scans, stage 313's reader: contrastive (R1) side by side .410, averaged .442; autoencoder (P1t, partner's step) .385 and .374.
Lead side by side +.025 [.008, .041]; better way for each +.057 [.040, .071]. 2 mm (C512, A512): .000 and +.039.

## Codes and people
Main: R1 against P1t, seeds 42, 1, 2. Described: P1 (autoencoder at its own stop); the 2 mm pair C512 / A512.
982 people with measures; stage 313's five folds over all, scored on the 272 new people. 84 measures (stage 371's "old").

## The reader (the same for both models)
In each fold, every unit of each scan is scaled on the fitting people. s = (T1 + FLAIR)/sqrt2, d = (T1 - FLAIR)/sqrt2.
Similarity = that of s plus L times that of d. L = 1 is exactly side by side, L = 0 the average alone, L = infinity the difference alone.
L in 0, 1/16, 1/4, 1/2, 1, 2, 4, infinity; similarity = straight line plus a share (0, .1, .3, .6, .9) of a curved (RBF) part, 5 widths; 17 ridge penalties.
All are chosen per measure by leave-one-out error among the fitting people.
Fixed ways, with the same choice of everything but L: average (L=0), side by side (L=1), difference alone, T1 alone, FLAIR alone.

**Lined-up version.** The autoencoder's T1 and FLAIR networks were trained apart, so its unit 5 in T1 is not its unit 5 in FLAIR, and the plain average is no use to it. So the same reader is also run after turning FLAIR's code onto T1's (one rotation, fitted without labels on everybody outside the held fold), for both models. Side by side does not change under this. This is the fairest version for the autoencoder.

## Step 1, words
Lead = contrastive minus autoencoder, mean R2 over the 84 measures, mean of three runs; 95% interval from 1,000 draws of people and runs.
LEAD: at least .01 and interval above 0. NO LEAD THAT COUNTS: upper end below .01. CANNOT TELL: else.
The verdict needs the same word plain and lined up; if they differ, both are reported and the lined-up one leads.
The way of joining is settled if the one reader is, for each model, no more than .01 below that model's better fixed way. If not, the reader has failed and that is reported.

## Step 2, words (contrastive, plain)
- READS SOMETHING: the difference alone reads at least .02 with interval above 0 (people shuffled gives the floor). ALMOST NOTHING: upper end below .02. CANNOT TELL: else.
- Reading from d does not prove information that only one scan has: if the shared anatomy is stronger in one scan's code, d holds a copy of it. So the second question is what d adds:
  ADDS = one reader minus average alone. ADDS SOMETHING: at least .01, interval above 0. ADDS NOTHING THAT COUNTS: upper end below .01. CANNOT TELL: else.
- Noise or fewer numbers: side by side against "average plus somebody else's difference" (d shuffled over people, L = 1). If the real d does no better, it acts as noise.
- Lesion load (ST128SV) is named beforehand as the measure most likely to gain, since FLAIR shows lesions. Other single measures are described; with 84, some will look clear by luck.
Described: the share of d that s predicts in new people; everything for the autoencoder; the readings fitted and scored inside the 272 only (the networks never saw them, and match the 710's pairs better than new people's).

## Gates
G1 checksums of codes and code files. G2 stage 313's own reader repeats its saved R1 and P1t, side by side and averaged, within 1e-5 per measure. G3 nobody in two folds. G4 people shuffled: difference alone reads at most .02.

## Expectation
Step 1: the reader picks mostly L < 1 for contrastive and L near 1 for the plain autoencoder; the lead lies between .025 and .057 plain, and smaller lined up. Step 2: d reads something (.05 to .25) but adds under .01.

## Limits
The 272 were used by many stages. The readers are not refitted in each draw. This is reading, not bias.

## Added before any score (28 Dec 2026, after the project's assistant pointed at stages 188, 267, 272, 290)
The networks partly memorise their training people's T1-FLAIR match, so the difference is smaller in the 710 than in new people, and a reader fitted mostly on the 710 could weigh it wrongly. So:
- How alike the codes are, and how much of d follows from s, is judged on the 272 only; the size of d in the 710 is shown beside it.
- A second one reader, "chosen on new people": fitted on the same people, but L is chosen by the leave-one-out errors of the new people among them. If it changes a word of step 1 or 2, that is said, and that word becomes CANNOT TELL.
- The readings fitted inside the 272 only are shown beside each verdict.
Also known since the rules: stage 389 (Codex) read stage 313's saved scores: averaging adds .030 [.019, .045] to contrastive over the 84 and takes .011 from the autoencoder.
