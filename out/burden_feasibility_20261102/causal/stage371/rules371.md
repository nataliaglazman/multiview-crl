<!-- RULES START -->
## Rules, as given by the project's assistant (word for word)

Question 1 (main): Se minus T40 (stage333 Se seeds 42,1,2 step 20000; stage353 T40 step 40000), bias, one scan, 2 mm. Question 2 (main): F16 (stage330 joined) minus R1 (1 mm whole-brain contrastive, own best step), bias, one scan and both scans. Others, reported beside: Se-Qe; R1e-P1e; ER-R_stop; ER-W16 (W16 one copy); F16 seed 42 - Ap seed 42 (one copy each); Se - 64 principal components (one copy). Reading (R2) reported for every comparison too. No causal graph test. ER is NOT compared with Se (6 mm against 3 mm shifts).

Method as stage 344: 982 people, same 5 folds and seed, scored on the 272; 100 studies per measure, true effect 1, draws seeded by measure name; gentler adjustment (a tenth of the penalty) counts, usual one shown beside; one scan = T1 and FLAIR scored apart then averaged; both = side by side; middle of three runs; 1,000 draws of people and runs, 95%.

New: the number that counts is the MEAN OF THE FOUR FAMILY MEANS (inside volumes 48, area 69, cortical volume 68, thickness 68); plain mean over 253 beside it; always show the 84, the other 169 and each family apart, and the bias left by each code as well as gaps. Comparisons with a one-copy code: resample people only, say "for this one copy", no verdict. Near-twins: 5 pairs inside the 982 (T1 r >= .80; method in stage353/tune353.py "closest"); run question 1 again with each pair in one fold. Bias rule: with the usual adjustment, mean absolute error of (bias with nothing adjusted x (1-R2)) over the 169 new measures, limit .04.

Gates, all checked before any comparison is opened: G1 checksums match those saved by the codes' own stages; G2 for arms already scored, the 84 repeat the saved bias and reading within 1e-6; G3 fourteen measures scored in a different chunk give the same numbers; G4 a code with its people shuffled leaves the no-adjustment bias within .02; G5 supplying the true measure leaves |bias| <= .02 on average in every family.

Verdicts (lines: bias .02, reading .01; above 0 is better for the first named): Real difference = gap at least the line and interval on one side of 0. No difference that counts = whole interval closer to 0 than the line. Clear but small = interval on one side of 0, gap under the line, interval reaches past the line. Cannot tell = anything else. Question 1 must also keep its verdict with twins grouped and move by less than .005; otherwise the twin-grouped version is the one reported.

Nothing is added or dropped after results are seen; anything noticed later is exploratory. Already seen before writing: R2 over all 253 for contrastive, region codes and an older autoencoder (lead .056 on the 84, .031 on all 253); no bias outside the 84; a rough guess of about .02 for the one-scan bias lead.

## How I carry them out (mine, written at the same time)

- **Names.** Se, contrastive at 2 mm; T40, stage 353's tuned autoencoder; F16, 16 regions at 1 mm; R1, whole brain at 1 mm; Qe, stage 344's autoencoder; R1e and P1e, contrastive and autoencoder at 1 mm, step 20,000; ER, 16 regions at 2 mm;
  R_stop, whole brain at 2 mm; W16, 16 whole-brain networks at 2 mm; Ap, region autoencoder at 1 mm, partner's step; "64 components", the scan's 64 principal components (stage 317's image_s0, as stored, 64 numbers a scan).
- **Scans.** Every comparison is computed with one scan and with both. Question 1's answer is the one-scan row; its both-scans row is printed beside it.
- **Words** go only to the mean of the four family means, for bias (gentler adjustment) and reading, and only where both codes have three copies. The 84, the 169, the families, the plain mean and the usual adjustment are shown with
  intervals and no word.
- **Chunks: 18.** 0 to 5 are the 84 in stage 344's own six chunks, so G2 compares like with like; 6 to 17 are the other 169.
- **G1.** Checksums as saved in: stage 344 (Se, R1e in its code; Qe, P1e in its log), stage 353's log (T40), stage 339 (F16), stage 328 (R1), the job files since stage 305 (ER, R_stop, 64 components). **No earlier stage saved one for W16 or Ap when
  it made them.** W16's is the one stage 366 used; Ap's is today's. For these two, G2 is the real check.
- **G2.** Largest distance over price, reading, bias (every adjustment) and spread, all resamples. The 64 components were scored on the 84 with both scans only (stage 323), so one-scan numbers have nothing to repeat. The bias with nothing adjusted
  must also be the same for every code (1e-6).
- **G3.** One measure from each of chunks 0 to 13, scored together, for Se and T40 (T1) and F16 and R1 (both scans). "The same numbers" = within 1e-5: stage 257 found that rounding can flip a tie between two settings of the reader, which moved a
  reading by up to 1.4e-6.
- **G4.** Se with its people shuffled, T1 and both scans; the mean of the four family means, gentler.
- **G5.** The mean over a family of each measure's own |bias|, gentler adjustment, at most .02 in each of the four. (The stricter reading. On made-up measures with 982 people it came out at .012, nearly all from drawing only 100 studies.)
- **Twins.** T1 scans at 2 mm, voxels that are not empty in at least half of the 982, correlation of .80 or more. Whatever pairs that finds are used, and the number is printed beside the 5 expected. The second person of a split pair moves to
  the first one's fold; everybody else stays. Se and T40, T1 and FLAIR.
- **Bias rule.** For each code, each of its runs: |bias found - bias with nothing adjusted x (1 - R2)| for each of the 169, averaged; then the middle of the runs. Holds at .04 or less. Shown for every code; one scan and both.
- **If a gate fails,** the job writes which one and its size, and no gap or code's bias is written or printed.
- A second program counts every gap again from the part files.

## Expected (mine, before any score)

Question 1: the one-scan lead stays on contrastive's side but shrinks: real 45%, clear but small 35%, cannot tell 20%. Question 2: regions leave less bias, real, one scan 85%, both 85%. The bias rule holds: 90%.

## Limits, named beforehand

- Three copies a model, or one. The same 272 people have judged many stages.
- The reader is not fitted again for each draw of people (Part B, not approved), so the intervals leave that out.
- Many of the 253 measures overlap: a cortical volume is roughly area times thickness.
- One measure at a time drives each simulated study.
<!-- RULES END -->
