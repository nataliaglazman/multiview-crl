# Stage 437: results (29 Dec 2026, 16:02 GMT; the second program agrees)

NOTES.md holds the frozen rules. ADNI, 272 people, 2 mm, 8 mm layer.

- **NO CLEAR LEAD INSIDE BETWEEN TUNED NETWORKS:** tuned contrastive .310, tuned autoencoder .303; +.006 [.000, .012], pairs +.009 +.010 +.001.
- **In the codes contrastive stays ahead:** .283 against .238, +.045 [.028, .064].
- Tuning contrastive changed the code (+.017 [.010, .026]) and not the inside (+.001 [-.003, .004]). Tuning the autoencoder changed the inside (.246 to .303) and not the code (.247 to .238).
- Inside minus code (from `draws.npz`, described): tuned contrastive .027, tuned autoencoder .065, untrained .117. Part of it is size: 8,192 numbers against 512.
- Bias left (described; one program only), tuned contrastive less than tuned autoencoder: inside .006 [.002, .009] gentler, .004 [.001, .006] usual, which is next to nothing; codes .017 [.007, .030] and .019 [.012, .027] (.408 against .425; .481 against .500). Tuning lowered the contrastive code's bias by .019 [.014, .024] with the gentler adjustment, by nothing with the usual one.
