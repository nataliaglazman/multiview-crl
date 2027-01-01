# Stage 446, arm 1: simulated brains, where the true graph is known

Written before any graph of this arm was drawn. Freeze time: `frozen_sim_at.txt`. Simulated people only, saved codes (stage 385), nothing trained. Runs on the lab PC.

**Question.** A code reads each brain factor with an error. If the errors of several factors come from the same scan, the factors look linked when they are not. T1 and FLAIR of the same person are two readings with separate errors. Does a test that only counts what both scans show ("across scans") take false links away?

**Data.** Stage 385's 1,000 new simulated people; seven factors, 6 true links, 15 pairs without one. Codes of ten numbers a scan: contrastive (10 networks), autoencoder trained with the same shifts (5), and beside them the older autoencoder (10).
Each factor is read from the code by a curved reader (kernel ridge, penalty by five folds) fitted on half of the people. The graph is drawn on the other half, then swapped; ten splits. PC, stable, any number of other factors, cutoff .05. Also with 311 and 177 of the 500 people.

**Versions.** One scan (T1 and FLAIR separately, mean given); the average of the two readings; one reader for both codes together; across scans (each scan its own reader; as an extra, the T1 reader for both); the true factors themselves.

**R1.** Main: 500 people, contrastive and the autoencoder with shifts (15 networks). A weaker test always draws fewer links, so false links are compared at the same number of true links found: the other version's cutoff is moved until it finds as many as across scans does at .05.
- **PASS:** across scans has at most half the false links of one scan, and of the average of both, and both 95% intervals over networks lie below 0.
- **NOTHING TO FIX:** one scan at .05 has less than half a false link more than PC on the true factors.
- else **FAIL.** Each kind of network is given its word too; the main word is that of the 15.
- Networks where the other version never finds as many true links are left out of the comparison and counted.

**Known.** Contrastive codes hold all seven factors, the autoencoder's miss lesion burden (stage 385). So part of its false links comes from what is missing, and this test can't mend that.
**Expected.** One scan has clear false links (85%). PASS for the 15 networks: 35%; the drop is larger for the autoencoder: 55%.

**Not done:** simulated codes of 16 regions (none that are easy to use).
