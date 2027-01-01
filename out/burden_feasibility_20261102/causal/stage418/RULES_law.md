# Stage 418, what the cosine match keeps: the line between agreement and share

Written 29 Dec 2026, 07:06 GMT, before any code was opened for it. Asked for by the project's coordinator (relay of 07:04 GMT). Saved codes only, no training, no graphics card, group numbers only.

**The law to be tested (the coordinator's).** For shared directions that are normal and independent, seen in the two scans with correlation r_j, many wrong partners and temperature T, the best code gives direction j the share p_j = T (r_j - th) of its spread, and nothing if r_j < th; th is set by: sum over j of max(r_j - th, 0) = 1/T. So width, time and more people do not help a factor below th.

**Measured** with the coordinator's function `line` word for word (law/law418.py): codes of the same new people from T1 and FLAIR, each number standardised with the training people's mean and spread; the directions are the eigenvectors of the mean covariance of the two; r and share p of each; a straight line through the directions with p > .002; its slope, its crossing with p = 0, the fit (correlation of r and p), the level th of the law, directions in use, r and p at 14 directions.

**On what.** A: stage 413's networks on the 1,000 new simulated people at all ten saved steps, all with T = .1 and batches of 32 (six with 512 numbers; the two with 128 numbers described). B: ADNI 2 mm, step 20,000, the 272 new people that are scored (the 431 not trained on beside it): usual, stage 404's batches of 64, autoencoder, the second task (L2), three copies each; attempts 24, 25, the task without the match; stage 404's trial at T = .05, with T = .05 in the function.
C, the spot's agreement: the 512 loudest patterns of the turned-up T1 scan (stage 398's bank, middle and patterns learned on the 2,000 training people), a straight-line reader of the spot from them (ridge, penalty by leaving one training person out), the same from FLAIR; the correlation of the two readings in the 1,000 new people. Once with the spot as it is, once with its own part as the target.

**Predictions, the coordinator's, fixed now**
1. Contrastive networks with T = .1 at the last step (413's with 512 numbers, ADNI usual): slope between .05 and .20, and the crossing within .10 of the law's level. HOLDS if true in every one of the nine; else the count.
2. The spot's agreement (own part; the whole one beside it) lies below the crossing at step 20,000 in at least 3 of the 4 turned-up networks with 512 numbers.
3. The autoencoder shows no such line: fit below .5, or slope outside .05 to .20, in each of the three copies.

Everything else is described.

**Limits said beforehand.** 272 people are fewer than the 512 numbers, so weak directions are fitted to these people; 1,000 people are more than 512, still not many. The directions are found in the same people in whom r and p are measured. The law is for the infinite-negatives optimum; training used 31 wrong partners. C's correlation is that of two readers' answers: noise in the readers lowers it.
