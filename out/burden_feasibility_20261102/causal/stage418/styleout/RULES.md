# Stage 418, taking style out of a finished code without labels

Written 29 Dec 2026, about 07:11 GMT (frozen_at.txt has the time), before anything of it was computed. Asked for by the project's coordinator (relay of 07:08 GMT). Networks that exist, no training, processor only, group numbers only.

**Known before:** the style reading of 07:04 GMT (seed 42): brightness change .586 usual, .735 L2; head move .42 and .68; moved scans cost L2 .092 of its R2, the usual network .008. On the coordinator's made-up brains this step costs nothing.

**How, per network and scan type (T1 and FLAIR apart)**
1. 500 training people drawn once (seed 0), 3 changed copies of each scan: stage 420's brightness curve at a random power (exp(-.3) to exp(.3)), then the training's random move (1.5 voxels, 3 degrees). Codes standardised with the 1,121 training people's mean and spread (unchanged scans).
2. S_w: spread of the three copies around each person's own mean, divided by 2 x 500. S_b: spread between the unchanged codes of the 1,121 training people, plus .001 of its average diagonal on the diagonal.
3. S_b = R^-T R^-1; V: eigenvectors of R^T S_w R, largest first; D = R V. **Every direction with an eigenvalue above 1 goes out.** Nothing else is tuned. The number is reported.
4. Cleaned code z (I - D_k E_k), E_k the first k rows of D's inverse. The usual reader is fitted anew on the cleaned codes of the usual reading people.

**On:** L2, usual, autoencoder (three copies each); attempts 24 and 25, the task without the match, the autoencoder with the task (seed 42; its copies 1 and 2 if they have ended when the job runs).

**Read, 272 new people:** stage 420's brightness curve and move (its own random numbers, not those of step 1), read from the code (read420.style); the 253 measures on scans as they are and, with the reader fitted on unchanged scans, on moved ones and on changed brightness; own parts, faintest third, lesion load; bias by both adjustments (both scans); each scan type's protocol from its own code, new people, balanced accuracy.

**Rules (three copies, pairs of the same seed; interval over people and the draw of seeds)**
- **STYLE IS OUT of L2:** from the cleaned L2 the brightness change reads at least .05 lower than from the usual network as it is, interval below 0, AND the move reads no higher than from the usual network (point value).
- **NOTHING LOST:** cleaned minus uncleaned L2: R2 of the 253 measures falls by less than .010 and the interval lies above -.015, and neither bias rises by more than .010 (point values).
- **HOLDS ON MOVED SCANS:** cleaned L2 on moved scans at least .015 above the usual network on moved scans, interval above 0.
- Everything else is described.

**Checks:** codes of unchanged scans are the saved ones within .01 of a number's spread; the usual networks' curve and move readings are stage 420's within .001.
**Limits said beforehand:** the step knows the very kinds of change that it is tested with (other random numbers). A brightness curve is not all of the scanner's style; the protocol reading looks at the real thing. Pathology that looks like a brightness curve may go out too.
