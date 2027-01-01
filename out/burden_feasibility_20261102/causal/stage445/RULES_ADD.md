# Additions to RULES.md, written before any code was run and before any result (29 Dec 2026)

Nothing here changes a line of the verdict. Points 1 to 3 were asked for by the project's assistant at 18:39 GMT; the rest says how a line of RULES.md is carried out where it left room.

## Asked for
1. Described only: the D networks are cleaned like the S networks (1, 4, 16, 64 directions). Two reference rows: "nothing adjusted" and "M itself adjusted" (the exact formulas for the chance of exposure given M and for the outcome given M, no reader).
2. The scoring job computes and saves the main rows first (S and D as they are, gentler adjustment, both scans, 3 d) and the checks on them. The described rows come after that, each saved when it is done. No described row is started once the job has used 38 of its 45 minutes. Rows that are missing are named in the table.
3. The codes of all study scans stay on the cluster volume (`adni/stage445/codes`). They never come to the PC.

## How it is carried out
4. The one shuffle: numpy's generator, seed 445, over the 1,121 training people. If the two amounts then correlate by .06 or more in absolute value, seed 446 and so on; the first seed that passes. This looks at amounts only.
5. D's scan folder: T1 (all people) and the FLAIR of the 431 other people are stage 364's files. Only the training people's FLAIR is drawn again. The other people's scans are not trained on; the trainer only prints its own matching on them.
6. Scans are drawn as in stage 355 (same places, strength, 16-bit numbers). The new drawing must give stage 364's scans byte for byte when it gets stage 364's amounts.
7. D's codes are exported after the last step only (stage 364 exported eleven steps).
8. A study scan's code is read with the statistics that belong to the saved code of the same network (means and spreads of the network's own training scans), as in every earlier stage.
9. d and M are scaled to mean 0 and spread 1 over the 982 people. The two formulas under "kept" are averaged over the 982 people's M and, for each M, over the 982 people's d.
10. The intercepts of the reader are part of the adjustment, so the split into two parts stays exact. "Nothing adjusted": the slope with means taken out, for each part.
11. "Averaged over the measures as in the paper": the mean of the four families' means (48, 69, 68 and 68 measures).
12. Brain volume (check): read from D's saved codes with the paper's reader, five folds over the 1,552 people, scored on the 431 who were not trained on (as stage 364 did). The mean of T1 and FLAIR must be .90 or more in each network.
13. The saved S networks' check uses the 431 people of stage 364's own scans, both scans. The same is asked of D and of the autoencoder.
14. The check without labels (described, 4): one straight-line reader of the amount for both scans together, fitted on the training people (T1 with one amount, FLAIR with another), scored on the 431 others.
15. "Real lesion load" is FreeSurfer's white matter hypointensities (one of the 253 measures).
16. If the .02 check of the second program, the brain volume check or any other check fails, the table holds the checks and no result.
17. Limits: 1.0 hour of graphics card for each training job and .75 hour for the scoring job, over all its starts. If Run:ai moves a job, it goes on from its last save within the same limit. A job that fails is not sent again.
