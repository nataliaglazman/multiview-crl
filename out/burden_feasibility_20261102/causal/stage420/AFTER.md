# Stage 420: what was learned after the results (changes no word)

## Prediction check, first job (28 Dec 2026, 22:04)

- **A limit found after the result** (the project's assistant's made-up data): with 300 training people in place of 1,121 (codes of 192 numbers, three seeds), the check ranks the codes wrongly. True style share / ratio: one match .06 / .58, small matches .04 / .51, autoencoder .15 / .57, own-scan answers .18 / .55. Networks that learn people by heart fill their codes with odd combinations of the scan, which features of the same scan can predict on new people and the other scan's cannot. With 1,121 people the order was right. On ADNI the small matches are partly learned by heart (96% right on training people, 41% on others). So stage 415's .748 can be read neither as style nor as no style. The frozen word (MORE of what the other scan doesn't show than one match) stands as a description.
- In my own made-up data, noise learned by heart did not move the ratio (`design/d_t1own_4_1_.5.json`), but there it was noise and not a combination of the scan.
- The style question therefore rests on C2 (scans changed on purpose): reader fitted on training people, scored on new ones; how well the change is read AND how far the code moves, side by side, since a small trace can be read well.
- **On the training people** (28 Dec 22:23, `after420.py`, asked for after the result; each of the 710 predicted by a ridge fitted on the others; same fit size for the new people beside it). Ratio with public SimCLR, training people / new people: small matches 1.16 / .76, one match .99 / .88, autoencoder .71 / .74. The random network's features: 1.19 / .71, .99 / .86, .66 / .71. So for people it has seen, the small-matches code follows the other scan better than its own; for new people much less. Learning by heart is the likelier reason for its low ratio. The autoencoder's ratio is low for both kinds of people, so there it is content that only one scan shows.

## Time, during A (28 Dec, 23:07)

- A needs .22 s a step (stage 415: .13; the second look costs an extra .09), so 4,500 s a run would have ended each run about 250 steps short. The three jobs were stopped after their save at step 2,000 and sent again with a limit of 5,100 s, earlier seconds counted. All cards together still stay within 9 hours; B gets what is left. No number depends on it.
- `local420.py`: PULL (how much of the way the held weight is corrected every 50 steps) was raised from .2 to .7 before any training, after a rehearsal on made-up scans showed the weight lagging.

## Stage 415's bias was from T1 alone (found by stage 418's thread, checked here 29 Dec 00:08)

- Stage 384's `joined` reads a block whose name starts with "m" from one place (its "mean of both scans" codes). Stage 415 called its new codes me42, me1, me2, so their bias (.402 / .469) and the four leads built on it were from T1 alone: the readings saved beside that bias equal the T1-only readings to 2e-16. All readings of stage 415, and the bias of its two partners, are from both scans as stated. Stages 400, 406, 408 and 411 have no such name.
- `read420.py`: stage 415's codes are tested for bias again under other names (both_m42, ...); gate B1 still asks whether stage 415's saved number comes out again; new check B3 (also in stage 421): the readings beside each bias must equal the both-scan readings within 1e-9. A spoilt trial stops there. The program of 22:02 is kept as `read420_2202.py`; the first job's numbers came from it and don't use the changed part.
- The right numbers (29 Dec 00:26, `job_bias415.sh`, `back/bias415.txt`): stage 415's code leaves .388 / .462 (gentler / usual; one match .427 / .482, autoencoder .431 / .489). It leaves less than the autoencoder by .043 [.035, .052] and .027 [.021, .034], less than one match by .039 [.031, .048] and .020 [.015, .026], all pairs. Exception: ventricles, usual adjustment, against one match: .016 more.

## Result (29 Dec 2026, 02:01; recounted)

- **Question 1: CAN'T TELL.** Stage 415 .311, own-scan answers .321: -.0102 [-.0183, -.0012], pairs -.007 -.014 -.009. The other scan's answers are not ahead.
- **Question 2: THE EDGE DOES NOT STAND.** Autoencoder with own-scan matches .301: +.0095 [-.0016, +.0210]. The autoencoder's matches were answered from the same look (no time for a second one), so they share move and noise and are a little easier (95% right on validation people); that may make its code gain less, so the true lead may be smaller.
- Described: own-scan small matches add .055 to one match and .054 to the autoencoder; with own-scan matches in both, contrastive reads .020 more [.012, .027]. Bias left (gentler / usual): own-scan .377 / .454, stage 415 .388 / .462, autoencoder with matches .382 / .464, one match .427 / .482, autoencoder .431 / .489.
- C2, brightness curve read from the code: autoencoder .36, one match .61, autoencoder with matches .67, stage 415 .68, own-scan .73; the codes move by under 2% of the distance between two people. Moves: stage 415 .03, own-scan .01, autoencoder -.01, one match .26, autoencoder with matches .76 (its answers came from the same moved look, so knowing the move helped it).
- C1: own-scan .77, autoencoder with matches .71; see the limit above.
- The small matches' signal at the code is 13.5 times the main loss's, in stage 415 and so in B.
- Cards: 8.2 hours.
- So: local matches as such raise reading and lower bias, in both kinds of network. Not supported: that this needs T1-FLAIR pairing, or that it cleans the code of style. Not tested: more seeds; own-scan matches without the usual T1-FLAIR match.
