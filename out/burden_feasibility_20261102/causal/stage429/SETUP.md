# Stage 429: how the rules are carried out (written 29 Dec 2026 10:35 GMT, before any program ran or any number was read)

RULES.md holds the coordinator's rules word for word (their heading says about 10:40 GMT; they reached me at 10:32). This file only fixes what they leave open.

- **Codes:** step 20,000, 512 numbers a scan, seeds 42, 1, 2. C+ = q, A+ = r (stage418p/exports), C = c (stage333), A = e (stage344).
- **People:** 431 people were seen by no network. Code-from-code lines are fitted on them (five folds) and scored on the 272 who have the 253 measures. Code-to-measure lines can only be fitted on those 272 (five folds, so about 218 people a line), ten random divisions, R2 averaged. Clinical labels: the new people who have the label (50 to 431), as in stage 294, five divisions; scanner and protocol taken out inside each fold, as there.
- **The line:** straight (ridge), stage 418's own (s189/bend418.py): one penalty a column by leave-one-out inside the fitting people, 41 penalties. The same for every row.
- **Means:** 253 measures and own parts: stage 418's weights (the four families alike). Faintest third: its 64 own parts, plain. Clinical: plain mean of 155.
- **S and U:** as in stage 294 (S: cross-fitted prediction of the standardised code from the other's code of the same scan type; U: the rest), but fitted on the 431 only.
- **Test 1:** pooled R2 over the 512 numbers. **Test 2:** U of one copy predicted from U of another copy, pooled R2. The two copies' extra parts are taken against two DIFFERENT copies of the other kind, because taking the same code out of both makes the leftovers alike by itself. Zero: the same line with people shuffled.
- **Test 4, one scan** = mean of T1 alone and FLAIR alone.
- **X minus Y** is, by arithmetic, two C+ minus two A+ (the mixed pair cancels). So the leading verdict also asks that two contrastive codes beat two autoencoders.
- **Intervals:** people drawn again, 1,000 times; for the 253 measures stage 418's own draws; for clinical labels one draw of the 431 people used for every label.
- **Single labels:** Benjamini-Hochberg at 5% over 155 as in stage 377, on X (mirror Y) and on the gain of test 3 (mirror gain).
- **First gate** needs stage 418's own reader (curved, mostly fitted on training people). It is run again from the code files, for this gate only.
- **Made-up codes:** in four kinds of world (C has one more factor; A has one more; the two are equal; each has one of its own), three draws each. Pass: X above 0 with its interval and the leading words when C has more; in equal worlds |X| below .01 and "ABOUT THE SAME"; never the leading words in the other three.
- **Added now, before any result, described only:** S and gain with another copy of the SAME kind in place of the other kind (what the gain is when nothing but another training run is missing); test 2 for the whole codes; test 4 with stage 418's curved reader fitted on the new people only.
- **Known weakness, said before the reading:** with 218 people a line, R2 will be lower than stage 418's (.32 / .31 there), so .015 is a harder mark here than there. The rules have no word for an autoencoder lead; if it comes, I say so beside the verdict.
