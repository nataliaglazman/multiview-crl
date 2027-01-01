### Stage 357: does TwoNN stop growing with width in the new network? (no training; rules written 26 Dec 2026 20:25 GMT, before any code or result of this stage)

- **Question.** Natalia, 26 Dec: "what if we ran it with the new network?" TwoNN estimates a code's dimension from each person's two nearest neighbours. On the older network's 2 mm ADNI codes it reads 23 to 24 on held-out people from 128 to 1,024 units (stage 262, check B). The bias results (stage 347) use stage 288's codes, on which it was never read.
- **What it cannot say.** It does not give ADNI's number of shared latents. In simulated codes a reading near 25 comes from anywhere between 14 and 39 latents, depending on how T1 and FLAIR disagree (check of 26 Dec, no stage).
- **Known before these rules.** Every number in stages 107, 150, 244, 262, 265, 288 and 347. In particular the older network's seed medians 15.44 / 20.20 / 22.77 / 24.16 / 23.24 at 32 / 64 / 128 / 512 / 1,024 units, and E512's 33.93 (an earlier version of the new network, at step 20,000).

**Part B, ADNI 2 mm (cluster)**
- **Codes.** New: stage 288's contrastive codes at each seed's stopping point and its autoencoder codes, at 8, 16, 32, 64, 128, 256 and 512 units, seeds 42, 1, 2: the files stage 347 part B read. Old: stage 150's codes at 32, 64, 128, 512 and 1,024 units and E512's three codes (stage 262).
- **People.** Stage 244's 396 kept held-out people, less the 3 that stage 262's check B leaves out as near-twins, so 393. The same 3 for every code: those left out in stage 150's 512-unit code, seed 42. If seeds 1 and 2 leave out other people, stop and report.
- **Reading.** Each view is standardised per unit on the kept training people. m is the mean of the two views' codes, and t_m is stage 244's `twonn_rows` of m on the 393 people. t_1 is the mean of the T1 code's and the FLAIR code's own readings. t_2 is the reading of the two standardised codes side by side. t_m is not read for the autoencoder, whose two networks are trained apart, so their units do not correspond. W(w) is the median over the three seeds at w units.
- **Rule W (the main one; new contrastive codes, t_m).** **Stops growing:** W(512) − W(128) and W(512) − W(256) both lie within ±2. **Keeps growing:** W(512) − W(128) is 4 or more, and every seed at 512 reads above every seed at 128. **Unclear:** anything else. The margin 2 is the spread of stage 244's three 512-unit seeds, as in stage 262's check B. The older network would read "stops growing" (+1.39 from 128 to 512).
- **Rule N (the network).** New contrastive against old codes, both at 512 units, t_m. **Same reading:** the medians differ by 2 or less. **Depends on the network:** they differ by 4 or more and the two sets of three seeds do not overlap. **Unclear:** anything else.
- **Rule F (the loss).** New contrastive against autoencoder codes at 512 units, with rule N's cuts ("same reading", "depends on the loss", "unclear"), on t_1 and on t_2. The word is given only if both agree; otherwise "unclear".
- **Gate.** For stage 150's 15 codes and E512's three, t_m equals `t_m_without` in stage 262's `bank.json` within 1e-6, and every new code holds the same people in the same order. If it fails, nothing is read.
- **Described, no rule.** Every code's t_m, t_1, t_2, disagreement ratio and participation ratio on the 393 people. The autoencoder's t_1 over width, with rule W's words. The contrastive codes at step 20,000. The spread of W(512) − W(128) over 200 random subsets of 314 of the 393 people, drawn without replacement (seed 357).
- **What it means for the paper.** If rule W reads "stops growing", one sentence can join the width result: the code's own dimension, read without labels, also stops growing from 128 units on. With any other word TwoNN stays out of the paper. No outcome gives a number of latents.
- **Expectation (before results, low confidence).** W(512) is 26 to 32. The rise from 128 to 512 units is 2 to 4, so "unclear" is more likely than "stops growing". Rule N reads "unclear" or "depends on the network".

**Part A, synthetic (PC)**
- **Codes.** The contrastive codes that stage 347 part A scored (main bank, 7 shared factors, 4 to 32 units).
- **Reading.** t_m on 393 random people of the 1,000 test people, each view standardised on the 2,000 training people. Per code the median of 20 draws (seed 357), per width the median over codes.
- **Rule A.** **Levels off at the true number:** every width from 10 to 32 units reads within 1 of 7, and 4, 5 and 6 units each read at least 1 below the reading at 10 units. **Does not:** anything else. Known: 8 to 32 units read 6.6 to 7.4 in stage 107. Widths 4 to 7 were never read.

**Part C, the bias above 512 units (cluster, the same job)**
- Stage 347 part B's scoring and its words, unchanged, on stage 150's codes (the older network): 1,024 against 512 units, with one scan and with both. 32, 64 and 128 units are described. It speaks for the older network only.

**Runs as.** One CPU job `burden-s357` (8 cores, 32G; not h1–h3), aggregates only. It needs Natalia's OK.
