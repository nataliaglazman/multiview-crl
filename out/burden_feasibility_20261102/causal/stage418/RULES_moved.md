# Stage 418, the law and the price again on MOVED scans

Written 29 Dec 2026, about 07:42 GMT (frozen_at.txt has the time), before any of it was computed. Asked for by the project's coordinator (relay of 07:36 GMT). Nothing is trained; the card only runs saved networks beside the training that goes on (card time counts once). Group numbers only.

**Why.** The match loss only ever sees moved scans, and on the simulated brains moves change local detail 20 times as much as people do (1.1 times on ADNI). RULES_law.md and RULES_price.md read stage 413 on unmoved scans.

**M1. Stage 413's six networks with 512 numbers** (four turned up, two as drawn). 1,000 new people, one random move per scan (up to 2 voxels, 3 degrees, the trainer's mover), T1 and FLAIR moved separately, 4 draws, every number worked out per draw and averaged.
- a. Agreement corr(u, v) of the two scans' best readings of each factor's own part. Reader: straight line on all voxels, fitted on 4 moved copies of each of the 2,000 training people, penalty by leaving one person (all four copies) out; voxels at their own size or at equal spread, whichever predicts left-out training people better, per factor and scan. (On unmoved scans: 512 loudest patterns, .789 for the spot.)
- b. Codes of moved scans at steps 2,000 and 20,000, standardised with moved training scans: law418.line's crossing (where the directions run out) and level of the law.
- **PREDICTION: at step 20,000 the spot's agreement on moved scans lies below the level of the law in at least 5 of 6 networks.** HOLDS: the law can explain why the spot is found early and dropped later. FAILS: it does not.

**M2.** Predictions 2 and 3 of RULES_price.md stay as they are, on unmoved scans. Described beside them, at steps 2,000 and 20,000: the price on moved scans, and the plain form: loss of the code with the factor's straight line taken out, minus the loss of the code as trained; unmoved and moved.
**M3. ADNI, described:** the plain form for the 253 measures, saved codes of unmoved scans, usual network and L2, three copies each: middle value, how many above 1% of the loss.
**M4, described: two slopes at zero share.** g1, g2: the reading minus its straight-line fit from the same scan's code, fitted on other people (five folds among the new people, ridge), mean 0, spread 1. P: softmax over the partners in a batch; c: cosine; T .1. pull = 1/T mean_i sum_j P_ij (g1_i g2_i - g1_i g2_j); room = 1/T mean_i sum_j P_ij (h_ii - h_ij), h_ij = c_ij (g1_i^2 + g2_j^2)/2; rows and columns averaged. Pull above room: the match wants the factor. Simulated: both numbers for each factor (moved scans, step 20,000 and 2,000); ADNI: the share of the 253 with pull above room.

**Limits said beforehand.** A poorer reader lowers the agreement and so helps the prediction to hold; the reader's R2 is printed beside it, and the same reader's agreement on unmoved scans. The spot's agreement is one number per kind of scan (turned up, as drawn), so the six networks are not six independent tests: only their law levels differ. Two of six are as drawn, so 5 of 6 needs at least one of these.

**M5, added 29 Dec 2026, about 07:50 GMT (relay of 07:44 GMT), after M3 and M4 on ADNI were read, before M5 was computed:** mixtures of the measures' missing parts. The rules are in moved/RULES_M5.md.

**M2, added 29 Dec 2026, about 08:15 GMT (relay of 08:13 GMT), after the prices on unmoved scans were read (prediction 2 held, 3 failed), before any price on moved scans was computed:** the same two predictions with the same lines, on moved scans: (2) from step 2,000 to 20,000 the spot's price in units of the loss falls by at least half in 3 or more of the 4 turned-up networks; (3) at step 20,000 it is one of the two lowest of the eight in 3 or more of those 4. Prices are means of the 4 draws. Described: price of all eight factors in units and in % of the loss, pull and room, at steps 2,000, 4,000, 8,000, 12,000, 16,000 and 20,000 (M4 had only the first and last).

**M2, second addition 29 Dec 2026, about 08:19 GMT (relay of 08:18 GMT), before any price on moved scans was computed; described, no line:** the price, pull and room also for the 2,000 training people, on the same four moves, since the training loss sees only them. Their readings come from fits without the person's own copies; batches of 32 random people as in training.
