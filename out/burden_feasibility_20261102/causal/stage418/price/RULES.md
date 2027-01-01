# Stage 418, how much worse does the match get when a factor is left out?

Written 29 Dec 2026, about 07:26 GMT (frozen_at.txt has the time), before any of it was computed. Asked for by the project's coordinator (relay of 07:21 GMT; the script is the coordinator's, used word for word in price418.py). Saved codes and scans, no training, processor only, group numbers only.

**Question.** If the match loses almost nothing when a factor is missing, nothing pushes the network to learn it. The price of a factor f: take f out of both codes along a straight line, then give back the best labelled reading of f from each scan alone (u from scan 1, v from scan 2) as one more shared number, at the share (0 to 16% of the code's size) at which the match loss is lowest. Price = loss without f minus that lowest loss, in units of the loss and as a part of the loss.

**A. ADNI, 2 mm.** Usual network, 3 copies (stage 333), step 20,000. Codes standardised with the 1,121 training people, then the 272 new measured people, centred. Batches of 32 look-alikes drawn from those 272, 400 batches, T .1. Each of the 253 measures. u, v: the usual reader with labels on all voxels of one scan at equal spread (scaneqN, chosen because its middle agreement is the highest of the three saved ones), predictions for people left out of the fit.
**B. Simulated, stage 413.** The six networks with 512 numbers (four on turned-up scans, two as drawn), every saved step, the 1,000 new people, random batches. Codes standardised with the 2,000 training people. f: the own part of the spot and of the seven other factors. u, v: straight-line readers of each own part from the 512 loudest patterns of one scan, as that network gets the scans, learned on the training people.

**Predictions (the coordinator's)**
1. ADNI: middle price over the 253 measures below 1% of the match loss in 3 of 3 copies.
2. Stage 413: from step 2,000 to step 20,000 the spot's price in units of the loss falls by at least half in 3 or more of the 4 turned-up networks.
3. At step 20,000 the spot has one of the two lowest prices of the eight factors in 3 or more of those 4.

**Described.** How many of the 253 lie below .1%, .5%, 1%, 5%, all and by kind; rank correlation of the price with the code's R2, loudness and agreement; the ten dearest by name; the same for L2 (3 copies); for measures whose bias is not halved by L2, price beside bias left (medians only). A floor: the same with u and v each shuffled among the people, since the lowest of eight losses is never above the first.

**Limits said beforehand.** A price here is what is gained at once by adding one number to a finished code, with the rest held still; a network must also find the number. Taking f out along a straight line leaves what the code holds of f in curves, so a price can be too low. The batches of A come from 272 people, closer to random than those from 1,121 in training. u and v are the best readers we have, not the best there can be. Prediction 1 can come true merely because every single measure is a small part of a 512-number code; the comparison with the floor and between measures says more than the 1%.
