# Stage 407, second round: the same check on networks not used so far

Simulated brains only, no training. Fixed 28 Dec 2026, 17:49 GMT, after the first round was read and before any number of these networks.

**Why.** The first round failed by its rule because I had taken the paper's "complete" to be a straight-line reading. It uses a reader that follows
curves, and the check tells what a straight-line reader finds (the same answer in 97 of 100 networks, seen afterwards). This round tests that on
networks that this stage has not touched.

**Networks:** all other graded networks on `bank_causal_nofield_fixedpos`, without `s279m` (the same weights as ten of the 100) and without the three
practice ones. In this order, so that the card can be given back between groups:

- a) the four groups that hold both kinds by the paper's grade: scan-only 8 units (20), recipe 10 units (17), recipe 8 units with 20,000 training people
  at step 20,000 (10), two visits F_r90 (5): 52 networks, 40 complete and 12 not;
- b) autoencoders of 8, 10 and 16 units: 25 networks, none complete;
- c) the other 55, if the card is free: described only.

**Method.** `check407.py` unchanged, formula "main", the same 300 redrawn people. Scan-only networks are loaded as in part 1b. Predictions are written and
fingerprinted before any factor or verdict is opened.

**Question A (the verdict of this round), over a) and b), 77 networks:** does the check give the same answer as a straight-line reader?
Truth: worst mixture of the seven own parts, read by `own_directions.explained` from the 1,000 test people, at least .40 in T1 and in FLAIR. Flagged: predicted
worst mixture under .40 in either scan. Passes if at least 80% of the networks under .40 are flagged and at least 80% of the others are not, with at
least 10 of each kind (otherwise "can't tell").

**Question B, own verdict:** does a lower line find the paper's own grade? The line is .20, chosen on the first 100 (there it would have flagged 65 of 67
and 2 of 33). Passes if at least 30 of the 37 incomplete networks of a) and b) are flagged and at least 32 of the 40 complete ones are not.

**Described only:** "exact" and "simple", each group alone, group c, how far the shares are off, ranking without a line.

**Forecast:** A passes 85%, B passes 75%.
