# Stage 448, follow-up again: what is in the part that only one scan shows?

Written 29 Dec 2026, before any of these numbers was seen (the first try, `why448.py`, stopped before it wrote any). Freeze: `frozen_why_at.txt`. One more processor job, answered by Natalia on a card, 29 Dec 2026, 20:45 GMT: "Yes, run it". Saved codes only. If it fails, no other job is sent.

**The mistake:** FreeSurfer's rows of the whole table were taken for places in the cohort. `why448b.py` looks people up by their row number. `test_why448.py` makes people whose rows are not their places, in another order, with a shorter FreeSurfer list, and lesions that show in T1 only: the new program finds them and gives the same answer in either order; the old one stops.

**Read:** stage 446's one-scan part, 311 unseen people (lesions: the 219 with FreeSurfer), four patterns a parcel and scan, age, sex, site and settings adjusted for, 100 repeats with 80% of the people. First the 16 region networks' final codes (contrastive three copies, autoencoder one, untrained three); then the 8 mm layers. The main question is the difference autoencoder - contrastive.

- **a. Lesion load** (FreeSurfer's, from T1, and its square) adjusted for in both scans, beside the mean of 20 draws in which it is handed to other people (same spread). "Goes with lesions": the part falls at least .02 further than with other people's loads and the 95% interval lies above 0. Else "can't tell". The measure sees lesions through T1 only, so what FLAIR alone shows of them is missed: "can't tell" is not "no lesions".
- **b. Common patterns:** the first 1, 2, 3 patterns that a scan's parcels share and the other scan doesn't predict (training people) adjusted for, beside as many random mixtures. This lowers the part by construction, so it is not read for one model alone. "Looks alike all over one scan", only for the difference between the models, 2 patterns: the difference is at least .05 with its interval above 0, and it falls by at least half of itself more than with random mixtures, that interval above 0 too. Else "can't tell".
- **c. T1 and FLAIR apart; d. neighbours and left-right partners against all other pairs:** described only.

None of these can prove "style". One autoencoder copy: training luck is not in the intervals.
**Gate:** the parts of the final codes come out as in stage 446 (within .001).
**Expected (mine):** lesions can't tell (75%); looks alike all over one scan (55%).
