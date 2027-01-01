# Stage 448: results

Rules `RULES.md` (frozen 29 Dec 2026, 19:47:05 GMT). One processor job, `burden-s448`, 19:48:57 to 20:39:36 GMT, all gates pass. Group numbers in `back/`; tables: `python3 tables448.py`.

**Part 1, the whole layer as one brain node (made-up markers, both scans, all numbers, seven measures).** Share of the false association left, with wrong links in brackets, %:

| | code | last layer | 8 mm layer |
|---|---|---|---|
| contrastive (6) | 73.7 (33.4) | 67.7 (30.4) | 62.6 (27.5) |
| autoencoder (6) | 70.6 (32.6) | 75.4 (35.1) | 68.6 (31.0) |
| untrained (6) | 83.9 (39.9) | 80.6 (37.8) | 68.6 (31.0) |

Nothing adjusted 100 (48.6); FreeSurfer 31.0 (9.8).
- 8 mm layer, contrastive - autoencoder: -6.0 [-7.1, -4.9]; wrong links -3.5 [-6.9, -0.2]: **BETTER, BUT SMALL** (all 253 measures: -2.9 [-3.4, -2.3], same word).
- 8 mm layer - code: contrastive -11.1 [-13.4, -9.0]; -5.9 [-10.9, -0.9]: **BETTER, AND WORTH HAVING** (all 253: better, but small); autoencoder -2.1 [-3.5, -0.5]: better, but small.
- Trained - untrained, 8 mm layer: contrastive -6.0 [-7.0, -5.1]: better, but small; autoencoder -0.1 [-1.0, +1.0]: can't tell.
- Codes the other way round: contrastive - autoencoder +3.1 [+1.5, +4.7].
- Tuned pair (described): 8 mm layer -0.6 [-1.1, -0.2]: the lead is nearly gone. Region networks -6.4 [-7.7, -5.1] (one autoencoder copy).
- Real graph with the whole layer as a node: no model or layer can be told apart.

**Part 2, 16 parcels as nodes.** PC finds a made-up marker's right parcel in at most 1.3%; the group rule finds a link in 22% but names 14 of 16 parcels. With the 3 patterns a parcel that were chosen, contrastive's reading lead is .014 [-.007, .036], so this part says nothing about that lead.

**Part 3, one-scan part of the links between parcels.** 8 mm layer: contrastive .30, autoencoder .26, untrained .24; difference +.04 [.00, .08]: "cleaner" **NOT SHOWN**. Region networks, contrastive: .03 in the code, .32 in the layer, +.29 [.25, .33], all three copies: **style comes back inside, YES**. The clean code is a property of the last step, not of the network.

**Expected and found.** "Better, but small" and "style comes back": as expected. That contrastive's layer would be cleaner than the autoencoder's: wrong.

**Real parcel graphs** (described only; `back/links448.json`, `back/draw448.json`): the chain APOE4 - amyloid - p-tau217 - NfL and p-tau217 - cognition is kept everywhere; the only parcel links near half of the repeats are with cognition (g14, 48% contrastive, 58% autoencoder, 52% untrained; 177 people). No difference between the models may be read from them.

**Failed:** `why448.py` (follow-up to stage 446's style test, described only) stopped with an index error: it filled a vector over the cohort's places with FreeSurfer's rows of the whole table (line with `y[d.fs_rows]`). The made-up people have the same rows in both, so the trial could not show it. Not run again; needs one more short job.

## The follow-up, run again (`why448b.py`, rules `RULES_why.md`, frozen 20:47:14 GMT)

One more processor job, `burden-s448w`, 20:48:49 to 20:49:19 GMT, no subject ID. Stage 446's one-scan parts come out again (.027, .206, .215). Described only; %, final codes of the region networks (contrastive three copies, autoencoder one, untrained three):

| one-scan part | contrastive | autoencoder | untrained |
|---|---|---|---|
| all pairs of parcels | 2.7 [1.8, 3.5] | 20.6 [17.7, 23.5] | 21.5 [17.1, 25.9] |
| T1 alone / FLAIR alone | 3.8 / 3.0 | 20.2 / 21.8 | 27.4 / 17.9 |
| neighbours (49) / partners (6) / other pairs (65) | 3.9 / 5.5 / 0.7 | 24.6 / 28.1 / 12.5 | 28.2 / 31.6 / 5.2 |
| falls further by without lesion load than without other people's | -0.1 [-0.4, 0.1] | 0.2 [-0.8, 1.2] | 0.2 [-1.0, 1.4] |
| falls further by without 2 shared one-scan patterns | 1.0 [0.6, 1.4] | 7.9 [6.0, 9.8] | 12.2 [9.7, 14.9] |

- **Lesions: can't tell**, everywhere; the fall is about nothing (at most 1.3 points in the autoencoder - contrastive difference). FreeSurfer's load comes from T1, so this doesn't rule lesions out.
- **Alike all over one scan: can't tell**, narrowly. Difference autoencoder - contrastive 17.9 [15.2, 20.7]; it falls 6.9 [4.9, 8.9] further than with random mixtures, 8.9 was needed. About 7 points are left without the two patterns.
- 8 mm layers: lesions and alike: can't tell in every comparison. Region networks' layer: contrastive 31.8 (T1 19.3, FLAIR 43.2), autoencoder 18.5 (22.6, 15.1).
- Untrained networks have as large a one-scan part as the autoencoder: it need not be anything the autoencoder learned.
- Expected: lesions can't tell (right); alike all over one scan (wrong, narrowly).

**Which finished parts could have had the same mistake: none.** Every use of FreeSurfer's rows in `inner448.py`, `again448.py`, `parcels446.py`, `brain434.py`, `shared452.py` was read: they index vectors over the whole table or go through `brain434.drivers`, which looks rows up. The new test gives the same order from both; and FreeSurfer's own numbers leave 5.2% of a measure, exchanged people 100%, impossible with mixed-up people.
