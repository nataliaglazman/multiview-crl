# Stage 446: results

Rules `RULES.md` (frozen 29 Dec 2026, 19:12:59 GMT) and `RULES_sim.md` (19:01:30). One processor job, `burden-s446`, done 19:23:52 GMT; all gates pass; group numbers in `back/`.

**Style test: the autoencoder's parcels are linked more by what only one scan shows.** One-scan part, 311 unseen people, age, sex, site and scan settings adjusted for: contrastive .026, .027, .028 (three copies), autoencoder .206 [.177, .235] (one copy), untrained .204 to .232. Contrastive minus autoencoder -.18 [-.21, -.15]: a difference that counts. Without site and settings .031 to .035 and .250. The test can't tell style from noise or from biology that only one scan shows. Contrastive training asks for agreement between the scans, so this is partly what the loss does by design.

**PC with parcels as nodes is too weak here.** A made-up marker's right parcel is found in 0 to 2% of cases at .16 with 177 people, up to 8% with everyone. Three patterns a parcel were chosen.

**R2 FAILS for both models:** counting only what both scans show doesn't lower the wrong links by 10 points at the same power. What the codes miss dominates, as expected.

**Real graphs** (described only): APOE4 - amyloid - p-tau217 - NfL and p-tau217 - cognition are kept in every version. Arrows at made-up markers are right in 17 to 35%, so none is shown.

**Simulated people** (`RULES_sim.md`, `back/sim.json`; follow-ups A and B in `why446.py`, `back/why.json`, both described only). With readings as nodes and one scan, 311 people at .01: false links .21 a graph for contrastive, .86 for the autoencoder with shifts (difference -.65 [-1.28, -.02]) and 1.00 for the older one (-.79 [-1.23, -.35]); true links alike (5.0 to 5.2). The gap to the autoencoder with shifts holds in that setting only; in the others its interval contains or touches 0. The extra links (500 people, .05) are lesion burden - thickness (.69 of graphs against .21) and thickness - sulcal widening (.29 against 0). Putting the true burden and sulcal widening in place of the readings doesn't close the gap, so poor readings of these two are not the whole reason.

- **29 Dec 2026, 19:34 GMT:** another thread overwrote `frozen.sha256` and `frozen_at.txt` by mistake and restored them (file times 19:23:47 and 19:24:04). Checked: the frozen time is mine, the hashes are the same as in the copy on the cluster, and all files of both freezes match.
