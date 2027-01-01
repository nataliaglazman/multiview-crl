# Stage 456: results

Rules `RULES.md` (frozen 29 Dec 2026, 21:04:47 GMT). One processor job, `burden-s456`, 21:06:40 to 21:22:46 GMT, nothing trained, no subject ID, all gates pass (false links 2.6 to 3.4% everywhere; no test differs in the second look). Tables: `python3 tables456.py`.

**Links found, 177 people no network saw, cause .16, each model at its own number of patterns, % (one place / whole brain / together):**

| | contrastive | autoencoder | untrained | contrastive - autoencoder |
|---|---|---|---|---|
| A, region networks, one scan | 26/65/**46** | 16/47/**32** | 10/27/19 | +14.2 [13.6, 14.9] |
| A, both scans | 26/66/46 | 17/44/30 | 11/30/20 | +16.0 [15.2, 16.8] |
| B, six whole-brain pairs, one scan | 10/21/**15** | 17/47/**32** | 10/31/21 | -16.9 [-20.7, -13.2], all six |
| B, both scans | 10/22/16 | 17/48/32 | 12/42/27 | -16.5 [-23.6, -9.3], all six |
| C, tuned 2 mm, one scan (described) | 10/22/16 | 14/45/29 | 11/37/24 | -13.3 [-24.6, -2.0] |

- **Frozen words: CONTRASTIVE FINDS MORE, ONLY IN THE REGION NETWORKS** (one scan, and again with both). **In the whole-brain networks the autoencoder holds the same rule**: the program prints only the first word it finds, so its line hides this. The two arms point in opposite directions: no lead of contrastive learning as such.
- Whole-brain contrastive codes are even behind their untrained starts at 177: -5.7 [-6.9, -4.6]. Region contrastive is ahead of untrained by 26.9 [17.1, 36.8].
- **Patterns needed (177):** region contrastive 2; region autoencoder 3 to 10; whole-brain contrastive 10 to 60; whole-brain autoencoder 2 to 5. Contrastive needs fewer only with regions.
- **613 people (most trained on):** regions +9.7 [8.5, 10.9]; whole brain +1.3 [-5.5, 8.2]. **100 people:** +10.9 [7.3, 14.5]; -8.8 [-13.9, -3.8].
- **Stage 452's own graph, own settings** (at most 3% false links): contrastive 25% found (2 patterns, level 1%, 1.4% false links), autoencoder 23% (5 patterns, level 3%, 2.8%). Stage 452's lead there (31 against 7%) was mostly the shared setting: at 2 patterns and level 2% the autoencoder made 1.3% false links and contrastive 3.2%. At nearly equal false links (level 2%: 3.2%) contrastive finds 31% against 23%, a lead of about 8 points at best (one autoencoder copy).
- **Real links, 177 people, brain - cognition, share of repeats, T1 / FLAIR / both:** region contrastive 100 / 100 / 100 in all three copies; region autoencoder 60 / 38 / 75 (0 in stage 452: that was the setting); whole-brain contrastive 0 to 11 / 0 to 47 / 1 to 16; whole-brain autoencoder 60 to 92 / 0 to 24 / 0 to 22. Brain - NfL: region contrastive 80 to 93 / 81 to 90 / 83 to 95, autoencoder 8 / 4 / 7. Brain - age: 100 everywhere but in contrastive's whole-brain codes (1 to 82). At 613 brain - cognition is 100% everywhere.

**Cautions.** One region autoencoder copy; the interval takes its luck to be as large as contrastive's between copies (.1 points), but in B copies differ by about 3 points; even then A stays above 0 (about 14 +- 6). The intervals are for this list of causes, four of them whole-brain. The node is the first patterns of a code; stage 434 with 30 and 60 patterns and stage 448 with all numbers ask another question.

**Expected and found.** Mine: "not shown" 65%, regions only 25%: wrong; B "not shown" 85%, wrong, the autoencoder leads clearly. The assistant: a contrastive lead in B would surprise: right.

**Added 29 Dec, after questions from the assistant.** Site and scan settings were not taken out in the judged test (only age, its square, sex); how the leads look without them isn't known. Real links with them taken out (177, one scan): region contrastive NfL 90, cognition 100; region autoencoder NfL 42 (6 before), cognition 69 (49 before). `real.json` holds the brain node's links only, not those among the other nodes; the graph with 16 own parts at own settings was run on made-up markers only.
