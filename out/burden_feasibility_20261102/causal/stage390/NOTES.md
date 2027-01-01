# Stage 390: how to join the T1 and FLAIR codes, and what their difference holds (saved codes, no training)

**STATUS, 28 Dec 2026: DONE, read 09:59 GMT, gates pass (stage 313's readings repeat within 5e-14; shuffled people read below 0).** No second program recounted the new reader; it was checked against leave-one-out by hand and on made-up worlds (`test390.txt`).
Rules `RULES.md` (one addition before any score, dated there). Every number: `out/rule.txt`; looked at afterwards, no rule: `out/after.txt`. Natalia approved the one CPU job on a card (09:31 GMT); 17 minutes.

**Step 1: LEAD, plain and lined up.** Mean R2, 84 measures, 272 new people, three runs:

| | contrastive | autoencoder | lead |
|---|---|---|---|
| 1 mm, one reader | .439 | .381 | +.059 [.036, .078] |
| 1 mm, one reader, units lined up first | .441 | .383 | +.058 [.036, .077] |
| 1 mm, both averaged / both side by side | .444 / .418 | .371 / .382 | +.073 / +.036 (both clear) |
| 2 mm, one reader | .421 | .381 | +.039 [.014, .068] |
| 1 mm, one reader taught on the 272 only (about 218 at a time) | .307 | .290 | +.017 [-.007, .042] cannot tell |

The reader gives contrastive's difference little or no weight (0 or 1/16 in 79%), the autoencoder's about the same weight as its average.

**Step 2:** contrastive's difference alone reads -.014 [-.078, .029], by the rules CANNOT TELL (lined up -.008 [-.037, .007], ALMOST NOTHING); it adds -.005 [-.007, -.002] to the average, ADDS NOTHING THAT COUNTS. Side by side does no better than the average with somebody else's difference (-.008 [-.017, .002]): it acts as noise. The autoencoder's, lined up, reads .102 [.071, .125].

**The exception, seen afterwards:** lesion load. FLAIR's code alone .606, average .548, one reader .546, T1's alone .391; FLAIR minus average +.057 [.017, .099], all three runs. The only one of the 84 where one scan clearly beats the average. At 2 mm +.017 [-.032, .059], not clear. The reader has no "FLAIR alone" setting. The autoencoder's FLAIR alone reads .403.

**Limits:** contrastive's difference is about five times larger beside the average in new people (.075) than in the 710 (.013), so part of what averaging gains may come from memorising: taught on new people only, averaging gains +.005 [-.004, .012] instead of .026, but that reader also has far fewer people. Stage 391 found no clear effect of who teaches the reader for this pair side by side. The 272 were used by many stages. Reading, not bias.
