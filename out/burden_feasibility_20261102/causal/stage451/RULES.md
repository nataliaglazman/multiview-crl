# Rules: can a match between a person's early and late scan repair the study?

Written 29 Dec 2026, 19:51 GMT, after stage 449 and before anything below was computed on ADNI. The program (late_match.py) was tried on made-up people only. Tables only (FreeSurfer's measures of stage 449): no scans, no job, lab PC processor.

Match a person's scan BEFORE with the same person's scan AFTER, with an encoder for each visit. The late encoder can then learn to say what the scan looked like before. In the study early scans go through the early encoder and late scans through the late one (that is known: it is the exposure). With one encoder for both visits this can't work: what changes on average can only be dropped or kept. FreeSurfer's measures stand in for scans; a demonstration of the principle, not our method.

## What is run
- People, measures, outcome, chance of being seen late, truth, kept, confounding left: exactly as in stage 449 (late_scan.py), everybody, 1,336 people. The chance of being seen late comes from the reading of all measures, as there.
- Folds: 5. Everything (standardising, encoders, readers) is learned on the other four fifths. No encoder sees a thinking score, or who would be seen late in the study.
- Network match (main): contrastive (InfoNCE, temperature .1, both directions, batches of 256 random people), measures standardised by the first visits, 256 hidden units (GELU), code of 64 numbers scaled to length 1, dropout .2, AdamW .001 with weight decay .01, at most 600 steps, stopped where the matching loss of a held-back tenth of the training people is lowest (looked at every 50 steps). Three networks. The two encoders start equal.
- Straight-line match: the same with straight lines and the best solution in closed form (64 directions, ridge .1 on standardised measures).
- Each with one encoder for both visits and with one per visit.
- Beside them: all measures as it is; their 64 main patterns; 4 directions of change out; late measures translated back to early ones by lines (all 253 at once).
- Reader: ridge from the code to the outcome, fitted on early codes only.
- Settings were fixed on made-up people. Masking measures and a higher temperature were tried there and didn't help.

## Verdicts (network match with an encoder per visit, mean of three)
- Q1, does it give the decline back? Yes: kept at least 90%, each network at least 85%, and more than "as it is" with an interval above 0.
- Q2, at what price? Confounding left at most 10%: REPAIRS THE STUDY. 10 to 25%: MISSES PART OF THE CONFOUNDING. More: COSTS TOO MUCH.
- Q3, does it take an encoder for each visit? Yes, if with one encoder at least 10 points less is kept or at least 10 points more is left, interval above 0.
- The same three questions for the straight-line match, second.
- Intervals: 10,000 resamplings of people (codes not learned again).
- Described only: the estimate as a share of the truth, kept + left x (confounding with nothing adjusted / truth); the 804 people at 3T.

## Guess
Network match, an encoder per visit: kept 95 to 105%, left 10 to 25%. One encoder: kept 75 to 85%, left 10 to 25%. Straight lines, an encoder per visit: kept about 100%, left 0 to 10%; one encoder: kept 60 to 75%.
