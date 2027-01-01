# Stage 451: can a match between a person's early and late scan, with an encoder per visit, repair the study of stage 449?

Rules: RULES.md (from the project's assistant, saved here 29 Dec 2026, 19:55 GMT, before anything on ADNI). FreeSurfer's 253 measures only: no scans, no job, this PC's processor. Run once, 20:24 to 20:29 GMT. Nothing committed.

**Verdict, network match with an encoder per visit (1,336 people): GIVES THE DECLINE BACK | REPAIRS THE STUDY | IT TAKES AN ENCODER FOR EACH VISIT.** The straight-line match gets the same three.

| everybody | kept | confounding left | estimate, share of the truth |
|---|---|---|---|
| all measures, as it is | 60% | -3% | 58% [48, 66] |
| 64 main patterns, as it is | 63% | 2% | 64% [55, 72] |
| 4 directions of change out | 92% | 40% | 127% [119, 134] |
| late measures translated back by lines | 105% | -3% | 102% [95, 109] |
| straight-line match, one encoder | 74% | 11% | 83% [75, 91] |
| straight-line match, one per visit | 102% | 0% | 102% [95, 109] |
| network match, one encoder | 77% | 18% | 93% [84, 100] |
| **network match, one per visit** | **103%** | **6%** | **108% [100, 115]** |

3T only (804, described): closed/result.txt.

Second program (own training, seeds 11 to 13, 2,000 drawn studies; closed/second.txt): one encoder 78.9% kept, 19.8% left; one per visit 102.7%, 8.2%. All within 2.2 points of the first.

Checks: late_match.py has the sha256 of the brief; stage 449's as-it-is numbers come back (gate.txt); both programs within 5 points on made-up people (madeup.txt); frozen files unchanged after the run.
Notes: "as it is" leaves -3% here and -4% in stage 449 because of 5 folds instead of 10. At 3T the true change is .450 here and .384 there because the outcome is standardised within the 804 here. 7 of 15 (one encoder) and 5 of 15 (two) networks, everybody, stopped at the last allowed step, 600.
