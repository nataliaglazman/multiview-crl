# Stage 467: is a code in two halves (T1-FLAIR match + small matches) worth training? Read 30 Dec 2026, 10:00 GMT

Rules: `RULES.md`, frozen 08:44 GMT, before any reading of stage 462 or of this stage (`frozen_at.txt`). Saved codes, no training. All gates pass; recounted on the PC (`back/recount_here.txt`).

**The rule's answer: WORTH TRAINING. The recommendation, made after reading: don't train it.** The rule passes on the lead over the autoencoders, but the halves give no more lead than stage 462's networks already have, and its third condition was too easy (above 0 only).

R2, both scans, 272 people, mean of three seeds:

| code (512 numbers a scan) | 253 measures | own parts | faintest 64 | bias left, gentler |
|---|---|---|---|---|
| C, contrastive + small matches | .3214 | .1490 | .1025 | .3787 |
| A, tuned autoencoder + small matches | .2978 | .1279 | .0786 | .3896 |
| E, plain autoencoder + small matches | .3042 | .1284 | .0764 | .3853 |
| D, two small-matches networks | .3200 | .1410 | .0890 | .3770 |
| small matches only | .3205 | .1420 | .0911 | (not in this job) |
| stage 420, both tasks in one network | .3210 | .1459 | .0967 | (not in this job) |

**Frozen conditions (253 measures)**
1. C - A: +.0236 [.0159, .0318], seeds +.0204 +.0228 +.0275. LEADS.
2. C - E: +.0172 [.0117, .0228], seeds +.0144 +.0193 +.0177. LEADS.
3. C - D: +.0014 [-.0043, .0070], seeds +.0027 -.0001 +.0016. Above 0, so it counts as passed, but not told apart from 0.

**Worked out after reading, so description only (from `back/groups.npz` of this stage and stage 462)**
- Lead of the halves (C - A) minus the lead in hand (stage 420 - stage 462's matched autoencoder): 253 measures +.0001 [-.0083, .0092]; own parts -.0012 [-.0062, .0040]; faintest 64 +.0000 [-.0090, .0086].
- C - stage 420: 253 measures +.0003 [-.0058, .0064]; own parts +.0031 [-.0004, .0064]; faintest 64 +.0058 [.0014, .0106].
- The lead comes from the autoencoder's half pulling the join down, not from the match lifting it: A - D is -.0221 [-.0322, -.0136], E - D is -.0158 [-.0223, -.0098]. Small matches alone beat A by .0227 and E by .0163.
- What the match does add beside small matches is in the own parts: C - D +.0080 [.0047, .0113], faintest 64 +.0135 [.0089, .0183], all seeds. Below the .015 line. No gain in bias (C against D: .0017 more left, interval across 0).

**Limits:** as in `RULES.md`: joined after training, not trained as one; 272 people who have judged many tests; unequal tuning; three seeds; 2 mm.

**Runs:** `burden-s467-score` stopped after 3 minutes with a KeyError in gate 2, before any new code was opened; three lines of `score467.py` corrected (first version kept as `score467_first.py`), sent again as `burden-s467-score-b`, done 10:00 GMT. The first rehearsal missed the fault because its made-up file of known readings was fuller than the real one.

**Reading the files:** in `back/result.txt` the bias rows show the second code's value first; the sign is right (above 0: the first named code leaves less bias).
