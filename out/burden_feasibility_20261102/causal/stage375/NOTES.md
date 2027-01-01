# Stage 375: do smaller regions, or a public network's features, add more to the region codes than a second copy does?

One CPU job on saved codes. No training. The user, 27 Dec 2026 17:53 GMT, chose "Yes, run the check now" on the card "Run one CPU job to test adding smaller regions?" (its text: "One cluster CPU job on saved codes, probably under an hour. No GPU and no training. I bring back the result before anything else."). Not covered: a GPU job, training, copying per-person data off the cluster, commits, pushes, a second job with other rules.

<!-- RULES START -->
## Rules (27 Dec 2026, before any score of a joined code)

**Terms.** *Own part:* a FreeSurfer measure minus the table's top five components. *Read:* R2 on the 272 people no network trained on, averaged over the T1 code and the FLAIR code, by stage 330's reader (stage 317's; 982 people, 253 measures, its five folds, wide grids, one kernel per region among the choices). *Copy:* one training seed (42, 1, 2).

**Codes** (all saved; numbers per scan):

| name | code | numbers |
|---|---|---|
| F | 1 mm, 16 big regions (stage 330's F16), three copies | 512 |
| S | 1 mm, 64 small regions, each cut to its top 8 components (stage 330's F64at512), one copy | 512 |
| V | the public network's box features (stage 256: SimCLR, 256 boxes x 128): each box goes to the big region that holds most of its voxels; per region the top 32 components, features standardized, turned by a Hadamard matrix as stage 330 does | 512 |

All components are fitted on the 1,121 training people only, per scan type, never on the 272.

**Question B (the main one).** F + S against F + a second copy of F, 1,024 numbers each. Measure: mean over the 12 medial temporal own parts (stage 305's list).
**Question A.** F + V against F + a second copy of F, 1,024 numbers each. Measure: hippocampus own part, mean of left and right.

Each copy of F is the base in turn, and each other copy its partner; the mean over them is used (the three pairs, each counted alike). The gain is the difference of these means; its interval is the 2.5 and 97.5 percentiles over stage 330's 1,000 resamples of the 272 people, the same for both sides.

**Rule, for each question alone:**
- **"adds something"**: gain at least .03 and the whole interval above 0;
- **"nothing worth having"**: the interval's upper end below .03;
- **"can't tell"**: anything else.

**Gates; if one fails, nothing is reported and nothing is changed:**
1. Every file holds the same people in the same order, the public feature file included.
2. F's three copies read again: each measure within .002 of stage 330's saved reads, and copy 42 within .002 of stage 368's.
3. Made-up data through the same reader and rule, before any real score, on codes of the real size (982 people, three copies): a planted extra signal gives "adds something"; pure noise columns do not.

**Described only, no word drawn from it:** F alone, V alone, S alone; three copies of F; F + S + V; F + the 64 regions at full length (2,048) against three copies; the blurred small regions (B64at512) in S's place; the same at 2 mm (stage 305's codes as base; there are no 2 mm small regions, so the blurred ones stand in); hippocampus, entorhinal, parahippocampal and amygdala own parts separately; whole hippocampus; the 37 own parts; the ventricles' own parts; T1 and FLAIR apart; each base apart.

**Recount.** (1) Both main numbers again from the kept reads with separate code. (2) A second reader, written apart (own folds, own settings: ridge or one Gaussian kernel, picked per measure by leave-one-out error), refits the codes of both questions in the same job. It has no vote; if its gain has another sign or lies more than .03 away, the report says so first.

**Limits, named beforehand.** S has one copy, and the idea came from seeing its reads on these same 272 people, so a yes is not a fresh confirmation. The interval covers the choice of people, not training luck. S's cut to 8 components a region loses content. The reader treats each region as one block, so S has 64 blocks beside F's 16. V sees the 1 mm scans at 4 mm and much of it may be in one scan only.

**Expected (low confidence):** B: gain +.01 to +.04; "adds" 35%, "can't tell" 45%, "nothing" 20%. A: gain -.02 to +.02; "nothing" 55%, "can't tell" 40%, "adds" 5%.
<!-- RULES END -->

---
Rules frozen 27 Dec 2026 17:55:47 GMT, sha256 of `rules_frozen.md` 03bb6bf1f713eec25e9f6834fead91d64ca054586ffee55d8a25dd3211d89adc (checked again after the job). Below: what happened.

## Built and run (27 Dec 2026)

- `test375.py` (made-up world, files to verdict, both refusals) and gate 3 at full size passed on the PC; the job repeated gate 3 with the same numbers (planted +.159 "adds something", noise -.026 "nothing worth having").
- One Run:ai CPU job, `burden-s375-score`, submitted 18:00:52, ran 18:01:09 to 18:31:59, one start. Watcher `go375.sh`, log `wait.log`. Aggregates in `back/`, every number in `rules.txt`.
- Copying the codes to the PC had been tried before the user's yes and was refused; nothing was copied. Per-person files stay on the cluster (`adni/stage375/`).

## Result

Gates 1, 2 (largest distance 4.4e-15) and 3 pass.

| question | gain | word | recount from the reads | second reader |
|---|---|---|---|---|
| **B**, 12 medial temporal own parts: big + small (.125) against big + a second copy (.094) | +.032 [+.020, +.042] | **adds something** | the same | +.030 [+.019, +.039] |
| **A**, hippocampus own part: big + public features (.132) against big + a second copy (.121) | +.011 [-.014, +.031] | **can't tell** | the same | **-.043 [-.074, -.019]: another sign, and .054 away** |

- **B is just over the line** (.0318 against .03; the second reader's .0296 would be just under). Each base alone gives .032, .029, .034. The blurred small regions, trained apart with the same seed, give +.027 [+.016, +.037]; beside the 2 mm codes +.032 [+.021, +.042].
- **A is not settled by either reader.** Which reader is used changes its sign.

Described only:
- Hippocampus own part, big + small: .158 against .121 for two copies, +.037 [+.001, +.066]; against one copy (.130) +.028 [-.007, +.056]. A second copy itself reads no better than one (-.009 [-.020, +.003]).
- Amygdala +.042 [+.018, +.065], parahippocampal +.038 [+.020, +.056], entorhinal +.018 [+.007, +.029], whole hippocampus +.038 [+.019, +.059]. Ventricles' own parts -.014 [-.028, +.002]: joined, little is lost.
- Small regions at full length (2,048): the 12 parts .147, against .096 for three big copies, +.051 [+.036, +.065].
- **The public features add most over all 37 own parts:** .345 against .311, +.033 [+.025, +.041] (T1 +.043, FLAIR +.024), where the small regions add +.010 [+.003, +.018]. All three joined .356. Seen after the fact.

**Limits:** one copy of S; the idea came from the same 272 people; the interval holds the choice of people only; no bias or graph test has used the joined codes.
