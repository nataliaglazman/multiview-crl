# Stage 495: does the better graph take the network, or does the formula do as well? (31 Dec 2026)

**Answer by the rules: can't tell.** 2 mm scans, 272 people that nothing was trained on. All checks pass; a second program gives the same numbers and words.

| | graph score (F1) | T1 and FLAIR agree | reads 253 measures |
|---|---|---|---|
| usual contrastive network | .584 | .605 | .266 |
| new network, its code | .657 | .514 | .319 |
| formula, agreeing about as well as that code | .624 | .548 | .312 |
| new network, its answers | .639 | .641 | .306 |
| formula, turned down as the network was asked to | .589 | .669 | .301 |
| measured values | .934 | | |

1. **(main)** The network's code minus the formula: **CAN'T TELL**, +.033 [-.000, +.067] (+.037, +.032, +.030 by copy).
2. The network's answers minus the formula: **NEEDS THE NETWORK**, +.051 [+.008, +.094]. Read it with the extras below: the formula was more aligned than the answers (.669 against .641), and alignment costs links.
3. The formula minus the usual network: **NO CLEAR DIFFERENCE** both ways, +.040 [-.025, +.105] and +.005 [-.060, +.069].

The formula here is a **stand-in**: its weights were fitted on the 783 of 1,121 training people whose scans are on this PC. It passed the bar set for it (agreement .669 against the exact one's .645, reading .301 against .308), but it is a little more aligned and reads a little less.

## After the answer, described only (no words; `extra495.py`)

- **At exactly equal agreement the network's lead halves:** code +.016 [-.016, +.048], answers +.029 [-.008, +.066]. So the rules' comparison was not quite like with like: the grid (.25 steps) and the stand-in left the formula more aligned.
- **The formula alone shows the trade-off between alignment and graphs.** Turned down step by step, agreement goes .26, .37, .47, .51, .55, .62, .64, .67, .78, .85 and the graph score .678, .673, .647, .641, .624, .613, .610, .589, .566, .507. First minus last: +.172 [+.112, +.231]. The links that go first are those of the thalamus, hippocampus, entorhinal cortex and frontal area; ventricle and lesions stay.
- **Hardly aligned, the formula beats the usual network's graph:** +.094 [+.029, +.159] at agreement .26, +.089 [+.024, +.154] at .37. At the agreement of the network's code: +.057 [-.008, +.122].
- Picture: `back/pictures/line495.png` (`draw495.py`).

## What it means

- The trade-off isn't something a network learns. It is in what T1 and FLAIR share: the parts of the brain on which the two scans agree less are the parts that some links need.
- What brings the links back is mostly *what is asked for*. Whether the network adds something of its own is open: its lead at equal alignment is +.02 to +.03, inside the margin of error.
- Don't write that the better graph takes the network, nor that the formula does as well in graphs.
- With 272 people the interval is about +-.03 to +-.04, so a lead of .03 can't be settled by this test, whatever formula is used. The exact formula on the cluster (stage 496, question 5) removes the stand-in, not this limit.

## Expected (mine) against what came

1: "formula does as well" 55%, came CAN'T TELL (40%). 2: "as well" 65%, came NEEDS THE NETWORK (5% for 1; none given for 2). 3: m BETTER 50%, came NO CLEAR DIFFERENCE; k NO CLEAR DIFFERENCE 65%, right. Good enough 80%, right.

## Follow-up: is the cost of alignment only T1's own? (`RULES_flair.md`, frozen 16:33:20 before any score)

Natalia, 16:31 GMT: "Could that be because flair reads freeesurfer measures worse? Ie the freesurfer is derived from t1 and not flair." All seven measures come from T1, so what FLAIR alone tells about them must be in both scans. The gate passes (earlier scores come back exactly).

| formula, by t | F1 from T1 alone | F1 from FLAIR alone | 253 measures, T1 | 253 measures, FLAIR |
|---|---|---|---|---|
| 0 (agreement .26) | .673 | .632 | .322 | .275 |
| .5 | .645 | .613 | .322 | .277 |
| .75 | .636 | .604 | .317 | .274 |
| 1.25 (as the network was asked) | .586 | .576 | .305 | .268 |
| 2 | .567 | .550 | .286 | .257 |
| 3 (agreement .85) | .504 | .510 | .264 | .243 |
| new network's code | .650 | .643 | .315 | .283 |
| its answers | .619 | .624 | .306 | .273 |
| usual contrastive network | .604 | .571 | .269 | .253 |

1. **(main) SHARED INFORMATION IS LOST:** alignment (t 0 to 1.25) costs FLAIR's own graph .057 [.007, .106]. T1 alone loses .087 [.037, .138]; T1's loss less FLAIR's is +.030 [-.032, +.093].
2. So Natalia's reason can explain about a third of what T1 loses in graphs, not the rest. In the average reading of the 253 measures it explains more: up to t 1.25 T1 loses .017 [.012, .025] and FLAIR .007 [-.000, .015]; at t 3 .058 and .032 [.022, .044].
3. **SHARED INFORMATION IS LEFT OUT by the usual network:** from FLAIR alone the new network reads .030 [.020, .041] more over the 253 measures, and its graph is .072 [.023, .122] better. The paper's main claim doesn't rest on what only T1 shows.

One change after freezing, before any score was seen: the name of one key in the gate (`frozen_at.txt`).

A second program (`reflair495.py`, other readers and another PC, written after the result) gives the same scores for all eight versions behind the two words (largest distance 6e-15 in reading, 0 in F1) and the same words. Picture: `back/pictures/flair495.png`. The private folder of the follow-up was deleted at 17:02.

**SETTLED BY STAGE 496 (read 18:57 GMT): the exact formula does as well as the new network in graphs,** at the same agreement -.006 [-.035, +.023] (code) and +.008 [-.019, +.036] (answers). This stage's "can't tell" came from the stand-in formula (783 instead of 1,121 training people).

**See also stage 492** (main session, read 16:49 GMT): in 1,354 people of four other studies the exact formula reads the 253 measures as well as the new network's answers (.380 against .377; network minus formula -.003 [-.005, -.001]). So in reading the network isn't needed there either; for graphs it stays CAN'T TELL.

**See also stage 497** (`../stage497/NOTES.md`): with the lesion measure made from FLAIR in the graph, or beside all seven FreeSurfer measures, the new network's graph stays better than the usual network's.

## Record

- Rules frozen 16:02:45 GMT. One change before any result (`AMENDMENT.md`, 16:14): the second program takes the first one's signs. Which way round a mixture counts is free and moves F1 by up to about .005.
- Private folders in this PC's memory deleted 16:27. `back/` holds group numbers only.
