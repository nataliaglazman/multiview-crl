# Stage 477: does the repair bring back the factor implanted in ADNI's scans?

Written 30 Dec 2026, before any code or number of this stage. The time and checksum are in `written_at.txt`. Natalia, 30 Dec 2026, 18:01 GMT: "Write the rules". **Only the rules are approved. No job is sent and nothing is trained before Natalia says yes.**

## Why

The draft shows that the usual contrastive network loses a factor implanted in real scans (Table 1), that extra tasks raise the reading of 253 brain measures (Table 4), and that one of them brings back a faint lesion in simulated scans. It never shows that the repair brings back the implanted factor in the real scans. A reviewer will ask for that. This stage tests it.

## Known before (all of it)

Readings are R2 of the factor's own part in 431 people no network trained on, T1 / FLAIR.

| | T1 | FLAIR |
|---|---|---|
| usual contrastive, seeds 1, 2, 3 (stage 364) | -.10, -.07, -.13 | .32, .27, .33 |
| untrained network | .00 | .05 |
| autoencoder | -.01 | .00 |
| reader with labels, told the places / not told | .90 / .59 | .93 / .80 |
| the numbers that the fine-detail task asks for (256 local patterns, no network) | .02 | .68 |
| 128 local patterns + 384 patterns of three coarser levels (no network) | .47 | .83 |

- Simulated scans: with the fine-detail task as ADNI had it the lesion read .15 / .73 (one network). Asked for the scan's detail BEFORE the training's random move it read .51 to .56 / .76 to .80 (three of three), about what the numbers themselves show (.54 / .75).
- Made-up pictures with 32 small spots, much like this draw: matching alone .00 / .00, with small matches .00 / .00 (1,000 steps only). **A task that asks for 512 patterns of three levels, close to arm C, read .11 / .77 after 6,000 steps, though its numbers show .46 / .90.** T1 was still rising (.01, .07, .11 over the last 2,000 steps). With the picture's fine detail turned up in the input it reached .27 / .82 and levelled off.
- For that reason the same test on ADNI ("attempt 29") was planned and **not sent** on 29 Dec: T1 stayed under the paper's .40. Arm C is that idea again. One copy is proposed all the same: ADNI's runs are more than three times as long, C asks for the scan before its move, and either answer tells the paper something.
- On ADNI the 128 + 384 patterns read the 253 measures as well as the 256 local ones (.294 against .292, no network). Detail before the move reads .307, after the move .323 (one network each).
- **Arm C below was chosen after seeing that its numbers show the factor in this very draw of spots.** That is part of the question ("does a task bring back what it asks for?"), but it must be said.

## Networks

Stage 364's contrastive runs in everything: stage 355's scans with 32 spots at the contrast of real lesions (`bank_spots32`), 2 mm, 512 numbers a scan, look-alike batches of 32, separate random moves (1.5 voxels, 3 degrees), 20,000 steps, last step read. One extra task is added, weight 4; its layers are thrown away.

| arm | extra task | copies |
|---|---|---|
| **A** | the paper's fine-detail task (LD): 256 local patterns of the scan as the network sees it, after the move | seeds 1, 2, 3 |
| **B** | the paper's small matches (RC): 256 boxes, answered by the other scan | seeds 1, 2, 3 |
| **C** | fine detail with coarser patterns: 128 local + 384 of three levels, of the scan as it is, before the move | seed 1; seeds 2, 3 only if seed 1 reads at least .30 from both scans |
| D, described | A's patterns taken before the move, as in C | seed 1 |

C differs from A in two things: the patterns (their kind and number) and the moment. D tells the two apart. All patterns are learned without labels from the 1,121 training people's scans with the spots in; no task is told the amounts or the places.

## Step 1, no graphics card: what do the tasks ask for?

One processor job reads the factor from the tasks' own numbers, with the same reader: scans as they are, after one random training move, and averaged over eight moves.
- The known values above must come back within .001, or nothing goes on.
- **C is trained only if its numbers read at least .40 from both scans as they are.**
- For arms A, C and D the job's numbers are written down before any training is sent, as the most that the task by itself can be expected to bring back.

## Main question, for A and for B, and for C if it has three copies

Reader, people and own part: stage 355's, unchanged. A reading below 0 means that nothing is found and counts as 0 (the table shows it as it is).
Gain = arm minus the usual network of the same seed. Interval: stage 364's (1,000 draws of people, plus the spread of the three paired gains, Student's t).

For each scan type:
- **BROUGHT BACK:** at least .40 in all three copies, gain at least .10, interval above 0, all three copies ahead. (.40 from both scans is what the paper calls retained.)
- **PARTLY:** the same without the .40.
- **NO GAIN THAT COUNTS:** the whole interval below .10.
- **CAN'T TELL:** anything else.

For the arm: **BRINGS THE FACTOR BACK** if both scan types say BROUGHT BACK. **FROM ONE SCAN TYPE ONLY** if one does. **IN PART** if none does but one says PARTLY. **DOES NOT** if both say NO GAIN THAT COUNTS. Else **CAN'T TELL**.

Checked on made-up outcomes with stage 364's noise (`words477.py`, `power477.py`): with no gain, PARTLY or better comes up in under 1% of tries. A true FLAIR reading of .50 (now .30) is called BROUGHT BACK in 98%, of .45 in 75%, of .40 in 18%: one just at the line will often end as CAN'T TELL.

## Checks; if one fails nothing is read until it is explained

1. The scans have stage 364's checksums. Each run's settings are its partner's but for the task; its held-out loss before training is the partner's within .002; all losses are finite; the match among 32 is above a half at the first evaluation after step 2,000.
2. The usual networks read as stage 364 saved them, within 1e-6.
3. **Nothing planted, nothing read:** networks with the tasks of A, B and D trained on the scans without spots (stages 418 and 415) read the amounts at .05 or less. C has no such network; there its task's numbers, made from the scans without spots, must read .05 or less.
4. With the amounts shuffled between people every arm reads .05 or less.
5. A second program, written without the first, gives the same readings within .001 and the same words.

A and B are not opened before all their copies are done. Only C's first copy is looked at early, for its stop rule; copies 2 and 3 must reach .40 by themselves.

## Plain explanations, named before the results

1. **A task can only bring back what it asks for.** A's numbers hardly show the spots in T1 (.02). If T1 stays empty with A, that is the reason, not a failure of the idea.
2. Any extra task may help by giving the network more to learn. B and D show whether that is enough.
3. The factor comes late: the usual network's FLAIR reading was .19 at step 10,000 and .32 at 20,000 (seed 1). All arms have the same steps. If an arm still rises by .03 or more over the last 5,000 steps this is said beside its word.
4. The spots sit in the same places in everybody and in both scans. Real lesions don't.

## Described

Every saved step; the 253 brain measures and brain volume from the same codes (does an arm cost anatomy?); the reading after the appearance is taken out (stage 418's step); what each network knows only of its training people (match and task error, training against new people); D; "asked for" beside "read" for every arm.

## Expected (mine)

A: FLAIR BROUGHT BACK 60%, PARTLY 25%; T1 NO GAIN 75%. B: T1 NO GAIN 85%, FLAIR PARTLY or better 30%. C: FLAIR BROUGHT BACK 75%, T1 25% (so most likely it stops after one copy).

## What the paper will say

- **A brings it back:** two rows in Table 1 and, in Section 6.1: "The same objective restores the factor implanted in the ADNI scans (R² = x from T1 and y from FLAIR, instead of −0.10 and 0.30, three of three runs)."
- **A from FLAIR only, C from both:** "LD restores the implanted factor from FLAIR (y) but not from T1, where its targets barely contain it (0.02). When the targets include coarser detail (0.47 from T1 and 0.83 from FLAIR), the representation retains the factor in both modalities. An auxiliary objective restores what its targets contain." The second half needs C with three copies.
- **A from FLAIR only, C not from T1 either:** the first sentence, then "Targets that contain the factor are not sufficient (x from T1)." Also in the Limitations.
- **A in part, or not at all:** "On the ADNI scans, LD does not restore the implanted factor (R² = x and y)", in Section 6.1 and the Limitations. The abstract and the contributions then say that sufficiency is restored **in part**.
- **A CAN'T TELL:** both numbers with their intervals, and no claim that the factor is restored.
- **B:** one sentence with its two numbers whatever comes out. If it does not bring the factor back: "RC does not restore it."
- One copy (C stopped, or D) is only ever shown as one run.

## Cost, order, limits

- Step 1: one processor job. Then seed 1 of A, C, D and B, then the rest. Past runs took 1.13 h (A), 1.02 h (D) and .80 h (B): about 10 V100 hours for at most ten runs. **Never more than 12;** a run that is not done after 110 minutes is stopped. Then processor jobs for reading. Codes stay on the cluster; only group numbers come back.
- Not tested: the scan's fine detail turned up in the input, which helped on made-up pictures; other sizes or places of spots, 1 mm, more than 20,000 steps, real lesions, a second draw of spots. The people and this draw have been read many times.
- What this cannot show: that contrastive learning finds the factor by itself. The tasks are made by hand.
