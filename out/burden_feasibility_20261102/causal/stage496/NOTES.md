# Stage 496, notes: a contrastive T1-FLAIR head on a large public model

**Status: READ, 31 Dec 2026, 18:57 GMT. On the large public model too, a contrastive head LEAVES OUT content that both scans share, and the recipe brings it back; not shown for graphs. At 2 mm the exact FORMULA DOES AS WELL in graphs as the new network. All gates pass, the second program agrees.**

**Asked:** Natalia, 31 Dec 2026: "Have we also tried running a foundation model with a contrastive projection head?", "Sure let's do both"; the yes to sending, about 18:30 GMT: "Sure also run that merged graph with lesions from flair and freesurfer from t1" (the merged graph is stage 498). One processor job, `burden-s496`, sent 18:31:19, ran 18:33:07 to 18:57:03.

## Results (`back/answer.txt`)

272 people nobody trained on, three copies of each head, 95% intervals from people and copies.

| 1 mm, public model (OpenMind SimCLR) | T1 and FLAIR agree | 253 measures (R2), both scans | from FLAIR alone | graph score (F1) |
|---|---|---|---|---|
| its own features, 512 numbers, no head | .593 | .366 | .297 | .686 |
| plain contrastive head | .588 | **.337** | .304 | .640 |
| head with the recipe, its answers | .622 | **.363** | .327 | .632 |
| head with the recipe, its code | .552 | .366 | .327 | .645 |
| the numbers it is asked for (formula, no head) | .634 | .376 | .345 | .666 |

1. **(main) LEAVES OUT SHARED CONTENT.** The recipe's answers minus the plain head: +.026 [+.018, +.033] (copies +.025, +.027, +.025), and the two scans agree more in them, not less. From FLAIR alone +.023 [+.014, +.032]: FreeSurfer's measures come from T1, so this is content that both scans share (Natalia's point).
2. **The plain head COSTS** .030 [.018, .041] against the model's own features. With the recipe nothing is lost (-.004 [-.011, +.005]).
3. **Graphs on the public model: NO CLEAR DIFFERENCE,** answers -.009 [-.041, +.024], code +.005 [-.028, +.037]. No word: the plain head's graph is .046 below that of the model's own features [-.092, +.001], and the recipe doesn't bring that back (-.054 [-.100, -.009]).
4. **Scan size: NO CLEAR DIFFERENCE.** The formula's graphs from the 1 mm scan and from the same scan averaged to 2 mm: .636 and .638, -.002 [-.039, +.035]. The formula at 1 mm against our usual 1 mm network: +.015 [-.054, +.083].
5. **The exact formula against the new network at 2 mm: FORMULA DOES AS WELL,** both times:

| at the same agreement | new network | exact formula | difference in F1 | difference in reading |
|---|---|---|---|---|
| .51 (its code) | .657 | .663 | -.006 [-.035, +.023] | +.002 [-.002, +.006] |
| .64 (its answers) | .640 | .631 | +.008 [-.019, +.036] | -.002 [-.006, +.002] |

So stage 495's "can't tell" came from its stand-in formula, which was fitted on 783 instead of 1,121 people and was more aligned. **The paper should not claim that a trained network is needed.** What brings shared content and links back is what is asked for; a network can learn to give it, but adds nothing measurable at 2 mm.

## What to keep in mind

- With a straight line on the same features the recipe's answers could at best equal the formula's numbers; they read a little less (-.014 [-.019, -.009]). Question 1 shows what the loss leaves out, not that training is needed.
- The heads with the recipe stopped early in two copies (best held-back loss at step 50); the three copies still read alike (.361, .363, .364).
- The plain head got its best of 24 settings. It picks the right partner in .99 of the cases and still leaves shared content out.
- A straight line on frozen features. Training the public model itself with this loss is another question.

**What it answers** (`RULES.md`): 1. does a plain contrastive head on the public model also leave out content that both scans share, and does the new recipe bring it back? 2. what does the plain head cost against the model's own features? 3. the same in graphs. 4. the formula at 1 mm against 2 mm and against the usual 1 mm network. 5. the exact formula against the new network at 2 mm (settles what stage 495 could only do with a stand-in).

**How it was run:** `bash go496.sh send`, `bash go496.sh fetch` (brings back group results only).

## Checks before freezing

- Rehearsal on 430 made-up people (`trial496.sh`): the whole job goes through in 5 minutes on 4 processors. The second program agrees: agreement 1.9e-7, readings 2.9e-11, F1 0, codes 5.4e-6, the same words. Gate 1 fails there, as it must on made-up people.
- 6 of 6 tests pass (`test496.py`).
- The cluster's 88 older programs equal the PC's originals; checksums of them and of 21 data files are in `needs.txt`, and the job checks them again before it starts.
- `stage406/ce{42,1,2}.npz` equal stage 276's exports within 7e-7.

## Changes while it was written

- Natalia, 31 Dec, 16:31 GMT: FreeSurfer's measures come from T1. So question 1's main word now also asks for a clear gain from FLAIR alone.
- Question 5 was added after stage 495's "can't tell".

## Record

- A first version of the rehearsal wrote through links into two made-up files of an older rehearsal folder (`/data/natalia/stage384_trial/r2`). They were put back from the identical copies in `r1` (checksums match). The script now unlinks before it writes.
- `/data/natalia/stage496_trial` holds made-up data only and can be deleted.
