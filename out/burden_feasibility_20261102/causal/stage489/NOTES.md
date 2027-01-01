# Stage 489, notes

**Asked:** Natalia, 31 Dec 2026, "given this, what would recommend as the next steps apart form repeating the network training?" My first advice was this test. On the question whether to write the rules and run it on this PC: "sure" (words in `RULES.md`).

**Where:** this folder (worktree `stage482-biomarker-graphs`, not committed). Runs on the lab PC only; nothing is copied from the cluster, because scans, measures and networks were already here. Codes are in memory (`/dev/shm/stage489_private`) and deleted after the reading.

**Status: READ, 31 Dec 2026, 12:56 GMT, all gates pass. "Better graphs are not shown for the draft's final representation." Before the alignment they are.**

## Result (272 people no network saw, three trained copies, both scans, F1 over the true links)

| representation (rows of the draft's Table 1) | F1 (copies) | agreement | minus usual as it is |
|---|---|---|---|
| InfoNCE | .584 (.594, .608, .551) | .605 | |
| InfoNCE + LD (the draft's .68) | .682 (.684, .688, .675) | .346 | +.098 [+.042, +.154], known |
| InfoNCE + LD, projected | .669 (.668, .677, .661) | .346 | +.085 [+.031, +.138], added after reading |
| **InfoNCE + LD, projected, aligned** | **.640 (.626, .650, .645)** | .659 | **+.056 [-.008, +.120]** |
| the same, aligned twice | .582 (.576, .584, .585) | .749 | -.002 [-.065, +.060] |
| InfoNCE, projected, aligned | .537 (.557, .528, .526) | .675 | -.048 [-.101, +.006] |
| measured values | .934 | | |

| question | word | numbers |
|---|---|---|
| 1. final representation against the usual network | **NO CLEAR DIFFERENCE** | +.056 [-.008, +.120]; copies +.031, +.043, +.094 |
| 2. cost of both steps | **CAN'T TELL** | -.042 [-.086, +.001]; copies -.058, -.038, -.031 |
| the projection alone | NO LOSS THAT COUNTS | -.014 [-.037, +.010] |
| the alignment alone | CAN'T TELL | -.029 [-.065, +.007]; copies -.042, -.027, -.017 |
| 3. is a measure's own part hit harder than the whole? | **HIT HARDER** | 11% of the own parts' mean R2 is lost, 6% of the whole measures'; difference .053 [.015, .093], just over the line of .05 |
| 4. my guess about the hippocampus | **NOT AS GUESSED** | its links are found as often as before (+.008 [-.078, +.095]) |

Described, no words:
- **The more alignment, the lower the score:** none .669, a quarter .658, half .646, one .640, two .582. Two against none: -.087 [-.130, -.044], all three copies. The smaller steps are not clear one by one.
- **Same steps on both sides:** LD keeps its lead, +.103 [+.041, +.165]. The steps cost the usual network about as much.
- **One scan:** the cost of both steps is -.058 [-.090, -.027], and the final representation is level with the usual network (.599 against .587, +.012 [-.025, +.050]).
- **Where links go with the alignment:** frontal area .49 to .40, entorhinal thickness .32 to .24, thalamus .51 to .44. No single measure's interval leaves out 0.

## What it means for the paper

- The .68 in Section 7 is LD before projection and alignment. The draft must say so and give the number for its final representation. Text: `proposed-text-489.md`.
- Graphs should be estimated before the alignment (projection does no harm that counts).
- It is an example of the title from the paper's own method: made more invariant, the representation serves a graph less well.

## What I expected, and got wrong

I gave BETTER GRAPH 65%, and a clear answer on the cost 85%. Both wrong. HIT HARDER (85%) came out. The guess about the hippocampus (45%), which I had also told Natalia, is wrong for this method. The drop of the hippocampus in stage 488 comes from one trained copy of another network. It is not ruled out either: aligned twice, the hippocampus' links fall in all three copies here, but the interval holds 0 (-.073 [-.190, +.043]; copies -.068, -.110, -.042; added after reading).

## Limits

- "NO CLEAR DIFFERENCE" is not "no difference": all three copies are above 0. People and trained copies add about equally to the width of that interval.
- The step only turns directions down, so it isn't shown that agreement itself is the reason.
- That a graph rests on what is specific to a measure is partly arithmetic (PC asks what is left after the other measures).
- Made-up treatments and outcomes, seven measures, 2 mm, the same 272 people as in many stages.

## The run

- Frozen 12:36:42 GMT, before any code existed. Codes 54 s on the graphics card, reading and graphs 14 min, second program 4 min. Done 12:56:09.
- **Gates:** all known numbers of stages 433 and 478 come back (largest distance below .00001); NP takes out the same numbers of directions; measured values .9340; shuffled people .005; second program: the same F1 in all 12 graphs, readings within 5e-9, every word the same.
- **Added after the answer was read:** `extra489.py` (LD + NP against the usual network; links by measure; the parts of question 1's interval).
- **Deleted** 12:57: the private folder with all codes. Kept: 24 group files in `back/`, no subject ID, no list as long as a group of people. The rehearsal's made-up people are still in `/data/natalia/stage489_trial` (110 MB).

## Files

`RULES.md` (rules, frozen) · `known.json` (group numbers of stages 433 and 478 that the gates use) · `steps489.py` (codes, reading, graphs) · `recount489.py` (second program) · `answer489.py` (gates, words, tables) · `pc489.sh` (codes, run, keep, wipe) · `test489.py`, `trial489.py` (tests; rehearsal on made-up people) · `draw489.py`, `titles.json` (pictures) · `extra489.py` (added after reading) · `proposed-text-489.md` · `back/` (group results, `pictures/`)

## Before freezing

- Seven tests pass. The graph count gives the same scores as graph418's own lines; the interval function is stage 418's, word for word; the two programs say the same words in 1,500 made-up worlds, and every word can come out.
- The graph step ran up to ten times slower with 14 side by side than alone. The reason is memory traffic, not heat. `pc331.links_of` in blocks of 4 instead of 128 gives the same links and is about five times faster.
