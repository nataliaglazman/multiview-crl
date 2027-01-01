# Stage 490: are the "shared" and the "specific" part of a code what we call them?

Asked by Natalia, 31 Dec 2026: "can you try to also reason about what's going on while keeping the ultimate goal in mind? also consider the shared vs specific parts and if they are as we have labelled thm", then "remember that the invariance is not to scanner", "but scan type". Rules `RULES.md`, frozen 13:39:09 GMT before any real number. Lab PC, saved 2 mm networks, no training, no cluster job, nothing copied.

**In short.** The shared part is labelled right. The part we call specific is a mix: between a third and two thirds of it is shown by both scan types. But it holds little of the brain detail we can measure, so little is lost with it. And what the fine-detail networks bring back is shared brain detail: they hold more of it than the usual network even in the part where T1 and FLAIR agree.

## Answer by the rules

Cut at .5; own parts = each of the 253 measures less five common patterns, read from FLAIR alone.

| Network | left-over's share of the code | 1. FLAIR's loss without the left-over | of what it reads | 2. left-over shared between | in one line |
|---|---|---|---|---|---|
| usual, 3 copies | 1% | .001 [-.000, .003] DOES NOT | 2% | .40 and .63, MIXED | OPEN |
| LD, 3 copies | 30% | .010 [.006, .013] CAN'T TELL | 9% [6, 12] | .35 and .59, MIXED | OPEN |
| agnostic, 1 copy | 31% | .006 [.002, .009] DOES NOT | 4% [2, 7] | .48 and .69, MIXED | OPEN |
| alignment built in, 1 copy | 4% | .001 [.000, .002] DOES NOT | 1% | .43 and .66, MIXED | OPEN |

- The agreeing part is shared to .87-.95 by the same witnesses, an ordinary autoencoder's whole code to .78-.89. So the left-over is more specific than a scan as such, but far from purely specific.
- Both scans read together lose more without the left-over: LD 12% [10, 15], agnostic 9% [8, 12], alignment built in 2%, usual 1%.
- With scanner maker and model taken out of the measures: the same losses.
- The left-over read alone gives almost nothing, from T1 as well (own parts .009 for LD, .004 agnostic). So it is not T1's own anatomy either, as far as FreeSurfer measures it. What fills it is not known.
- Agreeing pairs: usual 109-123, LD 131-136, agnostic 236, alignment built in 262.
- Graphs from FLAIR alone (no word): the cut costs the usual network .035 [.003, .066] although it takes out 1% of its code, LD .059 [.019, .099], agnostic .042 [-.004, .088], alignment built in .012 [-.018, .041]. LD's cost is not clearly more than the usual network's (+.025 [-.021, .070]). Nothing follows for the graphs.
- At the cut .3 nothing is lost anywhere (LD .001 [-.001, .002]); the agnostic network has no direction below .3.
- **My guess was wrong:** I expected a quarter of FLAIR's brain detail in the left-over; it is 1 to 9%.

## Gates

All known numbers come back to four decimals (agreement, 253 measures, own parts, F1). Gate 3 FAILED once: for LD, seed 42, the loss is .0097 in the first and .0103 in the second program, on two sides of the .01 line. Looked at only that comparison before anything else: the two programs agree within .0006 and the value lies on the line, so the word for LD hangs on nothing and is best read as "small, above zero, about 9%". No program was changed. The other comparisons are on the same side.

## Added after reading (`extra490.py`, `check490.py`; no word)

Is the gain of the fine-detail networks there without anything that the two scan types agree little on? Agreeing part alone against the usual network's whole code, own parts from FLAIR:

| Network | usual, whole | agreeing part | difference | second program | gain that lies in the agreeing part |
|---|---|---|---|---|---|
| LD | .098 | .108 | +.010 [.003, .017], +10% | +5% (seed 42) | 49% [20, 66] |
| agnostic | .101 | .125 | +.023 [.017, .030], +23% | +18% | 80% [71, 91] |
| alignment built in | .101 | .130 | +.029 [.022, .035], +28% | +26% | 96% [93, 99] |

Scanner taken out: +8%, +22%, +26%. Both scans: +15%, +22%, +27%.

## What it means

1. **Invariance:** what T1 and FLAIR don't agree on is 1% of the usual network's code.
2. **Not sufficient:** other networks hold up to 28% more brain detail that both scan types show, on directions where the two agree. This is measured anatomy, not something we implanted. FLAIR reading measures made from T1 rules out that the gain is T1's own.
3. **Bringing it back** works without giving up the invariance; LD does it half (half of its gain lies where the two agree little), the network with alignment built in nearly fully.
4. The falling agreement number (.60, .35, .23) says that a code has got more content on which the two agree little, not that its brain detail is specific to one scan type. That extra content (30%) holds little measured anatomy.
5. **Aligning after training against building it in.** For LD the weakly agreed part holds a tenth of all the brain detail in the code, but about half of what LD had added to the usual network (51%, both scans [42, 64]). So taking that part away afterwards gives up about half of the gain; stage 489's one trip, a softer step, took 11% of the own parts of the graph's seven measures. With the alignment built in, 92% (both scans) to 96% (FLAIR) of the gain lies where the two agree.
6. Word to use for the second part: "weakly agreed on", not "specific". Shared and specific stay for the theory and for factors we put in ourselves.

## Limits

One copy of the agnostic network and of 481; the comparison in the last table was added after reading. "Shared between" are two guesses, not an interval, and favour loud content. FreeSurfer measures only part of the brain's detail. The scanner counts as shared (Natalia: the invariance is to scan type). Same 272 people as in many stages.


## How it was done

- 17 networks' codes of the 982 people in this PC's memory (46 s of the graphics card), scanner models read from the T1 headers, everything with a row a person deleted after the reading.
- The question 2 measure went through two versions before the rules were frozen; both failures were found on made-up people and are in `RULES.md`. The rehearsal used two made-up worlds with known answers; the program and the second program got both right.
- Twice in the rehearsal, workers of my own stopped run wrote into the new folder; found by their settings, stopped, their files redone. Nothing real was touched.

## Files

`RULES.md`, `known.json` (saved group numbers for gate 1, made by `known.py`), `labels490.py`, `answer490.py`, `recount490.py`, `test490.py`, `trial490.py`, `pc490.sh`: frozen (`frozen.sha256`, `frozen_at.txt`). `draw490.py`: the picture. `back/`: group results, logs, picture.
