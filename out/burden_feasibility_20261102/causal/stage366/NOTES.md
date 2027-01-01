# Stage 366: does the whole-brain code, joined with the region codes, take away more bias?

Claimed 27 Dec 2026, 08:35 GMT. No training: saved codes, one CPU job.

**The user's words.** 27 Dec 2026, 08:30 GMT: "Yes do 1". The project's assistant wrote the brief (two notes, 08:33 and 08:34 GMT). Covered: one CPU job on saved codes. Not covered: a second scoring job, any GPU job, commits, pushes.

<!-- RULES START -->
## Rules (27 Dec 2026, before any joined bias number)

### Question

On ADNI at 2 mm, does the region code (16 networks, one a region) joined with the whole-brain contrastive code leave less bias than the region code alone? Known before: bias left .306 (one scan) and .288 (both scans) for the regions,
.354 and .350 for one whole-brain network, .336 and .325 for sixteen (stage 350). Reading (R2) of whole measures: .335 joined, .329 regions alone (stage 358).

### Arms (all codes saved; T1 and FLAIR; numbers a scan)

| arm | code | numbers | members |
|---|---|---|---|
| R | regions (stage 305) | 512 | seeds 42, 1, 2 |
| W | one whole-brain network (stage 272, its stopping steps) | 512 | seeds 42, 1, 2 |
| S | sixteen whole-brain networks (stage 350's W16) | 512 | one set |
| **RW** | R and W of the same seed side by side | 1,024 | seeds 42, 1, 2 |
| **RR** | two copies of R side by side: the same-size control | 1,024 | 42+1, 42+2, 1+2 (each copy is in two pairs, so the three are not independent) |
| RS | R and S side by side; described only | 1,024 | R's seeds 42, 1, 2, each with the one S |
| RX | RW with W's rows given to other people; described only: what 512 useless columns cost | 1,024 | seeds 42, 1, 2 |

- RX's order of people is drawn once (seed 366) and is the same for T1, FLAIR and all three members. Training people swap with training people and new people with new people, so each group keeps its own spread. (My choice.)

### Measure: stage 350's bias test, unchanged

84 measures; 100 simulated studies a measure, in which that measure alone drives treatment and outcome; bias = estimate minus the true effect (1), scored on the 272 people no network trained on; five folds; one kernel over all columns, every column
scaled to the same spread; the reader picks kernel width and penalties itself; 1,000 resamples of people, the same for every arm. An arm's value is the middle of its members, resample by resample. A difference is the difference of two arms' middles
on each resample (paired). **One scan** = T1 alone and FLAIR alone, averaged within each member. **Both scans** = both scans' columns side by side.

- **The gentler adjustment** (stage 323's "a tenth") decides. The usual one ("as now"; the brief's "stricter") is reported beside.

### The words: stage 339's rule, as stage 350 used it

Stage 350's rules, verbatim: "**real difference** if the gap is at least .02 with its interval on one side of 0; **no difference that counts** if the whole interval lies within .02 of 0; otherwise **cannot tell**." In code, `one339.word`, `LINE` = 0.02, verbatim:

    d, lo, hi = v["delta"]
    if d >= LINE and lo > 0:
        return "real difference: less bias"
    if d <= -LINE and hi < 0:
        return "real difference: more bias"
    return "no difference that counts" if -LINE < lo and hi < LINE else "cannot tell"

### Verdict 1: does joining help? (R minus RW; above 0 = joined leaves less)

- **"Joined leaves less bias":** the word is "real difference: less bias" for one scan and for both scans.
- **"No gain worth having":** the word is "no difference that counts" for both.
- Anything else: the two words are reported, one a setting. If just one of them is "real difference: less bias" it is called unclear, if neither, no clear gain.

### Verdict 2: is it the whole-brain code, or the size? (RR minus RW; above 0 = RW leaves less)

- **"The whole-brain code is the reason, not the size":** the 95% interval lies above 0 for one scan and for both scans. Otherwise **"size could explain it"**. The words of `one339.word` for RR minus RW are reported beside it, so that a difference that is there but smaller than .02 is seen as such. (The brief's two notes
  ask for the interval and for the word; the interval decides, the word says whether the size of the difference counts. My choice, before any number.)
- It explains a gain only if verdict 1 found one. If not, only yes or no is reported.

### Gate: if it fails, no joined number is written or read

R, W and S are scored again in the same job. Their bias, unread share, spread between studies and bias with nothing adjusted must equal stage 350's saved parts within 1e-6, and every arm must meet the same studies.

### Described only

RS against R, RW and RR; RX against R and RW; W and S against R; R minus RR (what a second copy of the regions is worth); everything under the usual adjustment; lesion load alone; the R2 of the 84 measures.

### Limits, named beforehand

- One kernel over all columns is not the best way to read a joined code (stage 300: one kernel per part reads more). A better reader may use the whole-brain code more.
- Three members an arm; the interval covers the choice of people, not other training runs.
- 2 mm, one kind of simulated study, FreeSurfer's measures. The same 272 people have judged many stages.

### Expected (low confidence)

A small gain, .00 to .02: "no gain worth having" 45%, "cannot tell" in at least one setting 45%, "less bias" 10%. RR about as good as RW.
<!-- RULES END -->

---
Everything above this line is the rules as frozen in `NOTES_frozen.md` (sha256 c3714106a5ce..., 27 Dec 2026, 08:38 GMT; the section itself also in `rules366.md`, 5f67cc42a119). Scorer `one366.py` 180c8e6267b8, `job_score.sh` fe37a0b843e2. Below: what happened.

## Built, checked and submitted (27 Dec 2026)

- **Scorer:** `one366.py` puts the codes side by side in memory (a loader of its own; no older file changed) and hands them to stage 350's test (`one339.bias_cmd`, `ways323.estimate`).
- **Trial on made-up people** (`trial366.py`, `trial.log`; 390 people, 30 studies, 17 measures): where the whole-brain code holds content the regions lack, "joined leaves less bias" and "not the size"; where it is noise, "cannot tell" twice (no clear gain); where it is one more copy of the
  regions' kind, "no gain worth having". A hand count from the part files gives the same gaps within 1e-12; joined columns are the two codes' own, person by person; a saved number changed by 1e-4 stops the reading.
- **08:38:50 GMT: submitted `burden-s366`** (Run:ai, 16 CPU, 64 GB, no GPU). Watcher `wait366.sh` (`wait.log`, `wait.pid`).

## Result (job finished 27 Dec 2026, 09:03:55 GMT; one start, 25 minutes; files in `back.90FN/`)

The gate passes: R, W and S repeat stage 350's saved numbers exactly (largest distance 0). The separate recount (`recount366.py`, `recount.txt`) gives the scorer's numbers (largest distance 3e-16). Rules, scorer and job script unchanged since the freeze.

**Verdict 1: NO GAIN WORTH HAVING.** Joining the whole-brain code to the region codes does not lower the bias by an amount that counts. **Verdict 2:** no gain to explain; RW is not below RR in either setting.

| bias left, 84 measures, gentler (decides) | one scan | both scans |
|---|---|---|
| R, regions | .3057 [.2834, .3410] | .2878 [.2669, .3202] |
| W, one whole-brain network | .3544 [.3277, .3914] | .3504 [.3210, .3917] |
| S, sixteen whole-brain networks | .3359 [.3110, .3688] | .3252 [.3005, .3584] |
| **RW, joined** | .2991 [.2770, .3351] | .2879 [.2652, .3222] |
| RR, two region copies | .2976 [.2747, .3305] | .2861 [.2642, .3162] |
| RS, regions + sixteen | .2972 [.2753, .3295] | .2834 [.2621, .3167] |
| RX, regions + other people's W | .3075 [.2844, .3440] | .2946 [.2715, .3294] |

| difference (above 0: the second leaves less) | one scan | both scans | word |
|---|---|---|---|
| **R minus RW (verdict 1)** | +.0066 [+.0035, +.0094] | -.0001 [-.0050, +.0043] | no difference that counts, twice |
| **RR minus RW (verdict 2)** | -.0015 [-.0075, +.0007] | -.0018 [-.0092, +.0013] | no difference that counts, twice |
| R minus RR | +.0081 [+.0063, +.0130] | +.0017 [+.0003, +.0061] | no difference that counts, twice |
| R minus RS | +.0085 [+.0060, +.0122] | +.0043 [+.0013, +.0074] | no difference that counts, twice |
| R minus RX | -.0018 [-.0059, +.0031] | -.0069 [-.0109, -.0001] | no difference that counts, twice |

Usual adjustment: R minus RW +.0109 [+.0068, +.0140] and +.0063 [+.0025, +.0093]; RR minus RW +.0023 [-.0009, +.0057] and +.0052 [+.0022, +.0085]; all "no difference that counts". Every other number: `back.90FN/rules.txt`.

- With one scan the gain is there but tiny (.007), and a second copy of the regions gives as much (.008).
- Described: 512 useless columns cost .002 and .007 (gentler), .022 and .024 (usual). The real whole-brain code beats other people's by .008 and .007, so it does hold a little that helps; with the gentler adjustment and both scans the cost of the extra columns eats it up.
- Lesion load alone, no word: R minus RW +.018 [+.000, +.027] and +.032 [+.009, +.043], RR minus RW +.007 [-.006, +.021] and +.015 [-.003, +.029] (gentler).
- As expected beforehand ("no gain worth having" was given 45%).

**What the paper may say:** at 2 mm, adding the whole-brain code to the region codes does not lower the bias by .02 or more, in fact by less than .01; the region codes alone are enough for this test. **Not:** that the whole-brain code holds nothing of its own (it reads a little more: R2 .445 against .431, one scan), nor
that a reader with one kernel per part could not use it, nor anything about 1 mm.

**Went wrong:** `wait.pid` first held the number of a process that had already ended (setsid forks); put right, the watcher itself was never affected. Run:ai lists the job as "Failed" ("issues with your connection to the cluster"); its pod succeeded. Nothing was resubmitted, committed or pushed.
