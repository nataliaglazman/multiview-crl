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
