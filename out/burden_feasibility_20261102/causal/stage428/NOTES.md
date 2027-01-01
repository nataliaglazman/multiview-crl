# Stage 428: how large must the code be, with and without many small matches? (2 mm, whole brain)

Claimed 29 Dec 2026 08:15 GMT. Rules written before any training or reading of this stage; the time of freezing is in `frozen_at.txt`.
**Approved:** Natalia, 29 Dec 2026 08:08 GMT: "Can we also maybe look at 2mm at different unit sizes with the small matches?" Set-up, rules and go by the project's assistant (08:12 GMT): 24 contrastive networks at 2 mm, about 17 GPU hours, then one scoring job without a GPU. Not covered: any autoencoder at 2 mm (about 44 GPU hours, to be asked later), other sizes or seeds, a second scoring.

## Question

A code of 512 numbers a scan that must answer 256 small matches reads .311 at 2 mm, one with a single match .266 (stage 415). With one match, a larger code never helped. Does room help once the task asks for more?

## The networks

Contrastive, whole brain, 2 mm, seeds 42, 1, 2, 20,000 steps, trained by the unchanged programs of stage 333 (**one match**) and stage 415 (**small T1-FLAIR matches** at weight 4 beside it). Only the size of the code changes: 64, 128, 256 and 1,024 numbers a scan. 512 is stage 333's and 415's own. The questions' heads take the code's numbers, so they grow with it; the answers keep 8 numbers a box.

Stage 288's codes of 64 to 256 numbers with one match are not used: their people were moved by up to 6 mm, not 3.

Order: 256 and 1,024 first (12 jobs), then 64 and 128 (12 jobs). All are read together, once.

## The reading

As in stage 415: reading R2 of 253 FreeSurfer measures, four kinds counting alike, codes of both scans, the paper's reader, 982 people in five folds, scored on the 272 people that no network trained on; 95% interval over people and seeds, 1,000 draws. All codes at step 20,000. The reader's kernel width scales with the number of columns, so no size gets a worse grid.

**Rule 1.**
- **MORE ROOM HELPS ONCE THE TASK ASKS FOR MORE:** with small matches 1,024 numbers read at least .015 more than 256, interval above 0, all three copies; AND this gain is larger than the one-match network's gain from 256 to 1,024, interval of the difference above 0.
- **IT DOESN'T:** the whole interval of the small-match gain lies below .015.
- **CAN'T TELL** otherwise.

**Rule 2, at every size:** small matches minus one match. **HELPS AT THIS SIZE** if at least .015 and the interval above 0; else "not shown at this size".

One try: no other size, weight or step after seeing this.

## Gates (if one fails, nothing is read)

- **P, once for each kind and seed:** the first 500 steps of the saved 512-number run come out again within .005 or 2%, held-out loss before training within .002.
- **T:** settings equal the 512-number partner's but for the size; 11 evaluations; finite. The two kinds of one size and seed start alike (held-out loss before training within .002).
- **R1** people, runs, sizes and steps as named; **R2** stage 415's nine readings (512 numbers, step 20,000) come out again within .0001; **R3** finite; **B1** the bias of the nine comes out again within .0005 (small matches: stage 420's corrected numbers from both scans).
- `recount428.py` counts the answers again without sharing code.

**Does a size train normally?** Each job says so: the held-out match gets better than before training; the training losses fall; the small matches are right in more than twice chance (.0625) at step 2,000; at least half as many people matched as with 512 numbers. If not, the project's assistant is told at once; nothing is changed or stopped because of it.

## Described only, no word depends on it

Bias left (gentler and usual) and how many of 245 measures have it at least halved, at every size; the four kinds; lesion load; the 12 memory measures' own parts; each scan alone; the plain autoencoder of 512 numbers as one point. The 1,024-number codes read once more after being cut to their 512 main patterns a scan (main patterns of the 1,121 training people; turned so that each new number holds an equal mix, because the reader scales every number to the same size).

## Plain explanations, named before the results

1. **A reader can lose with more numbers than people:** 2,048 numbers for about 785 people in each fit. The cut codes speak to this. If the cut code reads more than the whole one, the reader and not the code is the limit.
2. **Training length:** all sizes get 20,000 steps. A larger code may still be learning, or learn by heart sooner; the curves are shown.
3. **The rule compares 256 with 1,024.** If all of the gain comes between 256 and 512, "more room helps" is true up to 512 only; the plot shows where.
4. **Three copies.** An interval over three copies is too narrow, so the pairs are asked too.
5. The same 272 people have judged many stages.
6. 256 boxes with 8 numbers ask for 2,048 numbers in all; 64 numbers cannot hold them all apart. That small codes gain less is expected and says nothing about the brain.

## Cost

Stage 415's jobs took 2,860 s with gate P and two exports; here about 2,700 s. Each job stops for good at 4,500 s over all its starts. The watcher sends no new job once 20 GPU hours are used in all.
