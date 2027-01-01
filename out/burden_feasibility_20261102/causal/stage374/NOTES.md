# Stage 374. Patch test: does predicting a person's scan show which code lost something? (simulated scans)

**CLOSED: dropped on made-up codes, no saved code scored.** Stopped before the rules were frozen, 27 Dec 2026 16:56 GMT. No saved code was read, so there is no result about any model. On made-up codes (true factors, rotated, plus noise, read at about .90) the test cannot meet the draft's own rules:

1. **It misses small losses, the ones it was for.** Share of draws that find a fully lost factor, at the draft's threshold of .03, level 1 (no rule for bends), 1,000 people. First number: scored on the T1 image; second: on the FLAIR image.
   | lost | main bank | spot bank |
   |---|---|---|
   | brain, ventricle | 1.00 / 1.00 | 1.00 / 1.00 |
   | burden (sets A and C1) | .03 / .12 | .00 / .00 |
   | spot (set C2) | - | .05 / .95 |
   Reason, from the true factors alone: burden's own part explains at most .031 (T1 image) and .056 (FLAIR) of any cube in the test people, the spot's .003 and .018 (`areas_main.npz`, `areas_c2.log`). In the T1 image the spot fails the draft's check 2 (.03 needed).
2. **A lower threshold does not repair it.** At .02 burden is found in .53 / .45 (main) and .00 / .85 (spot bank), the spot in .05 / 1.00, and complete codes are flagged against equally complete ones in .26 / .24 and .12 / .20 of draws (limit .10). At .03 these false alarms are .15 / .14 and .07 / .08; two earlier sets of codes gave .08 / .02 and .08 / .08. The limits come from drawing people again; they leave out how much three runs differ by chance.
3. **A bent copy can't be told from a loss.** Bent copies (recovery .90) flagged: no rule 1.00 / 1.00; d1 1.00 / 1.00; d2 .74 / .82, second set .93 / .79; d3 .24 / .25; d3w .06 / .07 (limit .05). d3w is the closest, but then finds a lost *brain* factor, the easiest loss, in only .00 / .20. (d3: .23 / .98.)

Not done: the confirmation on fresh bends and the 431-person version (nothing passed the first step); the half-lost factors; losses of thickness, temporal, lr; the end-to-end test of `score374.py` and `judge374.py` was stopped half way, so **those two programs are untested**. Bends "reversed" for d3 were never computed.
Files: `margin374.py`, `madeup374.py` (logs in `madeup/`, `madeup_first/`), `areas374.py`, `fast374.py` (equals stage 260's reader to 8e-13), `sets374.py` (which saved codes hold what). Images rebuilt in `/data/natalia/synthetic_banks/stage374/` (6.8 GB: `c2_s283l`, whose record and true-factor files equal the saved ones, and `c3_s295a63`, whose record equals the saved one); that folder was deleted on 27 Dec after the stage was closed. Rebuild with stage 283's and stage 279's builders (about 15 minutes).

The draft rules as they stood follow, unchanged.

---

**DRAFT of the rules, not frozen. Nothing scored.** No training, lab PC only, uncommitted, nothing sent to the cluster.

- **The user's words:** 27 Dec 2026, 15:57 GMT: "what could help us evaluate the contrastive vs autoencoder codes in a more latent-agnostic way?"; 16:03 GMT: "sure" (the project's assistant had asked "Can I run that first check once they're ready?"). This covers this one check on simulated scans. ADNI needs its own yes.
- The comparison below is the assistant's design; places where I propose something else are marked **PROPOSED**.

## Question
May the patch test be used to compare a contrastive and an autoencoder code, with three runs of each and no true factors known? If it gets codes with a known gap wrong, it is dropped or limited to exactly what passed.

## The test
- **People:** the bank's 1,000 test people. Patterns are fitted on its 2,000 training people.
- **Target:** the *other* scan of the same person (T1 code to FLAIR image, FLAIR code to T1 image). **The rules read this one, each direction by itself.** The code's *own* scan is described only: there an autoencoder rightly keeps the scan's style and noise, which are no part of any known answer here.
- **Cubes:** the 64-cube scan is cut into 4x4x4 cubes; those at least half inside the brain (the training people's mean mask) are kept. Each cube is 4 numbers: its mean (times 8, so that it counts as its share of the cube's variance) and the top 3 patterns of what is left after taking the mean out.
- **Reader:** the study's wide one (`score260.make_predict_k(GRIDS["wide"])`: ridge, then a kernel on the rest), units standardized, 5 folds over the 1,000 people, the same folds for every code (`own_directions.FOLDS`). Every choice inside the fitting people.
- **R2 of a cube:** 1 - (squared error summed over the 4 numbers) / (their variance summed).

## Comparing two models, X and Y
Three runs of each. Per cube, D = mean R2 of X's three minus mean R2 of Y's three. A cube counts for X if
(a) D is at least .03;
(b) its lower limit is above 0 after correcting for all cubes (1,000 resamples of people, the largest deviation over cubes; one-sided 95%);
(c) all nine run pairs point the same way;
(d) **PROPOSED:** Y keeps at most .80 of what X keeps in that cube (mean R2 of Y / mean R2 of X). Reason under "Doubts", 1.
"X keeps something that Y lost" = at least one cube counts for X. The *strongest cube* is the counting cube with the largest D.

## Codes (saved, main bank `bank_causal_nofield_fixedpos` unless said)
| set | X, holds | Y, lost | known gap |
|---|---|---|---|
| **A** | contrastive, 10 units, 10 runs (seeds 66-75), all complete | autoencoder, 10 units, 10 runs (66-75) | T1: burden (10 of 10 runs), thickness (7). FLAIR: ventricle (10), thickness (9) |
| **C1** | E's network, contrastive, 8 units: 16 runs of seeds 6-25 that are complete | the 4 others (9, 11, 16, 17) | burden, in both scans (seed 16 only just: .42 / .35; the others about 0) |
| **C2** | E's network, 11 units, bank with a hidden spot (stage 296, `..._s283l`): 7 runs that hold the spot | the 3 that lost it | the spot, in both scans (-.07, .18, .34; bar .40) |
Labels are the saved ones (stages 162, 277, 284, 296: own part read by stage 96's kernel reader, bar .40). They are not read again.
- **Not used:** stage 302 (its faint spot is held by no whole-brain code, 0 of 10, only by codes of a cut-out cube, another input); stage 296 at 9 units (only 2 hold the spot); stage 307 (the codes come from two different image sets); stage 326 (0 of 10 at both widths).
- **Described: C3,** stage 295, sulcal width at 63% strength, 10 units: 5 runs hold it, 5 lost it. A loss spread over the whole cortex, not at one place. It cannot change the verdict.
- **Described: B,** contrastive 8 units, 9 complete and 6 just short on burden.

**False alarms:** three complete runs against three other complete runs, in A, C1 and C2.
**Bent copies:** each complete code put through stage 249's flow (`make_flow`, 3 layers), at the strength where the study's reader gets .9 of the straight code back from the bent one (found on the 2,000 training people, no image used). Three complete runs against bent copies of three others, and the reverse.
**References, described:** plain patterns of the scan (64 and 256), the true factors, an untrained network.

## Draws
100 random sets of three against three, or all there are if fewer: C2 has 35 for the loss and 70 for false alarms. The same people resamples everywhere. The draws reuse the same few runs, so they are not independent: the share flagged comes with an interval from resampling the runs, and no rule uses that interval.

## Where a factor is drawn
From the true factors alone, on the 2,000 training people, no code involved: a cube belongs to a factor if the factor's own part explains at least a quarter as much of that cube as of its best cube. "Right place" = the strongest cube is one of these or touches one (one cube of slack).
**PROPOSED:** if that area covers more than a third of all cubes, P2 is "not tested" for the set, since almost any cube would pass. The share is always given.

## Rules (each scan direction must pass by itself)
- **P1, finds a loss:** "X keeps something that Y lost" in at least 80% of the draws, in A, in C1 and in C2.
- **P2, right place:** in at least 80% of those flagged draws.
- **P3, no false alarms:** at most 10% of the false-alarm draws flagged, and at most 10% of the bent-copy draws, in either direction. **PROPOSED, added:** in A, "the autoencoder keeps something the contrastive code lost" in at most 10% of the draws. By the saved labels the contrastive codes read every factor at least as well, so on the other scan this would be wrong.

**Verdict.** *Usable:* P1, P2 and P3 pass. *Limited:* said in words, exactly what passed (for example "finds a lost lesion-sized feature, does not say where"). A failure of P3 cannot be limited away: a flag would then mean nothing. *Dropped:* P1 fails in A, or P3 fails.

## Checks. If one fails, nothing is read
1. Every code file has the bank's people in the bank's order (saved digests, true factors equal) and the labels named above.
2. **The gap is there to be seen:** in the other scan, the true own part of the lost factor explains at least .03 of at least one cube (true factors only, cross-fitted). If not, the set is "not a test" for that factor, whatever the codes do.
3. People shuffled: the largest cube R2 of a shuffled code is below .03.
4. Bent copies: the straight code comes back at .90 (+-.01), and the flow's inverse gives it back exactly.
5. Rebuilt images (C2, C3): the stored records are equal, and voxels differ from the main bank's only around the spot (`build283.py`'s own report equal to the saved one).
6. On made-up numbers with known answers the program flags what it should and nothing else, and a second program written separately gives the same D for one draw per set.

## Described only
Average share kept, relative to code plus 64 plain patterns together, and whether that average alone would have noticed each loss; the own scan; plain patterns; how many cubes count; maps; the same with the threshold at .02 and .05, with rule (d) off, and with bends at .97.

## Limits
One simulated anatomy, seven or eight factors, codes of 8 to 11 numbers. ADNI codes have 512 numbers, more noise and 431 new people, so passing here allows the test on ADNI, it does not promise it finds anything there. A factor that every code misses stays invisible.
