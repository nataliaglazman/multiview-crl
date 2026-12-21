# Stage 297: which measure of a feature's strength orders what the recipe learns, across kinds of feature?

Rules written 21 Dec 2026 at 15:33 (desktop session 59d6bc17), before any value of the new measures was read for
this stage. The user: "Find the measure" (answering "Look for a strength measure that predicts the loss across
feature kinds (PC only)?"). No training. No bank is built.

## Why

- Stages 278, 279 and 283 point to one pattern: the code is filled strongest feature first, and the faintest
  feature is the one left out, whatever it is.
- "Strength" has so far been the image effect E (the total change of the scan when a feature's own part moves).
  E orders two soft spots (stage 283). It fails across kinds: in bank S1 sulcal has burden's E and is never
  learned, while the weak spot of bank L has less than half of burden's E and is learned in some seeds.
- Without a measure that can be computed before training, the pattern is not a rule.

## Words

- **Own part:** a factor's own noise, the part its parents do not predict.
- **Effect run:** stage 278's `effect.py`. One own part moves by plus and by minus half of its own standard
  deviation; nothing else changes; the two scans are compared, on 120 test subjects.
- **Held:** a code holds an own part when stage 96's kernel readout reads it at .40 or more in both views (the
  count stage 296 uses).
- **Kinds of weak feature we have:** a soft spot at a fixed place (burden; the spot of H and L) and a small shift of
  the cortex's edges everywhere (sulcal in S1). Two kinds only.

## The measures (all fixed here; a part's value is the smaller of its two views)

| name | what it is | where it comes from |
| --- | --- | --- |
| E | total change: the summed squared difference of the two scans, mean over subjects | stored by every effect run |
| P | peak: the largest change of any one voxel, median over subjects | stored by the same runs, as `peak` |
| V | change per voxel: the square root of E over the part's extent N (the number of voxels that carry the change; stage 278's participation ratio, median over subjects) | from the stored E and N |
| R | supervised linear read of the own part from the raw scans (2,000 training subjects, read on 1,000) | `readable.py` outputs of stages 279 and 283 |

- E and R are the two references. Both are already known to fail on the pair that matters (S1's sulcal against
  L's spot), so they are in the table to show the failure with the same rules, not as candidates.
- P and V are the candidates. Both say how concentrated the change is. Neither has a free setting.
- **Honest note on what I had seen.** P and N were computed and printed by the effect runs of stages 278, 279 and
  283. I do not have those values in view and did not open the files before writing these rules, but I cannot
  rule out having seen some of them earlier in this session. E, R and the outcome counts below I know.
- **Why not "relative to the augmentations", which I named to the user as my best guess.** In the scan itself a
  shift of two voxels changes every edge more than any weak feature does, the lesion's included. The recipe is
  blind to shifts by its design (convolutions and position-free pooling), not by the size of the change. So that
  measure has to be taken in the network's own features, which means building the untrained network. P and V are
  the plain stand-ins. If both fail, the untrained network is the next step (not run here).

## The outcome

- For each bank and each own part, from the stored scores (no new fit):
  - **held at the matched width:** how many of the ten codes hold the part (main bank and S1: 8 units; H and L: 9);
  - **held with room:** the same two units wider (S1: 10 units; H and L: 11; main bank: stage 278's 15 codes at 10).
- 30 points: the main bank (7 parts, stage 76 B's codes), S1 (7), H (8), L (8).
- Known before the rules: S1's sulcal is held in 0 of 10 at either width; L's spot in 1 of 10 and 4 of 10; H's spot
  in 10 of 10 at both; burden in 7 of 10 (H, L; 9 units) and 10 of 10 with room (S1, H, L).

## Rules

- **M1, the three weak features (the test that matters).** By "held with room" their order is: S1's sulcal (never),
  L's spot (some seeds), burden (always). A measure **orders the weak features** when S1's sulcal is below L's
  spot and L's spot is below burden (burden's smallest value over the four banks), each by a factor of 1.25 or
  more. A step smaller than that reads **tied**; a step the wrong way reads **reversed**. Either fails M1.
- **M2, the whole table (described).** Spearman's rank correlation between the measure and "held at the matched
  width" over the 30 points. And per bank: is the part with the smallest value the part held least often (a tie in
  the count is broken by the lower mean read)? Given as k of 4 banks.
- **M3, no false alarm.** Count the parts that are held in every code with room and whose value is at or below L's
  spot's. Zero is a pass.
- **M4, the verdict on what exists.**
  - A measure passes M1 and M3: **it orders what the recipe learns on the features we have.**
  - P and V both pass: both are kept, and M5 says where they differ.
  - Neither passes: **no stored measure does**, and the untrained network is next.
- **M5, the prediction for stage 295 (written before that stage builds a bank or trains).** Stage 295 trains sulcal
  at × 0.1, × 0.2 and × 0.4 at 8 and 10 units and reads how many of ten 10-unit codes hold sulcal's own part
  (its rule R1: 0–2, 3–7 or 8–10).
  - Three effect runs here (sulcal only, 120 subjects) give each measure's value at those doses. The stored sizing
    runs of stage 279 (× 0.04, 0.05, 0.18, 0.25; 60 subjects) are shown beside them.
  - Two cut points per measure, each the geometric mean of two calibration values: c1 between S1's sulcal and L's
    spot, c2 between L's spot and burden.
  - A dose below c1 is predicted **0–2 of ten**; between c1 and c2, **3–7**; above c2, **8–10**.
  - E's prediction is given by the same arithmetic beside it. If a passing measure and E predict the same three
    zones, stage 295 cannot tell them apart and the notes say so.
  - A fourth dose that stage 295 places by its own rule is read off the same scale.
  - This stage changes no file of stage 295. Its session finds the prediction here and in the handoff log.

## What chance does, and what this stage cannot show

- M1 is three points. A measure with no relation to learning puts three points in the right order one time in six.
  Two candidates of one family (both measure concentration) make that somewhat more likely. So passing M1 says
  **"not ruled out"**, and failing says **"ruled out"**. Only M5, checked against stage 295's result, can confirm.
- Most of the 30 points are strong parts that every code holds. M2 is therefore dominated by ties and is described,
  not ruled on.
- A feature's own strength cannot say how often it is held at the matched width: that depends on what else the
  code must hold (burden: 6 of 10 on the main bank, 10 of 10 in S1). The measures are asked for the order within a
  bank and for learnability with room.
- Two kinds of weak feature, one recipe, ten seeds (the recipe is deterministic: stage 279).
- The values are means or medians over 120 subjects; the 1.25 factor is there so that a near-tie is not read as an
  order.

## Expectation (mine, before reading the values)

E and R fail M1. P and V pass M1 and M3. For stage 295 I expect P to put × 0.1 below c1 or near it and × 0.4 above
c2; low confidence, since I do not know how the peak grows with the dose.

## Readings (21 Dec; measured 15:36, written 15:38)

`table.txt`, `table.json`. 10 tests pass (`tests.log`). The three dose runs kept all 120 subjects.

| measure | S1's sulcal (never held) | L's spot (some seeds) | burden (always, with room) | steps | M1 |
| --- | --- | --- | --- | --- | --- |
| E, total change | 0.83 | 0.38 | 0.89 | × 0.46, × 2.33 | **reversed** |
| P, peak | .060 | .071 | .082 | × 1.18, × 1.17 | **tied** (right order, under the 1.25 bar) |
| V, change per voxel | .035 | .054 | .065 | × 1.53, × 1.21 | **tied** (second step under the bar) |
| R, supervised linear read | .56 | .71 | .61 | × 1.27, × 0.86 | **tied** |

### By the rules

- **M1.** No measure orders the three weak features by the bar set. E puts S1's sulcal above L's spot. P and V
  put the three in the right order, by steps smaller than 1.25.
- **M2 (described).** E, P and V each name the part held least in 4 of 4 banks (burden on the main bank and in H,
  sulcal in S1, the spot in L); Spearman +.64, +.64, +.63 over the 30 points. R does in 3 of 4 (+.55).
- **M3.** E, P and V pass (no always-held part at or below L's spot). R fails (7 parts).
- **M4: no stored measure does.** By the rule the untrained network is next; not run here.
- Against my expectation: I expected P and V to pass. They do not.

### What the table says

- **Inside one bank, how faintness is measured does not matter.** Total change, peak and change per voxel all name
  the part the codes hold least, in every bank.
- **Across kinds, none of them separates clearly.** The three weak features go from never held to always held,
  and they sit within a factor of 1.4 on P and 1.85 on V. The order is right on both and is probably not noise
  (sulcal × 0.05 measured twice gives P .058 and .060). The bar was 1.25 and stays.
- **What differs between the kinds is extent.** Sulcal's change at × 0.05 is spread over about 660 voxels of the
  cortex (3,700 at × 1); the spots' over 130 to 210. Raising sulcal's dose mostly adds voxels: from × 0.05 to × 0.2
  the total goes up 4 times, the extent 2.5 times and the peak 1.45 times.
  - So a total measure overrates a thin, wide change, and a per-voxel measure hardly moves with the dose.
  - The right measure probably lies between the two: the change inside what one unit of the network sees, or the
    change against what else varies at the same voxels. I did not build one here. With three calibration points,
    anything designed now is fitted after the fact.

## Amendment A1 (21 Dec 15:38; before stage 295 has built a bank or trained): record what each measure would predict

- M5 was written for measures that pass M1. None does. P and V still differ in what they say about stage 295's
  doses, and stage 295's result can tell them apart, so their readings are recorded now. They are not predictions
  this stage stands behind. They are there to be checked.
- Cut points as M5 defines them: E 0.56 and 0.58; P .065 and .076; V .044 and .060.

| sulcal dose | E | P | V | E says (held of ten, 10 units) | P says | V says |
| --- | --- | --- | --- | --- | --- | --- |
| × 0.05 (S1, known: 0 of 10) | 0.83 | .060 | .035 | 8–10 (wrong) | 0–2 | 0–2 |
| × 0.1 | 1.64 | .071 | .038 | 8–10 | 3–7 | 0–2 |
| × 0.2 | 3.31 | .087 | .045 | 8–10 | 8–10 | 3–7 |
| × 0.4 | 7.34 | .117 | .056 | 8–10 | 8–10 | 3–7 |
| × 1 (main bank, known: 15 of 15) | 26.5 | .180 | .084 | 8–10 | 8–10 | 8–10 |

- **How stage 295 reads against this.** Sulcal held in 8–10 codes at × 0.2: P's reading. Held in 3–7 at × 0.2 and at
  × 0.4: V's. Held in 0–2 at × 0.2: neither, and the transition is later than any per-voxel measure says.
- P at × 0.1 equals P of L's spot (.071), so P says sulcal at × 0.1 behaves like that spot: about 4 of 10 at
  10 units and 1 of 10 at 8.
- Stage 279's sizing runs at × 0.18 and × 0.25 (60 subjects) fall on the same curve (`table.txt`).

## Where it stands (15:38)

- The question has a partial answer. Within a bank, any image measure finds the dropped part. Across kinds, no
  stored measure passes; total change is ruled out, and peak and change per voxel are undecided.
- Stage 295 (another session's; rules written, nothing built) is the test that can decide between P and V, or
  reject both. I changed none of its files.
- Not done: the untrained-network measure. It is worth building only if stage 295 rejects P and V, or with more
  calibration points than three.

## Files

- `measure297.py` (reads the stored effect, readable and score files; the rules), `test_measure297.py`, `doses/`
  (the three effect runs, 120 subjects each, with logs), `table.json`, `table.txt`, `tests.log`.
