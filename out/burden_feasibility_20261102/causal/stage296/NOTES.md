# Stage 296: does a region learn a weak local feature that the whole-brain code does not?

Rules written 21 Dec 2026, 15:10–15:11 (desktop session ba02715e), before any masked bank of this stage was built
and before any training. Claimed 15:04. The user's story for the paper: "some factors get lost, and that can affect
causal estimates for identifiability. Smaller features can be recovered via regional learning"; then "Write the
rules" (answering "Shall I write the rules for a regional test on a feature no code width recovers?"). Building and
training each need the user's OK.

## Why

- The story's third part says a region recovers weak local features. On images nothing shows it yet.
  - Simulations S10–S13: crop views are complete in 6 of 6, whole views in 0–3 of 6.
  - Stage 286's early read went the other way (the regional code reads burden's own part at .13–.47, the whole-brain
    code at .58–.68), but it set C's network against E's. Stage 293 tests E's network on the lesion's parcels.
- Neither is the case that matters. On the main bank two spare units already recover burden (15 of 15; E's network
  10 of 10). A region earns its place only on a feature the whole-brain code does not learn.
- **The mechanism under test:** a weak feature is not learned because stronger ones already tell the subjects
  apart. A region keeps all of a local feature and about a sixteenth of everything else.
- **Why the weak spot, not sulcal.** Sulcal × 0.05 is the one feature known to be never learned (stage 279), but it
  is spread over 15 of the 16 parcels (stage 151), so a region shrinks it with everything else. Stage 283's bank L
  has a local, soft-edged spot weaker than burden. Whether E's network learns it on the whole brain is not known;
  arm W measures it, and the reading depends on it.

## Terms

- **Own part:** a factor's own noise in the generator's graph. The spot has no parents, so its own part is the
  factor itself.
- **Bank L:** stage 283's `bank_causal_nofield_fixedpos_s283l`: the main bank plus a second small sphere (the spot)
  at a fixed place, gain 0.275. Eight shared factors; matched width 9 units.
- **E's network:** stage 277's (four convolutions, flatten, one linear map; the scan alone, no residual, no
  prediction term), trained by stage 267's `warm.py`.
- **Region:** one of stage 151's 16 geometric parcels (made from voxel coordinates, no labels). A regional run sees
  the scan with every voxel outside the parcel set to zero (stage 293's `mask293.py`).
- **Held:** the spot's own part reads at .40 or more in both views from the code, by stage 278's per-part kernel
  readout on the 1,000 test subjects. The same reader and bar for every arm.
- **Words for an arm of ten codes** (as stage 295): held in 0–2 **not learned**, 3–7 **learned in some seeds**,
  8–10 **learned**.

## Known before these rules

- **Bank L** passed stage 283's gates: the spot's image effect is 0.38 / 0.97, 0.43 times burden's; a supervised
  linear reader of the whole scan finds the spot's own part at .71 / .79 and burden's at .61 / .68.
- **Sizing for this stage** (15:05–15:08, `size296.py`, `size_l.json`): the same supervised reader on one parcel's
  voxels of bank L. It uses labels and reads no code.

  | region | voxels | spot (T1 / FLAIR) | burden | ventricle | brain |
  |---|---|---|---|---|---|
  | g09 | 5,089 | .77 / .79 | .65 / .67 | .53 / .51 | .84 / .84 |
  | g02 | 5,049 | .65 / .70 | −.01 / −.02 | .33 / .35 | .86 / .84 |
  | g09 + g02 | 10,138 | .81 / .83 | .58 / .63 | .74 / .71 | .92 / .91 |
  | g01, g05, g10 | about 5,100 each | −.01 to .08 | g10 .41 / .41 | | |

  - The spot's target voxel (40, 32, 37) lies in g09, beside g02. g09's scan shows more of the spot than the whole
    scan does for this reader (.77 against .71): fewer voxels that have nothing to do with it.
  - g09 also shows the lesion and the ventricle. So the spot's region still holds three stronger parts.
- **E's network on the main bank** (stages 277, 284): complete in 16 of 20 at 8 units and 10 of 10 at 10 units. Its
  failures lack burden's own part entirely.
- **Batches.** C's g09 block stalled with 31-neighbour batches and trained with random ones (stage 275, post hoc).
- **Not known when these rules were written:** stage 283's readings (the recipe on banks H and L; its scoring was
  running and I did not open its output) and stage 293's (E's network on the lesion's parcels; it trains tonight).

## Arms (all on bank L, E's network, seeds 6–15, 20,000 steps, the PC's 3090)

| arm | view | units | batches | runs |
|---|---|---|---|---|
| W9 | whole brain | 9 (matched) | E's own, 31 neighbours | 10 |
| W11 | whole brain | 11 (two spare) | 31 neighbours | 10 |
| Rn | g09 only | 8 | 31 neighbours | 10 |
| Rr | g09 only | 8 | random (`--code-neighbours 1999`) | 10 |

- Stage 277's E10 command, changed only in the bank, the width, the seed and, for Rr, the neighbours.
- **The region is g09:** the parcel whose scan shows the spot best in the sizing. g02 is not trained.
- **Order:** W9 and W11 first. If both read "learned", the region arms are not trained on this bank (reading C).
  No rule depends on the order.

## Gates (if one fails, nothing it covers is read)

- **M.** The masked bank equals bank L inside g09 and is zero outside, in every split and view; its latents are
  bank L's files.
- **S.** The supervised reader finds the spot's own part in the masked bank at .52 or more in the lower view (the
  sizing gave .77).
- **C (the code).** Stage 267's `warm.py` is unchanged (sha256 cee2a4d38d02); each run's recorded arguments equal
  stage 277's E10 command but for the bank, width, seed and neighbours.
- **T.** Every log ends in DONE after step 20,000 (a crash is run once more).
- **G.** In the same scoring call, stage 277's ten E10 codes read complete in 10 of 10.
- **The control, per region arm:** the block trained. Its training InfoNCE at step 20,000 is at most half its
  step-50 value in every run, and brain's own part (in g09's scan at .84) is held in at least 8 of its ten codes.
  A region arm that fails the control is named **not trained** and takes no part in the reading.

## Rules

- **R1, each arm:** its word, from the number of codes that hold the spot's own part.
- **R2, the region against the whole brain with spare units:** each region arm's count against W11's, Fisher's
  exact test, one side, p below .025 (two region arms).
- **R3, the reading.**
  - **A.** W9 and W11 "not learned", Rn "learned": **a region learns a local feature that the whole-brain code does
    not learn at either width.** Only the view differs between Rn and W.
  - **A′.** W9 and W11 "not learned", Rr "learned", Rn not: **the region learns it with random batches.** Then one
    more arm is trained (below), because the batches differ as well as the view.
  - **B.** W11 "learned", W9 not, a region arm "learned": **the region learns it; so do two spare units.** The
    region is no better than width here.
  - **C.** W9 and W11 "learned": **not a test on this bank.** E's network learns the weak spot on the whole brain.
    The weaker spot's rule applies (below).
  - **D.** W11 not "learned", and every region arm that passed its control reads "not learned": **the region does
    not learn it either.**
  - **Otherwise:** if a region arm passes R2, **the region learns it more often than the whole brain with spare
    units**; if not, **not decided**. Both region arms "not trained": **not decided.**

## Two additions fixed now, each at most once

- **One more arm, after A′:** W11 with random batches, ten seeds. "Not learned": reading A stands, with random
  batches on both sides. "Learned": **the batches, not the region.** Otherwise not decided.
- **A weaker spot, after C:** bank L2 at half the gain (0.1375), built and gated as stage 283's banks, plus gates M
  and S for g09. If it passes, the same four arms are trained on it and R1–R3 are read there. If the spot is no
  longer in the scans (gate S or stage 283's K3 fails), the stage ends: **no local feature weak enough for the
  whole-brain code to miss could be built.**

## Described, no verdict

- Per arm: each of the eight own parts' median read; how many codes hold burden's own part; the spot at stage
  151's line (.13) beside .40; the untrained twins.
- When the spot comes in: the trainer's own reading of it at each of a run's ten evaluations.
- **The join:** each W9 code with the same seed's region block beside it, read by stage 96's kernel rule over the
  eight own parts. Is the pair complete where W9 alone is not?
- Stage 283's recipe codes on bank L, and stage 293's blocks, beside these once they are read.

## Chance, computed before the rules were fixed (`chance296.py`, `chance.txt`; exact sums, ten codes per arm)

- **Reading A by chance:** with no difference between whole brain and region, at most 1 in 2,000 at any rate tried.
  With the whole brain at .05–.10 and the region at .90 it comes up in 80–91% of cases (86–97% for A or A′).
  With .20 against .80 only 31%: rates that far from 0 and 1 mostly end in "otherwise".
- **R2:** with no difference a region arm passes in under 1% of cases. With .30 against .90 one arm passes in 67%;
  with .50 against .90 in 30%. The smallest gaps that pass: 0 → 5, 2 → 8, 5 → 10.
- **The control:** a block that holds brain's own part at a true rate of .95 passes in 98.8%; at .80 in 68%.

## Plain explanations to keep in view

1. **The batches.** Random batches may help or hurt on their own. Rn keeps W's batches; the one more arm covers Rr.
2. **The width.** The region has 8 units for about five parts that g09 shows; W11 has 11 for eight. R2 is read
   against W11, the whole brain's roomier arm.
3. **The region was picked with labels.** The parcels are label-free, but g09 was chosen by a supervised read of
   the spot. In use, all 16 parcels would be trained. This stage trains one to save runs, so it tests "the parcel
   that shows it", not a search.
4. **A fixed site.** The spot is where it is in every subject. A feature whose place varies is not tested.
5. **The masked input.** E's network sees zeros outside g09, an input unlike the whole scan.
6. **g09 holds the lesion too.** The block may keep burden and drop the spot, as a whole-brain code would.
7. **Twenty thousand steps, ten seeds, one network, one bank.**

## Expectation (mine, before any result; low confidence throughout)

- W: E's network may well learn this spot on the whole brain. The supervised reader finds it more easily than
  burden (.71 against .61), though its image effect is smaller. W11 "learned" about 6 in 10; reading C about 4 in
  10, so the weaker spot's rule may be needed.
- R: Rr "learned" about 2 in 3; Rn about even (it may stall, as C's g09 block did).
- Reading A or A′ on this bank: about 1 in 5.

## What this stage does not cover

- The causal estimates (stage 95's benchmark on the joined code): the next stage if reading A or A′ comes up.
- A feature at a place that varies between subjects, a spread-out feature (sulcal), all 16 parcels, C's network.

## To build (nothing is built yet)

- The masked bank through stage 293's `mask293.py` (g09 of bank L); gates M and S (`size296.py` on the masked bank).
- `bundle296.py`: stage 277's `bundle277.py` with stage 283's eight factors; `score296.py`: stage 278's `tally.py`
  per part, the gates, the control, R1–R3; tests; `run296.sh` (five runs side by side, as stage 277).
- GPU: 40 runs, about 14 hours on the PC's 3090, which is busy until about 03:30 on 22 Dec (stages 286 and 293).

## Files

- `size296.py`, `size_l.json` (the sizing above); `chance296.py`, `chance.txt` (the chance figures).
