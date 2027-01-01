# Stage 296: does a region learn a weak local feature that the whole-brain code does not?

Rules written 21 Dec 2026, 15:10–15:11 (desktop session ba02715e), before any masked bank of this stage was built
and before any training. Claimed 15:04. The user's story for the paper: "some factors get lost, and that can affect
causal estimates for identifiability. Smaller features can be recovered via regional learning"; then "Write the
rules" (answering "Shall I write the rules for a regional test on a feature no code width recovers?"). Building and
training each need the user's OK. The user's OK for the build and for queueing the whole-brain runs: 21 Dec 15:16
("Build and queue"). The region arms wait for the whole-brain reading.

**Verdict (read 22 Dec 10:29, recorded 12:08): R3 is "not decided".** Every gate passes. The spot's own part is
held by W9 in 2 of 10 codes, W11 in 7, Rr in 10; Rn (8 of 10) fails its control and takes no part. Rr against W11
does not pass R2 (p = .105). The numbers are under "The full read".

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

- Stage 277's E10 command, changed only in the bank, the width, the seed and, for Rr, the neighbours (and
  `--keep-checkpoints`; see the amendments).
- **The region is g09:** the parcel whose scan shows the spot best in the sizing. g02 is not trained.
- **Order:** W9 and W11 first. If both read "learned", the region arms are not trained on this bank (reading C).
  No rule depends on the order.

## Gates (if one fails, nothing it covers is read)

- **M.** The masked bank equals bank L inside g09 and is zero outside, in every split and view; its latents are
  bank L's files.
- **S.** The supervised reader finds the spot's own part in the masked bank at .52 or more in the lower view (the
  sizing gave .77).
- **C (the code).** Stage 267's `warm.py` is unchanged (sha256 cee2a4d38d02); each run's recorded arguments equal
  stage 277's E10 command but for the bank, width, seed and neighbours (and kept checkpoints; see the amendments).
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
- When the spot comes in: the spot's read at each of a run's ten evaluations (from kept checkpoints; see the
  amendments).
- **The join:** each W9 code with the same seed's region block beside it, read by stage 96's kernel rule over the
  eight own parts. Is the pair complete where W9 alone is not?
- Stage 283's recipe codes on bank L, and stage 293's blocks, beside these once they are read.

## Amendments (21 Dec, decided 15:20–15:25 while building, written 15:31; before any run of this stage)

- **Kept checkpoints.** The trainer's log does not read the spot at its evaluations (it reads lesion volume, brain,
  ventricle, thickness and temporal). So "when the spot comes in" cannot come from the logs. Every run is trained
  with `--keep-checkpoints`, which saves each evaluation's weights and changes nothing else (one extra save in
  stage 267's `warm.py`). Gate C allows this fifth difference from stage 277's E10 command. The reader for those
  checkpoints is not written yet; it is described only.
- No rule, gate bar or count changed.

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
8. **The region's border cuts through the spot** (added 21 Dec 23:07, after the whole-brain read and before any
   region run has finished or been read; found while drawing `scans296.png` for the user).
   - Measured on the first 200 training subjects, as the share of the spot's summed FLAIR change: **47% lies inside
     g09** on average, 50% in g02, the rest in g01 and g04. Per subject the share inside g09 runs from 13% to 97%,
     because the spot's centre moves a little with each subject's anatomy while the parcels are fixed.
   - The parcel's border runs through the spot's target voxel (40, 32, 37): g09 ends at x = 40 and at z = 37 there.
   - So the region arms see about half the spot, and how much they see changes from person to person for a reason
     that is not the spot's size. The spot's latent correlates .41 with the change inside g09 and .76 with the
     whole change.
   - Gate S still stands (a supervised reader finds the spot's own part in the masked scans at .77 / .79), so the
     part inside g09 does carry the size. The sizing table above already showed g02 reading the spot at .65 / .70.
   - **What it changes:** a region arm that reads "not learned" has this as a plain explanation beside "a region
     does not help". Reading D would say only that this parcel, cut this way, does not learn it.
   - A cleaner test needs the spot wholly inside one parcel. Nothing is changed in this stage's runs.
9. **The spot stands alone in the graph** (added 21 Dec 23:09; the user: "is it causally related to any other
   factors? because that probably has an effect, no?"). It has no parents and no children (stage 283's notes;
   checked on this bank: its column of `causal_adj.npy` and its row are empty, and its latent correlates at most
   .021 with any other on 2,000 subjects, chance about .022).
   - Nothing else carries it: its own part is the whole factor. Burden's latent correlates .84 with ventricle's,
     so a code that holds ventricle already holds most of burden.
   - For the paper's causal claim it is the mildest loss: a code that drops an isolated factor leaves the graph
     among the others as it was. A lost mediator (burden, between ventricle and temporal) or common cause changes
     the edges among the factors that are kept.
   - So this stage tests a weak signal, not a weak node of the graph. A follow-up bank should link the spot.

## Expectation (mine, before any result; low confidence throughout)

- W: E's network may well learn this spot on the whole brain. The supervised reader finds it more easily than
  burden (.71 against .61), though its image effect is smaller. W11 "learned" about 6 in 10; reading C about 4 in
  10, so the weaker spot's rule may be needed.
- R: Rr "learned" about 2 in 3; Rn about even (it may stall, as C's g09 block did).
- Reading A or A′ on this bank: about 1 in 5.

## Seen after the rules (21 Dec, 15:14); the rules above are unchanged

- Stage 283 was scored at 15:11 by its own session (59d6bc17), which writes its verdict. I opened its `read.txt` and
  `scores.json` at 15:14, after these rules were fixed, and counted with this stage's bar (no new readout).
- **The recipe (C's network) on bank L:** the spot's own part is held in 1 of 10 codes at 9 units and 4 of 10 at
  11 units (lower-view reads .05–.48 and .23–.70). Burden's is held in 7 and 10. On bank H the spot is held in 20
  of 20.
- **What it means here.** For the recipe, the weak spot is a feature that two spare units do not reliably recover:
  in this stage's words "not learned" at 9 units and "learned in some seeds" at 11. E's network is still unknown.
  - If E's network gives the same counts, R3 falls to "otherwise", and R2 needs the region at 10 of 10 against
    W11's 4 (the smallest gap that passes from 4).
  - Expectation, revised after seeing this (marked as after the rules): reading C about 1 in 4, down from 4 in 10.

## Seen while the stage runs (21 Dec, 19:17); the rules above are unchanged

- **An interim look at W9's first five codes (seeds 6–10), by another session** (desktop session f6b2d08a, at the
  user's request: "can we do some interim scoring of this stage?"). It reported to this session at about 19:15.
  I have not re-run it. It used `bundle296.py` unchanged and this stage's scorer functions, and wrote only to its
  own scratch folder; nothing under `causal/stage296/` was written.
  - The spot's own part, T1 / FLAIR: s6 .61 / .65 (held, and the code is complete); s7 −.07 / −.09; s8 −.08 / −.06;
    s9 −.08 / −.05; s10 −.06 / −.04. Held in 1 of 5. Untrained codes: −.04.
  - Every other own part is held in 5 of 5 (medians: brain .98, ventricle .92, burden .60, thickness .86,
    temporal .94, lr .93, sulcal .89).
  - Gate C passes for the five. I checked the five logs myself: each ends in DONE after step 20,000 (17:53–17:54).
- **Not a rule reading.** R1's words are per ten codes. The stage's own read makes its own bundles of all ten and
  reads them.
- **What it already fixes:** W9 can end at 1 to 6 of ten, so "learned" (8 or more) is out for W9, and with it
  reading C. Unless a gate fails, `chain296.sh` starts the region arms after the whole-brain read.
- **Beside the recipe (described, not a rule):** the recipe held the spot in 1 of 10 codes at 9 units (stage 283);
  E's network holds it in 1 of its first 5. No sign so far that E learns the weak spot more often at this width.
- The same session will read all ten W9 codes once seeds 11–15 finish and report again.
- **All ten W9 codes, the same session's second look** (reported about 22:10, recorded 22:16; again in its scratch
  folder, not re-run by me; I read its table `interim296/w9_n10.txt` and checked that the ten logs end in DONE,
  the last at 19:42).
  - The spot's own part, T1 / FLAIR: s6 .61 / .65 and s14 .59 / .59 (held, both codes complete); s12 .34 / .25
    (below .40, not held); the other seven −.04 to −.09, the untrained level.
  - **Held in 2 of 10: R1's word would be "not learned".** Complete 2 of 10. Gate C passes for all ten.
  - Every other own part is held in 10 of 10 (medians: brain .98, ventricle .93, burden .60, thickness .86,
    temporal .94, lr .94, sulcal .88).
  - Still not the rule reading: the stage's own read makes its own bundles. Its W9 numbers should equal these;
    a difference would itself need explaining.
  - Beside the recipe (described): 2 of 10 against the recipe's 1 of 10 at 9 units. E's network does not learn
    the weak spot more often at this width. W11 (recipe 4 of 10) is still training.
  - With W9 "not learned", W11 decides which readings stay open: "not learned" keeps A and B; "learned in some
    seeds" keeps A′ and D. (The readings also need the region arms.) **Wrong, corrected at the read below:** A and
    A′ need W11 "not learned", B needs W11 "learned".
- **Timing, 22:13:** W11's seeds 6–10 are done (21:06); seeds 11–15 were at step 14,500 at 0.28 s a step, done
  about 22:40. Then the bundles and the read, and the chain starts the region arms, before midnight by my estimate.
- **From here on,** anything added to this stage or to stage 295 is written knowing these five reads. An E arm of
  stage 295's sweep was under discussion with the user (question open since about 17:00).
- **Timing.** W9's seeds 11–15 were at step 14,000 at 19:16 (0.35 s a step): done about 19:50. W11's ten then take
  about 3 h 55 min: done about 23:45, the read around midnight (my "nearer 01:00" of 17:00 was at the slower speed
  the runs had beside stage 295's bank builds).

## The whole-brain read (21 Dec, 22:43; `run/read.txt`, `run/scores.json`; recorded 22:44)

All five gates pass: C (20 of 20 runs' arguments), T (20 runs end in DONE after step 20,000), G (stage 277's E10
codes read complete in 10 of 10), S (.77), M.

| arm | the spot's own part held | R1's word | complete | median read | each code, lower view |
|---|---|---|---|---|---|
| W9 (9 units) | 2 of 10 | not learned | 2 of 10 | −.07 | −.09 −.09 −.08 −.08 −.07 −.06 −.06 .25 .59 .61 |
| W11 (11 units) | 7 of 10 | learned in some seeds | 7 of 10 | .69 | −.07 .18 .34 .67 .68 .69 .72 .76 .78 .78 |

- Every other own part is held in 10 of 10 codes at both widths. Untrained codes read the spot at −.04 and −.06.
- **R3 for now: "the region arms are to be trained".** `chain296.sh` starts them.
- W9's ten reads equal session f6b2d08a's interim table, code for code.
- **What the region arms can still give, by the rules as written:**
  - A and A′ need W11 "not learned", B needs W11 "learned", C needs both "learned": all four are out.
  - R2 (a region arm against W11, Fisher, one side, p below .025) cannot pass against 7 of 10: ten of ten gives
    p = 0.105. (`chance.txt`: W11 at 5 of 10 was the last count a region arm could beat.)
  - So the reading will be **D** (every region arm that passes its control reads "not learned") or **not decided**.
    No count in the region arms gives "a region learns what the whole brain does not" on this bank.
- **Described, no verdict:**
  - E's network at 11 against 9 units: 7 against 2 of 10 (Fisher, one side, p = .035). Two spare units do most of
    the work.
  - Beside the recipe on this bank (stage 283): 2 against 1 of 10 at 9 units (p = .50), 7 against 4 of 10 at 11
    units (p = .18). E's network is not shown to learn the weak spot more often.
  - Once the region arms are read, a region arm at 8 units against W9 can be described. It is not a rule: R2 was
    set against W11 so that width could not explain a lead.
- My expectation (A or A′ about 1 in 5) is already out.
- **The region arms started 22:51:25** (`chain.log`: "the whole-brain read: TRAIN"; `run_r.log`: gate M passes, Rn's
  seeds 6–10 on the GPU). My estimate: Rn and Rr end between 05:30 and 06:30 on 22 Dec, the read of all four
  arms soon after (`run/read.txt` is then written again).

## The full read (22 Dec, 10:29; `run/read.txt`, `run/scores.json`; recorded 12:08)

Session f6b2d08a told this session at about 12:03 that the read was written. I opened `run/read.txt` and
`run/scores.json` myself and took each run's loss from its own log.

- **The region arms trained 21 Dec 22:51 to 22 Dec 10:21** (`run_r.log`), about four hours later than my estimate.
  Rn's two sets of five took 2 h 19 min and 2 h 27 min; Rr's took 5 h 3 min and 1 h 41 min. I have not traced
  why one set was slow. No run was trained twice (`run.log` and `run_r.log` have no "once more" line).
- **All five gates pass:** C (40 of 40 runs' arguments), T (40 runs end in DONE after step 20,000), G (stage 277's
  E10 codes read complete in 10 of 10), S (.77), M.

| arm | the spot's own part held | R1's word | control | median read | each code, lower view |
|---|---|---|---|---|---|
| W9 (whole brain, 9 units) | 2 of 10 | not learned | – | −.07 | −.09 −.09 −.08 −.08 −.07 −.06 −.06 .25 .59 .61 |
| W11 (whole brain, 11 units) | 7 of 10 | learned in some seeds | – | .69 | −.07 .18 .34 .67 .68 .69 .72 .76 .78 .78 |
| Rn (g09, 8 units, 31 neighbours) | 8 of 10 | **not trained** | fails | .55 | .02 .40 .52 .53 .54 .56 .59 .60 .62 .63 |
| Rr (g09, 8 units, random batches) | 10 of 10 | learned | passes | .64 | .59 .60 .61 .63 .63 .64 .64 .64 .65 .65 |

- **The control.**
  - Rr passes: its loss at step 20,000 is .14–.20 of its step-50 value in all ten runs, and brain's own part is
    held in 10 of 10.
  - Rn fails on the loss, in every run: the loss ends at .51–.62 of its step-50 value (the bar is one half). It
    was still falling (5.6–6.2 at step 10,000, 4.9–5.7 at step 20,000). Brain's own part is held in 10 of 10.
    By the rule the arm is named "not trained" and takes no part in the reading.
- **R2.** Rr against W11: 10 against 7 of 10, p = .105, does not pass (bar .025). As written at the whole-brain
  read, no region count could pass against 7 of 10.
- **R3: not decided.** Readings A, A′, B and C are out (W11 is "learned in some seeds"). Reading D needs every
  region arm that passed its control to read "not learned"; Rr reads "learned". So the "otherwise" line applies,
  and no region arm passes R2.
- **In plain words:** on this bank the stage does not show that a region learns what the whole brain does not.
  The whole-brain code with two spare units already learned the spot in 7 of 10 seeds, so there was too little
  left for a region to win back.

**Described, no verdict:**

- **The region with random batches holds the spot in every seed,** with reads close together (.59–.65), though
  the parcel's border leaves it about half the spot (plain explanation 8). W11's codes that hold it read .67–.78.
- **Against the whole brain at 9 units** (not a rule: R2 was set against W11 so that width could not explain a
  lead): Rr 10 against 2 of 10 (Fisher, one side, p = .0004); Rn 8 against 2 (p = .012). At about the same width
  the region code holds the weak spot far more often.
- **The join** (a W9 code with the same seed's region block beside it; stage 96's rule over the eight own parts):
  W9 alone is complete in 2 of 10; with Rr's block in 10 of 10; with Rn's in 9 of 10. A joined code has 17 units.
  Against W11 alone (complete in 7 of 10, 11 units) that is again 10 against 7, p = .105.
- **Rn learned the spot although the rule names it "not trained".** It holds the spot in 8 of 10 and brain in 10
  of 10. The control's bar was set from whole-brain runs, whose loss falls to .04–.06 of its start. With
  31-neighbour batches on one parcel the other subjects in a batch are the code's near neighbours, and the loss
  stays high. The rule stands as written; the bar was a poor measure of training for this arm.
- **The block keeps the spot, not burden** (plain explanation 6 feared the opposite). Burden's own part is held
  in 0 of 10 region codes in both arms (median .23 for Rn, .31 for Rr). The region codes hold brain and
  ventricle (10 of 10) and nothing of thickness, temporal, lr or sulcal, which g09 does not show; so no region
  code is complete alone, as expected.
- Untrained region codes read the spot at .03.
- **My expectation:** Rr "learned" about 2 in 3 (it came up); Rn about even, "it may stall" (it holds the spot
  but fails the control); reading A or A′ about 1 in 5 (out since the whole-brain read).

**What it leaves open (my reading, not a rule).** The direction fits the user's story: a region code holds a
weak local feature in every seed where the whole-brain code of about the same width holds it in 2 of 10. The
rule compared against the roomier whole-brain code and did not pass, because this spot is not weak enough: two
spare units recover it in most seeds. Stage 302 is the test on a spot the whole-brain code misses at 11 units
(its pilot: 0 of 5).

**Not done, and not called for by the rules:** the one more arm (only after A′) and the weaker spot (only after
C). The reader for the kept checkpoints ("when the spot comes in") is not written. The masked bank
`bank_causal_nofield_fixedpos_s283l_g09` (3.5 GB) is needed by no rule now; it stays until the user says to
remove it.

## What this stage does not cover

- The causal estimates (stage 95's benchmark on the joined code): the next stage if reading A or A′ comes up.
- A feature at a place that varies between subjects, a spread-out feature (sulcal), all 16 parcels, C's network.

## Built (21 Dec, 15:17–15:30; no result of this stage exists yet)

- **The masked bank:** `bank_causal_nofield_fixedpos_s283l_g09` (3.5 GB), written by `mask296.py`, which runs stage
  293's `mask293.py` unchanged (sha256 72cc9b5a460f) on bank L.
  - **Gate M passes:** inside g09 every scan equals bank L's (largest difference 0), outside it is zero, in all six
    arrays; the latents are links to bank L's files.
  - **Gate S passes** (`gate_s.json`): the supervised reader finds the spot's own part in the masked bank at
    .77 / .79 (bar .52). It equals the sizing read of g09 on bank L to 4e-06.
- **Scripts:** `run296.sh` (steps `train-w`, `train-r`, `score`; five runs side by side, 3 CPU threads each; a run
  that did not finish is run once more), `bundle296.py` (stage 277's `bundle277.py` with stage 283's eight factors),
  `score296.py` (stage 278's `tally.py` per part, the gates, the control, R1–R3, the join), `test_score296.py`
  (14 tests of the rules pass).
- **Smoke runs** (`smoke/`; numbers not read): 60 steps of W9's command and of Rn's both end in DONE and keep their
  checkpoints. Their bundles carry the eight factors, and the spot's own part equals latent column 3. `score296.py`
  ran end to end on stand-in reads (random numbers in place of the readout).
- **Queued, 15:30:** `run296.sh train-w score` (PID in `run.pid`, log `run.log`). It waits until stage 293's ten
  runs end in DONE (or its script and stage 286's have gone) and fewer than three programs hold the GPU. Then W9's
  ten runs, W11's ten, the bundles and the read (`run/read.txt`).
  - **Started 15:35, not about 20:00.** Stage 286's script ended, and stage 293's session moved its runs to
    Run:ai's V100s and ended its PC script, so the GPU was free and the script's second condition held (both
    scripts gone). W9's seeds 6–10 were at step 9,600 at 16:41 (0.41 s a step while stage 295's bank builds shared
    the CPUs).
  - My estimate now: the twenty whole-brain runs end around midnight, the read soon after.
- **Not started:** the region arms (`run296.sh train-r score`, about 7 hours). They are trained after the
  whole-brain read unless it is reading C. The one more arm and the weaker spot are not built.
- **Chained, 21 Dec 16:51** (the user: "Chain them", answering "Start stage 296's region runs tonight if the
  whole-scan read calls for them?"). `chain296.sh` (ec87f7858aa1; PID in `chain.pid`, lines in `chain.log`) waits
  for the whole-brain step to end in a read. It starts `run296.sh train-r score` only if every gate passes and R3
  is the scorer's own sentence "the region arms are to be trained". No rule changed: this is the order the rules
  already give, run without a pause.
  - It stops, with its reason in `chain.log`, on reading C (the weaker spot needs the user's OK), on a failed
    gate, on a whole-brain arm with fewer than ten codes, or with less than 3 GB free on the disk.
  - It starts nothing else: not the one more arm, not the weaker spot.
  - Tested before it was started on four stand-in reads (train, reading C, a failed gate, an unread arm): only
    the first says train. The stand-ins are deleted.
  - Disk: a run with its kept checkpoints takes about 40 MB, so forty runs take about 1.6 GB (9.9 GB free).
  - If the region arms start around midnight, they end around 07:00 on 22 Dec, the full read soon after
    (`run_r.log`, `run/read.txt`).

## A run trained again is another draw, not a copy (22 Dec, from stage 301; no rule changed)

Stage 301 found that E's command is not deterministic run to run on the PC's RTX 3090: two runs of the same
command and seed differ from about step 50. Gate T's "a crash is run once more" therefore gives another draw of
the same training, not the run that crashed. No rule here needs a copy: gate C checks the trainer's checksum and
each run's arguments, never a rerun against a stored run. Up to 22 Dec 01:20 no run of this stage was trained
twice (`run.log` has no "once more" line).

## Files

- `size296.py`, `size_l.json` (the sizing above); `chance296.py`, `chance.txt` (the chance figures).
- `mask296.py`, `gate_s.json`; `run296.sh`, `bundle296.py`, `score296.py`, `test_score296.py`; `smoke/`;
  `run.pid`, `run.log`; later `bundles/`, `joined/`, `run/scores.json`, `run/read.txt`.
- `chain296.sh`, `chain.pid`, `chain.log`; later `run_r.log`.
- `scans296.py`, `scans296.png` (a picture of the training scans, drawn 21 Dec at the user's request: "can you show
  me the images that were used in the faint training"; no result).
- `design296.py`, `design296.png` (a picture of the design, drawn 21 Dec at the user's request; no result).
