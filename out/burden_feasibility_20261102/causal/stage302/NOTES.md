# Stage 302: a faint, causally linked spot that lies wholly inside one region

Rules written 21 Dec 2026, 23:58 (desktop session ba02715e), before any bank of this stage was built and before
any training. Two numbers under "Where a spot can sit" were set to the saved outputs' values on 22 Dec, 00:12;
no rule, bar or count changed. Claimed 21 Dec 23:54. The user, on stage 296's spot: "is it causally related to
any other factors? because that probably has an effect, no?"; then "Write the rules" (answering "Write the rules for
a cleaner test: a fainter, causally linked spot wholly inside one region?"). Building a bank and training each need
the user's OK.

**Verdict (the test read 22 Dec 22:41, the added arm 23 Dec 02:33, recorded 02:41): the region learns the spot more often
than the whole-brain code, with random batches on both sides, and adding its code repairs the estimate.** Every gate
passes. Codes, of ten, that hold the spot's own part:

| | 31-neighbour batches | random batches |
|---|---|---|
| the whole brain, 11 units | 0 (W) | 0 (Wr, the added arm) |
| the region, 8 units | 0 (Rn) | **7** (Rr) |

R4's words: "the region learns it more often than the whole-brain code with spare units (R3: repaired)"; the added arm's:
"the test's reading stands with random batches on both sides". Rr's code beside W's removes about half of the bias that
the missing spot causes: .093 → .049 (T1), .094 → .050 (FLAIR); the true spot value brings it to .026 / .028. A second
whole-brain code (Wr's) in its place removes none of it.

**What it does not show:**

- **That a region is enough.** It needs random batches as well (Rn 0 of 10). Say "a region trained on random batches".
- **That a region fixed in advance would do.** The cube was placed on the spot. Stage 151's 16 parcels cut this spot in
  two: g09 holds 53% of its change in the scans on average, g01 47%, and neither holds all of it in anyone (200 test
  subjects, `site/share.txt`).
- **That a region learns it every time.** 7 of 10 is "learned in some seeds"; "holds" needed 8.
- Anything beyond one spot at one strength, E's network and simulated scans.

## Why

Stage 296 asked whether a region learns a weak local feature that the whole-brain code does not. Three things in
its dataset blur the answer:

1. **The spot was not weak enough.** The whole-brain code with spare units learned it in 7 of 10 codes. Ten
   region codes cannot beat 7 of 10 by the stage's own rule (10 against 7 gives p = .105).
2. **The region's border cut the spot.** On average 47% of the spot lay inside the region (13% to 97% by person).
3. **The spot stood alone in the graph.** No other factor causes it and it causes none. The paper's story is about
   factors that sit in a causal graph, and about what losing one does to a causal estimate.

This stage repeats the test on a spot built to fix all three, and adds the causal estimate.

## Terms

- **Main bank:** the study's synthetic dataset, seven shared factors (brain, ventricle, burden, thickness,
  temporal, lr, sulcal) with a known causal graph. **Burden** is the lesion's size.
- **Spot:** a second small lesion-like sphere, drawn by stage 283's `spot.py`. Its size follows one number per
  person, the **spot's value**.
- **Linked:** the spot's value is `0.6 × brain + 0.8 × noise`. Brain is the brain-size factor (the root of the
  graph, standard normal). The noise is new for each person and independent of every other factor. So the graph
  gains one edge, brain → spot; the spot's value has unit variance and correlates .6 with brain.
- **Own part:** a factor's own noise. For the spot it is the noise above: the 64% of the spot's variance that
  brain does not explain. A code that holds brain reads the other 36% without holding the spot at all, so only
  the own part counts.
- **Held:** the spot's own part reads at .40 or more in both views (T1 and FLAIR) from a code, by stage 278's
  per-part kernel readout on the 1,000 test subjects. The same reader and bar for every arm.
- **Words for an arm of ten codes** (as stages 295 and 296): held in 0–2 **not learned**, 3–7 **learned in some
  seeds**, 8–10 **learned**.
- **E's network:** stage 277's (four convolutions, flatten, one linear map; the scan alone), trained by stage
  267's `warm.py` with stage 277's E10 command.
- **Region (the cube):** a cube of 17 voxels a side (4,913 voxels; stage 151's parcels have about 5,100), fixed
  for every person: x 27–43, y 30–46, z 30–46. A regional run sees the scan with every voxel outside the cube
  set to zero (stage 293's design). It is one cell of a regular 17-voxel grid whose origin is set so that the
  cell is centred on the spot's place. Its shape and size use nothing about the spot; its position does.
- **Rung:** one strength of the spot (one bank). Rung A is the stronger, rung B the fainter.
- **Joined code:** a whole-brain code with the same seed's region code beside it.

## Known before these rules

- **Stage 296's whole-brain read** (bank L: isolated spot, radius 0.09, gain 0.275): E's network holds the spot
  in 2 of 10 codes at 9 units and 7 of 10 at 11 units. Its region arms are training tonight and are not read.
- **Stage 283:** the frozen recipe holds bank L's spot in 1 of 10 codes at 9 units and 4 of 10 at 11. The spot's
  image effect against burden's by gain, at radius 0.09: 0.25 → 0.38, 0.35 → 0.70, 0.5 → 1.3, 1.0 → 3.5.
- **Stage 298** (treatment-effect task on stage 283's codes): leaving the isolated spot out of the true factors
  raises the bias by .097; weak-spot codes are more biased than strong-spot codes by .055 / .053 at 9 units,
  only when the spot is a confounder.
- **Where a spot can sit** (today, `site/`; white-matter maps of all 3,400 subjects from the generator, no scan
  and no training):
  - **No parcel of stage 151's 16 can hold a whole spot in everyone** (300 training subjects). At radius 0.09 the
    best parcel has room in 26% of people; at 0.06, in 57%; at 0.03, in 85%. The deep white matter lies on the
    parcels' borders.
  - A spot of radius 0.09, 0.08 or 0.07 has no single place either: some people's nearest free place is 6, 5 or
    4 voxels from the best target.
  - **Radius 0.06, target voxel (35, 38, 38): every one of the 3,400 subjects has room within one voxel.** The
    spot's centre lands on (35, 38, 38) in 75% of people, (35, 38, 39) in 15% and (35, 39, 39) in 10%. Bank L's
    spot wandered (SD 2.3 voxels, up to 13). Two mirror-image places pass; this is the larger one, which is
    also the farther from the lesion.
  - That place is on the border of parcels g09 and g01. The cube around it lies wholly inside the brain mask and
    its faces are at least 7 voxels from the spot's centre; the spot's image change reaches at most about 3.8.
  - The lesion's centre is inside the cube in 1 of 3,400 people and within 5 voxels of it in 118 (3.5%).
- **How much a missing linked spot biases the estimate** (today, `power302.py`, `power.txt`; stage 298's task and
  estimator on the true factors, 40 tasks, no code): bias without the spot minus with it is +.098 with no link
  (stage 298's .097), **+.066 at link 0.6**, +.038 at link 0.8; with the spot switched off in the task it is
  0 ± .002 at every link. So link 0.6 leaves three times stage 298's margin of .02.
- **Not known when these rules were written:** stage 296's region arms, stage 295's doses, stage 300's regional
  code, and anything about a spot of radius 0.06 in the scans (no such bank exists).

## The bank

The main bank plus one spot, drawn by stage 283's `spot.py` with four changes. Nothing else changes, so every voxel
outside the spot is the main bank's and no subject is redrawn.

| | bank L (stages 283, 296) | this stage |
|---|---|---|
| radius | 0.09 | 0.06 |
| target voxel | (40, 32, 37) | (35, 38, 38) |
| the spot's value | free latent column 3 alone | 0.6 × brain + 0.8 × column 3 |
| gain (how much the size varies) | 0.275 | rung A 0.40, rung B 0.25 |

- The smaller radius is what lets the spot sit at one place inside one region. It also makes the spot fainter:
  about 30% of bank L's volume.
- **How faint, roughly** (a guess from stage 283's table, the volume and the link; the build measures it): the
  own part's image effect is about 0.4 of bank L's at rung A and about 0.2 at rung B.
- The graph for scoring is the main bank's plus brain → spot. The spot's own part is latent column 3.

## Procedure

1. **Build rung A** and pass the bank gates and gate S.
2. **Pilot on rung A:** the whole-brain arm at 11 units, five codes, seeds 16–20. If at most 1 of 5 holds the
   spot, rung A is the test bank. If 2 or more hold it, rung A is too strong: its bank is removed (its gates and
   pilot codes are kept) and rung B is built, gated and piloted the same way.
3. **If rung B's pilot also fails** (2 or more of 5), or a rung fails gate S (a fainter rung would only be
   harder to read), the stage ends: **no spot was found that the scans show and the whole-brain code misses.**
   With the pilot failing twice that is a finding: E's network learns spots this faint when they sit at one
   place.
4. **The test** on the chosen rung: arms W, Rn and Rr with seeds 6–15. Pilot codes never enter a count.

## Arms (E's network, 20,000 steps, the PC's 3090)

| arm | sees | units | batches | seeds | runs |
|---|---|---|---|---|---|
| P (pilot) | whole brain | 11 | 31 neighbours | 16–20 | 5 a rung |
| W | whole brain | 11 (three spare) | 31 neighbours | 6–15 | 10 |
| Rn | the cube only | 8 | 31 neighbours | 6–15 | 10 |
| Rr | the cube only | 8 | random (`--code-neighbours 1999`) | 6–15 | 10 |

- Stage 277's E10 command, changed only in the bank, the width, the seed and, for Rr, the neighbours (and
  `--keep-checkpoints`, as stage 296).
- Eight factors, so 11 units leave three spare; stage 296's W11 is the same arm on bank L.
- A region arm has fewer units than W, so width cannot explain a region's lead.

## Gates (if one fails, nothing it covers is read)

- **B0, same people.** The nine stored latent columns equal the main bank's in every split; no subject redrawn.
- **B1, same scans outside the spot.** Every voxel that differs from the main bank lies inside the cube, in every
  subject, split and view; the lesion's records are the main bank's.
- **B2, one place.** Every subject's spot centre is one of the three voxels named above.
- **B3, the link.** On the training subjects the spot's value has SD within .03 of 1 and correlates with brain
  within .03 of .60; its own part correlates below .05 with each of the other seven factors.
- **S, the scans show it.** Stage 296's supervised reader (`size296.py`: it uses labels and reads no code) finds
  the spot's own part from the cube's voxels at .50 or more in the lower view.
- **M.** The masked bank equals the rung's bank inside the cube and is zero outside, in every split and view.
- **C, T, G:** as stage 296 (the trainer's checksum and each run's arguments; every log ends in DONE after step
  20,000, a crash is run once more; stage 277's ten E10 codes read complete in 10 of 10 in the same scoring call).
- **The control, per region arm** (as stage 296): the block trained. Its training InfoNCE at step 20,000 is at
  most half its step-50 value in every run, and brain's own part is held in at least 8 of its ten codes. Brain is
  also what a region code needs to tell the spot's own part from the part brain explains. If the supervised
  reader finds brain in the cube below .70, the build stops and I come back to the user before any training.
  A region arm that fails the control is named **not trained** and takes no part in the reading.
- **For R3:** stage 298's task and sensitivity gates on this bank's factors (leaving the spot out of the true
  factors raises the bias by .02 or more with its interval above zero when the spot is a confounder; within
  ±.02 when it is not; bias with all eight within ±.03).

## Rules

- **R1, each arm:** its word, from the number of codes that hold the spot's own part.
- **R2, the region against the whole brain:** each region arm's count against W's, Fisher's exact test, one
  side, p below .025 (two region arms).
- **R3, the causal estimate.** Stage 298's treatment-effect task (true effect 1; its estimator, folds and 100
  tasks; the spot on, as a confounder, and off), with this bank's spot value as the eighth factor. For each seed
  the adjustment set is the W code alone, or the W code joined with the region code of the arm that R1 reads
  better (a tie goes to Rn). Bias is the mean estimate minus 1, per view.
  - `C_on = bias(W alone) − bias(joined)` with the spot on; `C_off` the same with it off; `D = C_on − C_off`.
  - **Repaired:** in both views D is .02 or more with its interval wholly above zero, and C_on's interval is
    wholly above zero.
  - **Not repaired:** in both views D's upper bound is below .02.
  - **Unresolved** otherwise.
  - **Its control:** the same join with the region code's subject rows shuffled (one fixed shuffle a seed). If
    that D's interval leaves ±.02 in either view, R3 is void: more units alone moved the estimate.
  - Intervals: stage 298's paired bootstrap (10,000 draws over the ten seeds and the 100 tasks), seed 302.
  - Diagnostic, no verdict: the W code with the true spot value beside it.
- **R4, the reading.**
  - **Holds.** W "not learned", a region arm "learned", R3 "repaired": **a faint local factor that the
    whole-brain code misses is learned by the code of the region that contains it, and adding that code removes
    the bias the missing factor causes in a treatment-effect estimate.**
  - **Learned, estimate not repaired.** The same counts, R3 not "repaired": the first half of that sentence
    only, with R3's word beside it.
  - **Only with random batches.** As either reading above, but Rr is the arm and Rn is not "learned": one more
    arm is trained (below), because the batches differ as well as the view.
  - **The region does not learn it either.** W not "learned", and every region arm that passed its control
    reads "not learned". The small-crop arm (below) then says which of two things this means.
  - **Not a test.** W "learned": the pilot misjudged the rung. Nothing is concluded about regions.
  - **Otherwise:** if a region arm passes R2, **the region learns it more often than the whole-brain code with
    spare units**, with R3's word; if not, **not decided.** Both region arms "not trained": **not decided.**

## Additions fixed now, each at most once

- **After "the region does not learn it either": a small crop.** Arm Rc: the same network on the scan masked to
  an 11-voxel cube centred on the target (1,331 voxels, the whole spot inside in everyone), 8 units, random
  batches, ten seeds. "Learned": **a region of a parcel's size does not learn it; a small crop does.** Not
  "learned" (or its control fails): **too faint for this objective at any crop; nothing is concluded about
  regions.**
- **After "only with random batches": W with random batches**, ten seeds. "Not learned": the reading stands with
  random batches on both sides. "Learned": **the batches, not the region.** Otherwise not decided.
- **After "holds": a whole-brain code as wide as the joined one** (19 units), ten seeds. If it is "learned", the
  sentence gains: **so does a whole-brain code of the joined width.** If "not learned", width alone does not do it.
- **The link itself, only on the user's word** (it costs a bank and 20 runs). The same rung with the link off:
  the spot's value is column 3 alone and the gain is 0.8 times the rung's, so the own part's image effect
  matches to first order. Arms W and the better region arm, ten seeds each. For each arm, the count with the
  link against the count without it, Fisher's exact test, two sides, p below .05: **the link changes what is
  learned** or **no difference shown** (ten codes resolve only large differences).

## Described, no verdict

- Per arm: each of the eight own parts' median read; how many codes are complete (stage 96's rule); the spot's
  value (not only its own part); the untrained twins.
- Each region code alone, the joined code, and the region code with the true brain value beside it (does a miss
  come from the spot or from brain?).
- The own part's image effect against burden's (stage 278's measure), beside stage 283's table.
- The estimated graph (PC on the read factors): does the edge brain → spot appear with the W code alone and with
  the joined code? Described only; its power at 1,000 subjects is not measured.
- Stage 296's arms on bank L beside these.

## Chance, computed before the rules were fixed (`chance302.py`, `chance.txt`; exact sums)

- **The pilot** uses a rung when at most 1 of 5 codes hold the spot. A rung that W truly learns in 10% of codes is
  used in 92% of cases; 20% → 74%; 30% → 53%; 50% → 19%; 70% → 3%. So a used rung can still be one W learns
  in a third of codes. The test's own W arm, on new seeds, is what R2 and R4 read.
- **R2 by chance:** with no difference a region arm passes in under 1% of cases (either arm: at most 1.2%). The
  smallest counts that pass: W 0 → region 5, 1 → 7, 2 → 8, 3 → 9, 4 → 10.
- **"Holds" (its counts) by chance:** with no difference, at most 0.4%. With W at .05–.10 and a region arm at .90
  it comes up in 92–98%; .20 against .90 in 67%; .20 against .80 in 61%; .30 against .90 in 38%.
- **The control and the small crop:** a part truly held in 95% of codes reads "at least 8 of 10" in 98.8%; in 80%
  of codes, 68%.
- **R3:** stage 298's intervals for a paired contrast were about ±.01. The most the join can remove is about
  .066 (above); stage 298's codes showed 57% of their ceiling. So a full repair should clear .02 and a half
  repair may not.

## Plain explanations to keep in view

1. **Too faint for any arm.** A region arm that misses the spot may only show that this objective cannot learn
   a feature this small. The small-crop arm separates the two; gate S only shows the spot is in the scans.
2. **One place.** This spot sits within a voxel of one place; bank L's wandered. That alone may make it easier
   for every arm, the whole-brain one included. So bank L's counts do not carry over, and the pilot measures W
   on this bank.
3. **The link handicaps a region code read alone.** To read the spot's own part a code must also hold brain.
   The control requires brain in the region code, and the described read with the true brain value shows how
   much of a miss is brain's.
4. **The cube is placed on the spot.** It is not one of the 16 parcels: none of them can hold a spot wholly
   (above). So this stage says what a region learns when it contains the whole feature. How often a fixed grid
   contains a feature is stage 296's question, and a second, shifted grid is the plain fix.
5. **Batches.** Stage 275's g09 block stalled with 31-neighbour batches and trained with random ones. Hence two
   region arms and the addition for W.
6. **The pilot's choice.** A rung is chosen because five codes missed the spot; by chance the test's W arm may
   then learn it more often (see Chance). R2 uses the test's W arm only.
7. **Sub-voxel size changes.** At radius 0.06 the spot's radius is about 1.9 voxels and varies by a fraction of
   a voxel, so its signal is a brightness change of the same few dozen voxels. Gate S checks it is readable.
8. **The lesion in the cube.** In 3.5% of people part of the lesion shows in the cube. Too few to explain a
   region arm's read of the spot's own part, which is independent of burden.
9. **More units in the join.** R3's joined code has 19 units against 11. The shuffled join controls for the
   reader; the 19-unit whole-brain arm (an addition) for the network.
10. **The mask's edges.** A masked scan is zero outside the cube, so its faces are artificial edges. The spot is
    at least 7 voxels from them.
11. **A lost factor other than the spot.** E's incomplete codes on the main bank lack burden's own part. With
    eight factors a W code may lose burden instead. R1 counts the spot only; completeness is described.

## Expectation (mine, before any result; low confidence throughout)

- Rung A's pilot passes with about 40%; rung B's, if reached, with about 70%. Gate S passes at rung A; at rung B
  I am unsure.
- In the test W reads "not learned" (65%, given the pilot). A region arm reads "learned" with about 50%; Rr more
  likely than Rn. R3 "repaired" given that, about 60%.
- "Holds" overall: about one in four. The likeliest other endings: "the region does not learn it either", and
  no usable rung.

## What this stage does not cover

- A feature that a region's border cuts (stage 296), other kinds of feature (stage 295's sulcal doses), the
  frozen recipe, real scans.
- Whether a fixed grid of regions would contain such a feature.
- Graph discovery as a rule (described only), and any link other than brain → spot at 0.6.

## Resources (what the build and the runs need; each needs the user's OK)

- **Disk.** A rung's bank is 6.8 GB and its masked copy 3.5 GB (10.3 GB together). The PC has 8.6 GB free.
  (As built, 22 Dec: 3.4 GB without the residual channel; 4.9 GB free after rung A.) Mine
  to remove when their stages are read: stage 296's masked bank (3.5 GB, after its read, about 06:30 on 22 Dec)
  and stage 295's three banks on the PC (20.4 GB; identical copies are on both clusters; needed here until
  stage 295 is scored).
- **GPU.** The PC's 3090 trains stage 296's region arms until about 06:00–06:30. A pilot is five runs, about
  1.75 hours. The test is 30 runs, about 10.5 hours. Each addition is 10 runs, about 3.5 hours.
- **CPU.** A bank builds in about 20–25 minutes (as stage 283's).

## Built and queued (22 Dec, 00:14–00:46; the user: "Build and queue")

The user's OK covered rung A's bank and its five pilot runs, queued behind stage 296's region runs. Nothing else is
started: no test run, no region arm, no rung B.

- **Code** (all in this folder): `spot302.py` (stage 283's sphere and placement, with the value 0.6 × brain + 0.8 ×
  column 3, radius 0.06 and the target (35, 38, 38)), `build302.py`, `gates302.py`, `size302.py` (stage 296's
  supervised reader on the cube), `bundle302.py`, `score302.py` (the pilot's read), `run302.sh`.
  `test_spot302.py`: 9 tests pass (a four-subject build included). `test_score302.py`: 6 pass.
- **Rung A's bank** `bank_causal_nofield_fixedpos_s302a` (gain 0.40), built 00:22–00:35, 3.4 GB.
  - It has no residual channel. E's network reads the scan alone (`--cut-residual`), so no run of this stage
    loads one. That halves the bank (the rules' 6.8 GB assumed one).
  - The stored latents and `causal_adj.npy` are the main bank's, unchanged: latent column 3 is the spot's own part.
    The spot's value and the edge brain → spot are put into each bundle by `bundle302.py`.
- **Gates on rung A** (00:35–00:39; `gates/a/gates.txt`, `gates.json`, `size.json`): all pass.

  | gate | reading |
  |---|---|
  | B0 | the whole bank; 0 subjects redrawn |
  | B1 | 0 voxels changed outside the cube, in 3,400 subjects and both views; the lesion's records are the main bank's |
  | B2 | the spot's centre: (35, 38, 38) in 2,562 people, (35, 38, 39) in 514, (35, 39, 39) in 324; the scans' change is centred within 0.04 voxels of it |
  | B3 | the value's SD 1.002; its correlation with brain .595; the own part's with the other seven at most .018 |
  | S | the spot's own part from the cube's voxels: .83 / .84 (bar .50) |
  | brain's bar | brain from the cube: .95 / .95 (bar .70) |

  - Described: a person's spot changes 125 voxels at the median (81 to 251); the largest change is 1.19.
  - The supervised reader in the cube, lower view: brain .95, ventricle .79, lr .82, sulcal .55, thickness .41,
    temporal .28, burden −.02 (the lesion is not in the cube), the spot's value .88. In the small crop the spot's
    own part reads .83 as well.
- **Smoke** (00:39–00:46; `smoke/`): a 100-step run on rung A, its trained and untrained bundles, and the pilot's
  read on stand-in copies of that bundle. In the bundles the spot's column is its value, the graph has
  brain → spot, and the own part is column 3 (correlation 1.000000). The read ran end to end; in it stage 277's ten
  E10 codes read complete in 10 of 10 (gate G).
- **Queued, 00:46:** `run302.sh pilot a` (PID in `run.pid`, log `run.log`). It waits until stage 296's run script
  has ended and fewer than three programs hold the GPU, then trains the five pilot runs (seeds 16–20, 11 units),
  bundles them and writes `pilot/a/read.txt`. Stage 296's last region runs should end about 06:30 and its read
  about 07:10, so the pilot's read should come about 09:00.

## Seen after the rules (22 Dec, 00:39); the rules above are unchanged

- **On the whole scan the supervised reader finds rung A's own part at .69 / .81.** Bank L's spot read .71 / .79
  there. So by this measure rung A is no fainter than bank L, although the spot is smaller and only 64% of its
  variance is its own. The likely reason is the fixed place (plain explanation 2): the same voxels change in
  everyone, which a linear reader likes.
- The image effect (stage 278's measure), which my "about 0.4 of bank L's" guessed at, is not measured yet.
- What this changes: nothing in the rules. My own guess that rung A's pilot passes (40%) now looks high. If the
  whole-brain code learns rung A, rung B is the next step, as written.

## The pilot on rung A (22 Dec, 11:58; `pilot/a/read.txt`, `pilot/a/scores.json`; recorded 12:09)

Session f6b2d08a told this session at about 12:03 that the read was written. I opened both files myself.

- **Trained 10:31:40 to 11:56:48** (`run.log`): five whole-brain runs at 11 units, seeds 16–20, after stage 296's
  run script ended. No run was trained twice.
- **Every gate passes:** the bank's gates (B0–B3, S; the spot's own part from the cube .83, brain .95), C (5 of 5
  runs' arguments), T (5 of 5 end in DONE after step 20,000), G (stage 277's E10 codes complete in 10 of 10).
- **The spot's own part is held in 0 of 5 codes.** T1 / FLAIR: −.08 / −.09, −.08 / −.09, −.08 / −.07,
  −.08 / −.08, −.08 / −.08. The untrained codes read it at −.07, so the trained codes hold nothing of it.
- **The pilot's rule: rung A is the test bank** (at most 1 of 5). Rung B is not built.
- **Described:** every other own part is held in 5 of 5 (medians, lower view: brain .98, ventricle .93, burden
  .65, thickness .87, temporal .94, lr .94, sulcal .89). So no code is complete (0 of 5), and the spot is the one
  part missing. The training InfoNCE fell from 9.3–9.5 at step 50 to .48–.55.
- **Beside bank L (stage 296):** there the whole-brain code at 11 units held the spot in 7 of 10. The supervised
  reader finds the two spots about equally well on the whole scan (rung A .69 / .81, bank L .71 / .79), so that
  reader does not say what the network learns. Rung A's spot is smaller and linked to brain.
- **How sure the pilot is:** 0 of 5 leaves a true rate of up to .45 open (one side, 95%). The test's own W arm,
  on seeds 6–15, is what R2 and R4 read.
- **My expectation** (the pilot passes with about 40%, revised down at 00:39): it passed.
- These five codes never enter a test count.

## Seen before the test: stage 296's Rn failed the same control (22 Dec, 12:09; no rule changed)

Written after stage 296's full read and rung A's pilot, before any test run of this stage exists.

- Stage 296's Rn (parcel g09, 8 units, 31-neighbour batches) failed the control in all ten runs: its loss ended
  at .51–.62 of its step-50 value (the bar is one half) and was still falling. It held the spot in 8 of 10 and
  brain in 10 of 10 all the same. Its Rr passed (.14–.20) and held the spot in 10 of 10.
- This stage's Rn has the same control, batches and width on a region of about a parcel's size. So it will
  probably read "not trained" here too.
- **The rules already cover it.** With Rn "not trained", W "not learned" and Rr "learned", R4 reads "only with
  random batches", and the addition trains W with random batches (ten seeds). The likely path is then 40 runs,
  not 30.
- **I leave the control as written.** A looser bar chosen now would be fitted to stage 296's ten runs.
- Expectation, revised (after stage 296 and the pilot, before any test run): W "not learned" about 3 in 4;
  Rn "not trained" about 4 in 5; Rr "learned" about 3 in 4.

## The test: built and queued (22 Dec, 12:11–12:16; the user: "Build and queue")

The user's OK (answering "Build and queue stage 302's test on the PC (30 runs, about 11 hours)?") covers the cube's
masked bank and the 30 runs of arms W, Rn and Rr on rung A. It does not cover an addition: the extra whole-brain
arm with random batches, the small crop and the 19-unit arm each wait for the reading and the user's word.

- **The masked bank** `bank_causal_nofield_fixedpos_s302a_cube` (3.4 GB), written by `mask302.py` at 12:12 in 29
  seconds: rung A's scans, zero outside the rules' 17-voxel cube. The latents, the lesion cells, the graph and
  `bank302.json` are links to rung A's files.
  - **Gate M passes**, also with every array compared with rung A's a second time (`check a cube --deep`):
    inside the cube the largest difference is 0, outside every voxel is 0, in all six arrays.
  - Gate S is not run again: it reads the cube's voxels of rung A (.83 / .84), which gate M shows are the masked
    bank's.
- **`test302.sh`** (steps `train` and `score`): before training it checks rung A's bank gates, the pilot's rule
  and gate M. Then W's ten runs, Rn's and Rr's (seeds 6–15), five side by side with 3 CPU threads each; a run
  that did not finish is run once more. The commands are stage 277's E10 command but for the bank, the width, the
  seed, the neighbours (Rr) and `--keep-checkpoints`, as in stage 296. Then the bundles and `test302.py read a`.
- **Smoke** (12:14; `smoke/rn`, `smoke/rr`; numbers not read): 100 steps of Rn's command and of Rr's on the masked
  bank both end in DONE and keep their checkpoints. Rn's trained and untrained bundles carry the eight factors,
  the spot's value in its column and the edge brain → spot.
- **Queued 12:15:30** (`test302.sh a train score`, PID in `test.pid`, lines in `test.log`). The GPU was free, so
  W's seeds 6–10 started at once (.27 s a step at step 400).
  - My estimate from stage 296's and the pilot's speeds: W about 2 h 50 min, Rn about 4 h 45 min, Rr about 3 h
    25 min, so the runs end at about 23:15 and the read follows within the hour.
  - Disk: 6.2 GB free after the masked bank; the 30 runs with their kept checkpoints take about 1.2 GB.
  - **12:37: the runs are at .33 s a step, not .27.** Another session's stage 314 programs use about eight CPU
    cores, and the trainers are CPU-bound (the GPU is at 49%). If that lasts, the runs end nearer 01:30 on
    23 Dec than 23:15. I stop nothing of another session's.
  - Two background waits of this session end when `test302.sh` and stage 295's watcher end, so that the readings
    are recorded when they land.
- **The test's read is written while the runs train** (`test302.py`: the gates, the control, R1, R2, R3's task and
  R4), before any test run has finished. What it fixes that the rules left open is listed under "The test's
  scorer" below.

## The test's scorer (22 Dec, 12:18–12:36; written before any test run finished)

`test302.py` (the gates, the control, R1, R2, R4) and `effect302.py` (R3's task). At 12:35 the first five W runs
were at step 3,550 of 20,000; no test run had finished and no test bundle existed.

**What the rules left open, fixed here before any result:**

- **R3's region arm.** The rules say "the arm that R1 reads better (a tie goes to Rn)". It is chosen among the
  arms that passed their control, since an arm that fails it takes no part in the reading. If neither passed,
  R3 is not read.
- **When R3 is computed:** whenever the gates pass and such an arm exists, whatever the counts. Several of R4's
  readings quote R3's word.
- **Two codes side by side.** Stage 298's estimator gives all code columns one shared scale, so of two codes set
  side by side the one with larger raw numbers would count for more. Each code is first divided by one number,
  its root-mean-square column SD over the 1,000 test subjects (no labels). For the W code alone this changes
  nothing.
- **The shuffle** of R3's control: one fixed permutation of the region code's subject rows a seed (generator seed
  302 + the run's seed).
- **The diagnostic:** the true spot value enters as one of the task's own covariates beside the W code, as stage
  298's "given" did.
- **The bootstrap:** stage 298's construction (10,000 paired draws over seeds and tasks) with seed 302, for R3's
  intervals and for the sensitivity gate.
- **"Only with random batches" with R3 "repaired"** calls for two additions: W with random batches, and the
  19-unit whole-brain arm.

**Checks of the scorer (none reads a test run):**

- `test_test302.py`: 19 tests pass (R4's table, R3's words, the region arm, the control, R2, the run names
  against `test302.sh`, gate C, the effect task's helpers).
- **R3's gate on this bank's true factors** (`gates/a/effect/`, 100 tasks, no code involved): passes. Leaving the
  spot out raises the bias by +.067 [+.059, +.076] when it is a confounder and by +.001 [−.002, +.003] when it
  is not; with all eight factors the bias is −.007 and −.010. So the most a join can remove is about .067.
- **A mock read with a known answer** (`smoke/mock_test/`; 30 stand-in bundles made from the true factors plus
  noise, ten effect tasks): the stand-in W code carries seven factors and not the spot, the stand-in Rr code
  carries brain and the spot's value, the stand-in Rn code brain and noise. The scorer reads W 0 of 10, Rr 10 of
  10, Rn 0 of 10; R2 passes for Rr; the join removes D = +.061 [+.039, +.083] (T1), the shuffled join +.002
  [−.005, +.009], the true spot +.063. With ten tasks R3's gate is not read, so the mock's R3 is "not read"
  by design; R4's sentence for those counts is printed as "only with random batches".
- The mock ran beside the training for about twelve minutes and slowed it from .27 to .33 s a step meanwhile.

**Not written yet at 12:36 (described only, no rule waits for them; done after the reading, see "The rules' other
described items"):** the estimated graph (does brain → spot appear), the own part's image effect against burden's, and the
reader for the kept checkpoints.

## The test's reading (22 Dec, 22:41; `run/read.txt`, `run/scores.json`, `run/effect.json`; recorded 22:46)

Trained 12:15 to 22:25 (`test.log`): 30 runs, each once. Gates bank, pilot, M, C, T and G all pass.

| | W | Rn | Rr |
|---|---|---|---|
| sees / units / batches | whole brain / 11 / neighbours | cube / 8 / neighbours | cube / 8 / random |
| **the spot's own part held (R1)** | **0 of 10: not learned** | **0 of 10: not learned** | **7 of 10: learned in some seeds** |
| its read, each code, sorted | −.10 to −.08 | −.03 to .01 | .25 .31 .34 .48 .52 .54 .58 .58 .63 .68 |
| untrained twins, median | −.07 | −.02 | −.02 |
| control: loss at step 20,000 over step 50; brain held | (.04–.06; 10) | passes (.32–.41; 10) | passes (.11–.14; 10) |
| R2, against W | | p = 1: does not pass | p = .0015: passes |
| other own parts, median: brain / ventricle / lr | .98 / .93 / .94 | .97 / .91 / .93 | .90 / .85 / .85 |
| sulcal / thickness / temporal / burden | .89 / .87 / .94 / .64 | .46 / .36 / .12 / −.04 | .38 / .18 / .08 / −.06 |

- **R3, with Rr's code: repaired.** The gate on the true factors passes. D = C_on − C_off (the bias removed when the spot
  is a confounder, less what the same join does when it is not):

  | | bias, W alone | W + Rr's code | W + the shuffled code | W + the true spot | D | shuffled D |
  |---|---|---|---|---|---|---|
  | T1 | +.0925 | +.0490 | +.0958 | +.0258 | +.041 [+.034, +.049] | −.000 [−.003, +.002] |
  | FLAIR | +.0936 | +.0500 | +.0970 | +.0281 | +.043 [+.036, +.050] | −.001 [−.003, +.002] |

  D is above zero in each of the ten seeds (.028 to .052) and is 61% / 65% of what the true spot removes.
- **R4.** "Holds" needs a region arm at 8 of 10; Rr has 7. So the rules' last line applies: W is not "learned", a region
  arm passes R2, and the sentence is the one in the verdict.

**The gap in this reading** (closed 23 Dec 02:33, see "The added arm's reading"). The rules send "only with random batches" (Rr at 8 or more, Rn below) to one more arm, W with
random batches, "because the batches differ as well as the view". At 7 of 10 the same doubt holds, but the rules' last
line calls for no arm; I did not foresee this case. What the three arms say directly:

- the same batches, whole brain against region: 0 against 0;
- the same region, neighbour against random batches: 0 against 7 (p = .0015, not a rule's comparison).

So the test shows that the region needs random batches here. Whether random batches need the region is open. **The arm that
settles it is the addition already written above** (W with random batches, ten seeds; "not learned": the reading stands
with random batches on both sides; "learned": the batches, not the region; otherwise not decided). Its words were fixed
before any result; running it in this branch is my proposal after the reading, and it needs the user's OK. My guess: "not
learned" about 4 in 5, because the whole brain's anatomy alone already tells the subjects apart in a random batch.

**Described, no verdict:**

- **All ten Rr codes hold the spot; three do not hold brain well enough to separate its own part.** The spot's value reads
  at .72 (median) and at .40 or more in 10 of 10. With the true brain value beside the code the own part is held in 10
  of 10 (median .61). This is plain explanation 3.
- **Joined with W's code, the spot is held in 10 of 10 and the joined code is complete in 10 of 10** (stage 96's rule); W
  alone 0 of 10. With Rn's code: 0 of 10.
- Neighbour batches turn the region code to fine anatomy instead: Rn holds sulcal in 9 of 10 codes (Rr 1) and thickness
  in 2 (Rr 0).
- **Beside stage 296** (bank L: larger, isolated spot whose place varies; parcel g09): W at 11 units 7 of 10, Rn 8 of 10
  (failed its control), Rr 10 of 10. So on both banks random batches serve the region better.

**The rules' other described items** (22 Dec, 22:48–23:03, `describe302.py`; `run/described_*.txt`; no verdict):

- **The spot's image effect** (stage 278's measure, 120 test subjects). The own part's is .09 / .23, burden's .89 / 2.21:
  **a tenth of burden's**. Bank L's spot had .43. So rung A is about four times fainter than stage 296's spot by this
  measure, although the supervised reader finds the two about equally well.
- **The estimated graph** (PC at alpha .01 on factors read from the codes, 300 held-out subjects, ten seeds and two views;
  the true skeleton has seven links):

  | read from | true links found | wrong links | wrong links at the spot | F1 |
  |---|---|---|---|---|
  | the true factors (one graph) | 6 | 0 | 0 | .92 |
  | W alone | 5.8 | 1.4 | .9 | .82 |
  | W + Rr's code | 6.0 | .55 | 0 | .89 |
  | W + the shuffled code | 5.9 | 1.2 | .7 | .84 |

  Without the spot in the code the graph gets a false link ventricle–spot in 14 of 20 graphs; with Rr's code in none.
  **(23 Dec: the rise in F1 is not the region's. A second whole-brain code gives .90. Only the clean links at the spot are;
  see "The added arm's reading".)**
  The link brain–spot itself appears in every graph, also with W alone, because the spot's value read from a code that
  lacks it is brain's value again. So "does the edge appear" says nothing here; the false links do.
- **When the spot comes in** (the ten kept checkpoints of all 30 runs, `audit302.py`'s reader, lower view):

  | step | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 16k | 18k | 20k |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Rr, median (codes at .40 or more) | −.01 (0) | .06 (0) | .24 (0) | .36 (1) | .38 (3) | .45 (7) | .48 (7) | .51 (7) | .55 (7) | .53 (7) |

  W and Rn never show it: their highest read in any seed at any checkpoint is −.01 and .00. So they do not learn it and
  lose it later; they never learn it. In Rr it comes in from step 4,000–6,000 in every seed; seeds 7, 9 and 14 level
  off at .3–.4 from about step 8,000.

**Against my expectation:** W "not learned" (3 in 4) came out. Rn "not trained" (4 in 5) was wrong: Rn trained and learned
nothing of the spot. Rr "learned" (3 in 4) missed by one code. R3 "repaired" (about 60%) came out.

**The runs checked** (`audit302.py`, 51 seconds, no fault): every run's arguments are stage 277's E10 command but for the
bank, width, seed, neighbours and kept checkpoints; 400 finite loss lines, 11 evaluations and one DONE in each log; Rr's
batches are random and the others' are not; 30 different models, each equal to its own checkpoint at step 20,000; the
bundles come from their own runs and the same test subjects; Rn and Rr start from the same untrained codes. A kernel
reader written for this check, with its own folds and settings, counts the same codes (0, 0, 7; 10 with the true brain
value; largest difference .08). R3's means come out the same from the 16,000 raw fits.

## The added arm: the whole brain with random batches (rules 22 Dec, 23:13, before any run of it; the user: "Run it"; training since 23:14)

The user's OK answers "Shall I train the whole-brain code with random batches on the faint-spot dataset, ten runs on the
PC?". It covers these ten runs and their reading, and no other addition.

- **Arm Wr:** W's command with `--code-neighbours 1999` in place of 31, nothing else: E's network, the whole brain of rung
  A's bank, 11 units, 20,000 steps, seeds 6–15, kept checkpoints. Each run starts from the same untrained network as W's
  run with that seed.
- **The reading, in the words fixed on 21 Dec** ("Additions fixed now"), from the number of Wr codes that hold the spot's
  own part:
  - 0–2, **not learned:** the test's reading stands with random batches on both sides. The region learns the spot more
    often than the whole-brain code.
  - 8–10, **learned:** the batches, not the region.
  - 3–7: **not decided.**

**Three things those words leave open, fixed here before any run:**

1. **The arm has to train.** The region arms' control applies to Wr too: the training loss at step 20,000 is at most half
   its step-50 value in every run, and brain's own part is held in at least 8 of 10 codes. If it fails, Wr is "not trained"
   and the reading is "not decided": a code that did not train cannot show that the whole brain misses the spot.
2. **The direct comparison is printed beside the reading:** Rr's 7 of 10 against Wr's count, Fisher's exact test, one side.
   Wr 0 gives p = .0015, 1 gives .0099, 2 gives .035. So at 2 the words say "stands" while the comparison misses R2's bar
   (.025); I would then say both.
3. **The causal estimate, described, no verdict.** R3's task once more with Wr's code in the place of Rr's: W joined with a
   second whole-brain code that saw random batches. If that join removes the bias as well, the repair is not the region's.

Gates as in the test: C (the arguments), T (ten logs end in DONE after step 20,000; a crash is run once more) and G
(stage 277's ten E10 codes read complete in 10 of 10 in the same call). The bank's gates have passed.

**Chance:** a whole-brain code that learns the spot in 10% of runs reads "not learned" in 93% of cases; 20% → 68%; 30% →
38%; 50% → 5%; 70% (Rr's rate) → 0.2%.

**What it cannot show:** that the region is enough alone. With neighbour batches the region code misses the spot too (Rn 0
of 10), so the most this can support is "the region, trained with random batches".

**Expectation:** "not learned" about 4 in 5, "not decided" about 1 in 8. Random batches may also cost the whole-brain
code burden's own part, as for the frozen recipe; no rule reads that.

**Started 23:14** (`wr302.sh a train score`, derived from `test302.sh`, which stays as it ran; PID in `wr.pid`, lines in
`wr.log`). Its ten commands are W's ten word for word but for the neighbours and the run's name. The first five runs
(seeds 6–10) begin with the same step-0 evaluation as W's runs, their batches are random (neighbourhood spread 1.0), and
they take .28 s a step. At that speed the ten end at about 02:35 on 23 Dec and the reading follows within 20 minutes.

**The arm's scorer** `wr302.py` was written 23:15–23:18, with the first runs at step 900 of 20,000 (`test_wr302.py`: 7 tests
pass). It reads Wr with `test302.py`'s and `effect302.py`'s own functions, as the other arms were read. Two trial
reads with known answers (23:18–23:25, ten effect tasks each; `smoke/wr_rr/`, `smoke/wr_w/`), an arm of the test standing in
for Wr: Rr's codes read 7 of 10 with the test's own reads, the joined code complete in 10 of 10, and a bias equal to W + Rr's
in every fit; W's codes read 0 of 10 and their join repairs nothing (D +.001, +.000). In both, the W-alone fits are the test's
numbers. Stage 295's scorer now also waits while `wr302.py` runs (`score295.sh`, replaced by rename; it was not running).

## The added arm's reading (23 Dec, 02:33; `run/read_wr.txt`, `run/scores_wr.json`, `run/wr/`; recorded 02:41)

Trained 22 Dec 23:14 to 23 Dec 02:25 (`wr.log`): ten runs, each once. Gates bank and pilot, C, T and G pass. So does the
control: the loss ends at .03–.04 of its step-50 value in every run, and brain is held in 10 of 10 codes.

**The spot's own part is held in 0 of 10 codes: not learned.** The ten reads are −.12 to −.10 (untrained twins −.07). In the
words fixed on 21 Dec, **the test's reading stands with random batches on both sides:** the region learns the spot more
often than the whole-brain code. Rr's 7 of 10 against Wr's 0 of 10 gives p = .0015, below R2's bar, so the word and the
direct comparison agree.

**The causal estimate (described, no verdict): the repair is the region's.** R3's task with Wr's code in the place of Rr's:

| bias, the spot a confounder | W alone | W + Wr's code | W + Rr's code | W + the true spot |
|---|---|---|---|---|
| T1 | +.0925 | +.0862 | +.0490 | +.0258 |
| FLAIR | +.0936 | +.0885 | +.0500 | +.0281 |

- The small drop with Wr's code is there with the spot out of the task as well, so none of it is the spot's: D = +.000
  [−.003, +.003] (T1), −.001 [−.003, +.002] (FLAIR). Rr's code gave +.041 / +.043.
- Fit by fit W + Wr is more biased than W + Rr by +.037 [+.029, +.045] / +.038 [+.030, +.047], in each of the ten seeds.

**Also described:**

- **Not hidden, absent.** With the true brain value beside Wr's code the spot's own part still reads −.01 (Rr's: held in 10
  of 10). At none of the ten kept checkpoints of any run does it read above zero. Joined with W's code (22 units) it is
  held in 0 of 10. With the pilot that makes 25 whole-brain codes, none of which holds the spot.
- **The other seven factors are held in 10 of 10 codes, burden included,** but each reads lower than in W in every seed:
  brain .87 (W .98), ventricle .87 (.93), burden .55 (.64), thickness .67 (.87), temporal .89 (.94), lr .88 (.94), sulcal
  .84 (.89). So on the whole brain neighbour batches sharpen what E's network holds anyway; in the region they cost it
  the spot.
- **The estimated graph, with a correction.** As in "The rules' other described items", 20 graphs an arm:

  | read from | true links | wrong links | F1 | graphs with a wrong link at the spot (seeds) | with thickness–burden |
  |---|---|---|---|---|---|
  | W alone | 5.8 | 1.4 | .82 | 16 (10) | 10 |
  | W + Rr's code | 6.0 | .55 | .89 | **0 (0)** | 11 |
  | W + Wr's code | 6.0 | .40 | .90 | 7 (5) | 0 |
  | W + Rr's code, shuffled | 5.9 | 1.2 | .84 | 11 (7) | 10 |
  | W + Wr's code, shuffled | 5.95 | 1.15 | .85 | 10 (7) | 11 |

  A second whole-brain code lifts the whole graph's score as much as the region's code does, so that rise must not be put
  down to the region. The two mend different links: the region's code clears every wrong link at the spot, the second
  whole-brain code clears thickness–burden and leaves some at the spot (ventricle 3 graphs, burden 3, thickness 2).

**Why, probably (a guess, not tested).** In a random batch the whole brain's anatomy already tells people apart: the loss
ends at .21, against .96 in the region. So the spot has little left to pay for on the whole brain and more in the region. This
does not explain Rn: its loss ends highest (3.60), yet it learns sulcal and not the spot.

**Against my expectation:** "not learned" (4 in 5) came out. Random batches did not cost the code burden's own part.

**The runs checked** (`audit302.py`, now all 40 runs, 47 seconds, no fault): the same checks as before. Wr's batches are
random, its runs start from W's untrained codes, the second reader also counts 0 of 10, the W-alone fits are the same numbers
in both files, and the means above come out again from the raw fits.

**Open: regions fixed in advance.** This stage placed its region on the spot. A method cannot: it does not know where the
feature is. Two of the 16 parcels would see this spot, each about half of it on average (above). So the question is whether
half is enough, and if not, whether a second, shifted set of regions that holds it whole is. No rules are written; it needs
the user's word.

## A run trained again is another draw, not a copy (22 Dec, from stage 301; no rule changed)

E's command is not deterministic run to run on the PC's RTX 3090 (stage 301: two runs of one command and seed
differ from about step 50). So "a crash is run once more" (gate T) gives another draw of the same training, and a
pilot or test code cannot be reproduced bit for bit by training it again. No rule of this stage needs that.

## Files

- `NOTES.md` — these rules.
- `white302.py`, `site/white_{train,val,test}.npz` — every subject's white-matter map, from the generator.
- `site302_parcels.py`, `site302_search.py`, `site302_place.py`, `site/*.txt` — the checks under "Where a spot
  can sit".
- `site302_share.py`, `site/share.txt` — how much of the spot each of the 16 fixed parcels holds (23 Dec).
- `power302.py`, `power.txt` — the true-factor check for R3.
- `chance302.py`, `chance.txt` — the chance figures.
- `mask302.py` — the cube's masked bank and gate M. `test302.sh`, `test.pid`, `test.log` — the test's runs and read.
- `test302.py`, `effect302.py`, `test_test302.py` — the test's read (R1–R4) and its tests; `gates/a/effect/` — R3's
  gate on the true factors; `smoke/rn`, `smoke/rr`, `smoke/mock_test/` — the smoke runs and the mock read.
  `joined/`, `run/scores.json`, `run/read.txt`, `run/effect.json`, `run/effect_fits.csv` — the reading.
- `audit302.py` — the check of the test's and the added arm's runs and readings from the raw files.
- `wr302.sh`, `wr.pid`, `wr.log`, `wr302.py`, `test_wr302.py`, `smoke/wr_*` — the added arm Wr: its runs, read, tests and
  trial reads. `run/read_wr.txt`, `run/scores_wr.json`, `run/wr/` — its reading.
- `describe302.py`, `run/described_*` — the described items: image effect, estimated graph, the kept checkpoints
  (`graph wr` and `course wr` for the added arm).
- `design302.py`, `design302.png` — a picture of the design.
- `spot302.py`, `build302.py`, `test_spot302.py` — the linked spot, the bank builder, their tests.
- `size302.py`, `gates302.py`, `gates/a/` — gate S's reader, the bank gates, rung A's build log and gate outputs.
- `bundle302.py`, `score302.py`, `test_score302.py`, `run302.sh`, `run.log`, `run.pid` — the pilot's bundles,
  read, tests and run script. `pilot/a/` will hold its read; `smoke/` holds the smoke run and the mock read.
