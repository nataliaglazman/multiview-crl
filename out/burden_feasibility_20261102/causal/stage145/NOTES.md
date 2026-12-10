# Stage 145: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8831–9158 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 145: which groups of factors can region crops separate, does a trained whole-view code already carry them, and does crop training give them? (sub-blocks from regions; rules written 7 Dec about 11:10, before its code ran and before any result; the user said "but the thing is i dont need the blocks to completely isolate each factor. would that make the crops still useful to find sub-combinations of factors? i think in general we need to start trying to identify sub-blocks or how different parts of the image relate to the code", then "Include crop training" to these rules)

- **Why.**
  - Stage 137 asked each local crop to show one factor and stopped at its gate. Under partial observability (Yao et
    al. 2024) that is not needed. A crop seen in both views identifies the block of factors it shows, whatever is in
    it, and a T1 crop paired with a FLAIR crop of another region identifies what the two show in common.
  - So what decides the split is each factor's **signature**, the set of crops it shows in. Factors with different
    signatures can be separated; factors with one signature stay one **piece**. Brain in every crop is the piece
    every crop shares.
  - The simulator already behaves this way. S11's regions arm identified three-factor blocks as blocks, with every
    own part complete, and S12's two cortex-bearing crops gave the four brain-wide factors as one block.
  - Read this way, stage 137's gate table predicts five or six pieces from its four crops. But the gate measured each
    leak against the crop's assumed factors only, not each factor's part given all the others.
  - Stage 54 (footprints) looked for one direction per factor from where the encoder reads. It found temporal and the
    lesion site, not the brain-wide factors. Here the targets are pieces, and the map is where the image depends on
    the code (each crop regressed on the whole code), which does not depend on where an encoder chooses to read.
  - For a complete code the region map depends only on what the code holds, not on how it was trained. So step B
    (existing codes) and C2 (the crop code) should agree, and crop training's own test is C1: whether each block is
    one crop's sub-combination.
- **Bank, crops, subjects.**
  - The main bank (`bank_causal_nofield_fixedpos`, 64³).
  - Stage 137's crops at revision 1 (`crop_gate.masks(revision=1)`): V, the right ventricle (964 voxels); L, a thin
    shell at the lesion site (91); T, the temporal balls outside .32 of the centre (3,808); C, the superior slab
    (12,996).
  - Each crop's scan voxels (T1 `t1_04`, FLAIR) are reduced to 64 principal components fitted on the 2,000 training
    subjects (`crop_gate.crop_features`).
  - Everything is read on the 1,000 test subjects: 5 folds, kernel ridge on stage 96's grid, as `crop_gate.py`.
- **Step A, the factor map** (PC; no codes, no training).
  - **Unique visibility** u(f, r): per view, the kernel R² from crop r's 64 components of f's unique part (f minus its
    cross-fitted kernel-ridge prediction from the other six true factors). The raw R² is kept beside it.
  - f **shows** in r if u ≥ .10 in both views (the gate's leak threshold). Its **signature** is the set of crops it
    shows in.
  - **Pieces:** the factors grouped by identical signature. A factor that shows in no crop is unseen.
  - **Lattice targets** (for scoring B and C only): a piece's targets are its factors' parts not explained by the
    factors of every piece whose signature strictly contains its own (cross-fitted kernel ridge on the true factors).
    A piece with no such piece has its factors as targets. This is what the crops' overlaps, peeled in that order,
    should give. Where the order runs against a causal arrow (on this bank possibly temporal → sulcal), a target is
    not the factor's own part; B and C are scored against the targets.
  - **Described:**
    - the same on a 4 × 4 × 4 grid of 16³-voxel boxes, those with at least 500 voxels in the population mask (mean
      training T1 above 5% of its maximum), as maps per factor;
    - which factors no box set separates (one signature over every box);
    - the raw R² beside u.
  - **Rule A (is crop training worth building):**
    - the four crops give at least 5 pieces: **crops separate sub-combinations**; step C is built, and submitted with
      the user's OK;
    - 3 or fewer: **they do not**; step C is not built;
    - 4: unresolved; step C is the user's call.
  - **Expectation** (confidence moderate): 5 pieces, brain | ventricle | burden | temporal | thickness + lr + sulcal.
    - Brain separates through L, where the lesion's position follows brain size (gate .53).
    - Ventricle, burden and temporal each alone.
    - L's thickness (.11–.12 in the gate) was measured against burden alone. Given all six it likely falls under .10,
      and thickness joins lr and sulcal. 6 pieces if it does not; 4 if brain's unique part shows in neither V nor L.
- **Step B, the code's region map** (PC; no training; labels only score).
  - **Codes** (bundles in `causal/`, both views):
    - M10, the method's 10-unit codes, seeds 66–75 (stage 97; all complete);
    - C8, the recipe at 8 units, seeds 6–15 (stage 76 B; s6 and s10–s13 hold linearly);
    - AE10, the 10-unit autoencoders, seeds 66–75 (stage 123; complete 0 of 10);
    - the floor: M10 seeds 66–68 untrained (`causal_bundle.py --untrained`, built on the PC);
    - after step C, the crop codes.
  - **The map.** Each code is reduced to its principal components above 1% of its variance and whitened. For each
    crop r, a reduced-rank regression from the T1 code to the FLAIR crop's 64 components, and from the FLAIR code to
    the T1 crop's, so only what the two views share can be predicted.
    - The rank is the smallest whose held-out R² (5 folds, variance-weighted over the 64 components) is within .005
      of the best rank's.
    - U_r, the crop's subspace, is that fit's row space in the code.
  - **Pieces, without labels.** For each of step A's pieces, in order of decreasing signature size:
    - the directions common to U_r of every crop in its signature (principal angles, cos ≥ .9);
    - minus their projection onto the pieces whose signatures strictly contain its own; directions keeping at least
      half their length stay;
    - the piece's code is the code projected onto them. A piece left with no direction is not recovered.
  - **Scores** (labels only here), per piece and view:
    - coverage: the kernel R² of the piece's targets from the piece's code, over the same from the whole code; at
      least .70;
    - purity: the kernel R² of the piece's code (variance-weighted) from its own factors and those of the pieces above
      it (signatures strictly containing its own), over the same from all seven; at least .80;
    - recovered: both, in both views.
    - *Implementation notes (7 Dec about 12:40, after step A and before any step B result):* coverage averages the
      R² over a piece's targets and purity over the piece's code directions (whitened, so the plain mean is the
      variance-weighted one). A piece whose targets the whole code reads below .10 counts as not recovered, since its
      coverage ratio is not defined. C8 had no bundles; they are built for this stage (`causal_bundle.py`, unchanged)
      from the runs stage 111's c8 column reads (`..._abl_codebatch_predict1_c8_20k_a100_s{6..15}`) into
      `causal/stage145/`.
  - **Rule B (does a trained whole-view code carry the pieces):** a piece is carried if recovered in at least 8 of the
    10 M10 codes.
    - every piece carried: **the whole-view code carries the pieces, found from the image without labels**;
    - half the pieces or fewer: **it does not**;
    - otherwise unresolved.
  - **Described:**
    - the same for C8, AE10 and the floor;
    - each crop's rank against its number of factors, and the U_r overlaps' dimensions against step A's;
    - **the regional deficit:** per crop and view, 1 minus a code's held-out R² over the best of the five 32-unit
      codes' (stage 99), and whether a failing code's largest deficit falls in the crop where its weakest own part
      shows most. This is the region map as a label-free pointer to what a code drops.
  - **Expectation** (confidence low): unresolved. Every piece but brain carried: brain's piece needs V's weak brain
    signal (.16) inside U_V. AE10 loses burden's piece; C8's failures show their largest deficit at L or V; the floor
    carries none.
- **Step C, crop training** (GPU; built only if rule A works; submission needs the user's OK).
  - **Trainer:** `causal/stage145/crop_warm.py`, built on stage 111's `warm_euc.py` with the recipe's flags (`--pool
    tail --t1key t1_04 --residual --jitter 2 --rotate 3 --patch-weight 0`, code batches every 500 steps with 31
    neighbours, the recipe's InfoNCE and optimizer), batches of 32, 20,000 steps. No prediction term (S13 and stage
    137 had none).
  - **Views:** each subject's T1 and FLAIR, jittered and rotated as the recipe, then each of the four crops cut out
    (voxels outside the crop set to zero, within the crop's bounding box). The recipe's backbone reads each crop.
  - **Code:** one TailCode per crop, pooling over the crop's own cells only (the `visible` path that `--half-views`
    uses), with its own per-view statistics and gauges and one head shared by the two views. One 8-unit block per
    crop, 32 units per view. 8 is wide for every crop (step A's largest crop set is about 5), as the method trains
    wide.
  - **Loss:** per crop, the recipe's InfoNCE between the T1 crop's block and the FLAIR crop's block; the mean over the
    four crops. No positives across crops: the overlaps are read after training, by step B's map.
  - **Batches:** code batches on the 32-unit code of both views.
  - **Seeds** 81–85 in one A100 job; tests and a 200-step smoke run on the PC first.
  - **Export:** the four blocks per view on the test subjects, in `causal_bundle.py`'s format with the block
    boundaries.
  - **Rule C1 (does each crop's block hold its sub-combination):** per block and view:
    - coverage: each factor with u ≥ .30 in that crop (step A) is read from the block (kernel R² of its unique part)
      at least .70 of the crop's own u;
    - purity: the factors that show in the crop explain at least .80 of the block (kernel R², variance-weighted, over
      the same from all seven);
    - a run passes when all four blocks pass in both views;
    - at least 4 of 5 runs: **crop training gives each crop's sub-combination as a block**; 2 or fewer: **it does
      not**; 3: unresolved.
  - **Rule C2 (the pieces):** step B's map and pieces on the crop code (all 32 units); a piece is carried if recovered
    in at least 4 of 5 runs, with rule B's verdicts. Compared piece by piece with M10 (described).
  - **Described:** each block's TwoNN width against its factor count; overlaps between blocks (canonical correlations
    across views) against step A; the crop code's completeness (stage 96's kernel hold, both views); style read from
    each block; training curves.
  - **Expectation** (confidence low): C1 works (4–5 of 5), as S12's local blocks were clean (.95–.96). C2 the same as
    B's M10.
  - *Implementation notes (7 Dec about 13:05, before any step C run and before any step B result was read; the PC's
    200-step smoke run tested the code and is not read):*
    - **Code.** `crop_warm.py` imports the recipe's `warm.py` (sha256 69506dc9…, the cluster's tracked copy) and
      changes nothing in it. On the PC it loads `warm_1bf7c96.py`, the same file taken from commit 1bf7c96. Stage
      111's `warm_euc.py` is that file plus `--euclidean`, which is not used here. Every tracked `.py` under
      `models/`, `training/`, `data/` and `utils/` is the same at the cluster's 3b83c41 and on the PC; `submit.sh`
      checks this on both machines before copying anything.
    - **Cut before the jitter.** Each crop is cut in the bank's space and its mask rides along through the jitter (the
      order `--half-views` uses). One transform per subject and view is shared by its four crops. The rule's wording
      (jitter, then cut) would show the two views different tissue in L, a shell thinner than the jitter.
    - **Boxes.** The backbone reads each crop's bounding box, padded by 8 voxels and rounded to the stride. The largest
      jitter moves a crop about 5.6 voxels per axis, and a test checks all 64 extreme transforms. The boxes are
      V 28×40×40, L 28×24×24, T 56×36×36 and C 64×64×32, about one 64³ volume per view together. A step then costs
      about the recipe's: 0.7–0.8 s on the PC's 3090 under load, and 3.8 GB of GPU memory per run.
    - **Cells.** Each pool reads the cells holding any of its crop's voxels: V 44, L 8, T 132, C 384. Its tails read
      the cells among those that are also interior: 44, 8, 67, 48. `--half-views`' rule (cells at least half inside)
      would leave L no cell.
    - **Head.** Each crop's head is the recipe's TailCode head with 8 + 4 outputs, as `--content-units 8` builds it.
      Its block is the first 8 outputs.
    - **Names.** The runs are `ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100_s81`–`s85`, in
      job `burden-s145-crops` (`submit.sh`, `job.sh`, `wait.sh`, `score.sh`). Each run's untrained twin (`crop_warm.py
      export --untrained`, statistics calibrated as `causal_bundle.py` does) is C's floor, described only.
    - **Purity, in B and C,** is defined only where the seven factors read the code at .10 or more, the floor coverage
      already has. A piece or block under it is not recovered (B) or fails (C1). `region_map.py rules` applies this
      to every JSON it reads.
    - **What C1's .30 line asks, given step A** (a consequence, not a change):
      - V's block has no coverage requirement: ventricle's u is .299 and .291, under .30. V passes or fails on purity
        alone.
      - L needs brain in T1 only (.314 against .298), and T needs thickness in FLAIR only (.291 against .336).
- **Not in this stage:** ADNI. If B works on the bank, the same map runs on ADNI as a cluster CPU job (grid or atlas
  regions, pieces named afterwards by FreeSurfer), with its own rules.
- **Run:** step A on the PC at `nice -n 10` with threads capped at 2 (minutes for the crops, about an hour with the
  grid). Step B after it: the floors on the PC's GPU, then the maps (about an hour). Step C's trainer, tests and smoke
  run on the PC, then one A100 job with the user's OK.
- **Step A read 7 Dec about 11:16** (`causal/stage145/factor_map.py`; `factor_map.txt`, `factor_map.json`,
  `targets.npz`, `grid.json`, `grid.png`). **Rule A works: the four crops separate 5 pieces, as expected.**
  - Unique R² (T1/FLAIR; a factor shows at .10 or more in both views):
    - V: brain .10/.11, ventricle .30/.29;
    - L: brain .31/.30, ventricle .16/.16, burden .50/.52;
    - T: brain .43/.37, thickness .29/.34, temporal .72/.68, lr .92/.92, sulcal .56/.74;
    - C: brain .42/.37, thickness .18/.17, lr .95/.94, sulcal .36/.53.
    - lr reads .05–.07 in V and L, under the line. Every other cell is .03 or less.
  - Signatures: brain V L T C; ventricle V L; burden L; thickness, lr and sulcal T C; temporal T.
  - Pieces, widest first, each given the factors above it:
    - brain;
    - ventricle (given brain);
    - thickness + lr + sulcal (given brain);
    - burden (given brain, ventricle);
    - temporal (given brain, thickness, lr, sulcal).
  - L's thickness, .11–.12 in stage 137's gate, is .00 given all six, so thickness joins lr and sulcal as expected.
  - Brain's piece is fragile: V's .10/.11 is at the line. L carries brain well (.31/.30), but brain's piece needs a
    direction common to all four crops.
  - Raw R² is high everywhere for the brain-wide factors (brain .66–.96). Unique R² is what separates them.
  - **The grid (described).** The brain fills only the central 8 of the 64 boxes (population mask 21,063 voxels, from
    13 to 50 voxels on each axis), so the grid is the brain's octants:
    - every octant shows brain, ventricle, lr and sulcal, so no box set separates them;
    - burden shows in one octant (112, .61), temporal in 4, thickness in none (best .07).
    - At this size, boxes do not split the brain-wide factors; the hand-drawn crops do.
- **Step C submitted 7 Dec 13:03** as `burden-s145-crops` (one A100, seeds 81–85), after the user said "Yes, submit".
  All five runs started with the PC's boxes and cells. `wait.sh` copies them back and starts `score.sh`.
- **Step B read 7 Dec about 13:10, as written** (`region_map.py`; `region_map_codes.json`; M10, AE10 and the three
  floors). **Rule B: 0 of 5 pieces carried, "it does not". But the verdict comes from the rule's first step, not from
  the region map.**
  - Recovered, of 10 M10 codes:
    - brain 1, ventricle 0, thickness + lr + sulcal 1, burden 0, temporal 0.
    - AE10 recovers thickness + lr + sulcal in 2 codes and nothing else. The floors recover nothing.
  - M10 medians (code and view):
    - thickness + lr + sulcal is found with 3 directions, coverage .58, purity .95;
    - burden is found with 1 direction, coverage .55, purity .73;
    - brain, ventricle and temporal get no direction (median 0).
  - Ranks against the factors that show in each crop: M10 V 2 (2), L 2 (3), T 4 (5), C 4 (4). Overlaps: V–L 1 (2),
    T–C 4 (4), and 1 (1) for every pair that shares only brain. AE10 has the same ranks. The floors have V 1, L 1,
    T 2, C 2.
  - **Diagnosis: the 1% cut removes content the codes hold.**
    - The rule keeps only components above 1% of a code's variance.
    - M10 codes put 80–94% of their variance into two directions (brain and lr). The cut then keeps only 3–8 of their
      10 components.
    - From what is kept, the weakest own part falls under .40 in 16 of the 20 code-views, though every M10 code is
      complete when read whole.
    - s67 T1 keeps 3 components. Its ventricle, burden and temporal own parts read .86, .67 and .91 from the whole
      code (kernel, standardized units), but .06, .11 and .17 after the cut.
    - The 1% was meant to drop numerically empty directions, as in the toy test, not real ones.
  - The expectation (unresolved, every piece but brain carried) was wrong in the verdict. The cause is the cut, so the
    expectation is not tested.
  - C8 and C32's map are being scored as written. A revision (every component above numerical zero kept, all else
    unchanged; it would apply to C2 too) is the user's call.
- **Revision 1 of step B (7 Dec about 13:15, written after the as-written result above and before running it; the user
  said "Yes, rescore"):**
  - Each code is whitened on every component above numerical zero (an eigenvalue of at least 1e-9 of the total), in
    place of the 1% cut. Everything else is as written: ranks, principal angles, peeling, coverage, purity and
    rule B's counts.
  - It applies to rule B, to rule C2 (step B's map on the crop codes) and to C's described block overlaps.
  - `region_map.py score --revision 1` writes `region_map_r1_*.json`. The as-written files and verdict stay in the
    record, and C2 is scored both ways.
  - What it can and cannot fix: the cut alone is repaired. The rank rule is unchanged. It weighs each crop's 64
    components by their variance, so a factor with little image variance in a crop can still miss that crop's
    subspace.
- **Step B's C8 and C32, as written (read 7 Dec about 13:20, after revision 1 was written; described only;
  `region_map_c8.json`, `region_map_c32.json`, `region_map.txt`):**
  - C8 recovers thickness + lr + sulcal in 1 of 10 codes and nothing else; ranks V 2, L 2, T 3, C 3. C32 (map only)
    has M10's ranks.
  - The regional deficit: L's is the largest in 9 of 10 M10 codes (all complete) and in every C8 and AE10 code, so
    where the largest deficit falls does not by itself mark a failing code. Its size leans the expected way, with wide
    overlap: L's median is .36 in M10 (.19–.60), .44 in C8's five linear holders, .53 in its five failures
    (.25–.69), .51 in AE10 and .89 in the floor.
  - All of it reads the cut code: the reference C32 codes keep 13–14 of their 32 components, and M10 s75's sulcal
    own part reads −.01. The pointer counts (largest deficit where the weakest own part shows: C8 4 of 5 failing
    codes, AE10 10 of 10) are read again under revision 1.
  - Correction to the 12:40 note: C8 bundles were already in `causal/` (built 26 Nov). The ones built in
    `causal/stage145/` are byte-identical, from the same source runs; step B read those.
- **Step B read 7 Dec about 14:00, revision 1.** Inputs and outputs:
  - `step_b_r1.sh` ran 13:17–13:48 on the same 38 bundles the as-written score read, taken from its JSONs;
  - results in `region_map_r1_codes.json`, `region_map_r1_c8.json`, `region_map_r1_c32.json` and `region_map_r1.txt`;
  - `r1_check.py` / `r1_check.txt` locate where the pieces are lost. It also runs a ceiling and a linearity check.
    All of it was written after the result and is described only.
  - `score.sh` now scores C2 both ways and waits for `step_b_r1.sh`.
  - **Rule B: 0 of 5 pieces carried, "it does not". But the map fails its own ceiling, so the verdict says nothing
    about the codes.**
  - Every code keeps all its components: M10, AE10 and the floors 10, C8 8, C32 32. The whole code reads every
    piece's targets (M10 medians: brain .98, ventricle .83, thickness + lr + sulcal .87, burden .65, temporal .86).
  - No code of any family recovers any piece. As written, M10 recovered brain 1 and thickness + lr + sulcal 1, and
    AE10 recovered 2.
  - Where M10's pieces are lost (20 code-views):
    - Brain and ventricle get no direction anywhere. V and L never share one at cos ≥ .9 (first principal cosine
      .70–.82, median .76), and both pieces' intersections start there.
    - Thickness + lr + sulcal gets 3–4 directions. Purity is .90–1.01 (all 20 pass); coverage is .37–.62 (none pass).
    - Burden gets L's 2 directions: coverage .40–.82 (5 of 20 pass), purity .74–.91 (12 of 20 pass).
    - Temporal gets nothing in 19 of 20. All of T's directions lie in C's subspace, so peeling leaves no length.
    - Ranks stay a factor short of step A: L 2 of 3, T 3–4 of 5. The next rank adds a median .0008 (L) and .0002 (T)
      of held-out R², far under the .005 tolerance.
  - **The ceiling: the seven true factors as the code.** It is linear by construction; same map, revision 1.
    - It recovers 0 of 5. Brain, ventricle and temporal get no direction, and V–L's first cosine is .72 (FLAIR crops)
      and .87 (T1 crops).
    - Thickness + lr + sulcal gets 3 directions, with coverage .45/.40. Burden passes in one view only (coverage
      .84/.62, purity .92/.81).
    - Ranks are V 2, L 2, T 3, C 3–4, lower than M10's.
    - So the map cannot find step A's pieces even from the factors themselves.
    - Two crops showing two common factors must share a direction when each crop's subspace is spanned by the
      factors showing in it. The cosines say they are not. Each crop's image depends on its factors non-linearly
      (step A's "shows" is a kernel measure), and the map's fit is linear and weighted by image variance. That fit
      spreads a crop's subspace beyond its factors and keeps fewer directions than it has factors.
  - **The codes are close to linear,** so their non-linearity is not the cause. Per factor, linear and kernel R² from
    the whole M10 code (medians over 20 code-views): brain .94/.98, ventricle .90/.95, burden .85/.90,
    thickness .91/.97, temporal .90/.95, lr .88/.94, sulcal .79/.87.
  - **A gap in the rules.** Step B had a floor but no ceiling. Any successor map has to recover the pieces from the
    true factors before it is read on codes. The expectation (every piece but brain carried) is untested: this map
    cannot test it.
  - Described:
    - The 10-unit codes' ranks barely move (M10 V 2, L 2, T 4, C 4).
    - The wider codes' ranks exceed step A's counts: C32 T 6 of 5 and C 8 of 4; AE10 T 5 and C 5. Rank counts linear
      directions, not factors.
    - C8: no piece recovered. Burden's piece comes closest (median 2 directions, coverage .67, purity .86).
    - The regional deficit:
      - L's is still the largest in 9 of 10 M10 codes and every C8 and AE10 code.
      - Burden is every code's weakest own part: M10 .61–.67, C8 linear holders .63–.69, C8 failures .37–.62, AE10
        −.02 to −.01.
      - So the pointer counts (C8 5 of 5, AE10 10 of 10) say burden and L are the hardest for every code. They do
        not show the deficit singling out failures.
      - L's deficit: M10 median .27 (−.07 to .45), AE10 .54 (.29–.59), C8 linear holders .40, C8 failures .38, the
        floor .92. Only AE10's missing burden shows as a larger deficit, and the ranges overlap.
  - **For step C** (written before its results):
    - C2 applies this map to the crop codes. Since the map fails its ceiling, C2 cannot show what crop training
      gives; it is still scored as written.
    - C1 (kernel readouts per block) is the stage's test of crop training.
- **Step C read 7 Dec about 17:45, rule C1** (all five runs finished 17:05 and were copied back; `score.sh` started
  17:05; `crop_rules.json`, `crop_rules.txt`). **Rule C1: 0 of 5 runs pass, "it does not".**
  - Large crops learn, small ones barely do:
    - T and C losses fall from about 7.5 to 2.6–3.5, and their blocks read the factors' mean R² at .44–.61;
    - V and L losses fall only from about 7.8 to 6.3–6.8, and their blocks read .07–.22.
  - Per block, the factor's unique R² read from the block against step A's u in that crop (a factor needs .70 of u):
    - **passing everywhere:** T's temporal (.68–.75 of .68–.72) and lr (.71–.79 of .92, ratio about .8); C's lr
      (.94–.95);
    - **burden in L at the line:** .34–.43 of .50/.52, failing in T1 in 3 runs;
    - **failing in most runs:**
      - sulcal in T (.17–.36 of .56/.74) and in C (−.05 to .39 of .36/.53);
      - thickness in T's FLAIR block (.06–.27 of .34);
      - brain in L (.11–.22 of .31), and in T and C in some runs.
    - Purity mostly passes; L's falls under .80 in 3 code-views.
    - V has no coverage requirement and passes on purity, but its block reads little (ventricle about .44/.20 in
      s81's log).
  - Described:
    - The whole 32-unit crop code fails the kernel completeness hold in all 5 (last own direction +.20 to +.36),
      unlike M10 (complete in all 10).
    - Block TwoNN widths: V 3.5–4.4, L 3.9–4.5, T 4.2–4.9, C 2.7–3.5 (step A: 2, 3, 5, 4). The floors' are 7–8.
    - Cross-view canonical overlaps ≥ .9: T–T 4 and C–C 4–5 of 5 and 4, L–L 0–1 of 3, V–V 0 of 2, T–C 1 of 4.
    - Style leaks into the T1 blocks (gain R² .03–.55); none of the other view's style.
    - The floors fail everywhere.
  - Expectation check: C1 had no stated expectation beyond the step's. Crop training with this recipe does not give
    complete per-crop blocks. The small crops (L has 8 visible cells, V 44) give the contrastive loss too little to
    learn from, and the large ones keep their strongest factors.
- **C2 read 7 Dec about 18:05** (`region_map_crops.json`, `region_map_with_crops.txt`; revision 1:
  `region_map_r1_crops.json`, `region_map_r1_with_crops.txt`). **Rule C2: 0 of 5 pieces carried, both as written
  and under revision 1, "it does not".**
  - Of the 5 crop codes: as written, thickness + lr + sulcal is recovered in 3; under revision 1, burden in 3.
    Nothing else in either. The crop floors recover none.
  - As written before the result, the map fails its ceiling, so C2 says nothing about crop training. Stage 149's
    C3 reads the same codes with a map that passes its ceiling: 2 of 4 carried, "it does not" (section 6, stage
    149).

