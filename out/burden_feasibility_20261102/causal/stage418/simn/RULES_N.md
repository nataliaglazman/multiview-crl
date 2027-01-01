# Stage 418, attempt N: local detail beside the paper's own simulated codes

Written on 29 Dec 2026 (last change 03:50 GMT), after the project's coordinator asked for it (relays of 01:23 and 01:31 GMT) and before any number of it was made. One counted attempt. Processor only, on the lab PC, no training.
Known when this was written: local detail helped on ADNI's readings and lesion load, not on bias beside the usual codes (attempt J); in attempt F three-level patterns read the dimmed spot of stage 414's brains in 3 of 3 sets, and local detail alone was not better there (set 1). Nothing is known about local detail on these simulated brains.

**People and scans.** The paper's simulated brains: 2,000 training people, 1,000 new ones, 64 voxels a side, one T1 and one FLAIR.
- Sulcal width at 40% of its strength: the saved scans (`s295a40`).
- The dimmed spot (strength .275, no links to other factors): the scans were deleted on 23 December. They are built again with stage 283's own builder. The true values must equal the saved ones exactly, or nothing is read. The copy is deleted when this is read.
- Described: sulcal width at 5% (built again the same way), and stage 302's spot, which brain size causes (saved scans).

**Codes, all saved, none trained here.**
- Sulcal width: the paper's main encoder, 10 runs of 10 units and 10 of 8 units. It misses sulcal width in all of them. Complete reference: the main encoder's codes at full strength (15 runs of 10 units, 10 of 8). A simpler network without the prediction term holds sulcal width at 40% in 5 of 5 runs; its 5 codes are shown as a second reference.
- Spot: the main encoder, 10 runs of 9 units and 10 of 11. Complete reference: its 10 + 10 codes at the spot's full strength.
- Described: the main encoder's 10 + 10 codes at 5%; the simpler network's 15 codes of stage 302's spot.

**Local detail** as in attempt J, `local418.seven`: seven maps (gradient and blob strength at .7, 1.4 and 2.8 voxels, and the scan itself), averaged over 2.5 voxels, every second voxel, each at equal spread over the 2,000 training people, cut at 5; then the 128 loudest patterns per scan type, learned on the training people. **Control:** the 128 loudest patterns of the scans as they are. 32 and 512 are described, on the first five runs of each width.

**How they are joined.** Each added number is put at equal spread over the training people, as on ADNI. In the causal test the code and the added block get the same total spread; the code alone is as in the paper. Everything is from one scan at a time.

**The reader.** Stage 326's: 1,000 new people, five folds, kernels of the whole and of each block, settings chosen per factor inside the folds. Own part: a factor's own noise in the simulation's graph. The same reader for every arm.

**Ruled, for sulcal width and for the spot, each from T1 and from FLAIR, averaged over the 20 codes.**
1. **Reading.** Code + 128 local detail reads the missed factor's own part with R² of .40 or more in both scans, and the code alone does not. HELD if so. The count of single codes at .40 or more is given too.
2. **Bias.** The paper's causal test: 100 studies of the 1,000 people, treatment and outcome driven by all factors with random signs (stage 303's functions). **Ruled with one estimator for every row** (the coordinator's note of 02:48 GMT): the paper's doubly robust estimator, features and folds, but both penalties chosen by cross-validation inside each training fold, from 1 to 10,000 in seven steps, in place of the paper's fixed 1. Reason, seen in noise tests on made-up blocks before any real number was read: with 128 more columns and penalties of 1 the estimates scatter so much that the averages say little. The gap is the bias left by the code alone minus the bias left by the complete reference. HALVED if code + 128 local detail takes away at least half of it in both scans, with the interval of the fall above 0. Intervals: 10,000 draws of codes and of studies. Beside it, described: the paper's own estimator, the bias that Section 4.4's formula predicts from the readings, and the code with the true factor added.
3. **Causal graph, sulcal width only** (the spot has no links). The paper's graph test (`eval/causal/tabular_benchmark.py`, readings on one half of the people, graph on the other, 10 studies, threshold .05, F1 of the links between the scan's factors and the other variables). BETTER if F1 rises by .05 or more over the code alone in both scans with the interval above 0. For joined codes the paper's one-kernel reader is replaced by the reader above, in every arm, also the code alone; the paper's own reader is shown beside it.
- **No harm:** none of the other factors' own parts falls by more than .02, averaged over codes, in either scan. A factor's fall is named if there is one.
- **THE FIX WORKS IN THE PAPER'S SIMULATION** needs 1, 2 and no harm for both factors. Otherwise the parts are given one by one.
- The control gets the same lines. If 128 plain patterns pass a line too, the pass is not credited to the detail.

**Described:** local detail alone; 32 and 512; stage 302's spot (reading and graph); sulcal width at 5% (reading and graph). Bias is worked out for the two ruled factors only.

**Checks. A failed one stops the reading of what it concerns.**
- The rebuilt true values equal the saved ones; all codes describe the same 1,000 people in the same order; all numbers finite.
- **First check, on the codes alone, before any new row is read:** with the chosen penalties, the incomplete and the complete codes are within .02 of the paper's T1 / FLAIR .132 / .132 and .068 / .066 for 10 units (sulcal width at 5% and at full strength), .150 / .146 and .100 / .099 for the spot with 9 units. If not, question 2 is only described.
- The graph test repeats the paper's .83 / .86 (incomplete) and .94 / .94 (complete) within .02. If it does not, question 3 is described.
  **Done before these rules were frozen, on the saved codes alone:** the complete codes give .937 / .942 (25 runs), as in the paper. The incomplete ones give .807 / .842 at 40% strength (20 runs) and .792 / .805 over all 80 runs at 40% or less, .02 to .06 below the paper's. I could not find which codes the paper's .83 / .86 are. **So question 3 is described,** as asked; the words BETTER and NOT BETTER are still printed.
- With the new people shuffled against their scans, code + local detail reads every own part below .05.

**What cannot be concluded.** The simulated spot and folds are simple shapes at fixed places; local detail measures how much edge and blob is nearby, which suits them. A pass here says that the missed factors can be put back without training, not that ADNI's can: there the same numbers did not lower the bias enough. Local detail was chosen on ADNI, not here, so this is a fair test of it, but only of this recipe.
