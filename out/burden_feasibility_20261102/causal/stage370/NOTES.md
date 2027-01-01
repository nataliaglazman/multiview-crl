# Stage 370: does matching place by place make a region code keep the faint spot? (simulated scans)

Project-thread session on the PC. The user, 27 Dec 2026 09:47 GMT, chose "Simulated runs only" ("I spend 2 GPU hours, then come back to you with the result before any ADNI training"). Five runs; no ADNI training.

Rules frozen 2026-12-27 10:12:55 GMT, sha256 of `rules370.md` 8dfa9cdecacb356f9ba2fe855225aa1da9b8b9734da3e249dbe0f9b4157cdd7a.

<!-- RULES START -->
## Rules (27 Dec 2026, before any of the five runs; only tests and a 600-step trial of the code had run)

### Question

Stage 302's region code misses a faint spot when its training batches are look-alike people. Does it keep the spot if a second loss also matches the two scans place by place?

### Baseline, already trained (nothing of it is trained again)

Stage 302's arm Rn, seeds 6 to 10 of its 6 to 15. Simulated scans of 64 x 64 x 64 voxels, everything outside a 17-voxel cube around the spot set to zero; 2,000 training people. One network per scan type (T1, FLAIR): four convolutions (kernel 4,
stride 2; 16, 32, 64, 64 channels, GELU), flatten, one linear map to **8 numbers** (not 32 as in the ADNI networks). Whole-region InfoNCE at temperature .1, each number standardized over the batch, both directions summed. Batches of 32
look-alikes (an anchor's 31 nearest in the code, neighbours found again every 500 steps). Each scan has its own random shift (up to 2 voxels) and turn (up to 3 degrees per axis). AdamW, learning rate 1e-4, gradient clipped at 2, 20,000 steps.
It trained (loss below half its start, brain size held in 10 of 10) and **kept the spot in 0 of 10** (reads -.03 to .01).

**Kept, stage 302's definition:** the spot's own part (its own noise, the 64% of its variance that brain size does not explain) reads at .40 or more in both T1 and FLAIR from the code, by stage 96's kernel readout on the 1,000 test people.

### New arm: the same command and seeds plus one term

- **Where:** the third convolution's map, 8 x 8 x 8 places of 64 channels, before the last convolution. **A place is 8 voxels wide** and its network window 22 voxels. The spot's radius is about 1.9 voxels, so it is much smaller than a place.
- **Moves undone:** each map is resampled with the inverse of its scan's own shift and turn. This moves the map; it does not make the convolutions blind to moves smaller than a place.
- **Heads:** one per scan type (64 to 64, GELU, 64 to 32, the same at each place), dropped after training.
- **Loss:** the whole-region term's own form at each place (positive: the same place in the same person's other scan; negatives: the same place in the other 31; temperature .1; both directions), averaged over places. **Weight 1.** Guessing is 2 ln 32 = 6.93.
- **Places used:** at least half of the place is not background in the unmoved scan, and at least half of it is still inside the moved one, in both scans of everyone in the batch. Because the scans are cut to the cube, that leaves **6 to 8 of
  512 places**, and always the three that hold the spot.
- The gradient clip now covers both terms together, so the whole-region term's share of each step can be smaller than in the baseline. That comes with adding a term.

### Rule

**"Go on" if the spot is kept in at least 3 of the 5 codes at step 20,000. Otherwise "stop".** No other step, setting or run is read for it. Not read at all if a run does not finish, the test people or the untrained starts differ from stage 302's,
or the plain codes no longer read as stored.

By chance: codes that keep the spot in 10% of runs give "go on" in 1%; 30%, 16%; 50%, half the time; 70%, 84%. So "stop" does not exclude a help that works in half the runs.

### Beside it, no part of the rule

- The spot's read per run beside the plain run of the same seed and the untrained copy; and with the true brain size beside the code (does a miss come from the spot or from brain?).
- The same for the last map (4 x 4 x 4 x 64) and the map the term reads, with the same readout (bandwidths scaled to the number of columns) and a linear one. **Known before these rules** (seed 6, T1, from testing the reader): the maps show the spot
  already untrained (.67 linear), and less in the plain trained network (.50). So a map read says nothing without its untrained copy.
- The other seven own parts, and both losses over training.

### Second route

Stage 302's second reader (`audit302.py`: own folds, own settings) counts the kept codes again.

### Limits, named beforehand

One spot, one strength, one weight, simulated scans, five seeds. The region is centred on the spot, and few places are left, so the term is aimed at the spot more than it would be on a brain. "Go on" says the term can help here, not that it helps on ADNI.

### Expectation (low confidence)

"Stop", about 2 in 3. The term may keep the spot in the maps, but nothing pushes it through the last linear step into the 8 numbers.
<!-- RULES END -->

## Checks before training

- `test370.py` (output `tests.txt`): the inverse move puts a marker back within .02 voxels for the training's moves (1.9 off without it, 3.8 the wrong way round) and within .2 for shifts to 10 voxels and turns to 25 degrees; the loss equals the trainer's own InfoNCE at each place;
  no information gives 6.93; true pairs fall to 6.29 in 150 steps, shuffled pairs stay at 6.98; the patch term's gradient reaches the first convolution of both networks and not the last; mostly empty places are dropped.
- `exact370.sh`: with weight 0 the weights after 200 steps are byte for byte those of stage 302's trainer, and the losses are the stored seed 6 run's (9.45, 7.72, 7.28, 7.17).
- `bank370.py`: stage 302's cut scans had been deleted; written again here, all six files have its checksums.
- The scorer reads an 8-number code as stage 302 stored it (1e-12).
- Changed in testing, before the rules: two bounds in `test370.py` that expected too much (8 places in every batch; a loss under 6 after 150 steps).

## Result (27 Dec 2026, 12:07 GMT; `run/read.txt`, `run/scores.json`)

**Stop. With patch matching the spot is kept in 0 of 5 codes, as in the paired plain runs (0 of 5). The second reader also counts 0 and 0.** Every check passed: five runs of 20,000 steps, arguments equal to the plain runs' but for the term, the cut scans' folder
and the run's name; the same test people and untrained starts; the plain codes read exactly as stored.

| the spot's own part, lower of T1 and FLAIR; seeds 6 7 8 9 10 | plain | with patch matching | untrained |
|---|---|---|---|
| **code (the rule)** | .01 .01 -.01 .01 -.02 | **-.03 -.03 -.03 -.03 -.01** | .03 -.02 -.02 .01 -.05 |
| code with the true brain size beside it | .07 .28 .12 .15 .18 | -.02 -.02 .01 .01 .02 | .03 -.01 -.02 .02 -.05 |
| last map, linear (curved, median) | .50 .66 .56 .60 .62 (.52) | .58 .59 .60 .55 .60 (.39) | .69 .69 .73 .73 .73 (.71) |
| the map the term reads, linear (curved, median) | .62 .70 .64 .63 .68 (.56) | .66 .65 .69 .64 .67 (.48) | .66 .67 .70 .67 .73 (.64) |

- **The term was learned, but not through the spot.** Its loss fell from about 8.1 at step 50 to 4.8 to 5.3 (guessing 6.93), yet the map it reads holds the spot no better than untrained (.66 against .67, medians).
- **The spot is lost in the last step in both arms:** the maps read it at about .6, the codes at 0.
- **Nothing else changed** (code, medians, plain then patch): brain .98 .98, ventricle .91 .91, lr .92 .92, sulcal .49 .50, thickness .37 .39, temporal .13 .13, burden -.04 -.03 (not in the cube). Whole-region loss at the end 3.0 to 4.0, then 3.2 to 3.7.
- **Not excluded:** help in up to about half the runs (0 of 5 leaves a true rate of up to .45, one side 95%), other weights or finer places, longer training (both losses were still falling), a stronger spot.

**After freezing:** one line of `score370.py` (saving the scores; the first reading stopped there, the second is whole). Rules, trainer and term unchanged.

**Used:** the GPU 81 minutes for the five runs, side by side, and about 10 minutes for tests. The rebuilt scans (`bank_causal_nofield_fixedpos_s370_cube`, 3.4 GB) were removed afterwards; `python causal/stage370/bank370.py` from the repo root writes them again in under a minute.
