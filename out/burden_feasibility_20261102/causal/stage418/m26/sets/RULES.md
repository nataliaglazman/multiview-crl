# Attempt 26: which numbers show the spot after a random move?

Written 29 Dec 2026, about 07:33 GMT (../../frozen_at.txt has the time), before anything was computed. Asked for by the project's coordinator (relay of 07:27 GMT). Processor only, no network, no labels in the choice of numbers. **Described only, no verdict; no training follows from it without a new rule.**

Every set is chosen and scaled by AMENDMENT_26b's recipe on the 2,000 training scans as drawn (8 random moves each, up to 2 voxels and 3 degrees, build26b.py's streams): average and spread over all moved scans, each map's spread floored and the values cut at 5 as before; from each person's average over the moves the 1,024 loudest patterns; of these the ones with the largest share of variance between people; centred, spread 1.
- a. 256 local detail (known: spot .02 from T1, .37 from FLAIR; must come out within .03, otherwise stop) b. 256 three-level patterns (levels418.py: voxels at equal spread, cut at 5, then fine = minus smoothed by 1 voxel, middle = 1 minus 2.5 voxels, coarse = 2.5) c. a and b together d. 512 local detail e. 512 three-level
- For each: own part of the spot and of the seven other factors in the 1,000 new people from ONE moved scan (move 99, as before), T1 and FLAIR, stage 413's reader; the worst of the seven; median share of variance between people.
- For a, b, c also from the average of the numbers over 8 moves of the same scan (moves 99 to 106).
- If one of b to e shows the spot at .30 or more from T1, the coordinator is told before anything is trained.
