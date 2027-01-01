# Attempt 31: say the scan's own detail AS IT IS, before the training's random move

Rules by the project's coordinator (relay of 08:15 GMT, 29 Dec 2026), written before any training and before attempt 26's corrected pair was read; amended by the coordinator (relay of 08:18 GMT) before any training, at my suggestion. Amendments are marked **[A]**. Frozen before training (frozen_at.txt has the time).

**What changes.** In L2 and M-own each code must say its own scan's local detail AFTER the training's random move, so the code is paid for holding the move. Now the network still sees the moved scan, but must say the detail of the same scan AS IT IS, before the move. Everything else stays: one straight line from the standardised code, 256 loudest local-detail patterns, weight 4, 512 numbers, same match, batches, people, seeds, learning rate.

**Why.** Simulated brains: as it is, T1's 256 patterns show the spot's own part at .540 (FLAIR .752), after one move only at .02 (.37). ADNI: L2 reads .320 as they are, .235 on moved scans (usual .257). Made-up brains: as good on scans as they are and much better on moved ones in one of two sets, in a sixth to a third of the steps. Risk: each person now has one fixed target, so it is learned by heart after a while.

**Which step counts. [A]** Step 20,000 for both parts, as for every other network; the full 20,000 steps are trained. The step with the lowest second-task error is read too, as description only. (First version: the lowest-error step counted, with an early end. Changed because in attempt 24 this error was lowest at the first look while the readings kept growing.) Saved every 1,250 steps. The error is measured **[A]** as in training, in batches of 32 (simulated: random people; ADNI: look-alikes), on people outside training who are not scored: simulated, the **[A]** 400 that exist (not 500); ADNI, the 159 without brain measures (431 minus 272, checked before training). At step 20,000 it is worked out just before the last update.

**31a. Simulated brains** (under Natalia's yes for attempt 26, 06:16 GMT: network 5 of at most 7). As drawn, seed 6, M-own's recipe with the change above. Targets: average and spread over the training scans as they are, the 256 loudest patterns, spread 1 (targets26.npz). HOLDS = own part of the spot at step 20,000 at least .40 from BOTH scans in 3 of 3 seeds, and no other factor down by more than .05 against the network without the task (mean of both scans). Stops after seed 6 if either scan is below .40. If both reach .40, seeds 7 and 8 go to this version, unless another version of attempt 26 reads more than .03 better in its weaker scan; the coordinator is asked before those seeds (28 hours). Prediction: T1 .30 or more.

**31b. ADNI, 2 mm** (under Natalia's 30 GPU hours). L2's recipe with the change above, seed 42 first. Targets: the 256 loudest patterns of the 1,121 training scans as they are, spread 1. BETTER VERSION needs all three (272 new people, 253 measures, both scans, usual reader fitted on scans as they are), at step 20,000:
1. on scans moved by 3 mm and 3 degrees R2 at least .015 above L2's same seed, interval above 0;
2. on scans as they are no more than .010 below L2's same seed, lower end of the interval above -.020, neither bias more than .010 higher;
3. the head move read from the code at least .05 lower than from L2.

Described: moved scans against the usual network and against attempt 24, brightness change read, faintest third of the own parts, lesion load, the drawn spots, the lowest-error step, the error at every save, GPU hours. If all three hold: seeds 1 and 2, verdict 3 of 3. If one fails: stop. Predictions: 1 and 3 hold, 2 is open.

It counts as attempt 31 whatever comes out. Nothing may pass 28 hours in the tally without asking the coordinator. Seeds 7 and 8 of attempt 26's versions wait until 31a, seed 6, is read. If one of the corrected pair already reads .40 or more from both scans, the coordinator is told before 31a starts.
