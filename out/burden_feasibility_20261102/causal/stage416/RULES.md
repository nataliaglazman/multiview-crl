# Stage 416: longer training and i-Mix for four parcels (a pilot). Rules, written before any code or run.

Asked by Natalia on 28 Dec 2026 (19:10 GMT "can we try training the parcels for longer? is there any risk to that/gain?"; 19:12 GMT, on memorising, "how can we prevent this?"). Approved 19:15 GMT on a card: "Pilot: 4 parcels, plain and i-Mix. Seed 42, to 50,000 steps: plain continues from step 20,000 (5 GPU hours), i-Mix starts afresh (11). Readings and memorising at four steps".

## What was known before (saved files only)
Stage 330's arm F16 (16 regions at 1 mm, 32 numbers a region, look-alike batches, 20,000 steps, seeds 42, 1, 2): the loss on new people is level from step 12,000 (mean about .20); 4 of 48 runs have their lowest loss at step 20,000; 99 to 100% of training people and 89 to 99.5% of new people are matched; reading at step 20,000 equals reading at the best step (.305 / .305, stage 391) while memorising rose (.341 to .373). i-Mix on an older whole-brain model (stage 201) cut the drop from .45-.49 to .05-.09 with readings level. My guess before any run: a gain in reading worth having, about 1 in 10.

## Runs (8, each once; seed 42; regions g03, g05, g09, g10 of stage 330's 16)
The regions were picked before any run: g09 and g10 are the memory areas; g03 and g05 have the highest loss on new people in all three copies.
- **L, plain and longer (4 runs).** Stage 330's F16 run of the region, seed 42, goes on from its saved network at step 20,000 for 30,000 more steps with F16's own settings (trainer option --init-run). Its steps are called 20,000 to 50,000. Networks kept every 2,000 steps.
- **X, i-Mix (4 runs).** F16's settings and start (step 0) plus --imix, 50,000 steps, networks kept every 2,000 steps.
- **P, what exists.** F16 at step 20,000: seed 42 (P20) and, as a yardstick for training luck, seeds 1 and 2 (P20b, P20c). Nothing is trained for P.
Codes are exported at steps 30,000, 40,000 and 50,000 for L and at 20,000, 30,000, 40,000 and 50,000 for X, for the same people and in the same way as stage 330's exports.

## Reading
Stage 384's reader, unchanged: 253 measures, 272 people, families alike, 1,000 resamples of people; "both scans" is the main way, "one scan" beside it. A code here is the four regions' codes side by side (4 x 32 numbers a scan). M = mean R2 over the 253 measures.
Yardstick Y = the largest difference in M between any two of P20, P20b, P20c.
1. **Does longer plain training help?** L50 - P20. "LONGER HELPS" if the difference is at least .010, its 95% interval lies above 0, and it is larger than Y. "no gain worth having" if the interval's upper end is below .010. Otherwise "can't tell".
2. **Does i-Mix help at the same length?** X20 - P20, same words ("I-MIX HELPS").
3. **Does i-Mix help when trained long?** X50 - P20, same words; X50 - L50 beside it.
4. **Memorising.** D = stage 188's drop, computed as stage 391 computed it, on the four-region code, with F16's seeds 1 and 2 at step 20,000 as the other runs. "LESS MEMORISING" if D(X20) is at most half of D(P20) and D(X50) at most half of D(L50). D(L50) - D(P20) is described.
Beside, described only: one scan; steps 30,000 and 40,000; each region alone; training and new people matched, training loss and loss on new people, directions in use at each kept step (for X the clean matching loss).
**Last line.** "PILOT PASSES" if question 1, 2 or 3 says HELPS: then all 16 parcels and the same for the autoencoder are put to Natalia. Otherwise "PILOT DOES NOT PASS: the parcels stay at 20,000 steps". If question 4 says LESS MEMORISING and X's readings are not lower than P20 by .010 or more, i-Mix is reported as a remedy for memorising, not as a gain.

## Gates
- **G1.** Before any job is sent, a check of the trainer on made-up data passes: with the new options left out it trains exactly as the trainer F16 used; a run started with --init-run evaluates at its step 0 exactly as the saved network it starts from; --imix stops and continues exactly as unbroken (stage 392's check).
- **G2.** Each run ends with DONE and holds every evaluation; its settings equal F16's of its region and seed except the start, the length and (X) --imix. L's evaluation at its step 0 equals F16's at step 20,000 and X's at step 0 equals F16's at step 0: new people matched within .01, loss on new people within .005. X's clean training loss at least halves from step 50 to the end.
- **G3.** Every export holds P20's people in P20's order.
- **G4.** No output that leaves the cluster holds a subject ID.
If G2 or G3 fails for a run, its arm is not read and the pilot says so.

## Limits, named beforehand
- One seed, 4 of 16 regions, no autoencoder: whatever comes out is no claim of an edge over the autoencoder.
- L is not an unbroken 50,000-step run: the optimiser's memory and the random order restart at step 20,000.
- X50 differs from L50 in two things (i-Mix, and unbroken training); X20 against P20 is the clean comparison for i-Mix.
- The other runs for D are plain 20,000-step copies for every arm.
- A job that fails is not sent again without a new yes. At most 18 GPU hours.
