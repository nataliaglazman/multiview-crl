# Stage 351: does dimming alone cost the second network the spot?

Rules written 26 Dec 2026, about 18:00 GMT, before bank H was rebuilt and before any run. Claude session on this PC,
started from the project (experiment 3 of the paper draft). The user, 26 Dec 17:54 GMT, answering a list with this
experiment as "10 runs, about 3.5 hours on the lab PC": "Ok plan them and run them". That covers the ten runs below,
the rebuild and the scoring. It does not cover 11 units.

## Question

Stage 296's second network (E's, stage 277) lost the weak spot at 9 units. Does it hold the same spot at full
strength? If so, dimming alone causes the loss in the second network too, as stage 283 found for the first.

## Known when these rules were written

- **Bank L, second network, 9 units (stage 296 W9): the spot is held in 2 of 10.** Lower-view reads, seeds 6 to 15:
  .61, -.09, -.08, -.08, -.06, -.06, .25, -.07, .59, -.09. The other seven own parts are held in 10 of 10.
- Bank L, second network, 11 units: 7 of 10.
- First network (stage 283): bank H 10 of 10 at 9 and at 11 units; bank L 1 and 4 of 10.
- No second-network run on bank H was found on this PC. The clusters were not searched.

## Terms

- **Bank H / L:** stage 283's scans with the spot at gain 1.0 / 0.275. Same people, factors, noise and lesion.
- **Held:** the spot's own part reads at .40 or more in both T1 and FLAIR, by stage 296's scorer (stage 278's
  per-part kernel readout, 1,000 test subjects).

## Runs

Arm H9: the second network, whole brain, 9 units, seeds 6 to 15, 20,000 steps, on the PC's 3090. The command is stage
296's W9 command with another bank and run name. One run at a time, because memory is short (stage 296 ran five).

## Gates

- **Bank** (before training; if it fails, nothing is trained). H is rebuilt in a new folder with the recorded command
  and settings. Its factors, lesion records and graph equal the saved files byte for byte; its `bank283.json` equals the
  saved one; the arrays in both remade `basis_*.npz` equal the saved ones exactly. The basis is fitted on the training
  scans only. `bank283.json` holds, for all three splits, how the scans differ from the main bank's.
- **C, T, G** as in stage 296: `warm.py` cee2a4d38d02 and each run's arguments equal stage 277's E10 command but for
  bank, width, seed, neighbours and kept checkpoints; every log ends in DONE after step 20,000; stage 277's ten E10
  codes read complete in 10 of 10 in the same scoring call.
- Stage 296's S and M concern its masked region scans and do not apply. That the scans show the spot is stage 283's K3
  (a labelled reader finds it at .81 / .84). Stage 296's loss control was for region arms; here the loss is described.
- **A run that fails is reported, not replaced or retrained.** This differs from stage 296, which ran a crash once more.
  With fewer than ten finished runs no word is given, only the counts. If a run is stopped from outside (reboot, memory),
  running it again is a new draw; it is done only by name (`RERUN=SEED`), with the first try kept and reported.

## Rules

- **Word** (as stage 296): held in 0-2 of 10 **not learned**, 3-7 **learned in some seeds**, 8-10 **learned**.
- **Reading:**
  - 8-10: **dimming alone is enough to cause the loss in the second network at matched width.**
  - 3-7: **partly; no firm claim.**
  - 0-2: **the second network misses the spot even at full strength, so its loss on L cannot be blamed on dimming.**
- **Reported beside it:** Fisher's exact test, one side, H above L's 2 of 10 (8, 9, 10 of 10 give p = .012, .003, .0004);
  each seed's T1 and FLAIR read; how many codes hold each of the other seven own parts; complete codes; the untrained
  twins; each run's loss at step 50 and at the end.
- No score is looked at before all ten runs have ended.

## Limits

- L was trained earlier (21 Dec), five runs side by side, and its result was known here. E's command is not repeatable
  on the 3090, so equal seeds are not pairs: only the counts are compared.
- 11 units is not tested, so nothing is said about wider codes. One spot, one place, two strengths, 20,000 steps.

## Expectation (before any result)

Learned, 9 or 10 of 10 (about 9 in 10): the first network did, and the spot is then stronger than burden, which this
network holds in 10 of 10 on L.
