# Stage 351: does dimming alone cost the second network the spot?

Rules written 26 Dec 2026, about 18:00 GMT, before bank H was rebuilt and before any run. Claude session on this PC,
started from the project (experiment 3 of the paper draft). The user, 26 Dec 17:54 GMT, answering a list with this
experiment as "10 runs, about 3.5 hours on the lab PC": "Ok plan them and run them". That covers the ten runs below,
the rebuild and the scoring.

**Changed 26 Dec 18:04 GMT, before any training** (the bank was being rebuilt; no result existed): ten runs at 11 units
are added. The user, 18:03 GMT, chose "Yes, run both widths (20 runs)" on a card asking "Add ten more runs to fill the
whole Figure 2 box?". The rules as first written are in `rules_frozen_first.md`.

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

Arms H9 and H11: the second network, whole brain, 9 and 11 units, seeds 6 to 15 each, 20,000 steps, on the PC's 3090;
all of H9 first. The commands are stage 296's W9 and W11 commands with another bank and run name. One run at a time, because memory is short (stage 296 ran five) *(now up to five: Amendment 1)*.

## Gates

- **Bank** (before training; if it fails, nothing is trained). H is rebuilt in a new folder with the recorded command
  and settings. Its factors, lesion records and graph equal the saved files byte for byte; its `bank283.json` equals the
  saved one; the arrays in both remade `basis_*.npz` equal the saved ones exactly *(failed; replaced 26 Dec, see
  Amendment 1)*. The basis is fitted on the training scans only. `bank283.json` holds, for all three splits, how the scans differ from the main bank's.
- **C, T, G** as in stage 296: `warm.py` cee2a4d38d02 and each run's arguments equal stage 277's E10 command but for
  bank, width, seed, neighbours and kept checkpoints; every log ends in DONE after step 20,000; stage 277's ten E10
  codes read complete in 10 of 10 in the same scoring call.
- Stage 296's S and M concern its masked region scans and do not apply. That the scans show the spot is stage 283's K3
  (a labelled reader finds it at .81 / .84). Stage 296's loss control was for region arms; here the loss is described.
- **A run that fails is reported, not replaced or retrained.** This differs from stage 296, which ran a crash once more.
  An arm with fewer than ten finished runs gets no word, only its counts. If a run is stopped from outside (reboot, memory),
  running it again is a new draw; it is done only by name (`RERUN=ARM_sSEED`), with the first try kept and reported.

## Rules

- **Word** (as stage 296): held in 0-2 of 10 **not learned**, 3-7 **learned in some seeds**, 8-10 **learned**.
- **Main reading, from H9 alone:**
  - 8-10: **dimming alone is enough to cause the loss in the second network at matched width.**
  - 3-7: **partly; no firm claim.**
  - 0-2: **the second network misses the spot even at full strength, so its loss on L cannot be blamed on dimming.**
- **H11 is read on its own, with the same three words, and completes the figure.** It cannot support "dimming alone
  causes the loss": on L 7 of 10 codes hold the spot at 11 units ("learned in some seeds"), so even 10 of 10 on H gives
  p = .105 (Fisher, one side).
- **Reported beside it:** for H9, Fisher's exact test, one side, H above L's 2 of 10 (8, 9, 10 of 10 give p = .012, .003, .0004);
  each seed's T1 and FLAIR read; how many codes hold each of the other seven own parts; complete codes; the untrained
  twins; each run's loss at step 50 and at the end.
- No score is looked at before all twenty runs have ended.

## Limits

- L was trained earlier (21 Dec), five runs side by side, and its result was known here. E's command is not repeatable
  on the 3090, so equal seeds are not pairs: only the counts are compared.
- One spot, one place, two strengths, 20,000 steps.

## Expectation (before any result)

Learned, 9 or 10 of 10 (about 9 in 10): the first network did, and the spot is then stronger than burden, which this
network holds in 10 of 10 on L. H11 (added 18:04): 10 of 10.

## Amendment 1 (26 Dec, 18:21 GMT, before any training; no second-network result on bank H existed)

- **The user approved it after the check had failed:** at 18:20 GMT on 26 Dec, on a card asking "Replace the failed scan
  check in stage 351 and start the 20 runs?", they chose "Yes, replace the check and start".
- **The bank gate failed as first written:** the PCA directions in the remade `basis_*.npz` do not equal the saved ones
  (`gates/bank_check.txt`). The failure stays on record.
- **It could not pass.** `residual.py` calls `torch.svd_lowrank` with no seed (read in the code), and this was tested:
  the same step on the main bank's untouched scans does not give its saved directions either, and two calls on the
  rebuilt H differ (`gates/basis_cause.txt`).
- **Replacement, all of it needed:** the factors, lesion records, graph and `bank283.json` are identical; the mean
  training image is identical in both views; three saved first-network models (9 units s6 and s8, 11 units s9) give
  codes identical to their saved ones for all 1,000 test people in both views. The PCA directions are described only.
  The second network never reads them. All of these were already seen to hold when this was written.
- **Limit:** no first-network codes of the training people on bank H were found on this PC (only the 1,000 test
  people's), so the training scans are not checked one by one. For them there is the identical mean of all 2,000 scans,
  and `bank283.json`'s identical record of how they differ from the main bank's.
- **Runs at once:** as many as leave 5 GB of memory free beside stage 349's job, at most five (stage 296's number).
  Order, seeds and commands do not change: 9 units first, then 11.

## Built (26 Dec, 18:00-18:05 GMT; nothing trained; the rules above are frozen in `rules_frozen.md`, sha256 b3d9ce238670; the first version, `rules_frozen_first.md`, 49f401f98deb)

- **Number.** 350 was taken by a parallel session (experiment 24) seconds earlier, so this is 351.
- **Scripts:** `run351.sh`, `score351.py`, `build351.sh`, `check351.py`; sha256 of these and of everything they call in
  `checksums.txt`. Stage 296's files are unchanged and its `bundle296.py` is used as it is.
- **The training commands equal stage 296's W9 and W11 commands** in all twenty runs but for the bank folder and run name (diff of
  both dry runs). Two memory settings of stage 326 are added to the environment; they change no number.
- **The copied scorer reproduces stage 296's saved scores** on all twenty bank L codes (2 and 7 held), difference 0 (`gates/scorer_check.txt`).
- **The whole read was tested on stand-in data** (stage 296's saved bank L codes under this stage's names, in a scratch
  folder, deleted): it gives back 2 and 7 of 10 and the right words. No bank H code existed.

## The bank gate fails as written; nothing trained (26 Dec, 18:12-18:25 GMT)

- **`gates/bank_check.txt`: BANK DOES NOT MATCH.** Equal: all factors, lesion records, the graph, `bank283.json`, and
  both views' training mean images. Different: the PCA directions in both `basis_*.npz` files.
- **Cause: the PCA step, not the scans** (`basis_cause351.py`, `gates/basis_cause.txt`). `residual.py` calls
  `torch.svd_lowrank` without a seed. On the main bank's untouched scans it also gives other directions than its saved
  file, and two calls on the rebuilt H differ too. So "exactly equal" could never pass: a mistake in the gate.
- **A direct check of the test scans** (`gates/scan_check.txt`): three of stage 283's saved networks, with the residual
  made from the saved basis, give the saved codes from the rebuilt scans with difference 0 (1,000 people, both views).
- The second network does not use the residual channel, so the differing basis cannot enter its training.
- **Waiting for a yes to a changed gate.** Proposed: bank gate passes on the equal records, equal mean images and the
  difference-0 codes; the PCA directions are described only.

## Running (started 26 Dec 18:21:54 GMT; `run.log`, PID in `run.pid`)

- Gate as amended passes (`gates/bank_gate_amended.txt`). First run alone: .20 s a step, 1.5 GB of memory of its own,
  1.4 GB on the card. Five at once from 18:31 (`at_once` 5, `need_gb` 8). Stages 349 and 352 share the machine.
- The chain scores by itself only when all 20 logs end in DONE; until then no score is read.
- 26 Dec 20:22: memory available dipped to 4.6 GB when stage 355's pilot started; `at_once` 4 and `need_gb` 9 from here. No run was touched.

## Result (27 Dec, scored 02:20 GMT, read 02:21; `run/read.txt`, `run/scores.json`; recounted from the saved rows)

**Verdict: dimming alone is enough to cause the loss in the second network at matched width.** All 20 runs finished on
their first try and every gate passes (the bank gate as amended).

| second network | full strength (H, here) | weak (L, stage 296) | Fisher, one side |
|---|---|---|---|
| 9 units (the main reading) | **10 of 10**, learned | 2 of 10 | p = .0004 |
| 11 units (completes the figure) | 10 of 10, learned | 7 of 10 | p = .105, no clear difference |

- The spot's lower-view read is .79 to .80 in every 9-unit code and .79 to .81 in every 11-unit code.
- The other seven own parts are held in 10 of 10 at both widths, as on bank L. So all 20 codes are complete (on L: 2 and
  7). Untrained twins read the spot at -.02.
- The training loss ends at .33 to .39 (9 units) and .29 to .37 (11 units).
- As expected before the runs (9 or 10 of 10; 10 of 10).
- Described: the first network also holds the spot in 10 of 10 on H at both widths, but only 1 and 5 of its codes are
  complete there (stage 283), because it loses parts of other factors.
- Limits: as in the rules (one spot, one place, two strengths, 20,000 steps; L trained on another day). `at_once` was 1 to 5
  through the night and changes no command.

## Recount from the saved codes (27 Dec, 02:28 GMT; `recount351.py` df0667404117, `run/recount.txt`)

- Own readout in numpy, importing no stage's scorer and no scikit-learn, with the spot's true size from the bank's file.
- **Same definition: held in 10 of 10 at 9 and at 11 units; every read equals the saved one (largest difference
  6e-13).** Two dimmed runs of stage 296 as well: s6 .61 (kept) and s7 -.09 (lost), as saved.
- **A second reading that differs on purpose** (other people in 10 folds, settings chosen for the spot alone): 10 of 10
  at both widths, lowest .79; s6 .61, s7 -.01.
- The first run took the folds in file order by mistake (the scorer shuffles with seed 0): also 10 of 10 at both widths,
  within .013 of the saved reads for the new runs and .031 for s7. Kept in `run/recount_other_folds.txt`.
- Limit: it starts from the saved codes, so it does not re-check how these were made from the scans.
