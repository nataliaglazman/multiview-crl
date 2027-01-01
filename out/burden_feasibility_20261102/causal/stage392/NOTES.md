# Stage 392: peel and repeat

The rules: `rules_draft.md` until they are frozen, then `rules_frozen.md` (sha256 in `rules.sha256`, time in `frozen_at.txt`). Natalia's words and the limits of the approval stand there.

## Built and rehearsed, 28 Dec 2026, before any real scan (made-up people only)

- `peel392.py`: the check and the leftovers; `window330.py`'s training and export with another folder and another gate M. `trainer/warm.py`: stage 301's trainer, one condition fewer. `job_check392.sh`, `job_train392.sh` (stage 330's job with named changes), `job_read392.sh` (from stage 384's), all written by `make_jobs392.py`. `read392.py`, `recount392.py`: the answer. `go392.sh`: sends each job once.
- **Trainer** (`check_trainer392.sh`, `trainer.log`): without --imix it trains exactly as stage 301's (weights equal at steps 10, 20, 30); with --imix a run stopped at step 20 and continued from its save at 14 ends exactly as an unbroken one; at lam = 1 the mixed loss is the recipe's.
- **Check and training jobs, the frozen form** (`mock392.sh`, `mock.log`): 256 made-up people, two regions. The first code knows its training people by heart (26 of 32 directions) and misses one shared factor (R2 .00). The second network holds it: .76 to .86 at step 240, against .38 to .50 untrained. A killed job goes on, a third start changes nothing. Refused: training without the word TRAIN, scans in place of leftovers, another person's leftovers.
- **The check says STOP when it should** (`test_b392.py`, `test_b392.log`): with nothing shared left, the pairs agree at .000 and .013, under the highest of 20 shuffles (.014, .015).
- **Reading job** (`trial392r.sh`, `trial.log`): start to end; stage 384's readings come out again exactly, the recount agrees within 6e-08. **Not rehearsed:** the 37 own parts (described); their tables exist only on the cluster. If that step fails, it is left out and said so.
- **What --imix costs a step** (`speed392.sh`, lab PC's card, one region): .124 s against .094 s, 1.33 times. 16,000 steps are about 13.7 card hours in all.

## The first drafts of the check, 28 Dec 2026, 10:28 to 10:45 GMT (made-up people only; (b) and 64 or 128 patterns were dropped after this)

- The first (b) could not fail: its straight-line reader learned on the training people, for whom the projection makes every slope zero. Found by the project's assistant. New: read in the 431 new people, exact leave-one-out (agrees with 40 real refits), a line and a curve, on the 5 to 100 strongest components, with shuffled people beside.
- On 100 components at equal spread alone the curve is blind (R2 .001, against .36 from the right 12 components, 431 people).
- `test_b392.py` as it then was (sizes as in ADNI): the first code is read at .03 to .05 from leftovers, shuffled .005, scans .25 to .98, also where the scans hold it as moving edges or in cosines. **So the new (b) can hardly fail at a third either**: a curve through many directions cannot be learned from 431 people. A pass says that no straight-line trace and no strong curved trace is left, not that nothing is.
- The patterns after the first 32 come from a curved fit that predicts nothing in people left out (share -.002 in all worlds but one, .05 there); they are then mostly the strongest patterns of the anatomy the first code misses (share of the scans' spread left .32 with 32 patterns, .03 with 64).

## Result, 28 Dec 2026, 15:13 GMT: NO BETTER THAN A SECOND COPY (worse)

All checks pass (stage 384's readings again within 1e-15, recount within 4e-13). Training 11:14 to 14:58, reading 14:58 to 15:13.

- **D = -.0183 [-.0277, -.0100]** (both scans, 253 measures, four families alike). R2: A .318, A + C .323 and .322, A + P .304, P alone .156, C alone .316 and .311. One scan: D -.0221 [-.0318, -.0139]. Every family the same way.
- Bias: with regional adjustment not told apart (-.0030 [-.0096, +.0038]), with the usual adjustment A + P leaves more (.0113).
- A + C1 + P against A + C1 + C2: -.0054 [-.0126, +.0014].
- P is new but does not hold for new people: A predicts .08 of it by a straight line (C1 .75; a curved copy would be missed). It matches T1 to FLAIR in .985 of the training people and .65 of new people (C1 .997 and .97); lowest held-out loss at step 2,000 in 13 regions and 4,000 in 3 (C1: 8,000 to 18,000), 1.10 to 2.65 a region against C1's .07 to .49.
- Limits: one run of P; no autoencoder treated the same way and no copy with the mixing alone (they need a new yes, and there is no gain to explain). No second try without a new yes.
