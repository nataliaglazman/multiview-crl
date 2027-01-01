# Stage 457: parcels and small matches together, contrastive against autoencoder

**DONE. Job run 30 Dec 2026, 01:37 to 02:06 GMT; read 03:15 GMT. Reading: CAN'T TELL. Bias: NO CLEAR DIFFERENCE.** All gates pass (stages 454 and 384 exactly, stage 427 to rounding). Numbers: `back/rule.txt`, `back/result.json`.

253 measures, 272 people no network trained on, three pairs, 95% intervals over people.

| both scans | ours | autoencoder | our advantage | needed |
|---|---|---|---|---|
| reading | .348 | .335 | +.012 [.006, .020]; pairs +.015, +.012, +.010 | .015 |
| bias left, gentler | .358 | .364 | .006 [.001, .010] | .010 |
| bias left, usual | .443 | .446 | .003 [-.000, .006] | .010 |

Halved: 66 against 63 of 245. The direction is steady, the size is below the line set beforehand.

Described only:
- One scan: ours reads more by +.015 [.009, .022] from T1 and +.042 [.034, .051] from FLAIR; bias left less by .010 and .007 (T1), .031 and .021 (FLAIR).
- Joining helps both: over the own whole-brain code +.018 (ours) and +.016 (autoencoder).
- Parts alone: parcels +.014, whole-brain code +.011.
- Largest gaps: lesion load +.042, 12 medial temporal measures +.039, ventricles +.037. Thickness +.005, interval includes 0.

Limits: the autoencoder parcels were trained once and all pairs share them; our small matches go between T1 and FLAIR, the autoencoder's stay in one scan, so the recipes differ in more than the loss; the 272 people have judged many tests; intervals hold people only.

Yes: Natalia, 29 Dec, 21:20:28 GMT (APPROVED). Rules frozen before any reading (RULES.md). Sent once by the watcher `go457.sh` (`wait.log`).

- `read457.py` the program, `job457.sh` the job, `check457.py` looks at stage 427's exports before sending, `test457.py` the words of the rules.
- Rehearsal (`trial457.sh`, `world457.py`, `trial.log`): made-up people where ours holds more, the autoencoder holds more, or both the same: right words in all three. Eight planted faults all refused.
- The autoencoder parcels are read at step 20,000, like every other code here; at their contrastive partner's step they are described.
