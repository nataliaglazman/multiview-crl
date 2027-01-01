# RULES_moved.md, M7: M6's table on MOVED scans
Written 29 Dec 2026, about 08:15 GMT (frozen_at.txt has the time), before any of it was computed; asked for by the coordinator (relay of 08:12 GMT). Described only, no line. Processor only, nothing trained, group numbers only.

**Why.** M6 read scans as they lie; the training loss only ever sees moved scans, where the match is harder.

- Networks: usual 2 mm contrastive, three copies, steps 2,000, 8,000 and 20,000; L2 (contrastive + fine-detail task), three copies, step 20,000.
- Moves: the training's own (up to 1.5 voxels = 3 mm and 3 degrees about each axis, T1 and FLAIR moved apart), four draws; every number is worked out per draw and averaged.
- Batches: 400 of 32 look-alikes, the look-alikes chosen from the codes of scans as they lie, as the trainer does; the loss and the slopes are those of the moved codes. Codes standardised with the 1,121 training people's moved codes of the same draw.
- Loss and confusion on the 1,121 training people, on 272 of them (5 draws of people) and on the 272 new people. Share of the 253 measures, and of the faintest third (stage 419's groups), with pull above room, on the 710 training people with measures and on the 272 new.
- Readings of a measure from each scan, two ways: (i) from the scan as it lies, as in M6: more than a network can see in a moved scan, so its pull is on the generous side; (ii) from the moved scan itself, reader fitted on moved scans of other people, new for each draw. Both are printed.
- Beside it the same numbers from scans as they lie; confusion must come back as in M6 within .001, else the job stops.

**How it will be said (coordinator).** Pull above room for many faint measures on moved scans: a plain reason why they keep growing on ADNI. Otherwise: we do not know. "Many" is not defined beforehand, so the numbers are given and nothing is called shown.
**Limits.** The codes come from the networks in reading mode at saved steps; pull and room are about straight-line readings of single measures.
