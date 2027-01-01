# Stage 453: saved codes joined

**READ 29 Dec 2026, 20:24 GMT, all checks pass. A: WORTH TRAINING, +.018 [.013, .023]. B: ADDS, +.024 [.018, .030]. C: PERSONAL DETAIL.** Natalia's yes 20:20:35 GMT (card: "Yes, run the check"). One job, two and a half minutes, no GPU. Rules: RULES.md, RULES_C.md. No further training is approved.

- `read453.py`: the program (stage 384's reader, unchanged, plus part C). `job453.sh`: the cluster job. `go453.sh`: checks, sends it once, brings group results to `back/`; `DRY=1` in front sends nothing. `inputs.sha256`: the 76 saved files used, all on the cluster.
- Rehearsal: `trial453.sh`, `world453.py`, log `trial.log`. With a built-in gain the job says WORTH TRAINING and ADDS; without one CAN'T TELL and DOES NOT ADD. Three provoked faults were all refused (another reading of stage 426, people in another order, a changed file). The leftover finds its person .77 of the time when parcels have a part of their own, .03 (chance) when they hold only what they share.
- `check453.py` (`check.log`): part C's ridge equals scikit-learn's to 1e-11, finding a person equals a plain loop.
- Seen in the rehearsal without a gain: A read +.008 with an interval above 0 (.001 to .016). The interval is over people and does not hold the chance of training another copy. So a result just over .015 from one copy of S stays weak.
- When RULES_C.md comes: put it into `files.sha256` before sending.

## Result (`back/rule.txt`, `back/result.json`; both scans, 272 people)
- **A, four parcels.** Plain 42 with small matches .257, with a second plain copy .240 and .238: +.018 [.013, .023]. With plain 1 and 2 in place of 42: +.019 [.014, .023]. One scan +.014. By kind: thickness +.031, lesion load +.053, without thickness +.014; 12 medial temporal +.005 [-.008, .016] and hippocampus +.009 [-.011, .025] not clear. With the fine-detail codes +.005 [-.001, .010].
- **B, 16 parcels.** With the small-matches whole-brain code .352, with the usual one .329: +.024 [.018, .030]; seeds 1 and 2 +.024, +.022; mean of three +.023 [.019, .029]. Alone: 16 parcels .319, whole brain with small matches .332, usual .276. Joined less whole brain with small matches: +.020 [.014, .026] (twice the numbers; not set against two copies of that network).
- **C.** The other 15 parcels tell .36 of a parcel's code (.24 to .43 by parcel). The whole code finds its person .978 of the time, the leftover .915 [.901, .927] (.79 to .96); chance .031. Fit 2, unseen people only: told .27 (.17 to .34), leftover .927 (.81 to .98).
- **Limits.** A rests on one copy of S and four parcels, and its interval holds people only; the lower end is under .015. Joined codes come from separate networks: one network with separate numbers may hold less. C's word points to which way to try first; a leftover can be position or head size.
