# Stage 435 launch and checks

29 Dec 2026, GMT. The rules in NOTES.md and the three file lists were fixed at the times in frozen_at.txt (patterns, training, scoring). Only stage 435 folders are used for new files on the cluster. The original experiments are read-only.

- Tested the pattern fit on the earlier 72-person artificial training bank, 25 components for the small test. The local test initially lacked the project path and then the reference flags. The short runs used the project path and the existing reference flags.
- Both 50-step runs on artificial scans, seed 42, started at held-out loss 20.7202034. The variance ratio was .648 matched and .997 random. This checks the implementation only.
- The two assignment/loss tests check all three seeds, uniqueness, improvement, no useful remaining swap on the test inputs, loss and gradient against direct calculation. Both passed before training.
- The generated trainer differs from the original at two points, setup and addition of the four-way loss. The launcher checks the new trainer hash and compares against the original fine-detail network. It does not apply the earlier pilot's optional stopping rule on partner accuracy at step 2,500. It retains checks for non-finite losses.
- The training-only fit ran 14:13–14:16, all six jobs started on V100s 14:17. First losses matched by seed. Scores will be read only from complete 20,000-step exports. Two scoring tests passed with artificial data. A test example initially tied on two thirds and the increasing-lead rule correctly did not pass. A strictly increasing example passed.

The local transient user service `burden-s435-score-watch` runs `watch435.sh` from 14:21. The first short-lived shell did not persist. The service uses a lock and records progress in `watch.log`. It submits one CPU scoring job once all six exports are verified. The cluster and local copies of the original baseline results have the same checksum. The watcher retrieves only the aggregate `summary.json` and exits.

## After training

All six runs finished and exported by 15:17:48. The comparison job started at 15:18:03. It reproduced both baselines and their paired intervals. The supplementary training diagnostic in `training.csv` is descriptive. Each log has 400 non-overlapping averages, each over 50 steps and printed to three decimals. The last four columns average the 390 entries after step 500. Their extra digits reflect averaging rounded values. The four-way loss here is the sum of the two directional means. The magnitude of a loss alone cannot establish the size of its effect on the updates.

All eight Run:ai jobs completed, including preparation and scoring. Verified 18 feature and 18 bias evaluations. The watcher fetched the aggregate file at 15:56:17 and exited. The independent check in `report435.py` passed. It rechecks the per-seed arithmetic, the comparisons with the original summary and the planned decisions. It does not refit the readers.

The pre-result `NOTES.md` is preserved byte for byte in `RULES.md` before adding the results. The cluster has the original `prep.sha256`, preserved here as `prep_at_launch.sha256`. The local `prep.sha256` points the same digest at `RULES.md`. The training files, scoring files and decisions have not changed.
