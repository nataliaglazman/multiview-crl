# Stage 470 – 1 mm run record

Stage 462's independent recount passed the condition. See [2 mm results](../stage462/RESULTS.md) and [1 mm rules](NOTES.md). The start script verifies the 2 mm result before submitting. Six Run:ai jobs started on V100s on 30 December 2026. The list is in [submitted.txt](submitted.txt).

- Each burden-s470-pair job trains C, exports it, calibrates A on the same seed's ten C checkpoints and then trains and exports A. All must pass before the job reports success.
- Each burden-s470-local job trains and exports L alone. The three starts are 42, 1, 2. The three jobs for L run alongside the C jobs.
- A local watcher holds advance.lock and writes watch.log. It checks the outputs every five minutes. After all nine checked exports it submits a single CPU job, checks the receipt, independently calculates the differences and intervals on this PC, then writes RESULTS.md. If interrupted, `bash advance.sh --watch` resumes monitoring without submitting any GPU jobs. The separate scheduled task from stage 462 could not access this workspace and is paused.
- Data and individual results stay under the cluster's adni/stage470 directory. The programs are in stage470 at the same level as adni. The outer logs are logs/submit_pair_s*.log and logs/submit_local_s*.log within adni/stage470. Look for JOB FAILED or JOB DONE. First validation and the first neighbourhood rebuild come before the first training line at 50 updates. Every 1,000 steps the runs save the state needed after interruption.

## Checks

The trial in fixture.sh and trial.sh uses 32-voxel synthetic scans, the five-convolution network and 100 updates. All three trainers and exports ran, including the change from C to A. In this short test only, the calibration uses two batches, a relaxed tolerance and the first log for checkpoints before step 50. Production uses 20 batches and checks each checkpoint against its own log. test_movement.py reproduced the exact gradients of the ordinary second pass with recomputation, reproduced a step after other calls, and changed the movement when the step, scan type or seed changed.

trial_score.sh reuses the artificial bias results from the stage 462 test under the new file names. The synthetic reader, 76 comparisons, independent recount and report ran successfully. They say nothing about the real 1 mm scores. The result will appear only after the cluster jobs and both checks finish.
