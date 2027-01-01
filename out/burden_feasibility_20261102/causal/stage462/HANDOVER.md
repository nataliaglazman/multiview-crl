# Stage 462 continuation

**Completed.** The [recount](back/recount.txt) passed. The [1 mm repeat](../stage470/RUNNING.md) was launched on 30 Dec. Do not resubmit it. The original continuation notes follow.

Natalia explicitly asked to run the two controls at 2 mm on the cluster, then run at 1 mm if contrastive still has an edge. This covers access to aicheadnode, the two groups of three controls, their scoring and that conditional repeat. Nothing else. The main rule and the expectation are frozen in [NOTES.md](NOTES.md). Read the repo instructions and shared handoff. Never copy subject data off the cluster. No commits or pushes.

## Current runs

- All six names are in submitted.txt. They started on V100s at 06:57–06:58 GMT on 30 December. The original three C runs are from stage 420. The calibration measured all ten saved checkpoints for each of them. No new 2 mm C run.
- In this directory, `bash advance.sh` checks once. It only submits the single CPU score job if all six markers exist. It fetches just the approved aggregate results when ready, checks their hashes and independently recounts all comparisons on this computer. `bash advance.sh --watch` does the same every two minutes under a lock. If a watcher holds the lock, inspect watch.log or back/recount.txt. Use the same environment as the study, monai_env. On failure inspect the specific sanitized logs, repair technical errors and resume without changing the decision. No reruns based on results.
- Source ../stage368/resources.sh from bash for cluster paths. Programs live in $R/stage462, data in $R/adni/stage462, per-job logs under its logs directory and checkpoints under runs. The six outer logs are submit_{auto,local}_s{42,1,2}.log. An application error is recorded as JOB FAILED even if the pod exits 0. The training script verifies the checksums and the GPU model. The original 2 mm runs were initialised at the same held-out loss and local head loss, which the jobs check again after training.
- Require both the cluster decision and a successful local recount. In back/result.json the primary comparisons are auto|side|own|all and local|side|own|all. Higher R² is better. For bias and usual, the sign is reversed so positive means C leaves less bias. Continuous training diagnostics and the mean gradient balance are in checks. Inspect the held-out and training local accuracies, actual ratios and shuffled readers.

## After scoring

Report the C, A and L means, paired differences, 95% intervals and individual seed changes on the primary outcome. Include whole measures and the faintest 64 separately. Write the group reading in RESULTS.md and update shared stage records, keeping HANDOFF.md under 80 KB. Keep the frozen files unchanged.

- STOP_AT_2MM ends this request. Do not submit at 1 mm, even if another measure looks favourable.
- PROCEED_1MM authorises the matched 1 mm follow-up. Reserve the next free stage number if needed. Use stage 421's 192³ bank and 1 mm encoder, 256 boxes and 3-voxel, 3-degree movements, independent second movements as in 420 for C, A and L. Check stage 464's own-scan contrastive implementation and stage 427's sequential autoencoder. Both use an unmoved answer. These earlier runs cannot substitute for the independently moved comparison. Use reproducible saved movement streams, differentiable second passes and checkpoint recomputation if needed for memory. Keep the global match for C, remove it for L, calibrate A against the new C checkpoints. Compare using the same three seeds, reader, subjects, measurements and rule. Verify jobs are unique and coordinate with the other project's GPU jobs. Follow through to scoring and report the result. Do not repeat 2 mm training or launch unrelated studies.
