# Stage 402 · Final-code local matching on 1 mm ADNI

User approved access and transfer, then “Yes, three 1 mm GPU jobs (several hours each) and one CPU job”. [Rules](RULES.md) frozen at 15:34 GMT on 28 Dec 2026 before training. All codes and individual measurements stay on the cluster.

## Implementation and checks

- [build402.py](build402.py) builds a separate trainer from the existing checked 1 mm trainer. It adds the loss before backpropagation and includes its two linear heads in the optimizer, gradient clipping and restart state. No change to the existing training scripts. Each GPU process writes only its seed's files.
- [detail402.py](detail402.py) computes stage 401 targets six slices at a time, including the neighbouring slices required for smoothing. Training-only fitting. Keep both views' target values, positions implicit in their order, the coarse coordinates and the sampled schedule in local.pt in the run directory on the cluster. The encoder sees its usual shifted scan. Heads must match unshifted local differences in the other view. The final encoder exports are unchanged in shape.
- Tests on synthetic inputs compared slab and full-volume targets on dense inputs, checked background masking and exercised the restart of the heads and schedule. Also ran the full training code on 40 made-up train and 40 validation scans of side 96 through one optimizer update, evaluation and checkpoint save. The held-out matching loss uses complete batches as in the old controls, only to check the start. The anatomy evaluation uses all eligible labelled people.
- Submitted burden-s402-s42, burden-s402-s1 and burden-s402-s2 on 28 Dec 15:37 GMT, one A100 per seed. The cluster's PyTorch rejected an unindexed CUDA device in the free-memory check at startup. At 15:38 changed it to check the current GPU. All three stopped before any training, then retried under their original job names. The first version and checksum list remain on the cluster under stage402/fix1. No change to the design.

## Scoring

[score402.py](score402.py) uses the study reader and five folds. The labels of each scored person are excluded from their own reader fit. People outside encoder training can enter other folds' reader fits. The two tables cover entire measures and their residuals after removing the five largest shared components estimated on training people. For each run average T1 and FLAIR scores, then average within each half of each family and over the four families. Take the median across runs, using identical resamples across methods. The step-20,000 reference readings come from stage 371's saved parts. The earlier size plot supplies only the structure sizes and family assignments. Intervals omit uncertainty from refitting the reader.

At 15:49 the local trial on artificial codes of the real dimensions completed. Three tests of the decision and resampling passed. Running the study reader on identical synthetic codes gave zero gaps for both controls. The shuffled small and large scores were both −.006. The scorer's input checks and independent [recount](recount402.py) reproduced all 60 aggregate estimates within 3e−17. The trial uses synthetic labels and a stand-in reference, so it cannot check agreement with saved ADNI scores.

[wait402.sh](wait402.sh) started on the PC at 15:46. Checks completion every five minutes, submits burden-s402-score once after all three exports, and retrieves only result.json, by_measure.csv and recount.txt. Training and scoring files verified against [train.sha256](train.sha256) and [score.sha256](score.sha256). On the PC detail401.py is in the preceding stage's directory. On the cluster it was copied into stage402/ with that exact hash.

## Checks while training, 28 Dec 2026, 16:20 GMT (Claude project thread "Continue stage 402", before any score)

Natalia, 28 Dec 16:17 GMT: "can you continue stage 402?". Codex's jobs and watcher were running, so nothing was resubmitted or changed. Rules, decision and scripts stand as frozen.

- All three runs passed step 2,000 at about .67 s a step and have a restart file. The start gates already pass (gaps .0005, .00004, .0001 against a limit of .002). Baseline exports, all inputs named in job_score.sh and stage 371's 72 reference files are present with the expected hashes. Both checksum lists pass on the cluster.
- Described, no rule: the local loss is 5.14 / 5.09 / 5.11 at step 2,000 (5.35 / 5.42 / 5.39 at step 50). Heads that know nothing would score about 5.0 (simulated Gaussian targets) to 5.2 (heavier tails, t with 5 degrees of freedom), so by step 2,000 the code has learned little or nothing of the local task. Stage 401's compact simulation ended at 3.36 to 3.47. The no-knowledge level was not computed from the real targets. The rules' check asks only that the last loss is below the first 50 steps' average, which can pass without the task being learned, so read the final local loss beside any verdict.

**17:18 GMT, watcher restarted.** The watcher ran as a child of the Codex app and was killed at 17:16:36 (exit 137) just after the app reconnected. Whether someone stopped it by hand is not known. Codex had stopped at 15:54 on its usage limit (until 19:58). The training jobs were not affected (about step 7,200 of 20,000; local loss 4.93 to 4.97). Restarted the same wait402.sh unchanged, detached, adding to watch.log. Its lock (aggregate/watcher.lock) refuses a second copy and score_submission on the cluster refuses a second scoring job. Do not start another.

**17:51 GMT, seed 42 resubmitted from its checkpoint.** At 17:24 another project's job and the scheduler's repacking evicted all three runs. They continued from their checkpoints (seed 1 step 8,000, seeds 2 and 42 step 6,000). At 17:43 seed 42 was evicted again and the job ended as Failed: its --backoff-limit was 3 and the two startup crashes at 15:37 had used two. No training error. Submitted burden-s402-s42-b with the same command and script, --backoff-limit 20. It continued after step 6,000. Seeds 1 and 2 have the same limit of 3, so their next eviction would end them too; resubmit them the same way (-b). [wait402b.sh](wait402b.sh) is wait402.sh except that it ignores the dead job burden-s402-s42. It replaces the first watcher.

**18:24 GMT, seed 2 resubmitted from step 10,000** as burden-s402-s2-b, same command, --backoff-limit 20, for the same reason (evicted at 18:20 with its retries spent). burden-s402-s42-b was evicted three times by 18:13 and waits for a card. [wait402c.sh](wait402c.sh) replaces wait402b.sh: it ignores any job that has a -b replacement.

**20:26 GMT.** Seed 1 finished 20,000 steps at 19:38 (local loss 4.46 at the last evaluation). Seeds 2 (saved at step 10,000) and 42 (8,000) were moved to dgxa100-c, which reloads scans at 1 to 2 MB a second (memory pressure about 97%, cause not found). Seed 2 had almost finished loading, so it stays. For seed 42 that would take about 6 hours: queued burden-s402-s42-b-b, same command with --exclude-node dgxa100-c. [guard402.sh](guard402.sh) suspends -s42-b as soon as -b-b runs, or -b-b if -b returns to training first, so two copies never train in one folder.

## Early look at seed 1 (asked for by Natalia, 28 Dec 2026 20:25 GMT: "Can we score seed 1 for now?")

Written 20:26 GMT before any score. Seed 1 of the new method against seed 1 of plain and autoencoder, same reader, people, halves and checks as score402.py ([seed1_402.py](seed1_402.py), job burden-s402-seed1, output only in stage402/interim_s1/). Intervals cover the choice of held-out people only, not training luck. **No verdict comes from it:** the rules need the median of three runs and two of three seeds. Whatever it shows, seeds 2 and 42 finish and the final scoring runs unchanged.

**Read 20:34 GMT; checks pass (baselines reproduced within 3e-14, shuffled -.007 / -.009), point values recounted.** R² on small / large structures: local matching .146 / .224, plain .198 / .321, autoencoder .172 / .273. Local matching minus plain: -.052 [-.063, -.038] small, -.097 [-.128, -.061] large. Minus the autoencoder: -.026 [-.036, -.013] and -.049 [-.077, -.015]. Below both in T1 and FLAIR, and in all four families. Own parts (described): -.020 and -.044 against plain, -.002 [-.009, +.005] and -.010 against the autoencoder. One training run, no verdict. Its local loss ended at 4.46.

## Why it reads worse (asked for by Natalia, 28 Dec 2026 20:38 GMT: "Can we try to understand further why this doesn't work")

Checks on seed 1's saved networks plus a simulation, no new ADNI training. Rules before the readings. Everything is in [why/NOTES.md](why/NOTES.md), with a [figure](why/why.png). None of it changes this stage's rules or its verdict, which waits for seeds 2 and 42.

- **The task's answers say little about the brain measures.** The exact answers read small / large structures at .027 / .041, plain's code at .198 / .321, and add nothing beside it. The same with the scans lined up (2 mm) and with spots of 3 to 12 mm.
- **T1 and FLAIR hardly agree on the answers:** 9% in new people. Out of line is the main cause. In 2 mm scans the agreement is .14 as stored and .44 lined up.
- **The network learned its training people by heart:** the local task improves by .68 on them and gets .33 worse than knowing nothing on new people. The gap to plain opens after step 6,000.
- **In the simulation** each of ADNI's difficulties alone takes away most or all of the gain on the small signals, and all five together also cost larger ones. Taking them away again one at a time shows which decides: once people are lined up with each other, local matching reads four-voxel signals at .76 against ordinary contrastive's .04 (6 of 6 runs), with T1 and FLAIR still out of line. Lining up T1 and FLAIR alone brings nothing back (added 29 Dec, 01:35 GMT).

Seeds 2 and 42 repeated every check with the same answers (23:29 GMT). GPU time for the checks: 39 minutes over three jobs.

## Result · 28 Dec 2026, 23:14 GMT

**The added task gets no credit. It makes the codes worse, in all three seeds.** All checks pass: matched starts (gaps at most .0005), both losses below their first 50 steps, saved baselines reproduced within 3e-14, shuffled codes at -.007 / -.009. The scorer's recount agrees within 6e-17, and a third count of the medians with standard Python alone gives the same numbers. See [result.json](aggregate/result.json), [each measure](aggregate/by_measure.csv) and the [figure](result.png) ([plot402.py](plot402.py)).

R² in the 272 held-out people, median of three runs (seeds 42, 1, 2 in brackets):

| | small structures | large structures |
|---|---|---|
| ordinary contrastive | .205 (.205, .198, .207) | .335 (.337, .321, .335) |
| with local matching | .153 (.153, .146, .155) | .237 (.237, .224, .249) |
| autoencoder | .172 (.173, .172, .168) | .273 (.274, .273, .269) |

| difference | small structures | large structures | small minus large |
|---|---|---|---|
| local matching - ordinary | -.052 [-.064, -.038] | -.098 [-.130, -.052] | +.045 [+.009, +.070] |
| local matching - autoencoder | -.019 [-.034, -.005] | -.035 [-.071, +.010] | +.016 [-.018, +.041] |
| ordinary - autoencoder | +.033 [+.019, +.046] | +.063 [+.036, +.077] | -.029 [-.040, -.012] |

- **What fell short:** all of it. +.010 on small structures was needed against both, and at most .010 lost on large ones against ordinary matching.
- Lower than ordinary matching in both scans and in all four families.
- Own parts, described: against ordinary matching -.016 [-.024, -.009] small and -.037 [-.049, -.028] large. Against the autoencoder level (+.002 [-.007, +.011], -.002 [-.014, +.008]).
- The rules expected a lead over the autoencoder on small structures. That was wrong.
- Intervals cover the choice of held-out people and the draw of three runs, not refitting the reader.
- Why: see [why/NOTES.md](why/NOTES.md).
