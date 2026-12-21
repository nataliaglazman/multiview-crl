# Stage 282: which part of scan-only E512 can acquire memorisation?

## Rules before experiments

Stage 272's scan-only E512 recovers anatomy by 6,000 steps (held-out R² .278 whole,
.229 own) with a median memorisation drop of .093. By step 20,000 the drop is .305
and anatomy is level. Stage 274's smaller readout did not eliminate memorisation.
The question is whether later memorisation requires the convolutions, the final
linear map, or their joint adaptation.

### Design

Three arms, each starting from **the same stage 267 R checkpoint at step 6,000**
for each seed 42, 1 and 2. Both T1 and FLAIR encoders are treated identically.
All use R's scan-only input, 512 units, architecture, InfoNCE, independent jitter,
code batches (anchor and 31 nearest neighbours rebuilt every 500 steps), split,
AdamW learning rate and gradient clipping. Train 14,000 more updates (absolute
steps 6,001–20,000). No anatomical labels are used to train.

| Arm | Convolutions | Final linear map (including bias) |
|---|---|---|
| H | frozen | train |
| C | train | frozen |
| F | train | train |

The original stage 267 checkpoints save model/pool weights, not AdamW moments or
the augmentation random generator. All three branches therefore restart AdamW
and the augmentation stream alike (same seed per matched triplet). Rebuild the
neighbourhoods immediately at step 6,001. Later neighbourhoods may naturally
diverge; no differences in the batch rule or augmentation settings. F is the
matched fresh-optimiser control; the original R trajectory is also reported.
There are nine V100 jobs, using the same card family as R.

Read the original R6k (stage 272's existing exports), R10k and R20k, and all
three branches at steps 10,000 and 20,000. The primary endpoint is 20,000;
10,000 describes the speed of acquisition. Retain checkpoints every 2,000.
Use stage 188's memorisation measure exactly as in stage 272 on the leading 20
training-fitted principal components. A drop is agreement of seed-specific
content across T1/FLAIR on training people minus agreement on held-out people.
Also report whole/shared drops, and train and held-out agreements separately.
Use stage 267's held-out anatomical readouts (whole and own measures), seed
agreement (whole code predicts top 20 components), and participation ratio.
Record test-only drops as a sensitivity analysis, without applying d* to that n.

### Gates

- All three seeds, all arms, both read endpoints, same subjects/order and
  recorded export steps, 512 finite units and stage 267 split sizes.
- Per seed, exact same source checkpoint SHA-256 and step 6,000 in each branch.
  The source report must match R's training settings. Strict load of both
  encoders and pool. Frozen groups (including bias) remain bitwise equal to
  their source tensors. Every trainable group changes in each view by both read
  endpoints. Unused model parameters are frozen and excluded from the optimiser.
  Check and record these facts in the training report, not just the CLI flags.
- Reproduce the old R6k, R10k and R20k per-seed drops to .002, R6k and R20k
  held-out anatomy to .002 and R20k agreement to .002; autoencoder negative
  control passes stage 188 gate A. Any gate failure means no ruled reading.
- No requirement for the already-low InfoNCE to halve. Report training loss
  and validation loss, so a failure to acquire memorisation through a branch
  can be interpreted with any loss of task performance or anatomy.

### Rules

Use the existing stage 188 d* = .027 and difference margin .08. Primary:
for each seed subtract its R6k drop from its step-20k drop, then take the
median of the three paired differences (growth). Call an arm 'acquires further
memorisation' if growth >= .08 and at least two seeds have growth >= .08.
Otherwise say 'no demonstrated further memorisation' (it may still be memorised
at its starting point). Interpret if F acquires it:

- H and C acquire it: either group alone can acquire further memorisation.
- H only: readout alone suffices under this schedule; convolution-only did not
  demonstrate it. C only: the converse.
- Neither: joint training is supported under this schedule; smaller changes
  or slower acquisition are possible. This is not a necessity proof.

If F fails the growth rule, the experiment is inconclusive. Report F against
uninterrupted R20k to quantify any restart effect. For H and C also report
the existing stage 267 comparison rule B (median drop difference from F,
margin .08), rule A (anatomy margin .03), and rule S (agreement margin .03).
A reduction accompanied by anatomy loss is not a clean remedy. Compare both
anatomy tables to R6k as well, using the same rule A. Three seeds and estimates
on the same held-out subjects do not establish generality; the experiment
localises the ability of already-trained groups to add memorisation.

Expectation before results: F acquires it; H likely acquires some, C also
plausibly acquires it because stage 274's tiny shared map still memorises.
Neither result would justify discarding anatomical information to reduce the gap.

No cluster connection or submission without permission. Only aggregate scoring
reports leave the cluster. Source runs and checkpoints are read-only.

## Build record (20 Dec, 18:34)

- Generated `warm.py` from the SHA-pinned stage 267 trainer; no changes to
  the original. `freeze282.py` validates the source report and checkpoint,
  freezes the requested groups before creating AdamW, and audits their
  actual tensors at every evaluation.
- All ten local tests pass, including the complete mocked score report and
  reference gates. A CPU smoke run with the real trainer and simulated paired
  16³ scans passes: 50 parent steps and 50 further updates in each arm.
  Each branch reproduces the source held-out loss and changes precisely the
  intended groups, with the frozen tensors bitwise equal.
- The first CPU smoke attempt in adni-analysis failed on the Mac sandbox's
  OpenMP shared-memory initialization; rerun successfully in HCD_env.
- `DRY=1 bash causal/stage282/submit_s282.sh` (from this experiment's root,
  with PY set to the local Python) checks the copy, tests and shell scripts,
  lists nine jobs, and makes no remote connection. On the PC, after permission,
  run `bash out/burden_feasibility_20261102/causal/stage282/submit_s282.sh`
  from the repo root. The watcher submits the CPU score only after all nine
  training branches have completion markers. No real ADNI branches run yet.

- Renumbered 20 Dec 18:47 from 280 to 282 after the user confirmed the PC's next free stage. No scientific or training changes. The other stage 280 must not be overwritten.
- `deploy_s282.sh` on the Mac reserves stage 282 on the PC using `reserve282.py` before copying and submitting. It stops if the PC has advanced the stage number or already has that stage. Eleven tests and local deployment dry run pass. No real jobs started by this session.
