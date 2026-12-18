# Stage 256: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 17 Dec 18:42 by session 1ffe2e43, which ran stage 252. Asked "Do you want me to write the rules for a two-view
training stage that starts from the SimCLR network?", the user said "Write the rules", then "once you have built and
prepared the run, submit it".

### Stage 256: does a two-view (T1–FLAIR) code trained on a public network's frozen features keep the regional anatomy those features hold? (small heads are trained, the network is not; one GPU job; rules written 17 Dec 18:42, before any of its code and before any ADNI result)

- **What the result decides:** whether the study's ADNI box code should be a two-view code on SimCLR's features, and
  whether training SimCLR itself with the two-view loss is worth proposing.
- **Terms.**
  - **Own part:** a FreeSurfer measure minus what the other measure groups predict of it. **MTL**, **DGM**: the medial
    temporal and deep grey groups.
  - **Box:** one of stage 212's 256 grid boxes, about 21 mm a side.
  - **SimCLR:** stage 252's public network (ResEnc-L, OpenMind, no ADNI found in its training data).
  - **Head:** the small trained map from a box's SimCLR features to the code. **T1-side code:** the code computed from the
    T1 scan alone.
- **Why.**
  - Stage 252: SimCLR's frozen features read the MTL own parts at .173 and the DGM ones at .191; the same boxes' T1
    components read .100 and .140. Averaged over each box, its 4 mm channels alone read .176 and .215 (described there).
  - The study's own two-view box codes, trained from the scan (stage 218, 160,000 steps), read .114 to .117 and .099 to .115
    (stage 235's corrected readout).
  - Two-view training keeps what both scans show and drops the rest. From the scan it held MTL and lost DGM (stages 213
    and 218). So good input features are not enough: the loss may throw away what they hold.
  - **Only the 4 mm level is used.** On made-up scans (`stage252/reach252.json`), the left MTL box's 4 mm features read
    nothing of the right side (R² .000), so SimCLR's MTL gain is not reach beyond the box. Its 8 mm features do read the
    other side from the DGM boxes (.14 to .16).
- **The code.**
  - **Input,** per person, scan and box: SimCLR's 128 channels at 4 mm, averaged over the box (stage 252's network, window
    and input preparation), from the 1 mm bank's T1 and FLAIR. The network stays frozen. Each channel is standardized per
    box and scan over the head's training people.
  - **Head:** one linear map per box and scan, from the 128 channels to 32 units. A trial on made-up scans picked it from
    three small forms (below), before any ADNI code or result.
  - **32 units per box,** as stages 213 to 218.
  - **Loss:** stage 213's InfoNCE, unchanged. Per box, a person's T1-side code must match their own FLAIR-side code among
    the 64 people of the batch (cosine of codes standardized over the batch, temperature .1, both directions).
  - **Training:** 64 people and all 256 boxes per step, so each step does the work of 16 of stage 218's. Adam at a step size
    of .001 (the trial's), at most 10,000 steps, ended 1,000 steps after the lowest held-back loss.
  - **No one is read by a head that saw them.** For each of the readout's five outer folds, a head is trained without that
    fold's people (the bank holds 1,552; 1,019 are scored), and a tenth of the rest is held back to stop it at the lowest
    two-view loss. No label enters training or stopping.
  - **Seeds** 42, 1 and 2: 15 heads.
- **Readout:** stage 235's corrected readout, as in stage 252: 1,019 people, the T1-side code, the box chosen on training
  folds. In each outer fold, the codes of that fold's head are used for the fitting people and the held people alike.
- **Compared with,** on the same people, boxes and folds:
  - **the study's own two-view codes:** stage 218's, seed by seed (they saw four fifths of the scored people in training,
    so the comparison is strict for the new code);
  - **the boxes' T1 components** (stage 252's bar).
- **Rule R256 (one rule).** A group (MTL or DGM) is **kept** when, in at least two of the three seeds, the code reads at
  least .03 above stage 218's code of the same seed and at least .03 above the T1 components, both paired 95% intervals
  (1,000 resamples of people, seed 256) above zero. Otherwise it is **not kept**.
  - At the published reads the marks are about MTL .147 and DGM .170. Reading all that the features hold would give .176 and
    .215, so a kept group holds about half of SimCLR's lead or more.
- **What follows (fixed now; the user decides each).**
  - **MTL kept:** the code on SimCLR's features is proposed as the study's ADNI box code, and training SimCLR itself with
    the two-view loss can be proposed, with its own rules and this code as the mark to beat.
  - **MTL not kept:** two-view training is not the way to use SimCLR's features on ADNI. They are used as they are, and no
    network is trained from SimCLR with this loss. A code that also keeps what only one scan shows would need its own rules.
  - **DGM** is read by the same rule and reported. It does not change the next step, because FLAIR shows deep grey poorly
    (its boxes' components read .07), so a loss there would be no surprise.
- **The margin, against noise** (stage 252's 120 simulated runs, n = 1,019, read again here as three seeds against
  references that hold exactly as much). "Two of three seeds at .03 with intervals above zero" is called by chance in 0% of
  runs against two such references and in 4% against one. One seed that truly reads .05 more clears both in 73% of runs,
  .07 more in 95%.
- **Gates** (any failure stops the job with no verdict).
  - G1: stage 156's 1,019 people and targets rebuild exactly.
  - G2: within .002, the T1 components and stage 218's codes reproduce stage 235's corrected reads, and SimCLR's averaged
    4 mm features reproduce stage 252's (VENT, MTL, DGM).
  - G3: the 1 mm and 2 mm banks hold the same people in the same order, and stage 190's alignment check passes for T1 and
    FLAIR.
  - G4: the cluster runs the PC's SimCLR: the weights' sha256, and its features for a fixed synthetic volume within 1e-3 of
    their spread.
  - G5: every number is finite; no head saw a person it is read on; every head matches held-back people across the two
    scans at least ten times above chance; and in every seed the code reads VENT's raw measures at .50 or more (stage
    218's read .66).
- **Described, not ruled.**
  - **What the loss costs or adds:** the code minus its own input features (their 64 components, T1). It "adds" if it reads
    .03 more in two of three seeds with intervals above zero.
  - **Is it SimCLR or the new head?** The same training with each box's own 2 mm voxels (128 components per scan) in place
    of SimCLR's channels.
  - **What the strict split costs:** heads trained as stage 218's codes were, on the bank's training people.
  - **What the training does (added 19:34 after the trial, before any ADNI code ran):** the same heads before any training.
  - **FLAIR:** SimCLR's FLAIR features and the FLAIR-side code.
  - VENT, the boxes chosen, and each head's stopping step, held-back loss and match rate.
- **The stand-in test must show, before any ADNI run:**
  - a signal that both scans show is kept, and the rule says so; the same signal in T1 alone is lost, and the rule says so
    (narrowed 19:34 after the trial: in T1 alone, the features' lead over the T1 components is lost, not the whole signal);
  - the codes of a fold do not change when that fold's people are altered;
  - each gate stops the job.
- **Expectation** (before any result, low confidence).
  - **MTL kept** (about 2 in 3): the code reads within .03 of the features. **DGM kept** less likely (about 2 in 5).
  - On the scan's own voxels the same training reads about what stage 218's codes do.
- **Plain explanations, named first.**
  - **If MTL is not kept:** FLAIR may not show it (then SimCLR's FLAIR features read it poorly), or a head may learn too
    little from 1,200 people (then the trained code also falls short where both scans show the anatomy; the made-up-scan
    trial below speaks to this).
  - **If it is kept:** the lead may be the new head's rather than SimCLR's. The run on the scan's own voxels shows it.
- **Limits** (before any result).
  - The network is frozen. "Not kept" says nothing about training it with another loss.
  - Stage 218's codes come from another encoder, training length and stopping rule, so a gain over them credits the whole
    new route, not SimCLR alone.
  - FLAIR and T1 were registered apart (median offset 1.4 mm, 10% of people over 4 mm; stage 224). Box averages hardly feel
    it (stage 227), but it can only lower what the two scans share.
  - Stage 254 asks whether this readout understates what features hold. If it says so, this stage is read again with the
    repaired readout, all sides alike.
  - **"Kept" does not prove that FLAIR shows the anatomy** (added 19:34 after the trial). A head with units to spare keeps part
    of what only T1 shows. The untrained heads say how much of a read needed no training.
- **Run and data.** One Run:ai job (`burden-s256`, 1 GPU of any type, 16–32 CPU cores, 64–128 GB). The user's "once you have
  built and prepared the run, submit it" covers this one submission, after the tests and the dry run pass. Features and
  codes are per person and stay on the cluster (`adni/stage256/`). Only `score.json`, `rules.txt` and the log come back,
  each checked for subject IDs. Files: `causal/stage256/` here; `stage256/` and `adni/stage256/` in the cluster checkout.

### Trial of the head (17 Dec 18:38 to 19:26; made-up scans only, no ADNI data; `pilot/`)

- **Question:** which small head keeps what SimCLR's box averages hold, with about as many people as ADNI has?
- **Made-up people:** 1,300, from the public MNI tissue maps, each with one random smooth bending of the anatomy. Each has a
  T1-like and a FLAIR-like scan, with their own 1 mm shift, brightness field and noise. Both went through the frozen
  SimCLR encoder. 900 people train a head, 100 stop it, and 300 new ones are read.
- **Read:** how well the T1-side code tells each box's own local size (R², mean of 66 boxes).

| Head (step size) | held-back loss | match rate (chance .01) | reads local size |
| --- | --- | --- | --- |
| one network shared by all boxes (.0001) | 2.49 | .72 | .681 |
| the same (.001) | 2.35 | .74 | .675 |
| the same (.001, weight decay .1) | 2.29 | .75 | .677 |
| **one linear map per box (.001)** | **1.72** | **.86** | **.725** |
| the same (.001, weight decay .1) | 1.73 | .85 | .726 |
| one two-layer network per box (.001) | 2.96 | .64 | .649 |
| the same (.001, weight decay .1) | 2.91 | .65 | .652 |
| *for scale:* SimCLR's 64 / 32 components | – | – | .748 / .716 |
| *for scale:* the linear map, untrained | – | – | .619 |

- **Choice:** the linear map at .001 without weight decay, by the lowest held-back loss. The loss was lowest at step 2,500
  and then rose, so training ends 1,000 steps after its lowest point.
- **What it shows:** where both scans show the anatomy, 900 people are enough for a linear head to keep nearly all that 64
  components hold (.725 against .748).
- **What it warns of** (`pilot/leftover.py`, made-up features). Trained heads keep what both scans show (.99 before and
  after). They drop what only T1 shows when the scans share plenty: with 16 shared patterns its read falls from .99 to
  .03. With 8 it falls to .46, with 4 to .68, because training stops early when there is little to match. Hence the two
  additions above (untrained heads, and what "kept" does not prove). Neither changes rule R256.

### Built and tested (17 Dec 18:43 to 20:11; no ADNI data on the PC, none read on the cluster)

- **Files:** `heads256.py` (the heads and their training, sha 42bdd39df75f), `score256.py` (gates, features, readouts, rule,
  report, 11c08e8e4a10), `job_s256.sh`, `submit_s256.sh` (`DRY=1` checks only), `wait_s256.sh`, `test_score256.py` with
  `run_test256.sh`, and `read256.py` (recomputes the verdict without the scorer). The window, boxes, networks and readers
  are stage 252's, unchanged.
- **Basics** (`test_basics.log`): the rule at its thresholds; the heads' loss is stage 213's, value and gradient; with one
  code for every fold the cross-fitted reader is stage 235's; altering a fold's people changes nothing in its head. On
  features whose scans share plenty, trained heads keep what both show (.99) and drop what only T1 shows (.92 untrained,
  .18 trained).
- **End to end** (`test_mixed.log`; 1,019 stand-in people, 4 boxes, a random network for SimCLR):

| Stand-in read | T1 components | features | untrained heads | two-view code | R256 |
| --- | --- | --- | --- | --- | --- |
| MTL: both scans show it | −.01 | .64 | .60 to .62 | .66 | kept, 3 of 3 |
| DGM: only T1 shows it | .55 | .64 | .59 to .62 | .33 to .36 | not kept, 0 of 3 |

- **Gates:** each of nine spoilt inputs stops the job with no verdict: another network, people out of order, FLAIR moved by a
  voxel, a missing person, three altered published reads, FLAIR scans handed to other people (match rate .9 times
  chance), and ventricle measures replaced by noise.
- **Two stand-in faults fixed on the way, neither in the job's code:** a threshold of mine was too tight (T1-only content
  under .15; it reads .18, and the test now compares with untrained heads), and the first stand-in T1 scans showed the
  ventricle pattern too faintly for gate G5.

### Submitted (17 Dec 20:10)

- The dry run passed (modules, inputs and weights identical on the cluster; no earlier stage 256 job, result or log), then
  `submit_s256.sh` copied the three files above and submitted `burden-s256` (1 GPU of any type, 16–32 CPU cores, 64–128 GB).
  This uses the user's one OK; a resubmission needs a new one. `wait_s256.sh` watches it every 5 minutes.

### Stage 256 read (17 Dec 23:33 to 23:41; `run/score.json`, `run/rules.txt`, `run/logs/stage256.log`)

- **The job** waited for CPU cores from 20:10 to 22:15, then ran until 23:29 on one V100 (4,453 s).
- **Gates pass.** G1. G2: the T1 components and stage 218's codes within 1.7e-15 of stage 235's reads, SimCLR's averaged
  features within 2.4e-8 of stage 252's. G3: alignment r 1.0000 (a one-voxel shift gives .956 at most). G4: the weights' sha256, and
  the fixed volume's features within 1.4e-5 of their spread. G5: every head matches held-back people at least 91 times above chance
  (62 on voxels), raw VENT .63. `read256.py` recomputes the verdict from `score.json` without the scorer and agrees. No subject
  ID in any file that came back.
- **The log's line "stage 256 stops on a check" is false.** `job_s256.sh` looks for the word "stopped" anywhere in
  `score.json`, and each head's training record has a key of that name (the step at which its training ended). The report
  has no top-level `stopped`, every gate passed and the verdict is there. The script is left as submitted (sha
  2deec5dd9160). A later job should test the report's own key.
- **R256, with the readout these rules named (stage 235's): MTL kept, 3 of 3 seeds; DGM not kept, 0 of 3.**

  | own-part read, 1,019 people | MTL | DGM | VENT |
  |---|---|---|---|
  | T1 components | .100 | .140 | .171 |
  | stage 218's codes (seeds 42, 1, 2) | .114, .117, .114 | .115, .102, .099 | .229, .209, .189 |
  | SimCLR's features, T1 (the code's input) | .176 | .215 | .229 |
  | **the two-view code, T1 side** | **.183, .181, .179** | **.160, .164, .159** | .207, .207, .207 |
  | code − stage 218's code | +.069 [+.050, +.089], +.064 [+.043, +.085], +.065 [+.047, +.085] | +.044 [+.016, +.070], +.062 [+.037, +.087], +.060 [+.034, +.087] | −.022, −.002, +.018 |
  | code − T1 components | +.083 [+.062, +.106], +.081 [+.059, +.101], +.079 [+.057, +.101] | +.020 [−.004, +.046], +.024 [−.001, +.047], +.018 [−.007, +.045] | +.035, +.036, +.036 |

  - DGM fails on the T1 components only. It clears stage 218's codes in all three seeds.
  - The three seeds share features, people and folds. They differ in the heads' start and batch order, and in stage 218's
    seed. So "3 of 3" says the training is stable. It is not three independent samples.
- **Against the expectation.** MTL kept, the likelier call (2 in 3), and the code reads within .03 of its features (+.005). (Old reader only. Withdrawn for the repaired reader, 18 Dec: −.045; see "Re-read: the result".)
  DGM not kept, the likelier call (3 in 5). **The third line failed:** on the box's own voxels this training reads far
  below stage 218's codes (MTL .034 to .038 against .114 to .117), not "about what they do".
- **Described, not ruled** (three seeds; intervals in `run/rules.txt`).

  | | MTL | DGM | VENT |
  |---|---|---|---|
  | code − its input features | +.007, +.005, +.003 (intervals span zero) | −.055, −.051, −.056 (below zero) | −.022, −.022, −.022 (below zero) |
  | code − an untrained head's | +.022, +.022, +.031 (above zero) | +.063, +.038, +.065 (above zero) | +.022, +.036, +.025 (above zero) |
  | untrained heads | .161, .159, .148 | .097, .126, .094 | .184, .171, .182 |
  | the same training on the box's voxels | .034, .038, .036 | .083, .076, .083 | .169, .153, .161 |
  | heads trained on the bank's training people − the code | +.005, +.001, +.006 | +.009, −.006, +.007 | +.009, −.005, +.004 |
  | SimCLR's FLAIR features | .093 | .101 | .191 |
  | the FLAIR-side code | .107, .108, .104 | .097, .106, .093 | .192, .188, .190 |

  - **The gain is the features', not the two-view training's.** On MTL the code reads what its input reads (+.005). (Old reader only. Withdrawn for the repaired reader, 18 Dec: the code reads .045 less; see "Re-read: the result".) An
    untrained map to 32 units already reads .148 to .161, and training adds .02 to .03. The same head and loss on the box's
    own voxels read .036.
  - **The plain explanation named first for "kept" ("the lead may be the new head's") is ruled out** by that voxel run.
  - **The training costs DGM and a little VENT:** .055 of the features' .215, and .022 of .229.
  - **The limit written at 19:34 applies: much of what is "kept" is T1's own.** The T1 side of the code reads MTL .179 to
    .183, the FLAIR side .104 to .108 (.073 to .076 less; no interval was computed). A code that held only what both scans
    show would read about alike from either side. The heads have units to spare and stop early (lowest held-back loss at
    step 2,200 to 3,100 of 10,000), as in the trial. FLAIR's own features read MTL .093, and training lifts the FLAIR side
    by .011 to .015.
  - **The strict split costs nothing:** heads that saw four fifths of the scored people read within .009 of the
    cross-fitted ones.
  - Heads: held-back loss 2.99 to 3.07, match rate .67 to .70 (chance .007); on voxels 5.00 to 5.09 and .46 to .50. Boxes
    chosen: MTL box 214 by every family but the voxel code; DGM box 121 (T1 components, features) or 028 (the codes).
- **What follows, by the rules; the user decides each.** MTL kept: the two-view code on SimCLR's features is proposed as the
  study's ADNI box code, and training SimCLR itself with the two-view loss can be proposed, with its own rules.
- **Both wait for the re-read below, and this verdict is not quoted until then.** (Read again 18 Dec: both verdicts stand; see "Re-read: the result".) Stage 254 (read 21:22 by session 28783079,
  after this job was submitted) found that this readout understates box reads: with its repaired reader the T1 box reads
  MTL .160 and DGM .179, against .107 and .144 (stage 227's 1,014 people). This verdict's bar is the T1 box at .100. The
  limit written at 18:42 says what happens then: the stage is read again with the repaired readout, all sides alike.
- **This session's view, beside the rule (not a ruling).** Whatever the re-read says for MTL, the described lines give the
  second proposal no support: on frozen features the two-view loss added nothing on MTL and lost a quarter of DGM. ("Added nothing on MTL" is the old reader's. With the repaired reader the code reads .045 below its features: 18 Dec.) If the
  features are what reads well, they can be used as they are (128 channels a box, or their 64 components).

### Re-read with the repaired readout (fixed 17 Dec 23:40, after the read above and before any read of this stage's codes with a repaired reader)

- **Why:** the limit written at 18:42, and stage 254's R254a.
- **Reader:** stage 257's W, offered there for this stage (`causal/stage257/core257.py`: stage 254's reader with gammas up to
  .3; each measure takes its box, scaling, gamma and alpha on training folds). W reads every side. The old reader O reads
  the same codes in the same job, so a change can only come from the reader.
- **Nothing else changes.** The same 1,019 people, targets and folds. The features and heads kept on the cluster
  (`adni/stage256/`; nothing is trained again), each outer fold read on its own head's codes. Stage 218's codes and the T1
  components. Rule R256 as written: .03 above both, two of three seeds, paired intervals above zero (1,000 resamples,
  seed 256). The same "what follows".
- **Words** (stage 257's). A group's verdict **stands** if W gives the same word as O. It **changes clearly** if W gives
  the other word and, in the comparison that flipped, the shift (the gain under W minus the gain under O, paired over
  people) has an interval clear of zero in two of three seeds. Otherwise it **changes at the margin**: the verdict was
  never firm. It is **grid-limited** (not ruled) if W takes its largest gamma or alpha in more than a tenth of the fits of
  any representation the verdict uses, counting the measures that read above .02.
- **Gates** (any failure stops the job with no verdict): G1 and G3 as above; O reproduces this run's reads of the seven
  ruled representations within .002 (the kept features are half-precision, so not exactly); W held to O's settings
  equals O within 1e-6 on box 214; every number finite.
- **Described:** SimCLR's T1 features under W (the code minus its input features), and the FLAIR-side code.
- **Noise:** stage 257's pilot on made-up data at n = 1,019 (`causal/stage257/pilot/`). When nothing differs, W calls a
  32-unit code above 64 components in 3% of group verdicts, at a margin of .02 and two of three seeds. R256 asks .03,
  against two references.
- **Expectation** (before any such read; low confidence). MTL stands (about 3 in 5): the repair gave the T1 box .054, half
  from the settings and half from a box per measure, and the code should gain at least the second half. DGM stands as
  "not kept" (about 9 in 10).
- **Run:** one CPU job on Run:ai, no GPU. Not built. A submission needs the user's OK.

### Re-read, made precise before its code ran on any ADNI data (18 Dec 07:40; no re-read result exists)

The user said "Build and submit" on 18 Dec at about 07:17: one submission of the re-read. The 23:40 text left four
things open. They are fixed here. O's verdict is known (MTL 3 of 3 seeds, DGM 0 of 3); nothing is known under W.

- **Grid-limited** is tested by `core257.at_grid_end` as it stands (sha e73cb208a9ed), with stage 257's amendment A1. A
  representation is judged only when at least 20 of its fits (four measures over five folds) are of measures that read
  above .02. With fewer it is "not judged" and cannot make a group grid-limited. Only the seven ruled representations
  can (the T1 components, stage 218's three codes, this stage's three codes). The described ones show their shares.
- **Changes clearly**, as coded. A comparison "clears" as in R256: at least .03, interval above zero. A seed passes when
  both of its comparisons clear. The verdict changes clearly when W gives the other word and, in at least two of the
  three seeds, the seed's own pass changed the same way with a clear shift:
  - a pass lost: in any comparison that stopped clearing, the shift's interval is below zero;
  - a pass gained: in every comparison that started to clear, the shift's interval is above zero.
  A seed whose pass did not change does not count. A comparison that moves between "level" and "below" is no flip.
  A verdict that two of three seeds held and one of them loses can therefore only "change at the margin".
  This is stricter than `score257.both_needed` applied per seed, which would count both of those cases.
- **One more check in G3.** Each kept head's input means must be those of its own fold's fitting people (the median gap
  over scans, boxes and channels at most .001 SD). So no head is read on people it was fitted on. On made-up data a
  head's own people sit 9e-6 SD away, and another fold's or seed's people .014 SD or more.
- **The second half of the O gate.** O must also give the first job's verdict again, in the same words. The largest
  difference between O's gains and the first job's is recorded.
- **What is rebuilt and what is read back.** The T1 components and stage 218's codes are built again as the first job
  built them, so O should match to about 1e-15. SimCLR's features come from the kept half-precision file, so their
  components and the codes should match to about 1e-4 (a trial on made-up scans: the codes move by .03% to .15% of
  their spread).
- **The job's last check** reads the report's own top-level `stopped` key. The first job's script matched the word
  anywhere in the file and wrote a false "stops on a check" line.

### Re-read built and tested (18 Dec 07:17 to 08:03; no ADNI data on the PC, none read on the cluster)

- **Files.** `reread256.py` (the scorer, sha 5339b343d638), `test_reread256.py` with `run_test256w.sh`, `job_s256w.sh`,
  `submit_s256w.sh`, `wait_s256w.sh`, and `read256w.py` (re-checks a finished report without the scorer or the reader).
  Used unchanged: `core257.py` (e73cb208a9ed), `score257.py` (748f213df99b, its `Family`), `core254.py` (0bb232f0c30d),
  `score256.py` (11c08e8e4a10), `heads256.py` (42bdd39df75f). The job gets its own copies of stage 257's and 254's three
  files, so a later change there cannot reach a job that is still waiting.
- **What the job does.** Gates G3 and G1. It builds the T1 components and stage 218's codes again, takes SimCLR's
  features from the kept file, and makes each fold's codes from its kept head. O reads all 11 representations of the 256
  boxes first, and the O gate runs before W's longer pass. Then W reads them, the W gate runs on box 214, and R256 runs
  under both readers.
- **Test, part `basics`** (504 s; `test_w_basics.log`):
  - R256 and the four words at their thresholds, with the two cases that the stricter coding leaves out.
  - A cross-fitted code read fold by fold equals the plain read when every fold has one code, under O, W and W held to
    O's settings. A fold's code moves only its own held people. W held to O's settings is O.
  - The kept heads give the training run's codes again. From half-precision features the codes move by .03% of their
    spread.
  - Three made-up worlds at 1,019 people, two boxes, seven representations:

    | world | what is planted | reads, O → W | outcome |
    |---|---|---|---|
    | same | the code alone holds MTL; the T1 components hold DGM as well as the code | code MTL .179 → .204; T1 DGM .234 → .280, code DGM .106 → .130 | MTL kept, DGM not kept, both stand |
    | curved | the T1 components hold both groups as a curve only W reads; the code holds them plainly but weaker | T1 MTL −.001 → .315; code MTL .139 → .195 | kept under O, not kept under W: changes clearly, 3 seeds |
    | fine | one T1 component holds both groups as a wave too short for the grid | T1 MTL −.006 → .858, every fit at the largest gamma | grid-limited, not ruled |

- **Test, part `end`** (1,380 s; `test_w_end.log`). Stage 256's stand-in world (1,019 stand-in people, 4 boxes, a random
  network for SimCLR): the first job, then the re-read as a script on what that job kept.
  - O gives the first job's reads within 3.4e-4 and its gains within 3.4e-4. W held to O's settings equals O within
    5.0e-12. Both verdicts stand.
  - Ten spoilt inputs each stop the re-read with no reads and no verdict: a stopped first report; the banks' order; the
    kept features' people; a NaN in them; a short work table; another seed's heads; heads in another fold's order (.010
    and .020 SD off); altered head weights; a first-job read moved by .003; other first-job words.
  - On that stand-in the code reads MTL .019 to .021 above its input features under O and .000 under W. That is the
    reader's effect that stage 257's notes describe (a narrower code read better by O). It says nothing about ADNI.
- **`read256w.py`** agrees with the scorer on the stand-in report and on seven hand-made reports, one or more per word.
- **What the tests cannot show.** ADNI itself. The real subject list is built by stage 156's code as in the first job;
  the test builds it from the bank. The cluster's scikit-learn is 1.9.0 and the PC's 1.7.2 (stage 257's note); the O
  gate (the first job ran in the same image) and the W gate cover that.
- **Cost.** On the PC one representation of one box takes 1.8 s under O and 4.0 to 4.5 s under W on one core: about 5
  core-hours for everything, so about 40 to 60 minutes on 16 cluster cores. No GPU.

### Re-read submitted (18 Dec 08:05)

- The user's OK: "Build and submit" (18 Dec, about 07:17), for one submission.
- `submit_s256w.sh`: every check passed. Both test parts had passed on this code. On the cluster the first job's
  `score.json` is the PC's, the kept features and three head files exist, stage 257's reader is the PC's, and there was
  no earlier `burden-s256-w` job, result, log or code.
- Copied into the cluster's `stage256/` with checksums: `reread256.py` 5339b343d638, `job_s256w.sh` f91f937c2107,
  `core257.py` e73cb208a9ed, `score257.py` 748f213df99b, `core254.py` 0bb232f0c30d.
- `burden-s256-w`: 16 CPU cores, no GPU, 48 GB. Running on dgx1-b from 08:05:02. Modules as expected (scikit-learn
  1.9.0, torch 2.3.1).
- Output on the cluster: `adni/stage256/reread/score.json` and `rules.txt`, log `logs/stage256_reread.log`.
  `wait_s256w.sh` (PID in `run_w/wait.pid`) copies the two files and the log to `run_w/` after an ID check.
- Nothing was read from the cluster's results before this. No resubmission, deletion or commit without a new OK.

### Re-read: the result (18 Dec 09:57 to 10:06; `run_w/score.json`, `run_w/rules.txt`, `run_w/logs/stage256_reread.log`)

**Both verdicts stand under the repaired reader W: MTL kept, 3 of 3 seeds; DGM not kept, 0 of 3.** The old reader O gives
the same words in the same job. Nothing is grid-limited.

- **The job** ran on dgx1-b from 08:05 to 09:54 (6,524 s; O's pass 31 minutes, W's 70). My estimate was 40 to 60 minutes.
  The wait script could not read the job's state from 09:00 to 09:25 and carried on.
- **Gates pass.**
  - G3: alignment r 1.0000 (a one-voxel shift gives .956 at most). G1: 1,019 people. Every kept head's input means are
    its own fold's.
  - O gate: O gives the first job's reads of the seven ruled representations within 3.5e-5 (the described ones within
    6.2e-5), its gains within 3.5e-5, and its verdict in the same words. The limit was .002.
  - W gate: W held to O's settings equals O within 1.2e-7 on box 214, all 11 representations (limit 1e-6).
  - Every number is finite. `read256w.py` recomputes both verdicts and their words from the report and agrees. No subject
    ID in the three files that came back.
- **W's settings.** No fit takes gamma .1 or .3, or an alpha above 3, so the share at the grid's end is 0 for all 11
  representations and three groups. The commonest gamma is .01 (.001 or .0003 for SimCLR's features). For MTL, O took
  box 214 for all twelve measures. W takes it in 16 to 35 of 60 fits and another box (145, 184, 224, 085, 167) in most
  others.
- **Reads, O → W** (own parts, 1,019 people; seeds 42, 1, 2):

  | | MTL | DGM | VENT |
  |---|---|---|---|
  | T1 components | .100 → .152 | .140 → .169 | .171 → .358 |
  | stage 218's codes | .114, .117, .114 → .140, .140, .141 | .115, .102, .099 → .111, .123, .114 | .229, .209, .189 → .406, .402, .394 |
  | SimCLR's features, T1 (the code's input) | .176 → .269 | .215 → .242 | .229 → .423 |
  | **the two-view code, T1 side** | .183, .181, .179 → **.224, .225, .220** | .160, .164, .159 → **.189, .187, .184** | .207, .207, .207 → .397, .390, .397 |
  | the FLAIR-side code | .107, .108, .104 → .126, .128, .122 | .097, .106, .093 → .111, .121, .111 | .192, .188, .190 → .364, .363, .359 |

- **R256 under W** (gain with its paired 95% interval; seeds 42, 1, 2):

  | | MTL | DGM |
  |---|---|---|
  | code − stage 218's code | +.084 [+.065, +.103], +.085 [+.065, +.104], +.079 [+.059, +.098] | +.079 [+.055, +.102], +.064 [+.043, +.086], +.070 [+.046, +.095] |
  | code − T1 components | +.072 [+.053, +.091], +.073 [+.055, +.092], +.068 [+.049, +.088] | +.021 [−.004, +.044], +.019 [−.006, +.041], +.015 [−.011, +.038] |
  | shift (W − O), against stage 218's code | +.015 [−.005, +.034], +.021 [+.002, +.037], +.014 [−.005, +.029] | +.034 [+.011, +.056], +.002 [−.023, +.024], +.010 [−.012, +.032] |
  | shift (W − O), against the T1 components | −.011 [−.027, +.006], −.008 [−.025, +.009], −.011 [−.027, +.005] | +.001 [−.022, +.021], −.005 [−.030, +.017], −.003 [−.029, +.018] |

  - **MTL** clears both marks in every seed with room. Under W the smallest gain is .068 and the smallest lower end
    .049, against a margin of .03 and zero.
  - **DGM** fails on the T1 components only, as before (+.015 to +.021, intervals span zero). It clears stage 218's
    codes in all three seeds.
  - No seed's pass changed, so neither group has a seed with a clear change.
- **Against the expectation (17 Dec 23:40).** MTL stands, the likelier call (about 3 in 5). DGM stands, the likelier call
  (about 9 in 10). The sizes are about as reasoned: the repair gave the T1 components .052 on MTL and the code .041 to
  .044, so the code's lead over them fell by about .01.
- **Described, not ruled** (under W, seeds 42, 1, 2; under O in brackets):

  | | MTL | DGM | VENT |
  |---|---|---|---|
  | code − its input features | −.045 [−.058, −.032], −.044 [−.057, −.032], −.049 [−.063, −.037] (+.007, +.005, +.003) | −.053 [−.075, −.031], −.055 [−.076, −.033], −.058 [−.079, −.037] (−.055, −.051, −.056) | −.026 [−.043, −.010], −.033 [−.049, −.017], −.026 [−.041, −.011] (−.022, −.022, −.022) |
  | code, T1 side − FLAIR side | +.097 [+.080, +.116], +.097 [+.079, +.115], +.098 [+.081, +.115] (+.076, +.073, +.075) | +.078 [+.056, +.101], +.066 [+.042, +.090], +.072 [+.049, +.098] (+.062, +.058, +.066) | +.032 [+.013, +.053], +.027 [+.008, +.047], +.038 [+.017, +.060] (+.015, +.019, +.016) |
  | SimCLR's features − T1 components | +.117 [+.099, +.137] (+.076) | +.073 [+.045, +.098] (+.075) | +.065 [+.043, +.086] (+.058) |

  - **Under W the code reads less than the features it is made from, in every group and seed.** On MTL the old reader
    had them level (+.005). W puts the code .044 to .049 below, about a sixth of the features' .269.
  - **Where (per measure, no intervals).** In the cortex: seven of the eight entorhinal and parahippocampal measures read
    .03 to .09 less from the code in every seed. The hippocampus reads .00 to .04 less. One amygdala reads .01 to .05
    more, the other .01 less.
  - **Why the old reader did not show it (arithmetic on the per-measure reads).** O read all twelve measures from box
    214. That box's features read five of them at .00 to .13 (W, with a box per measure: .19 to .39), and on those five
    the code read .01 to .04 more than the features under O. That offset the parahippocampal measures, where the code
    already read .03 to .07 less under O.
  - **Not separated: the two-view training from the width.** The code has 32 units and its input is read on 64
    components. The features' 32 components and the untrained heads were not read with W. So this job cannot say
    whether any 32-unit summary of the features would lose as much.
  - **Much of what the code keeps is T1's own, now with intervals.** Its T1 side reads MTL .097 above its FLAIR side.
    The FLAIR side reads the four cortical thickness measures at .02 to .23, the T1 side at .13 to .38.
  - **SimCLR's lead over the T1 components grows on MTL** (+.076 to +.117) and holds on DGM and VENT. These are the 4 mm
    box averages that stage 252 only described. Its ruled feature sets are stage 257's V6, not read yet.
- **Withdrawn for the repaired reader** (marked where they stand in "Stage 256 read"): "the code reads within .03 of its
  features (+.005)", "On MTL the code reads what its input reads (+.005)" and, in this session's view there, "the
  two-view loss added nothing on MTL". Each holds for the old reader only.
- **What follows, by the rules; the user decides each.** MTL is kept under both readers. So the two-view code on SimCLR's
  features is proposed as the study's ADNI box code, and training SimCLR itself with the two-view loss can be proposed,
  with its own rules and this code as the mark to beat (under W: MTL .22, DGM .19).
- **This session's view, beside the rule (not a ruling).**
  - The code is the best two-view box code the study has: MTL .22 against stage 218's .14, DGM .19 against .11 to .12.
  - It is not the best box representation. The frozen features read more in every group (MTL .269, DGM .242, VENT
    .423).
  - The described lines still give the second proposal no support: on frozen features the two-view training kept the
    hippocampus and amygdala and lost cortex. A width control (the features' 32 components and the untrained heads,
    read with W) would say whether that loss is the training's. It needs a new CPU job and the user's OK.
- **Limits.**
  - Those written at 18:42 and 23:40. The three seeds share features, people and folds, so "3 of 3" is not three
    samples. Stage 218's codes come from another encoder and training, so the gain over them credits the whole new
    route.
  - The W gate's 1.2e-7 is larger than the stand-in's 5e-12. Stage 257 saw 3e-8 and 2.5e-7 on sets that passed, and
    proposes tied settings taken in another order as the cause (shown on made-up data). Not traced here: the gate
    passes, and a prediction moved by 1e-7 SD cannot move a read.
- **Not done.** Nothing is committed. The Run:ai jobs `burden-s256` and `burden-s256-w` and the kept files on the
  cluster are left as they are; deleting any of them needs the user's OK.

### Width control: is the code's shortfall against its features the two-view training's or the width's? (rules written 18 Dec 11:00, before any of its code and before any read of the 32 components, or of the untrained heads with W)

Asked "Build and submit one Run:ai CPU job that reads SimCLR's features at the code's width (32)?", the user said "Build
and submit" (18 Dec, about 10:55). That covers one submission, after the tests and the dry run pass.

- **What the result decides:** how the described line above is worded, and what this session proposes next for the
  two-view code: nothing, a wider head, or no training of SimCLR with this loss. R256's verdict and what follows from it
  do not change.
- **Why.** Under W the code (32 units) reads MTL .044 to .049 below its input features, which are read on 64 components.
  That job could not say whether the two-view training loses it or any 32-unit summary would.
- **Terms.**
  - **The 64:** the features' 64 components, as read so far (the leading components of a box's 128 channel averages,
    fitted on the bank's training people; `score252.components`).
  - **The 32:** the leading 32 of those same 64. No label and no training enters them.
  - **Untrained heads:** the first job's random maps to 32 units, before any training (seeds 42, 1, 2).
- **Read** by W and by O, on the same 1,019 people, targets and folds, from the kept features and heads: the 64, the
  32, the code (three seeds, each fold on its own head's codes) and the untrained heads (three seeds). Eight
  representations of the 256 boxes. Nothing is trained.
- **Rule R256b (one rule; under W; MTL and DGM alike).** Gains are paired over people, with 95% intervals from 1,000
  resamples (seed 256). "Below" means at least .03 lower with the interval below zero (R256's margin).
  - **The training's:** in at least two of the three seeds the code reads below the 32.
  - **The width's:** otherwise, if the 32 read below the 64.
  - **Not separated:** otherwise. Neither accounts for .03 on its own.
  - **Grid-limited (not ruled):** W takes its largest gamma or alpha in more than a tenth of the fits of the 64, the 32
    or a code (`core257.at_grid_end`, measures reading above .02).
  - The two gains add up to the known shortfall (.044 to .049 on MTL), so both cannot be "below".
  - **Amendment A1 (18 Dec; in the code at about 11:07, before anything of the control had run; recorded here at
    11:11, after three quick unit tests of the words, the 32 components and the untrained heads' rebuild, which read
    no world, and before any read, stand-in or ADNI): a fifth word, "no shortfall".** Read after "grid-limited" and
    before the others: when the code reads below the 64 in fewer than two of the three seeds
    (the same "below"), there is nothing to attribute, and nothing new is proposed. Reason: in the stand-in world of
    the end-to-end test the code does not read below its features on MTL, and "not separated" would be the wrong word
    there. It cannot change ADNI's word unless gate GR fails: the re-read found the code below the 64 in all three
    seeds for MTL and for DGM (highs of the intervals -.032 or lower), and GR holds the control to those gains within
    .002.
- **What follows (fixed now; the user decides each).**
  - **MTL, the training's:** two-view training on these features drops anatomy that 32 plain components keep. This
    session does not propose training SimCLR itself with this loss. A code that also keeps what one scan alone shows
    would need its own rules.
  - **MTL, the width's:** 32 units are too few for these features. A wider head (64 units; heads only) can be proposed,
    with its own rules. The shortfall is not charged to the two-view training.
  - **MTL, not separated:** the line stays "the code reads .045 below its features, not attributed". Nothing new is
    proposed.
  - DGM is read by the same rule and reported. It does not change the next step.
- **Described, not ruled:** the code minus the untrained head, and the untrained head minus the 32 (what training changed
  from its start, and a random 32 against the leading 32); every comparison under O; VENT; per-measure reads; W's
  settings and boxes.
- **Gates** (any failure stops the job with no reads and no verdict).
  - G1 and G3 as in the re-read, with its check that every kept head's input means are its own fold's.
  - GW, checked first: W held to O's settings equals O within 1e-6 on box 214, for all eight representations.
  - GR: O and W give the re-read's reads of the 64 and of the three codes again, within .002.
  - GU: O gives the first job's reads of the three untrained heads again, within .002. They are rebuilt on CPU from the
    kept half-precision features; the first job made them on a GPU from full precision.
  - Every number is finite; no ID-like string in the report.
- **The margin, against noise.** In the re-read the interval of the code minus the 64 was .013 either side on MTL. Stage
  257's pilot at n = 1,019: when nothing differs, W calls a 32-unit code above 64 components in 3% of group verdicts at
  a margin of .02; here both sides of the rule's first line are 32 wide. The stand-in test must show each of the three
  words on made-up boxes at 1,019 people before any ADNI run.
- **Expectation** (before any result; low confidence). The training's, about 2 in 5; not separated, about 1 in 3; the
  width's, about 1 in 4. On made-up scans (the trial) 32 components read a twentieth less than 64. The same share here
  is .013 of .269, which would leave .03 to the training. But the loss sits in cortical thickness, which may live in
  small components. The untrained heads read below the 32 (a random 32 keeps less than the leading 32).
- **Plain explanations, named first.**
  - **If the training's:** the loss drops what FLAIR does not show (its side reads the thickness measures at .02 to
    .23), or the heads learn too little from about 1,200 people. The code against the untrained head tells them
    apart in part: a code below its untrained start means training removed it.
  - **If the width's:** nothing here is special to two-view training.
- **Limits** (before any result).
  - The 32 are one plain summary: the leading components of centred channels. Another 32 could read differently.
  - The code is read on heads that never saw the held people; the components are fitted on the bank's training people,
    labels unseen. With the old reader the strict split cost the code .001 to .006 on MTL.
  - The untrained heads are the first job's: the starting maps of its same-split heads, standardized on the bank's
    training people. They are not the cross-fitted heads' own starts.
  - The three seeds share features, people and folds.
  - A GW failure on a new representation would stop the job with nothing read. Stage 257 traced such failures to tied
    settings taken in another order (128-wide sets; shown on made-up data). A rerun would need the user's OK.
  - (Added 18 Dec 11:43, before any ADNI run.) GU could fail without anything being wrong with the rule's own reads. The
    first job made the untrained heads from full-precision box features; the control rebuilds them from the kept
    half-precision ones, and standardizes on those. A channel that barely varies across people can be moved by the
    rounding by more than its spread. The re-read's kept heads gave the first job's reads again within .00006 from the
    same kept features, so the risk looks small. GU stays a hard stop: a failure stops the job after the old reader's
    pass (about half an hour in) with nothing read, and a rerun would need the user's OK.
- **Run and data.** One Run:ai CPU job (`burden-s256-c`, 16 cores, no GPU), about 80 minutes by the re-read's timings.
  It uses the reader files the re-read used (`core257.py` e73cb208a9ed, `score257.py` 748f213df99b, `core254.py`
  0bb232f0c30d, already in the cluster's `stage256/`). Per-person data stays on the cluster. Only `score.json`,
  `rules.txt` and the log come back, each checked for subject IDs.

### Width control: built and tested (18 Dec 12:22; before the submission; nothing read on ADNI)

- **Code** (sha256, first 12): `width256.py` 317f8e9e958e (the scorer), `job_s256c.sh` f9df9c50d24e, `submit_s256c.sh`
  14550d57bfd8, `wait_s256c.sh` 15a43e35b9ac, `read256c.py` 2b82657dfd24 (an independent re-check of a finished
  report), `test_width256.py` 256d122373cf, `run_test256c.sh` 96966106d120. Reused unchanged: `reread256.py`
  5339b343d638, `score256.py` 11c08e8e4a10, `heads256.py` 42bdd39df75f.
- **The reader is pinned.** `core257.py` e73cb208a9ed, `score257.py` 748f213df99b and `core254.py` 0bb232f0c30d in
  this folder are the versions the re-read ran with, as the cluster's `stage256/` holds them. Stage 257's own files
  changed at about 11:00 (its amendment A4); the control does not use them.
- **Tests on made-up data** (no ADNI data; both pass on this code).
  - `basics` (12:05, 937 s). The rule's five words at their thresholds. The 32 are the leading 32 of the 64. The
    untrained heads rebuilt on the CPU from half-precision features move by .0003 of their spread. Four made-up worlds
    at 1,019 people, two boxes, eight representations, both readers; gains under W, MTL / DGM:

    | made-up world | code minus the 32 | the 32 minus the 64 | code minus the 64 | word (both groups) |
    |---|---|---|---|---|
    | the code holds the groups noisily | -.185 to -.210 / -.188 to -.199 | +.001 / +.001 | -.183 to -.209 / -.187 to -.197 | the training's |
    | half of each group past the 32nd component | -.002 to .000 / .000 to +.002 | -.165 / -.143 | -.165 to -.168 / -.142 to -.143 | the width's |
    | a little of each | -.016 to -.023 / -.017 to -.021 | -.022 / -.024 | -.039 to -.046 / -.040 to -.045 | not separated |
    | the code holds what the 64 hold | -.003 to -.004 / -.001 to .000 | +.001 / +.001 | -.001 to -.002 / .000 to +.002 | no shortfall |

  - The first `basics` run (11:12 to 11:26) failed on the third world: at my first-guess sizes the code read .025 to
    .033 below the 32 on MTL, and the rule said "the training's" there, correctly for those numbers. The made-up world
    was resized (one value per group; `Q_SPLIT`, `NOISE_SPLIT`); neither the rule nor `width256.py` changed.
  - `end` (11:12 to 12:22, 4,183 s on a busy PC): `test_score256`'s mixed world (1,019 stand-in people, 4 boxes), its
    first job, its re-read, then the control as a script. The words are the ones written in the test before the run:
    DGM the training's (the code reads .30 to .33 below the 32 in every seed; the 32 against the 64 -.001), MTL no
    shortfall (the code against the 64: -.001, +.001, -.001). W held to O's settings equals O within 5.4e-12 on all
    eight representations; O and W give the stand-in re-read's reads and gains again exactly.
  - The rebuilt untrained heads give the first job's MTL and DGM reads again within .00004. The largest gap, .0009,
    is one seed's VENT read, which is about zero in that world (nothing there shows VENT, so the box choice is a near
    tie). On ADNI the untrained heads read VENT at .17 to .18.
  - Twelve spoilt inputs each stop the control with no reads and no verdict: a stopped earlier report; an earlier
    report without the untrained heads; the banks' people in another order; the kept features' ids swapped; a
    non-finite feature; a short work table; another seed's heads (input means off by .01 SD); altered head weights
    (GR, O); the re-read's O read of the 64 moved by .003 (GR, O); the first job's read of an untrained head moved by
    .003 (GU); the re-read's W read of a code moved by .003 (GR, W); the re-read's gain moved by .003 (GR, gains).
  - `read256c.py`, tried on a copy of the stand-in's three reports: its recomputed words, gains and gates agree with
    the report.
- **Not covered by the stand-in tests:** the cluster's way of rebuilding stage 156's people (`score179.subjects_156`).
  The control calls it with the arguments the re-read's job passed three hours earlier, and its G3 and G1 blocks are
  the re-read's line for line apart from two added checks (the features have more than 64 channels; the people equal
  the re-read's too).
- **Dry run** (`DRY=1 bash submit_s256c.sh`, 12:22): every check passes. The cluster's `stage256/` code, both earlier
  `score.json` files, stage 212's boxes and the modules the control imports equal the PC's; every input exists; there
  is no `burden-s256-c` job, width result, log or code yet.
- **If the pod is moved while it runs** (the scheduler has done this to other jobs): the job starts over and writes
  over its own unfinished report. It never writes over a finished or stopped one. The log is appended, so both starts
  stay visible.

### Width control: submitted (18 Dec 12:22)

- The user's "Build and submit" (about 10:55) and "Continue" (11:40, after a pause in this session) cover this one
  submission. `submit_s256c.sh` at 12:22:49: every check passed; it copied `width256.py` (317f8e9e958e) and
  `job_s256c.sh` (f9df9c50d24e) into the cluster's `stage256/` with their checksums checked, and submitted
  `burden-s256-c` (16 CPU cores, 48 to 96 GB, no GPU).
- The job started at 12:23:06 on dgx1-b (the re-read's node): 80 CPUs visible, 16 workers, modules as expected
  (scikit-learn 1.9.0, torch 2.3.1). Log on the cluster: `logs/stage256_width.log`. Result there:
  `adni/stage256/width/`.
- `wait_s256c.sh` watches it from the PC every 5 minutes (PID in `run_c/wait.pid`, lines in `run_c/wait.log`). When
  the log says DONE it copies back `score.json`, `rules.txt` and the log into `run_c/`, each checked for subject IDs.
- Expected: about 85 minutes (old reader about 23 minutes, W about 51, plus the gates), so about 13:50.
- To read it: `python read256c.py run_c/score.json`, then `run_c/rules.txt` and the log. If a gate stopped the job,
  the gate is not changed and a rerun needs the user's OK.
- No resubmission, deletion or commit without a new OK.

### Width control: the result (18 Dec 13:13 to 13:17; `run_c/score.json`, `run_c/rules.txt`, `run_c/logs/stage256_width.log`)

- **The job.** `burden-s256-c` on dgx1-b, 12:23:06 to 13:12:10 (2,936 s; old reader's pass 14 minutes, W's 28), one
  start, Completed. `wait_s256c.sh` copied the three files back at 13:13. They equal the cluster's (`score.json`
  3b06a6146f82, `rules.txt` e3236dccb4f5, log 23f0708857d7) and hold no subject ID. `read256c.py` recomputes both
  words, every gain and the gates from the report and the two earlier reports on the PC: it agrees (exit 0).
- **Gates: all pass.** G3: alignment r 1.0000 (best one-voxel shift .956 / .942), 256 boxes, kept features for the
  bank's 1,552 people. G1: 1,019 people, base check 3.3e-12. Every kept head's input means are its own fold's. GW: W
  held to O's settings equals O within 1.2e-07 on box 214, all eight representations (limit 1e-06). GR: O and W give
  the re-read's reads of the 64 and of the three codes again exactly, and the code minus the 64 with its intervals. GU:
  O gives the first job's reads of the three untrained heads again within .00004 (limit .002). All 1,357 numbers finite.
- **W's settings.** No fit at the grid's end in any representation (gamma .1 or .3 never taken; .03 in at most 30% of
  one untrained head's DGM fits). The 64 take gamma .001 most often on MTL; the 32 and the codes .01.
- **Reads, O -> W** (own parts; MTL / DGM / VENT):

  | representation | MTL | DGM | VENT |
  |---|---|---|---|
  | SimCLR features, 64 components | .176 -> .269 | .215 -> .242 | .229 -> .423 |
  | SimCLR features, 32 components | .184 -> .239 | .159 -> .188 | .205 -> .387 |
  | code (T1 side), seeds 42, 1, 2 | .183, .181, .179 -> .224, .225, .220 | .160, .164, .159 -> .189, .187, .184 | .207 each -> .397, .390, .397 |
  | untrained head, seeds 42, 1, 2 | .161, .159, .148 -> .202, .181, .176 | .097, .126, .094 -> .134, .138, .109 | .184, .171, .182 -> .342, .306, .305 |

- **Rule R256b under W (margin .03; paired 95% intervals, 1,000 resamples, seed 256).**
  - **MTL: NOT SEPARATED.** The code reads below the 64 in 3 of 3 seeds (-.045, -.044, -.049, as in the re-read).
    The code minus the 32: -.015 [-.028, -.003], -.014 [-.026, -.002], -.019 [-.032, -.006]: level in every seed
    (short of .03; each interval is below zero). The 32 minus the 64: -.0297 [-.038, -.023]: level.
  - **MTL's word hangs on .0003.** The 32 read .0297 below the 64 and the rule needs .03. The rule is read as written:
    not separated. In plain numbers about two thirds of MTL's shortfall goes with the width and about one third stays
    between the code and 32 plain components; neither part alone reaches the margin.
  - **DGM: THE WIDTH'S.** The code reads below the 64 in 3 of 3 seeds (-.053, -.055, -.058). The code minus the 32:
    +.001 [-.022, +.028], -.001 [-.024, +.026], -.004 [-.027, +.021]: level. The 32 minus the 64: -.054
    [-.069, -.040]: below. At 32 units the code reads DGM as 32 plain components do; the whole shortfall is the width.
- **Described, not ruled.**
  - **VENT** goes as DGM: the code minus the 32 +.010, +.003, +.009 (intervals span zero); the 32 minus the 64 -.036
    [-.045, -.026].
  - **The code reads above its untrained start on every group** (W): MTL +.022 [+.007, +.036], +.044, +.044; DGM
    +.055, +.050, +.074; VENT +.054, +.084, +.091; every interval above zero. So training did not remove anatomy from
    the head's start; it added. (One of the two plain explanations named for "the training's" asked exactly this.)
  - **An untrained head reads below the 32** (W): MTL -.037, -.058, -.063; DGM -.054, -.050, -.079; VENT -.045, -.081,
    -.082; every interval below zero. A random 32 keeps less than the leading 32, as expected.
  - **Under the old reader O** the same comparisons read: the 32 minus the 64 MTL +.008 [-.002, +.018], DGM -.056
    [-.080, -.032]; the code minus the 32 MTL -.001, -.003, -.005, DGM +.001, +.005, -.001. O gives DGM the same word.
    On MTL O sees no shortfall at all (it reads 64 components too low, as stage 257 showed).
  - **Boxes.** W takes the same boxes for the 64, the 32 and the codes: box 214 in 33 to 35 of MTL's 60 fits (then 184,
    145, 224); box 028 in 16 to 18 of DGM's 40 (then 123, 121).
- **Per measure under W** (no intervals; means of the three seeds for the code).
  - **What the 32 lose against the 64.** MTL: eleven of twelve measures read lower. Right parahippocampal thickness
    loses most (.392 to .296); right entorhinal volume and thickness .038 each; the hippocampi .026 and .029; the rest
    .013 to .024; left entorhinal volume +.005. DGM: caudate most (.210 to .120 left, .251 to .151 right), putamen .066
    and .043, pallidum .054 and .033, thalamus +.013 and -.013.
  - **What the code still lacks against the 32 on MTL.** It sits in entorhinal and parahippocampal cortex: seven of
    eight cortex measures read .010 to .047 lower (parahippocampal volume -.042 and -.041, left thickness -.047,
    entorhinal thickness -.030 and -.034); right parahippocampal thickness +.008. Hippocampus and amygdala read level or
    higher (+.002 to +.010; left amygdala +.047). On DGM the differences are mixed and cancel (left thalamus -.040, left
    caudate +.042, right caudate -.031, the rest within .021).
- **Against the 11:00 expectation.** The training's was called most likely (about 2 in 5), not separated about 1 in 3,
  the width's about 1 in 4. MTL came out not separated. The reasoning behind the first call was wrong: it took 32
  components to read a twentieth less than 64 (the made-up trial); on ADNI they read a ninth less on MTL (.030 of
  .269) and more than a fifth less on DGM (.054 of .242). The caveat written beside it (the loss sits in cortical
  measures, which may live in small components) was the part that held. The untrained heads read below the 32, as
  expected.
- **What follows, by the rule (fixed at 11:00).** MTL is not separated: the line stays "the code reads .045 below its
  features, not attributed", and nothing new is proposed. DGM's word is reported only. R256's verdict (MTL kept, DGM
  not kept) and its two proposals do not change; the user decides each.
- **This session's view (post-hoc; not the rule's).**
  - The worry that led to the control was that two-view training drops anatomy its input holds. At equal width the
    reads do not show that on DGM or VENT (the code equals 32 plain components), and on MTL the gap is small (.014 to
    .019, in entorhinal and parahippocampal cortex).
  - The other side of the same numbers: on these FreeSurfer reads the 32-unit two-view code is no better than 32 plain
    components of the frozen features, and 64 plain components read more (MTL +.045, DGM +.055, VENT +.03 over the
    code). What the code has over stage 218's code comes from SimCLR's features.
  - FreeSurfer measures T1 anatomy. These reads cannot show what a two-view code holds that T1 components do not.
- **Limits.**
  - The 32 are one plain summary (the leading components of centred channels). Another 32 could read differently.
  - The code is read on heads that never saw the held people; the components are fitted on the bank's training people,
    labels unseen. With the old reader that strict split cost the code .001 to .006 on MTL, which is up to a third of
    the .014 to .019 found here. It would not move DGM's word.
  - MTL's word sits .0003 from "the width's". One rule, one margin, read once; the margin was R256's.
  - The three seeds share features, people and folds. Per-measure lines have no intervals.
- **Not done.** No wider head was trained (the rule proposes it only if MTL is the width's). Nothing was resubmitted,
  deleted or committed. The Run:ai jobs `burden-s256`, `burden-s256-w` and `burden-s256-c` and their files on the
  cluster are left as they are.

### Decision: the code is the study's ADNI box code (the user, 18 Dec 13:20: "Adopt it"; recorded 13:22)

- **The question and the answer.** After the width control's report this session asked: "Adopt the two-view code on
  SimCLR's features as the study's ADNI box code?", and suggested adopting it and describing it as standing on SimCLR's
  features. The user answered "Adopt it". This is R256's first proposal, taken.
- **What is adopted.** Frozen OpenMind SimCLR (ResEnc-L): its 128 channels at 4 mm, averaged over each of stage 212's
  256 boxes, for T1 and for FLAIR. One linear map per box and scan to 32 units (`heads256.Head`), trained with stage
  213's InfoNCE between a person's two scans. Seeds 42, 1, 2. No FreeSurfer, stretch map or warp is used to make it.
- **How to describe it** (reader W, 1,019 people; the readings above).
  - R256: MTL kept (.220 to .225; +.08 over stage 218's codes, +.07 over the boxes' T1 components); DGM not kept.
  - It stands on SimCLR's features. On FreeSurfer (T1) reads it is no better than 32 plain components of those
    features (equal on DGM and VENT, .014 to .019 less on MTL), and 64 plain components read more (MTL .269, DGM .242,
    VENT .423). Its gain over stage 218's code comes from the features.
  - Its T1 side reads MTL .097 above its FLAIR side, so much of what it keeps is T1's own.
- **What exists on the cluster** (`adni/stage256/`): `simclr_box_features.npz` (2 scans x 256 boxes x 1,552 people x
  128 channels, half precision) and `heads_s42.pt`, `heads_s1.pt`, `heads_s2.pt` (five cross-fitted heads each:
  weights, input means and SDs). `reread256.codes_of(features, states, row)` gives each of the 1,019 scored people's
  code from the head that never saw them.
- **What does not exist yet: an export in stage 218's form** (`{split}_ids`, `{split}_t1`, `{split}_flair` for all
  1,552 people, from heads fitted on the bank's 1,121 training people). A stage that fits on the training people and
  reads on held-out people needs it. The first job trained such same-split heads (old reader: MTL .188, .182, .185,
  within .001 to .006 of the cross-fitted code; DGM .169, .158, .166) but did not keep them. Making the export is one
  small job on the cluster from the kept features; it needs the user's OK.
- **Not decided.** Training SimCLR itself with the two-view loss (R256 allows proposing it; the user decides).
- **Not changed by this.** Stage 218's codes and every stage read on them stay as they are.

### Export of the adopted code: rules (18 Dec 13:37, before any code of the export and before any of its numbers)

The user at 13:25: "Build and submit", to this session's question "Build and submit one Run:ai job that exports the
adopted code for all 1,552 people?". One submission is covered: `burden-s256-x`, a CPU job (no GPU).

- **What is made.** For each seed (42, 1, 2), one head trained exactly as the first job trained its "same-split" heads:
  `heads256.train`, unchanged, fitted on the bank's 1,121 training people, stopped on its 275 validation people; the 156
  test people are never used. Input: the kept box features (`adni/stage256/simclr_box_features.npz`, half precision).
  - Two differences from the first job's same-split heads, which were read but not kept: those were trained on a V100
    from the full-precision features. Here the starting weights are the same (same seed), the order of batches is not
    (the CPU's random stream), and the features are rounded to half precision. So these are new trainings of the adopted
    recipe, not copies.
  - Written on the cluster only (per-subject data): `adni/stage256/exports/s{seed}.npz` in stage 218's form
    (`{split}_ids`, `{split}_t1`, `{split}_flair`: people x 256 boxes x 32 units, float32; `meta`), and
    `adni/stage256/exports/head_s{seed}.pt` (weights, input means and SDs), with which new people can be coded.
  - The files carry the prefix `pending_` until the rule accepts them. A stop or a "not accepted" leaves them under
    `pending_` names, which no stage loads.
- **Rule R256x (one rule): the export is accepted** when, under the repaired reader W, its T1 side reads **level** with
  the adopted (cross-fitted) code of the same seed, in every seed and in each of MTL, DGM and VENT. "Level" is the
  stage's own call: not at least .03 away with the paired 95% interval clear of zero (1,000 resamples of people, seed
  256; `core257.gains` and `core257.call`). Read on the 1,019 people, honest targets and folds of the re-read. The export
  is read as stage 218's export was (one code for every fold); the adopted code fold by fold on its own head's codes.
  - **Not judged** (and not accepted): W takes its largest gamma or alpha in more than a tenth of the fits of an export
    or a code, in any group (`core257.at_grid_end`).
- **Gates** (each stops the job; nothing gets a final name):
  - G1 and G3 as the width control's, without the 1 mm bank (nothing here reads it): stage 156's people and targets
    rebuild exactly; the kept features are for the bank's people in its order, finite; every kept cross-fitted head's
    input means are its own fold's.
  - GT: every new head matches the validation people's two scans at least ten times above chance (the first job's G5).
  - GX, on the files as written and read back: each loads through `score218.load_view` for both scans; every number
    equals a plain recomputation from the kept features and the saved head, within a thousandth of the unit's spread;
    on the 156 test people, read back from the file, a person's two codes match at least ten times above chance.
  - GW, first: W held to O's settings equals O within 1e-6 on box 214, for all six representations.
  - GR: O and W give the re-read's reads of the three cross-fitted codes again, within .002.
  - Every number is finite; no ID-like string in the report.
- **Described, no rule:** the export's reads under O beside the first job's same-split reads (MTL .188, .182, .185;
  DGM .169, .158, .166; VENT .216, .202, .210); its reads under W; each head's stopping step, loss and match rate beside
  the first job's; the same gains under O.
- **What follows (fixed).** Accepted: other stages load the adopted code from `adni/stage256/exports/s{seed}.npz`.
  Not accepted, not judged or stopped: reported as such; the `pending_` files are left alone and nothing more is done
  without the user.
- **Expectation** (written now): accepted, about 8 in 10. Every gain within .015 of zero; O reads within .015 of the
  first job's same-split reads; heads stop between steps 2,000 and 3,500 with a match rate of .55 to .65. If it misses,
  a stop on a plain check (a path, a shape) is more likely (about 1 in 7) than a failed rule (about 1 in 20).
- **Limits, known now.**
  - R256 and R256b were ruled on the cross-fitted code. This export is the same recipe fitted once on the training
    people; the rule only says it reads level with that code, on FreeSurfer measures, on the T1 side.
  - The export's heads have seen most of the 1,019 scored people (those in the bank's training split), though no label.
    With the old reader that cost or gained the first job's same-split heads at most .009.
  - The FLAIR side is not read against FreeSurfer here; GX checks it is the head's FLAIR-side code for the same people.
  - "Level" at .03 would let a true difference of .02 pass; the gains and intervals are reported.

### Export: built and tested (18 Dec 14:12; no ADNI data read)

- **Files** (this folder): `export256.py` 5509b5fa6d13 (the job: trains, writes, checks, rules), `test_export256.py`
  c082029f7531, `run_test256x.sh`, `job_s256x.sh` fea4848b215b, `submit_s256x.sh` 26e3ef347675,
  `wait_s256x.sh`, `read256x.py` acb6b3887683 (an independent look at the report). Reused unchanged: `heads256.py`,
  `reread256.py`, `score256.py` and the pinned reader files, as the width control ran with them.
- **One choice made while building, before any run: the three heads train side by side on one CPU thread each.** A step
  at ADNI's sizes took .5 s on the busy PC (made-up numbers), so one after another they could take over an hour.
- **`basics` passes** (`test_x_basics.log`, 10 s): the rule's words at their thresholds; the first job's and the re-read's
  real reports on the PC hold their numbers where the export looks for them; a written file is its head's code within
  9e-07 of a unit's spread and loads through `score218.load_view`; swapped scans, shifted people, swapped boxes and one
  moved weight are caught; final names only when accepted, never over an earlier export.
- **`end` passes** (`test_x_end.log`, 1,086 s): two made-up banks of box features (500 stand-in people, 4 boxes), with
  stand-ins of the kept features, the cross-fitted heads and both reports. The export ran as a script, as the job runs it.
  - Shared world (both scans show every group): **accepted**. Gains under W between -.003 and +.006; the stand-in
    re-read's reads came back within 2e-15; the export under O within .002 of the stand-in same-split reads; six files
    under their final names, each still its head's code when checked again from the test.
  - Twelve spoilt inputs each stop the job with no verdict and no file under a final name: an export already there; a
    stopped report; a missing read; `--steps` outside the stand-in; kept ids swapped; a NaN feature; a short table; a
    wrong count of people; another seed's kept heads; a head stopped after one step (GT); the re-read's O read moved by
    .003 (GR); its W read moved by .003 (GR). After the two GR stops the six pending files are there, as they should be.
  - T1-only world (one box shows DGM in T1 alone) with the heads cut short at 25 steps: **not accepted**, DGM +.144 to
    +.156 above the code; the six files keep their `pending_` names.
- **Not tested end to end:** "not judged" (W at its grid's end), which is covered by the words test only; the path that
  rebuilds stage 156's people (`score179.subjects_156`), which the width control ran with the same arguments today.
- **A made-up world told me something about the limit already written:** where one scan alone shows a group, a head
  fitted once reads that group .04 to .07 off the cross-fitted code at full training (old reader, made-up data). On ADNI
  the first job found at most .009. If ADNI's export fails the rule, that is the first thing to look at.

### Export: submitted (18 Dec 14:13)

- `submit_s256x.sh` at 14:13:43: its checks passed (both test parts on export256.py 5509b5fa6d13; the cluster's two earlier
  reports, boxes and modules are the PC's; every input is there; no earlier job, exports folder, log or code). It copied
  `export256.py` and `job_s256x.sh` (checksums checked) and submitted `burden-s256-x`: 16 CPU cores, no GPU.
- The job started at 14:14:02 (80 CPUs visible, 16 workers; scikit-learn 1.9.0, torch 2.3.1) and passed G3 in a second.
  `wait_s256x.sh` (PID in `run_x/wait.pid`) copies back only `score.json`, `rules.txt` and the log when it ends.
- This used the one submission the user's "Build and submit" covered. Not read yet.

### Export: the result (18 Dec 15:14 to 15:21; `run_x/score.json`, `run_x/rules.txt`, `run_x/logs/stage256_export.log`)

**R256x: accepted. The adopted code is on the cluster for all 1,552 people, in stage 218's form.**

- **The job.** `burden-s256-x` ran 14:14:02 to 15:11:27 on one pod (dgx1-c, Succeeded; the Events table shows one start
  and no move), 3,437 s. The watcher copied back the report, the rules text and the log at 15:14. The PC copies are the
  cluster's (sha256 `score.json` b53a6f197679, `rules.txt` bcd503fc19cf, log 2313c0af4c27); no ID-like string in them.
- **Checked again on the PC** with `read256x.py` (no `export256`, no `core257`): the rule's word recomputed from the
  report's gains and grid shares is "accepted"; each gain is the difference of its two reads; the cross-fitted codes'
  reads are the re-read's (`run_w/score.json`) exactly; the file names fit the verdict; exit 0. Before the job's report
  came back the script was tried on a made-up report (agrees) and three spoilt copies (each caught).
- **Checked on the cluster with shell tools:** the six files are there under their final names with the report's sizes
  and checksums, last written 14:27 (before GX read them back); nothing else is in the folder but the report and the
  rules text; no `pending_` name is left.
- **Gates, all pass.**
  - G3, G1: 256 boxes; kept features for the bank's 1,552 people; 1,019 people scored; every kept head's input means are
    its own fold's.
  - GT: the three heads match the validation people's two scans at .599, .596, .598 (chance .0036; about 164 times).
  - GX: each file is its head's code within 8.2e-06, 7.7e-06, 8.5e-06 of a unit's spread (limit 1e-3), loads through
    `score218.load_view` for both scans, and the 156 test people's two codes match at .664, .661, .663 (chance .0064).
  - GW: 5.7e-13 on box 214 (limit 1e-6). GR: O and W give the re-read's reads of the three codes exactly (limit .002).
- **The rule's numbers:** the export minus the adopted code under W, 1,019 people, 95% intervals.

  | Group | seed 42 | seed 1 | seed 2 |
  |---|---|---|---|
  | VENT | +.007 [−.005, +.019] | +.006 [−.004, +.017] | +.009 [−.006, +.023] |
  | MTL | +.002 [−.007, +.011] | +.002 [−.007, +.012] | +.009 [−.002, +.019] |
  | DGM | −.001 [−.017, +.014] | +.007 [−.007, +.020] | −.002 [−.017, +.013] |

  All nine are level: none is .03 away and every interval spans zero. The largest gain is .009. W never takes the end
  of its grid (share .00 for all six representations), so the rule is judged.
- **Reads under W** (seeds 42, 1, 2): the export VENT .404, .396, .405; MTL .226, .227, .229; DGM .188, .194, .182. The
  adopted code VENT .397, .390, .397; MTL .224, .225, .220; DGM .189, .187, .184.
- **Described, no rule.**
  - The heads: best at steps 2,600, 2,700, 2,700 (the first job's same-split heads 2,400, 2,400, 2,700); held-back loss
    4.149, 4.160, 4.158 (4.156, 4.154, 4.149); match rate .599, .596, .598 (.597, .597, .600). New trainings, near twins.
  - Under O the export reads VENT .218, .206, .213; MTL .189, .184, .187; DGM .170, .146, .160. The first job's
    same-split heads read .216, .202, .210; .188, .182, .185; .169, .158, .166. Largest difference .013 (DGM, seed 1).
  - The same gains under O: VENT +.011, −.001, +.006; MTL +.006, +.002, +.008; DGM +.011, −.018, +.002. One of the nine
    intervals is clear of zero, barely: DGM, seed 1, −.018 [−.037, −.0005]. Under W the same comparison is +.007
    [−.007, +.020]. O reads one box per group, chosen on the training folds, with a grid that stops early (stage 257),
    so one read can move this much; the rule reads W.
- **Against the expectation written at 13:37.** Accepted, as expected (about 8 in 10). "Every gain within .015 of zero":
  met for the rule's gains under W (largest .009); under O one of nine is outside (DGM, seed 1, −.018). O reads within
  .015 of the first job's same-split reads: met (largest .013). Heads stop between steps 2,000 and 3,500 and match at
  .55 to .65: met.
- **Post-hoc, not by a rule.** Seven of the nine gains under W are above zero (three-seed means: VENT +.007, MTL +.004,
  DGM +.001). The export's heads were fitted on fewer people than the cross-fitted heads (1,121 against 1,213), so this
  is not from more training people. It could be a small advantage from having seen most of the scored people (a limit
  written before the run), the larger stopping set (275 people against 135), or chance. The three seeds share their
  people, so they are not three independent looks, and no interval excludes zero.
- **What follows (fixed by the rule): other stages load the adopted code from the export.**
  - On the cluster, `adni/stage256/exports/s{seed}.npz` for seeds 42, 1, 2 (102 MB each; sha256 b4ac65540f54,
    81175d16216e, 6ea26e386cc0): `{split}_t1` and `{split}_flair`, float32, (people, 256 boxes, 32 units);
    `{split}_ids`; `meta`. Splits train, val, test: 1,121, 275, 156 people, the bank's (`adni/bank_n4_96`) in its order.
  - Load with `score218.load_view(path, "t1" or "flair", bank, subjects, where)`, as stage 218's exports are loaded. It
    refuses a file that does not hold the bank's people in the bank's order.
  - The boxes are GEO256's 256 in `parcels212.npz`'s order, which is the kept features' order.
  - `adni/stage256/exports/head_s{seed}.pt` (sha256 d6d62914d5bb, b7c77691ad75, f48d5ba9061a) holds `w`, `mean`, `sd`.
    A new person's code, per scan `v` and box `b`, is `((x[v, b] - mean[v, b]) / (sd[v, b] + 1e-6)) @ w[v, b]`, with
    `x` their SimCLR box features (128 channels at 4 mm, averaged per box, as stage 256 made them).
- **Limits.**
  - The exported heads were fitted on the bank's 1,121 training people and stopped on its 275 validation people; only
    the 156 test people's codes come from a head that never used them. A stage that needs every person coded by a head
    that never saw them should say so and use the five cross-fitted heads per seed (`adni/stage256/heads_s{seed}.pt`,
    through `reread256.codes_of`), which cover the 1,019 scored people.
  - R256 and R256b were ruled on the cross-fitted code. For the export the rule says only that its T1 side reads level
    with that code on FreeSurfer's own parts. Its FLAIR side is checked as the head's code (GX), not read.
  - "Level" at .03 would let a true difference of .02 pass. Here the largest gain is .009, the highest upper bound
    +.023 and the lowest lower bound −.017.
- Nothing was committed, resubmitted or deleted. The four finished jobs (`burden-s256`, `-w`, `-c`, `-x`) are still
  listed on Run:ai.
