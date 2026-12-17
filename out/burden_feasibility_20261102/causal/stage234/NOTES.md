# Stage 234: rules and readings

Claimed 16 Dec 12:18 by desktop session ffff046c (another session claimed 233 seconds before). The user asked "can
we try to combine the parcels at different coarseness levels in some way? e.g. finding features at different
scales", then said "Write the rules" to a readout check before any training.

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 234: on ADNI, does a box read together with the larger parcels that contain it read the MTL and DGM own parts better than the box alone at the same width, and is any gain only the whole brain's? (no training; one CPU Run:ai job; rules written 16 Dec about 12:20, before any code or result)

- **Why.**
  - Every regional read since stage 212 takes one parcel at one scale: the best of stage 212's 256 grid boxes
    (GEO256), chosen on training folds. Read one scale at a time, the best scale differs by target (stage 212, T1, the
    parcel each fold chose): the MTL and DGM own parts read best from 256-box parcels, raw DGM and raw VENT from 64-box
    parcels, VENT's own part from a 128-box parcel.
  - Reading several scales together was planned twice and never read on images. Stage 166 deferred multi-scale
    parcels. Stage 203 built a pyramid read (GEO8 + GEO16 + GEO64 against GEO64 alone at the same width) on stretch
    maps, and was withdrawn unread when the user dropped stretch maps (14 Dec).
  - A big parcel's components are its own main directions of variation, not its small parcels' components side by
    side. A gain has to come from what the larger parcels summarise.
  - This is a readout check on fixed features. If reading the scales together adds nothing here, a trained
    multi-scale code is not worth building (stage 203's argument).
- **Plain explanation, named first.** An own part is a measure minus its cross-fitted kernel prediction from every
  other FreeSurfer group (stage 156's `unique_parts`). For MTL that is the ventricles (temporal horns included), the
  global volumes, lobar thickness, the deep grey, WMH and the two asymmetries. A box cannot see most of that context,
  so a reader of one box cannot learn what to subtract. Any gain from larger parcels may be only this. Arm X (the box
  with the whole brain, nothing between) separates it from the middle scales.
  - Rough size, before any result (a back-of-envelope model, not a simulation): if a box reads a measure with noise
    and the own part is a fixed share of the measure, the box's own read is that share times its raw read. On stage
    227's aligned bank, box 214 reads raw MTL at .259 and its own part at .102 (share about .39). Perfect knowledge of
    the rest would raise the own read to about .12: a gain of about .02, the size of the noise (stage 230's margin
    was .028 at this n). Raw reads cannot gain from the subtraction, but the parts of a structure that fall in
    neighbouring boxes can add to them.
- **Data, folds and readout: stage 230's, unchanged.**
  - `adni/bank_n4_96_coreg` (stage 227's aligned bank); its 1,112 training subjects for every component fit; stage
    227's 1,014 matched subjects with stage 156's targets.
  - The same 5 outer folds (KFold, shuffle, seed 0); the same kernel readout (`score212.fast_reads`: standardized
    features, RBF kernel ridge, an inner 3-fold grid search per target column); the same training-fold choice
    (`score212.chosen`: in each outer fold, the candidate with the best inner score predicts the held-out fold).
  - T1 is ruled. FLAIR is read in exactly the same way and described.
- **The pyramid (built from coordinates only; no labels, no intensities):**
  - stage 212's GEO256 boxes (`adni/stage212/parcels212.npz`). The job checks that `geometric(domain, 256)`
    reproduces them, as stage 230 does;
  - each box's centre (its mean voxel coordinate) and size (its voxel count);
  - k-means (scikit-learn, 10 starts, seed 234, weighted by size) on the 256 box centres into 64 parcels; the same on
    those 64 parcels' centres into 16, then into 4. The whole domain is the fifth level;
  - a parcel is the union of its children's voxels, so the levels nest exactly. Each box has one chain: the box, its
    64-parcel, its 16-parcel, its 4-parcel and the whole domain.
- **Features:** each parcel's components, computed as stage 230's `pcs` (the eigendecomposition of the centred
  training rows' Gram matrix), fitted on the 1,112 training subjects' voxels and applied to the 1,014. Each box is fitted
  once at 128 components; B, X and P take its first 64.
- **Arms.** W, X and P have 128 features each, so the readout's fixed kernel-width grid treats them alike.
  - **W, the box alone:** the box's first 128 components (stage 230's arm C).
  - **X, the box and the whole brain:** the box's first 64 components and the whole domain's first 64.
  - **P, the box and its pyramid:** the box's first 64 components and the first 16 of each of its four ancestors.
  - In every arm the candidate (a box with its chain) is chosen per outer fold among the 256, on the training folds
    alone (`chosen` on its inner scores), for each group and kind separately, as in every box read since stage 212.
  - **B, gate and reference:** the box's first 64 components (stage 227's reader). Gate: B reproduces stage 227's T1
    and FLAIR family reads within .002, on the same subjects.
- **Noise check before the margin is fixed** (`noise234.py`, on the PC, synthetic data only, before the scorer is
  built; the margin goes in this file before any result):
  - n = 1,014; two groups of two target columns; own parts at R² about .10 from the best box (stage 230's generator:
    target weight .4, signal .8);
  - three candidate boxes. Two carry the targets' latents, each through its own mixing and noise (as left and right
    structures do, so the choice can flip between folds and arms); one is noise;
  - each candidate has 64 features that every arm shares (as the box's first 64 components are), and each arm adds
    64 features that carry nothing (pure noise): W's per candidate; X's and P's one block shared by the candidates (the
    whole brain is the same for every box);
  - each arm is read and chosen as above; per group, the three comparisons below, each with a paired bootstrap
    interval (1,000 resamples); 200 repeats;
  - **m** = the larger of .02 and the 95th percentile, over repeats, of the largest absolute difference among the six
    (three comparisons × two groups) whose interval excludes zero. So by chance at most 5% of nulls give any
    comparison a call in either group.
- **Rules** (T1 own parts of MTL and DGM; paired bootstrap intervals over subjects, 1,000 resamples, seed 234):
  - Comparisons: **P − W** (the pyramid against the box alone), **P − X** (the middle scales beyond the whole
    brain), **X − W** (the whole brain against the box alone).
  - A comparison **gains** when it is at least m with its interval above zero, and **loses** when it is at most −m
    with its interval below zero.
  - **R234a, do the larger parcels add?** Per group: **"adds"** if P − W gains; **"costs"** if it loses; **"no
    gain"** if its interval's upper end is under m (a gain of m or more excluded); otherwise **"unresolved"**.
    *The last two verdicts are withdrawn by amendment A1 (16 Dec 12:25, before any result): otherwise "no
    different"; whether a gain of m is excluded is described.*
  - **R234b, is it only the whole brain?** Read only where R234a adds: **"the middle scales add"** if P − X gains;
    **"the whole brain carries it"** if P − X does not gain and X − W gains; otherwise **"unresolved"**.
- **Described, not ruled:**
  - every arm's raw and own reads for VENT, MTL and DGM, T1 and FLAIR, with intervals for the three comparisons, and
    each arm against B (width not matched);
  - X − W where R234a does not add: does the whole brain help without the middle scales?
  - each level's best single parcel (64 components, chosen on training folds within the level): which scale each
    target prefers on this bank;
  - the candidates each arm picks; the pyramid's parcel sizes, and how many connected pieces each parcel has.
  - Not read: the per-box codes (stage 218). They exist at one scale only, on the unaligned bank.
- **Expectation (before results), low confidence:** own parts **no gain or unresolved** in both groups (a context
  gain of about .02 against an m of at least .02); raw reads gain from X or P by .03–.06 (described); each level's
  best parcel as in stage 212 (raw DGM and VENT from 64-parcels, own parts from boxes).
- **What follows from each verdict:**
  - **the middle scales add:** rules for a trained pyramid code. One encoder over every level; each finer level's
    negatives drawn from subjects close in its parent's code (the recipe's code batches, across scales), so a level
    learns only what its parent lacks; then each level's label-free width (stage 221's rule, per level). The user
    decides.
  - **the whole brain carries it:** the gain comes from how the targets are defined, not from scale. Every box read
    takes a whole-brain summary beside it from now on (bars and codes alike); no pyramid training.
  - **no gain:** one box at one scale reads what these images hold of the two own parts; a trained pyramid has
    nothing to find for them.
  - **costs** or **unresolved:** reported as such; no follow-up proposed from this stage.
- **Data rule.** Per-subject data stays on the cluster. Only `score.json`, `rules.txt` and the log come back, each
  checked for subject IDs. The noise check runs on the PC on synthetic data only.
- **Run.** One CPU-only Run:ai job (32 cores, 64–128 GB), after the noise check, the build and a stand-in test,
  submitted only with the user's OK. Files under `causal/stage234/`; per-subject work under `adni/stage234/` on the
  cluster.

#### Amendment A1 (16 Dec 12:25, before any code ran on ADNI and before any result): R234a's third verdict

- **Why.** A two-repeat smoke run of `noise234.py` (synthetic data; output in the session's scratchpad, not kept)
  gave paired intervals about .04 wide under the null (about ±.02). With m at least .02, an interval's upper end
  would almost never fall under m, so "no gain" could not be read, and a stage with nothing to find would read
  "unresolved".
- **Change.** R234a reads **"adds"**, **"costs"** or otherwise **"no different"**, as stages 213 and 215–218 did.
  Whether a gain of m or more is excluded (P − W's upper end under m) is described, not ruled. R234b and the margin's
  definition are unchanged.
- **Follows from it.** The expectation for own parts reads "no different" in both groups. Under "What follows", the
  "no gain" line applies to "no different", with one change: it says only that this check found no gain of m or
  more, not that the images hold nothing more at these scales.
- The full noise check (`noise234.py`, 200 repeats, 5 workers on the PC) started 12:22; its margin goes below
  before any result.

#### The margin (16 Dec 13:06, from `noise234.py`, before any code ran on ADNI and before any result)

- **m = .0302** (`noise234.json`: the 95th percentile of the largest called difference is .03017, rounded up so the
  false-positive rate stays at most 5%). `score234.py` holds it.
- The null, as written above: 200 repeats at n = 1,014; three candidates (two carrying the latents, one noise); each
  arm the shared 64 features plus 64 pure-noise features; 2,596 s on 5 workers of the PC.
- What it shows:
  - W's own read (the base) median .088, 5th–95th percentile .058–.118: the T1 own reads' level (MTL .102, DGM .136
    on the aligned bank);
  - the null differences' spread (SD) .011–.013 per comparison; paired intervals .037–.039 wide (median);
  - at m the false-positive rate is .05 by construction. At the .02 floor it would be .34: one null in three would
    give some comparison a call, so the floor alone was far too loose;
  - under the null, P − W's interval excludes a gain of m in both groups in 58.5% of repeats (the line A1 describes);
  - the arms pick the same candidate in 57% of folds (two equal candidates, so the choice flips often); a signal
    candidate is picked in every fold.

#### Stage 234 built and stand-in tested (16 Dec 13:38, this session; the user: "Build it"; not submitted: needs the user's OK)

- **Files** (sha256, first 12): 9376b3574e12 score234.py; 5a01b6c8727b test_score234.py; 0ec9c168b641 noise234.py; 913059002270 job_s234.sh; 6b8ecf74b734 submit_s234.sh; d437cf3f59a7 wait_s234.sh. The job, submit and wait scripts are stage 230's with the number changed
  (and the job's description); the scorer reuses stage 230's subject, fold and gate code.
- **`test_score234.log` passes** (stage 230's stand-in chain: stage 223's stand-in world and stage 227's report made by
  score227 on it; n = 109):
  - the verdicts as the rules define them, with A1;
  - the pyramid: four separate cubes cut into 256 grid boxes come back as the four top parcels; every level is
    complete, nests in the next, is numbered by first box and rebuilds the same;
  - `pcs` equals region_adni.pcs exactly at 64 components;
  - the arms' wiring: with the target only in the whole-brain features, X and P read it (.91, .86) and W does not
    (−.03);
  - end to end: B reproduces stage 227 exactly; every arm and level is read for T1 and FLAIR at the stand-in's widths
    (32 each; the stand-in has 77 training subjects); each comparison's gain is its reads' difference; no ID-like
    string; the rules print;
  - noise in place of the new bank's FLAIR (stage 227's report remade on it): every T1 read, comparison and verdict
    equals the unchanged run's exactly, and the FLAIR reads move. Added after the first run: the stand-in's FLAIR is
    exactly minus its T1 and the readout cannot see a sign flip, so there the two sources read alike;
  - the checks bite: no margin, unmatched widths, a moved stage 227 read and a reordered new bank each stop the job.
- The first run (from scratch, 12:31–13:14, `test_score234_first.log`) passed without the noise check. The final run
  (13:20–13:36) reran every check, with the noise check, on the stand-in world the first run built (`--reuse`), on
  the files as they stand (the test sets its own margin, .03).
- A stand-in artefact, not a fault: there B (64 components) reads below W (32), because the stand-in's boxes hold
  fewer voxels than 64, so B's later components are noise. ADNI's boxes hold 989–1,295 voxels and the bank has 1,112
  training subjects. Measured on the real parcel map: domain 290,818 voxels; peak memory about 5 GB per scan type.
- **Dry run passes** (`DRY=1 bash submit_s234.sh`, 13:37): the cluster's stage 227 report and parcel maps are the PC's;
  every input exists; the shared modules match (region_adni the cluster's 8 Dec copy, as for stages 223, 227 and 230);
  runai lists jobs; no `burden-s234` job, no `adni/stage234` results, no `logs/stage234.log`.
- **Next:** the user's OK to submit `burden-s234` (one CPU job, 32 cores, 64–128 GB; under an hour expected).
  `wait_s234.sh` copies back `score.json`, `rules.txt` and the log, each checked for a subject ID.

#### Stage 234 submitted (16 Dec 13:38, this session; the user: "Yes, submit")

- `submit_s234.sh` reran every read-only check (all pass), copied `score234.py` (9376b3574e12) and `job_s234.sh`
  (913059002270) into the cluster's `stage234/` with checksums checked, and submitted `burden-s234` (CPU only, 32
  cores, 64–128 GB). Running by 13:39; the job's log reads "modules as expected; margin 0.0302; scikit-learn 1.9.0".
- `wait_s234.sh` (PID in `causal/stage234/run/wait.pid`) polls every 5 minutes and copies back only `score.json`,
  `rules.txt` and the log, each checked for a subject ID. No ADNI data moved.

#### Stage 234 read (16 Dec 14:06, this session)

- **Run.** `burden-s234` ran 13:39–13:57 (CPU). `score.json`, `rules.txt` and the log came back to
  `causal/stage234/run/`; no subject ID in any (checked again on the PC). B reproduces stage 227's T1 and FLAIR family
  reads exactly (largest difference 0.0). The verdicts, recomputed from `score.json`'s numbers with m = .0302, agree.
- **Rules (T1 own parts):**
  - **MTL: R234a adds** (P − W +.037 [+.024, +.050]); **R234b unresolved**: P − X +.010 [+.000, +.020] and X − W
    +.027 [+.015, +.038] both fall short of m.
  - **DGM: R234a adds** (P − W +.065 [+.043, +.087]); **R234b the whole brain carries it**: P − X +.007
    [−.006, +.020] does not gain, X − W +.057 [+.038, +.077] gains.
  - The expectation (own parts no different in both groups) was wrong.
- **Described, not ruled:**
  - **W reads below B.** The box's 128 components read below its 64 on every T1 target: own MTL −.019
    [−.027, −.011], own DGM −.022 [−.039, −.006]; raw VENT, MTL, DGM −.020, −.018, −.027. So the matched-width control
    is weaker than stage 227's reader, and P − W counts W's width cost as part of the gain. Against B (width not
    matched): P own MTL +.018 [+.008, +.028], own DGM +.042 [+.027, +.058]; X own MTL +.008 [−.002, +.017], own DGM
    +.035 [+.020, +.050]. For DGM the whole brain's gain holds against stage 227's reader too; for MTL it does not
    reach m there.
  - **The middle scales add little beyond the whole brain.** P − X's upper end is .020 in both groups, under m: a
    middle-scale gain of m or more is excluded for MTL and DGM. On raw reads P − X is +.005 (MTL) and −.019
    [−.033, −.007] (DGM: the middle scales cost).
  - **The larger parcels alone hardly read the own parts.** T1 own MTL / DGM: the box (B) .102 / .136; best 64-parcel
    .068 / .102; best 16-parcel .063 / .016; best 4-parcel .026 / .025; whole brain .017 / .020. Beside the box, the
    whole brain adds .027 / .057 over W.
  - **The same boxes are read.** Own MTL: box 214 in every arm and fold, T1 and FLAIR. T1 own DGM: box 121 in every
    fold for B, X and P (W: 121 in 3 folds, 028 in 2). FLAIR own DGM: box 028 throughout. The gains are not a change
    of box.
  - **FLAIR:** own MTL P − W +.023 [+.012, +.035], X − W +.012 [+.001, +.021]; own DGM P − W +.012 [−.004, +.029],
    X − W +.013 [−.005, +.033]; against B, X own MTL +.000, own DGM +.019 [+.004, +.035]. FLAIR does not show T1's
    DGM gain at m.
  - **VENT:** the whole brain adds most here: X − B own +.079 / +.119 (T1 / FLAIR); the best 16-parcel reads own VENT
    .244 / .223 against the box's .176 / .174. The ventricles span many boxes.
  - **Raw reads:** X − B VENT +.060 / +.082, MTL +.070 / +.067, DGM +.139 / +.132 (T1 / FLAIR), above the expected
    .03–.06 for MTL and DGM. Each level's best parcel: raw DGM is read best by the whole brain (.379 / .381), not by a
    64-parcel as expected; raw VENT by a 16-parcel (.678 / .664); own parts by the box, as expected.
  - **The pyramid:** 64-parcels hold 2–7 boxes (median 4; 2,288–7,792 voxels), one of them in two pieces; 16-parcels
    8–26 boxes; 4-parcels 53–79.
  - Stage 234's W is stage 230's arm C (GEO256, one box, 128 components) on the same bank, subjects, folds and
    readout. Its reads should match W's (own DGM T1 / FLAIR .114 / .077; FLAIR W − B +.005 [−.006, +.017]): a parity
    check for stage 230, not a change to its rules.
- **A plain explanation (after the result, not tested here).** An own part is the FreeSurfer measure minus what the
  other groups predict (GLOBAL among them). A box's components mix its local anatomy with variation shared across the
  brain (size, atrophy, perhaps scanner). The whole brain alone hardly reads the own parts, yet beside the box it adds:
  the pattern of a suppressor. It tells the reader how much of the box's signal is brain-wide, so the reader can
  subtract it, as the target's definition did. This is the rules' reading of "the whole brain carries it": the gain
  comes from how the targets are defined, not from scale. Which brain-wide part it is (size, atrophy or scanner) is
  not separable here; stage 230's arm A (acquisition removed) bears on the scanner part.
- **What follows (the rules):**
  - DGM, "the whole brain carries it": every box read takes a whole-brain summary beside it from now on (bars and
    codes alike); no pyramid training. Because this changes how every session's box reads are made, it waits for the
    user's word before it goes into HANDOFF as a standing rule; old stages' numbers stay as they are.
  - MTL, "unresolved": reported as such; no follow-up from this stage.
  - Neither group reads "the middle scales add", and a middle-scale gain of m is excluded in both: no trained pyramid
    code (HANDOFF section 9).
