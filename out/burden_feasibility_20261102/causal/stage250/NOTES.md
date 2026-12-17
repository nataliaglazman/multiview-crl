# Stage 250: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 250: does the matched width become reliable when the recipe trains on ten times as many synthetic subjects? One arm, ten seeds, paired with stage 76 B (rules written 17 Dec about 13:00, before this stage's code exists or any of its results; session 097eb1a4, started by desktop session 6abc8f08 after the 17 Dec evaluation of the paper's claims; nothing goes to Run:ai without the user's OK)

- **The question, and what it decides.**
  - Claim C4 (`paper/CLAIMS.md`) says: "No change to training makes the matched width reliable." The matched width is
    8 units for the main bank's 7 shared factors.
  - Every change behind C4 trained on the same 2,000 subjects. The number of subjects itself was never changed: every
    synthetic bank on the PC and the cluster holds 2,000 training subjects (searched 17 Dec).
  - A reviewer is likely to ask for this control. The session that asked for this stage reports that Yao et al. (ICLR
    2024, appendix E) name finite data as the gap between theory and practice. Check that wording before citing it.
  - The answer decides how C4 is worded. A draft for each outcome is at the end of these rules.
- **Terms.**
  - **Own part:** the variation of a factor that its causes do not explain.
  - **Complete (the non-linear reading, the paper's criterion):** kernel ridge reads every direction of the seven own
    parts, and every direction of the ventricle–burden plane, at R² ≥ .40 in both views (stage 96's rule).
  - **Holds (the linear reading):** the same two values at ≥ .40 with a linear readout. Described in the paper, never
    a headline.
  - **The reference:** stage 76 B's ten codes. 8 units, 2,000 subjects, seeds 6–15, A100s. 6 of 10 complete (s6, s10,
    s11, s12, s13, s15); 5 of 10 hold (the same without s15).
  - **Code batches** (part of the recipe): every 500 steps all training subjects are encoded, and each batch is then
    one subject and its 31 nearest in the current code.
- **Known before these rules, for a change.**
  - Check S16 (`HANDOFF_checks.md`), a simulation on vectors, not images. A 10-unit code trained on new subjects at
    every step was complete in 6 of 6 runs; on a fixed 2,000, in 1 of 6. The fixed runs had learned their training
    pairs by heart: they found a training subject's other view first among 2,000 in .96 of cases, a new subject's in
    .16. The two arms were nearly alike until about step 2,000, which is 32 passes over the 2,000 subjects.
- **Known before these rules, against a change.**
  - On the same 2,000 subjects, 10-unit codes are complete in 10 of 10 fresh seeds (stage 97), and in 15 of 15 over all
    recipe runs (claim M1). So 2,000 subjects hold enough to learn all seven factors.
  - Check S2 lost nothing on a fixed 2,000: all 30 simulated codes that ran were complete, at the matched width too
    (stopped early at the user's request).
  - S16's simulation has no image shifts, no code batches and no prediction term. The recipe has all three. On this
    bank, shifting each view on its own by 2 voxels removes most memorisation (archive finding 4).
  - **The reference codes memorise little** (read 17 Dec from their stored exports, `causal/pool/`). They find a
    subject's other view first among 1,000 in .81 of cases for training subjects and .73 for test subjects. The gap is
    .073 on average, against about .80 in S16's fixed runs. It is about the same in complete codes (.070) and the
    others (.078), so it does not mark the failures.
- **Expectation:** no reliable change. 5–8 of 10 complete, most likely 6 or 7.

#### The rule

- **Rule R**, on K, the number of the ten new codes that are complete:

  | K of 10 | reading | claim C4 |
  |---|---|---|
  | 9 or 10 | on ten times the subjects the matched width is reliable | must be reworded (draft B) |
  | 8 | unresolved | is limited to 2,000 subjects (draft C) |
  | 7 or fewer | ten times the subjects does not make it reliable | stands, with this control added (draft A) |

- **The linear reading** gets the same cut: 9 or 10 of 10 counts as a change from 5 of 10. It is reported beside rule
  R. If the two disagree, the non-linear one decides (the paper's criterion).
- **Why 9.**
  - Chance. How often ten seeds give this many, if the true rate is:

    | complete codes | .5 (linear reference) | .6 (non-linear reference) | .9 |
    |---|---|---|---|
    | 8 or more | 5.5% | 16.7% | 93.0% |
    | 9 or more | 1.1% | 4.6% | 73.6% |
    | 10 | .1% | .6% | 34.9% |

  - C4 already counts AnInfoNCE and the Euclidean loss, at 7 of 10 each, as not reliable. So 7 is read the same here.
  - What the paper calls reliable, the 10-unit codes, is 15 of 15.
- **What rule R does not say.**
  - 9 of 10 against 6 of 10 is not a proven difference (one-sided Fisher p = .15; 10 of 10 gives .043). It says that
    C4 can no longer be written as it is. To claim that more subjects help needs more seeds in both arms.
  - 7 or fewer does not say that more subjects do nothing. A rise from 6 in 10 to 7 or 8 in 10 would not be seen.
- **Paired by seed** (described): a seed gives both arms the same starting weights, so each seed's two codes are listed
  side by side, with the seeds that change. The pairs cannot decide: the reference has only 4 incomplete codes, and 4
  changes out of 4 give p = .0625 (5 of 5 in the linear reading, .031).
- **The reference is scored again in the same calls.** It must read 6 complete and 5 holding. If not, the scoring has
  changed and nothing is read.
- A run that crashes is run once more with the same seed and flags. Rule R needs all ten.

#### Plain explanations, named first

1. **Chance**, as above. Which seeds succeed is a lottery that even the GPU type changes (claim C1), so seeds will flip
   both ways. Only the count is read.
2. **Closer neighbours.** With ten times the subjects, the 31 nearest are closer, so the batches are harder. For seven
   independent normal factors their spread falls from .52 to .39 of the population's (calculated 17 Dec; the
   reference's logs give .48–.52 for anatomy). That is the batch's resolution, which the paper's theory (claim T2)
   blames. So a gain would not show that memorising was the cause. The trainer's log gives the spread in both arms.
   The arm that would separate the two, the same 20,000 subjects with each batch drawn from the 310 nearest
   (`--code-neighbours 310`), is named here and not run. It is worth running only after a gain.
3. **Fewer passes.** The steps are the same, so each subject is seen about 32 times, not 320. Too little training would
   lower every factor, not one own part. The last loss and cross-view agreement are listed for both arms.

**Did the arm do its job?** (described) The gap between training and test subjects in finding the other view, .073 in
the reference, should shrink. If it does not, more subjects did not reduce memorisation here, and C4's evidence says so.

#### The size: 20,000 training subjects

- **Memory.** A subject is four volumes (two views and their residuals) of 64³ in float16, 2.1 MB. So 20,000 subjects
  are 41.9 GB and 40,000 are 83.9 GB. The A100 jobs so far were given 64 GB (128 GB at most). Five runs side by side
  read one shared copy from memory and need about 2 GB each (1.8 GB measured on the PC, 17 Dec), so 20,000 take about
  52 GB and fit. 40,000 do not. The PC cannot hold either (62 GB in all, 64 GB of free disk).
- **Passes.** The recipe's 640,000 draws are 320 passes over 2,000 subjects and 32 over 20,000. In S16 the fixed
  2,000 had barely parted from new subjects after 32 passes (new subjects' other view found first in .25 of cases
  against .29).
- **Time.** A rebuild of the code batches encodes every subject. It took about 10–30 s for 2,000 in stage 97's and 110's
  logs, so about 2–5 minutes here, 40 times a run.
- **Size check, before any submission** (`size_check.py`, about 7 minutes on the PC, 2 threads). S16's own simulation
  (width 10, seeds 0–2, the script behind `spectral/s16_trace.txt`) on a fixed 20,000 subjects in place of 2,000.
  - Reading: complete in 3 of 3 at step 20,000, as on new subjects (3 of 3; the fixed 2,000: 0 of 3), means 20,000 are
    enough for the concern S16 raised.
  - Fewer than 3: 20,000 do not stand in for unlimited data even there. Then draft A must say so, and the size is
    looked at again before the user is asked.
  - Described: the gap between training and test subjects in finding the other view.

#### The bank: `bank_causal_nofield_fixedpos_n20k` (on the cluster only)

- **Training subjects 1–2,000 are the main bank's own, copied.** Subjects 2,001–20,000 come from the same generator
  (`bank.py`) with the next subject numbers and the main bank's settings: T1 lesion value .4, the causal model, no
  intensity field, the lesion at the fixed site.
- **Validation and test are links to the main bank's files**, so both arms are tested on the same 1,000 images.
- **The residual channel fits nothing new.** The brain mask, mean image, 16 components and scale are the main bank's.
  So the test inputs are the same numbers in both arms, and only the number of training subjects changes.
- **Gates, on the cluster, before training.** If one fails, the job stops, nothing is trained, and it is reported.
  - G1, the generator still gives the main bank: nine stored subjects (training 1, 2, 65, 1,000 and 2,000; validation
    1 and 400; test 1 and 1,000) rendered again. Factors within 1e-4; lesion volume within .1%; each view's image at
    correlation ≥ .9999 and mean difference ≤ .005 (in the image's own SD units).
  - G2, the new subjects are new: no two subjects of the 20,000 + 400 + 1,000 share their factors.
  - G3, the same population: each factor's mean, and the lesion volume's, in the new 18,000 within 4 standard errors of
    the first 2,000's, and each SD within 10%.
  - G4, the residual is the same channel: recomputed for 20 stored training subjects it matches the stored one (mean
    difference ≤ .002), and over the new subjects its SD is within 10% of the stored one's.

#### Training and scoring

- **Training:** the frozen recipe of stage 76 B with only the bank changed: InfoNCE on 8 units, code batches of 31
  neighbours rebuilt every 500 steps, cross-view prediction at weight 1, tail pooling, the residual channel, shifts of 2
  voxels and rotations of 3 degrees, 20,000 steps of 32 subjects, seeds 6–15. The flags are in `job.sh`; they are the
  reference's, read from its logs. The trainer is the cluster's tracked `warm.py` (sha256 69506dc9…, the one every A100
  recipe run used). Two A100 jobs of five seeds side
  by side (`burden-s250-a`, seeds 6–10; `burden-s250-b`, seeds 11–15), as in stages 97 and 110.
- **Scoring on the PC**, with the tools the reference was scored with, unchanged: bundles on the 1,000 test subjects,
  `pool_check.py detect` (linear), `nonlinear_complete.py measure` (non-linear), both arms in one call each.
- The scoring tools open the bank by the path each run records. On the PC that path is a small folder of links to the
  main bank, which holds the same test subjects and the first 2,000 of the 20,000 training subjects. Its `README.md`
  says so.

#### Order, cost and limits

1. The size check on the PC. Then the code, its tests and a dry run. **Stop and ask the user.**
2. On the user's OK: one CPU job renders the bank and runs the gates (`burden-s250-bank`; about half an hour, an
   estimate from the main bank's log).
3. If the gates pass: the two A100 jobs, about 3.5–7 hours each (an estimate: 2–3.5 h as before, plus the rebuilds).
4. Scoring on the PC, about an hour while it is busy (an estimate from the test below).

- One bank, one larger size, one width, one GPU type, ten seeds. Nothing here is about ADNI scans. More synthetic
  subjects is a test of the claim, not a proposal for the method: real data cannot be multiplied by ten. (Stage 246
  asks the nearest real question, 2.5 times as many people.)
- What follows: K ≥ 9, propose the separating arm (explanation 2). K = 8, propose ten more seeds (16–25). K ≤ 7,
  nothing more is trained.

#### Draft wordings of C4, one per outcome (K and L: complete and linearly holding codes of the ten)

`paper/CLAIMS.md` is not edited by this stage. Each draft gives the claim, what is added to its evidence, and its
status.

- **Draft A, K ≤ 7: C4 stands.**
  - Claim: "No change to training makes the matched width reliable, and neither does ten times the training subjects."
  - Added evidence: "On 20,000 training subjects in place of 2,000, K of 10 are complete (linear L of 10), against 6 of
    10 (5 of 10) at the same seeds, steps and GPU type (stage 250)."
  - Status: "FROZEN. One bank, 5–10 seeds per variant; one larger training set (20,000 subjects, each seen about 32
    times, not 320). Unlimited data was not tried: say so."
  - Elsewhere: nothing changes. T2 (the batch's resolution, not the number of subjects) keeps its reading.
- **Draft B, K ≥ 9: C4 is reworded.**
  - Claim: "On 2,000 training subjects, no change to the loss, the batches or the training length makes the matched
    width reliable. Ten times the subjects does."
  - Added evidence: "On 20,000 training subjects K of 10 are complete (linear L of 10), against 6 of 10 (5 of 10) at
    the same seeds, steps and GPU type (stage 250). Not separated: less memorising, or closer neighbours in the
    batches."
  - Status: "REWORDED. One bank, ten seeds, one larger size."
  - Elsewhere: C1's "about half of runs" gets "on 2,000 subjects". T2 and the draft's section on the entropy step must
    name the number of subjects beside the batch's resolution. M1 (learn wide, then narrow) is then the way to work when
    subjects are few, as on ADNI (1,121 training people). "Missed in practice" becomes "missed at the sample sizes we
    have". Yao et al.'s remark on finite data then agrees with the result and should be cited with it.
- **Draft C, K = 8: open.**
  - Claim: "On 2,000 training subjects, no change to training makes the matched width reliable. Whether ten times the
    subjects does is open."
  - Added evidence: "On 20,000 training subjects 8 of 10 are complete (linear L of 10); ten seeds cannot tell that from
    6 in 10 or from 9 in 10 (stage 250)."
  - Status: "PENDING on ten more seeds, or a LIMIT stated in the paper."
- **If the two readings disagree.**
  - K ≥ 9 and L ≤ 8: draft B, with "all seven factors are kept, but only L of 10 codes show them to a linear readout".
  - K ≤ 8 and L ≥ 9: not expected, because the kernel readout can also fit a linear map. Check the readouts before
    writing anything.

#### Files

`causal/stage250/`: `size_check.py`, `grow_bank.py` (renders the bank and runs the gates), `job_bank.sh`, `job.sh`,
`submit.sh` (`bank`, then `train`; `DRY=1` prints and submits nothing), `wait.sh`, `scoring_view.sh` (the folder of
links), `score.sh`, `summary.py` (rule R), and tests of `grow_bank.py` and `summary.py`. On the cluster: `stage250/`,
the bank, and runs named `…_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100_sN`.

#### Built and tested (17 Dec, 13:00–15:50; nothing submitted)

- **Unit tests:** 14 pass (`tests.log`; a stand-in renderer and stand-in scores). They cover a restart, a generator that
  has changed (stops at G1, leaves no bank), a folder that is not ours, and every outcome of rule R.
- **A grown bank equals one rendered in one go.** With the real renderer, 80 subjects grown to 120 match a bank
  rendered at 120 exactly: both views, factors, lesion volume and lesion map. The new subjects' residuals equal
  `residual_bank.py --frozen-from`'s exactly. This stand-in then stopped at G4, as it should: 16 components fitted on
  only 80 subjects leave new subjects 19–47% more residual. On the main bank's 2,000, the unseen test subjects are
  within 4% of the training ones, so the 10% bound fits.
- **The generator still gives the main bank** (G1, run on the PC with the cluster's copy of `bank.py` and 20,000
  subjects asked for): all nine stored subjects come back exactly. The cluster's copy is older than the PC's and lacks
  one lesion option this stage does not use. Not tested: the container's own library versions. G1 on the cluster does
  that.
- **The trainer** (the cluster's `warm.py`, on the PC's GPU and the 120-subject stand-in): the job's exact flags ran 50
  steps, then 20 steps with rebuilds at steps 1 and 11 ended in `DONE` with a checkpoint. Not run: a rebuild on 20,000
  real subjects. Its neighbour search takes 13 s there (3 threads, busy PC).
- **The scoring path:** reference code s6 scored through the scoring view gives its stored bundle and export exactly.
  A scratch copy of `score.sh`, run from start to end on reference codes s6 and s7 under both arms' labels, gives stage
  110's stored scores (largest difference 8e-14). `summary.py` on stage 110's real score files gives that stage's
  counts, and the reference at 6 and 5 of 10. It refuses to read the rule when seeds are missing.
  - That run found a fault, now fixed: the check for another scoring on the PC also matched a shell that only names one
    of the tools, so the script would have waited for 3 hours and stopped. It now counts Python processes only.
- **Dry run:** both steps pass every check on the cluster. `submit.sh` refuses a run name or job name that exists, and
  refuses to train without the bank.

#### Changes before any result

- 17 Dec 13:20: the reference's gap in finding the other view was first written as .079 (complete .078, others .080).
  That read used other training subjects. `summary.py` reads the first 1,000, for both arms: .073 (.070, .078).
- 17 Dec 14:20–15:50, estimates and wording only; rule R, the size and the arm are as first written:
  - Memory per run was first put at about 4 GB (62 GB a job). Measured: 1.8 GB, so about 52 GB a job.
  - The recipe's flags are now spelled out under "Training".
  - S16's two arms at step 2,000 were first called "alike". They are "nearly alike", and the numbers are given.
  - Scoring time: "under an hour" became "about an hour".

#### Readings

- **Size check, read 17 Dec 15:27 (S16's simulation only):** complete in 3 of 3 at step 20,000. So 20,000 subjects are
  enough for the concern S16 raised, and the size stays. Means of seeds 0–2 (`size_check.txt`; the first and last rows
  are S16's stored runs):

  | simulated training set | complete | other view found first, training subjects | new subjects |
  |---|---|---|---|
  | 2,000 subjects | 0 of 3 | .96 | .16 |
  | 20,000 subjects | 3 of 3 | .50 | .46 |
  | new subjects at every step | 3 of 3 | .47 | .46 |

  This sharpens the test. In the simulation ten times the subjects removes the failure. If it does not on the images (K
  ≤ 7), learning the training pairs by heart is not what fails the matched width there.

  The expectation is unchanged (no reliable change), and S16's stored runs support it. On a fixed 2,000 they were still
  complete in 3 of 3 at step 12,000, when they found the other view for .79 of training subjects and .23 of new ones, a
  gap of .55. By step 20,000 the gap was .80 and none was. The image codes' gap is .073, and 4 of 10 are not complete.
  The simulated code has 10 units, not the matched 8.
- **The bank, read 17 Dec 15:55.** On the user's OK ("Submit it", 17 Dec about 15:46) `burden-s250-bank` built it in
  4 minutes (15:47–15:51). All gates pass (`logs/gates.json`).
  - G1: in the cluster's container too, all nine stored subjects come back with zero difference.
  - G2: 21,400 subjects, all distinct.
  - G3: the new 18,000 have the same means (shifts of -1.0 to +.4 standard errors) and SDs (ratios .98–1.04).
  - G4: the stored residuals come back (mean difference 3e-6). The new subjects' residual SD is 1.04 / 1.03 of the
    stored one (T1 / FLAIR).
  - Compared separately, the first 2,000 subjects are the main bank's: the small files whole, the images over their
    first 60 MB.
- **Training, submitted 17 Dec 15:56** under the same OK: `burden-s250-a` and `burden-s250-b`. Both wait in the queue,
  because every A100 is in use. `wait.sh train` runs on the PC, copies the codes back and scores them. If it stops,
  start it again with `bash causal/stage250/wait.sh train`.
- **Rule R: not read yet.**
