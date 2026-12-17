# Stage 233: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 233: does the number of training subjects set the 2 mm 20-unit contrastive code's seed agreement? Stage 131's recipe on a fixed random half of the training subjects (H) against CV, read on the 431 new subjects (training; rules written 16 Dec about 12:15, before this stage's code exists or any of its runs; the user asked "so what in the world could be causing the low cross-seed stability?", then said "Write the rules" to a half-subjects test; desktop session 31465f16)

- **Why.**
  - **The account under test.** This session's answer to the user (16 Dec, about 12:00), drawn from stages already
    read: with 1,121 training subjects the data pins down only part of a 20-unit contrastive code, and each seed fills
    the rest its own way. In the recipe it fills it by recognising the training subjects.
  - **What the account rests on:**
    - The training loss runs out of work. At step 20,000 the training InfoNCE is .017–.020, and top-1 among training
      subjects is .88 / 1.00 / 1.00 (stage 184). On the synthetic bank (2,000 fixed subjects, same recipe) the loss
      ends at .23, and there the contrastive seeds agree well.
    - The part of a seed's code that the other seeds do not predict is mostly memorised (stage 188). Its T1–FLAIR
      agreement is .57–.72 on training subjects and .13–.23 on new ones. Check S16 shows the mechanism in
      simulation: a fixed training set is memorised, and fresh subjects at every step keep every code complete (6 of
      6, against 1 of 6).
    - Few directions are forced. The seeds share about 5 of 20 directions almost exactly and 17 loosely (stage 184).
    - Agreement rises only as the code gets coarser: earlier in training (stage 204, stage 189's uniform-batch seeds:
      .786 at step 10,000 against .721 at 20,000), or with a softer InfoNCE (stage 196, temperature .3: +.071, at
      anatomy's cost).
    - Suppressing memorisation does not raise agreement. i-Mix lowered it (−.039; the freed directions are noise,
      stage 201) and dropout left it level (stage 205). So memorisation fills slack the data leaves; it does not
      crowd out content the seeds would otherwise share.
    - On new subjects, another seed reproduces 77% of what one seed's T1 and FLAIR codes share (stage 219: s .566 of
      w .737).
  - **What has not moved agreement:** the readout, the weighting and the predicting code's width (stage 184), code
    batches (189), stronger moves (196), the network or the loss alone (222), cross-view reconstruction (220), the GPU
    (220). No stage has varied the number of training subjects.
  - **What the account predicts.** With fewer subjects, less of the code is pinned down. So the seeds agree less, and
    the content both scans show is reproduced less. If halving the subjects leaves agreement level, the account is
    wrong in this range.
  - **Known before these rules:** every stage read by 16 Dec 12:09, stages 184–227 and 229 included. Stage 228's
    runs are training; none of its results exists. *Corrected by build change 9 (16 Dec about 14:10): they had
    left Run:ai at about 11:55, before these rules; none of their results exists.*
- **Terms.**
  - **New subjects:** the bank's 431 subjects outside its training split (validation and test, as stage 188 reads
    them). Neither arm trains on them.
  - **a_new:** stage 184's a on the new subjects. a is the share of one seed's code that another seed's code
    predicts: every whitened direction counted once, the K′ kernel readout cross-fitted over five folds, views read
    separately and averaged. a_new is the median over an arm's six ordered seed pairs.
  - **s** (stage 219): the same, but seed i's T1 code predicts seed j's FLAIR code and i's FLAIR code predicts j's T1
    code. It is the share of j's code that both scans show and another seed reproduces.
  - **w:** s with j = i, the share of a seed's code that its own T1 and FLAIR codes share.
  - **a_new − s:** what another seed reproduces but only one scan shows. **s / w:** of what a seed's T1 and FLAIR
    codes share, the share another seed reproduces (C .77).
- **Arms.**
  - **H, half the subjects.** Stage 220's CV job unchanged, plus one new option that limits training to a fixed list
    of 560 of the bank's 1,121 training rows. Seeds 42, 1, 2, on V100-32GB like CV. The CV job is stage 131's recipe:
    `--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints` on
    `adni/bank_n4_96`, 20,000 steps, evaluations every 2,000.
  - **The half:** `numpy.random.default_rng(233).choice(1121, 560, replace=False)`, sorted. It is drawn once, before
    any training, and is the same for all three seeds, so the seeds differ only as CV's do. Its checksum goes in this
    file before submission. The list holds bank row numbers, no subject IDs, and stays on the cluster beside the
    bank.
  - Everything the trainer takes from the training set uses the half: the training batches, the code batches
    (anchors and their 31 nearest, rebuilt every 500 steps), the gauge statistics, the prediction term's whitening,
    and the log's training-subject readouts.
  - Two things stay as they are, named below: the bank's normative residual, and the 20,000 steps.
- **References.**
  - **CV:** stage 220's three V100 seeds of the same recipe on all 1,121 training subjects. Exported at step 20,000;
    checkpoints every 2,000 steps are kept.
  - **C:** stage 131's A100 seeds, for gate G and described.
- **Measure.** Stage 219's `recon_check.py` (its pairs and statistics, with the arms changed), through stage 205's
  copies of `seed_stability.py` (daf32adad324) and `batches.py`. Settings are unchanged: K′, five folds, every
  whitened direction once, views separately and averaged, medians over ordered pairs, and 1,000 resamples of the new
  subjects shared by every arm.
  - **New subjects only.** H trains on half of CV's training subjects. Over all 1,552 subjects the two arms would
    count different subjects as training ones, where memorised parts score (stage 188). On the 431 that neither arm
    saw, both read the same subjects.
- **Margin m = .03.** Stage 219 simulated the null at exactly this design: 431 subjects, three seeds per arm, 20
  units, 200 draws of two arms drawn alike. The 95th percentile of |Δ a_new| was .029 and of |Δ s| .027, so the floor
  .03 applies, as in stage 219.
- **Gates.** If any fails, nothing is read.
  - **G (the scorer):** through this stage's scorer, C's a_new and s reproduce stage 219's (.658262 and .565616)
    within .002.
  - **T (training):** at least two H seeds trained to step 20,000 and exported, holding the same subjects in the same
    order as CV's exports.
  - **S (the half):** each H run's log names 560 training subjects and the half's checksum recorded here, and every
    row in the list lies in the bank's training split.
  - **L (learning):** for every H seed, the training InfoNCE (the 50-step average) at step 20,000 is at most half its
    step-50 value (stage 222's L1).
- **Rule N (does halving the subjects lower agreement?)** D_N = a_new(H) − a_new(CV), with its interval.
  - **Fewer subjects, less agreement:** D_N ≤ −m with the interval below 0.
  - **Not the number of subjects:** |D_N| < m.
  - **Fewer subjects, more agreement:** D_N ≥ m with the interval above 0.
  - Anything else is described.
- **Rule F (is the drop in the content both scans show?)** D_F = s(H) − s(CV), with its interval. Read whatever rule
  N reads.
  - **Less shared content reproduced:** D_F ≤ −m with the interval below 0.
  - **Shared content level:** |D_F| < m.
  - **More shared content reproduced:** D_F ≥ m with the interval above 0.
  - Anything else is described.
- **Reading together (fixed before results).**
  - **N less, F less: the number of subjects limits what the seeds share.** Halving the subjects lowers agreement,
    and the loss sits in the content both scans show. The account holds between 560 and 1,121 subjects. No recipe
    change tried so far adds subjects. The levers are more subjects, fewer directions asked of the data, reading only
    the directions the seeds share, or combining seeds. The handoff then proposes to the user ending the search for a
    recipe change that makes 20-unit seeds agree on 1,121 subjects, and reporting agreement as a property of the
    sample size.
  - **N less, F level: fewer subjects add seed-specific parts outside the shared content.** The content both scans
    show is reproduced as well from half the subjects; the loss is in scan-specific or memorised directions. The
    account fails for the shared content: the 23% of C's shared content that each seed keeps alone (stage 219) is not
    set by the number of subjects in this range.
  - **N not the number of subjects, F level: the number of subjects does not set agreement between 560 and 1,121
    subjects.** The account is withdrawn, and more subjects would not be expected to help either. The cause sits in
    how the objective meets this data at any of these sizes; the next question is named then.
  - **N more, or F more: the account is wrong in direction.** Fewer subjects make the seeds agree more. Described
    with anatomy; a coarser code (as with temperature .3, stage 196) is the plain reading.
  - Anything else is described as it comes.
- **Plain explanations, named before the results.**
  - **Seed noise:** three seeds per arm; the margin is the null's.
  - **Twice the passes.** At 20,000 steps of 32 subjects, H sees each training subject about 1,140 times against
    CV's 571. It may memorise more because it sees each subject more often, not because there are fewer subjects.
    - Described: H at step 10,000 (571 passes, CV's count at step 20,000) against CV at step 20,000. Agreement was
      higher earlier in training (stage 204), so this comparison favours H, and it is read one way only. If H at
      step 10,000 still gives D_N ≤ −m with its interval below 0, the reading is "fewer subjects lower agreement even
      at equal passes". Anything else is described.
    - H and CV at step 10,000 (equal steps) are described beside it.
  - **Sparser code batches.** From 560 subjects, an anchor's 31 nearest neighbours are farther apart, so each batch
    is easier to tell apart. This is part of what fewer subjects means for this recipe. Named, not separated.
  - **The input's normative model.** The residual channel subtracts a normative model (the training mean and its
    first 16 principal components) fitted on all 1,121 training subjects. H keeps it, so its inputs carry a little of
    the other half. Named; it can only make H more like CV.
  - **The particular half.** One random draw. Described: its age, sex, diagnosis and scanner make-up against the
    1,121 (aggregates only).
  - **The last step.** Both arms export step 20,000, and stage 184 saw a seed fall late (top-1 on new subjects .875
    to .645 between steps 16,000 and 20,000). Described through the step-10,000 values above.
- **Described.**
  - For H, CV and C: a_new, s, w, a_new − s and s / w, each with its interval, and P (variance-weighted agreement)
    beside each.
  - The number of directions another seed predicts at R² ≥ .9 and at ≥ .5 on the new subjects (stage 184's count;
    C on all subjects: 5 and 17).
  - C against CV on the new subjects (the GPU; stage 220 read it level over all subjects).
  - Memorisation: stage 188's own-part drop for H (its 560 training subjects against the new subjects), beside CV's
    (1,121 against the new). The training sets differ in size; named.
  - Anatomy: stage 187's M (the FreeSurfer table, and the measures' own parts) for H against CV, as stages 205 and
    220 read it. The readout's subjects include CV training subjects that H never saw; named.
  - Each run's step-20,000 log lines: training InfoNCE, top-1 among training and new subjects, held-out loss.
- **Expectation (before results), low confidence:** N "fewer subjects, less agreement" (D_N about −.06); F "less
  shared content reproduced" (D_F about −.05); one or two fewer directions at R² ≥ .9; more memorisation; anatomy
  lower. At step 10,000 still lower, by less. Reason: the account above.
- **To build.**
  - **Trainer:** a copy of stage 220's `warm.py` (f7e9b6412679, the one CV ran) with one new option, a file of
    training-row numbers. Everything else is unchanged. Checked before submission on a stand-in bank:
    - without the option, the copy leaves stage 220's model and report exactly;
    - with it, every training batch, code-batch rebuild and gauge statistic draws only the listed rows, and the log
      names their count and the file's checksum.
  - **Export:** stage 220's `export220.py`, pointed at the copy, at steps 20,000 and 10,000. CV's step-10,000 export
    comes from its kept checkpoint.
  - **Scorer:** stage 219's `recon_check.py` with arms H, CV and C on the new subjects (gate G, rules N and F, the
    described split and counts). Stage 220's `remedies220.py` gives memorisation and anatomy for H and CV, described.
    Tests cover every reading on made-up values and run end to end on stand-in exports. The half's make-up comes from
    the bank's manifest, as aggregates only.
  - **Dry run:** the cluster's files and inputs are present, no stage 233 run or job exists, and Run:ai is logged in.
- **Runs as** three V100 jobs (about 10.5 hours each, CV's time), then one CPU scoring job. Only aggregates come back.
  Each needs the user's OK.

#### Build (16 Dec, before any run of this stage; desktop session 31465f16)

- **Files**, all in `causal/stage233/`:
  - `warm.py` (efd1949e6324): stage 220's copy (f7e9b6412679) with one option, `--train-rows FILE`, off by default.
    With it, the trainer's training split is replaced by the listed rows. That covers the training batches, the code
    batches, the gauge statistics, the prediction term's whitening sample and the log's training-subject readouts.
    The log names the rows' count and the file's sha256, and the report records them under `train_rows`. The option
    refuses a missing file, repeated or unsorted rows, rows past the split's end, and fewer rows than one batch.
  - `export233.py`: stage 220's `export220.py`, checking for this copy instead of stage 220's. For a run trained with
    `--train-rows` it also recomputes the gauge over the listed rows, after checking the rows' file against the
    sha256 the run recorded. Codes are still written for every subject of every split (1,121 + 431), in the bank's
    order.
  - `score233.py`: the scorer, with arms H, CV and C, plus H10 and CV10 (the step-10,000 checkpoints). It runs on the
    cluster (`score`, CPU) and reads the rules on the PC (`rules`).
  - `job_train.sh` (one H seed: train, export at 20,000 and 10,000, export CV's step-10,000 checkpoint of the same
    seed), `job_s233_score.sh`, `submit_s233.sh` (`DRY=1` checks only) and `wait_s233.sh`.
  - Unchanged copies: `seed_stability.py` (daf32adad324), `batches.py` (101e156ede24), `memorisation.py`
    (ae0cecd5ed06), `recon_check.py` (f96c11f2fbc5).
- **The half** (`half_rows.npy`): drawn 16 Dec on the PC (numpy 1.26.4). 560 rows, sorted; the first are 0, 1, 3, 4,
  5 and the last 1118. sha256 `8ff525932d5d38727095101c18509e016bb883224bf24cd68fbb45cdc079eec3`. The submit script
  copies it to the cluster's `adni/stage233/half_rows.npy` and checks the checksum there. Each job checks it again
  before training, and refuses to export if its log does not name it.
- **Changes to the rules, made before any run, with their reasons:**
  1. **The half's file is also on the PC.** The rules said it stays on the cluster. It holds 560 row numbers and
     nothing else: no subject IDs and no values, and anyone can draw it again from the seed. So it is drawn on the PC
     and copied to the cluster with its checksum.
  2. **TailCode's interior cells stay as the full split builds them.** TailCode reads only the grid cells that are at
     least 90% brain, found from the bank's first 300 training rows. These stay as they are, like the residual,
     which adds a third item to "two things stay as they are". Two reasons: H keeps CV's exact network, and the export
     rebuilds the model this way anyway (`code_audit.load_run`).
  3. **The export is a new file, not `export220.py` pointed at the copy.** `export220.py` refuses any copy but stage
     220's. Also, `adni_width.export` recomputes the gauge over the whole training split, which for H would bring
     the other half back in. `export233.py` changes only these two things. CV's step-10,000 checkpoint is exported by
     `export220.py`, unchanged, with stage 220's copy.
  4. **The scorer is one new file.** `score233.py` imports `recon_check.py`'s pair plans and statistics unchanged.
     It holds `remedies220.py`'s memorisation and anatomy steps (`memorised`, `arm_stats`, `anatomy`) with this
     stage's arms. H's memorisation is read on its own 560 training rows, CV's on its 1,121.
  5. **The half's make-up is narrower than the rules said.** The bank's files hold no age or sex. The make-up reads
     diagnosis group (the bank's manifest), field strength (standing for scanner), ADNI phase and ICV (stage 105's
     anchors, for the subjects that have them). It covers the half, the other half and all 1,121, as aggregates.
  6. **Gate L's quantity** is the log's `global` value: the trainer's 50-step average of the InfoNCE term. CV went
     from 9.30 / 8.98 / 8.38 at step 50 to .020 / .022 / .020 at step 20,000 (seeds 42 / 1 / 2).
  7. **More is described:** H against CV at step 10,000 (equal steps; the rules named it), and CV from step 10,000
     to step 20,000.
  8. **The margin** is the larger of .03 and stage 219's two 95th percentiles, read from `causal/stage219/sim.json`.
     That gives .03, as the rules say.
  9. **Correction to "Known before these rules"** (16 Dec, about 14:10). The rules say stage 228's runs are training.
     They had in fact left Run:ai at about 11:55, before these rules, with no error. Another session found this at
     12:40 (`HANDOFF_log.md`). None of stage 228's results exists either way, so what was known is unchanged.
- **Checks** (PC, CPU, on a synthetic stand-in bank of 64 training and 32 validation subjects; no ADNI data):
  - `check_copy.txt`: passes. Each run is 4 steps.
    - The option refuses a missing file, a repeated row, a row past the end and fewer rows than a batch.
    - Unused, the copy trains exactly as stage 220's copy: the largest difference over the saved weights and gauge
      is 0, and the reports are equal.
    - With every row listed, it trains exactly as with no option (largest difference 0), and the log names the rows.
    - With half the rows listed (32 of 64), the training split's rows read are exactly the listed ones: 32 distinct.
      The log names the count and sha256, the report records them, and the model differs from the whole-split
      run's. The validation readouts still read the other splits, as CV's do.
  - `check_export.txt`: passes. Three 4-step runs: H (this copy, 32 listed rows of 64), W (this copy, no option)
    and CV (stage 220's copy).
    - H's log names its 32 rows and the file's sha256. Its final and step-2 exports each print exactly one line
      saying the gauge was recomputed over the 32 listed rows. No other export prints one.
    - Every export has the expected shapes, finite values and the bank's subject order.
    - The gauge really changes: H exported with the listed rows' gauge and with the whole split's differ (largest
      difference 5.7).
    - Without the option nothing changes: W exported by `export233.py` and by `export220.py` gives identical codes
      (largest difference 0). CV's step-2 folder exports by `export220.py`, as the job does for CV's step 10,000.
  - `test_score233.py`: 8 tests pass.
    - They cover every reading on made-up values, the log parser and the gates, and the export's record check.
    - They also run score + rules end to end on stand-in exports (400 training and 180 new subjects). In a planted
      case, H drawn noisier than CV gives D_N and D_F near −.19, with intervals below 0. C against CV, drawn alike,
      gives about −.01.
    - The stand-in must be that large for two reasons. With 45 new subjects, the intervals at 20 units ran from −.7
      to +.7. And `memorisation.cross_view` draws as many training subjects as there are new ones, so the half must
      be at least as large as the new set (on ADNI, 560 against 431).
- **Time:** three V100 jobs of about 10.5 hours each (CV's), plus about 15 minutes of exports. Then one CPU scoring
  job of about 15–20 minutes (stage 220's took 12).
- **Dry run** (16 Dec 14:11): `DRY=1 bash causal/stage233/submit_s233.sh` passes every check. That covers the tests,
  both check files, the code on the cluster (adni_width.py, stage 220's copy and export, code_audit.py, stage187/),
  the inputs (1,121 training subjects; CV's step-10,000 checkpoints for all three seeds), and no stage 233 run, folder
  or job existing. Not submitted: the user's OK comes first.
- **Submitted** 16 Dec 14:13, after the user's "Yes, submit": `burden-s233-h-s42`, `-s1` and `-s2`, all running from
  14:13 on Tesla V100-SXM2-32GB. Each job's log names "training rows: 560 of 1121" with the half's sha256.
  `wait_s233.sh` (PID in `wait.pid`, log `wait.log`) watches them, submits the scoring job and reads the rules.
