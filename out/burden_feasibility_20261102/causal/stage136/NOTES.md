# Stage 136: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7616–7763 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 136: does a wider reconstruction code close stage 123's gap? (16 units; rules written 5 Dec about 17:08, before its code ran and before any result; the user said "Sure" to writing the rules for a 16-unit synthetic autoencoder; submission needs the user's OK)

- **Why.**
  - Stage 135 found that the gap between stage 123's autoencoder and contrastive codes (effect bias .19–.21 against
    .07–.09) is missing content.
  - Every 8- and 10-unit autoencoder code has three weak own parts: burden, thickness, and sulcal width in T1 or
    ventricle in FLAIR. The autoencoder also carries each view's style (R² .84).
  - If the deficit is a matter of width (style taking the units), a 16-unit autoencoder holds the content. The paper
    would then claim "contrastive needs fewer units", not "reconstruction misses content".
  - Against this: from 8 to 10 units none of the three moved.
- **Arm, AE16:** stage 123's `ae_bank.py` and `job.sh`, unchanged, with `--content-units 16`.
  - The cluster's copies in `stage123/` are checked against 755cbae2615f and c19dc28cd4b5.
  - The recipe's encoder, one decoder per view, 20,000 steps.
  - Seeds 76–80, in one Run:ai A100 job of five runs (`burden-s136-ae16`), as stage 123's jobs ran.
- **Reference, C16:** stage 99's contrastive 16-unit codes: seeds 76–80, A100, the same bank, all five complete.
  Stage 123's 8- and 10-unit codes, with stage 135's readouts of them, give the trend.
- **Measures** (existing tools unchanged, as stages 123 and 135):
  - bundles, and stage 96's kernel readout;
  - stage 135's per-factor own parts, and the count of own-part directions below .40;
  - `style_audit.py`;
  - the effect task with stage 123's settings (rbf learner), AE16 and C16 in one call;
  - discovery with the rbf decoder;
  - stage 135's decomposition (noise placebos, burden, the other six, all seven) on both arms.
- **Rule W, the gap at 16 units:** per view, the mean bias of the five AE16 codes minus that of the five C16 codes.
  - At most .02 in both views: **width closes the gap.**
  - At least .08 in both views: **width does not close it** (stage 123's gap was .10–.13).
  - Otherwise: **partly.**
- **Rule K, weak own parts:** the median, over the five AE16 codes and both views, of the number of own-part
  directions below .40. In stage 135 this was three for every 8- and 10-unit autoencoder code, and 0–1 for the
  contrastive codes.
  - At most 1: **the autoencoder holds the content at 16 units.**
  - At least 3: **it still loses three.**
  - Otherwise: **partly.**
- **Reading, fixed now:**
  - W closes and K holds: stage 123's gap was width. At |C| + 1 to + 3, reconstruction lacks room because it keeps
    style.
  - W does not close and K still loses three: the objective, not the width.
  - Anything else is reported as mixed.
- **Described:**
  - per-factor own parts at 8, 10 and 16 units;
  - style at 16 (do the added units carry style or content?);
  - stage 96's completeness count;
  - discovery F1;
  - the decomposition;
  - AE16 against stage 97's 10-unit contrastive codes;
  - covariance spectra;
  - the training curves.
- **Expectation** (confidence moderate): width does not close the gap, and K still loses three. From 8 to 10 units
  none of the weak own parts moved, so the added units go to what dominates the image (style, large anatomy), not to
  the faint factors.
- **Run:**
  - One A100 job, about 3–4 hours as stage 123's took.
  - Then `score_s136.sh` scores on the PC (about 30–60 minutes). `wait_s136.sh` starts it when the five runs are back.
  - Files in `causal/stage136/`. **Submission needs the user's OK.**
- **Ready, 5 Dec about 17:12; not submitted.**
  - `test_width_gap.py` passes (3 tests): rules W and K and the reading on stand-in score files; stage 99's five C16
    bundles have stage 123's rows exactly (z_content and z_own) and 16-unit codes.
  - Smoke test on real codes, with stage 123's AE10 s66–70 against stage 97's p10 standing in for AE16 and C16 (in
    the scratchpad): the CLI effect run, stage 96's measure, then `width_gap.py measure` and `rules`, about 2 minutes.
    - The decomposition's plain sets equal the CLI run exactly, and the per-factor readout equals stage 96's measure
      exactly.
    - Its numbers reproduce stage 135's.
  - `bash -n` passes on all three scripts. The submit script makes read-only checks first and copies nothing to the
    cluster: it runs the cluster's `stage123/` files only if they match the PC's.
  - Stage 123's AE runs took 8,200–12,800 s each, so expect about 3.5 hours of training once the job starts.
  - Files: `width_gap.py` f351dc88e3c7, `submit_s136.sh` bc7033bff194, `wait_s136.sh` 46881a6b294c, `score_s136.sh`
    bcd63483f2ee.
- **Submitted 5 Dec 17:54** as `burden-s136-ae16`, after the user said "Submit it". Every read-only check passed:
  tracked `warm.py` 69506dc92387, and `stage123/ae_bank.py` 755cbae2615f and `job.sh` c19dc28cd4b5 on both machines.
  - `wait_s136.sh` is watching from the PC (log `causal/stage136/wait.log`). It copies the five runs back and starts
    `score_s136.sh`, which writes `causal/stage136/rules.txt`.
- **Preempted 5 Dec 19:30; no run finished** (found 21:10, when the watcher stopped).
  - **What happened.** Run:ai's events: at 19:30:24, the pod on dgxa100-a "was preempted and rescheduled due to bin
    packing (resource consolidation)". At 19:30:37 it restarted on dgxa100-c.
  - The runs were then at steps 14,000 (s76, s77, s79), 12,000 (s80) and 10,000 (s78). The validation losses were
    falling normally, with no traceback.
  - The restart ran stage 123's `job.sh` from the top. Each `ae_bank.py` stopped on its own first-attempt run folder
    ("... exists"), by design, and `job.sh`'s `>` overwrote the five training logs with that line.
  - The job ended "Completed" at 19:30:42. The watcher stopped at 21:06 ("no run log changed for 90 minutes") and
    did not score: the rules read all five seeds.
  - The first attempt's checkpoints (steps 10,000–14,000) are on the cluster. They are not used: `ae_bank.py` saves
    no optimizer state, so a resume would not be the recipe.
- **Rerun, ready 5 Dec about 21:30; needs the user's OK** (the one rerun `wait_s136.sh` allows):
  - The same five runs as `burden-s136-ae16-r1`, with stage 123's `ae_bank.py` and `job.sh` unchanged.
  - They are called through `job_s136.sh` (5ff2c282e905), which makes another restart safe. Each time the pod starts,
    a seed whose log ends in DONE is kept. Any other seed's run folder and log go to `runs/stage136_preempted/`
    (stamped, not deleted), and `job.sh` trains those seeds again from step 0. The job log is appended to, not
    overwritten.
  - A preemption during the rerun costs time, not the stage. If the rerun fails any other way, stage 136 is reported
    unread.
  - `resubmit_s136.sh` (7fad480e5ff2) does the following:
    1. Repeats `submit_s136.sh`'s read-only checks. It also checks that the old job is Completed, that no stage 136
       log ends in DONE on either machine, and that the cluster has no different `stage136/job_s136.sh`.
    2. Moves the first attempt's five run folders and logs into `runs/stage136_preempted/` on the cluster
       (`*.attempt1`).
    3. Copies `job_s136.sh` to the cluster's `stage136/` and checks its checksum.
    4. Moves the PC's copies of the first attempt's logs to `causal/stage136/logs/attempt1/`.
    5. Submits the job, and starts `wait_s136.sh` with `JOB=burden-s136-ae16-r1` (log `wait_r1.log`), which starts
       the unchanged `score_s136.sh`.
  - `wait_s136.sh` now takes the job's name from `JOB` (fd59ca07e901); before, it was fixed. Nothing else changed.
  - Tested on the PC:
    - `job_s136.sh` on a stand-in tree with a stand-in `job.sh`. A fresh start trains all five seeds. A start after
      all five finished trains nothing. A start with s76–77 finished, s78–79 unfinished and s80's log missing keeps
      s76–77, moves s78–80 aside and trains those three.
    - A dry run of `resubmit_s136.sh` against a stand-in cluster tree, with stub ssh and runai, passes its checks and
      prints the planned commands.
    - The printed move-aside command, run on that stand-in tree, moves all ten items. Run a second time, it moves
      nothing.
  - Expect about 2.7–3.5 hours of training once the job starts (stage 123's runs took 8,200–12,800 s; the slowest
    first-attempt run was at step 10,000 after about 4,900 s), then 30–60 minutes of scoring.
- **Rerun submitted 6 Dec about 23:33** (the user logged in: "Yes I've logged in do what you need to do").
  - `resubmit_s136.sh` passed every check: the old job Completed, the tracked `warm.py` 69506dc92387, and
    `stage123/ae_bank.py` 755cbae2615f and `job.sh` c19dc28cd4b5 on both machines.
  - The first attempt's five run folders and logs are now in the cluster's `runs/stage136_preempted/` (`*.attempt1`).
    The PC's copies of its logs are in `causal/stage136/logs/attempt1/`.
  - The job is `burden-s136-ae16-r1`. `wait_s136.sh` is watching (log `causal/stage136/wait_r1.log`) and starts
    `score_s136.sh` when all five runs are back.
- **Read 7 Dec about 01:50** (`causal/stage136/rules.txt`). The rerun was not preempted. All five runs reached step
  20,000 (6,300–6,960 s; last validation loss .0045–.0049 in T1 and .0050–.0059 in FLAIR), came back and were scored
  at 01:48. Both replicas pass: the decomposition against the command-line run, and the per-factor readout against
  stage 96's measure.
  - **Rule W: width does not close the gap.** The mean effect bias (rbf learner) is .173 for AE16 against .083 for
    C16 in T1 (+.090), and .180 against .069 in FLAIR (+.111). At 8 and 10 units the gap was +.10 to +.13.
  - **Rule K: it still loses three.** The median number of own-part directions below .40 is 3 per AE16 code and view
    (2–3), against 0 in every C16 code.
  - **Reading, as fixed before: the objective, not the width.**
  - **Described:**
    - Own parts per factor (kernel, mean over codes), AE16 T1 / FLAIR:
      - burden −.08 / −.03: never read, at 8, 10 or 16 units;
      - sulcal width .19 / .54;
      - thickness .46 / .39;
      - ventricle in FLAIR .19;
      - temporal .70 / .65;
      - brain and left–right at least .90.
      - C16 reads every own part at .67 or more.
      - From 8 to 16 units the autoencoder gains in thickness (T1 .33 → .46) and temporal (.64 → .70 in T1,
        .57 → .65 in FLAIR). Burden does not move.
    - Complete (stage 96's kernel rule): AE16 0 of 5, C16 5 of 5.
    - Style stays: the largest own-style excess is .86 for AE16 (.85–.87), as at 8 and 10 units (.84), against .01
      for C16.
    - Discovery F1 (image–tabular, rbf decoder): AE16 .67 / .61, against C16's .95 / .96.
    - Decomposition, T1: the true burden factor added to AE16 brings its bias from .173 to .120, and every true
      factor brings it to .002. The gap is missing content, as in stage 135.
    - Covariance effective rank: AE16 4.08, C16 4.12. The spectra still cannot tell them apart.
  - **Against the expectation:** both right.
  - **For the paper (`paper/CLAIMS.md` B3):** the synthetic baseline holds at 8, 10 and 16 units. A reconstruction
    code twice the factor count still never reads lesion burden, still carries style, and keeps the causal gap.

