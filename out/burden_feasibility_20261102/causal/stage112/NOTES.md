# Stage 112: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5142–5295 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 112: on real scans, does adjusting for the code remove confounding that runs through anatomy, and does the chart keep it? (no training; rules written 2 Dec about 16:10, before its code and any result; the user asked for it)

- **Why.** Finding 3 on the banks: holding the own parts is what the causal estimates need. ADNI has no known causal
  model, so the outcome is simulated on real data (the 24 Nov plan's E8d, a P0 item that has not run): real anatomy
  (stage 105's FreeSurfer anchors) and real covariates drive a simulated treatment and outcome, so the true effect is
  known. Session multiview-crl-e0; multiview-crl-62 and -b9 agreed the number.
- **Subjects.** Stage 105's main subjects (T1 and FLAIR within 30 days) with all six anchors below present after QC
  and the four covariates present. **Main: the held-out subjects** (validation plus test), whose codes no training
  saw. All subjects: described.
- **Covariates W** (from `ADNIMERGE_23Oct2024.csv`): age at the T1's date (baseline age plus the time since
  baseline), sex, years of education, APOE4 alleles.
- **Anatomy Z:** icv and the five adjusted anchors brain, ventricle, hippocampus, thickness and wmh (stage 105's
  main targets). Asymmetry is left out: no code reads it (stage 105).
- **Own parts U_j,** for each of the five adjusted anchors: its residual on icv, the other four and W, by RBF kernel
  ridge cross-fitted in 5 folds over the subjects used. Anatomy specific to one structure, the counterpart of the
  banks' own parts.
- **Tasks** (`simulate_tabular`'s effect task with real covariates; 20 seeds each; effect 1, confounding 1, overlap
  .1, no heterogeneity):
  - the image score S and the covariate score C are each a seeded-sign, equal-weight sum of standardized columns,
    restandardized;
  - treatment: Bernoulli with propensity .1 + .8 × logistic(S + C); outcome: S + C + treatment + N(0, 1). The true
    effect is 1 for every subject;
  - **G, general anatomy:** S over the six columns of Z;
  - **O_j, one structure's own part,** for each of the five: S = U_j alone.
- **Adjustment sets,** each with W: AIPW with 5 cross-fitting folds (`eval.causal.effect_estimation.estimate_ate`,
  learner rbf; linear described), on the same folds for every set within a seed.
  - W alone: it leaves the anatomy's confounding, so it is the reference.
  - Z, the anchors themselves: the oracle.
  - Each pick's code, per view: 16 units s2 and 20 units s42 (stage 90's picks).
  - Its untrained twin, as stage 105 built them.
  - Its method chart, as stage 105 read them: 11 units from 16 units s2, 14 from 20 units s42.
  - Described only: each view's 64 image PCA scores, the 32-unit pick s1 and its chart at 24.
- **Measure:** for each task and set, the bias, the mean over seeds of (estimate − 1). In this design the
  confounding is positive in every seed, so the bias does not cancel across seeds. **The share of confounding
  removed is 1 − bias / bias of W alone.** Also reported: the seeds' spread, 95% interval coverage, and the oracle.
- **Calibration** (not a rule): the oracle should remove at least .80 in every task. Where it does not, that task
  is too noisy at this sample size. It is reported and kept out of the rules' counts, and if that leaves G
  unreadable, the read is a design failure.
- **Rules:**
  - **E1, the code adjusts for anatomy (task G):** for each pick and view (4 codes), the code removes at least .10
    more than its untrained twin. 4 of 4: works. 2 or fewer: fails. 3: unresolved.
  - **E2, it adjusts for single structures (tasks O):** count the cells (pick, view, structure; 20 in all) where the
    code removes at least .10 more than its twin. 15 or more: works. 10 or fewer: fails. Otherwise unresolved.
  - **E3, the method's chart keeps it:** for each task, pick and view (24 cells), compare the chart's share with its
    parent's. Works if every cell is within .05 of its parent (none lower by more than .05). Fails if any cell is
    more than .10 lower. Otherwise unresolved. These are stage 105 H2's thresholds.
- **Expectation** (confidence moderate):
  - E1 works. Stage 105's codes read anatomy far above their twins, though the twins already read head size and the
    ventricles.
  - E2 unresolved: ventricle, hippocampus and brain pass; thickness (read weakly by every code) and wmh in T1 fail;
    wmh in FLAIR passes.
  - E3 works or unresolved, the risk being thickness (stage 105's largest drop, .055).
  - The oracle removes about .9, and W alone removes some of G's confounding through age and sex but none of the
    O tasks' (by construction).
- **Where it runs** (the user's call). The per-subject inputs are on the cluster (`adni/`), and ADNI per-subject
  data stays there without the user's explicit OK. Either:
  - **(a)** a Run:ai job in the container (the twins on its GPU, then CPU scoring), copying back only aggregates; or
  - **(b)** as stage 105 on 2 Dec: copy the inputs to `/data/natalia/stage112_pc/` (outside the repo) with sha256
    checks, rebuild the twins on the RTX 3090 and score on the PC, then delete the copies after the read.
  - Either way only aggregates (shares, biases, counts) enter `causal/stage112/`, checked for anything shaped like a
    subject ID first.
- **Files** (`causal/stage112/`): `adni_confounding.py` (reuses `adni_anchors.py`'s loaders and picks unchanged)
  and `test_adni_confounding.py` (10 tests). The route's job script is written once the user picks the route.
- **Amended 2 Dec about 16:15, before any ADNI data was read:** with a task left out by the calibration, E2 counts
  the cells left at the same shares, 75% or more works and 50% or fewer fails (15 and 10 of 20), and E3 counts the
  calibrated tasks' cells. The scores' seeds: one draw per seed of the signs (shared by every task and subset), and
  one of treatment and outcome noise.
- **Smoke, 2 Dec about 16:12** (toy subjects in ADNI's layout, no ADNI data; `adni_confounding.py smoke`): a check
  of the code, not of ADNI. It ran end to end, both subsets and both learners.
  - The oracle removes .91–1.09 in every task, and W alone leaves .51–.72 of bias.
  - The toy code beats its twin by .37–.86, so E1 and E2 work.
  - E3 fails, as it should: the toy chart is the code's first k + 1 units, built to drop content.
- **Ready 2 Dec about 16:15; not run.** It waits for the user's choice of route ((a) or (b) above).
- **Route (a), the user's choice about 16:15 ("Run:ai job"). Submitted 2 Dec 16:16 as `burden-s112`.**
  - `submit_s112.sh` checked, read-only:
    - the three picks' exports, runs and charts;
    - the anchor table (9b483b2b54c1);
    - the bank's manifest and bases;
    - `eval/causal/effect_estimation.py`, equal on both machines (9abe312da47e);
    - no earlier output.
  - It then copied `adni_confounding.py` (dd77fe1a7c43), the PC's `adni_anchors.py` (da8b2c4ebbc8) and
    `job_s112.sh` (24e1e852d23f) to the checkout's untracked `stage112/`, and ADNIMERGE (6aa20ed578b2) to
    `adni/stage112/`.
  - The job builds the three twins with the cluster's tracked `warm.py` and `code_audit.py`, then scores with 16
    workers.
  - `fetch_s112.sh` copies `score.json` and `s112.txt` back once the log says DONE, after checking each for anything
    shaped like a subject ID.
- **Read 2 Dec about 16:40 (`causal/stage112/s112.txt`, `score.json`): a design failure, caught by the
  calibration.** The job ran in about 20 minutes.
  - The oracle (the anchors themselves) removed −.02 of task G's confounding. In the O tasks it removed −.70 to
    .34, except O:brain (.83).
  - So G and four of the five O tasks were left out. E1 is unreadable, and E2 and E3 rest on O:brain alone and mean
    nothing. No result about the codes stands.
  - **Cause 1, my bug.** `estimate_ate` puts the image block on one common scale, which is right for a code. The
    anchors went in raw (icv in mm³, thickness in mm), so the oracle in effect saw icv and brain alone. They must be
    standardized first.
  - **Cause 2, coverage.** Only 128 held-out subjects (487 in all) had all six anchors and the four covariates.
    Counted on the cluster, aggregates only:
    - 1,107 of the 1,505 same-visit subjects have all six anchors;
    - ADNIMERGE (Oct 2024) has no row at all for 723 of the 1,505, the later enrolments;
    - 181 more lack APOE4.
  - **Proposed rerun (112b), for the user to approve:**
    - the anchors standardized;
    - the covariates from the PC's newer ADNI tables (`siemens/data_adni/demographics.csv` and `apoe.csv`, Jan 2026,
      which include ADNI4), copied to the cluster as ADNIMERGE was;
    - the same rules.
- **Stage 112b, approved 2 Dec about 16:44 ("Rerun, all four covariates"), before any of its results.**
  - **Unchanged:** the rules, the tasks, the subjects' definition and the four covariates (age, sex, education,
    APOE4).
  - **Changed:**
    - the anchors enter the oracle set standardized (`adjustment_sets`; the bug);
    - the covariates come from `demographics.csv` (PTGENDER 1 or 2, PTDOB month and year, PTEDUCAT; each field from
      the subject's last valid row) and `apoe.csv` (GENOTYPE; the 4 alleles counted);
    - age is the T1's date minus the 15th of the birth month;
    - stage 112's three twins are reused.
  - **Tests:** 12 pass, including a regression test of the bug. In a toy task, raw-scale anchors remove under .6 of
    the confounding and standardized ones over .85.
  - **Scripts:** `job_s112b.sh`, `submit_s112b.sh` and `fetch_s112b.sh`. The aggregates come back as
    `causal/stage112/b_score.json` and `b_s112b.txt`.
  - **Submitted 16:45 as `burden-s112b`.** It queued behind stage 111's GPUs, then ran 18:05–18:06: the twins were
    reused, and scoring took about a minute.
- **Read 2 Dec about 18:10 (`causal/stage112/b_s112b.txt`): E1 works, E2 unresolved (11 of 20), E3 fails.**
  - **Subjects:** 226 held-out (main) and 826 in all (described), up from 128 and 487.
  - **Calibration:** every task is calibrated. The anchors remove .83–1.36 of the confounding (rbf), and their
    interval covers the truth in .95–1.00 of seeds.
  - **E1, general anatomy (G):** every pick and view beats its twin by at least .10 (+.41 to +.69). The codes remove
    .38–.63 of G's confounding; their twins remove −.12 to .11.
  - **E2, single structures:** 11 of 20 cells pass, so it is unresolved.
    - Ventricle passes 4 of 4: the codes remove .77–1.05.
    - wmh passes 3 of 4: FLAIR at both picks, T1 at 16 units. The codes remove .11–.41.
    - Hippocampus passes 2 of 4 and brain 2 of 4, both FLAIR only. The codes remove −.02 to .18 and .07–.31.
    - Thickness passes 0 of 4: the codes remove .02–.17.
  - **E3, the chart:** it fails by the letter. The worst drop is −.36, ventricle at 20 units in FLAIR; six cells drop
    more than .10, all on the O tasks.
  - **Described:**
    - **The twins are erratic at this size.** Their shares range from −.94 to 1.83, for example 20 units T1 on
      O:brain. Several E2 cells turn on the twin's swing more than on the code.
    - **On all 826 subjects** the twins are steady (−.06 to .21), and every chart stays within .05 of its parent in
      every task. The held-out drops are within this sample's noise, but the rule reads the held-out subjects.
    - **The image summary** (64 PCA scores per view) removes as much as the codes or more: G .78 / .89 held-out and
      .35 / .43 in all, against the codes' .38–.63 and .35–.39.
    - **The linear learner** gives the same picture.
  - **Expectation:** E1 right and E2's verdict right. Within E2, ventricle and FLAIR's wmh passed as expected, but
    brain and the hippocampus did worse than expected. E3 wrong: it fails rather than works or unresolved.
  - **Reading.**
    - On real scans, adjusting for the code removes about half of the confounding that runs through general anatomy,
      and most of what is specific to the ventricles. It removes little that is specific to brain volume, the
      hippocampus or cortical thickness.
    - The image's own 64 principal components do as well, as stage 105 found for reading the anchors.
    - The chart's loss on the held-out subjects is not seen on all subjects. At 226 subjects the comparison is too
      noisy to tell a chart's loss from estimation noise.
    - The plan's E8a (3-fold ADNI training, so that every subject gets an out-of-sample code) would put the main read
      on about 826 subjects. That needs new training and is the user's call.

