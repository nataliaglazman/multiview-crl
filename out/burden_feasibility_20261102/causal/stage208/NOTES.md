### Stage 208: do the codes read the hippocampal subfields beyond FreeSurfer's table, and is stage 207's 1 mm-only content that finer anatomy? (no training; rules written 14 Dec about 13:00, before this stage's code, its simulation or any of its results; the user asked for readouts finer than FreeSurfer, put the ASHS subfield and tau PET tables in `new_data_3/`, said "evaluate what we cna use", then "yes" to writing the rules and copying the two tables to the cluster, multiview-crl-e0)

- **Why.**
  - Stage 207: about 9% of a 1 mm contrastive code is content that the other 1 mm seeds share and the 2 mm codes do
    not predict. Only about a sixth of it is linear in FreeSurfer's table; most of it is unnamed.
  - The user's ASHS table (UPenn's subfields, segmented on the separate high-resolution T2 hippocampal scan) is a
    yardstick finer than FreeSurfer's table.
  - The PC evaluation (HANDOFF_log 14 Dec 12:54; aggregates only) found:
    - FreeSurfer's whole table predicts the MTL cortex (ERC, BA35, BA36, PHC) and the subiculum at held-out R²
      .15–.49 only;
    - what the table leaves agrees between the two sides at r .29–.53.
  - **Known before these rules:** that evaluation; the QC scale (decoded 12:58 from the raters' comments: 0 unusable,
    1 poor, 2 okay, 3 good, 4 very good, −1 no T2 scan); stages 157, 173, 187 and 207. No code has been read against
    either table.
- **Tables** (on the cluster at `adni/stage208/tables/`, copied 12:56, sha256 equal to the PC's):
  - `ADNI_PICSLASHS_14Dec2026.csv` 35d1810a1863;
  - `ADSP_PHC_PET_Tau_Detailed_14Dec2026.csv` 74ce6e622518.
- **Subjects and matching,** from stage 105's `anchors.csv` (each subject's bank T1 date) inside the job:
  - **ASHS:** the subject's row nearest the bank T1 date, within 30 days, with all 14 core volumes and both sides' T2
    QC at least 2. Described: every QC level, and the rows on the bank's own T1 image (`IMAGEUID_T1`).
  - **FreeSurfer's table:** stage 138's measures as stage 187 reads them (`shared_measures.raw_measures`,
    `own_parts.table`, the same-visit subjects).
  - **Acquisition:** stage 125's one-hot table (site, T1 and FLAIR protocol, ADNI4 protocol, phase, field strength).
  - **Tau (described):** flortaucipir only (the file: "DO NOT COMBINE TRACERS"), image QC 1, the scan nearest the
    bank T1 date within 90 days.
  - Subjects for the subfields need ASHS, FreeSurfer's table and acquisition; for tau, the same with tau.
- **Targets.**
  - **Subfields:** CA1, DG, SUB, ERC, BA35, BA36 and PHC, each side (14), as log volumes. CA2 (median 1 mm³), CA3
    (50 mm³), MISC and SULCUS are left out.
  - **Beyond FreeSurfer (the rules' form):** each log volume minus its prediction from FreeSurfer's whole table
    (standardized, with log icv), log ASHS ICV and the acquisition one-hot.
    - The prediction is ridge (penalty by leave-one-out), cross-fitted over the subjects on the readout's five folds.
    - Acquisition is in the residualization, because stage 207's 1 mm-only part reads acquisition (.09).
  - **Whole (described):** each log volume adjusted for log ASHS ICV alone, the same way.
  - **Tau (described):** log SUVR of the entorhinal cortex (equal to Braak I/II in this table) and the meta-temporal
    region, whole and beyond FreeSurfer.
- **Representations** (exports on the cluster; nothing is trained). **Gate I:** all hold the same subjects in one
  order, or the job stops.
  - **C2:** 2 mm contrastive, stage 131, seeds 42, 1, 2. **C1:** 1 mm contrastive, stage 157, seeds 42, 1, 2.
  - **A2:** 2 mm autoencoders (`stage157/ae96_u20_s*`), seeds 42, 1, 2. **A1:** 1 mm autoencoders
    (`stage157/ae192_u20_s*`), seeds 42, 1, 2.
  - **J_s,** for each 1 mm seed s: the three 2 mm contrastive codes with 1 mm seed s added (80 units per view).
    **J′_s:** the same with that 1 mm code's subjects shuffled (one permutation, seed 208). J′_s carries J_s's extra
    width without its content.
- **Readout:** stage 187's (`retrain.read`).
  - K′ kernel per representation and view, cross-fitted over the subjects with targets.
  - Five folds (`code_to_code.fold_list`); 1,000 resamples of those subjects (seed 181), shared by every
    representation, so every difference is paired.
  - **M(group):** the mean over the 14 targets of the seeds' median view-averaged R² (`width.per_measure`).
  - **M(s):** the same for one seed alone.
- **The margins** come from a simulation on the PC, before any ADNI result (`subfields208.py simulate`).
  - **Codes:** stage 207's generator at spread 0.6 (W .86). The 1 mm seeds hold extra content of their own at .09 of
    their variance (stage 207's A1).
  - **Targets:** 14, each a nonlinear function of the shared content plus noise. The noise is set so that the codes
    read them at about .05 (the 2 mm M).
  - **Subjects:** 900, the PC's estimate of subjects with every table (the real count is reported).
  - **Null:** the targets do not depend on the 1 mm-only content.
    - **m_F:** the 95th percentile of |Δ_F| over at least 60 null runs.
    - **m_P:** the 95th percentile of P.
  - **Power:** part of each target (.02 or .05 of its variance) comes from the 1 mm-only content. At least 20 runs
    each; the share read as "1 mm reads more" and "carries" is reported.
- **Rule F (1 mm against 2 mm, subfields beyond FreeSurfer):** Δ_F = M(C1) − M(C2).
  - **1 mm reads more:** Δ_F ≥ m_F, its interval above 0, and each 1 mm seed's M(s) above each 2 mm seed's.
  - **1 mm reads less:** the mirror.
  - **No difference beyond noise:** |Δ_F| < m_F.
  - Otherwise unresolved.
- **Rule P (does the 1 mm-only content read the subfields beyond FreeSurfer?):** P_s = M(J_s) − M(J′_s); P = the
  median over the three 1 mm seeds, with its interval.
  - **Carries subfield anatomy:** P ≥ m_P with its interval above 0.
  - **Does not:** P < m_P.
  - Otherwise unresolved.
- **Gates:**
  - **I** (above);
  - **S:** at least 500 subjects for the subfields, or nothing is read;
  - **T:** the simulation has at least 60 null runs and 20 power runs per size.
- **Reading (fixed before results):**
  - **The 1 mm-only content is finer MTL anatomy:** F "reads more" and P "carries".
  - **1 mm-only content reads the subfields, but 1 mm as a whole reads them no better:** P "carries", F not "more".
  - **1 mm reads the subfields better, but not through its own content:** F "more", P "does not".
  - **Not this anatomy:** F "no difference" (or "less") and P "does not". The 1 mm-only content is something else,
    or anatomy this table does not measure.
  - Anything else is described as it comes.
- **Described:**
  - M of every group on the beyond-FreeSurfer and whole targets, per target and per side;
  - D = M(C) − M(A) at each resolution (contrastive against autoencoder);
  - Δ_F and P on the whole targets;
  - every group on tau (entorhinal, meta-temporal; whole and beyond), and Δ_F and P there;
  - the subjects at each step and the QC-level counts;
  - the targets' left–right agreement after the residualization;
  - the beyond-FreeSurfer targets with the table removed by K′ instead of ridge (the nonlinear check below).
- **Plain explanations, named before the results:**
  - **Seed and subject noise:** m_F and m_P from the null, the intervals, and the seeds apart.
  - **FreeSurfer removed only linearly:** a code could read nonlinear functions of the table's anatomy that the
    residual keeps.
    - This inflates both resolutions. It moves Δ_F only if one resolution reads nonlinear table anatomy better.
    - Described: the targets with the table removed by K′.
  - **Scanner:** the acquisition one-hot is in the residualization.
  - **A different network, not a finer image** (stage 207): unchanged. Rules F and P cannot separate the two.
  - **T2-scan quality:** the codes do not see the T2 scan, so its errors only add noise to the targets. QC ≥ 2
    removes the worst.
- **Expectation (before results), low confidence:**
  - the codes read the beyond-FreeSurfer parts weakly (M about .03–.06);
  - F: no difference beyond noise, or a small gain;
  - P: under m_P ("does not");
  - D: about zero.
  - Reading: "not this anatomy".
- **Amendment A1 (14 Dec 13:07, after calibration runs on synthetic codes, before the full simulation and any ADNI
  result).**
  - **The generator's 1 mm seeds now match stage 207's real numbers.**
    - The rules' generator gave the 1 mm seeds the 2 mm spread and a 1 mm-only share of .09: W .85, X .78, A1 .08.
    - Real (stage 207): W .814, X .712, A1 .091, A2 .017.
    - Now: spread .7 and share .12 for the 1 mm seeds, giving W .818, X .722, A1 .099, A2 .013 (one calibration run).
    - The 2 mm seeds keep spread .6 (W .87).
  - **Three signal levels, not one.**
    - The real M of the beyond-FreeSurfer targets is unknown before the job, and the margins scale with it.
    - The simulation runs at signal shares .075, .115 and .17, which give a 2 mm M of about .017, .047 and .09 in
      calibration runs.
    - m_F and m_P are taken from the level whose null M(C2) is nearest the real M(C2). Each level has at least 60 null
      runs and 20 power runs per size; gate T applies to each.
  - **What the calibration runs showed about the null** (seen before the full simulation, which is why the margins
    come from it):
    - Δ_F leans negative (about −.007 to −.010), because the 1 mm codes are noisier copies of the shared content.
    - P leans positive (about +.005 to +.008), because adding any extra noisy copy of the shared content helps the
      readout a little.
    - Rules F and P are unchanged; their margins absorb both leanings.
  - `subfields208.py` at the simulation's start: cb963b7a01a9 (a comment's time corrected since).
- **Built (14 Dec 13:10, multiview-crl-e0).**
  - `subfields208.py` (107333f0ee06): matching, targets, the readout's statistics, the simulation and the rules.
    `sim_run` now passes n explicitly; the running simulation is unaffected (same values).
  - `test_subfields208.py` (13 tests pass):
    - J and J′ (only the 1 mm block is shuffled, by one permutation for both views);
    - M, Δ_F, P and D on constant reads;
    - every verdict and reading;
    - ASHS matching (the nearest row in the window, QC on both sides, missing volumes, the exact-image flag, the
      counts) and tau matching (tracer, QC, window);
    - the residualization removes its covariates and keeps the rest;
    - the score end to end on stand-ins writes no subject ID and reads planted subfields;
    - gate S stops the job;
    - a planted 1 mm-only content raises P and Δ_F in the simulation;
    - the rules take their margins from the nearest level.
  - Job scripts:
    - `job_s208.sh` (CPU, 8 cores);
    - `submit_s208.sh` (`DRY=1` for the checks). It checks the stage187 modules and `panel_check.py` against the
      PC's, the two tables against `new_data_3/`, and the 1 mm exports against stage 192's checksums;
    - `wait_s208.sh`.
  - The simulation (70 null and 2 × 20 power runs at each of the three levels) has been running since 13:07. The job
    needs the user's OK.
- **Simulation (13:07–13:47, PC, synthetic, before any ADNI result; `sim.json`).** 70 null runs and 2 × 20 power runs
  at each level.

  | signal | null M (C2 / C1) | null Δ_F, median | null P, median | m_F | m_P | power .02 (F more / P carries) | power .05 (F / P) |
  |---|---|---|---|---|---|---|---|
  | .075 | .019 / .015 | −.005 | +.006 | .0088 | .0113 | .20 / 1.00 | 1.00 / 1.00 |
  | .115 | .051 / .045 | −.007 | +.007 | .0117 | .0110 | .05 / .95 | .95 / 1.00 |
  | .17 | .094 / .085 | −.009 | +.006 | .0150 | .0095 | .00 / 1.00 | .90 / 1.00 |

  - At every level the null reads "no difference / does not" in 62 of 70 runs. The other 8 split as 4
    "no difference / carries" (P's false-positive rate about 6%) and 4 "1 mm reads less / does not".
  - The "reads less" false positives come from the null's negative lean of Δ_F (noisier 1 mm codes). A real "1 mm
    reads less" therefore needs Δ_F well beyond m_F before it means less anatomy, not just noisier codes; read it with
    the null's median beside it.
  - **P is the sensitive test.** It finds a 1 mm-only content of .02 of the target's variance in 95–100% of runs; F
    finds it in 0–20%, and finds .05 in 90–100%.
- **Submitted (14 Dec 13:50, multiview-crl-e0).** The user said "yes" to the dry run and submission.
  - The first dry run stopped at `panel_check.py`: the cluster keeps it at `stage90/panel_check.py` (92e7c6423f08,
    equal to the PC's), not at the burden root.
  - The job's path now has `stage90` after `stage187`, and the job checks `panel_check` comes from `stage90`. The
    check reads that copy.
  - The second dry run passed every check: the stage187 modules, panel_check, both tables, and the three 1 mm exports
    against stage 192's checksums.
  - `submit_s208.sh` copied `subfields208.py` (107333f0ee06) and `job_s208.sh` (f178c0e7d56c), then submitted
    `burden-s208` (CPU).
  - `wait_s208.sh` (PID in `wait.pid`) reads the rules.
- **Read (14 Dec 13:54, multiview-crl-e0; `rules.txt`, `rules.json`, `score.json`).** The job ran 13:50–13:52
  (subfields 72 s, tau 14 s).
  - **Subjects:** 1,613 bank subjects have an ASHS row; 1,402 are within 30 days; 1,383 have every core volume; 1,203
    have QC ≥ 2 on both sides (1,088 of them on the bank's own T1 image). With FreeSurfer's table (982) and
    acquisition, 778 remain (566 training, 212 held out). Tau: 637 within 90 days, 417 with the table.
  - **Gates:** I, S (778 ≥ 500) and T pass.
  - **Subfields beyond FreeSurfer (the rules' form):**
    - M: C2 −.042 [−.066, −.030]; C1 −.034; A2 −.034; A1 −.033. Every code reads below zero.
    - Δ_F +.008 [+.001, +.018]; P +.016 [+.007, +.026] (seeds 42/1/2: .019/.016/.010).
    - The margins came from the lowest level (null M .019), the nearest to the real −.042: m_F .0088, m_P .0113.
  - **RULE F: NO DIFFERENCE BEYOND NOISE. RULE P: CARRIES.** Reading: "1 mm-only content reads the subfields, but 1 mm
    as a whole reads them no better".
  - **A defect, found after the results (post hoc; the verdicts above stand as written, but I do not trust P's
    margin here):**
    - Every code reads the beyond-FreeSurfer targets below zero. The most negative are the subfields FreeSurfer's
      table explains best (CA1 −.06 to −.09, DG −.04 to −.08); the least are those it explains least (ERC, BA35 about
      0).
    - The cause is the targets' construction. The residualization was cross-fitted on the readout's own five folds,
      so each training fold's targets carry what the residualizer learned from the test fold. The more the table
      explains, the larger the negative bias.
    - **Synthetic check (about 13:53, PC, no ADNI data):** 778 subjects, a 200-column table explaining .47 of 14 targets,
      and a code that reads the anatomy and nothing beyond it.
      - The code reads the raw targets at +.285.
      - Beyond the table, the job's construction gives −.053; residualizing on other folds gives −.042; residualizing
        inside each readout fold gives −.019.
      - So the real −.03 to −.04 is what a code with nothing beyond the table would show.
    - The simulation's targets were not residualized, so its null never entered this regime; the real M (−.042) lies
      outside all three levels (.019–.094). P's margin (.011) is therefore not validated here. **P "carries" is
      unconfirmed**, not evidence that the 1 mm-only content is finer anatomy.
  - **Described (the whole subfields, adjusted for ICV only, where this bias is small):**
    - M: C2 .115, C1 .119, A2 .129, A1 .129. CA1 and DG are read best (.16–.23), the subiculum and BA35 at .12–.16,
      ERC and BA36 at .04–.12, and PHC hardly at all (.01–.06).
    - Δ_F +.004 [−.010, +.022]: 1 mm reads the subfields no better than 2 mm.
    - D (contrastive − autoencoder): 2 mm −.014 [−.037, +.003], 1 mm −.010 [−.024, +.004]. The autoencoder is level
      or slightly ahead.
    - **P (whole) +.032 [+.018, +.044].** This is three times the simulation's null 95th percentile at its nearest
      level (.0095 at M .094). Adding a 1 mm code to the three 2 mm codes reads the subfield volumes better than adding
      the same code shuffled. Whole volumes are mostly what FreeSurfer's table also measures, so this says the 1 mm-only
      content carries hippocampal-size information, not that it is finer anatomy.
    - The targets' left–right agreement beyond the table is .42–.72 (whole .58–.87), so the beyond-FreeSurfer targets
      do hold a subject-level signal. No code reads it detectably.
    - The nonlinear check (table removed by K′) matches the ridge form: M −.046 to −.055, Δ_F +.009, P +.015.
    - Tau, whole (417 subjects): M C2 .076, C1 .075, A2 .065, A1 .074; Δ_F −.001 [−.048, +.039]; P +.032 [+.006, +.057].
      Tau beyond FreeSurfer has the same construction bias (M −.04 to −.06).
  - **Expectation against result:** I expected the beyond parts to be read weakly (.03–.06). They read below zero,
    for the construction's reason. F was as expected; P was not.
  - **What it means:**
    - The codes, at either resolution and under either objective, show no detectable reading of the subfields
      beyond what FreeSurfer's table already measures.
    - The 1 mm-only content adds information about subfield volumes (P whole +.03), but at this test's sensitivity
      not about the fine part.
    - A corrected test needs the beyond-FreeSurfer question asked without residualized targets: the table and the
      code as predictors together against the table alone, cross-fitted together. Its null must be simulated with the
      same construction.
