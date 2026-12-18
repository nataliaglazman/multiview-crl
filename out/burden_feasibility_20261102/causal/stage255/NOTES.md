# Stage 255: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 255: is stage 240's joined-seed gain, or each C seed's own part, scanner content rather than anatomy? Rule S: stage 240's Δ_J re-read with the acquisition labels removed from codes and targets inside each readout fold; rule A: stage 106's acquisition audit on each seed's own part (cluster CPU job, aggregates only; rules written 17 Dec about 17:20, before this stage's code exists or any of its results; desktop session 772b0187, which ran the 17 Dec audit of a Codex review; the user: "Yes, after 249", then "Write them now")

- **Why.**
  - Stage 240 read "each seed holds anatomy the others lack". The three C seeds side by side (J) read +.030 R² more
    FreeSurfer anatomy than one seed (W) on the 272 held-out subjects, on both tables. Stage 249 found that curved
    re-encoding of one content, as modelled there, reads at most about .016 (whole) and .014 (own) at C's levels.
  - So the seeds hold content the other seeds lack. That content need not be anatomy:
    - C's own parts (O = W − S) agree only .13–.23 across T1 and FLAIR on new subjects (stage 188). Most of what
      one seed holds alone is specific to each scan, and the scanner is part of each scan.
    - Stage 240's targets are FreeSurfer's measures adjusted for log ICV only (`stage187/own_parts.table`, through
      `shared_measures.targets`). FreeSurfer's volumes and thicknesses shift with scanner, field strength and
      protocol. A code that carries the scanner can predict those shifts, and the readout counts them as anatomy.
    - The audit's item 4 said the one acquisition adjustment in the study (stage 156's regional scorer,
      `region_adni.residualized`) is fitted on folds other than the readout's. The fix is an adjustment fitted
      inside the readout's own folds. This stage uses that form.
  - **What the answer decides.** Whether stage 240's reading (and stage 249's, which keeps it) is anatomy, or
    becomes "the seeds joined read more, and what they add may be scanner content".
- **Known before these rules.**
  - Stage 106 (2 mm-era chart codes, recomputed gauge): the shared content reads site at balanced accuracy .04–.08
    (chance .02), and removing site, protocol and phase moves its agreement curve by at most one direction; "the
    shared content is not the scanner". It never audited a seed's own part.
  - Stage 125: a reconstruction code reads protocol family at .22 / .20; the chart .03 / .03. Stage 164: the NfL
    link is not scanner.
  - Stage 240 (`stage240/run/score.json`): held-out Δ_J whole +.0297 [+.0174, +.0423], own +.0298 [+.0191, +.0408];
    M(W) .186 / .094; readout subjects 710 training and 272 held out (982), split subjects 1,121 and 431.
  - Stage 249: m_J′ .0161 (whole) and .0143 (own), from N0R's 200 draws, with an uncalibrated null. Fixed here from
    the same draws (`stage249/sim/n0r.json`, computed 17:15, before anything of this stage): N0R's held-out M(W)
    2.5–97.5 percentile range .155–.192 (whole) and .061–.119 (own); the 95th percentile of Δ_J / M(W) per draw,
    .094 (whole) and .164 (own). Stage 240's real ratios are .160 and .317.
- **Terms.** As stage 240: W, S, O, J, M (seeds' median, view-averaged held-out R², averaged over readable
  measures), Δ_J = M(J) − M(W), both tables (whole; own at k = 5), stage 187's cross-fitted K′ readout over the 982
  subjects with `code_to_code.fold_list(982)`'s folds, held-out subjects for the rules, 1,000 paired resamples (seed
  181).
  - **Acquisition labels:** stage 187's `adni_audit.subjects` and `label_codes` on the readout's subjects, the six of
    `name_content.ACQUISITION` (site, T1 protocol family, FLAIR protocol family, ADNI4 protocol, phase, field
    strength); kept classes as there (protocol families' six commonest; other labels' values with at least 15
    subjects), rarer and missing values pooled into one column per label. The design X_acq is their one-hot columns
    side by side (`name_content`'s form). Classes are counted on all readout subjects; labels are covariates, not
    outcomes, so counting them on all subjects leaks nothing.
  - **Adjusted readout (arm A_both).** In each of the readout's outer folds: every target column, and every unit of
    the representation in each view, minus its least-squares fit on X_acq (ridge, penalty 1e-3 × n_fit, fitted on
    that fold's fitting rows alone; applied to the fold's fitting and held rows with the same coefficients). The own
    table's standardization and top-5 components are then fitted on the fold's adjusted fitting rows (in stage 240
    they are fitted on the 710 training subjects; here they move inside the fold so no held row shapes its own
    target). K′ is fitted on the adjusted fitting rows and predicts the adjusted held rows. R² per measure on the
    held rows of every fold together, as stage 240. Nothing a held row's target or code becomes depends on that row.
  - **Arm A_tgt (described):** targets adjusted as above, codes left as they are (the audit's item 4 fix alone).
  - **Arm A_none:** the same per-fold code with no adjustment. It is stage 240's readout and must reproduce it (G1).
  - The readable set (the image's kernel R² at .10 or more, either view) is fixed from stage 240 (A_none), so the
    arms average over the same measures.
- **Gates (if either fails, nothing is read).**
  - **G1:** A_none reproduces stage 240's held-out M(W), M(J) and Δ_J for C on both tables within 1e-6 (round-off;
    stage 249's correction 1 shows the scorer's round-off is about 1e-15).
  - **G2:** acquisition labels for at least 95% of the 982 readout subjects. Subjects without labels are dropped from
    every arm, and A_none on the remaining subjects is the reference for this stage (G1 is then read on all 982
    before the drop).
- **Check P (PC, before submission; simulated at the real n).** 982 subjects, 710 / 272, six label families with class
  counts set by hand, no data read (site 30 classes of 15–40 subjects plus a pooled class, protocols 6 each, phase
  4, field strength 2, ADNI4 2), a 30-measure table and three 20-unit seeds. Two cases, 20 draws each:
  - **P1, scanner gain:** each seed's own part carries a site- and protocol-specific vector; targets carry the same
    labels' shifts. Unadjusted Δ_J must exceed .0161 in at least 80% of draws, and A_both's Δ_J must fall below it
    in at least 80%.
  - **P2, anatomy gain:** each seed's own part carries anatomy independent of the labels. A_both's Δ_J must exceed
    .0161 in at least 80% of draws (the margin is reached from the simulated M, as rule S reads it).
  - If P fails, the simulation's settings may be revised once (dated, before submission); if it fails again,
    nothing is submitted and the stage stops with "the adjusted readout cannot tell the two cases at ADNI's n".
- **Rule S (does the joined-seed gain survive removing acquisition?)** Per table, held-out Δ_J under A_both.
  - **The margin:** stage 249's m_J′ (.0161 whole, .0143 own) when A_both's M(W) lies inside N0R's range (above).
    When it lies below, the ratio margin instead: Δ_J / M(W) against .094 (whole) and .164 (own); the interval is
    then the paired resamples' interval of the ratio. Removing acquisition removes site-linked anatomy too (sites
    differ in diagnosis and age), so M(W) should fall, and a fixed margin would then be too strict.
  - **Stands:** Δ_J (or the ratio) at or above its margin and the interval's lower end above 0.
  - **Not shown:** below its margin.
  - **Unresolved:** A_both's M(W) whole below .10 (see the plain explanations); rule S is then not read on either
    table.
- **Reading, per table (fixed before results).**
  - **Stands:** stage 240's reading stands on that table with acquisition removed: "the seeds joined read more
    anatomy than one, beyond what curved re-encoding (stage 249) and the scanner, site and protocol labels carry".
  - **Not shown:** stage 240's reading is withdrawn on that table and replaced by "the seeds joined read more, but
    not beyond the scanner, site and protocol labels; what they add may be scanner content". Stage 240's and 249's
    rows and notes are marked where they stand, with the user's OK.
  - The reading always adds "with an uncalibrated null" (stage 249's margin).
- **Rule A (does each seed's own part carry acquisition?)** Stage 106's audit (`adni_audit.balanced`): per view and
  seed, the balanced accuracy of 5-fold stratified logistic regression (C = 1) for site, T1 protocol family and the
  ADNI4 protocol (stage 106's `RULED_SCANNER`), from O, from S and from W, against 100 label shuffles (95th
  percentile; `adni_audit.shuffled`). Subjects: all 1,552 split subjects with labels (training and new); the parts
  as stage 240's split builds them.
  - **Carries:** O's accuracy above its shuffles' 95th percentile for one label in the same view in at least two of
    the three seeds.
  - **Reading:** "O carries [labels]" or "O carries none of the three labels"; and per label whether O reads it
    more than S (O − S, the seeds' median, described). Rule A does not change rule S's reading: carrying a label
    and reading anatomy through it are different questions. It says where to look.
- **Expectation (low confidence, fixed before results): rule S stands on both tables; rule A finds O carries T1
  protocol family in at least one view.** Stage 106 found little scanner in shared content, and most ADNI3/4 scans
  are 3 T, so FreeSurfer's field-strength shift is small. But the own parts are scan-specific, and the protocol is
  the plainest scan-specific signal a code can see.
- **Plain explanations, named before the results.**
  - **Site is not only scanner.** Sites differ in who they recruit; removing site removes some anatomy. Hence the
    ratio margin. If A_both's M(W) falls far (below .10 whole), the stage says so and reads rule S as "unresolved:
    the adjustment removes too much".
  - **Labels miss scan quality.** Motion, noise, coil and bias field are not in the labels; a gain carried by them
    survives this check. Named, not tested; stage 187's scan statistics would be the next step.
  - **Linear removal.** A code can carry the scanner nonlinearly; the kernel readout could still read it after a
    linear fit is removed. Named; arm A_tgt removes it from the targets only, which a nonlinear code cannot undo.
  - **Pooled rare sites.** Sites under 15 subjects share one column, so their own shifts stay. Described: the share
    of readout subjects in pooled classes.
- **Described.**
  - A_tgt's and A_both's M(W), M(J), Δ_J and Δ_K on both tables, against A_none.
  - The same for CV (stage 220's V100 replica), with stage 249's margins.
  - Rule A's accuracies for all six labels, on all, training and new subjects separately; and the share of each
    seed's O variance that X_acq predicts (5-fold ridge R², `adni_audit.shares`).
- **Where it runs.** A cluster CPU job (`burden-s255`), reading stage 131's and stage 220's exports and the files
  stage 240's job reads, plus the manifest and anchors table for the labels. Writes `score.json`, `rules.txt` and a
  log: accuracies, R² summaries, intervals and counts; nothing per subject. Submission needs the user's OK. Check P
  runs on the PC first.
- **Files (to be built after these rules).** `core255.py` (the adjusted readout and rule A, torch-free),
  `score255.py` (cluster scorer and rules), `test_score255.py` (fast tests, check P), `job_s255.sh`,
  `submit_s255.sh` (the stage 250 name-check form), `wait_s255.sh`.
- **Implementation notes (17 Dec about 18:30, written with the code and before any check P draw or ADNI result).**
  - G1 also checks C's M(S) (it tests the split) and the readable counts (192, 37); CV's gaps are described.
  - Rule S: above N0R's M(W) range (not expected) the ratio margin applies too, since a fixed margin would then be
    lenient. "Unresolved" also when the value is at or above its margin but the interval's lower end is at or below 0.
  - Arm A_fold (described): both tables built inside each fold with nothing removed. It separates moving the tables
    inside the folds from removing acquisition (the own table's components move from the 710 training subjects to
    each fold's fitting rows).
  - Rule A: label shuffles for O only (all labelled split subjects); S and W are read as points (O − S described).
  - Check P is read through rule S itself: P1 passes if the unadjusted whole-table Δ_J is at least .0161 in at least
    80% of draws and rule S (whole) reads "not shown" in at least 80%; P2 if rule S (whole) reads "stands" in at least
    80%. The world's levels (`P_DEFAULT` in `test_score255.py`) are set first by `--pilot`, which reads A_none alone
    (draws 100 on), to C's unadjusted levels (M(W) about .19, Δ_J about .03), blind to every adjusted arm.
- **Check P's calibration pilot (17 Dec 18:22–18:30, `run255.sh pilot`, draws 100–101 of each case, A_none alone;
  `sim/pilot.jsonl`).** Whole-table M(W) and Δ_J per setting (P1 / P2 draws):
  - ρ_z .30, ρ_h .08 (the first guess): M(W) .29–.30 / .26–.27, Δ_J +.052 to +.063 / +.071 to +.072: too high.
  - ρ_z .21, ρ_h .035: M(W) .18–.19 / .16–.17, Δ_J +.023 to +.033 / +.032 to +.035.
  - ρ_z .20, ρ_h .025: M(W) .17–.18 / .15–.16, Δ_J +.017 to +.026 / +.025 to +.027.
  - **ρ_z .23, ρ_h .035 (chosen): M(W) .20–.21 / .18–.19, Δ_J +.024 to +.034 / +.033 to +.036** (C: .186, +.030).
    View noise .30 throughout. No adjusted arm was computed in the pilot.
- **Check P result (17 Dec, ran about 18:27–18:54, `run255.sh checkp`, `sim/checkp.json`, `sim/checkp.log`; draws 0–19
  of each case at the pilot's levels; 162 s a draw on 4 workers): passes.**
  - **P1 (scanner gain):** unadjusted whole-table Δ_J +.022 to +.033 (mean +.028), at or above .0161 in 20 of 20.
    A_tgt (targets only) +.015 to +.021 (mean +.018); A_both +.006 to +.016 (mean +.011). Rule S (whole) reads "not
    shown" in 20 of 20 (8 with the fixed margin, 12 with the ratio margin); own table "not shown" 19, "unresolved" 1.
  - **P2 (anatomy gain):** A_both whole Δ_J +.024 to +.043 (mean +.033; unadjusted +.034). Rule S reads "stands" in 20
    of 20 on both tables (10 with each margin form).
  - **Described:** removing the labels from the targets alone (A_tgt) takes off only about 40% of a pure scanner gain
    in this world; A_both takes off about 60%. What stays (about +.011) is the pooled small sites' own effects (16% of
    subjects in the world) and the copies' re-encoding gain. So a real gain of C's size that was all scanner content
    would read near the margin's lower half, not at zero; and A_tgt alone (the audit's item 4 fix) would not show it.
    The world's M(W) straddles the top of N0R's range (.19–.20 against .192), so both margin forms were exercised.
- **Reading (17 Dec, written 19:45; the job ran 19:28–19:34 as written, `run/score.json`, `run/rules.txt`, `run/logs/`;
  the PC's re-read equals the job's).** Gates: **G1 passes exactly** (largest gap 0; readable 192 and 37; CV's gaps 0
  too); **G2 passes** (all 982 readout subjects labelled; 1,552 split subjects). The design: 52 columns, 29 sites kept;
  27% of readout subjects at pooled small sites (check P's world: 16%), T1 protocol pooled 17%.
  - **Rule S, whole table: stands.** A_both M(W) .185 (inside N0R's range: the fixed margin); Δ_J +.0230 [+.0134,
    +.0336] against .0161.
  - **Rule S, own table: stands.** A_both M(W) .082 (inside); Δ_J +.0259 [+.0143, +.0360] against .0143.
  - **Reading (as fixed):** stage 240's reading stands on both tables with acquisition removed: the seeds joined read
    more anatomy than one, beyond what curved re-encoding (stage 249) and the scanner, site and protocol labels carry;
    with an uncalibrated null (stage 249's margin). The expectation held.
  - **Rule A: O carries site, T1 protocol family and the ADNI4 protocol** (both views; all three seeds above the
    shuffles' 95th percentile). It carries them barely, and less than S: balanced accuracy (seeds' median) site .038
    against chance .023 (S .064); T1 protocol .205 against .167 (S .263); ADNI4 .576 against .500 (S .604). O − S is
    negative for every label and view. The labels predict 0.1–1.0% of O's unit variance (S 1.3–2.0%). On the 431 new
    subjects alone (5 sites kept, chance .20) O reads site .241, S .356.
  - **Described:** against A_fold (the same in-fold tables, nothing removed), removing acquisition from codes and
    targets lowers Δ_J by .0069 [.0014, .0114] on the whole table (+.0299 → +.0230), about a quarter; from the targets
    alone by .0037 [−.0006, .0078]. Own table −.0047 [−.0115, +.0017]. Moving the tables inside the folds changes
    nothing (+.0001 whole). CV alike: whole +.0334 → +.0268, own +.0330 → +.0267, both above the margins.
  - **Against check P (described, post hoc):** a pure scanner gain lost about 60% under A_both in check P's world
    (+.028 → +.011); C's gain loses about 23%. ADNI pools more subjects than that world (27% against 16%), so more of
    any site content stays after the removal here. So about a quarter of the gain tracks the labels; some further part
    may be content of small sites or scan quality that the labels miss; most of it does not track the labels.
  - **What this does and does not say.** Joining seeds adds FreeSurfer-readable content beyond curved re-encoding (as
    stage 249 models it) and beyond the site, protocol, phase and field-strength labels removed linearly inside each
    fold. Still open: the null's calibration (stage 249); small sites' own effects; scan quality (motion, noise, coil);
    scanner content the linear removal leaves. Each seed's private part carries less scanner than the shared part, so
    the private part is not mainly scanner.
- **Status:** rules written 17 Dec about 17:20. Built about 18:30 (`core255.py`, `score255.py`, `test_score255.py`;
  13 fast tests pass); check P passes (18:54); `run255.sh`, `job_s255.sh`, `submit_s255.sh` (checks first; refuses
  unless check P passed) and `wait_s255.sh` written. Dry run passes (18:57: the tests and check P pass; 32 of the 34 study modules the scorer loads are byte-identical on the cluster, bank.py and warm.py exempt as in stage 240; all 12 inputs present; no `burden-s255` job or stage 255 result; Run:ai logged in). **Submitted 17 Dec 19:28** on the user's "Submit it" (given in this session; an earlier approval relayed by another session was not acted on): `burden-s255`, CPU (16 cores); copied score255.py 19ada0c20d16, core255.py be4e958cbb87, job_s255.sh e8b063790da5; `wait_s255.sh` watches (`run/wait.pid`, `run/wait.log`). Read 19:45: rule S stands on both tables; rule A: O carries the three labels, less than S.
