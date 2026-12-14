# Stage 164: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11663–11836 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 164: is the 2 mm autoencoder's NfL link (stage 159) scanner or age left over, or something one view holds? (no training; rules written 8 Dec about 18:40, before any of its code and before any result; stage 159 found AE20 carrying NfL beyond FreeSurfer in 3 of 3 seeds, in no crop and not in the whole image's components; the user said "Yes, draft rules" to checking whether it is scanner or age left over)

- **Why.** Stage 159's one detectable marker signal: AE20's L relates to NfL (partial R² .057–.058, q .02–.03, 389
  subjects), and stage 144's AE96 too (.057). C20 and FLOOR do not, no ANAT or GEO8 crop holds it, and the whole
  image's components do not. Two leftovers could make it with no NfL biology:
  - **Scanner.** Stage 159 removed acquisition as main effects only (site, both protocol families, ADNI4 protocol,
    phase, field strength; one-hots, linearly). A scanner is closer to a site × phase cell. Stage 125 found the
    autoencoders read the T1 protocol family at .20–.26 and phase at .16–.20 (the charts at .03 and .09). Scan quality
    (noise, contrast, head position, mask coverage) was not removed at all.
  - **Age.** Plasma NfL rises steeply and non-linearly with age. S14: with no link but both depending on age
    non-linearly, a linear test links image and NfL in 30% of draws. Stage 159 entered age linearly in the base and
    in the kernel beside F's 20 components, which may not follow its curve.
  - A third reading needs no confounder. The autoencoder codes each view on its own, so it keeps what only FLAIR
    shows (white-matter lesions, which FreeSurfer's T1 hypointensity volume summarizes poorly, and which relate to
    NfL). The contrastive objective keeps what the two views share, and part B's crop directions were cross-view.
    That would explain why neither found it. It is described here (which view carries the link), not ruled: no FLAIR
    lesion measure is on hand.
- **Setup: stage 159's, unchanged.** The same 792 subjects, F, folds, readout (`predict_from`), K = 5, strong base
  and target (log plasma NfL, the draw nearest the T1 within stage 117's window; 389 subjects). Stage 159's
  `beyond_fs.py` (2d434f7d0ff5) and its pinned modules are imported sha-identical; the new code only adds the sets.
- **Replica (otherwise nothing is read):** with no set added, each AE20 seed's NfL partial R² equals stage 159's to
  1e-9, and so do C20's, FLOOR's and AE96's.
- **The sets Z** (per-subject columns on all 792 subjects):
  - **ACQX, the scanner as cells:** one-hots of site × phase, T1 family × FLAIR family, and field strength × phase.
    A cell needs at least 8 subjects; rarer ones fall back to their main-effect level (stage 159's one-hot). The
    column count is reported.
  - **QC, each scan's quality (17 continuous columns):**
    - stage 125's noise, spread and skewness per view (`nuisance.scan_stats`; 6);
    - each scan's brain-mask centroid (stage 163's POS; 6);
    - the bank manifest's brain-mask volumes, cut volumes and T1–FLAIR mask Dice (5).
    - Missing values take the median (counted).
  - **AGE, age flexibly (9 columns):** a natural cubic spline of age, knots at its 5th, 27.5th, 50th, 72.5th and
    95th percentiles (4 columns), the spline × sex (4) and age × APOE4 (1).
  - **ALL:** the three together.
- **How a set is removed** (per arm, seed and set):
  - Each code column is residualized linearly on Z (beside stage 159's acquisition one-hots). Then its cross-fitted
    prediction from F is removed as in stage 159, with Z's top principal components (at most 10, standardized)
    added to the kernel's extra columns beside age, sex and APOE4. L is the top 5 directions, as before.
  - The base is stage 159's strong base plus Z's top principal components (at most 10). NfL's cross-fitted
    prediction is now from F, the extra columns and Z.
  - Then stage 147's partial R² of L given that base, with 2,000 Freedman–Lane permutations. NfL is the only
    target, so there is no BH: p is per seed.
- **Shuffled control, per set:** the same with Z's rows permuted across subjects (one permutation for all its
  columns; 20 permutations; partial R² only). It measures how far adding that many columns lowers the link by
  chance.
- **r_Z** = AE20's mean partial R² over its three seeds with Z, divided by the same without Z (stage 159's, about
  .057).
- **Rule E, per set (ACQX, QC, AGE, ALL):**
  - **Z explains the link** if r_Z ≤ .5, r_Z is below all 20 shuffled ratios, and NfL has p < .05 in at most 1 of
    AE20's 3 seeds.
  - **Z does not explain it** if r_Z ≥ .75 and p < .05 in at least 2 of 3 seeds.
  - Otherwise **partly**.
- **Rule N (the read):**
  - **Scanner** if ACQX or QC explains it and AGE does not.
    - If only QC explains it, it is quoted as "scan quality, or what the scan statistics carry". Stage 143 found
      scan statistics carry anatomy, and white-matter lesions skew FLAIR's intensities, so QC can take a real
      lesion signal with it.
  - **Age** if AGE explains it and neither ACQX nor QC does.
  - **Both** if AGE explains it and ACQX or QC does too.
  - **Jointly** if no single set explains it but ALL does.
  - **Neither, as measured** if ALL does not explain it. The link then stands beyond FreeSurfer, scanner cells, scan
    quality and flexible age, and the view split (described) says where.
  - **Unresolved** otherwise.
- **Synthetic control S164 (PC, first; the answer is known).** ADNI-shaped toy data: 792 subjects, a target on 389
  of them, an F block, simulated sites and phases, age with a convex effect, and a 20-unit code per view. Three
  planted cases, 10 draws each:
  - **cell:** the code and the target both shift with the scanner cell, with no other link. ACQX must explain it
    and AGE not, in at least 8 of 10 draws.
  - **age:** the code and the target both depend on age² (F only linearly on age), with no other link. AGE must
    explain it and ACQX not, in at least 8 of 10.
  - **real:** a direct code–target link of partial R² about .06, with the cell and age effects present but not
    linked. Every set must "not explain" it in at least 8 of 10.
  - In each case stage 159's pipeline with no set must find the link (p < .05) in at least 8 of 10 draws. If it
    does not, the case is strengthened and the change recorded, before any ADNI result.
  - S164 passes only if all three hold. Otherwise nothing is submitted, and the stage reports what failed.
- **Described:**
  - **The view split:** L from the T1 code alone and from the FLAIR code alone (K = 5 each, the same removal), with
    NfL's partial R² and p per seed, without and with ALL. Read as "FLAIR" if only FLAIR's L has p < .05 in at least
    2 of 3 seeds, "T1" the same way, "both", or "neither alone".
  - QC in parts: the scan statistics alone; position and mask alone.
  - C20, FLOOR and AE96 under each set.
  - NfL as ranks (rank-inverse-normal) in place of log NfL, without and with ALL.
  - The largest acquisition stratum alone (one phase and field strength), without any set.
  - K = 3 and K = 10, and each set's leak (how much of L F and Z predict).
  - Each set's spike-in MDE for NfL (stage 147's design).
  - Which of AE20's five directions carries NfL (partial R² per direction), and how much of that direction ACQX, QC
    and AGE each predict (cross-fitted kernel R²).
  - The plasma draw's distance from the scan (days), and plasma phase against MRI phase (counts only).
- **Limits.**
  - BMI and kidney function shift plasma NfL. Neither table is on the cluster, so neither is tested.
  - ACQX removes whatever differs between sites and phases, including who each site enrolled. "Scanner" from ACQX
    means "site-and-phase level", not strictly hardware.
  - With 389 subjects, "explains" and "does not" need a clear move from .057. Outcomes in between read "partly".
- **Expectation** (written before any result; confidence low):
  - AGE: does not explain it (stage 159 already had age in the kernel and in the target's prediction).
  - ACQX: partly (stage 125's protocol and phase reads).
  - QC: partly or explains.
  - N: scanner (through QC) or unresolved. View split: FLAIR.
- **What follows.**
  - **Scanner or age:** stage 159's V is reread without AE20's NfL. No arm then carries a marker beyond FreeSurfer,
    scanner and age, so V is "neither", and the paper does not quote the autoencoder's NfL.
  - **Neither, with FLAIR carrying it:** a candidate signal that only FLAIR shows, which the contrastive objective
    drops by design (in the multiview sense it is style). Testing it needs a FLAIR lesion volume (ADNI's
    white-matter hyperintensity tables from LONI, or a segmentation). That is the user's decision.
- **Run.** S164 on the PC. Then one CPU Run:ai job (`burden-s164`), submitted only with the user's OK. It reads stage
  159's inputs, the 2 mm bank (for the scan statistics and centroids) and the manifest on the cluster. Only
  `score.json` and `rules.txt` (aggregates) come back, after the subject-ID check. Code in `causal/stage164/`.
- **Built 8 Dec about 19:15** (the user said "Yes, build it"). Files in `causal/stage164/`:
  - `nfl_check.py` (94ab4d311857); its tests, 15 of 15 passing (`test.txt`); `job_s164.sh`, `submit_s164.sh` and
    `wait_s164.sh`.
  - Stage 159's modules are copied sha-identical, and `submit_s164.sh` checks that.
  - A smoke run of the ADNI scoring path on stand-in data completes, and every summary line prints.
- **Amendments at build, before any ADNI result:**
  - **The base takes Z's columns in full,** not its top 10 components. The components still go into the kernel and
    the target's prediction. With components only, a planted cell link was left in the toy (ACQX's ratio .49–.63 in
    3 probe draws). With Z in full, ACQX's ratio is ≤ .5 with at most 1 seed in 9 of 10 draws.
  - **For ALL, components are taken per set** (at most 10 each, 29 in all), so ACQX's one-hots do not crowd out AGE.
  - Codes are residualized on acquisition and Z with stage 159's out-of-fold ridge (`region_adni.residualized`), as
    stage 159 did for acquisition.
  - **The toy:**
    - 15 sites. With 20, about 1 subject in 8 sat in a cell under 8 subjects and kept its effect.
    - The age curve is a hinge, max(age − .5, 0)², at .5. With exp(age) at .3, stage 159's own kernel had removed
      the link in 1 of 3 probe draws.
    - The real link at .20 gives partial R² .056 on average, the rules' "about .06" (.26 gave .08–.13).
- **Calibration** (10 draws per case, without the shuffled copies; `calib.py`, `calib.txt`).
  - Correction, 21:25: these ran on the toy's settings of that moment (20 sites for the age and real cases; the
    exponential age curve in the cell case's code). They are not the control's draws, as first written here.
  - **Cell:** found 10 of 10. ACQX ≤ .5 with at most 1 seed in 9 of 10; AGE in none.
  - **Age (hinge):** found 10 of 10. AGE .04–.21 in 10 of 10; ACQX in none.
    - Described variant, exp(1.5 · age) at .5: found 9 of 10, AGE in 7 of 10. The spline is linear beyond its
      95th-percentile knot, so a steep exponential tail is partly left.
  - **Real (.056):** found 8 of 10. No set is below .5 in 9 of 10 (one draw: AGE .46, no seed associated).
    - Every set reaches "does not explain" in only 4 of 10. ALL alone does in 8 of 10, so rule N would read
      "neither" in about 8 of 10.
    - At this size each set's ratio swings by about ±.3.
- **19:20's options (superseded at 21:25, below):** (a) keep the rules as written; (b) judge each case by rule N's
  verdict; (c) strengthen the real case to .26.
- **The control (19:16–21:16; `control.json` 094c9e34ecb0, `control.log`; its lines in `rules.txt`): FAILS, as
  written and judged by rule N.** Nothing is submitted.
  - **Cell:** found 10 of 10. ACQX explains it and AGE does not in 8 of 10. Rule N: "scanner" 8, "jointly" 1,
    "unresolved" 1.
  - **Age:** found 10 of 10. AGE explains it and ACQX does not in 9 of 10. Rule N: "age" 9, "unresolved" 1.
  - **Real (.20; partial R² .053 on average):**
    - found 7 of 10 (8 needed);
    - every set "does not explain" in 2 of 10; rule N "neither" 4, "unresolved" 6;
    - no set explains it in any draw.
- **Why the real case fails.** "Does not explain" needs r ≥ .75, and adding a set's columns moves r by chance about
  that far.
  - With Z's rows shuffled, the lowest of the 20 ratios is .35–.84 per set and draw (.39–.71 for ALL).
  - The real draws' own ratios run .60–1.33.
  - Part of it is genuine. In some draws the code's cell effect and the target's own, independent one correlate by
    chance across the 45 cells (draw 9: r −.34, ACQX .60), so ACQX takes a real cell-level share.
- **Stronger real links** (`calib_real_links.py`, `calib_real_links.txt`; the control's toy, no shuffles; the
  shuffles only make "explains" harder):
  - .26 (partial R² .073): found 9 of 10; every set "does not explain" 6 of 10; rule N "neither" 7 of 10.
  - .30 (.088): found 9; every set 7; "neither" 8.
  - No set comes near explaining it (r ≤ .5 with at most 1 seed) in any of the 20.
  - A stronger link does not rescue "every set does not explain". "Neither" reaches 8 of 10 only at 1.5 times
    ADNI's size.
- **What the control shows.** The test finds a scanner or age leftover when one is planted, and does not blame
  scanner or age for a real link. It cannot confirm that a real link of ADNI's size stands beyond every set.
- **Options for the user (21:25):**
  - **(a) Keep the rules as written.** Stage 164 stops and reports that at 389 subjects it cannot separate a real
    link from a leftover. Stage 159's AE20 result keeps its caveat, untested.
  - **(b) Judge the real case by what the test can do (recommended).**
    - The real case's check becomes "no set explains it in ≥ 8 of 10".
    - The link is strengthened to .26, the rules' written fallback for a case the pipeline finds in fewer than 8.
    - Only the real case reruns, with the shuffles (about 40 minutes).
    - On ADNI, "scanner", "age", "both", "jointly" and "neither" read as written. "Unresolved" is declared now as
      "no set takes the link, but the test cannot confirm it stands beyond all of them" (a real link reads so in 3
      to 6 of 10).
  - **(c) A chance-calibrated "does not explain"** (for example r at or above the shuffles' median, in place of
    .75). It replaces rule E's threshold and needs new tests and a full rerun (about 2 hours). Not recommended now.
- **11 Dec about 10:45: amendment (b), the user's choice** (a desktop session listed (a)–(c) again; the user: "Stage
  164 option b first"). Written before the rerun and before any ADNI result.
  - **The real case's link is .26,** the rules' written fallback for a case the pipeline finds in fewer than 8 of 10.
    Without shuffles it gave partial R² .073 and was found in 9 of 10 (`calib_real_links.txt`).
  - **The real case passes if no set explains it in at least 8 of 10 draws** (rule E's "explains", with the 20
    shuffled copies), in place of "every set does not explain it in at least 8 of 10". The pipeline must still find it
    in at least 8 of 10. The cell and age checks are unchanged.
  - **Only the real case reruns,** with the shuffles. The cell and age draws are kept from the 8 Dec control
    (`control.json` 094c9e34ecb0). `y_real` enters only the real case's target, and every draw's random stream is set
    by its case and draw, so the kept draws are what a full rerun would give. The code refuses stored draws made on
    other toy settings. The new report is `control_b.json`; `control.json` stays as the record.
  - **On ADNI,** "scanner", "age", "both", "jointly" and "neither, as measured" read as written. **"Unresolved" is
    declared now:** no set takes the link, but the test cannot confirm that it stands beyond all of them. A real link
    reads so in 3 to 6 of 10 draws (calibration at .26 and the control at .20).
  - If the control fails again, nothing is submitted, and the stage stops as option (a) describes.
  - **Expectation** (before the rerun): passes. Without shuffles, no set came near explaining the .26 link in any of
    10 draws, and the shuffles only make "explains" harder.
  - **Run:** on the PC at `nice -n 5`, 10 workers with one thread each. The PC is shared (load about 35 on 16 CPUs from
    the longitudinal masks and stage 171's scoring), so it may take longer than 40 minutes.
  - **Started 10:39** (`nfl_check.py` fbfc5d86c5eb, tests 20 of 20). `submit_s164.sh` and `wait_s164.sh` now read
    `control_b.json`. The submit script's read-only cluster checks pass (10:45): inputs present, no `stage164` folders,
    no `burden-s164` job.
  - **10:50: the user OK'd the ADNI job in advance, if the control passes** ("Yes, if it passes"). If it fails,
    nothing is submitted.
- **The control under option (b) (10:38–11:54; `control_b.json` bebd78e8b5ff, `control_b.log`; `rules.txt`): PASSES.**
  - Real case at .26: found in 9 of 10 draws (partial R² .02–.14 per seed); no set explains it in 10 of 10. The one
    draw not found (draw 5, .015–.037) reads "unresolved".
  - Rule N on the real case: "neither, as measured" 7, "unresolved" 3. That is the declared reading of "unresolved"
    (a real link reads so in 3 to 6 of 10). In two of the three (draws 7 and 9), ACQX and ALL took a quarter to a
    third of the link (r .65–.73) but stayed above their shuffled minimum, so they read "partly".
  - Described: under the check as first written, every set "does not explain" it in 6 of 10.
  - The cell and age cases are the 8 Dec draws, unchanged: "scanner" 8 of 10, "age" 9 of 10.
  - As expected. So the ADNI job goes in, under the user's 10:50 OK.


- **ADNI result (`burden-s164`, 11:55–12:01; `score.json`, `rules.txt` copied back 12:01). Rule N: UNRESOLVED**
  (declared 11 Dec: no set takes the link, but the test cannot confirm it stands beyond all of them).
  - Replicas pass: stage 159's 792 subjects and 389 NfL values; AE20's link .057–.058, p ≤ .0045 on all 3 seeds.
  - ACQX does not explain it (r 1.14; .065). AGE does not explain it (r 1.08; .061–.064).
  - **QC: partly, r .54** (shuffled minimum .80), just above the .5 cut for "explains". With QC: .027–.034, p .06–.16
    (0 seeds at p < .05). Neither part takes it alone (scan statistics r .84; position and mask r .73).
  - ALL: partly, r .68 (shuffled minimum .46); .037–.042, p .055–.09.
  - Described: AE20's first direction carries most of the link (.030–.041) and correlates .58–.65 with QC, ~0 with
    ACQX and AGE. T1 and FLAIR carry it alike (.044–.051 each); with ALL neither does alone. C20 and FLOOR show no
    link under any set; AE96 behaves like AE20 (.057; with QC .043, p .023). MDE .03–.05, so what is left after
    QC (~.03) is at the limit this n can see. Ranks of NfL and the ADNI3 3T stratum read the same.
  - Against the written expectation: ACQX was expected partly (it does not explain); QC partly or explains (partly);
    N scanner-through-QC or unresolved (unresolved); view split FLAIR (both views).
  - Reading: not scanner and not age. About half the link moves with the scan-quality columns, which also carry
    anatomy (brain-mask volumes, scan statistics), so QC taking it does not say whether it is artefact or atrophy.
    Neither "What follows" branch (scanner/age, or FLAIR-only) applies. The paper can quote AE20's NfL link only as
    "beyond scanner and age; about half shared with scan-quality and mask measures".
