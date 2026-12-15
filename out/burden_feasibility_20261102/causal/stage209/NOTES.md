### Stage 209: does any code add to FreeSurfer's table in predicting the hippocampal subfields, and does the 1 mm-only content add beyond the 2 mm codes? (no training; rules written 14 Dec about 14:05, before this stage's code, its simulation or any of its results; stage 208's corrected design; the user said "yes and run it", multiview-crl-e0)

- **Why.**
  - Stage 208 asked whether the codes read the ASHS subfields beyond FreeSurfer's table, by reading targets with the
    table removed.
  - The removal was cross-fitted on the readout's own folds, which biases every R² down. A synthetic code with nothing
    beyond the table read −.053; the real codes read −.03 to −.04.
  - The simulation never entered that regime, so rule P's "carries" is unconfirmed.
  - This stage asks the same questions without residualized targets. The table and the code predict each subfield
    together, against the table alone, inside one cross-fit, and the null is simulated with the same pipeline.
  - **Known before these rules:**
    - all of stage 208's results, including its subject counts (778 with subfields, 417 with tau) and its described
      numbers (whole subfields M .115–.129, P whole +.032, and the left–right agreement beyond the table .42–.72);
    - the synthetic check of 13:53;
    - stage 207.
- **Subjects, tables and targets:** stage 208's, unchanged (its `subfields208.py`, 107333f0ee06, copied beside this
  stage's code and imported for matching, covariates and J/J′).
  - Targets: 14 log subfield volumes (CA1, DG, SUB, ERC, BA35, BA36, PHC per side), not residualized.
  - Tau (described): log entorhinal and meta-temporal SUVR.
- **The base B:** FreeSurfer's whole table (stage 138's measures, standardized, with log icv), log ASHS ICV, and the
  acquisition one-hot. For tau, the same without ASHS ICV.
- **The statistic** (`incremental209.py`): for each target, representation and view, cross-fitted over the subjects
  with the readout's five folds (`code_to_code.fold_list`).
  - **Base prediction:** ridge on B (standardized on the fitting rows, penalty per target by leave-one-out), fitted on
    the fitting rows and predicting the held rows.
  - **Base + code prediction:** the base prediction, plus stage 187's K′ fitted on the code (fitting rows) to predict
    the base's honest residuals on the fitting rows. Honest means out of fold in an inner five-fold split of the
    fitting rows (seed 209). It then predicts the held rows.
  - Every quantity a held row's prediction uses was fitted without that row.
  - **Gain** per target = R²(base + code) − R²(base), over all subjects, with 1,000 paired resamples (seed 181).
  - **G(group):** the mean over the 14 targets of the seeds' median view-averaged gain. **G(s):** one seed's.
  - **Groups:** C2, C1, A2, A1 (stage 208's codes), and J_s, J′_s (the three 2 mm contrastive codes with 1 mm seed s
    added, and with that code's subjects shuffled).
  - **P = median over s of [G(J_s) − G(J′_s)].**
- **The margins** come from a simulation on the PC, before any ADNI result (`incremental209.py simulate`), with the
  same pipeline.
  - **Subjects:** 778 (stage 208's count).
  - **Table:** 200 columns from 10 anatomy latents plus noise.
  - **Targets:** 14, each with a share .45 from the anatomy latents (through nonlinear functions), .25 from fine latents
    the table lacks (4 latents shared across targets), and .30 noise.
  - **Codes:** stage 208's generator (2 mm spread .6; 1 mm spread .7, with 1 mm-only content at .12 of their variance),
    holding the anatomy latents.
  - **Null:** no code holds the fine latents, and the 1 mm-only content is independent of them.
    - **m_G:** the 95th percentile over null runs of the larger of G(C2) and G(C1).
    - **m_P:** the 95th percentile of P.
  - **Power P:** the 1 mm codes also hold the fine latents at .02 or .05 of their variance.
  - **Power G:** every code holds them at .05.
  - At least 60 null runs and 20 power runs per setting (gate T).
- **Gates:**
  - **I:** all codes hold one set of subjects in one order;
  - **S:** at least 500 subjects with subfields;
  - **T** (above);
  - **B:** the base's own cross-fitted R² is reported, and the gain is read only if the base's mean R² over the
    targets is above 0. If B fails, the table and acquisition are not modelled well enough to define "beyond".
- **Rule G (does a contrastive code add to FreeSurfer's table?)**, for C2 and for C1 separately:
  - **adds:** G ≥ m_G with its interval above 0, and every seed's G(s) above 0;
  - **adds nothing detectable:** G < m_G;
  - otherwise unresolved.
- **Rule P (does the 1 mm-only content add beyond three 2 mm codes and the table?):**
  - **carries fine anatomy:** P ≥ m_P with its interval above 0;
  - **does not:** P < m_P;
  - otherwise unresolved.
- **Reading (fixed before results):**
  - **The codes hold MTL anatomy finer than FreeSurfer's table:** G "adds" at either resolution.
  - **And the 1 mm-only content is part of it:** P "carries".
  - **The 1 mm-only content is not this anatomy:** P "does not".
  - **No code adds to the table:** G "adds nothing detectable" at both resolutions.
  - Anything else is described as it comes.
- **Described:**
  - G for A2 and A1;
  - D = G(C) − G(A) per resolution;
  - Δ = G(C1) − G(C2);
  - the gain per target;
  - the base's R² per target;
  - every group's R² from the code alone (stage 208's whole form, re-read here for reference);
  - tau with the same pipeline (its own base).
- **Plain explanations, named before the results:**
  - **Seed and subject noise:** m_G and m_P from the null, the intervals, and every seed above 0.
  - **The table modelled linearly:** a code may add nonlinear functions of anatomy that the table holds. The
    simulation's targets are nonlinear in the anatomy latents, so its null includes this. A real "adds" could still be
    nonlinear table anatomy and not finer anatomy.
  - **Scanner:** acquisition is in B.
  - **A different network, not a finer image** (stage 207): unchanged.
- **Expectation (before results), low confidence:**
  - G: adds nothing detectable at either resolution, because stage 208's beyond-FreeSurfer reads matched a code with
    nothing beyond the table;
  - P: does not;
  - reading: "no code adds to the table".
- **Built (14 Dec 14:08, multiview-crl-e0).**
  - `incremental209.py` (4c6585a134c4): base, honest residuals, the stacked base + code prediction, gains, the
    simulation and the rules. `subfields208.py` is stage 208's copy (107333f0ee06), unchanged. `sim_run` now passes n
    explicitly; the simulation, started 14:06 with d8335deb7960, uses the same values.
  - `test_incremental209.py` (7 tests pass):
    - honest residuals are out of fold;
    - **no held row's prediction, base or base + code, changes when its own target changes** (the leak stage 208 had);
    - a code holding the targets' fine part gains more than .2 and a noise code under .02;
    - verdicts and reading;
    - the score end to end on stand-ins writes no subject ID and finds codes that hold what the table lacks;
    - planted fine content raises G and P in the simulation;
    - margins and the power summary.
  - Job scripts `job_s209.sh`, `submit_s209.sh` and `wait_s209.sh` are stage 208's, adapted. The tables are stage
    208's (`adni/stage208/tables/`), checked against `new_data_3/`.
  - The simulation (80 null; 20 runs at each of P .02, P .05 and G .05) has been running since 14:06.
  - The user said "yes and run it": the dry run and submission follow once the simulation is read.
- **Simulation (14:06–14:19, PC, synthetic, before any ADNI result; `sim.json`).** 80 null runs and 20 power runs at
  each of P .02, P .05 and G .05.
  - **Null:** the base reads the targets at .384. G is C2 −.014 [−.017, −.009] and C1 −.015 [−.018, −.011] (median and
    95% range); this is the kernel's cost when the code adds nothing. P is +.005 [+.001, +.011].
  - **m_G = −.0102, m_P = .0085.**
    - m_G is negative, so rule G as written reads three bands: "adds" (above 0 with its interval, every seed above
      0), "adds nothing detectable" (within the null, below −.010), and "unresolved" between them. Not amended.
  - **Null verdicts (G 2 mm / G 1 mm / P):** 72 of 80 "nothing / nothing / does not"; 4 "carries" (P's false-positive
    rate 5%); 4 with a G unresolved.
  - **Power:**
    - P "carries" in 1.00 of runs at .02 and at .05 (median P +.067 and +.119);
    - G "adds" at both resolutions in 1.00 of runs at .05 (median G +.100 and +.073).
- **Submitted (14 Dec 14:21, multiview-crl-e0)**, under the user's "yes and run it".
  - The dry run passed every check: the stage187 modules, panel_check, both tables, and the three 1 mm exports
    against stage 192's checksums.
  - `submit_s209.sh` copied `incremental209.py` (4c6585a134c4), `subfields208.py` (107333f0ee06) and `job_s209.sh`
    (e11c06ce42cc), then submitted `burden-s209` (CPU).
  - `wait_s209.sh` (PID in `wait.pid`) reads the rules.
- **Read (14 Dec 14:25, multiview-crl-e0; `rules.txt`, `rules.json`, `score.json`).** The job ran 14:21–14:23
  (subfields 100 s, tau 15 s). 778 subjects with subfields and 417 with tau, as in stage 208.
  - **Gates:** I, S, T and B pass. The base (FreeSurfer's table, ASHS ICV, acquisition) reads the subfields at .391,
    against the simulation's .384. Per target it ranges from .14 (left PHC) to .63 (right CA1).
  - **G (gain over the base):**
    - C2 −.0103 [−.0212, −.0015]; C1 −.0043 [−.0145, +.0033]; A2 −.0067; A1 −.0051.
    - Every seed of every code is below 0.
  - **P +.0100 [+.0050, +.0162]** (seeds 42/1/2: .011/.010/.008).
  - **RULE G, 2 mm: ADDS NOTHING DETECTABLE. RULE G, 1 mm: UNRESOLVED** (between m_G and 0). **RULE P: CARRIES.**
    The reading matches none of the fixed ones: described as it comes.
  - **Described:**
    - Δ = G(C1) − G(C2) +.006 [+.001, +.011]. D (contrastive − autoencoder): 2 mm −.004, 1 mm +.001, both intervals
      across 0.
    - **Gain per target:**
      - The MTL cortex gains slightly for every code: ERC +.003 to +.017, BA36 −.008 to +.021, left BA35 −.002 to
        +.006.
      - The hippocampus proper and PHC lose: CA1 −.012 to −.028, DG −.005 to −.019, PHC −.004 to −.050.
      - Per target there is no null, so this is only a pattern.
    - The codes alone (raw log volumes) read .191 (C2), .192 (C1), .201 (A2) and .199 (A1).
    - **Tau:** base .22 (entorhinal) and .29 (meta-temporal); G −.024 to −.033 for every code; P +.012 [−.006, +.028].
  - **Against the simulation:**
    - The real G values (−.004 to −.010) lie at the top of or just above the null's range (C2 −.017 to −.009; C1
      −.018 to −.011), far below the G power runs (+.07 to +.10).
    - P (+.010) lies between the null's 95th percentile (.0085) and its 97.5th (.011), far below the P power run at a
      .02 share (+.067). One seed (.008) is under m_P.
    - So P "carries" by the rule, but the effect is a small fraction of the smallest simulated share, near the null's
      edge. The null's false-positive rate is 5%.
  - **Expectation against result:** G 2 mm as expected; G 1 mm unresolved, where I expected nothing. P carries, where I
    expected does not, but only just.
  - **What it means:**
    - **No code, at either resolution and under either objective, adds detectably to FreeSurfer's table** in
      predicting the hippocampal subfields from the dedicated T2 scan. Stage 208's corrected question answers no.
    - **The 1 mm-only content (stage 207's 9%) carries at most a trace of subfield anatomy beyond the table.** By the
      simulation's scale, it is well under .02 of the code's variance, so it is not mainly fine MTL anatomy.
    - The 1 mm code costs the base a little less than the 2 mm code (Δ +.006), consistent with that trace.
    - The small positive gains on ERC and BA36 for every code, the autoencoders included, are a lead only; they are
      not ruled.
    - What the 1 mm-only content mostly is remains unnamed. It is not FreeSurfer's table, not subfields, and not
      mostly acquisition (stage 207: anatomy .16, acquisition .09).
