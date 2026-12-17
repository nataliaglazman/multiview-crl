### Stage 231: does a 64-unit code add to FreeSurfer's table in predicting the hippocampal subfields, and does the 1 mm-only content add beyond the 2 mm codes? (stage 209 at 64 units; no training; rules written 16 Dec 11:35, before this stage's code, its simulation or any of its results; after stage 210 the user said "yes" to writing the rules, multiview-crl-e0)

- **Why.**
  - Stage 209 found that no 20-unit code adds detectably to FreeSurfer's table in predicting the ASHS subfields, and
    that the 1 mm-only content adds at most a trace beyond three 2 mm codes.
  - Twenty numbers for a whole brain may have no room for fine anatomy, whatever the resolution. Stage 210 trained the
    1 mm contrastive code at 64 units. The other three 64-unit codes already exist.
  - This stage asks stage 209's questions at 64 units, with stage 209's pipeline unchanged.
  - **Known before these rules:**
    - all of stage 209's results;
    - stage 210's training lines (held-out top-1 .825 / .876 / .918);
    - the width results of stages 180, 181, 185 and 187;
    - stage 207.
- **Codes (64 units, three seeds each, on Run:ai):**
  - **C2:** the 2 mm contrastive code, `stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{seed}.npz`.
  - **C1:** the 1 mm contrastive code, `stage210/exports/adni_n4_192_codebatch_predict1_c64_20k_j6_s{seed}.npz`.
  - **A2:** the 2 mm autoencoder, `stage175/ae96_u64_s{seed}/trained.npz`.
  - **A1:** the 1 mm autoencoder, `stage180/ae192_u64_s{seed}/trained.npz`.
  - **J_s and J′_s:** the three 64-unit 2 mm contrastive codes with 64-unit 1 mm seed s added (256 columns), and the
    same with that code's subjects shuffled (stage 208's `joint`).
  - **Stage 209's four 20-unit groups** are re-read in the same job, on the same subjects, folds and resamples.
- **Subjects, tables, targets, base and statistic:** stage 209's, unchanged.
  - `incremental209.py` and `subfields208.py` are imported from copies beside this stage's code, with only the code
    paths and the simulation's width changed.
  - 14 log subfield volumes, not residualized. The base B is FreeSurfer's table, log ASHS ICV and the acquisition
    one-hot.
  - The gain per target is R²(base + code) − R²(base). The base is ridge; the code is stage 187's K′ on the base's
    honest residuals; everything is cross-fitted together.
  - G is the mean over the 14 targets of the seeds' median view-averaged gain.
  - P is the median over s of G(J_s) − G(J′_s).
  - Tau (described) is read with its own base.
- **The margins** come from stage 209's simulation, rerun on the PC before any ADNI result, with one change: the codes
  have 64 units, and 19 of them are seed-specific (stage 209's 6 of 20, scaled). Everything else is unchanged:
  - 778 subjects; the table of 200 columns from 10 anatomy latents;
  - targets .45 anatomy (nonlinear), .25 fine latents the table lacks, .30 noise;
  - the 1 mm-only share .12;
  - the null, m_G and m_P as in stage 209;
  - power P with the 1 mm codes holding the fine latents at .02 or .05, and power G with every code holding them at .05;
  - at least 60 null runs and 20 power runs per setting (gate T).
  - The generator is not calibrated to the 64-unit codes. The simulation's base R² and its codes' own R² are described
    next to the real ones.
- **Gates:**
  - **I:** all 24 codes (64 and 20 units) hold one set of subjects in one order. This also completes stage 210's
    gate R (its exports in the 20-unit exports' order).
  - **S:** at least 500 subjects with subfields.
  - **T:** as above.
  - **B:** the base's mean R² over the targets is above 0.
  - **A (the pipeline):** the 20-unit re-read reproduces stage 209's G for C2, C1, A2 and A1, and its P, each within
    .0005. If A fails, nothing is read.
- **Rule G (does a 64-unit contrastive code add to FreeSurfer's table?),** for C2 and for C1 separately, with the
  64-unit m_G:
  - **adds:** G ≥ m_G with its interval above 0, and every seed's G(s) above 0;
  - **adds nothing detectable:** G < m_G;
  - otherwise unresolved.
- **Rule P (at 64 units, does the 1 mm-only content add beyond three 2 mm codes and the table?),** with the 64-unit m_P:
  - **carries fine anatomy:** P ≥ m_P with its interval above 0;
  - **does not:** P < m_P;
  - otherwise unresolved.
- **Reading (fixed before results):**
  - **Width gives the codes room for MTL anatomy finer than FreeSurfer's table:** G "adds" at either resolution. At 20
    units neither did (stage 209).
  - **And the 1 mm-only content is part of it:** that, and P "carries".
  - **Width does not change stage 209's answer:** G "adds nothing detectable" at both resolutions, and P "does not".
  - Anything else is described as it comes.
- **Described:**
  - G for A2 and A1;
  - D = G(C) − G(A) per resolution;
  - Δ = G(C1) − G(C2);
  - **W = G(64 units) − G(20 units)** per group, with paired resamples;
  - the gain per target;
  - the base's R² per target;
  - every group's R² from the code alone;
  - tau with the same pipeline.
- **Plain explanations, named before the results:**
  - **Seed and subject noise:** m_G and m_P from the null, the intervals, and every seed above 0.
  - **A wider readout costs more:** K′ fitted on 64 or 256 columns can lose more to noise than on 20. The 64-unit null
    holds that cost, and W's paired intervals show it. A W near 0 could still be a gain and that cost cancelling.
  - **The table modelled linearly:** as in stage 209. A real "adds" could be nonlinear table anatomy, not finer
    anatomy.
  - **Scanner:** acquisition is in B.
  - **Different runs:** stage 150's 2 mm and stage 210's 1 mm codes each changed only `--content-units` from their
    20-unit recipes. Stage 210's held-out top-1 (.83–.92) is lower than stage 157's (.93–.96).
- **Expectation (before results), low confidence:**
  - G: adds nothing detectable at either resolution. Every 20-unit seed was below 0, and the subfields' part beyond the
    table looks small.
  - W: within ±.01 for every group.
  - P: does not, or a trace as at 20 units.
  - Reading: "width does not change stage 209's answer".
- **Built (16 Dec 11:43, multiview-crl-e0).**
  - `score231.py` (cef18113c749) is a thin layer over stage 209's modules. `incremental209.py` (4c6585a134c4) and
    `subfields208.py` (107333f0ee06) are unchanged copies beside it. It adds:
    - the 64-unit code paths;
    - loading all 24 codes in one call (gate I: `adni_anchors.representations` exits if any code's subjects differ);
    - both widths' gains on the same subjects, folds and resamples, with W paired;
    - stage 209's simulation at 64 units, 19 of them seed-specific (its 20 first null runs also read the codes alone);
    - the rules with gate A against stage 209's `score.json`, and this stage's reading.
  - `test_score231.py` (554e334a6ef2), 8 tests pass:
    - the copies are unchanged;
    - W is 0 for equal gains and +.02 for a +.02 shift;
    - the reading;
    - gate A (.0004 passes, .001 fails);
    - the score end to end on stand-ins (both widths, W, tau, no subject ID written);
    - gate I refuses a 64-unit export with two subjects swapped;
    - the simulated codes are 64 wide (J 256), and planted fine content raises G and P;
    - the rules read the fixed reading, and read nothing when gate A or the simulation's width fails.
  - `job_s231.sh` (41d9b93fc82a), `submit_s231.sh` (b2976482d489) and `wait_s231.sh` (3eb986f449a6) are stage 209's,
    adapted. The submit script also checks:
    - the 14 inputs in stage 209's `inputs.txt` against the cluster (what gate A reproduces);
    - stage 210's three exports against the sha256 `wait_s210.sh` logged.
  - The simulation waits for the PC: at 11:43 a desktop session's stage 230 noise run (14 workers) held 16 CPUs.
- **Simulation (16 Dec 12:03–12:24, PC, synthetic, before any ADNI result; `sim.json` 220ee9bb668f).** 80 null runs and
  20 power runs at each of P .02, P .05 and G .05, with 7 workers. It started after stage 230's noise run ended (11:57).
  - **Null:** the base reads the targets at .383, as in stage 209. G (median and 95% range) is C2 −.023 [−.026, −.020]
    and C1 −.026 [−.029, −.022]. That is the kernel's cost when a 64-unit code adds nothing, about twice stage 209's
    20-unit cost (−.014). P is +.005 [−.000, +.010].
  - **m_G = −.0200** (stage 209: −.0102); **m_P = .0083** (stage 209: .0085).
    - Rule G as written again reads three bands: "adds" (above 0 with its interval, every seed above 0), "adds nothing
      detectable" (below −.020), and "unresolved" between them. The unresolved band is twice as wide as stage 209's.
      Not amended.
  - **Null verdicts (G 2 mm / G 1 mm / P):** 72 of 80 "nothing / nothing / does not"; 4 "carries" (P's false-positive
    rate 5%); 4 with G 2 mm unresolved.
  - **Power:**
    - P "carries" in 1.00 of runs at .02 and at .05 (median P +.077 and +.139);
    - G "adds" at both resolutions in 1.00 of runs at .05 (median G +.127 and +.121).
  - **The simulated codes alone** read the targets at .31 (C2) and .29 (C1), median of 20 null runs. Stage 209's real
    20-unit codes read .19–.20, and the real 64-unit codes are read in the job. The generator is not calibrated to
    them, as the rules say.
- **Submitted (16 Dec 12:30, multiview-crl-e0)** after the user's "yes" to the dry run and submission.
  - The dry run passed every check: the tests; stage 209's modules; the stage187 modules and panel_check against the
    PC's; the 14 inputs stage 209 read; stage 210's three exports; the other 64-unit codes present.
  - `submit_s231.sh` copied `score231.py` (cef18113c749), `incremental209.py`, `subfields208.py` and `job_s231.sh`
    (checksums checked) into the checkout's `stage231/`, then submitted `burden-s231` (CPU).
  - `wait_s231.sh` (PID in `wait.pid`) reads the rules.
- **Read (16 Dec 12:34, multiview-crl-e0; `rules.txt`, `rules.json`, `score.json`).** The job ran 12:31–12:33
  (subfields 130 s, tau 15 s). 1,121 training and 431 held-out subjects in all 24 codes; 778 with subfields and 417
  with tau, as in stage 209.
  - **Gates I, S, T, A and B pass.** Gate I means stage 210's exports hold the 20-unit exports' subjects in their order
    (its gate R is complete). Gate A reproduced stage 209's G and P exactly (every difference 0.00000). The base reads
    the subfields at .391.
  - **G at 64 units:**
    - C2 −.0130 [−.0258, −.0046]; C1 −.0165 [−.0305, −.0078]; A2 −.0061; A1 −.0055.
    - Every seed of every code is below 0.
  - **P +.0044 [−.0003, +.0119]** (seeds 42/1/2: .004/.004/.011).
  - **RULE G, 2 mm: UNRESOLVED. RULE G, 1 mm: UNRESOLVED** (between m_G −.020 and 0). **RULE P: DOES NOT.** The reading
    matches none of the fixed ones: described as it comes.
  - **Described:**
    - **W = G(64) − G(20):** C2 −.003 [−.011, +.003]; C1 −.012 [−.019, −.008]; A2 +.001; A1 −.000.
    - D (contrastive − autoencoder) at 64 units: 2 mm −.007 [−.014, −.002], 1 mm −.011 [−.019, −.005]. Δ = G(C1) − G(C2)
      −.003 [−.010, +.003].
    - **The codes alone:** C2 .203, C1 .177, A2 .219, A1 .220. At 20 units they were .191, .192, .201 and .199.
    - **Gain per target:** as at 20 units. The MTL cortex gains slightly: ERC, BA35 and BA36 up to +.03 for the
      autoencoders and up to +.014 for the contrastive codes. The hippocampus proper and PHC lose (−.01 to −.05). There
      is no null per target, so this is only a pattern.
    - **Tau:** G −.022 to −.036 for every code; P +.024 [−.002, +.045].
  - **Against the simulation:**
    - The real G values (C2 −.013, C1 −.017) lie above the 64-unit null's range (C2 −.026 to −.020, C1 −.029 to
      −.022) and far below the G power runs (+.12).
    - Measured from the null's median, the codes recover about .01 of the readout's cost. At 20 units it was .004
      (C2) and .011 (C1). The generator is not calibrated (its codes alone read .30 against the real .18–.22), so this
      is approximate.
    - P (+.004) lies inside the null (95th percentile .008).
  - **Expectation against result:**
    - G: expected "adds nothing detectable", got unresolved, with every seed below 0. Unresolved because the 64-unit
      readout's cost moved m_G to −.020.
    - W: expected within ±.01; C1's is −.012.
    - P: expected does not; correct.
  - **What it means:**
    - **Width does not give the codes anatomy beyond FreeSurfer's table that is detectable here.** No 64-unit code adds
      to the table: no seed's gain is above 0, and the readout loses more to noise than any anatomy it gains.
    - **The 1 mm-only content's trace of subfield anatomy at 20 units (P +.010, carries) is gone at 64 units** (+.004,
      does not).
    - **At 64 units the 1 mm contrastive code reads the subfields less than at 20:** alone .177 against .192, and
      W −.012. The 2 mm contrastive code changes little. The autoencoders read slightly more alone (.22 against .20),
      but their gain over the table does not change (W about 0).
    - The small MTL-cortex gains (ERC, BA35, BA36), largest for the autoencoders, recur at both widths. They are a lead
      only.
