# Stage 147: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9257–9368 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 147: tested directly and with known power, does the contrastive-only content carry any clinical label? (no training; rules written 7 Dec about 13:13, before its code ran and before any result; the user asked "are you sure this is the best way to test this association?", then said "yes" to this design)

- **Why.** Stages 142 and 146 asked whether seed 42's whole code adds to the autoencoders under a flexible held-out
  readout. That test has three weaknesses:
  - The content is about 6% of the code, so testing the whole code dilutes it.
  - A 20-input kernel fitted to residuals pays an overfitting cost on 200–400 subjects. Hence the negative gains on
    CSF and prognosis.
  - Its power on the real data is unknown, so a null result has no stated size.
  This stage tests the content itself, with few degrees of freedom and a measured power.
- **The content:** stage 143's construction, unchanged, through its pinned `name_content.py`.
  - Per view, it is the part of seed 42's code that both autoencoders cannot predict and seeds 1 and 2 can.
  - It is cross-fitted over all 1,552 subjects in stage 141's five folds, so no subject's content saw that subject.
  - The two views' contents are put side by side and reduced to their top **K = 5** principal directions, L.
- **The base:** the top 10 principal components of both autoencoders' codes (both views side by side), with an
  intercept.
- **Targets:** stage 142's (MMSE, p-tau217, Aβ42/40, NfL and GFAP from plasma, diagnosis, age) and stage 146's
  cross-sectional ones (tau PET 2, CSF 4, neuropsychology 10, traits 3), built by the same pinned code from the same
  tables. That makes 26 targets.
  - Each is read on every main subject that has it, with no split: the content is already cross-fitted, and the test
    is linear.
- **The statistic and test** (continuous and 0/1 targets alike):
  - The partial R² of L given the base: (RSS_base − RSS_full) / RSS_base.
  - Its p comes from 2,000 permutations of L's rows after both are residualized on the base (Freedman–Lane).
  - Benjamini–Hochberg at q = .05 across the 26 targets and the prognosis tests together.
- **Prognosis**, for subjects CN or MCI at the scan (diagnosis nearest the T1 within 180 days):
  - **Conversion:** a Cox model of the time to the first worse diagnosis within 5 years, censored at the last
    diagnosis. Its covariates are the base and MCI at the scan, plus L. Implemented in numpy (Breslow ties), with the
    likelihood-ratio statistic for L and 2,000 permutations of L's rows.
  - **Decline:** each subject's least-squares slope of CDR-SB, and of ADAS13, over visits from 90 days before the T1
    to 5 years after (two or more, at least a year apart).
    - It is regressed on the base, the baseline score and L, weighted by each slope's precision (visits × span²).
    - The partial R² for L is tested by permutations, as above. There is no mixed-model library in the container, so
      this two-stage weighting stands in for one.
- **Power, measured on the real data (the spike-in).**
  - For each linear target, at its own subjects and base, a known signal is added: a random unit combination of
    L's base-residualized directions, scaled so its true partial R² is .01, .02, .03 or .05. The same test is then
    run, with 100 draws and 500 permutations each.
  - **The minimum detectable effect** is the smallest of these levels detected (p < .05) in at least 80% of draws.
  - Prognosis's Cox test is not spiked; its power is described from its subjects and events.
- **Rule L, per target:** **associated** if its BH-adjusted q < .05.
- **Rule Z, overall:**
  - **The content carries label information** if any target is associated.
  - **None, to within the measured power** if no target is associated and the median minimum detectable effect over
    the linear targets is at most .03.
  - Otherwise **none found, underpowered**, listing the targets whose minimum detectable effect exceeds .05.
- **Replicas** (otherwise nothing is read):
  - stage 143's content shares, .062 (T1) and .057 (FLAIR), within .005;
  - stage 146's subject count for every shared target, exactly.
- **Described:**
  - every target's partial R², p, q and minimum detectable effect;
  - L's share of the content;
  - the same tests with K = 3 and K = 10, and with age and sex added to the base;
  - each prognosis model's coefficients' signs.
- **Expectation** (written before any result; confidence low):
  - No target associated after FDR.
  - Minimum detectable effects of about .01–.02 for the targets with about 1,000 or more subjects, and .03–.05 for
    tau, CSF and plasma (200–600 subjects).
  - So Z: "none, to within the measured power".
  - Age and diagnosis are the likeliest to show something uncorrected (stage 142's diagnosis hint).
- **Run.** One CPU-only Run:ai job (`burden-s147`), submitted only with the user's OK. It reads stage 146's tables
  (already in `adni/stage146/tables/`), stage 142's tables, the exports and both autoencoders. Only `score.json`
  (aggregates) comes back.
- **Ready 7 Dec about 13:16. Submitted 7 Dec at 13:18 as `burden-s147`**, after the user said "yes". Every check
  passed. Files in `causal/stage147/`:
  - `leftover_tests.py` (51b4f2e4ca55): the content (stage 143's), L, the base, the linear test, the spike-in, BH,
    a numpy Cox model (Breslow) and the weighted slopes, and the rules. Pinned copies of stages 139–146's
    modules.
  - `test_leftover_tests.py` (24b5ea096611): 8 tests pass.
    - A signal is found and noise is not (p roughly uniform under the null).
    - The partial R² equals two regressions' to 1e-10.
    - Power rises with the spiked effect, and BH matches a hand computation.
    - The Cox fit equals statsmodels' PHReg (Breslow, with ties) to 1e-5, and the Cox test finds a planted
      effect.
    - The weighted test.
    - Prognosis times, censoring and slopes from stand-in tables.
    - End to end, a planted target is the one associated; nothing is read when a replica fails.
  - With 2,000 permutations the smallest p is about .0005, so BH over 29 tests can reach q ≈ .015.
  - `job_s147.sh` (362a357ba67f), `submit_s147.sh` (ff986a955d7f; no copy: stage 146's tables are on the
    cluster), `wait_s147.sh` (69be9779965c).

- **Read 7 Dec about 13:26.** The job ran 13:18–13:24. `score.json` (edaaff4976cd) and `rules.txt` (e1a5bb26933d) are
  in `causal/stage147/`. **Z: the content carries label information.** 19 of 29 tests are associated at q < .05.
  - **Replicas exact:** stage 143's shares 2 of 2; stage 146's subject counts equal. L (K = 5) holds .49 of the
    content.
  - **Associated (partial R², q):**
    - cognition and function: ADAS13 .048 (.002), MMSE .045, CDR-SB .042, logical memory delayed .034, FAQ .033,
      MoCA .031, RAVLT immediate .024, animal fluency .024, RAVLT delayed .015, GDS .010;
    - diagnosis .033 (.002); age .019 (.006);
    - CSF t-tau .057 (.010), p-tau .052 (.027), Aβ42 .043 (.050); tau PET entorhinal .025 (.022) and meta-temporal
      .020 (.048);
    - not White .014 (.007);
    - conversion (Cox, 67 events in 1,069 subjects): LR 13.6, q .043.
  - **Not associated:**
    - plasma (p-tau217 .014, Aβ42/40 .020 with q .061, NfL, GFAP);
    - CSF p-tau/Aβ42;
    - Trails B; left-handed; Hispanic;
    - CDR-SB decline .029 (q .061) and ADAS13 decline.
  - **Power:** the median detectable effect is .02 (.01 at about 1,400 subjects, .05 for CSF).
  - **Robustness:** the associations hold with K = 3 and K = 10 and with age and sex added to the base (p ≤ .03 for
    all the cognitive ones).
  - **Expectation** (no association after FDR): **wrong.**
  - **Reading, and its caveat.**
    - Tested directly, the content carries modest information (partial R² .01–.06) on cognition, diagnosis, CSF and
      tau PET, and conversion.
    - But this test's base is only the autoencoders' top 10 linear components. Stage 146, with a flexible readout of
      the full autoencoder codes as the base, found nothing.
    - One mechanism could make the content repeat autoencoder information: kernel ridge shrinks its predictions, so
      the residual on E keeps part of what E predicts, and the partner seeds, which share it, can rebuild it in R̂.
    - So these associations may partly be autoencoder information the 10-component base misses. A check with a
      strong base (the autoencoders' own cross-fitted prediction of each target, beside the components) decides it.
      Until then this is not claimed as information the autoencoder lacks.

