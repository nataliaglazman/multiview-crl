# Stage 124: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6639–6736 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 124: does stage 120's full-resolution autoencoder look like the contrastive codes in stages 117–121's analyses, and what separates p-tau217 from the image? (no training; rules written 4 Dec about 12:05, before its code ran and before any result; the user asked "why is ptau not related to the image? also can we compare the autoencoder codes with this graph", then said "yeah" to this plan, Run:ai job included)

- **Why.**
  - Stage 120 compared the 64³ autoencoder with the method's chart only in stage 115b's older graph (age as one
    column, PC, link frequencies). Stage 117's marker tests, stage 121's flexible linear test and stage 119's
    consensus with MMSE as a sink have run only on the contrastive codes.
  - p-tau217 relates to every trained contrastive code beyond age and sex (stages 117 and 118: charts 4/4, 64 units
    6/6, 256 units 6/6; refs 2/4), yet PC never puts it next to the image. The separating sets were not saved, so
    which node accounts for that is unknown.
- **Representations.**
  - Part A: stage 120's 64³ autoencoder (seed 42, one network per view, 14 units) and its untrained starting
    network, loaded as stage 120's `compare.py` loads them (`adni_anchors.representations`, with the 20-unit seed-42
    export fixing the shared subject order). Each view's 14 values are the image block. Label `ae64`; kind code is
    the trained network, kind twin the untrained one. The cohort counts must equal stage 121's.
  - Part S: those, plus the contrastive groups exactly as stages 119 and 121 prepare them (charts, refs, c64, c256).
- **Part A, the autoencoder through today's analyses** (all and held-out subjects):
  - stage 117's `marker_tests`, unchanged: the image against p-tau217, Aβ42/40, NfL, GFAP and MMSE, marginal and
    given age (spline) and sex, kernel and linear test, full sample and 50 subsamples;
  - stage 121's graphs: PC and FCI, the linear test with age as a spline and with every conditioning node flexible,
    full sample and 50 subsamples;
  - stage 119's full-sample graphs: PC and FCI, linear (age as a spline) and kernel test, with and without MMSE as a
    sink; their consensus over the two views;
  - replica: PC with the linear test and age as one column, 50 subsamples, must reproduce stage 120's link
    frequencies (`graphs.csv`, linear test, knowledge version) for every node, kind, view and subset. If it does
    not, part A is not read.
- **Part S** (all subjects, full sample, every key of every group): the p-value of p-tau217 against the image given
  age (spline) and sex; then given age, sex and each of education, APOE4, Aβ42/40, NfL, GFAP and MMSE in turn; NfL
  and MMSE together; and all six. Kernel and linear test, the added nodes as single columns, as in stage 117's
  marker tests. For the contrastive groups, the age-and-sex value must equal stages 117's and 118's part B.
- **Rule P, does the autoencoder carry p-tau217 beyond age and sex?** Kernel test, all subjects, full sample,
  trained autoencoder.
  - p < .01 in both views: **the autoencoder carries it too.** The contrastive codes' p-tau217 result is then not
    specific to contrastive training.
  - In neither view: **contrastive-specific.** In one: mixed.
  - NfL, GFAP, Aβ42/40 and MMSE, and the untrained autoencoder, are described.
- **Rule F, the autoencoder's NfL–image link under the flexible test.** PC, all subjects, trained autoencoder, the
  share of subsamples averaged over the two views. Allspline at least 2/3 of spline: **survives**; at most 1/3:
  **artefact**; otherwise partly (stage 121's F1 thresholds). A spline share under .10: no link to test.
- **Rule S, what separates p-tau217 from the image.** Over every trained contrastive key (all subjects) where
  p-tau217 relates to the image given age and sex (kernel p < .01): for each added node, the share of those keys in
  which adding it alone brings p to .01 or above.
  - **A node explains the link** if its share is .75 or more.
  - If no single node does: **jointly** if adding all six does in .75 or more of the keys, otherwise **not
    explained.**
  - The linear test and the autoencoder are described.
- **Described:** the autoencoder's consensus graphs beside the charts' and the 64-unit codes' (PC and FCI, with and
  without the sink); its NfL and MMSE link shares under both linear tests; every separation p-value per group.
- **Expectation** (confidence low):
  - P: the autoencoder carries it too. It links NfL and MMSE (stage 120) and adjusts for simulated anatomical
    confounding about as well as the contrastive codes (stage 122), and p-tau217's link beyond age and sex likely
    runs through the same atrophy.
  - F: survives (stage 120's linear shares, age as one column: .64 / 1.00).
  - S: MMSE explains it; NfL alone in under half of the keys; all six jointly in nearly all. The replica is exact.
- **Run:** one CPU-only Run:ai job, `burden-s124`, about 10 minutes. Only aggregates come back (JSON and text
  reports), each checked for subject IDs. Code in `causal/stage124/`.
- **Submitted 4 Dec 12:07** as `burden-s124` (the user's "yeah").
  - `test_ae_graph.py` passed (4 tests): part S's age-and-sex value is stage 117's marker test; a mediator separates;
    the loader's state and checks; end to end with the rules on stand-in data.
  - `DRY=1 submit_s124.sh` passed every check: the stage 117–121 module copies, stage 120's `graphs.csv` and stage
    121's charts report match the PC's.
  - Checksums: stage 120's `trained.npz` e59e432d09e3 and `untrained.npz` 0e72236944d3; `ae_graph.py`
    fa134bc8f8e4; `job_s124.sh` 987e2f03750a.
  - `wait_s124.sh` copies the reports back into `causal/stage124/`.
- **Read 4 Dec about 14:45** (`causal/stage124/rules.txt`, `s124.txt`; the job ran 12:07–12:12 and every report came
  back; the rules were evaluated later). **P: the autoencoder carries it too. F survives. S: jointly.**
  - **Checks:** the replica reproduces stage 120's linear-test link frequencies exactly (72 of 72). Part S's
    age-and-sex p equals stages 117's and 118's in all 80 contrastive keys (gap 0).
  - **Rule P:** given age and sex (kernel test, all subjects), the trained autoencoder relates to p-tau217 at p = 6.7e-4
    (T1) and 4.5e-5 (FLAIR). Also NfL (2.0e-3 and 1.4e-5), MMSE (1.0e-7 and 1.1e-7) and GFAP in T1 (5.4e-3); not
    Aβ42/40 (.09 and .015). Its untrained network relates only to MMSE, in T1 (3.8e-4).
  - **Rule F:** the autoencoder's NfL–image share is .82 with age as a spline and .81 with every conditioning node
    flexible.
  - **Rule S** (18 trained contrastive keys where p-tau217 relates to the image given age and sex): adding NfL alone
    removes the link in .61 of them, MMSE alone .61, NfL and MMSE together .94, all six .78. No single node reaches
    .75, so the verdict is jointly.
    - By group (NfL / MMSE / both): charts .75 / 1.00 / 1.00; refs 1.00 / 1.00 / 1.00 (2 keys); 64 units .83 / .50 /
      1.00; 256 units .17 / .33 / .83.
    - For the autoencoder, NfL and MMSE together bring p to .019 (T1) and .22 (FLAIR).
  - **Consensus** (PC, all subjects, MMSE as a sink; 2 views x 2 tests):
    - Trained autoencoder: age and sex → image under both tests. NfL–image and image → MMSE are in 3 of 4 graphs:
      both linear, plus the kernel test's FLAIR graph for NfL and its T1 graph for MMSE. With two views the tier rule
      calls both "inconsistent".
    - Untrained network: sex → image only.
    - The marker cascade matches the contrastive codes' graphs.
  - **Expectation:** P right, F right, the replica right. S wrong: neither MMSE nor NfL explains the link alone, and
    NfL does in .61 of keys, not under half.
  - **Reading.**
    - On every plasma-marker result, stage 120's reconstruction autoencoder matches the contrastive codes.
      - It carries p-tau217 and NfL beyond age and sex.
      - Its NfL link survives flexible adjustment.
      - Unlike the contrastive codes, the kernel test also finds its NfL link, in FLAIR.
      - So these results show what a trained image code carries, not what contrastive training adds (stages 120 and
        122 read the same).
    - p-tau217's link to the image runs through NfL and MMSE together, which fits tau pathology reaching the scan
      through neurodegeneration.
  - Figures with the autoencoder added: `figures_20261204/` (figs 1, 2, 4c; made at the user's request for a
    supervisor meeting).

