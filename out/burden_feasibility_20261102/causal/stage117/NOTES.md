# Stage 117: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5946–6129 of `HANDOFF_archive_20261210.md`).
It holds Stage 117, Stage 117b.
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 117: on ADNI, does the code's GFAP link survive age entered non-linearly, and does p-tau217 relate to the image at all? (rules written 3 Dec about 22:50, before its code ran; the user said yes to "rerun the linear block test with age adjusted non-linearly … and test whether p-tau217 relates to the image at all")

- **Why.** Check S14 showed that the linear block test reports spurious image–marker links when the marker and the
  image depend on age non-linearly. Stage 115b's linear test linked GFAP for the code (.12–.50 against the twin's
  .00) and NfL (.02–.56). p-tau217 and Aβ42/40 never linked, and whether they relate to the image at all is unknown,
  since PC conditions them away. Session multiview-crl-e0.
- **Data:** stage 115b's, unchanged: 570 subjects (163 held-out), the nine tabular nodes, the charts (11 and 14
  units) and twins (top shared directions at the same width), normal scores, and 50 subsamples of 80%. Code copies are
  taken from commit f0dd7bb, not from the working tree that another session is editing.
- **Part A, age entered non-linearly:**
  - Stage 115b's graph with the linear block test, where **age is a block node: a restricted cubic spline of its
    normal score** (knots at the 5, 27.5, 50, 72.5 and 95% quantiles; 4 columns). Any test that conditions on age
    conditions on the whole spline.
  - The same PC, background knowledge on, α .01.
  - **Replica:** the same run with age as one column, which must reproduce stage 115b's linear numbers.
  - The test guards against a rank-deficient residual (the code audit's finding): a residual direction whose singular
    value is below 1e-10 of its block's own norm is dropped, and an empty side gives p = 1. (Amended about 22:50,
    before any run: the first wording measured against the largest residual singular value, which would keep the
    rounding noise of an all-zero residual.)
- **Part B, the image and each marker** (p-tau217, Aβ42/40, NfL, GFAP, MMSE), per pick, view, code and twin:
  - the marginal test (image ⟂ marker) and the test given age (spline) and sex;
  - both by the kernel test (KCI with median widths, as 115b) and the safe linear test;
  - on all subjects (p) and over the 50 subsamples (the share with p < .01).
- **Rule A1, per marker,** for GFAP and NfL:
  - Δ_m = the sum over the 4 code–twin pairs of f(code) − f(twin), the share of subsamples with the image adjacent
    to the marker.
  - **Survives** if Δ_m with the spline is at least 75% of Δ_m in the replica.
  - **Age artefact** if it is 25% or less.
  - Otherwise partly.
- **Rule B1, p-tau217:**
  - **related to the image** if the marginal kernel test gives p < .01 on all subjects for the code in at least 3 of
    the 4 pick-views;
  - **related beyond age and sex** if the test given age and sex does.
  - The twin's results are read beside them.
- **Described:** f for every node in A; part B for every marker, kernel and linear; the replica against 115b's numbers.
- **Expectation** (confidence low):
  - NfL an age artefact;
  - GFAP partly;
  - p-tau217 related marginally, for code and twin alike, through age, but not beyond age and sex.
- **Route:** one CPU-only Run:ai job, as stages 115 and 115b, with the user's go-ahead ("yes", about 22:45). Only
  aggregates come back.
- **Submitted 3 Dec as `burden-s117`.** It started at 22:55:35. `wait_s117.sh` watches it and copies back
  `age_check.json`, `s117.txt` and the job log after the subject-ID check.
- **Read 3 Dec about 23:00** (ran 22:55:35–22:56:37; 570 subjects, 163 held out; no subject IDs in the copied
  files):
  - **Replica:** it reproduces 115b's linear test exactly: 16 keys, largest f gap 0.0, full-sample image edges equal
    in 16.
  - **A1 GFAP: partly** (kept .28, just above the .25 artefact line; Δ +0.30 with the spline, +1.06 as one column).
    - Code f, spline | one column (twins .00 throughout): 16/T1 .02 | .12, 16/FLAIR .02 | .14, 20/T1 .06 | .30,
      20/FLAIR .20 | .50.
    - Held out: .00 everywhere, either way.
  - **A1 NfL: survives** (kept .83; Δ +1.08 against +1.30).
    - Code f: 16/T1 .48 | .56, 16/FLAIR .46 | .54, 20/T1 .12 | .18, 20/FLAIR .02 | .02; twins .00.
    - Held out: .64 | .36, .18 | .10, .22 | .18, .12 | .08; twins .00.
    - The 16-unit code's full-sample graph keeps image → NfL in both views with the spline.
  - MMSE and sex do not move. Age stays adjacent to the code (1.00); for the twins it moves (.04–.70 with the
    spline, .20–.86 as one column).
  - **B1 p-tau217:**
    - code: related (marginal kernel p ≤ 4e-16, 4 of 4) and beyond age and sex (1e-3, 4e-4, 6e-4, 6e-5; 4 of 4);
    - twin: related (8e-3 to 4e-8, 4 of 4), not beyond age and sex (.2, .2, .1, .02; 0 of 4).
  - **Other markers, all subjects, given age and sex** (kernel; the linear test agrees):
    - code: NfL 3e-4 to 2e-3 (4 of 4), GFAP 6e-4 to 3e-3 (4 of 4), MMSE ≤ 1e-8 (4 of 4), Aβ42/40 .03–.6 (0 of 4);
    - twin: only MMSE (≤ 2e-4, 4 of 4); NfL .07–.3, GFAP .2–.6.
  - **Held out (163), given age and sex:**
    - kernel: nothing below .01 for p-tau217 (.1–.2), NfL (.02–.1) or GFAP (.05–.2), although the code's marginal
      links are there (p-tau217 ≤ 9e-5, NfL ≤ 1e-10, GFAP ≤ 2e-5; the twin's p-tau217 .09–.7);
    - linear: the code's p-tau217 is below .01 in 3 of 4 (.05, 9e-3, 8e-3, 8e-4) and NfL in 3 of 4 (1e-3, 7e-3,
      5e-3; the fourth 1.0e-2), GFAP in none (.05–.3); the twin's in none.
  - **Against the expectation:** wrong on NfL (expected an artefact) and on the code's p-tau217 (expected only
    through age); right on GFAP (partly) and on the twin's p-tau217.
  - **What it means:**
    - The linear test's NfL link is not S14's age artefact. Why 115b's kernel graph never links NfL is open: the
      kernel test relates the code to NfL given age and sex, so the kernel PC separates them through another node. A
      candidate, not tested: MMSE's ceiling, which a linear adjustment cannot remove.
    - The code's GFAP edge was mostly age.
    - Training puts information about p-tau217, NfL and GFAP into the code, beyond age and sex, that the untrained
      twin lacks. In held-out subjects the linear test replicates p-tau217 and NfL; the kernel test has no power at
      163.
    - PC still never keeps p-tau217 adjacent to the image: given the other nodes the association is separated, so
      p-tau217 relates to the code indirectly, not as a direct edge.
    - These are associations adjusted for age and sex only (not education, APOE4 or the other markers), not
      effects.
- **Files** (`causal/stage117/`):
  - `age_check.py`;
  - `test_age_check.py`, 10 synthetic tests:
    - the replica's graph equals 115b's code;
    - on check S14's generator, the spline removes the age artefact (NfL at κ 1.5: .4 with age as one column, .0
      with the spline);
    - it keeps a real link (P3: .9 → 1.0);
    - an end-to-end score on synthetic state;
  - `job_s117.sh`, `submit_s117.sh` (read-only checks, copies with checksums, the submission), `wait_s117.sh`;
  - commit f0dd7bb's `biomarker_graph.py` and `block_graph.py`, byte-identical copies. They differ from the copies
    115b ran on the cluster only by a refactor (`prepare_state`, `score_prepared`).
- **Inputs on the cluster:** checked read-only at about 22:50, all unchanged since 115b:
  - scan table, plasma, MMSE;
  - 115b's `blocks.json`, c00b823d49e8, the same as the PC's;
  - stage 112b's `adni_anchors.py` and `adni_confounding.py`, stage 90's `adni_width.py` and `chart_check.py`, at
    their committed versions;
  - the charts, twins and exports, dated 30 Nov to 2 Dec.

### Stage 117b: the complete graphs with age as a spline, a consensus, and FCI (rules written 3 Dec about 23:30, before its code ran; the user said "ok let's do that" to rerunning 117's graph part with every edge saved plus a consensus view, then asked "also what if we run fci instead of PC?")

- **Why.** Stage 117 saved only the image node's edges, so the consensus graph lacks the rest. FCI drops PC's
  assumption that there is no hidden common cause; a disease process behind MMSE, the markers and the image is
  likely. FCI's adjacencies are a subset of PC's (it removes edges, never adds them). Its news is in the marks: ↔
  for a hidden common cause, a circle where an end is undetermined. FCI is folded into the same job.
- **Data:** stage 117's (= 115b's), unchanged, with the same 50 subsamples of 80%, α .01 and background knowledge on.
  causal-learn's FCI applies the knowledge by orienting every edge at age, sex and APOE4 out of them before its
  rules; a synthetic test checks it.
- **Runs** (per subset, pick, view, code and twin; all rows and 50 subsamples):
  - PC, linear block test, age as a spline;
  - PC, linear, age as one column (the replica: it must reproduce 115b's linear graphs, tabular edges included);
  - FCI, linear, age as a spline;
  - FCI, kernel test (KCI, median widths), age as one column (the kernel handles non-linear age itself).
  - PC with the kernel test is 115b's, unchanged.
- **Saved:** every pair's edge-type counts over the subsamples and every full-sample edge (aggregates only).
- **Consensus** (descriptive, no verdict), per algorithm and per representation (code or twin), over the 8
  full-sample graphs on all subjects (2 picks × 2 views × the linear-spline and kernel tests):
  - **solid:** adjacent in all 8;
  - **majority:** in at least 3 of 4 pick-views under each test;
  - **one test:** at least 3 of 4 under one test and at most 1 under the other;
  - otherwise not drawn (listed as inconsistent).
  - An end's mark (tail, arrowhead or circle) is shown when at least 75% of the graphs with the edge agree on it;
    otherwise it is "mixed".
  - The held-out subset gets the same summary, described only.
- **Expectation** (confidence low):
  - PC's backbone is the one with age as one column;
  - under FCI most marker-to-marker arrows become circles or ↔, image–MMSE becomes ↔ or o–o, and the code's
    image–NfL edge (linear) is dropped or ↔;
  - no new adjacencies (by construction).
- **Route:** one CPU-only Run:ai job, `burden-s117b` (the user's "ok let's do that"). Kernel FCI is the slow part,
  an estimated 15–30 minutes with 30 workers.
- **Files** (`causal/stage117/`): `full_graph.py` and its tests, `consensus.py` (local, from the aggregates),
  `job_s117b.sh`, `submit_s117b.sh`, `wait_s117b.sh`.
  - `test_full_graph.py`, 9 synthetic tests:
    - FCI keeps arrowheads and circles off age, sex and APOE4 (and puts one on age without the knowledge);
    - its adjacencies are a subset of PC's;
    - a planted hidden cause of MMSE and the image reads as MMSE ↔ image in at least 4 of 5 draws;
    - kernel FCI runs;
    - an end-to-end score whose replica equals 115b's code on 16 keys;
    - the consensus tiers and marks.
  - Running both test files in one process hangs: a fork after BLAS threads start. Each runs alone in seconds with
    the BLAS thread counts at 1, which the job sets.
- **Submitted 3 Dec at 23:41 as `burden-s117b`**, after the read-only input checks passed again. `wait_s117b.sh`
  copies back `graphs_117b.json`, `s117b.txt` and the job log after the subject-ID check.
- **Read 4 Dec about 00:10** (ran 23:41:19–23:59:48; kernel FCI 31,996 CPU-seconds, the rest about 500; no subject
  IDs in the copied files; `consensus.py` → `consensus.json`, `consensus.txt`):
  - **Replica:** it reproduces 115b's linear graphs exactly, every edge: 16 keys, largest adjacency gap 0.0,
    full-sample graphs equal in 16.
  - **FCI's adjacencies lie within PC's** in all 32 full-sample graphs (checked on the aggregates).
  - **PC consensus, all subjects, trained code:**
    - solid: age → NfL, age → GFAP, age → image, sex → image, education → MMSE, APOE4 → p-tau217, APOE4 → Aβ42/40,
      p-tau217 → Aβ42/40, NfL → p-tau217, p-tau217 → GFAP, p-tau217 → MMSE, NfL → GFAP;
    - majority: MMSE–image, directions split (image → MMSE in the 4 linear graphs, MMSE → image in 3 kernel ones);
    - one test: GFAP → MMSE (linear);
    - inconsistent: image → NfL (2 of 8, the 16-unit code's linear graphs), education → image (1 of 8).
  - **Twin:** the same backbone and MMSE–image; age → image (2 + 4) and age → GFAP (4 + 2) are inconsistent. Code
    only: age → GFAP and age → image. Twin only: none.
  - **FCI consensus:** the same adjacencies and almost the same marks.
    - education o→ MMSE: a hidden common cause of education and MMSE is not excluded.
    - MMSE–image: an arrowhead at the image in all 7 graphs; the MMSE end is ↔ in the 4 linear graphs and a tail in
      3 kernel ones. In subsamples ↔ is the commonest reading (code: linear 117 of 200, kernel 97 of 200). **FCI
      never says the image causes MMSE.**
    - image–NfL: 2 of 8 (o→, ↔), not in the consensus.
  - **Held out (163):** sparser. Code solid: age → image, sex → image, APOE4 → Aβ42/40, Aβ42/40 → p-tau217,
    p-tau217 → GFAP, NfL–GFAP (marks split). Twin: sex → image and the same markers. MMSE–image is absent in both.
    Aβ42/40 → p-tau217 reverses the all-subject direction.
  - **Against the expectation:**
    - right: PC's backbone is the one-column backbone; image–NfL drops out; no new adjacencies;
    - wrong: the marker arrows do not turn into circles under FCI. The knowledge orients every edge out of age, sex
      and APOE4, and FCI's rules carry those directions downstream (rule R1), so only education–MMSE keeps a circle;
    - partly right: MMSE–image is ↔ in the linear graphs and most subsamples, but MMSE → image in 3 kernel graphs.
  - **What it means:**
    - The trained code's image node, in the consensus, touches age, sex and MMSE and no plasma marker. The twin's
      touches sex and MMSE, with age unstable. Training's difference here is a stable age edge.
    - FCI reads the image–MMSE link as a hidden common cause (disease severity is the obvious candidate), not as
      the image causing MMSE.
    - Stage 117's marker associations beyond age and sex reach the image through MMSE, age and the other markers,
      not as direct edges.
    - The marker-to-marker directions are stable on all subjects but flip in held-out ones, so they are not read
      biologically.
  - **Artifact:** the consensus view is version 4 of https://claude.ai/artifact/S1B386nspfi7RF1YsHVrcj (PC or FCI,
    code or twin, all or held-out subjects, tiers, and an edge table).

