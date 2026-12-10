# Stage 115: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5506–5861 of `HANDOFF_archive_20261210.md`).
It holds Stage 115, Stage 115b, Stage 115b follow-up.
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 115: in a causal graph with blood biomarkers and MMSE, does ADNI's code link to them where its untrained twin does not? (rules written 3 Dec about 11:05, before its code ran and before any biomarker or MMSE value met a code; the user asked for it: "can we also do causal discovery on the codes with blood biomarkers?", and chose the design: "I don't want to use freesurfer measures; i want to only use the rest of the tabular data, with MMSE. i only want to use the code and compare this to the graph deteremined by its untrained twin in the same condition")

- **Why.** Causal discovery is what the paper uses the code for. ADNI has no true graph, so the comparison is the
  user's: the code's graph against the graph its untrained twin gives under the same conditions. Session
  multiview-crl-e0.
- **Feasibility count, 3 Dec about 10:58** (counts only, before this design): of the bank's 1,412 main subjects,
  1,116 have a UPenn plasma draw; 738 within 90 days of the T1, 863 within 180 (237 held-out), 902 within 365.
  `upenn-plasma.csv` (97cbdc819ff1) was copied to the cluster's `adni/stage115/` for it. `blood.csv` and
  `blood_fnih.csv` are one file (the FNIH study: 406 subjects, mostly early visits) and are not used.
- **Subjects.** The bank's main subjects: kept in the manifest, with T1 and FLAIR at most 30 days apart by the
  manifest's dates. Of these, those with a plasma draw within 180 days of the T1, an MMSE within 180 days, and the
  four covariates. **Main: all of them**; the codes saw no biomarker or MMSE in training. Held-out only: described.
- **Nodes:** nine tabular variables and an image block.
  - Covariates, as stage 112b, from `demographics.csv` and `apoe.csv`: age at the T1, sex, years of education,
    APOE4 alleles.
  - Plasma, from the draw nearest the T1 (`upenn-plasma.csv`): log p-tau217 and Aβ42/40 (Fujirebio), log NfL and
    log GFAP (Quanterix).
  - MMSE: the total score (MMSCORE) at the visit nearest the T1 (`mmse.csv`).
  - The image block: one representation's units in one view.
  - No FreeSurfer measure, diagnosis or image summary enters.
- **Representations:** stage 112's picks' codes (16 units s2, 20 units s42), each view, and their untrained twins
  (stage 112's floors). That gives 8 graphs in 4 code–twin pairs.
- **Discovery:** PC-stable with Fisher-z tests at α = .01, on normal scores (each variable's ranks mapped to normal
  quantiles over the subjects used), with no depth limit.
  - It is implemented in numpy, because causal-learn is not in the container. Before the run it is checked against
    causal-learn's PC on synthetic data, on the PC.
  - Orientation is described only: age, sex, education and APOE4 take no arrows from the rest; then v-structures and
    Meek's first rule.
- **Measure:** 100 bootstrap resamples of the subjects, the same resamples for a code and its twin. A tabular
  variable's **link frequency f** is the share of resamples in which it is adjacent to at least one image unit.
- **Rule B1, the code links disease variables that its twin does not.** For each pick and view (4 code–twin pairs),
  Δ = the sum over p-tau217, Aβ42/40, NfL, GFAP and MMSE of f(code) − f(twin). Works if Δ ≥ 1.0 in all 4 pairs.
  Fails if Δ < 0.5 in 2 or more. Otherwise unresolved.
- **Described:**
  - every variable's f in each graph, the covariates' too;
  - how many image units each tabular variable touches;
  - the tabular edges' frequencies in each graph, and their agreement between code and twin;
  - the full-sample graphs with orientations;
  - held-out only; α = .05.
- **Expectation** (confidence low): the twins read head size and the ventricles (stage 105), so they link age and sex
  and perhaps MMSE and NfL. The codes link MMSE and p-tau217 more often. Δ about 0.5–1.5: B1 unresolved, leaning
  works in FLAIR.
- **Route:** a Run:ai job, as stage 112b. `mmse.csv` joins the tables in `adni/stage115/`, and only aggregates come
  back, each checked for anything shaped like a subject ID.
- **Files** (`causal/stage115/`): `overlap.py` (the count), `biomarker_graph.py` and its tests, and the job, submit
  and fetch scripts.
- **Amended 3 Dec about 11:15, before any run, at the user's request:** "can you also include a version that
  intriduces background knowledge; with age and sex and genotype,t here are no incoming edges? look at the
  causallearn documentation to see how that works".
  - **Discovery runs causal-learn's own `pc`** (0.1.4.8: stable, Fisher-z, uc_rule 0, uc_priority 2), not a numpy
    port. causal-learn's orientation depends on its edge order and its directed-path bookkeeping, which a port would
    have to copy exactly.
    - The container lacks causal-learn, so the job installs it offline from wheels copied to the cluster:
      causal-learn, momentchi2, pydot, pyparsing, matplotlib 3.9.4 and its compiled parts. They are public PyPI
      wheels for Python 3.12, used only so that causal-learn imports.
    - On synthetic data of this size (860 rows, 29 nodes) one PC run takes about 1 second.
  - **Two versions of every graph:** plain, and with background knowledge.
    - The background knowledge is a `BackgroundKnowledge` that forbids every edge into age, sex and APOE4:
      `add_forbidden_by_node(v, a)` for each of the three nodes a and every other node v. Education is not
      constrained.
    - In causal-learn this removes the edges among the three in the skeleton (each is forbidden both ways). It also
      orients every edge touching them outward before the collider step, and keeps the collider and Meek steps from
      pointing into them.
    - On synthetic data the plain run put 3 arrows into the three nodes, and the run with background knowledge put
      none.
  - **B1 is read in both versions,** with the same thresholds.
  - **Orientation is described in both versions:** for each tabular node, the share of resamples with an arrow from
    an image unit into it, and from it into an image unit. This replaces the orientation described above (my own
    tiers, which included education).
- **Ready 3 Dec about 11:15, not submitted.**
  - 5 tests pass on toy data, including an end-to-end run. With the background knowledge, causal-learn put no arrow
    into age, sex or APOE4 and removed the edges among them; the plain run did point into them.
  - The wheels install offline and causal-learn imports from them (matplotlib 3.9.4 on numpy 1.26).
  - The submit script's read-only checks passed (`adni_confounding.py` d63605f56b51, `adni_anchors.py` da8b2c4ebbc8,
    the plasma table 97cbdc819ff1, the exports and twins present). But Run:ai's login on aicheadnode had expired
    ("the token has expired"), so the user has to run `runai login` before the submission.
  - At about 11:15 the user asked which codes the runs use and wants "the correct code dimensionality". As
    written, they use the two ruled picks at full width (16 units s2, 20 units s42) and their twins.
- **Amended 3 Dec about 11:20, before any run, by the user's choice of code size** ("Method's charts, 11 & 14").
  The user re-logged in to Run:ai about 11:18.
  - **The image block is each pick's method chart, not its full code:** 11 units from the 16-unit code (s2) and 14
    from the 20-unit code (s42). These are stage 90's saved charts (`adni/stage90/{c2,c}/charts/*_u11.npz`,
    `*_u14.npz`).
  - **Each twin is charted the same way in the job,** at its pick's chart width: `adni_width.py chart --agree-on
    unseen` with 5 restarts, stage 90's command and flags.
  - If a twin's shared part is too narrow for that width, it is charted at the widest width the shared part allows.
    The pair is flagged in the read, and B1 still counts it.
  - B1 and everything described are read on these charts.
- **Submitted 3 Dec 11:22 as `burden-s115`,** a CPU-only Run:ai job (no GPU); it started at 11:22:28.
  - 5 tests pass, now with chart inputs and the flag for a narrower twin chart.
  - Every read-only check passed. These cluster copies are the PC's: `adni_width.py` 04369a9e05ec, `chart_check.py`
    978d7496f9c3, `adni_confounding.py` d63605f56b51, `adni_anchors.py` da8b2c4ebbc8 and the plasma table
    97cbdc819ff1. The two picks' exports, twins and 11- and 14-unit charts are present.
  - Copied to the cluster: `biomarker_graph.py` (ec4493cc9556), `job_s115.sh` (6b0790523cd1), the nine wheels, and
    `mmse.csv` (448f5fd81875, into `adni/stage115/`).
  - `wait_s115.sh` copies back `graphs.json`, `s115.txt` and the job log, each first checked for subject IDs.
- **The first submission failed at the twin chart, before any scoring.**
  - The twin of the 16-unit code keeps only 3 shared T1–FLAIR directions on unseen subjects, so the chart step can
    chart it at 2 units at most, not 11. Its first stage is in the twin's chart JSON: training canonical correlations
    .72, .60, .49, .33, .29, …
  - With no width to chart, `adni_width.py chart` raises (an empty `max()` in `reading`), so the 11:20 fallback
    never ran.
  - Run:ai restarted the pod twice; I deleted the workload at about 11:25. Nothing was scored.
- **Amended 3 Dec about 11:27, before any scoring, by the user's choice** ("Same width, top shared").
  - Each twin enters at its pick's chart width (11, 14) as its top shared T1–FLAIR directions. This is the chart
    step's first stage as stage 90 ran it (`adni_width.unseen_variates`: its split, standardization and CCA on the
    fitting rows, seed 0) without the keep test.
  - Both graphs in a pair now have the same number of image nodes. The twin's training canonical correlations are
    recorded.
  - The 11:20 fallback (a narrower twin chart) is dropped, and the job no longer charts the twins.
  - 5 tests pass.
- **The 11:27 submission failed at the subject join, before any PC run.** Run:ai restarted it twice; I deleted it at
  about 11:31.
  - The bank manifest's own date columns are mostly empty: its T1 date is blank in 1,579 of 1,606 rows. So my
    same-visit filter, which read them, kept no subject.
  - **Fixed (no change to the design):** the main subjects are now defined as in stages 105, 109 and 112 and in the
    feasibility count. That is: kept in the manifest, the scan table's row naming the same two scans, and the T1–FLAIR
    gap at most 30 days. Dates and the gap come from stage 105's scan table (`adni/stage105/anchors.csv`,
    9b483b2b54c1). Only its scan columns are read, none of its FreeSurfer columns, and its covariates' T1 dates are
    the same ones.
  - 5 tests pass. The toy subjects now carry dates only in a scan table, with no FreeSurfer values.
  - **Counts on the login node** (standard library, counts only):
    - 1,412 main subjects;
    - 1,400 with an MMSE within 180 days;
    - 1,129 with an APOE genotype;
    - 607 with a plasma draw within 180 days that has all four markers;
    - **about 570 with every node, 163 of them held-out.**
  - NfL and GFAP are missing (non-positive codes) in 451 of the table's 2,178 draws, and Aβ42/40 in 6. That is why
    607 is lower than the feasibility count's 863 with any draw. The rules ask for every node, so the four markers
    stay.
- **Resubmitted 11:40 as `burden-s115b`.** Run:ai still listed the deleted `burden-s115` as Deleting, with no pods,
  so the job name is now a setting of the submit and wait scripts.
  - It started at 11:40:38. causal-learn imported (numpy 1.26.4, matplotlib 3.9.4), and scoring began at 11:40:50.
  - Its subject counts: 1,412 main, 1,129 with the covariates, 607 with plasma, 1,400 with MMSE, **570 with every
    node**.
  - The first watcher quit on the previous run's traceback, still in the old `score.log`. It was restarted on the
    fresh logs.
- **Read 3 Dec about 11:50** (`causal/stage115/s115.txt`, `graphs.json`; the job ran 11:40–11:44). **B1 is unresolved
  in both versions:** Δ = +0.60 (16-unit pick, T1), +0.17 (16, FLAIR), +1.08 (20, T1), +0.69 (20, FLAIR). One pair
  reaches 1.0 and one is under 0.5. Subjects: 570 with every node (163 held-out).

  Link frequency f, all subjects, α .01, plain; the version with background knowledge is within .02 in every cell.
  Codes are the method's charts (11, 14 units); twins are their top shared directions at the same width.

  | | age | sex | educ. | APOE4 | p-tau217 | Aβ42/40 | NfL | GFAP | MMSE |
  |---|---|---|---|---|---|---|---|---|---|
  | 16 code T1 | 1.00 | 1.00 | .63 | .21 | .02 | .03 | .55 | .46 | .75 |
  | 16 twin T1 | .67 | 1.00 | .32 | .07 | .04 | .21 | .11 | .14 | .71 |
  | 16 code FLAIR | 1.00 | 1.00 | .50 | .30 | .02 | .04 | .50 | .15 | .90 |
  | 16 twin FLAIR | .82 | 1.00 | .38 | .25 | .19 | .07 | .29 | .08 | .81 |
  | 20 code T1 | 1.00 | 1.00 | .68 | .23 | .06 | .11 | .74 | .44 | .86 |
  | 20 twin T1 | .93 | 1.00 | .51 | .20 | .23 | .14 | .10 | .06 | .60 |
  | 20 code FLAIR | 1.00 | 1.00 | .69 | .26 | .04 | .28 | .50 | .48 | .91 |
  | 20 twin FLAIR | .98 | 1.00 | .83 | .14 | .16 | .12 | .32 | .08 | .84 |

  - **What the codes add over their twins:** neurodegeneration and astrocyte markers. NfL is .50–.74 against
    .10–.32 in all four pairs, and GFAP .15–.48 against .06–.14. MMSE is high for both (.75–.91 against .60–.84).
  - **What neither links directly:** p-tau217 and Aβ42/40 (codes .02–.28, twins .04–.23). The twins are slightly
    higher on p-tau217, which pulls Δ down. These markers reach the image only through other nodes: APOE4 → p-tau217
    → MMSE, and NfL → p-tau217.
  - **Background knowledge:**
    - It barely changes the skeleton; B1 is the same to .01.
    - It fixes the direction at age and sex. In the plain graphs an image unit points into age in 59–100% of
      resamples and into sex in 35–79%. With the background knowledge, no arrow points into age, sex or APOE4, and age
      and sex point into the units.
    - Arrows from a unit into MMSE are unchanged (codes .41–.79, twins .50–.68).
  - **Full-sample graphs:**
    - The tabular part is the same for every representation: age → NfL, age → GFAP, education → MMSE, APOE4 →
      p-tau217, APOE4 → Aβ42/40, p-tau217 → Aβ42/40, NfL → p-tau217, p-tau217 → GFAP, p-tau217 → MMSE, NfL → GFAP,
      GFAP → MMSE. Only the age–NfL edge is undirected in the plain version.
    - Every code graph attaches MMSE to an image unit, and the 20-unit charts also attach NfL (u3 → NfL in both
      views). Twins attach MMSE in FLAIR only and never NfL.
  - **Described:**
    - Held-out only (163): the NfL gap holds (codes .54–.61, twins .09–.19); MMSE is noisy (codes .08–.69, twins
      .17–.50).
    - At α .05 every link is more frequent, with the same pattern: NfL .78–.90 against .28–.67, GFAP .31–.73
      against .20–.34, and p-tau217 higher in the twins.
  - **Expectation** (twins link age and sex and perhaps MMSE and NfL; codes add MMSE and p-tau217; B1 unresolved,
    leaning works in FLAIR): **partly wrong**. B1 is unresolved, but the codes add NfL and GFAP, not p-tau217, and
    FLAIR is not the stronger view.
  - **Caveats:**
    - These are cross-sectional data, so PC's arrows are not causal evidence beyond the background knowledge.
    - Fisher-z on normal scores sees only monotone dependence. Anatomy held non-linearly in the chart (the user's
      completeness criterion, 11:25) can be missed. A kernel test (KCI) would match that criterion but is far slower.
- **Figure, 3 Dec about 12:05** (at the user's request): https://claude.ai/artifact/S1B386nspfi7RF1YsHVrcj (private).
  - Version 1 was a results page. Version 2 is, as the user asked, the causal graph alone in a conventional layered
    layout (dagre, top to bottom, background variables on the top row). Every edge carries its mark: arrow, dashed
    for undirected, or double arrow for conflicting.
  - Controls: code or twin, the four codes, background knowledge on or off, and all or held-out subjects.
  - It draws only the saved full-sample edges, every edge touching a tabular node. The edges among image units were
    only counted, so they are not drawn.
  - `biomarker_graph.py full` (tested; it reproduces the saved edges exactly and adds the unit–unit ones) and
    `job_s115_full.sh` are ready. Submitting them was blocked by the permission classifier at about 12:00. The user
    OK'd it ("sure"), and it was submitted 12:09 as `burden-s115-full`.
  - **Done by about 12:12** (`causal/stage115/full_graphs.json`, checked for subject IDs). All 48 graphs reproduce
    `graphs.json` exactly: the same edges touching a tabular node, and the same number of edges between image units.
  - **Figure version 3** draws the complete graphs. Edges between image units are lighter, and a control hides them
    for the compact view. Units with no edge at all sit in a bottom row; they appear in 26 of the 48 graphs, mostly
    the twins'.
  - **The user asked whether version 2 is right; it looks different from version 1.** Version 1 drew each image
    link from the resample frequency f (any f ≥ .05). Version 2 draws the one PC graph on all subjects. The two
    agree, checked over the 16 graphs × 9 nodes on all subjects at α .01:
    - every full-sample unit edge has f ≥ .50 (52 of 52, median .98);
    - nodes without one mostly have f < .5 (76 of 92), but 16 have f .50–.71. For example, education in the 20-unit
      T1 code has f .68 and no edge.
  - **Caveat on f (the stage's measure, described now):** the resamples draw with replacement. Each holds about 63%
    distinct subjects, but Fisher-z still counts n = 570, so weak links pass in many resamples and f runs high
    against the full-sample graph.
    - Code and twin share the resamples, so B1's comparison is matched, but the levels of f overstate how often a link
      would recur in a new sample.
    - Subsampling without replacement would avoid this.

### Stage 115b: stage 115 with the image as one block node (rules written 3 Dec about 12:20, before its code ran; the user asked for it: "what if we were to treat the block as an actual block instead of individual units?", then "both tests")

- **Why.** The method identifies the shared content as a block, up to an invertible map. The chart's units are one
  basis of it, so unit-level edges (stage 115's u9 → u8 → u5 …) depend on that basis. One block node asks the
  question stage 115 is about, invariant to the basis. Session multiview-crl-e0.
- **Data, unchanged from stage 115:**
  - the same 570 subjects (163 held-out) and the same nine tabular nodes;
  - the same charts (11 and 14 units) and twins (top shared directions at the same width);
  - the same normal scores, through `biomarker_graph.prepare`, imported unchanged.
- **Graph:** ten nodes, the nine tabular ones and **image**, the chart's or twin's units as one multivariate node.
  causal-learn's own `pc` (stable, uc_rule 0, uc_priority 2), plain and with the same background knowledge (no edge
  into age, sex or APOE4). A block-aware test is plugged in through PC's test factory; causal-learn's files are not
  modified.
- **Two tests,** each used for every test PC makes:
  - **linear:** a partial canonical-correlation test, Bartlett's χ² on the canonical correlations of X's and Y's
    residuals on Z, with p·q degrees of freedom. It is the multivariate counterpart of Fisher-z and equals it in
    spirit when both sides are single variables.
  - **kernel:** causal-learn's KCI (`KCI_UInd`, `KCI_CInd`; Gaussian kernels, median-heuristic widths, gamma
    approximation), with the block as one multi-dimensional variable. It sees non-linear dependence, which is the
    user's completeness criterion. **The kernel test is the primary reading.**
- **Resampling:** subsamples of 80% without replacement, the same draws for a code and its twin. This fixes stage
  115's bootstrap inflation. **f** is the share of subsamples in which a tabular node is adjacent to the image node.
  Each pair also gets the full-sample graph.
- **Rule B2, per test:** for each pick and view (4 code–twin pairs), Δ = the sum over p-tau217, Aβ42/40, NfL, GFAP and
  MMSE of f(code) − f(twin). Works if Δ ≥ 1.0 in all 4 pairs; fails if Δ < 0.5 in 2 or more; otherwise unresolved.
  These are B1's thresholds. Each test gets its own verdict; the kernel test's is the main one.
- **Described:**
  - f for every node, both tests and both versions;
  - arrow shares into and out of the image node;
  - the full-sample graphs with their marks;
  - held-out only; the linear test at α .05;
  - tabular-edge agreement with stage 115;
  - running time.
- **Expectation** (confidence low):
  - Both tests link the image to age and sex for code and twin.
  - The code adds NfL and MMSE, and probably GFAP; neither links p-tau217 or Aβ42/40 often.
  - The kernel test links more than the linear one, for both.
  - B2 is unresolved (linear) and unresolved or works (kernel).
  - With background knowledge, age, sex and APOE4 point into the image. The image's edges to NfL and MMSE are mostly
    undirected or point out of the image.
- **Cost and route:** one CPU-only Run:ai job, as stage 115, with the user's go-ahead ("both tests"). The subsample
  count is fixed after a timing check on synthetic data (50 planned, 30 if the kernel test would take over an hour).
  Only aggregates come back.
- **Files** (`causal/stage115/`): `block_graph.py` and its tests, `job_s115b.sh`.
- **Before any run, about 12:19:**
  - The first draft of the kernel test kept causal-learn's default kernel width (`est_width='empirical'`), not the
    rules' median heuristic. On a synthetic 14-dimensional block it gave the same p (.469) for every variable, even
    one correlated .70 with a unit. That width ignores the data's scale, so in 14 dimensions the kernel matrix is
    near the identity.
  - With `est_width='median'`, as the rules say, it finds the planted dependences (p 10⁻⁹ to 0) and leaves the
    independent pair alone (.73). A test now guards this.
  - 6 tests pass. A kernel PC run on 456 rows takes about 25 s, a linear one 0.1 s. **So 50 subsamples, as
    planned.**
- **Submitted 3 Dec 12:20 as `burden-s115-block`,** a CPU-only Run:ai job (24–32 cores, 30 workers), with the user's
  go-ahead ("both tests"). It started at 12:20:35. `burden-s115b` was already the name of stage 115's resubmission.
  - Copies: `block_graph.py` 39e108261428 and `job_s115b.sh` d8a462d14421. The cluster's `biomarker_graph.py`
    (de7ba2556383) is the PC's.
  - A background watcher copies back `blocks.json` and `s115b.txt` once the log says DONE, each checked for subject
    IDs.
- **Read 3 Dec about 15:20** (`causal/stage115/s115b.txt`, `blocks.json`; the job ran 12:20–12:53, 57,791 CPU
  seconds for the kernel test and 533 for the linear one). **B2 by the kernel test, the primary reading: fails in both
  versions** (Δ +0.12, −0.06, +0.22, −0.00). **By the linear test: unresolved** (Δ +0.90, +1.32, +1.14, +0.58).
  The background knowledge changes no Δ.
  - **Kernel test, all 570 subjects, background knowledge on:**
    - The image links to sex in every graph (1.00) and to age in every code graph (1.00; twins .58–1.00).
    - MMSE links for codes and twins alike: codes .22–.94, twins .14–.98.
    - NfL, p-tau217 and Aβ42/40 never link to the image for either. GFAP links .02–.10 for codes, never for twins.
      Education links .06–.28 for codes, 0–.10 for twins.
    - So by the kernel test the code's graph and its twin's are nearly the same.
  - **Linear test:** the code's block links NfL (.54 and .56 for the 16-unit code; .18 and .02 for the 20-unit
    code), GFAP (.12–.50) and MMSE (.70–1.00) more often than the twin's, which never links NfL or GFAP (MMSE
    .24–.94). This is stage 115's pattern, at the block level.
  - **Full-sample graphs:**
    - With background knowledge, every graph has age → image and sex → image. MMSE is attached in 7 of 8 kernel
      graphs, oriented both ways.
    - Linear: image → NfL for both 16-unit codes and image → GFAP for the 20-unit FLAIR code. No twin graph links
      either.
  - **Held-out only (163):** by the kernel test the image links only to age (codes .84–.98, twins 0–.08) and sex. No
    disease marker links for either.
  - **Expectation** (code adds NfL and MMSE; the kernel test links more than the linear one): **wrong.** The kernel
    test links less: it never finds NfL.
  - **Reading.** The code's extra links to NfL and GFAP (stage 115; the linear block test here) do not survive the
    kernel test. Two explanations fit, and this stage cannot separate them:
    - the links are weak and monotone, which a linear test detects with more power;
    - or the kernel test's conditional versions lose power with multi-dimensional conditioning sets at 456 rows, so
      PC removes edges it should keep.
    - Either way, by the primary rule this stage gives no evidence that the trained code links disease markers more
      than its twin. Only age, sex and MMSE link robustly, and the twin links them too.

### Stage 115b follow-up: 14-unit reconstruction baseline

- **Submitted 3 Dec as `burden-s115b-ae14`** with the user's go-ahead. The inputs were present.
  The pod was pending at the first check. Run:ai displayed its recurring cluster connection error.

- Fit separate 3D convolutional autoencoders to T1 and FLAIR on the original ADNI training split.
  Each maps a scan pooled to a 16³ grid through 14 values and reconstructs that grid from those values.
  Select each checkpoint by validation reconstruction loss. Training uses only image intensities.
- Compare the two 14-unit codes with the 14-unit Stage 115b chart from the 20-unit seed 42 model.
  Include each method's untrained control. Use the same cohort order, 50 subsamples, linear and
  nonlinear block tests, and graph settings as 115b. Describe the four representations' link
  frequencies for every factor on the full and held-out cohorts. Expect stable age links and weak
  held-out biomarker links for both trained models. This checks whether ordinary reconstruction
  produces the same graph pattern as contrastive training and charting.
- Scripts are in `causal/stage115b_autoencoder/`. On the cluster, place that folder directly
  under the experiment directory with copies of the updated `block_graph.py` and
  `biomarker_graph.py` from `causal/stage115/`. Run `job.sh` from the cluster checkout root.
  The job uses an A100 and Stage 115b's installed graph dependencies.
  The aggregate comparison is `adni/stage115b_autoencoder/graphs.csv`; exports stay on the cluster.
- **Read by multiview-crl-e0 at the user's request, 3 Dec about 15:35** (copied `graphs.csv` after the subject-ID
  check; 50 subsamples; background knowledge on). The rows give the share of subsamples in which the image block
  links each node.
  - **Kernel test, all subjects:** no representation links p-tau217, and NfL hardly at all. The autoencoder links
    NfL .00 / .12 (T1 / FLAIR), its untrained version .10 / .00, the chart .00 / .00 and its twin .00 / .00.
    - MMSE links the chart (.60 / .94) and twin (.48 / .98) more than the autoencoder (.16 / .04).
    - The untrained autoencoder links Aβ42/40 in FLAIR (.64).
  - **Linear test, all subjects:** the autoencoder links NfL .06 / **1.00** and MMSE 1.00 / 1.00. The chart links
    NfL .18 / .02 and GFAP .30 / .50. **The untrained autoencoder links NfL .48 / .42** and Aβ42/40 .44 in FLAIR.
  - **Held-out subjects, kernel test:** none of the four links any disease marker beyond .04.
  - **Reading.** A linear-test NfL link is not specific to contrastive training: reconstruction codes and even an
    untrained encoder show it. With stage 115b, the biomarker links are not evidence for the method.
- **Images of the autoencoders' reconstructions** (described only; prepared by multiview-crl-62, 4 Dec about 09:40).
  The user asked to see them and chose per-subject images, allowing them back to the PC ("2").
  - **What it renders:** three held-out subjects, at the 10th, 50th and 90th percentile of reconstruction error. For
    each, the T1 and FLAIR scan's middle slice in three planes (64³), the 16³ input and the rebuilt slice.
  - **What comes back:** `images.npz` and `summary.json` only, with no subject IDs or row numbers.
  - **Code:** `causal/stage115b_autoencoder_images/` (`render.py` imports this follow-up's `train.py` read-only).
    `job.sh` is one CPU-only job, `burden-ae14-images`. `submit.sh` makes read-only checks, copies the code and
    submits; it also starts `fetch.sh`, which copies the two files back and draws `out/ae14_{axial,coronal,sagittal}.png`.
  - **Tests:** `test_render.py` passes on stand-in volumes, and `job.sh` ran to DONE in a mock cluster layout.
  - `DRY=1 submit.sh` passed every check at 09:38 (`train.py` 61569939020a on both machines). The permission
    classifier blocked this session's submission, so the user ran `submit.sh` at about 09:41.
  - **Read 4 Dec 09:46** (`causal/stage115b_autoencoder_images/out/`). The job ran 09:41:58–09:42:04, and `fetch.sh`
    copied the two files back and drew the figures. 156 held-out subjects.
    - On the 16³ grid, inside the brain, the reconstruction's median R² is .86 in T1 (10th–90th percentile .79–.89)
      and .82 in FLAIR (.74–.86).
    - The three rows read .87 / .87 (good fit), .87 / .79 (typical) and .75 / .65 (poor fit), T1 / FLAIR.
    - **What it keeps:** the brain's outline and size, the rough place of the ventricles, and the darker brainstem
      and cerebellum in FLAIR. The 16³ input itself has no sulci or cortex (each cell averages 4 × 4 × 4 bank
      voxels).
    - **The poor fit is a brain with large ventricles.** Its rebuilt ventricles are paler and more spread out than
      in its input: the 14 values pull an unusual brain towards the average.
    - The best checkpoints were epochs 93 (T1) and 98 (FLAIR) of 100, so the validation loss was still falling. The
      baseline may be undertrained, and stage 115b's comparison should say so.

