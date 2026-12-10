# Stage 121: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6406–6467 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 121: do the linear test's one-test links survive when every node it conditions on enters flexibly? (rules written 4 Dec about 10:10, before its code ran; the user said "ok" to: rerun the linear test with every continuous node it conditions on entered as a spline, not just age; a synthetic check on the PC first, then one small cluster CPU job)

- **Why.** The kernel and linear tests agree that the codes relate to NfL and MMSE beyond age and sex (stage 118's
  part B), but disagree once the graph search conditions on more nodes: the linear test alone links NfL and the image
  (.17–.50 of subsamples, kernel at most .03), keeps the 64-unit code's MMSE–image edge (5 of 6 graphs, kernel 0) and
  GFAP–MMSE in the charts. Check S14 showed the linear test links nodes spuriously when a node it conditions on
  acts non-linearly; age now enters as a spline, every other node still linearly. Either the kernel test misses real
  links there (power), or the linear test's links come from linear adjustment (artefact).
- **The test (allspline):** stage 117's linear group test, the two tested nodes as in its spline mode, but every node
  it conditions on entered flexibly: at most 5 distinct values as indicators (sex, APOE4), otherwise a restricted
  cubic spline at its distinct 5/27.5/50/72.5/95% quantiles (education, the markers, MMSE with its ties; age as
  before); the image block as it is. `causal/stage121/spline_graph.py`.
- **Part A, synthetic, on the PC (before any cluster job):** check S14's generator with GFAP, not age, as the common
  cause through which NfL (exponentially) and an image latent (quadratically) bend; 456 rows; PC, alpha .01,
  background knowledge on; 20 draws per scenario: N0 (no link, linear), N1 (no link, kappa 1), N2 (a real link, gamma
  .3, linear), N3 (both). Readout: the share of draws linking NfL and the image, spline and allspline. **The
  flexible test works** if N1 gives spline at least .3 and allspline at most .1, and N2's allspline is at most .15
  below its spline. If it fails, stop: no cluster job.
- **Part B, ADNI, one CPU-only Run:ai job** (`burden-s121`, the four groups in turn: charts, refs, c64, c256; stage
  117b's and 118's states, unchanged): PC and FCI with the spline and allspline tests, full sample and 50 subsamples
  of 80% (the same subsamples). Background knowledge as in 117b/118 (no sink). The spline runs must reproduce 117b's
  and 118's counts and edges exactly.
- **Rules:**
  - **F1, image–NfL** (PC, all subjects, trained code, share of subsamples pooled over labels and views): per group,
    survives if the allspline share is at least 2/3 of the spline share, artefact if at most 1/3, otherwise partly.
    Verdict: survives or artefact if 3 of 4 groups say so, otherwise mixed.
  - **F2, image–MMSE at 64 units** (PC, all subjects, trained code, full-sample graphs; spline 5 of 6): survives at
    4 or more, artefact at 1 or fewer, otherwise mixed.
  - Reading: survives means the kernel test misses links that flexible adjustment keeps (the linear test is right
    there); artefact means the linear-only links came from linear adjustment (the kernel test is right).
- **Described:** every node's image share in both modes; the consensus with the allspline test in place of the
  linear one (kernel graphs as before), and which edges change tier.
- **Expectation (written before any run; confidence low):** part A works. F1 mixed or partly, leaning artefact: GFAP
  and MMSE, both non-linear in age and with MMSE's ceiling, sit on NfL's paths to the image. F2 survives: MMSE is the
  image's strongest relation after age and sex.
- **Part A read 4 Dec about 10:13** (`causal/stage121/s121_synthetic.json`; tests `test_spline_graph.py`, 5 pass).
  **The flexible test works.** Share of 20 draws linking NfL and the image, spline → allspline: N0 .00 → .00; N1 (no
  link, GFAP bends both) **.70 → .00**; N2 (real link) .95 → .95; N3 1.00 → .95. At the single-test level (NfL and
  the image given age, sex and GFAP, 30 draws): the spline test rejects at least half of N1's draws, allspline at
  most .1, and keeps N2's link in at least .8. Part B submitted about 10:15 as `burden-s121` (the user's "ok"). (The scripts' docstrings say "about 10:45";
  that was a slip: the rules were written about 10:10, after the code was written and before any of it ran.)
- **Part B read 4 Dec about 10:25** (`causal/stage121/{charts,refs,c64,c256}/s121.{json,txt}`, `rules.json`,
  `rules.txt`; the job ran 10:16–10:19). **F1 survives** in all four groups: image–NfL share, spline → allspline,
  charts .27 → .28, refs .17 → .15, c64 .50 → .50, c256 .22 → .22 (twins 0 throughout). **F2 survives:** the 64-unit
  code's image–MMSE edge in 5 → 5 of 6 full-sample graphs.
  - Replica: every PC graph and every full-sample FCI graph reproduces 117b and 118 exactly; in 7 FCI graph sets
    (charts 3, c64 4) one or two of the 50 subsamples differ, all at GFAP–MMSE (`<->` against absent). So causal-learn's
    FCI varies slightly from run to run (as in stage 119's two kernel graphs); PC does not. F1 and F2 read PC.
  - Described: image–MMSE shares fall somewhat with flexible adjustment (code .89 → .77, .73 → .57, .48 → .38,
    .94 → .81; twins .48 → .28, .41 → .23, .84 → .80, .83 → .75) but the code's full-sample edges do not (4, 4, 5, 6
    unchanged). GFAP–MMSE (one test, all subjects) unchanged; in held-out subjects it drops out. p-tau217–image 0 in
    both modes.
  - Consensus with the allspline test: APOE4–p-tau217 falls from solid to one test (kernel only) in most panels: some
    node the test conditions on, entered flexibly, explains it away (a candidate, not tested: Aβ42/40, with which
    p-tau217 rises steeply); the twins' MMSE–image falls from majority to one test in charts and refs.
  - **Against the expectation:** part A right; F1 wrong (expected mixed or artefact); F2 right.
  - **What it means:** the linear test's image–NfL and 64-unit image–MMSE links are not artefacts of linear
    adjustment of the other nodes; where the tests disagree on them, the kernel test is the one that misses them,
    most likely from power lost in the graph search's larger conditioning sets (check S14's synthetic setting did not
    show this). Flexible adjustment is still additive, and the kernel test keeps APOE4–p-tau217 where it does not, so
    neither test is right everywhere. The consensus rule (claim what both tests find) stands.

