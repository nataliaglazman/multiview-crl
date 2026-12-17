# Stage 232: rules and readings

### Stage 232: does PC miss the biomarker–cognition link because the ten scores screen each other? (no training; one CPU job; claimed 16 Dec 11:49; rules written 16 Dec 12:13, after a noise check on simulated data and before any ADNI result; the user asked "can we test for this" about stage 229's post-hoc explanation, and to "triple check that everything in this analysis makes sense")

- **Why.** In stage 229 (part B), stage 225 A1's graph (303 subjects) has no biomarker–score edge. Any such edge
  appears in only .19–.31 of 80% subsamples. Yet given tier 0, meta-temporal tau PET's R² with ADAS-13 is .35,
  entorhinal tau PET's .32 and pTau217's .23, while a lone planted biomarker link is found in 95% of runs at R² .13.
  - **The explanation tested** (stage 229's reading, post hoc): the ten scores largely measure one shared factor,
    cognition. Given the other scores, little of a biomarker's link to any one score remains, so PC removes every
    biomarker–score edge by conditioning on other scores. A planted outcome has no correlated neighbours, so stage 229
    could not show this.
  - **The alternative:** the biomarkers link to specific scores, and near-copies on both sides hide the links (the two
    tau PET measures, r .874; scores that carry the same link). Stage 229's audit found such near-copies behind several
    of its readings.
- **Data and graph.** A1's graph as stage 229 rebuilt it: per seed (42, 1, 2), 32 box nodes, age, sex, APOE4, the six
  biomarkers and the ten scores, on 303 complete cases. PC as A1: Fisher z, α .01, stable, the same tiers.
- **Gate G1.** The job stops unless all of these match:
  - A1's 32 boxes, clinical variables and 303 subjects;
  - A1's graphs, rebuilt edge for edge in every seed;
  - the 60 biomarker–score R² given tier 0, equal to stage 229's within 1e-9.
- **Strong pairs.** The biomarker–score pairs whose R² given tier 0 is at least .13: stage 229's planted biomarker
  links were found in 95% of runs at that R². On stage 229's numbers there are 24: meta-temporal tau PET with nine
  scores, entorhinal tau PET with eight and pTau217 with seven. Aβ42/40, NfL and GFAP have none. The nearest below the
  line are .127 and .122.
- **R232a (the mechanism, full sample).** Each strong pair is tested with PC's own test (Fisher z, α .01) given tier 0
  and the other nine scores. That set holds no box, so the test is the same in every seed.
  - At least .80 of the strong pairs independent: **"the other scores screen the links"**.
  - At most .20: **"the other scores do not screen them"**.
  - Otherwise: **"partly"**. With no strong pair: not ruled.
- **R232b (the consequence, 80% subsamples).** The ten scores are replaced by one node in tier 2, their first
  principal component (the scores z-scored, fitted on the 303 subjects). Nothing else changes. Per seed, PC runs on the
  full sample and on 100 random 80% subsamples (242 of 303). Every graph in this stage uses the same draws. f is the share
  of subsamples in which at least one biomarker is adjacent to the composite.
  - f at least .70 in two or more seeds: **"the link appears"**.
  - f below .50 in two or more seeds: **"it does not appear"**.
  - Otherwise: **"moderate"**.
- **Reading the two rules together.**
  - "Screen" and "appears": the explanation holds. Stage 229's missing edge comes from ten near-copies of one factor,
    not from a missing link.
  - "Do not screen" and "does not appear": the links go to specific scores (the alternative).
  - Any other pair of readings: mixed, read as they come.
- **Described:**
  - **The other conditioning sets.** For each strong pair, the same test given tier 0 alone, given tier 0 and the other
    tier-1 nodes (the other biomarkers and the 32 boxes, per seed), and given every other node.
  - **PC's stored separating sets** for every unlinked biomarker–score pair, and whether they hold another score,
    another biomarker or a box. (Stable PC stores, per endpoint, the union of every set that separated the pair at the
    depth it was removed; see stage 229's audit.)
  - **The scores' structure:** the first component's share of their variance, each score's R² on the other nine given
    tier 0, and the composite's R² with each biomarker given tier 0.
  - **The composite graphs:** the full-sample graphs, and per biomarker and per box the share of subsamples adjacent to
    the composite (box 224 included).
  - **Each score alone** (the other nine removed), on the same subsamples: the share with a biomarker adjacent to it.
    The noise check finds the link this way whether or not the scores share it, so it is not ruled.
  - **The ten-score graph** on the same subsamples (stage 229's part B, on new draws).
  - **Each seed's correlation matrix** of the graph's 51 nodes. It is an aggregate. PC with Fisher z depends on the data
    only through it and n, so the full-sample graphs can later be checked exactly on the PC, as stage 229's audit did
    for the biomarkers.
- **Noise check first** (16 Dec 11:57–12:00, after a smoke run with 2 subsamples; simulated data only;
  `noise232.py`, `noise232.json`, `noise232.log`).
  - **The stand-ins** are at A1's size, 303 subjects:
    - tier 0 as in stage 229's stand-in;
    - the six biomarkers drawn given APOE4 and age from the correlation matrix stage 229 measured, so their structure is
      ADNI's;
    - 32 boxes on A1's skeleton, each .75–.90 explained by its parents;
    - ten scores from one factor G. Loadings on G are .80–.90 for MMSE, ADAS-13, CDR-SB, FAQ and MoCA, and .60–.70 for
      the rest, which also load on a memory or an executive group factor. Age gives G 5% of its variance.
  - **Tau PET's strength** is set so that meta-temporal tau PET's R² with ADAS-13 given tier 0 is .35, ADNI's value.
    Two replicates per world, 30 subsamples each:

    | world | strong pairs | R232a share (reading) | ten-score graph | composite (R232b) | ADAS-13 alone |
    |---|---|---|---|---|---|
    | F: the explanation | 27 / 23 | .89 / .96 (screen) | .80 / .50 | 1.00 / 1.00 | 1.00 / 1.00 |
    | FR: F with more redundant scores | 28 / 28 | .93 / .93 (screen) | .10 / .07 | 1.00 / 1.00 | 1.00 / 1.00 |
    | F2: F at R² .15 | 7 / 4 | 1.00 / .75 (screen / partly) | .13 / .27 | .57 / .47 | .63 / .60 |
    | D: tau PET in ADAS-13's and MoCA's own parts | 6 / 6 | 0 / 0 (do not screen) | .67 / .10 | .07 / .00 | .97 / 1.00 |
    | N: no link | 0 / 0 (not ruled) | – | .00 / .00 | .00 / .00 | .00 / .00 |

  - **Both rules separate the explanation (F, FR) from direct links (D).** The composite never gains a false edge (N: 0
    of 60 subsamples and both full samples).
  - **An empty ten-score graph does not tell the worlds apart.** ADNI's .19–.31 falls between F and FR, near F2, and
    near one D replicate (.10). In D, the two tau PET measures and the two scores that carry tau hide each other.
  - **"Each score alone" finds the link in F and in D,** so it is described, not ruled.
  - **At R² .15 (F2) the composite is found in about half the subsamples.**
  - **How redundant the stand-in's scores are:** the first component takes .57–.66 of their variance (FR .74), and
    ADAS-13's R² on the other nine given tier 0 is .72–.80 (FR .87–.89). The job measures ADNI's.
  - **Changed because of the check, before the rules:** world FR was added after the smoke run, in which F's
    ten-score graph found tau PET–score edges where ADNI's has none.
- **Expectation, before any ADNI result:**
  - **R232a: "the other scores screen the links".** ADNI's strong pairs span all ten scores, graded as loadings on one
    factor would give. For meta-temporal tau PET: ADAS-13 .35, MoCA .28, CDR-SB .22, MMSE .20, FAQ .20, down to Trails
    B .14. Direct links would be confined to a few scores.
  - **R232b: "the link appears",** through one of the two tau PET measures, as in the stand-in.
  - ADNI's scores at least as redundant as world F's (first component .60 or more).
- **What follows:**
  - **"Screen" and "appears":** stage 229's "no biomarker–cognition edge" is withdrawn as a finding about the
    biomarkers. Graphs of biomarkers and cognition give cognition one node; this job's composite graphs show A1's graph
    drawn that way.
  - **"Do not screen" and "does not appear":** the biomarkers link to specific scores. Stage 229's reading stands, with
    near-copies named as the reason PC misses the links.
  - **Mixed:** read as they come.
- **Run.** One CPU-only Run:ai job (`burden-s232`, 32 CPUs), submitted only with the user's OK.
  - It reuses the cluster's score225.py, score225_a1.py and score226.py, and the results of stage 225 A1 and stage
    229. Each is checked against the PC's copy first.
  - Only `score.json`, `rules.txt` and the log come back, each checked for a subject ID. score.json holds rates,
    counts, node names, box numbers, p-values, correlations and separating sets; nothing per subject.
  - **Expected time:** about 15 minutes. That is 12 graphs × 101 runs × 3 seeds = 3,636 PC runs on 42–51 nodes; stage
    229 ran about 3,500 in 15 minutes.

#### Stage 232 built and stand-in tested (16 Dec 12:17, this session; waits for the user's OK to submit)

- **Files:** score232.py 430e7be60190; test_score232.py a3d0acc672c9; job_s232.sh 9101b745a16f; submit_s232.sh
  10e9999c11f1; wait_s232.sh 05f04ba1c8d6; noise232.py c016835c6ae8.
- **`test_score232.log` passes:**
  - run_pc_t equals score226's run_pc, and puts the composite in tier 2;
  - fisher_test equals causal-learn's own Fisher z test (the one PC runs) to 1e-10;
  - composite is the scores' first principal component, signed by ADAS-13;
  - on known worlds, ten redundant copies of one factor are screened by the other scores and a direct link is not,
    and PC's stored sets say which;
  - each rule is checked on either side of its lines;
  - end to end on stage 225's stand-in world (built on stages 213's and 221's), after score225_a1 (40%) ran on it:
    G1 passes, the report is complete and no ID-like string appears; stage 229's R² matched passes, one moved by 1e-6
    stops the job, and an A1 graph with an edge removed stops it.
- **Fixed while building, before the first test run:** the call that runs each graph passed its target nodes twice.
- **After the test (12:24), docstring only:** it named score229 as imported; score232 copies score229's draw, node
  rebuild and run_pc_cg instead. The two versions' parse trees, docstrings stripped, are identical, so the test
  stands for 430e7be60190 (the tested version was cd6f333aa053).
- **Dry run passes** (12:16): on the cluster, A1's score_cov40.json and stage 229's score.json equal the PC's copies,
  and so do score225.py, score225_a1.py and score226.py; Run:ai lists no burden-s232 job.
- **Expected time:** about 15 minutes on 32 CPUs.
- **Submitted** 16 Dec 12:24 with the user's OK ("Yes, submit"): `burden-s232` (CPU); score232.py 430e7be60190 and
  job_s232.sh 9101b745a16f copied with checksums checked; `wait_s232.sh` (PID in `causal/stage232/run/wait.pid`)
  copies back score.json, rules.txt and the log.
- **Exact check written while the job ran, before any result** (`audit232_exact.py` 4efa63a7f2fc). From each seed's returned
  correlation matrix alone, it rebuilds A1's graph, the full-sample composite and single-score graphs, and R232a's
  p-values with causal-learn's own fisherz. On the stand-in output it reproduces everything. It flags a p-value moved
  by 1e-6, an A1 edge removed, a composite result changed and a correlation moved by .3.

#### Stage 232 read (16 Dec 12:53, desktop session b2b16421)

- **Ran** 12:24:57–12:35:11 (`burden-s232`; G1 in 91 s, then 1,212 graphs per seed, 598 s in all); copied back 12:39.
  No subject ID in the returned files.
- **G1 passes:** A1's boxes, 303 subjects and graphs exact in every seed; the 60 R² equal stage 229's.
- **The exact check passes** (`audit232_exact.py` on the returned matrices; `run/audit232_exact.txt`). A1's graphs,
  every full-sample composite and single-score graph, and R232a's 24 p-values per seed (within 2.2e-14) are rebuilt
  from the correlation matrices alone.
- **R232a: "the other scores screen the links"** (share .875: 21 of 24 strong pairs independent given tier 0 and the
  other nine scores; the test holds no box, so it is the same in every seed).
  - The three that stay dependent are all with ADAS-13: meta-temporal tau PET (p < .0001), entorhinal tau PET
    (p .0001) and pTau217 (p .0051).
  - Described: PC's stored sets for all 24 unlinked strong pairs hold another score (13 another biomarker, 2 a box).
    Given tier 0 and the other tier-1 nodes, .83 of the pairs are independent; given everything else, all 24.
- **R232b: "it does not appear"** (f .23 / .33 / .38).
  - No biomarker is adjacent to the composite in any seed's full-sample graph. Across subsamples: entorhinal tau PET
    .14 / .19 / .21, meta-temporal .09 / .14 / .17.
  - The composite's neighbour is box 224 (.83 / .97 / .47 of subsamples; box 028 .19 / .01 / .28).
  - The ten-score graph on the same subsamples: .21 / .25 / .32 (stage 229: .27 / .19 / .31 on other draws).
- **Expectation:** R232a right, R232b wrong. ADNI's scores are as redundant as world F's: first component .64; each
  score's R² on the other nine given tier 0 .38–.81 (ADAS-13 .78, CDR-SB .81, Trails B .38).
- **Reading (mixed; the rules say "read as they come"):** the scores do screen each other, but that is not why PC
  misses the biomarker–cognition link. With the ten scores replaced by one node, nothing is left to screen, and the
  link is still missed.
- **Post hoc, exact from the returned matrices (not a rule;** `posthoc232_composite.py` 3ed8dc2fb355,
  `run/posthoc232_composite.txt`**):**
  - The composite's link to the tau markers is large: partial r given tier 0 .57 (meta-temporal tau PET), .56
    (entorhinal), .48 (pTau217).
  - PC removes each edge by conditioning on the other tau markers:
    - entorhinal given pTau217 and meta-temporal: r .145, p .012;
    - meta-temporal given pTau217 and entorhinal: r .129, p .025;
    - pTau217 given the two tau PET measures, GFAP and NfL: r .016, p .79.
  - With two conditioning nodes at α .01, PC needs |r| of at least .148 at n 303 and .166 at n 242. The three markers
    share the link, and each one's own part falls just short of that line.
  - **Why the noise check missed this** (its worlds F and FR redrawn at n 60,000). There, the composite read tau PET better
    than any one score: R² given tier 0 .40 (F) and .36 (FR), against ADAS-13's .34 and .35. Entorhinal tau PET's own
    part given the other two markers was r .23 and .22, clear of the line. ADNI's composite reads tau PET slightly
    worse than ADAS-13 (.33 against .35), so the shared factor does not carry all of tau PET's link, and each marker's
    own part is smaller.
- **Described: each score alone.**
  - Memory scores link to entorhinal tau PET: delayed logical memory in .98 / .96 / 1.00 of subsamples, delayed RAVLT
    .80 / .79 / .85.
  - MoCA (.62 / .64 / .66) and Trails B (.52 / .52 / .44) link to meta-temporal tau PET.
  - ADAS-13, with the largest R², links in only .35 / .39 / .54.
  - PC keeps the most specific links (a score that reads one tau measure beyond the other), not the strongest. The
    noise check found single-score links in both F and D, so these are described, not ruled.
- **What follows:**
  - Stage 229's reading stands ("no biomarker–cognition edge" is not "no link"), now with the reason measured. Near-
    copies on both sides hide a link that is there (partial r .57 between the composite and tau PET given tier 0):
    the scores screen each other, and the three tau markers screen each other's link to a composite. PC at α .01 on
    303 subjects cannot place it.
  - The screening explanation is not enough on its own.
  - Not tested: a graph with the near-copies merged on both sides (one cognition node and one tau node).

#### Post hoc: the two tau PET measures merged (the user: "Yes, check it"; written 16 Dec 12:55, before computing it)

- **What.** From each seed's returned correlation matrix, the two tau PET measures (r .874) are replaced by one tier-1
  node, their first principal component. For two standardized measures that is their equal-weight sum, so its
  correlations follow from the matrix. Two graphs are rebuilt exactly, full sample only (subsamples would need the
  cluster):
  - **(b)** the composite cognition node in place of the ten scores (41 nodes);
  - **(a)** the ten scores kept (50 nodes).
- **Read on (b):** the merged node adjacent to the composite in the full-sample graph of at least two seeds →
  **"merging brings the link back"**: the tau PET near-copies were what hid it. Otherwise **"it does not"**, reported
  with PC's stored separating set and its p.
- **Described:** (a)'s biomarker–score edges; p-values of the merged node–composite pair for nested conditioning sets.
  A result decided near α .01 is reported with its p.
- **Not a rule of stage 232**, and not robustness: the ADNI result is already known, and one full-sample graph per
  seed says nothing about subsamples.
- **Checks before ADNI** (12:57): `merged()` equals the correlation matrix of a merged node and composite computed
  directly from rows (difference 3e-16). On simulated data at n 303, the merged node links to the composite in F and
  FR (4 of 4 replicates) and not in D or N (0 of 4).
- **Result** (12:58; `posthoc232_merged.py` 180e84a747ee, `run/posthoc232_merged.txt`): **"merging brings the link back"**,
  in 3 of 3 seeds, by wide margins.
  - (b) The composite's neighbours are box 224 and the merged tau PET node in every seed. The arrow into the composite
    comes from the tiers.
  - Merged node – composite: r .587 given tier 0; .401 given pTau217 as well; .411 given the other biomarkers; .365 /
    .383 / .388 given the other biomarkers and the 32 boxes (p ≤ 7e-10). PC needs |r| of at least .148 at n 303.
  - (a) With the ten scores kept, the merged node links to ADAS-13 in every seed. ADAS-13's link is the one R232a found
    surviving the other scores.
  - So the two tau PET measures (r .874) were what hid the link from the combined score. pTau217 does not hide the
    merged node's link (r .40 given it). The scores still screen the links to the other nine scores, but not ADAS-13's:
    with them kept, the merged node links to ADAS-13.
  - Full sample only. The margins are wide, but whether the link holds across 80% subsamples is not tested; that
    needs a cluster job.

#### Post hoc: the biomarkers and the box codes (16 Dec about 13:30, between the stage 237 rules at 13:26 and the next script at 13:35; the user: "so there is really no connection between the biomarkers and the codes?")

- Exact from the returned matrices (`posthoc232_boxes.py` 129a36124925, `run/posthoc232_boxes.txt`); merged tau PET; full sample.
- **There is a connection; it is spread out and small per box.** After age, sex and APOE4:
  - pTau217, NfL, GFAP and merged tau PET each pass p < .01 with 7–12 of the 32 boxes (0–7 after Bonferroni). The
    best single box (box 224 in most cases) explains .04–.09 of each.
  - All 32 boxes together explain .19–.24 of each (adjusted .09–.14; F p 2e-5 to 4e-3).
  - Aβ42/40: nothing (adjusted −.01 to .01).
  - For comparison, cognition: box 224 alone .14–.19; all 32 together .36 (adjusted .28).
- **Why the graph shows no biomarker–box edge.** Most of each link runs through cognition. Tau PET – box 224: r −.24
  given tier 0, −.02 once cognition is added (p .77). pTau217 – box 224: −.26 → −.10 (p .08). PC separates these pairs
  with cognition. The exception is NfL – box 028 (+.27 → +.18, p .002 given cognition), which PC separates with other
  boxes.
- **Reading (post hoc).** The tiers force box 224 → cognition ← tau PET. But the data say cognition separates box 224
  and tau PET, which is the pattern of a shared cause rather than of two separate causes of cognition. In a
  cross-sectional sample the plain candidate is disease stage: it drives tau PET, the box codes and cognition, and the
  ten scores measure it best. So the codes and the biomarkers are connected mainly through disease stage, which this
  graph has no node for.
- **Limits:** each box node is one direction (the most seed-stable shared one) of 32 of 256 boxes, so the full codes
  may hold more. A lone box link needs R² about .16 to be found in 80% of runs (stage 226); these are .04–.09.

#### Post hoc: cognition as a sink, and one tau marker at a time (16 Dec 13:40; the user: "if we assume that cognition is a sink node, do we need to condition on it?" and "but what if we only use pTau217 or tau PET and not the other one?")

- Exact, full sample (`posthoc232_boxes.py` 3660171c5bb8, last section; `posthoc232_one_tau.py` 414e0e989768; outputs in `run/`).
- **Sink.** If cognition causes nothing, conditioning on it can only add dependence. Strict tiered PC never conditions on
  a later tier. causal-learn's background knowledge only fixes edge directions, and our stored separating sets do
  contain cognition. So under the sink assumption, the biomarker–box part of the graph is PC on the earlier tiers
  alone.
  - Here it matters. Given tier 0: box 224 – tau PET r −.236, box 224 – cognition −.381, tau PET – cognition +.587.
    If cognition were a common effect, conditioning on it would add +.30 to the box–tau pair. That cancels the link
    (−.32 on the same scale) to −.017. So the separating set {cognition} is valid only if cognition is not a sink.
  - The data cannot settle it. A full triangle (sink) and a shared cause that cognition measures well (e.g. disease
    stage) fit three correlations equally well. PC picks the sparser graph.
  - Without cognition there is still no biomarker–box edge in any seed: the tau markers and NfL screen each other.
    Tau PET – box 224 given tier 0 + the other biomarkers: r −.08 / −.13 / −.10. pTau217 – box 224: −.05 / −.04 / −.04.
- **One tau marker, no cognition.**
  - pTau217 alone – box 224: r −.13 / −.16 / −.14 (p .023 / .006 / .018); an edge in seed 1 only.
  - Merged tau PET alone – box 224: −.14 / −.20 / −.17 (p .014 / .0004 / .004); an edge in seed 1 only.
  - With cognition in, neither has an edge in any seed (separated by cognition). With tau PET left out, pTau217 →
    cognition appears in all seeds.
- **Reading (post hoc).** Box 224's code is linked to tau (r −.24 given tier 0, p 3e-5). But at n 303, one link shared
  among two tau markers, NfL and cognition is too small for PC to place as a single edge. Under the sink assumption,
  with one tau marker, it sits at PC's line (1 of 3 seeds). A subsample test would mostly measure power (stage 226: a
  lone box link needs R² about .16 for 80% recovery; these are .02–.04), so no stage is proposed.
- Figures (16 Dec 13:54; `plot232_sink_one_tau.py` 69ab1efbfe77; PC adjacency cached in `run/sink_adjacency.json`):
  `run/sink_graphs.png` (box 224 – tau marker adjacency in 3 tau setups × cognition in/out),
  `run/sink_link_strength.png` (the partial r against PC's ±.15 line) and `run/sink_cancellation.png` (the
  collider arithmetic). Each has a CSV twin. Seeds 1 and 2 cancel less fully than seed 42 (−.29 + .25 → −.05;
  −.25 + .22 → −.04), still well inside the line. The full-sample merged graph is `run/merged_graph.png`
  (`plot232_merged_graph.py`).
