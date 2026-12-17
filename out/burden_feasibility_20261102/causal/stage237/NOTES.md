# Stage 237: rules and readings

### Stage 237: does tau PET's link to cognition hold across subsamples once its two measures are one node? (no training; one CPU job; claimed 16 Dec 13:01; rules written 16 Dec 13:26, after a noise check on simulated data and before any subsample result; the user said "Yes, set it up" to a stage testing stage 232's merged graph across 80% subsamples on the cluster)

- **Why.** In stage 232, no biomarker links to the composite cognition node in any seed's full-sample graph, and in
  only .23 / .33 / .38 of 80% subsamples. A post-hoc check, exact from stage 232's returned correlation matrices,
  merged the two tau PET measures (r .874) into one node. PC then links it to the composite in every seed's
  full-sample graph and, with the ten scores kept, to ADAS-13. One full-sample graph per seed says nothing about how
  stable that link is.
- **Already known when these rules were written** (stage 232's matrices, full sample):
  - merged node – composite: partial r .587 given tier 0; .365–.388 given the other biomarkers and the 32 boxes;
  - merged node – ADAS-13 with the ten scores kept: r .268 given tier 0 and the other nine scores; .241–.257 given
    every other node;
  - PC needs |r| of about .18 on 242 subjects with 39–48 conditioning nodes (α .01).
- **Data and graph.** Stage 232's: per seed (42, 1, 2), A1's 32 box nodes, age, sex, APOE4, the six biomarkers and
  the ten scores on 303 complete cases; PC as A1 (Fisher z, α .01, stable, the same tiers).
  - **The merged node:** the sum of the two z-scored tau PET measures, standardized (their first principal
    component), fitted on the 303. It sits in tier 1 at meta-temporal tau PET's place.
  - **The composite:** stage 232's, the first principal component of the ten scores, fitted on the 303, in tier 2.
  - **Subsamples:** stage 232's own 100 random 80% subsamples per seed (242 of 303), so each merged graph pairs
    with its unmerged one on the same subjects.
- **Gate G1.** The job stops unless all of these match:
  - A1's 32 boxes, clinical variables and 303 subjects, and A1's graphs edge for edge, in every seed;
  - each seed's correlation matrix of the 51 nodes, equal to stage 232's returned one within 1e-9. That fixes the
    full-sample graphs to the ones stage 232's post hoc found.
- **Gate G2.** The unmerged composite graph (stage 232's R232b graph) on the same subsamples must give stage 232's
  shares exactly, overall and per biomarker, in every seed. That proves the subsamples and the data are stage 232's.
- **R237b (the merged node and the composite; 41 nodes).** f_b is the share of subsamples in which the merged node
  is adjacent to the composite.
  - At least .70 in two or more seeds: **"robust"**.
  - Below .50 in two or more seeds: **"fragile"**.
  - Otherwise: **"moderate"**.
- **R237a (the merged node and the ten scores; 50 nodes).** f_a is the share of subsamples in which the merged node
  is adjacent to at least one score. The same lines.
- **Described:**
  - which scores the merged node links to in R237a's graph, and how often (ADAS-13 expected);
  - any other biomarker adjacent to the composite or to a score;
  - the boxes adjacent to the composite (box 224 in stage 232);
  - the full-sample graphs;
  - the paired counts: subsamples where the merged graph links and the unmerged one does not, and the reverse;
  - the arrows: every one between tier 1 and tier 2 comes from the tiers, so none is read as direction.
- **Noise check first** (16 Dec 13:06–13:24; simulated data only; `noise237.py` with score237's own merge and graph
  code, `noise237.json`, `noise237.log`). Stage 232's stand-in worlds at 303 subjects (ADNI's biomarker correlations,
  32 boxes on A1's skeleton, ten scores from one shared factor), its calibrated tau weights, 30 subsamples per
  replicate, the same draws for all three graphs:

  | world | R237b: merged node – composite | unmerged composite, any biomarker | R237a: merged node – a score |
  |---|---|---|---|
  | F: the shared factor caused by tau PET | 1.00 / 1.00 | 1.00 / 1.00 | .90 / .87 |
  | F2: F weaker (ADAS-13 R² .15) | 1.00 / 1.00 | .73 / .53 | .23 / .13 |
  | FR: F with more redundant scores | 1.00 / 1.00 | 1.00 / 1.00 | .57 / .30 |
  | D: tau PET in ADAS-13's and MoCA's own parts | .40 / .00 | .03 / .00 | 1.00 / .97 |
  | N: no link | .00 / .00 | .00 / .00 | .00 / .00 |

  - **R237b** reads "robust" wherever the link runs through what the scores share, and never in N (0 of 60
    subsamples and both full samples). Merging also recovers the weaker link the unmerged graph half misses (F2).
  - **R237a** depends on whether one score carries tau PET beyond the other nine: high in F and D, lower with more
    redundant scores (FR) or a weaker link (F2). So it reads whether a single score keeps its own link, not whether a
    link exists. Which score takes it varies between replicates of the same world (F: ADAS-13 with MoCA, then with
    CDR-SB), so "which score" is described only.
  - No other biomarker gains a link to the composite or a score in more than .03 of subsamples.
  - **Limit:** in F, F2 and FR the shared factor is caused by exactly the merged node (the sum of the two measures),
    which favours merging. The check shows how PC behaves when merging is right, not that it is right for ADNI.
- **Expectation, before any subsample result:**
  - **R237b: "robust".** The margin is wide: r .37–.39 against about .18. An 80% subsample's partial r moves around
    the full sample's by about .03 (four fifths of its subjects are the same: the spread is about
    (1 − r²) · sqrt(1/242 − 1/303)).
  - **R237a: "robust", less surely.** r .24–.26 against about .18, and PC tests many sets. ADNI's scores are as
    redundant as world F's (first component .64 against .63–.65), and ADAS-13 keeps its link beyond the other nine
    (stage 232's R232a), as in F and D.
- **What follows:**
  - **Both robust:** stage 229's and 232's biomarker–cognition reading becomes "tau PET links to cognition once its
    two measures are one node": to the composite, and to ADAS-13 among the ten scores. Graphs of biomarkers and
    cognition then merge near-copies. The direction comes from the tiers, not the data.
  - **R237b robust, R237a not:** the link holds with the scores combined; among the ten scores it moves between
    scores across subsamples (described per score).
  - **R237b moderate or fragile:** the full-sample link is not stable, and stage 232's post hoc is reported as one
    draw.
- **Run.** One CPU-only Run:ai job (`burden-s237`, 32 CPUs), submitted only with the user's OK.
  - It reuses the cluster's score232.py (with score225.py, score225_a1.py and score226.py), stage 225 A1's result and
    stage 232's result; each is checked against the PC's copy first.
  - Only `score.json`, `rules.txt` and the log come back, each checked for a subject ID. score.json holds rates,
    counts, node names, box numbers, the full-sample edges among the biomarkers and targets, and per-subsample yes/no
    outcomes of PC; nothing per subject.
  - **Expected time:** about 10 minutes. G1 takes about 90 s; then 3 graphs × 101 runs × 3 seeds = 909 PC runs.
    Stage 232 ran 3,636 runs in about 8 minutes.

### Built and checked (16 Dec 14:00; not submitted)

- `score237.py` 6931eed88fc2, `job_s237.sh` 294dc14bc189, `test_score237.py` a936c3f5ac57.
- `test_score237.log`: TEST SCORE237 PASSES.
  - Unit tests: merge, variants, read_graph, verdict.
  - End to end on stage 225's stand-in (n 112, quick, merging csf_ptau and csf_tau): G1 and G2 equal; R237b and
    R237a "fragile" with shares 0 / 0 / 0. That is the written rule (below .50 in two seeds, so 0 included), not a
    bug.
  - Failure checks: a correlation moved by 1e-6 stops the job (G1); a changed composite share stops it (G2); another
    number of subsamples stops it; a pair outside the clinical variables stops it.
- `DRY=1 submit_s237.sh`: every cluster check passes: inputs present; A1's and stage 232's results and scorers equal
  the PC's; no burden-s237 job and no result yet. Waiting for the user's OK to submit.

### Submitted (16 Dec 14:00:57, with the user's OK: "Yes, submit")

- burden-s237 on Run:ai (32 CPUs), created 14:01:24 and running at 14:01:36 on dgxa100-d. The job's module check
  passes: stage156, 179, 221, 225 (and A1), 226, 232, 237 and causal-learn as expected.
- Copied: `stage237/score237.py` 6931eed88fc2 and `stage237/job_s237.sh` 294dc14bc189. Log:
  `logs/stage237.log`. `wait_s237.sh` copies the aggregate results to `causal/stage237/run/`.

### Stage 237 read (16 Dec 14:07)

- Ran 14:01:36–14:05:31; copied back 14:06. No subject ID in any returned file. The long lists in `score.json` are
  one yes/no per subsample, as in stage 232.
- **G1 passes.** A1's boxes, 303 subjects and graphs are equal; each seed's correlation matrix equals stage 232's
  exactly (difference 0.0).
- **G2 passes.** The unmerged composite graph gives stage 232's shares exactly: any biomarker .23 / .33 / .38.
- **R237b: "robust"** (1.00 / 1.00 / 1.00). The merged tau PET node is adjacent to the composite in every subsample of
  every seed. No other biomarker is adjacent to the composite in any subsample.
- **R237a: "robust"** (.74 / .86 / .79). The merged node is adjacent to a score in three of the four subsamples or
  more, in all three seeds.
- **Described:**
  - Scores: ADAS-13 .71 / .82 / .78; MoCA .03 / .06 / .04; LM delayed .01 (seed 42); no other score.
  - Other biomarkers in R237a's graph: GFAP .01 (seed 1); none otherwise.
  - Boxes adjacent to the composite: box 224 .84 / .99 / .58; box 028 .20 / .01 / .28. Stage 232 had .83 / .97 / .47
    for box 224, so its link to cognition is least stable in seed 2.
  - Full-sample graphs: as stage 232's post hoc found. R237b: merged node – composite, box 224 – composite. R237a:
    merged node – ADAS-13.
  - Paired against the unmerged graph on the same subsamples (seed 42 / 1 / 2): merged links only 77 / 67 / 62, both
    23 / 33 / 38, unmerged only 0 / 0 / 0. Merging never lost a link the unmerged graph had.
  - The arrows into cognition come from the tiers, not the data.
- **Expectation** (R237b robust; R237a robust, less surely): both right. R237a's .74–.86 lies between the noise worlds
  FR (.30–.57) and F (.87–.90). So ADAS-13 keeps its own link beyond the other nine in most subsamples, but not all.
- **Reading, by the rule set before any result.** Stage 229's and 232's biomarker–cognition reading becomes "tau PET
  links to cognition once its two measures are one node": to the composite in every subsample, and to ADAS-13 among
  the ten scores in .71–.82. Graphs of biomarkers and cognition should merge near-copies.
- **Limits:**
  - Subsamples share four fifths of their subjects, so this is stability within ADNI's 303 subjects, not
    replication on new subjects.
  - The noise worlds favoured merging: their shared factor was caused by exactly the merged node.
  - The direction is not tested. The post hoc on the user's sink question (stage 232's notes, 13:27–13:54) shows the
    same correlations fit a shared cause such as disease stage. The edge says tau PET and cognition are not
    separated by anything in the graph; it does not say which way it runs.

#### Post hoc: cognition as a sink in PC, and whether both tau markers are needed (16 Dec 14:24; the user: "decide on whether tau pet and pta217 are both needed in the graph and stop conditioning on the sink nodes (cognition) in the graph")

- **The user's fork.** nataliaglazman/causal-learn, branch natalia-version, commit 93aec63 (30 Sep 2026), "remove
  conditioning on sink variables". Its diff has no such change. The added `testwisefci` is line for line `fci`;
  nothing outside LiNGAM mentions sinks. The commit also has KCI/RCIT changes for binary variables, a stray shell
  script (`nglazman@aicheadnode`) and a .DS_Store. Its new debug line in `KCI_CInd.kernel_matrix` calls
  `np.linalg.cond(Kz)` on the default path (Gaussian kernel for Z, no GP), where `Kz` is never assigned, so every
  conditional KCI test there would raise NameError. The siemens notebooks import causal-learn from a Mac path, so
  the change may exist there uncommitted. It targets FCI; our stages use PC.
- **The sink rule in our PC** (`sink_pc.py` 0d9d6c368d61): causal-learn 0.1.4.8's pc_alg as our stages call it,
  with one line changed in the stable skeleton search: a sink never enters a conditioning set.
  `posthoc237_sink_checks.py` (803e7b1cbaed; run from the scratchpad, the same code but for its docstring and output
  path; `run/posthoc237_sink_checks.txt`), exact on stage 232's matrices, merged tau PET with the composite, all
  three seeds:
  - with no sinks it equals stock PC: the same graph and the same separating sets;
  - with cognition as a sink, every edge and mark among the other nodes equals stock PC run without cognition, and
    no separating set holds cognition;
  - cognition's neighbours are the same as stock PC's (box 224, tau PET).
- **What the rule changes here: no edge.** `posthoc237_sink_vs_stock.py` (c098bf5a90ed): 52 / 52 / 49 edges, the
  same edges with and without the rule. It changes only the separating sets: the biomarker–box pairs that cognition
  separated are also separated by other biomarkers (pTau217, NfL).
- **Both tau markers.** Merged tau PET – pTau217 r .759 (.719 given tier 0). That is close, but not near-copies like
  the two tau PET measures (.874). Each keeps its own links given the other (partial r given tier 0, then also
  given the other marker):
  - pTau217: NfL +.54 → +.44, GFAP +.49 → +.39, Aβ42/40 −.31 → −.17, cognition +.47 → +.09;
  - tau PET: cognition +.59 → +.40, Aβ42/40 −.28 → −.08, NfL +.36 → −.06, GFAP +.33 → −.04.
- **The graphs under the sink rule** (`run/posthoc237_sink_options.json`; edges among tier 0, the biomarkers,
  cognition and the boxes touching them):
  - Both markers: the same in all three seeds, and the same as `causal/stage232/run/merged_graph.png`. age → NfL,
    APOE4 → Aβ42/40, NfL → GFAP, NfL → pTau217, tau PET → pTau217, pTau217 → Aβ42/40, pTau217 → GFAP,
    tau PET → cognition, box 224 → cognition.
  - Tau PET only: new edges Aβ42/40 → tau PET, GFAP → Aβ42/40, APOE4 → tau PET, all standing in for pTau217.
    Box 224 → tau PET in seed 1 only.
  - pTau217 only: pTau217 → cognition (tau PET's link, since pTau217 – cognition given tau PET is .09), APOE4 →
    pTau217. Box 224 → pTau217 in seed 1 only.
  - All three tau measures as one node: the node takes both markers' links (APOE4, GFAP, NfL, Aβ42/40, cognition).
    Box 224 → it in seed 1 only.
- **Reading (post hoc).** Keep both markers. They carry different parts: pTau217 the blood markers, tau PET
  cognition. Dropping or merging one adds edges that only stand in for it, and the both-marker graph is the only
  one the same in all three seeds. The cost: box 224's weak tau link is split between the two and appears in no
  seed. That is a power limit, and not a reason to pick the option by whether the box edge appears.

#### Post hoc: what can be done about tau PET and pTau217 screening each other (16 Dec 15:01; the user: "is there anything we can do about the ptau/tau pet problem")

- **One latent tau does not fit.** A one-factor model on the three tau measures, given tier 0, has loadings
  meta-temporal PET .945, entorhinal PET .908, pTau217 .748. Pure indicators imply the same latent correlation with
  any node from each indicator:
  - for the cognitive scores they do (ADAS-13 +.63 / +.62 / +.64; MMSE −.47 / −.47 / −.49; MoCA −.56 / −.55 / −.54);
  - for the blood markers they do not: pTau217 implies about twice the PET values (NfL +.73 against +.36 / +.38; GFAP
    +.66 against +.31 / +.38; Aβ42/40 −.42 against −.25 / −.33; one r's SE about .06).

  So pTau217 is a tau readout plus a component shared with the other plasma markers. Merging it into one tau node
  hands that component to tau. With all three as one node, box 224 – tau given tier 0, NfL, GFAP and Aβ42/40 is
  −.15 / −.20 / −.17; PC keeps the edge in seed 1 only, with NfL and other boxes separating it.
- **Not useful:**
  - Test-wise deletion: the screening test needs both markers, which only A1's 303 subjects have (plasma 42% and tau
    PET 50% of 1,019).
  - More subjects: the leftovers with both markers (|r| .07–.13) need about 690–2,400 subjects for 80% power at
    α .01.
- **Plasma markers as readouts** (`tiered_pc.py` fc1ac693ad4a, `posthoc237_readout_tiers.py` afd27b139e56,
  `run/posthoc237_readout_tiers.txt`). Plasma levels are released by brain processes and do not cause brain
  structure, so they should not be conditioned on when testing a pair of brain nodes. Tiers: 0 demographics; 1 brain
  (32 boxes, tau PET); 2 plasma (pTau217, Aβ42/40, NfL, GFAP); 3 cognition. Conditioning sets are limited to tiers no
  later than the pair's later tier (the tPC rule). Check: with the current tiers, tiered PC equals the sink rule in
  every seed.
  - Box 224 – tau PET: an edge in seeds 1 and 2. In seed 42, two other boxes (028, 085) separate it.
  - APOE4 → tau PET appears in all three seeds: plasma Aβ42/40 and pTau217 can no longer screen it. Also age → box
    224 (seed 42) and age → box 070 (seed 2).
  - Every other edge among the biomarkers, tau PET and cognition is unchanged.
- **Reading (post hoc).** The two markers screened each other because a blood readout of tau (pTau217) was allowed
  to explain a brain–brain link. Under the readout rule it is not, and the box 224 – tau PET edge comes back in two
  of three seeds.
  - Limit: an unmeasured brain state with only a plasma readout (brain amyloid) can no longer be adjusted for in
    brain pairs. Amyloid PET as a brain node would close that.
  - The rule was chosen after seeing the problem, so it needs a stage with rules written first and a noise check.

#### Post hoc: FCI (16 Dec 15:28; the user: "what about fci")

- **Plain FCI** (causal-learn 0.1.4.8, Fisher z, α .01, current tiers; `posthoc237_fci_plain.py` 32e840b6973a,
  `run/posthoc237_fci_plain.txt`):
  - The same adjacencies as PC with the sink rule in every seed (52 / 52 / 49): nothing added, nothing dropped by
    Possible-D-Sep. No box 224 – tau PET or – pTau217 edge.
  - Among the edges of the biomarkers, tau PET and cognition, one mark changes: tau PET → pTau217 becomes
    tau PET o→ pTau217. pTau217 does not cause tau PET, and they may
    share a hidden cause (the tau burden).
  - FCI's adjacency phase is PC's, and its extra step only removes edges. So it cannot bring back a link the tests
    remove at n 303. With a hidden tau burden behind both markers, the true graph over the measured nodes
    does have an edge between box 224 and tau PET: no measured set blocks a path through a hidden node (box 224 ↔
    tau PET if tangles drive the atrophy). Missing it is a power limit that FCI shares.
- **FCI with the readout tiers** (`tiered_fci.py` 3427be3acf74: the tPC rule in fas and in Possible-D-Sep through a
  test wrapper that answers "dependent" for a set breaking the rule, the same as not running it; orientation uses the
  plain test; `posthoc237_fci_tiered.py` b918410913a3, `run/posthoc237_fci_tiered.txt`):
  - Check: FCI's adjacency phase equals tiered PC's skeleton in every seed (54 / 54 / 52).
  - Possible-D-Sep removes nothing. Box 224 – tau PET is kept in seeds 1 and 2, as with PC. The marks on the shown
    nodes equal PC's.
- **Caveat on marks:** causal-learn's `fci_orient_bk` turns every tier constraint into a full arrow with a tail
  (`add_directed_edge`). That claims the earlier node causes the later one, where a tier only rules out the reverse;
  the honest mark is o→. So FCI's cross-tier arrows here (e.g. tau PET → cognition) are no more informative than
  PC's. With o→ they would read "tau PET causes cognition or both share a hidden cause", as stage 232's sink post hoc
  found.
- **Reading (post hoc).** The fix is the conditioning rule, not the algorithm: FCI and PC agree once the tiers are
  the same. FCI adds honest marks where hidden causes are plausible, if its tier orientation is made o→.
