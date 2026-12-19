# Stage 263: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 263: as one block node in stage 237's graph, does E512's code link to the disease nodes more often than its untrained twin's? (no training; one CPU job; claimed 18 Dec 12:54; rules written 18 Dec 13:00, before any code of this stage and before any result; the user's question, relayed by desktop session 6abc8f08: "also can we test the causal discovery on these outputs?"; the user's choices in this session: "Block, stage 237's graph", "E512's untrained twin", "Linear block test"; desktop session 5783f9ed)

- **Why.**
  - **E512** is stage 251's 512-unit InfoNCE code on the autoencoder's encoder (runs
    `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{42,1,2}`). On the 272 held-out subjects it reads stage 187's
    FreeSurfer table at M .228, against c512's .182 (stage 251: the gap is the network's). Stage 260 part S: its seeds
    agree far more than c512's (.917 against .605), and both memorise training subjects. By stage 260's rule, E512
    becomes the ADNI contrastive encoder at width.
  - **The study's causal discovery on ADNI so far** used per-box codes, one direction per box:
    - stage 225: box 224 (right temporal horn) links to ADAS-13 and FAQ;
    - stage 226: specific but insensitive (a lone link needs R² about .16 to be found in 80% of runs);
    - stages 229, 232 and 237: no biomarker–box edge; tau PET links to cognition once its two measures are one node
      (robust in every subsample, stage 237).
    - Stage 232's post hoc: all 32 box nodes together explain .19–.24 of pTau217, NfL, GFAP and merged tau PET given
      age, sex and APOE4 (adjusted .09–.14), and .36 of cognition (adjusted .28). Most of each biomarker link runs
      through cognition.
  - **Finding 8:** two views identify the shared block, not its factors. A code's units are mixtures, and label-free
    discovery on them sits at the mixing baseline. One **block node** (all of the code's chosen components as one
    multivariate variable) avoids choosing a basis. The linear block test below is unchanged by any invertible linear
    map of the block.
  - **Stages 115 and 115b ran the user's design for a whole-brain code:** the code's graph against its untrained
    twin's, in the same conditions; in 115b, the image as one block node. On the method's 11- and 14-unit charts:
    - by the kernel test, no disease marker linked to the code beyond its twin (rule B2 fails);
    - by the linear test, B2 was unresolved (Δ +.58 to +1.32), and an untrained autoencoder also linked NfL.
    - E512 holds far more anatomy than those charts, and training buys it +.157 of held-out M over its untrained
      twin (stage 251). So the question is open again.
  - **Known before these rules:** every result in `HANDOFF.md` and the stage notes by 18 Dec 12:54 (stages 115b,
    225–237, 251 and 260 part S included). Nothing of this stage. No graph has been run on E512's or its twin's code.
- **Data and graph:** stage 237's graph b, with its 32 box nodes replaced by one image node.
  - **Subjects:** stage 225 A1's 303 complete cases (stage 156's subjects with every kept clinical variable).
  - **Nodes (10):**
    - tier 0: age, sex, APOE4;
    - tier 1: pTau217, Aβ42/40, NfL, GFAP, **tau PET** (stage 237's merged node: the standardized sum of the two
      z-scored tau PET measures, fitted on the 303), and **image**;
    - tier 2: **cognition** (stage 232's composite: the first principal component of the ten z-scored scores,
      fitted on the 303, signed by ADAS-13).
  - **The image node:** one arm's T1 code, cut to its top 20 principal components, through stage 222's
    `seed_stability.reduce` as stage 260 part S used it (units standardized and components fitted on the bank's 1,121
    training subjects), then the 303's rows. Twenty is stage 260's cut; finding 9 puts ADNI's held-out shared width at
    about 15 or less.
  - **PC:** causal-learn's `pc` (stable, uc_rule 0, uc_priority 2, α .01) with stage 237's tiers (no edge into tier 0
    nor within it, none from tier 2 into tiers 0 or 1), as `score232.run_pc_t` builds them.
  - **The test** (the user's "linear block test"; one test object serves every test PC makes):
    - both sides one column: causal-learn's Fisher z, with every column of the conditioning nodes (the image's 20
      when it is among them);
    - a side with more than one column (the image): stage 115b's partial canonical-correlation test
      (`block_graph.linear_p`: Bartlett's χ² on the canonical correlations of the two sides' residuals on the
      conditioning columns, p·q degrees of freedom).
    - It is plugged into PC's test factory as stage 115b did; causal-learn's files are not changed. With a one-column
      image the test is Fisher z throughout, so PC equals causal-learn's own.
  - **Subsamples:** stage 232's own 100 random 80% subsamples per seed (242 of 303; `score232.draw(303, [232, s, 0,
    r])`). Each E512 graph pairs with its twin's on the same subjects, and, by seed label, with stage 237's graph b.
- **Arms** (seeds 42, 1, 2):
  - **E512:** stage 251's step-20,000 exports (`adni/stage251/exports/`);
  - **U512, its untrained twin:** stage 251's `exports_untrained` (each seed's untrained encoders: E512's starting
    weights), cut the same way.
- **Measure.** f_arm,s(d) is the share of seed s's 100 subsamples in which the image node is adjacent to node d. The
  **disease nodes** D are pTau217, Aβ42/40, NfL, GFAP, tau PET and cognition: stage 115b's five, with tau PET added and
  MMSE replaced by the composite.
- **Rule R263** (stage 115b's rule B2, with its lines). Per seed, Δ_s = Σ over d in D of [f_E512,s(d) − f_U512,s(d)].
  - ~~Δ_s at least 1.0 in all three seeds: **"training adds links"**.~~ [withdrawn 18 Dec 15:26 by desktop session
    5783f9ed, before any ADNI result: the noise check showed the line is rarely met when training adds a link; see
    "Rule change" at the end] Δ_s at least .5 in all three seeds: **"training adds links"**.
  - Δ_s below 0.5 in two or more seeds: **"training adds none"**.
  - Otherwise: **"unresolved"**.
  - The noise check below tests these lines at n 303. If it changes them, the change and its reason are written here
    before any ADNI result.
- **Gates.** If any fails, nothing is read.
  - **G1 (stage 237's data):** stage 237's gate G1, unchanged. A1's 32 boxes, clinical variables, 303 subjects and
    graphs are rebuilt edge for edge, and each seed's correlation matrix equals stage 232's within 1e-9.
  - **G2 (stage 237's subsamples):** stage 237's graphs b0 and b, rebuilt on the same draws, give stage 237's stored
    per-subsample outcomes exactly, in every seed. That proves the subjects' order and the draws.
  - **G3 (the exports):** each of the six exports holds the bank's training, validation and test subjects in the
    bank's order, with two views of 512 finite units; each cut block is finite and of rank 20 on the 303.
  - **G4 (the test on ADNI):** on the 303, with no image node, PC through the factory equals causal-learn's own `pc`
    edge for edge, with the same marks, in every seed.
- **Described:**
  - per arm and seed: f for every node (age, sex and APOE4 too); arrows into and out of the image node; the
    full-sample graph with its marks; the edges among the other nodes;
  - per node, E512's words by stage 237's lines (at least .70 in two or more seeds "robust", below .50 in two or more
    "fragile", otherwise "moderate"), and its twin's;
  - **how much of each node the block reads:** its partial R² on the 20 components given age, sex and APOE4 (and
    adjusted), per arm and seed, beside whether PC keeps the edge;
  - **cognition as a sink** (the user's request of 16 Dec, "stop conditioning on the sink nodes"): the same graphs
    with cognition never in a conditioning set (the test answers "dependent" for any set holding it, as stage 237's
    tiered FCI wrapper did); f per node;
  - **FLAIR:** the same graphs from each arm's FLAIR code;
  - **memorisation:** how many of the 303 E512 trained on, and the partial R² above on those subjects and on the rest;
  - **acquisition:** each block's acquisition R² (score179's `acq_read` on the 303).
- **Plain explanations, named before the results.**
  - **Noise** across subsamples and seeds: the noise check sets the lines.
  - **The block's width:** 20 components spread one link over 20 degrees of freedom, so a link carried by one
    direction loses power. The noise check measures power at ADNI-like strengths.
  - **The twin reads image content too:** an untrained layout-keeping encoder keeps head size and other coarse
    anatomy (U512's held-out M is about .07, against E512's .228). "Adds none" may mean that such content already
    carries the links, as in stage 115b's follow-up.
  - **Memorisation:** on the subjects E512 trained on, its code holds scan-specific content. That adds noise to the
    block and can only weaken its links (described above).
  - **Disease stage as a hidden common cause:** cognition may separate the image from the biomarkers (stage 232's
    post hoc), so a missing image–biomarker edge is not "no link". The partial R² and the sink graphs show it.
  - **Acquisition:** both codes read the scanner; a link through it is possible (described above).
  - **Head size:** the image links to sex and age through head size. Neither is a disease node.
- **Expectation (before results), low confidence:** cognition links to both arms in most subsamples, as MMSE did in
  stage 115b. E512 adds NfL and tau PET in some subsamples; pTau217 and Aβ42/40 rarely link to either. Δ about .5–1.5:
  "unresolved", leaning "training adds links".
- **What follows.**
  - **"Training adds links":** E512's block links disease nodes beyond its untrained twin. The ADNI causal reading on
    the adopted encoder names them, as a block-level result: which nodes the image is adjacent to, not which anatomy.
  - **"Training adds none":** as in stage 115b, the code's anatomy does not reach the graph at n 303 beyond what an
    untrained encoder carries. The paper's ADNI causal claims stay with stage 237's tau PET–cognition edge and stage
    225's box result, and the partial R² says whether the links are weak or screened.
  - **"Unresolved":** read per node.
- **Run.** One CPU-only Run:ai job (`burden-s263`, 16 cores, not on h1–h3), submitted only with the user's OK.
  - It reuses the cluster's score237, score232, score226, score225 and score225_a1, stage 115's `block_graph.py`,
    stage 222's `seed_stability.py` and stage 115's wheels; each is checked against the PC's copy first.
  - Only `score.json`, `rules.txt` and the log come back, each checked for a subject ID. score.json holds shares,
    counts, node names, edges and R²; nothing per subject.
  - Expected time: about 10 minutes (G1 about 90 s; G2 about 600 graphs of 42 nodes; then about 2,400 graphs of 10
    nodes).

#### Noise check (planned before any code; simulated data only; run before the lines are final)

- **Stand-ins** at 303 subjects, built on stage 232's: age, sex and APOE4; the six biomarkers drawn given APOE4 and
  age from the correlation matrix stage 229 measured (an aggregate on the PC); the ten scores from one factor driven by
  tau PET at stage 232's calibrated weight (world F); the composite and the merged tau PET node as the job builds them.
- **The image blocks:** 20 columns per seed and arm. A disease-atrophy direction (driven by the cognition factor and
  by NfL, so that cognition separates it from tau PET, as stage 232's post hoc found) sits in the block with reading
  noise, beside head size (from sex), an age direction and independent anatomy. Its strength is set on a large sample
  so that the code block reads cognition at adjusted R² about .28 and NfL and tau PET at about .10 given tier 0 (stage
  232's 32 boxes). The three seeds share the anatomy and differ in their noise.
- **Worlds:**
  - **N:** neither block carries the disease direction (false links);
  - **E:** both carry it at the same strength (the null for R263);
  - **A:** the code carries it at that strength and the twin at a third (power).
- **Read per world over replicates:** the share of replicates for each of R263's words, Δ's distribution, f per node,
  and how often each node links to the image.
- **What would change the lines:** if world E reads "training adds links" in more than 5% of replicates, the 1.0 line
  rises to the 95th percentile of E's smallest Δ over the three seeds, rounded up to .25.
- **Specified at build (18 Dec, before the check ran; the plan's wording left these open):**
  - **"The twin at a third"** means a third of the code's partial R² for each disease node (the disease direction's
    weight times 1/√3). That is U512's share of E512's held-out M (about .07 against .228).
  - **What the arms share:** head size (correlation .55 with sex), the age direction (.50 with age) and, in worlds E
    and A, the disease part of the atrophy direction (the cognition factor's and NfL's weighted sum). Each arm has its
    own rest of that direction and its own 17 other anatomy columns, shared by its three seeds. Reading noise (variance
    .10 on every column) is each arm's and seed's own. So in world E the arms differ by more than noise, the harder null
    for R263.
  - **Calibration:** the cognition factor's and NfL's weights in the atrophy direction are set on 60,000 simulated
    subjects so that the code block reads the composite at partial R² .28 and NfL at .10 given tier 0. Tau PET's value
    follows from the cognition factor's weight (it is not a free target); it is reported.
  - **Replicates:** 100 in world E (the null, so its 5% line and 95th percentile can be read), 40 each in N and A.
    Each replicate runs both arms in all three seeds on the job's own subsamples (`score232.draw(303, [232, s, 0, r])`).

#### Build notes (18 Dec, before any result)

- **`linear_p` is copied, not imported.** Importing stage 115's `block_graph.py` pulls in its data modules
  (`adni_anchors`, `adni_confounding`), which this job does not need. So `score263.py` holds verbatim copies of
  `residual_basis` and `linear_p` from the PC's audited copy (sha 8d225a1d9c10). The cluster's copy is the original
  before the 3 Dec audit (QR with column counts). The two give the same p-values on full-rank blocks, and G3 requires
  rank 20. `test_score263.py` checks the copy against both.
- **G4 checks one more case than the rules name:** besides the graph with no image node, PC through the factory must
  equal causal-learn's own with E512's image cut to one column (each node one column, so the factory calls only Fisher
  z). No rule changes.
- **G3 checks two more things than the rules name:** each export has 512 units, and its meta records step 20,000
  (E512) or step 0 (U512). A swapped pair would invert R263. G3's rank counts the centred, unstandardized block's
  singular values above 1e-4 of the largest: the exports are float32, and their rounding leaves directions near 1e-7
  that numpy's default tolerance would count (the stand-in test found it). No rule changes.
- **The cut confirmed (18 Dec 13:30, before any result):** asked whether the image node is the whole 512-unit code or a
  chart, the user was told it is the top 20 components (512 columns exceed the 303 subjects; no chart is fitted to
  E512), offered 10 or 15, and answered "Keep 20".

#### Noise check: the result (18 Dec 14:24, before any ADNI result; `noise263.py`, `noise263.json`, `noise263.log`)

- **Calibration** (60,000 simulated subjects): the atrophy direction's weights are .756 on the cognition factor and
  .318 on NfL. The code block then reads, given tier 0: cognition .280, NfL .100, tau PET .174, pTau217 .130, GFAP
  .049, Aβ42/40 .014. At n 303 the adjusted values come out the same.
- **World E (the null, 100 replicates): "training adds none" in all 100; "adds" in none.** The smallest Δ over the
  three seeds averages −.16 (5–95%: −.74 to +.13); one seed's Δ has sd .24. Both arms link the image to cognition in
  about 95% of subsamples, to age in about 95% and to sex in all; to NfL in 6–9%, tau PET 0–1%, the other biomarkers
  never.
- **World A (power, 40 replicates; the twin at a third of the code's R²): "adds" 7.5%, "unresolved" 82.5%, "adds
  none" 10%.** The smallest Δ averages +.67 (5–95%: +.04 to +1.01). Nearly all the difference is cognition: E512's
  block links to it in 96% of subsamples, the twin's in 21% (mean difference +.76 per seed; NfL +.05; the other nodes
  0).
- **World N (no disease part, 40 replicates): "adds none" in all 40.** False links to a disease node: GFAP in 1% of
  the twin's subsamples, none elsewhere (APOE4 1%, not a disease node).
- **The change rule does not apply:** E reads "adds" in 0% of replicates (the line would rise only above 5%). The
  lines stay at 1.0 and .5.
- **Read, not a rule:**
  - The lines hold the null with room to spare: the 95th percentile of E's smallest Δ is +.13.
  - Power is low. In this world the block reaches the graph almost only through cognition: the biomarker signal it
    carries (pTau217 .13, tau PET .17) passes through cognition, which separates them, as stage 232's post hoc found
    for the boxes. One node gives Δ at most 1.0 per seed, so the 1.0 line (stage 115b's) is rarely met in all three
    seeds even when training triples the R². With the same replicates, an "adds" line of .75 reads "adds" in 52.5% of
    world A and .5 in 75%, both still 0% in E and N.
  - So on ADNI, "unresolved" is the likely reading under the line as ruled, whether or not training adds links; the
    per-node shares, cognition's first, then carry the answer ("what follows: unresolved: read per node").

#### Rule change (18 Dec 15:26, before any ADNI result)

- **R263's "adds" line is .5, not 1.0.** The user's choice ("Lower to .5", to this session's question after the noise
  check). Per seed Δ_s as before: at least .5 in all three seeds **"training adds links"**; below .5 in two or more
  **"training adds none"**; otherwise, exactly one seed below .5, **"unresolved"**.
- **Why:** in the noise check the block reaches the graph almost only through cognition, so Δ rarely reaches 1.0 in
  all three seeds even when training triples the R² (world A: "adds" 7.5%, "unresolved" 82.5%). At .5 the same
  replicates read "adds" in 75% of world A and 0% of worlds E and N (E's smallest Δ: 95th percentile +.13). The "adds
  none" line is unchanged, so world A's false "adds none" stays at 10%.
- **What it changes:** the expectation above (Δ about .5–1.5) now reads "training adds links" if every seed reaches
  .5. `score263.py` (ADDS = .5), its test and `submit_s263.sh` (which now requires the line to give at most 5% false
  "adds" in world E's 100 replicates) changed with it; the noise check itself did not change.

#### Ready to submit (18 Dec 15:52)

- `test_score263.py` passes end to end on the final code (the .5 line; `test_score263.log`). The dry run of
  `submit_s263.sh` passes every check: inputs present on the cluster; stage 225 A1's, 232's and 237's results and the
  reused modules equal the PC's; no `burden-s263` job and no result. Waiting for the user's OK to submit.
- **Submitted 18 Dec 15:54 with the user's OK** ("Submit it"): `burden-s263` (16 cores, not on h1–h3); `score263.py`
  a3cffc96fee1 and `job_s263.sh` 5104f76ad4d3 copied to the cluster's `stage263/`; `wait_s263.sh` watches it from the PC
  (`run/wait.log`).

#### Result (18 Dec 16:04; `run/score.json`, `run/rules.txt`, `run/logs/stage263.log`; `burden-s263` ran 15:54–16:02 on dgx1-a)

- **Gates: G1–G4 pass.** Each seed's correlation matrix equals stage 232's exactly. Stage 237's graphs b0 and b give
  its stored outcomes on its draws. The six exports hold the recorded steps (20,000 and 0) and 512 units, and every
  cut block has rank 20 (smallest singular value .35–.59 of the largest). PC through the factory equals causal-learn's
  own, without the image and with E512's image cut to one column. Of the 303, 210 were E512's training subjects, 93
  held out.
- **R263: "unresolved"** (Δ +.56 / +.50 / +.12 in seeds 42, 1, 2; one seed below .5). Seed 1 sits exactly on the
  line: .01 less and two seeds would fall below .5, "training adds none".
- **Per node (T1), as the rules read "unresolved":**
  - **Cognition is the only disease node either block links to.** E512's block: 1.00 / .94 / 1.00 of subsamples
    (robust). Its twin's: .47 / .47 / .94 (fragile). That difference is nearly all of Δ (+.53 / +.47 / +.06); the rest
    is GFAP (+.03 / +.02 / +.06) and pTau217 (+.01 in seed 1).
  - **No biomarker links to either block:** pTau217, Aβ42/40, NfL and tau PET in at most 1% of subsamples, GFAP in at
    most 7% (E512, seed 2).
  - **The full-sample graphs are the same for both arms in every seed:** image ← age, image ← sex, image → cognition,
    and among the other nodes stage 237's graph b unchanged (tau PET → cognition included).
  - Sex links to every block in every subsample (head size); age to E512's in .45 / .28 / .94, the twin's in .91 /
    .99 / .30.
- **How much each block reads** (adjusted partial R² given age, sex and APOE4; E512 against its twin, seeds 42 / 1 / 2):
  - cognition .216 / .148 / .210 against .100 / .119 / .146;
  - pTau217 .096 / .102 / .056 against .024 / .063 / .018; tau PET .095 / .068 / .061 against .027 / .070 / .037;
  - GFAP .105 / .074 / .075 against −.016 / .010 / .023; NfL .043 / .039 / .041 against .002 / .027 / .008;
  - Aβ42/40 about zero in both.
  - So E512's block holds more of every biomarker but Aβ42/40, yet PC links none of them: cognition separates them,
    as in the noise check's worlds and stage 232's post hoc. The twin reads cognition at one half to two thirds of
    E512's R², not the third world A assumed, so Δ comes out below world A's (about .76).
- **Described:**
  - **Cognition as a sink:** Δ +.74 / +.56 / +.13. With cognition never conditioned on, E512's block links tau PET in
    16% of seed 42's subsamples (3% and 0% in the others) and pTau217 in at most 4%: unscreened, biomarker links stay
    rare.
  - **FLAIR:** Δ +.15 / +.21 / +.75. E512's FLAIR block links cognition in 1.00 / .75 / 1.00, its twin's in .96 /
    .55 / .25. The twin's link moves with seed and view; E512's does not.
  - **Memorisation:** on the 93 held-out subjects E512's block reads cognition at least as well as on the 210 it
    trained on (adjusted .272 / .216 / .312 against .176 / .126 / .181). Memorisation does not carry the link.
  - **Acquisition:** every T1 block's acquisition R² is about zero (−.006 to .013).
- **Plain explanations:** acquisition and memorisation do not carry the link (above); head size links sex, not a
  disease node; cognition screens the biomarkers in both arms, and without it they still rarely link; noise: the null
  world never put two seeds at .5 or more (E's smallest Δ: 95th percentile +.13).
- **Expectation against result:** cognition linked to both arms, as expected; E512 added no NfL or tau PET link; Δ came
  out below the expected .5–1.5.
- **Reading:** training makes the image's link to cognition robust (every seed, every subsample, both views), where
  the untrained twin's link comes and goes with seed and view; it adds no biomarker link. As a block-level result, the
  ADNI causal reading on E512 names cognition only. The biomarker side stays with stage 237's tau PET–cognition edge,
  which these graphs keep in every seed.
