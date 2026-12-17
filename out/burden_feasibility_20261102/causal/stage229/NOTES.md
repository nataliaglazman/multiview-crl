# Stage 229: rules and readings

### Stage 229: two follow-ups to stage 226 on stage 225's graphs. (A) With box 214 in the graph, does box 224's link to cognition move to it? (B) How firm are the 40% graph's biomarker edges and arrows, and what does their missing link to cognition rule out? (no training; one CPU job; claimed 16 Dec 10:24; rules written 16 Dec 10:40, after two noise checks on simulated data and before any ADNI result; the user said "Yes, write rules" to rerunning stage 225's graph with box 214 added, then asked "also can we review the biomarker edges?")

- **Why.**
  - **A.** Stage 226 planted outcomes caused by box 214 (the left hippocampus–amygdala box of stages 213–216), which
    is not among stage 225's 32 boxes. At strength .16 PC linked them to a graph box in 77% of runs, almost always box
    224 (right temporal horn; |r| with box 214 .74–.76). So box 224's real link to ADAS-13 and FAQ may stand for box
    214. With box 214 in the graph, PC can say which box carries it.
  - **B.** Stage 225's amendment A1 kept biomarkers measured in at least 40% of subjects (303 complete cases). It found
    eight biomarker edges, the same in all three seeds:
    - APOE4 – Aβ42/40 – pTau217 – tau PET meta-temporal – tau PET entorhinal;
    - pTau217 – NfL, pTau217 – GFAP, GFAP – NfL;
    - age – NfL.

    No biomarker was adjacent to a box or a score. Three things are unknown:
    - **How much the edges depend on the sample.** The three seeds share the subjects and the clinical values. Only
      the box nodes change, and no box touches a biomarker. So "the same in all three seeds" says nothing about
      sampling.
    - **Why two arrows run against the known order.** PC drew pTau217 → Aβ42/40, but amyloid comes before p-tau. It
      drew tau PET meta-temporal → pTau217, but plasma p-tau rises before tau PET. Inside a tier, PC's arrows come
      from colliders (x → y ← z). PC infers one when it separated x and z without y. A weak correlation that fails the
      test at 303 subjects can create one.
    - **What "no biomarker–cognition edge" rules out.** It depends on how strong a biomarker's link to a score must be
      for PC to find it at 303 subjects.
- **Part A** (stage 225's 70% graph; 730 subjects; seeds 42, 1, 2):
  - **Gates.** The job stops if either fails.
    - G1, as stage 226: the same 32 boxes, clinical variables and subjects, and stage 225's graphs rebuilt edge for
      edge in every seed.
    - G2: box 214's node, built as in stage 226, has stage 226's |r| with box 224 (.742 / .752 / .765, to three
      decimals).
  - **The graph.** Stage 225's 45 nodes plus box 214 (tier 1). PC is unchanged: Fisher z, α .01, stable, the same
    tiers.
  - **Subsamples.** Per seed, 100 random 80% subsamples (584 of 730, drawn without replacement). Each draw is run with
    and without box 214. f224 and f214 are the share of subsamples in which the box is adjacent to at least one of the
    ten cognitive scores.
  - **Planted check.** On the real 46 nodes, an outcome (tier 2, as in stage 226) caused by box 214 alone or by box
    224 alone, at strengths .08 and .16. 64 runs per seed and cell (192 per cell), plus 64 noise outcomes per seed.
  - **R229a (where the link goes).** d = f224 − f214 with box 214 in the graph, per seed.
    - d at least +.30 in two or more seeds: **"the link stays on box 224"**.
    - d at most −.30 in two or more seeds: **"the link moves to box 214"**.
    - Otherwise: **"neither box carries it alone"**. Described beside it: f224, f214, and f224 without box 214.
  - **R229b (can PC tell the two boxes apart).** At strength .16, an outcome caused by box 214 is adjacent to box 214
    in at least 80% of its 192 runs and to box 224 in at most 10%. The same holds with the boxes swapped.
    - Both hold: **"separates"**.
    - Otherwise: **"does not separate"**, naming the line that fails. Then "stays on box 224" does not rule out box
      214.
- **Part B** (stage 225 A1's 40% graph; 303 subjects):
  - **Gate G3.** A1's clinical variables (age, sex, APOE4, the six biomarkers and the ten scores) and its 303
    subjects, and its graphs rebuilt edge for edge in every seed. The job stops otherwise.
  - **Subsamples.** Per seed, 100 random 80% subsamples (242 of 303). For each A1 biomarker edge: the share of
    subsamples in which it is found. For each A1 arrow inside tier 1: the share in which it has the same arrow.
  - **Planted check.** An outcome (tier 2) caused by one biomarker, at strengths .02, .04, .08, .16 and .32. 16 runs
    per seed, biomarker and strength (288 per strength), plus 64 noise outcomes per seed.
  - **R229c (how firm each biomarker edge and arrow is).** Each is read by its subsample share, as R226d.
    - At least .70 in two or more seeds: **"robust"**.
    - Below .50 in two or more seeds: **"fragile"**.
    - Otherwise: **"moderate"**.

    The eight A1 edges are read this way, and so are A1's five arrows inside tier 1: pTau217 → Aβ42/40, tau PET
    meta-temporal → pTau217, NfL → pTau217, GFAP → pTau217 and NfL → GFAP. The tiers set the arrows from tier 0
    (APOE4 → Aβ42/40, age → NfL), so those are not ruled.
  - **R229d (what the missing link to cognition rules out).** s80_bio is the smallest strength at which an outcome
    caused by a biomarker is adjacent to it in at least 80% of runs, pooled over the six biomarkers.
    - Reading: "a lone link from a biomarker to a score of strength s80_bio or more is found in at least 80% of runs".
    - If no strength reaches 80%: "no strength up to .32 is found in 80% of runs".
- **Described:**
  - **A:**
    - the full-sample graphs with box 214: its edges, and box 224's and box 214's links to cognition;
    - per-edge subsample shares;
    - each score's R² on each box given tier 0 (age, sex, APOE4), and given tier 0 and the other box;
    - the planted runs at .08;
    - noise outcomes linked to either box.
  - **B:**
    - **Which colliders made the arrows.** For each unlinked pair among APOE4, age and the six biomarkers: the
      separating set PC used. For each unshielded triple (x – y – z, with x and z unlinked): whether y is in that set.
    - the marginal correlations among these eight, with their p-values;
    - each biomarker's R² with each score and each box, given tier 0;
    - per-biomarker detection curves;
    - noise outcomes linked to a biomarker or a box;
    - any biomarker–score or biomarker–box adjacency in the subsamples.
- **What a planted outcome does not test** (as stage 226). It has no neighbour but its cause. A real score sits among
  strongly correlated scores, so s80_bio is a best case. The real R² beside it says how strong the real associations
  are.
- **Noise checks first (16 Dec 10:28–10:31; simulated data only, `noise229.py`, `noise229.json`).** The stand-ins
  are stage 226's: linear Gaussian models on stage 225's own skeletons. They were changed by stage 226's lesson: each
  box is .75–.90 explained by its parents (was .3–.6), each other node .5–.8.
  - **The stand-in is about as hard as ADNI.** Planted box links were found .50 / .44 / .94 at .04 / .08 / .16 (16
    runs each). On ADNI, stage 226 found .30 / .69 / .98.
  - **A.** Box 214 was built as .75 × box 224 plus its own part. ADAS-13 and FAQ were caused by box 224, by box 214,
    or by both, at strengths that keep box 224's own share equal (.10 and .15). Two worlds each, 40 subsamples each:
    - box 224 the cause: d +.97 to +1.00 (f214 .00);
    - box 214 the cause: d −1.00 (f224 .00);
    - both the cause: in three of four cases both boxes are found (d −.12 to −.05). In the fourth (.10) both are
      lost: f224 .00, f214 .10, because each box hides the other. So a shared link can show either way, and the .30
      margin is never crossed.
  - **B.** The biomarkers followed the known order: APOE4 → Aβ42/40 → pTau217 → tau PET meta-temporal →
    entorhinal; pTau217 → GFAP and NfL; age → GFAP and NfL; GFAP → NfL. 303 subjects, two worlds, 40 subsamples (242):
    - **Backwards arrows arise from a forward truth at this size.** In one world the full sample drew tau PET
      meta-temporal → pTau217 and GFAP → pTau217, both backwards, as A1 did. In subsamples, tau PET → pTau217 came
      .22 and .78 in the two worlds, and pTau217 → Aβ42/40 .03 and .20.
    - Strong edges came back in .88–1.00 of subsamples. The weakest true edge (pTau217 → NfL, weight .25) came back
      in .65 and .08.
    - Age – NfL came back in only .50 in one world, a flaw of the stand-in. Its boxes take R² .75–.90 from their
      parents, so a box whose only parent is age is almost a copy of age. PC then separated age and NfL by that box
      (checked on 4 subsamples: the separating set was the box). Real boxes are not near-copies of age: their R² with
      age is .00–.29 (A1's naming).
    - A planted biomarker outcome was found .83 / .94 / 1.00 at .08 / .16 / .32 (18 runs each).
  - **Changed because of the checks (before the rules):** R229a's third reading covers both "found on both boxes"
    and "lost from both", since the stand-in's shared world gave both. Part B's grid starts at .02, since the
    stand-in found most links at .08.
- **Expectation, before any ADNI result:**
  - R229a: "the link stays on box 224". Box 224's pairs are the strongest of 320 (stage 226), and box 214 was not
    among the 32 most seed-stable boxes, so its node is probably noisier.
  - R229b: "separates", as in the stand-in.
  - R229c: robust for APOE4 – Aβ42/40, Aβ42/40 – pTau217, pTau217 – tau PET and the two tau PET measures. Moderate
    or fragile for pTau217 – NfL and GFAP – NfL. The arrows inside tier 1 moderate or fragile.
  - R229d: s80_bio .08, as in the stand-in, or .16 if the real biomarkers are more entangled.
- **What follows:**
  - **A:**
    - "Stays on box 224" and "separates": box 224's link is not box 214's. Stage 225's reading keeps box 224, with
      stage 226's caveats.
    - "Moves to box 214": box 224 stood for box 214, and stage 225's row says so.
    - "Neither box carries it alone": the two boxes share it, and the reading names both, as medial temporal.
    - "Does not separate": part A cannot place the link, and the rows say so.
  - **B:**
    - An arrow that is not robust is not read as causal order.
    - Robust edges are reported as the biomarker skeleton.
    - "No biomarker–cognition edge" is read with s80_bio and the real R² beside it.
- **Run.** One CPU-only Run:ai job (`burden-s229`, 32 CPUs), submitted only with the user's OK.
  - The job reuses the cluster's copies of score225.py and score225_a1.py (stage225/) and score226.py (stage226/). It
    gates on the results of stages 225, 225 A1 and 226. Each is checked against the PC's copy first.
  - Only `score.json`, `rules.txt` and the log come back, each checked for a subject ID. score.json holds rates,
    counts, node names, box numbers, correlations and separating sets. Nothing per subject.

#### Stage 229 built and stand-in tested (16 Dec 10:55, this session; waits for the user's OK to submit)

- **Files:** score229.py fce8b071fcbd; test_score229.py 2d64b43f4d46; job_s229.sh 1ce65e1717ac; submit_s229.sh
  0a2786f39a18; wait_s229.sh 7b27b2138be1; noise229.py 48598af0cc2d.
- **`test_score229.log` passes:**
  - run_pc_cg equals score226's run_pc;
  - the separating sets find a known collider and leave a chain's middle node alone;
  - each rule is checked on either side of its line;
  - end to end on stage 213's stand-in world, after score225, A1 and score226 ran on it: G1–G3 pass, the report is
    complete, and no ID-like string appears;
  - a stage 226 reference with another |r| stops the job at G2, and an A1 graph with an edge removed stops it at G3.
- **Changed while building, before any ADNI result:**
  - The box compared with box 214 is stage 226's best stand-in in seed 42. On ADNI that is box 224, the best in every
    seed. The stand-in's best differed between seeds, and the first build stopped on it. Whether all seeds agree is
    now reported.
  - Part B takes A1's kept tier-1 clinical variables as the biomarkers, which is A1's own definition. On ADNI these
    are the six.
- **Dry run passes.** On the cluster, the results of stages 225, 225 A1 and 226 equal the PC's copies. So do its
  score225.py, score225_a1.py and score226.py.
- **Expected time:** about 15 minutes on 32 CPUs (about 3,500 PC runs; stage 226 ran 6,850 in 27 minutes).
- **Submitted (16 Dec 10:56; the user: "Yes, submit").** The read-only checks passed; score229.py (fce8b071fcbd) and job_s229.sh (1ce65e1717ac) copied with checksums; `burden-s229` (CPU, 32 cores) running under `wait_s229.sh`. No ADNI data moved.

#### Stage 229 read (16 Dec 12:18, desktop session b2b16421; the user: "can you read the stage 229 results?", then "also triple check that everything in this analysis makes sense")

- **Ran** 10:57–11:13 (`burden-s229`); copied back by wait_s229.sh. Gates pass: G1 (stage 225's boxes and graphs
  exact on 730 subjects), G2 (box 214's |r| with box 224 .742 / .752 / .765; box 224 the best in every seed), G3 (A1's
  graphs exact on 303).
- **R229a: "neither box carries it alone"** (d −.53 / +.89 / +.07). f224 .06 / .89 / .12, f214 .59 / .00 / .05; f224
  without box 214 .81 / .92 / .60.
  - Where one box's node reads cognition clearly more strongly, that box takes the link. ADAS-13 R² given tier 0,
    box 224 against box 214: .141 against .172 in seed 42 (box 214 takes it), .165 against .112 in seed 1 (box 224
    keeps it). In seed 2 they are close (.127 against .138) and the link is lost from both.
  - Each box adds little beyond the other: box 224 given box 214 .02–.07, box 214 given box 224 .01–.06.
  - By the rules the two share it, and the reading names both, as medial temporal. Expectation ("stays on box 224")
    wrong. Box 214's seed stability .957 (rank 126 of 256; the 32 need .973), so its node is not noisy.
- **R229b: "separates".** Planted outcomes are found on their own box in 189–192 of 192 runs and on the other box in
  0 of 192, at .08 and .16; noise outcomes 0 of 192. A lone outcome is the best case: ADAS-13 sits among nine correlated
  scores.
- **R229c, edges: all eight robust.** APOE4 – Aβ42/40 .98–1.00, Aβ42/40 – pTau217 .83–.88, GFAP – pTau217 .77–.89, and
  age – NfL, GFAP – NfL, NfL – pTau217, pTau217 – tau PET meta-temporal and the two tau PET measures 1.00. Expectation
  partly wrong: pTau217 – NfL and GFAP – NfL were expected weaker.
- **R229c, arrows: four robust, one fragile.** NfL → pTau217 .94–.96, NfL → GFAP .89–.92, pTau217 → Aβ42/40 .75–.77,
  tau PET meta-temporal → pTau217 .72–.77; GFAP → pTau217 .41–.46 (fragile). Expectation (moderate or fragile) wrong
  for four. By the rules only GFAP → pTau217 is withheld from causal order; the audit below says why the robust four
  are not causal order either.
- **R229d: s80_bio .16** (found .00 / .17 / .59 / .95 / 1.00 at .02–.32; R² given tier 0 .130 at .16). Expectation
  (.08, or .16 if entangled) right at its second value. Per biomarker at .08: Aβ42/40 1.00, GFAP .92, NfL .69, the tau
  PET measures and pTau217 .29–.33.
- **Described: strong links, no edges.** Given tier 0, the real biomarker–score R² reach .35 (meta-temporal tau PET –
  ADAS-13), .32 (entorhinal – ADAS-13), .28 (meta-temporal – MoCA) and .23 (pTau217 – ADAS-13). Yet no biomarker–score
  edge appears in the full sample, and any appears in only .27 / .19 / .31 of subsamples. The most frequent are
  meta-temporal tau PET – ADAS-13 (.10 / .09 / .16) and entorhinal tau PET – delayed logical memory (.13 / .07 / .12). So "no biomarker–cognition edge" cannot be read as "no link". A post-hoc explanation (the scores
  screen each other) is tested in stage 232.

- **Audit (this session, after the results; the user asked for a triple check).**
  - **The scorer and the job** were read line by line. They reuse score225's and score226's functions unchanged. The
    gates are exact, and every share recomputed from score.json's per-edge counts agrees (for example f224 .06 = ADAS-13
    – box 224 .06; f214 .59 = .51 + .08).
  - **What the "separated by" lists are.** causal-learn 0.1.4.8's stable PC stores, for each endpoint that visited the
    pair at the depth it was removed, the union of every set that separated it there. So the lists in rules.txt are
    unions, not the set PC used. An empty entry means that endpoint found none; it means a marginal independence only
    when both entries are empty.
  - **One label in rules.txt is wrong.** Seed 42's triple box070 – age – nfl is printed "collider", but the tiers forbid
    arrows into age, so PC skipped it. The scorer flags a triple as decided by the tiers only when both its ends are in
    tier 0; here the middle node, age, is in tier 0 and can take no arrow. No rule uses the label.
  - **Where the arrows come from, checked exactly** (`audit229_exact8.py`, `audit229_exact8.txt`).
    - PC with Fisher z depends on the data only through the correlation matrix and n. A dataset built with this stage's
      8 × 8 correlation matrix among APOE4, age and the six biomarkers (score.json's b.corr, n 303) therefore reproduces
      PC's tests among them.
    - PC on these 8 alone (no boxes, scores or sex) returns A1's tier-0/1 subgraph edge for edge and arrow for arrow.
    - **The scores in the stored sets are not needed.** Entorhinal tau PET alone separates meta-temporal tau PET from
      GFAP (partial r −.064, p .26) and from NfL (+.007, p .91). Adding pTau217 makes them dependent (−.159, p .0055;
      −.175, p .0022). That is a collider signature in the biomarkers' own correlations: meta-temporal tau PET → pTau217
      ← GFAP, NfL. (Withdrawn: this session's first reading told the user these colliders rest on separating sets that
      hold cognitive scores.)
    - **pTau217 → Aβ42/40** follows by Meek's rule 1 from meta-temporal tau PET → pTau217, since Aβ42/40 and
      meta-temporal tau PET are separated by {pTau217, entorhinal tau PET}. It does not come from a collider at Aβ42/40:
      Aβ42/40 is in APOE4 – pTau217's separating set.
    - **NfL → GFAP** follows by rule 1 from the tiers' age → NfL, because NfL separates age and GFAP. That test is
      borderline (partial r +.144, p .012 against α .01). At 80% of the subjects the test has less power, so the
      separation, and the arrow with it, return more often than the full-sample margin suggests.
    - In general, 80% subsamples overstate how firm a missing edge is, and so how firm an arrow that rests on one is.
      They understate how firm an edge is.
    - So the robust arrows are stable consequences of a few separations among the biomarkers, one of them near the
      test's line. They are not causal order: a cross-sectional ADNI sample mixes disease stages, a hidden common cause
      of every biomarker and score that PC assumes away.
  - **Near-copies.** Several readings share one plain cause. When two nodes measure nearly the same thing, conditioning
    on one removes most of the other's link, so PC drops the link from both or picks one by a small difference.
    - Boxes 214 and 224 (|r| .74–.77) split the cognition link by seed.
    - The two tau PET measures (r .874) halve the partial correlation of an outcome planted on either. Such outcomes are
      found in .29–.33 of runs at .08, against 1.00 for Aβ42/40.
    - pTau217 correlates almost equally with the two tau PET measures (r .733 and .737). Given only the other measure,
      each keeps its link (partial r .268 and .294). Given Aβ42/40 and GFAP as well, the meta-temporal link stays
      (.351) and the entorhinal one falls to .133 (p .021, just past α .01), so PC keeps one of two near-equal edges.
      The entorhinal edge returns in .24 / .20 / .19 of subsamples.

- **Stage 232's answer (16 Dec 12:53):** the ten scores do screen each other (21 of 24 strong pairs independent given the
  other nine), but with one composite in their place PC still finds no biomarker–cognition edge (.23 / .33 / .38 of
  subsamples). Post hoc, the three tau markers hide the composite's link from each other; see `causal/stage232/NOTES.md`.
- **Stage 232, post hoc (16 Dec 12:58):** with the two tau PET measures merged into one node, PC links it to the
  composite cognition node in every seed (full sample; r .59 given tier 0) and, with the ten scores kept, to ADAS-13.
  The tau PET near-copies were what hid the edge.
