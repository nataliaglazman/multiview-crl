# Stage 226: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 226: on ADNI, what does stage 225's causal graph on the per-box codes find when the truth is known? Planted links on its own nodes and subjects (no training; one CPU job; claimed 16 Dec 08:40; rules written 16 Dec 08:55, after two noise checks on simulated data and before any ADNI result; the user asked "can we evaluate the causal graph discovery reading of the parcel model?", then chose "Planted links on ADNI")

- **Why.** Stage 225 found one box–cognition link, the same in every seed: box 224 (right temporal horn) with ADAS-13
  and FAQ. ADNI has no true graph, so the reading cannot be scored against one. Three things are unknown:
  - how strong a link must be for this pipeline to show it at 730 subjects, so what "only box 224" rules out;
  - whether the pipeline adds box links that are not there (from noise, or from age acting on both);
  - whether a link through a box outside the 32 (such as box 214, medial temporal) would show at all.
  Planting outcomes with a known cause into the real graph answers each at the real size, with the real nodes and
  their correlations. Random subsamples of the subjects ask how much box 224's two links depend on the sample.
- **Fixed from stage 225 (gate G1, checked before anything else; the job stops if any part differs):**
  - its nodes: each box's first shared T1–FLAIR direction (stage 218's 160,000-step codes), rebuilt with its own calls;
  - its 32 boxes;
  - its clinical variables (age, sex, APOE4 and the ten cognitive scores, by the 70% coverage rule) on its 730
    complete cases;
  - its tiers and its PC (Fisher z, α .01, stable). The rebuilt graph must equal stage 225's edge for edge, with the
    same marks, in every seed.
- **Planted outcomes.** One at a time, a new tier-2 node (placed like a cognitive score) is added to the real graph,
  and PC runs again on all 46 nodes.
  - The outcome is √s × its cause + √(1 − s) × noise. Both are standardized and the noise is made orthogonal to the
    cause in the sample, so s is exactly the share of the outcome's variance its cause explains. s is the **strength**.
  - The noise is fresh, so the outcome is independent of every other node given its cause. The true graph is the real
    one plus one edge, cause → outcome.
  - Strengths: .005, .01, .02, .04, .08, .16.
  - **Causes:**
    - **in:** each of the 32 box nodes; 4 repeats per box, seed and strength (384 runs per strength).
    - **out:** a box left out of the graph, through its first direction computed like the others. Box 214 (the left
      hippocampus–amygdala box of stages 213–216; 16 repeats per seed and strength), and 31 other boxes drawn once from
      those outside the 32 (generator seed 226; 4 repeats each). That gives 420 runs per strength. The cause is not in
      the graph, so the outcome can be linked only through graph boxes that carry part of it.
    - **age:** age alone; 64 repeats per seed and strength (192 per strength).
    - **null:** noise alone; 192 per seed (576).
- **Subsamples.** Per seed, the real graph (no planted node) is found again on 100 random subsamples of 80% of the
  subjects (584 of 730), drawn without replacement.
- **Rules:**
  - **R226a (how strong a link must be).** "Found" means the planted outcome is adjacent to its box. s80 is the smallest
    strength found in at least 80% of the in runs. Reading: "a box link of strength s80 or more is found in at least 80%
    of runs". If no strength reaches 80%: "no strength up to .16 is found in 80% of runs".
  - **R226b (false links).**
    - (i) Noise outcomes are linked to any box in at most 5% of runs.
    - (ii) Age-only outcomes are linked to any box in at most 5% of runs, pooled over the six strengths.
    - (iii) Naming: at s80 and above, an in outcome is linked to a box other than its cause in at most 10% of runs, at
      every strength.
    - All three hold: **"specific"**. Otherwise **"not specific"**, naming the line that fails. If there is no s80,
      (iii) is not ruled, and the reading says so.
  - **R226c (boxes left out).** "Seen" means the out outcome is linked to any of the 32 boxes. s80_out is the smallest
    strength seen in at least 80% of out runs.
    - s80_out at most twice s80 (one step of the grid): **"the graph's boxes stand in for the boxes left out"**.
    - Larger: **"seen only when stronger"**.
    - No strength reaches 80%: **"not seen"**.
    - Box 214 is read the same way on its own (described).
  - **R226d (box 224's two links, each on its own).** Each link's share of the 100 subsamples in each seed.
    - At least .70 in two or more seeds: **"robust"**.
    - Below .50 in two or more seeds: **"fragile"**.
    - Otherwise **"moderate"**.
- **Described:**
  - each curve with Wilson 95% intervals, the age-only curve per strength, and box 224's own in curve;
  - per out box, the graph boxes its outcome attaches to, and its best-correlated graph box (|r|);
  - each outcome's R² on its cause given tier 0 (age, sex, APOE4), beside the real box–score pairs' R² given tier 0
    (box 224 with ADAS-13 and FAQ, and every other pair);
  - clinical nodes an outcome attaches to;
  - the subsamples' other box–cognition adjacencies and their mean count per subsample.
- **What a planted outcome does not test.** It depends on its cause alone and has no other neighbours. A real score
  sits among strongly correlated scores, and PC conditions on them, which shrinks a box's link to it (see the second
  noise check). So s80 is a best case for one direct link. The subsamples, not s80, say how firm box 224's real links
  are.
- **Noise checks first (16 Dec 08:42–08:54; simulated data only, `noise226.py`, `noise226_boot.py`).** The stand-in
  is a linear Gaussian model on stage 225's own skeleton (seed 42's 73 edges, an aggregate kept on the PC), each node
  with R² .3–.6 from its parents, box 224 → ADAS-13 and FAQ at R² .03 each, and left-out boxes sharing 9% of their
  variance with one graph box (box 214: 12% with box 085).
  - One PC run takes about 1.6 s. 424 runs took 89 s on 4 workers, so the ADNI job is minutes on 30.
  - Reduced repeats, one world: in found .00 / .00 / .59 / .88 / 1.00 / 1.00 at the six strengths (s80 = .04), another
    box named .00–.03; noise linked to a box 1 of 32; age-only 1 of 48 pooled (at .08: 1 of 8); out seen at most .32,
    box 214 .50 at .16.
  - **Changed because of the first check (before the rules, and before any ADNI result):**
    - The age-only line was first per strength. With about 100 runs per strength, one false link in eight crossed the
      5% line, so a per-strength line would rule on noise. It is now pooled over strengths, with more repeats (age 64,
      null 192 per seed). Per-strength rates are described.
    - Resampling was first a bootstrap (with replacement). In the stand-in, the bootstrap added about one spurious
      box–cognition link per resample (0.45–1.3) where the full sample had none: repeated rows make Fisher z
      overconfident (the marginal false-positive rate rises from about .01 to about .07). Random 80% subsamples without
      replacement are honest samples. In the second check they add 0–0.15 per subsample.
  - **Second check:** how often an embedded link (box 224 → ADAS-13, among the correlated scores) comes back in 80%
    subsamples, by its true R², in two stand-in worlds. R² .03: .00–.20; .06: .30–.95; .10: .95–1.00; .16: 1.00. In one
    world the FAQ link is never found at any strength, because its direct and indirect paths (through ADAS-13) nearly
    cancel. So in this stand-in, "robust" (at least .70) corresponds to an embedded link of about R² .06–.10.
- **Expectation, before any ADNI result:**
  - R226a: s80 = .04, as in the stand-in (.02 if the real nodes are less entangled).
  - R226b: "specific". The stand-in's false-link rates are .02–.03, and stage 225's permutation null found no
    box–cognition link in 150 permuted graphs.
  - R226c: "seen only when stronger" for the left-out boxes as a whole. Box 214 is not seen below .16, since the graph's
    boxes are global and ventricular.
  - R226d: both links "robust", since stage 225 found both in all three seeds and with the global factor added. If so,
    by the second check each link is probably at least R² .06.
- **What follows.**
  - "Specific" and R226d "robust": stage 225's link stands. It is stated with s80 ("no other of the 32 boxes has a
    single direct link to a score of strength s80 or more"), with R226c's reading for the boxes left out, and with the
    note that real scores need a stronger link than s80.
  - "Not specific": stage 225's box links can be artefacts at the measured rate, and its row in section 8 is qualified.
  - "Fragile": the link depends on the sample, and the row says so.
- **Run.** One CPU-only Run:ai job (`burden-s226`, 32 CPUs), submitted only with the user's OK.
  - It reuses the cluster's stage225/ copy of score225.py and stage 225's score.json for the gate. Both are checked
    against the PC's copies first.
  - Only `score.json`, `rules.txt` and the log come back, each checked for a subject ID. score.json holds rates, counts,
    node names, box numbers and correlations. Nothing per subject.

#### Stage 226 built and stand-in tested (16 Dec 09:19, this session; waits for the user's OK to submit)

- **Files** (sha256, first 12): score226.py ced84a77793f; test_score226.py 9cb10c07b90e; noise226.py b654fc261bc6;
  noise226_boot.py 9a99166cc891; job_s226.sh d2d75fe807c8; submit_s226.sh 604f6a883ffb; wait_s226.sh ef204a8c5ddc.
- **`test_score226.log` passes:**
  - score226's copy of PC equals score225's on four graphs without the planted node (edges, marks and order);
  - a planted outcome's sample R² on its cause equals the strength exactly, and on a large sample it is independent
    of the cause's own parent and of a sibling given the cause;
  - on a known world (20 draws each): a box link at .16 is found every time (alone in 19), a box with a correlated
    neighbour is named right (the neighbour with it once), noise and age-only outcomes get no box link, and age is
    found;
  - each rule on either side of its line (R226b's pooled age line, R226c's pooling of box 214's runs, R226d's three
    verdicts);
  - end to end on stage 213's stand-in world (n = 112, few runs per condition), after score225 on the same world:
    gate G1 passes (the same 32 boxes; the graphs rebuilt edge for edge), the report is complete, no ID-like string
    appears and the rules print; a reference graph that differs stops the job at G1.
- **Dry run passes** (`DRY=1 bash submit_s226.sh`): stage 225's score.json and score225.py on the cluster equal the
  PC's; the codes, bank ids, stage 156's inputs and stage 115's wheels exist; no burden-s226 job or result exists.
- The ADNI job runs about 6,850 PC runs (in 2,304; out 2,520; age 1,152; null 576; subsamples 300), about 1 s
  each on the stand-in, so about 5–10 minutes on 30 CPUs after the nodes are rebuilt.
- **Submitted (16 Dec 09:23; the user: "Yes, submit").** The read-only checks passed; score226.py (ced84a77793f) and job_s226.sh (d2d75fe807c8) copied with checksums; `burden-s226` (CPU, 32 cores) running under `wait_s226.sh`. No ADNI data moved.

#### Stage 226 read (16 Dec 09:58, this session): specific but insensitive; box 224's links depend on the sample

- **Run.** Submitted 09:23 with the user's OK; done 09:50 (1,597 s; 6,552 planted runs and 300 subsamples). The watcher
  copied back `run/score.json`, `run/rules.txt` and `run/logs/` at 09:53; no subject ID in any of them.
  **G1 passes:** the same 32 boxes, the same 730 subjects, and stage 225's graphs rebuilt edge for edge in all three
  seeds.
- **Readings, by the rules as written:**
  - **R226a: "a box link of strength .16 or more is found in at least 80% of runs".** Found at .005 … .16:
    .00 [.00, .01], .00 [.00, .01], .10 [.07, .13], .30 [.26, .35], .69 [.64, .74], .98 [.96, .99] (384 runs each).
    The planted outcome's R² on its cause given age, sex and APOE4: .004, .008, .015, .030, .060, .122.
  - **R226b: "specific".** (i) Noise outcomes linked to a box in 1 of 576 runs (.00 [.00, .01]); to any node 4 of
    576. (ii) Age-only outcomes linked to a box in 10 of 1,152 runs pooled (.01 [.00, .02]); per strength .00–.03.
    (iii) At .16, another box named in 1 of 384 runs; at no strength more than 6 of 384 (.02).
  - **R226c: "not seen".** Out outcomes linked to any graph box at .005 … .16: .00, .00, .01, .03, .08,
    .24 [.20, .28] (420 runs each). s80 is the grid's top step, so the "seen only when stronger" branch (above
    2 × s80 = .32) could not be reached: here "not seen" means no left-out link up to .16 reaches 80%.
  - **R226d.** Box 224–ADAS-13 in .62 / .92 / .32 of the 100 subsamples (seeds 42 / 1 / 2): **"moderate"**. Box
    224–FAQ in .36 / .65 / .25: **"fragile"**.
- **Expectation against the result.** R226a wrong (.16, not .04). R226b right. R226c: the branch was wrong ("not
  seen", not "seen only when stronger"); box 214 not seen below .16 was right. R226d wrong (moderate and fragile, not
  both robust).
- **Described:**
  - **Detection depends on the box.** Boxes found in at least 80% of their 12 runs: 1 of 32 at .02, 4 at .04, 14 at
    .08, 31 at .16. At .04, 6 boxes are never found. Box 224 is among the easiest: .00, .00, .17, .83, 1.00, 1.00.
  - **The real pairs on the same scale** (R² given age, sex and APOE4, of 320 box–score pairs per seed). Box 224's
    pairs with FAQ, ADAS-13 and CDR-SB are the three largest in every seed:
    - FAQ .149 / .169 / .137;
    - ADAS-13 .141 / .165 / .127;
    - CDR-SB .137 / .154 / .121;
    - MMSE .105 / .119 / .100.

    Pairs at or above the planted level at .16 (.122): 3 / 3 / 2, all box 224's. At or above the level at .08
    (.060): 21 / 22 / 21. The next pairs after box 224's: box 028 (left lateral ventricle) with ADAS-13 .116 / .115 /
    .121 and FAQ .112 / .110 / .119; box 085 (left temporal horn) with ADAS-13 .093 / .122 / .109. None of these has an edge in
    stage 225's graph. The rules printout's "pairs at or above s80 (0.16): 0 of 320" compares these R² with s itself.
    On the matched scale above it is 2–3 per seed.
  - **Box 214 (left out).** Seen .00, .00, .04, .08, .33, .77 [.63, .87] (48 runs per strength). Its links go to box
    224 in 54 of 61 attachments, then box 085 (4), box 087, 128 and 028 (1 each). Box 224 is its best-correlated graph
    box in every seed (|r| .74 / .75 / .76). The 32 left-out boxes' best |r| with a graph box: median .59 (.07–.93).
  - Age-only outcomes link to age at .00, .01, .77, 1.00, 1.00, 1.00. In outcomes reach a clinical node in .00–.02
    of runs.
  - **Subsamples.** Mean box–cognition links per subsample 1.06 / 1.58 / 0.60. Besides box 224's two links, only
    box 028–ADAS-13 (.07, seed 42), box 028–FAQ (.01, .03) and box 224–CDR-SB (.01). In seed 2, at least 43% of
    subsamples have no box 224–cognition link.
  - **A likely plain reason for the weak detection (a fit, not measured).** PC tests a planted edge given the box's
    graph neighbours. If they predict the box at R² ρ², the partial correlation left is √s · √(1 − ρ²) / √(1 − sρ²).
    With ρ² ≈ .85 and n = 730, z is about 1.5, 2.1, 3.0 and 4.5 at .02, .04, .08 and .16. That predicts found rates of
    about .14, .32, .68 and 1.00, close to the curve above. The stand-in's nodes (R² .3–.6 from their parents) leave
    far more, hence its s80 of .04. The real R² of each box on its neighbours would need per-subject data on the
    cluster.
    The same reason fits R226d. Box 224's real pairs reach R² .13–.17 given tier 0, but come back like the stand-in's
    embedded R² ~.06 link. Most of their share is held by other boxes and by the other scores.
- **What follows (by the branches written before the result).** "Fragile" (FAQ): the link depends on the sample, and
  stage 225's row says so. No branch was written for "moderate" (ADAS-13). It is read as: it comes back in most
  subsamples in one seed and in half or fewer in the others. "Specific" means links of the noise or age kind are not
  the explanation.
  - **What "only box 224" means:**
    - It is not noise or age.
    - It does not rule out links from the other 31 boxes. A lone direct link is found reliably only at R² about .16
      (.12 given tier 0). About 20 box–score pairs per seed have R² .06–.12 given tier 0 and no edge.
    - It does not pin the region. A link from box 214, which is not in the graph, would show as box 224's link about
      70% of the time at .16.
    - Which scores box 224 links to depends on the sample.
  - **Stated plainly (described, not a rule):** of the 32 most stable boxes, box 224 carries the strongest link to
    cognition (R² .13–.17 given age, sex and APOE4). PC singles it out in the full sample. But its edges to particular
    scores depend on the sample, and it may stand for medial temporal change in boxes outside the graph.
