# Stage 225: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 225: on ADNI, do the per-box codes' most stable shared directions connect to cognition in a causal graph, beyond chance and the same across seeds? (no training; one CPU job; rules written 15 Dec 22:31, before any of its code and before any result; after stage 221 the user chose "Top shared directions" for turning each box's block into graph nodes)

- **Why.** Stage 221: every box's T1 and FLAIR codes share a part, the same across seeds (block R² .754), but no box
  has a small label-free width (median 25 shared directions; 94% of boxes "wider than 8"). PC cannot run on about
  6,000 units at n = 1,019, so each box gives one node: its first shared direction. Taking one direction is a choice,
  not something the theory identifies; the rules say so wherever a result is stated.
- **Nodes from the images (no labels):**
  - per box and seed, stage 221's shared part, recomputed with the same call (`adni_width.unseen_variates` on the
    160,000-step codes, generator seed 0), and its **first direction** (the highest held-out T1–FLAIR agreement),
    T1 view, every bank subject;
  - **which boxes:** for each box, the first directions' absolute correlation between each pair of seeds on the
    held-out subjects, averaged over the three pairs. The **32 boxes** with the highest average are the nodes, the same
    32 in every seed. Each node's sign is set to agree with seed 42 (signs do not change PC's result).
- **Clinical nodes, in tiers** (from stage 156's work folder; its 1,019 subjects):
  - tier 0, nothing may point into them: age, sex, APOE4;
  - tier 1, with the 32 box nodes and unordered among them: ptau217, ab42_40, nfl, gfap, csf_abeta42, csf_ptau,
    csf_tau, tau_meta_temporal, tau_entorhinal;
  - tier 2, nothing in tier 2 may point into tiers 0 or 1: mmse, adas13, cdrsb, faq, moca, ravlt_immediate,
    ravlt_delayed, logical_memory_delayed, animal_fluency, trails_b;
  - a clinical variable is kept when observed in at least 70% of the 1,019 subjects. The graph uses the subjects who
    have every kept variable. If fewer than 500 remain, the least observed kept clinical variable is dropped, repeatedly,
    until at least 500 remain. Diagnosis (impaired, ad) and gds are left out of the graph (binary, or not cognition).
- **PC:** causal-learn's `pc`, Fisher z test, α .01, stable, with the tiers as background knowledge; one graph per
  seed.
- **Null:** 50 permutations per seed that shuffle the subjects of all 32 box nodes together. This keeps the box-to-box
  structure and breaks every box-to-clinical link. Each permuted graph is found the same way.
- **Rule R225:**
  - **(a) beyond chance:** a seed passes when its number of box–cognition adjacencies (an edge between a box node and
    a tier-2 node, either orientation) exceeds the 95th percentile of its 50 permuted graphs. (a) holds in 2 or 3
    seeds.
  - **(b) the same across seeds:** of the box–cognition adjacencies found in any seed, at least half are found in at
    least two seeds (a box is the same box in every seed).
  - Verdict: both, **"a stable box-to-cognition graph"**; (a) only, **"edges, not stable"**; otherwise **"no
    box-to-cognition graph"**.
- **Expectation, before any result:** (a) holds (atrophy tracks cognition in ADNI, even after age); (b) is uncertain,
  because neighbouring boxes are correlated and PC picks among near-equal neighbours.
- **The plain explanation to check (described):** one global atrophy factor could make many boxes look linked to
  cognition. The graphs are found again with a 33rd tier-1 node: the first principal component of all 256 boxes'
  first directions (label-free). Reported: how many box–cognition adjacencies remain.
- **Described:** the edges among tiers 1 and 2 (box to biomarker, biomarker to cognition), the orientations PC can
  give, the subjects used and the variables dropped; each node's acquisition R²; each selected box named by stage 221's
  method (cross-validated R² of its first direction for every FreeSurfer measure and own part, age and sex); the box
  nodes' cross-seed correlations.
- **What follows.** "Stable": the boxes adjacent to cognition, named, are the paper's causal-discovery result on real
  data, stated as one chosen direction per box. "Not stable" or "none": the per-box route gives no reliable graph, and
  the write-up says so.
- **Run.** One CPU-only Run:ai job, submitted only with the user's OK. Only `score.json`, `rules.txt` and the log come
  back, each checked for a subject ID; the per-subject nodes stay on the cluster.

#### Stage 225 built and stand-in tested (15 Dec 22:39, this session; the user: "go ahead"; waits for the user's OK to submit)

- **Files** (sha256, first 12): score225.py f23176914239;test_score225.py ce54140ae296;job_s225.sh 824d51827be8;submit_s225.sh 602f546b378c;wait_s225.sh 6b139fe5363a;
- **`test_score225.log` passes:**
  - the clinical table drops by coverage, then the least observed until enough complete cases remain;
  - the tiered PC finds a planted box → MMSE edge and orients it away from cognition, leaves an unrelated box out and
    points nothing into age; the permutation null finds none (0 in 10) against the truth's 1;
  - the first shared direction holds a planted shared latent (held-out agreement 1.00, R² 1.00), and is absent when
    nothing is shared;
  - R225's verdict on either side of its lines; end to end on stage 213's stand-ins (n = 112, 5 permutations); damaged
    codes stop the job.
- **On the cluster:** causal-learn installs offline from stage 115's wheels (the image lacks it). The job reuses the
  cluster's stage221/ copies of score221.py and the width code, which the submit script checks against the PC's.
- **Submitted (15 Dec 22:40; the user: "Check and submit").** The read-only checks passed; score225.py (f23176914239) and job_s225.sh (824d51827be8) copied with checksums; `burden-s225` (CPU, 32 cores) running under `wait_s225.sh`. No ADNI data moved.

#### Stage 225 result (scored on the cluster, about 3 minutes; copied back 15 Dec 22:45; read 15 Dec 22:45, this session)

- **R225: "a stable box-to-cognition graph", by the letter, and a very sparse one.** In every seed exactly two
  box–cognition adjacencies, the same two: **box 224 – ADAS-13 and box 224 – FAQ**. The permuted graphs found none
  (median 0, 95th percentile 0, in all three seeds), so (a) holds in 3 of 3 seeds; (b) 100% of the adjacencies are
  found in two or more seeds.
- **Box 224**: its first direction tracks the right inferior lateral ventricle (temporal horn): own part R² .21, raw
  measure .65, age .18. It is the box stage 221 found reading the MTL own parts best (.18). Its first direction agrees
  across seeds at r .97–.98.
- **The global atrophy check:** with the first principal component of all 256 boxes added, both adjacencies remain in
  every seed, and the global node is adjacent to no cognitive score.
- **Orientation:** box 224 → ADAS-13 and → FAQ is set by the tiers (cognition may not point into the images), not
  learned from the data. The data give the adjacency only.
- **The clinical side:** every biomarker was left out by the 70% coverage rule (plasma 42%, CSF 28%, tau PET 50%).
  The graph has age, sex, APOE4 and the ten cognitive scores, on 730 of 1,019 subjects (complete cases).
- **The 32 boxes chosen by stability** (first direction's cross-seed |r| ≥ .973; median over all boxes .956) are
  mostly global (head size and supratentorial volume, 18 boxes) and ventricular (13). Medial temporal boxes such as
  214 are not among them. Other edges found in two or more seeds: age → boxes 070 and 085 (third and left temporal-horn
  ventricle), sex → boxes 019 and 101 (head size).
- **Plain reading:** among the image directions that are most reproducible across seeds, the right temporal horn's
  size is the one linked to cognition (ADAS-13, FAQ) after conditioning on age, sex, APOE4, the other boxes and the
  other scores. This is a known atrophy marker. The graph is a conditional-independence result under PC's assumptions
  (no hidden common cause, linear Gaussian), for one chosen direction per box, without biomarkers.

#### Amendment A1 (15 Dec 23:02, after the 70% result, before any 40% result; the user asked "what is the 70% coverage rule?", then said "yes let's do that" to running a 40% cut as a separate result)

- The 70% result above stands as stage 225's reading. A1 adds a second run, `score_cov40.json`, with every other
  rule unchanged (the same 32 boxes, tiers, PC, null, R225):
  - a clinical variable is kept when observed in at least **40%** of the 1,019 subjects (so the plasma markers, 42%,
    and tau PET, 50%, come in; CSF, 28%, stays out);
  - the complete-case floor is **300** subjects (was 500);
  - below the floor, the kept clinical variable whose removal **adds the most complete cases** is dropped, repeatedly
    (was: the least observed), so that plasma and tau PET, measured on partly different subjects, are judged by what
    they cost rather than by coverage alone. Age and sex are never dropped.
  - *Corrected the same evening, before any 40% result, after the stand-in test showed the flaw:* markers measured
    together (the four plasma markers, the two tau PET measures, the three CSF ones) are missing for the same subjects,
    so dropping one at a time never adds a case. The removal unit is therefore a **panel**: the kept clinical variables
    missing for exactly the same subjects. Below the floor, the panel whose removal adds the most complete cases goes
    (a tie: the less observed panel). So if plasma and tau PET together fall under 300 subjects, whichever panel costs
    more subjects is dropped, which may be plasma.
- Reported beside R225: the biomarkers kept, the subjects used, and every edge between a box or a cognitive score
  and a biomarker, with the seeds it is found in.
- The 40% graph uses fewer subjects, so it can find fewer edges than the 70% one; the two are read side by side, not
  as a replacement.
- **A1 built and stand-in tested (15 Dec 23:09).** Files: score225_a1.py d70301e2c722;test_score225_a1.py 0ab4bbf995db;job_s225_a1.sh d8910fef02e9;submit_s225_a1.sh 66389734715b;wait_s225_a1.sh a0ecaee6878f; `test_score225_a1.log` passes: the panel rule drops the
  panel whose removal adds the most cases and keeps both when the floor allows; CSF stays out at 40%; end to end on the
  stand-ins with the biomarker edges reported. score225.py and the 70% result are untouched.
- **A1 submitted (15 Dec 23:10; the user: "yes let's do that").** Checks passed; score225_a1.py (d70301e2c722) and job_s225_a1.sh (d8910fef02e9) copied with checksums; `burden-s225a1` under `wait_s225_a1.sh`.

#### A1 result: 40% coverage (copied back 15 Dec 23:15; read 15 Dec 23:15, this session)

- **Both biomarker panels kept** (plasma pTau217, Aβ42/40, NfL, GFAP; tau PET meta-temporal and entorhinal); CSF
  out (28%). Complete cases: **303** of 1,019, just above the floor, so no panel was dropped.
- **R225 on this graph: "no box-to-cognition graph".** Box 224 – FAQ in seed 1 only; nothing in seeds 42 and 2;
  the permuted graphs found none. The two box 224 adjacencies of the 70% graph (730 subjects) do not hold here.
- **Biomarker edges, the same in all three seeds:** APOE4 – Aβ42/40 – pTau217 – tau PET (meta-temporal) – tau PET
  (entorhinal); pTau217 – NfL, pTau217 – GFAP, GFAP – NfL; age – NfL. No biomarker is adjacent to any box or any
  cognitive score.
- **Reading:** the biomarkers form the known amyloid → p-tau → tau PET chain, separate from the images. Two
  explanations for losing box 224's link cannot be told apart from this run: fewer subjects (303 against 730, so less
  power to keep a weak edge), or the biomarkers accounting for it. Running the 70% graph on the same 303 subjects
  without the biomarkers would separate them (not run; the user decides).

#### Amendment A2 (16 Dec 07:46, before any A2 result; the user said "Yes" to separating power from explaining-away)

- A third run, `score_same303.json`: the 70% graph's variables (age, sex, APOE4 and the ten cognitive scores, no
  biomarkers) on exactly A1's subjects (complete on A1's variables, 303). Every other rule unchanged (the same 32
  boxes, tiers, PC, null, R225).
- **Reading, fixed now:** box 224's two adjacencies (ADAS-13, FAQ) found in at least two seeds here → the 70% graph's
  link survives on these subjects, so A1 lost it because the biomarkers account for it (explaining-away). Not found
  (fewer than two seeds) → the smaller sample alone loses it (power), and A1 says nothing about the biomarkers'
  role in it.
- **A2 built and stand-in tested (16 Dec 11:47).** Files: score225_a2.py 4efa68629a64;test_score225_a2.py 5147859db2be;job_s225_a2.sh c62ec5729369;submit_s225_a2.sh 817cd48efe12;wait_s225_a2.sh ca66d7775a64; `test_score225_a2.log` passes (A1's subjects, no biomarker node kept, end to end on the stand-ins).
- **A2 submitted (16 Dec 11:48; the user: "okay yes").** Checks passed; score225_a2.py (4efa68629a64) and job_s225_a2.sh (c62ec5729369) copied with checksums; `burden-s225a2` under `wait_s225_a2.sh`. (job_s225_a2.sh's header comment still describes A1; it runs with --no-biomarkers.)

#### Amendment A3 (16 Dec 11:50, before any A3 result; the user asked "what about running causal discovery with KCI instead of fisher z?", then said "okay yes" to RCIT plus rank-transformed Fisher z)

- **Why.** Fisher z sees only linear dependence between roughly normal variables. MMSE has a ceiling, FAQ and CDR-SB
  pile up at zero, sex and APOE4 are binary, and a box's link to cognition may be a curve. Full KCI would take about
  10 hours for the design (timed: 0.5 s per test at 730 subjects), so two cheaper tests are used.
- **Four more graphs**, every other rule unchanged (the same 32 boxes, tiers, α .01, 50 shuffles per seed, the global
  check, R225):
  - the 70% graph (730 subjects, no biomarkers) and A1's 40% graph (303 subjects, plasma and tau PET), each with
  - **RCIT**, causal-learn's randomized kernel conditional independence test (default settings), and
  - **rank-transformed Fisher z**: every variable replaced by the normal scores of its ranks, then Fisher z (handles
    skew, ceilings and one-directional curves, not U-shapes).
  - Files: `score_{70,40}_{rcit,rankz}.json`.
- **Read beside Fisher z:** R225's verdict per graph and test; box–cognition adjacencies; the share of Fisher z's
  adjacencies each test also finds, and the reverse.
- **Power caveat, checked before the result (on the PC, no ADNI):** in a timing run on a planted 45-node graph (about
  86 true edges, some nonlinear) at n = 730, Fisher z found 91 adjacencies and RCIT 26. So RCIT can miss most real
  edges at this size, and "no edge" under RCIT is weak evidence. The stand-in test measures each test's recall and
  precision on a planted graph at n = 730 and 303. These numbers are reported with the result.

#### A2 result: the 70% graph's variables on A1's 303 subjects (copied back 16 Dec 11:53; read 16 Dec 11:53, this session)

- Box 224 – FAQ in seed 1 only; nothing in seeds 42 and 2; R225 "no box-to-cognition graph", the same as A1.
- **Reading, as fixed before the result: power.** Without the biomarkers, on the same 303 subjects, box 224's links do
  not survive either, so the smaller sample alone loses them. A1 says nothing about the biomarkers' role in box
  224's link to cognition. The edge is real at 730 subjects (in all three seeds, null 0) but too weak to keep at 303.
- **A3 built and stand-in tested (16 Dec 12:01).** Files: score225_a3.py 45fb3fbc4014;test_score225_a3.py 573d0e51b0b5;job_s225_a3.sh a5e7d6abc297;submit_s225_a3.sh 59c3a64e9d49;wait_s225_a3.sh 46d72da6a4d5; `test_score225_a3.log` passes (rank_normal; end to end with
  RCIT and with rank Fisher z on the stand-ins).
- **Power on the planted 45-node graph (44 monotone, 42 U-shaped edges), before any A3 result:**

  | n | test | recall, monotone | recall, U-shaped | precision | adjacencies |
  |---|---|---|---|---|---|
  | 730 | Fisher z | .48 | .48 | .51 | 80 |
  | 730 | rank Fisher z | .68 | .00 | .77 | 39 |
  | 730 | RCIT | .43 | .12 | .96 | 25 |
  | 303 | Fisher z | .70 | .14 | .82 | 45 |
  | 303 | rank Fisher z | .91 | .00 | .95 | 42 |
  | 303 | RCIT | .57 | .02 | .96 | 27 |

  Reading for A3: an edge RCIT finds is very likely real (precision .96), but it misses about half the true edges,
  so an edge it does not find is weak evidence. Rank Fisher z finds monotone edges best and never U-shaped ones. Plain
  Fisher z on nonlinear data finds many adjacencies, about half of them wrong at n = 730.
- **A3 submitted (16 Dec 12:04; the user: "Check and submit").** Checks passed; score225_a3.py (45fb3fbc4014) and job_s225_a3.sh (a5e7d6abc297) copied with checksums; `burden-s225a3` under `wait_s225_a3.sh`.

#### A3 result: RCIT and rank Fisher z on the 70% and 40% graphs (copied back 16 Dec 15:16; read 16 Dec 15:18, this session)

| graph | test | R225 | box–cognition adjacencies (seeds) | Fisher z's adjacencies also found | this test's also in Fisher z |
|---|---|---|---|---|---|
| 70% (730) | RCIT | no box-to-cognition graph | none | 64–68% | 96–100% |
| 70% (730) | rank Fisher z | a stable box-to-cognition graph | box 085 – ADAS-13 (1, 2) | 86–92% | 82–87% |
| 40% (303) | RCIT | no box-to-cognition graph | none | 54–63% | 94–95% |
| 40% (303) | rank Fisher z | a stable box-to-cognition graph | box 224 – FAQ (42, 2) | 86–97% | 85–86% |

- Box 085 is the left temporal horn (its own part reads the left inferior lateral ventricle, raw measure .61; NfL
  .19, ADAS-13 .14), the left-side partner of box 224 (right temporal horn). No shuffled graph had a box–cognition
  adjacency (null 95th 0 everywhere). Biomarkers: the same chain as A1 under both tests; one box–biomarker edge, box
  028 – NfL, rank Fisher z, seed 42 only.
- **Reading, beside Fisher z and the power table.** The temporal-horn link to cognition survives the rank transform.
  At 730 subjects it moves from the right horn (box 224) to the left (box 085), which stage 229 found share it. At 303
  subjects rank Fisher z keeps box 224 – FAQ in two seeds where plain Fisher z kept it in one; FAQ piles up at zero, so
  a test on ranks fits it better. RCIT finds no box–cognition link in any graph. But in the planted check it found only
  43–57% of monotone edges (precision .96), and its adjacencies are almost all Fisher z's, so its silence is weak
  evidence against the link. No test shows a U-shaped box–cognition link that Fisher z missed.
