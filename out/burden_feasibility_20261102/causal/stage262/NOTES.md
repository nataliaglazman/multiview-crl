# Stage 262: does E512's held-out TwoNN width keep rising as new people are added?

Claimed 18 Dec 12:32 (desktop session 6abc8f08). The user asked "can we run twonn on the whole amigo test set?", then
"Write the rules". Rules written 18 Dec 12:34, before any code, export or result of this stage.

## Question

ADNI's held-out TwoNN width is "at most about 15 at 2 mm (maybe nearer 10)" (stage 244, finding 9 and A1). That was
read on only 396 held-out people. With that few, TwoNN may run out of people before it runs out of dimensions.

- **People:** stage 246's extra bank holds 1,565 AMIGO people with a T1 and a 3D FLAIR, preprocessed by the bank's
  route (ADNI 98, SABRE 722, EPAD 448, PREVENT-AD 230, POPPY 67). E512 (stage 251) trained on ADNI's 1,121 training
  people only, so with ADNI's 396 held-out people that makes **1,961 people E512 never saw**.
- **The question:** does E512's held-out TwoNN rise as the number of people grows from 250 to 1,961 (then "about 15"
  was the number of people talking), or does it level off (then the width is about what it reads)?
- **What it is for:** the paper's construction needs |C| only for the chart (HANDOFF section 5). If this reads a
  width, it is the chart's width on ADNI. If it cannot, the paper says |C| cannot be measured at ADNI's size.

## Data

- E512 = `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{42,1,2}` (stage 251), loaded by stage 228's
  `export228.load`, pool recalibrated on the bank's clean training images, eval mode: its export's path.
- Codes for every row of the bank (1,552) and of the extra bank (1,565), both views, on the cluster only
  (`adni/stage262/codes/`). Each row's cohort as stage 246's cohort readability reads it. Nothing per person comes
  back to the PC.
- **Route (stage 107's, as stages 242 and 244 used it):** each view standardized on the kept training people
  (adni_purepy's 1,016 same-visit training subjects of the bank), m the views' mean, e half their difference.
  TwoNN = stage 107's `twonn` ((n − 1) / Σ log(r2/r1), no discard) on m.
- **New people:** ADNI's 396 kept held-out subjects plus the extra bank's 1,565 rows (1,961). The extra bank's
  people are all same-session T1 + FLAIR by construction.

## Measures (all aggregates)

- **T(n):** TwoNN of m on n new people drawn at random from the 1,961, for n = 250, 500, 1,000 (50 draws each, seed
  262; the median of the draws) and n = 1,961 (all). Per seed; each value is the median over the three seeds.
- **G = T(1,961) − T(500):** how much the reading still rises over the last fourfold increase in people.
- **Each cohort apart:** T within ADNI (396 + 98 = 494), SABRE (722), EPAD (448) and PREVENT-AD (230) at n = 200
  (50 draws each); the SABRE curve at n = 250, 500 and 722; the ADNI curve at 250 and 494. POPPY (67) is described
  only.
- **The noise:** E512's held-out noise ratio ν and PR(e) (stage 244's statistics) on the 1,961, and per cohort.

## Positive control (synthetic only, run first in the same job: it needs two of the job's numbers)

- Worlds of known width D = 10, 15, 20, 30 and 45. Each has 1,016 fitting subjects plus 1,961 read ones, 512 units
  and 20 worlds per D.
- Two generator families: stage 108's sine maps (noise244's generator) and stage 221's tanh worlds.
- The disagreement is stage 244's F type (independent noise in r random directions), with two settings taken from the
  job's E512 measurements: ν (the seeds' median) and r, chosen so the worlds' PR(e) matches E512's measured PR(e).
  The rule is fixed here, so taking the two numbers from the job leaves nothing to choose after the curve is seen.
- The same T(n) and G as for ADNI, read the same way.

## Rules (fixed before results)

- **Gate C, can the curve read a width at all?** It passes if both hold in both families:
  - T(1,961) rises with D: the worlds' medians are in order for D = 10, 15, 20, 30, 45;
  - the D = 15 and D = 30 worlds separate on G: their 95% ranges over the 20 worlds do not overlap.
  - If gate C fails: **R262 = unmeasured at this number of people**, and the curve is described.
- **R262, if gate C passes**, comparing E512's (T(1,961), G) with the worlds:
  - **The ceiling:** G is above the 97.5th percentile of the D = 15 worlds' G in both families. "About 15" was the
    number of people. The width is described as the D values whose worlds' 95% ranges contain both of E512's numbers
    (the union over families). It is "above 45" if no world reaches them.
  - **About 15 stands:** G lies within the D = 15 worlds' 95% range, and T(1,961) within the 95% range of a D = 10,
    15 or 20 world, in both families.
  - **Unclear:** anything else (described).
- **Rule K, are the cohorts adding width?** Compare T at n = 200 on a draw from all 1,961 with the mean of the four
  cohorts' own T at n = 200.
  - **Cohorts add:** the pooled T is higher by at least 2 (about the spread of stage 244's three c512 seeds at one
    width, 14.3–16.4).
    Then the pooled curve's rise is labelled cohort-raised. R262 is then read from the SABRE curve alone (n = 250,
    500, 722, with G_S = T_S(722) − T_S(250)), against worlds read at the same n, by the same rule and gate.
  - **Cohorts do not add:** otherwise.

## Gates

- **G (the route):** the job's held-out TwoNN of m for stage 150's c512 exports reproduces stage 244's within 1e-6:
  s42 15.3623, s1 16.4415, s2 14.2625 (`causal/stage244/run/score.json`).
- **X (the export):** the job's recomputed E512 codes for the bank's 1,552 people match stage 251's exports, per view
  and unit: correlation at least .999 and RMS difference at most .01 of the unit's SD (stage 260's A1). The job runs
  on the CPU and stage 251 exported on V100s.
- **T:** all three seeds pass X. If any gate fails, nothing is read.

## Plain explanations (named first)

- **The number of people:** this is the point of the stage.
- **Cohorts and scanners:** both scans of a session share their scanner, so the code keeps cohort differences as
  content. Stage 246 read the cohort from codes at .55 (chance .20). Rule K is the guard.
- **A wider population:** SABRE is older and multi-ethnic; EPAD and PREVENT-AD are mostly unimpaired. A mixed
  population genuinely varies in more ways. Rule K separates this only partly: within one cohort, population and
  scanner go together.
- **Noisier codes away from ADNI:** E512's pool is recalibrated on ADNI's images, so AMIGO codes may be noisier, and
  TwoNN can read noise. ν per cohort is described; the worlds take the pooled ν.
- **Noise shape:** ADNI's disagreement is not even noise (stage 244). The F worlds sized by PR(e) are the closest
  model so far; the generator family can bias widths (stage 239). Hence two families, and gate C in both.

## Expectations (written before results)

- T rises with n: G about +2 to +4. Within-cohort T at 200 is 1–2 below pooled, so rule K reads "do not add".
- Gate C is uncertain. Stage 239 found eight times more synthetic people did not let curve matching read widths of 6
  or more per box. Unmeasured and the ceiling are about equally likely; "about 15 stands" is the least likely.

## Runs

- **One CPU job, `burden-s262`** (16 cores, 64G; not h1–h3). It exports E512's three seeds for both banks (gate X),
  scores gate G, the curves, the cohorts and the noise, then runs the worlds. It writes `adni/stage262/score.json`
  (aggregates). Needs the user's OK before submission. The PC reads the rules from the copied score.
- **Before asking:** the scorer's tests, including a stand-in world of known D through the whole path, an export
  check on stage 251's stand-in, and a dry run.

## Built (18 Dec 16:05; dry run passed, not submitted: needs the user's OK)

- **Files:**
  - `export262.py` (772bdccdbd4d): E512's codes for the bank and the extra bank, with gate X.
  - `score262.py` (8a2af2876a8e): the route, the measures, the worlds, the gates and the rules.
  - `test_score262.py` (fa13ea597dd6), `check_export262.sh` (f693479ff36b).
  - `job_s262.sh` (e90c8935e201), `wait_s262.sh` (b19bfeb742c6), `submit_s262.sh` (74192fb12e25).
- **What the rules left open, fixed now (before any result):**
  - r is the value whose pilot world (D = 15, world 0, each family) has PR(e) nearest E512's seed median, found by
    bisection over 1–512.
  - Worlds cycle through noise242's four law and phase conditions (sine) or stage 239's curvatures 1, 2 and 4 (tanh)
    by world index.
  - Every draw of n from a pool uses seed (262, pool size, n), so each seed and world sees the same draws.
  - For rule K's SABRE route, the worlds are also read at n = SABRE's size (50 draws).
  - The worlds run after E512's measurements in the same job, because they take ν and r from them.
- **Checks:**
  - 16 tests. The copies give their originals' values exactly: noise242's standardize and m_e, noise244's F views
    and matched, stage 221's tanh map, and stage 244's route on a stand-in export.
  - A stand-in of known width (a D = 10 sine world) runs through the whole path and reads nearest the D = 10 worlds.
    No ID-shaped text appears in the score.
  - The export check passes on stage 251's stand-in: gate X holds, the codes equal its export exactly, code_extra
    equals code_train, and a second call refuses (`check_export262.txt`).
  - The dry run passes: the cluster's code is the PC's, the inputs are present, and nothing has run.
- **Cost:** one world at full size (2,977 rows, 512 units) takes about 4.5 s on four threads, so the 200 worlds take
  minutes. The three CPU exports (about 3,100 people, two views) take most of the job.

## Submitted (18 Dec 16:42; the user: "Submit both")

- `burden-s262` (CPU, 16 cores) runs on dgx1-a, not an excluded node. Both import checks passed: stage 228's warm.py
  and export228.py for the export, stage 244's score244.py and stage 107's adni_purepy.py for the scorer.
- `wait_s262.sh` (PID 2831482, log `wait.log`) copies the aggregates back and reads the rules into `rules.txt`.

## Read (18 Dec 17:01; the job ran 16:42–16:56 and the watcher wrote `rules.txt` at 16:57)

- **Gates pass.**
  - G: c512's held-out TwoNN reproduces stage 244's exactly (s42 15.3623, s1 16.4415, s2 14.2625).
  - X: the CPU codes match stage 251's exports in all three seeds (smallest correlation 1.000000, largest RMS
    0.00000 of the SD).
  - T passes.
- **Rule K: the cohorts do not add.** Pooled T(200) is 27.69 against the four cohorts' mean of 25.98 (+1.71, under
  the margin of 2): ADNI 27.91, SABRE 18.03, EPAD 28.77, PREVENT-AD 29.22.
- **Gate C fails in both families.**
  - T(1,961) orders the widths. For D = 10, 15, 20, 30 and 45: sine 21.0, 26.1, 31.7, 42.4, 56.1; tanh 22.7, 26.9,
    30.7, 35.6, 39.9.
  - The rise G does not separate D = 15 from D = 30. The 95% ranges for D = 15 and D = 30 overlap: sine [−0.34,
    +3.09] and [−0.09, +3.20]; tanh [+0.61, +2.48] and [+1.44, +3.88].
- **R262: unmeasured at this number of people.** At E512's noise (ν .230, PR(e) 62; r 65 for sine, 64 for tanh),
  every world's TwoNN still rises by about +1.3 to +2.6 between 500 and 1,961 people, whatever its width. So the
  rise cannot tell 15 from 30, as gate C requires.
- **Described.**
  - E512's curve falls: T(250) 27.73, T(500) 23.60, T(1,000) 9.59, T(1,961) 5.54 (G −18.06). The three seeds agree
    (T(1,961) 5.51, 6.44, 5.54). No world falls.
  - T on all of each cohort: ADNI 19.72 (494 people), EPAD 31.39 (448), PREVENT-AD 29.06 (230), SABRE 2.93 (722;
    16.33 at 250, 4.41 at 500), POPPY 1.54 (67).
  - ν per cohort .186–.266 (SABRE highest); PR(e) 29–71.
- **Expectations.** "T rises with n, G +2 to +4": wrong, it falls. Rule K "do not add": right. Gate C was uncertain,
  with unmeasured and the ceiling about equally likely: unmeasured.
- **Plain explanation for the fall (post hoc, not tested): near-duplicate rows.**
  - TwoNN floors distances at 1e-12. So a few pairs of nearly identical codes each add log(r2/r1), up to ~27, and
    pull T down. The more people are drawn, the more such pairs are drawn together. SABRE's and POPPY's collapse
    points this way.
  - The manifest shows one session per subject in every cohort, counted on the cluster (distinct subjects: ADNI 98,
    EPAD 448, POPPY 67, PREVENT-AD 230, SABRE 722). Any near-duplicates would be the same scan or person under two
    IDs, or failed images that look alike.
  - Unchecked: it needs the codes (no numpy on the head node), so a Run:ai job and the user's OK.
- **What it means.** As the rules say, |C| cannot be read from TwoNN's curve with up to ~2,000 people at ADNI's
  noise level. The fall itself is a data question about the extra bank. It may matter beyond this stage, because
  stage 246 read the cohort from these codes; a reader can find a near-twin in the other fold.

## Check D: near-duplicate rows (post hoc; definitions written 18 Dec 17:05, before any code or result of the check)

The user: "Run the check", on whether near-duplicate rows explain E512's falling curve. R262 stands whatever this
finds. The check is described, with one reading line fixed here.

- **Pool:** the stage's 1,961 new people (ADNI's 396 kept held-out subjects and the extra bank's 1,565 rows), with m
  from the stage's route, per seed.
- **D1, exact copies:** the SHA-256 of each pool row's T1 array and FLAIR array, as the banks store them
  (`bank_n4_96` val and test, and the extra bank). Counted: groups of byte-identical T1, of FLAIR and of both, by
  cohort.
- **D2, close rows:** a row is close if its second-nearest neighbour in m is at least twice as far as its nearest
  (r2/r1 ≥ 2, with TwoNN's 1e-12 floor).
  - Counted per cohort and seed: close rows, how many sit in mutual nearest-neighbour pairs, the share of TwoNN's sum
    Σ log(r2/r1) they carry, and the count at r2/r1 ≥ 10.
  - The expected count when there are no duplicates: the same counts in each family's D = 15 world 0 at the stage's
    noise (ν and r from `score.json`).
  - The close pairs (a close row and its nearest neighbour) found in all three seeds are counted.
- **D3, the pairs' images:** for seed 42's close pairs, the correlation of the two rows' T1 arrays and of their FLAIR
  arrays, over voxels non-zero in either. The same for 300 random pool rows (seed 262) and their nearest neighbour in
  m. Described: the median and range of each.
- **D4, the curve without them:** link each close row to its nearest neighbour, and link rows that share a T1 or a
  FLAIR hash. Keep the first row (in pool order) of each linked group and redo the stage's T(n) (n = 250, 500, 1,000
  and all). G_D = T(all) − T(500) on that pool. Per seed (its own close rows); the seed median.
- **Reading:**
  - "Near-duplicates explain the fall" if G_D ≥ 0 and the close pairs' median T1 correlation is above the 95th
    percentile of the random nearest-neighbour pairs.
  - "Partly" if exactly one of the two holds.
  - "Not near-duplicates" if neither holds.
- **Run:** one CPU job, `burden-s262-d` (8 cores, 32G; not h1–h3), aggregates only (`adni/stage262/dupcheck.json`).
  The user's "Run the check" covers it.

## Read: check D (18 Dec 17:12; the job ran 17:08–17:09 on dgx1-a and the watcher wrote `dupcheck.txt` at 17:11)

- **Reading: near-duplicates explain the fall.** Both conditions hold:
  - G_D is +2.13 (seeds +2.13, +2.54, +2.00), at or above 0;
  - all 19 close pairs' T1 correlation (median .939) is above the random nearest-neighbour pairs' 95th percentile
    (.636).
- **D1:** 5 groups of byte-identical scans (T1 and FLAIR alike), 10 rows: 4 groups in SABRE, 1 in POPPY. The same
  scan is stored under two subject IDs.
- **D2:** 38 close rows in 19 mutual pairs, the same pairs in all three seeds; 14 rows are at r2/r1 ≥ 10.
  - They are 2% of the pool but carry 83.5% of TwoNN's sum. The no-duplicate worlds have none.
  - By cohort: SABRE 28 rows (14 pairs), ADNI 6 (3), POPPY 4 (2), EPAD 0, PREVENT-AD 0. Every pair lies within one
    cohort.
- **D3:** the close pairs' image correlation is T1 .939 [.841, 1.000] and FLAIR .942 [.831, 1.000] (median and
  range). For random nearest-neighbour pairs it is T1 .534 (5–95% .382–.636) and FLAIR .404 (.255–.516).
  - Five pairs are at ≥ .999: the exact copies.
  - The other 14 (.84–.99) look like the same person scanned twice under two IDs. This was not checked against any
    record.
- **D4:** with one row of each pair removed (19 rows), the curve rises like the worlds' curves: T 28.6 at 250, 30.4
  at 500, 32.3 at 1,000 and 32.5 at all 1,942 (G_D +2.13; seed medians). The worlds' G is +1.3 to +2.6 at every
  width, so R262's "unmeasured" stands: the rise cannot tell widths apart.
- **Described, post hoc:** the cleaned T at 1,942 people (32.5) sits inside the D = 20 worlds' 95% range in both
  families (sine [27.5, 36.4], tanh [28.7, 33.8]) and above the D = 15 worlds' (sine [23.6, 28.8], tanh [25.9,
  29.0]). Matching by level was not a rule. Levels depend on the generator family (stage 239; the families split at
  D = 45, 56 against 40) and on the noise model.
- **Beyond this stage:**
  - The extra bank holds at least 16 duplicate pairs (SABRE 14, POPPY 2; 32 of its 1,565 rows). Any later use of it
    should drop one row of each pair.
  - The 3 ADNI pairs may lie in ADNI's held-out set, between it and AMIGO's 98 ADNI rows, or among those rows. This
    check does not say which.
  - Stage 246's cohort reading is unlikely to move much (2% of rows), but it was not rechecked.

## Check O: AMIGO's ADNI rows against ADNI's own people (post hoc; definitions written 18 Dec 17:15, before any code or result of the check)

The user: "Run that check": where check D's 3 ADNI pairs sit, and whether AMIGO's 98 ADNI rows overlap ADNI's own
people. Stage 246 already dropped AMIGO's ADNI people whose roster number is in the bank's manifest (its gate P,
`adni_in_manifest` 0), so O1 retests that rule against E512's own bank.

- **O1, by ID:** each AMIGO ADNI row's roster number (the extra manifest's `rid`) against the roster numbers of
  `bank_n4_96`'s 1,552 people (the number after `_S_`), by split. Counted: matches per split.
- **O2, where check D's ADNI pairs sit:** check D's close pairs (per seed) with both rows labelled ADNI, counted by
  location: both in ADNI's held-out set; one there and one among AMIGO's ADNI rows; or both among AMIGO's ADNI rows.
- **O3, by code:** each AMIGO ADNI row's nearest neighbour among all 1,552 bank people (train, val and test, kept or
  not) and the other AMIGO ADNI rows, in m (each view standardized on the kept training people, as in the stage). A
  row is close if r2/r1 ≥ 2 (check D's threshold). Counted per seed: close rows, by where their neighbour is (bank
  train, val or test; AMIGO ADNI), and those close in all three seeds.
- **Reading:**
  - "AMIGO's ADNI rows overlap ADNI's people" if O1 finds any match, or O3 finds a row close to a bank person in all
    three seeds. It adds "in training" if any such match is in the training split.
  - "No overlap found" otherwise.
  - O2 is described.
- **Run:** one CPU job, `burden-s262-o` (8 cores, 16G; not h1–h3), aggregates only (`adni/stage262/overlap.json`).
  The user's "Run that check" covers it.

## Read: check O (18 Dec 17:21; the job ran at 17:17 on dgx1-a and the watcher wrote `overlap.txt` at 17:20)

- **Reading: no overlap found.**
  - O1: none of AMIGO's 98 ADNI roster numbers (98 distinct) is among the bank's 1,552 people (train 0, val 0, test
    0). Stage 246's rule holds.
  - O3: in no seed is any of the 98 rows close to a bank person or to another AMIGO ADNI row.
- **O2: check D's 3 ADNI pairs all lie inside ADNI's own held-out set.** Both rows of each pair are kept validation or
  test subjects, in all three seeds. So they are pairs of different ADNI subjects (different roster numbers) whose
  images and codes are nearly the same. Their image correlations fall in check D's .84–.999 range; the byte-identical
  copies were all in SABRE and POPPY.
- **What it may touch (post hoc, not checked):**
  - Stage 244's held-out TwoNN (finding 9 and A1: "at most about 15, maybe nearer 10") was read on these same 396
    people. If the 3 pairs are also close in c512's codes, they would pull that reading down, as they pull E512's: in
    this stage's ADNI cohort, E512's T is 23.7 at 250 people and 19.7 on all 494.
  - It is also unchecked whether ADNI's training people hold more such pairs, among themselves or with the held-out
    people.

## Check B: near-twins across ADNI's bank, and stage 244's held-out width without them (post hoc; definitions written 18 Dec 17:29, before any code or result of the check)

The user: "Run that check", on two questions. Do ADNI's training people hold near-twins, among themselves or with the
held-out people? And did check D's 3 held-out pairs lower stage 244's held-out width, on which finding 9 and A1
rest ("raw TwoNN 14.8–15.4 at 128–1,024 units")?

- **Codes:** stage 244's 15 (C's network at 32, 64, 128, 512 and 1,024 units; stage 150's exports, seeds 42, 1, 2)
  and E512's three (stage 262's codes). Each uses the stage's route: each view standardized on the kept training
  people, m the views' mean.
- **B1, near-twins across the bank:** among all 1,552 bank people (train, val and test, kept or not), a person is
  close if r2/r1 ≥ 2 (check D's threshold). Each close person and their nearest neighbour make a pair. Pairs are
  counted per code by location: train–train, train–held-out, held-out–held-out (held-out = val or test). The pairs
  found in all three seeds of a network and width are counted.
- **B2, their images:** for the pairs found in all three seeds of c512 or of E512, the correlation of the two people's
  T1 arrays and of their FLAIR arrays, against 300 random bank people (seed 262) and their nearest neighbour in
  E512 s42's m.
- **B3, stage 244's width without them:** for each of the 15 C codes, the held-out TwoNN of m on the 396 kept
  held-out people (stage 244's t_m), redone after keeping the first person of each group linked by closeness among
  those 396 (as in check D's D4). Seed medians per width; E512 is described the same way.
- **Gate:** every one of the 15 full held-out t_m values reproduces stage 244's within 1e-6. Otherwise nothing is
  read.
- **Reading:**
  - **Width:** take the seed-median rise in t_m at the three widths finding 9 cites (128, 512 and 1,024 units).
    "The pairs moved stage 244's width" if all three rise by at least 2 (the spread of stage 244's three c512 seeds,
    the margin stage 262's rule K used). "Not moved" if all three rise by less than 2. "Mixed" otherwise.
  - **Leak:** "training and held-out people share near-twins" if any train–held-out pair is found in all three
    seeds of c512 or of E512 (reported as a count). "None found" otherwise.
- **Run:** one CPU job, `burden-s262-b` (8 cores, 32G; not h1–h3), aggregates only (`adni/stage262/bank.json`). The
  user's "Run that check" covers it.

## Read: check B (18 Dec 17:35; the job ran 17:32 on dgx1-a and the watcher wrote `bank.txt` at 17:35)

- **Gate passes.** All 15 full held-out t_m values reproduce stage 244's within 1e-6.
- **Reading, width: the pairs moved stage 244's width.** Without one person from each close pair among the 396 kept
  held-out people (3 removed in every code), the held-out TwoNN rises at every width (seed medians):
  - c32 11.13 → 15.44 (+4.30);
  - c64 13.64 → 20.20 (+6.56);
  - c128 14.82 → 22.77 (+7.94), c512 15.36 → 24.16 (+8.79) and c1024 14.97 → 23.24 (+8.27), the widths finding 9
    cites;
  - E512 (described) 18.66 → 33.93.
- **Reading, leak: training and held-out people share near-twins (2 pairs).**
  - B1: every code finds the same 5 pairs in all three seeds: 3 held-out–held-out (check D's) and 2 train–held-out.
    There are no train–train pairs. Each seed adds at most one pair of its own.
  - All 5 pairs are found by both c512 and E512.
- **B2, the pairs' images:** T1 correlation .87 [.84, .96] and FLAIR .91 [.74, .96] (median and range), against .50
  (5–95% .33–.61) and .40 (.24–.51) for random nearest-neighbour pairs. All 5 are above the random pairs' 95th
  percentile, and none is a byte copy. So these are different subject IDs with very similar scans, most likely the
  same person scanned twice. This was not checked against ADNI's records.
- **What it touches (post hoc; for the user to decide):**
  - Finding 9 and A1 ("ADNI's held-out shared width is at most about 15 at 2 mm, maybe nearer 10") rest on
    raw held-out TwoNN of 14.8–15.4 at 128–1,024 units. Without the 3 pairs, it is 22.8–24.2. The no-noise
    calibration's 14.0–16.8 was read from those raw values and was not redone.
  - Stage 242's contrast (training subsets of 396 read 29–32, held-out 14–16) shrinks to about 6–8: the training
    people hold no pairs among themselves.
  - Any nearest-neighbour statistic on the held-out set (TwoNN, kNN, memorisation distances) can be moved by these 5
    pairs. Accuracies over 396–431 people are unlikely to move.

## Check R: stage 244's no-noise calibration without the near-twins (post hoc; definitions written 18 Dec 17:40, before any code or result of the check)

The user: "Redo the calibration", so that finding 9 and A1 can be reworded on it. It is synthetic and runs on the PC,
from aggregates only: check B's held-out TwoNN values without the near-twins (`bank.json`) and stage 244's stored
curves.

- **R1, W_0 again:** for each of stage 244's 12 readable codes (64, 128, 512 and 1,024 units; seeds 42, 1, 2), the
  held-out TwoNN without the near-twins (check B's `t_m_without`, 393 people) is read through stage 244's stored
  no-noise held-out curves.
  - The curves: `causal/stage244/run/read.json`, calibrations.held0: stage 242's held-out protocol, stage 150's
    generator and conditions, D 7–40, 10 draws.
  - The inverse: `read242.invert`, the median over conditions of the linear interpolation, or None if any condition
    is out of range. A reading above every curve's top is "above 40".
  - Reported: the seed values and seed median per width. The headline is the median of the seed medians over 128,
    512 and 1,024 units (stage 244's summary). The 32-unit curves stay unread, as in stage 244. E512 is read
    through the 512-unit curves (described).
- **R1 check, 393 against 396 people:** the 128-unit curves recomputed with 393 read people (stage 242's
  `held_calibration` with N = 1,409; the same RNG keys, conditions and draws). Described: each 128-unit code's W_0
  through these curves, against the stored curves.
- **R2, the few-direction correction at the new level:** stage 244's F, H and S worlds (noise244's generator: ν per
  width, FEW 10, 20 worlds per D, 3 seeds, the same RNG keys) at D = 20, 25, 30 and 35, beside stage 244's D = 10 and
  16.
  - Each world's held-out t_m is read through the same stored curves. Per type and D: the median over worlds of the
    per-width seed medians, then over 128–1,024 units (as `posthoc244_w0_bias.py` did).
  - **The F reading:** the D at which the F worlds' median W_0 (over 128–1,024 units) equals ADNI's new W_0, by
    linear interpolation between neighbouring D values. It is "below 10" or "above 35" outside them. H and S are read
    the same way (described).
- **No verdict.** Both numbers are described for the user's rewording of finding 9 and A1, as stage 244's W_0 and its
  post-hoc correction were.
- **Not redone:** the pooled readings (W_pool,0, 19–21), which hold all 5 pairs; they need the codes on the cluster.

### Check R: post-hoc reading without the curves (written 18 Dec 17:48, after check R's result, before this code)

R2's table drops every world with a seed out of range of any condition's stored curve. At D ≥ 20 the dropped worlds
are the high ones: their raw held-out TwoNN is 27–41, against 21–29 for the worlds kept. The gentle conditions'
curves (σ 0.75) end at 26–31 at D = 40, while the curved ones (σ 1.5) reach 38–47. So R2's medians at D ≥ 20 are biased
low, and the F, H and S readings are biased high with them (S worlds read up to 8 below their D). ADNI's own W_0 is
not affected: all 12 of its readings are in range. Two described numbers, no verdict:

- **P1, ADNI's W_0 per condition:** each of the 12 codes' held-out TwoNN without the near-twins, read through each of
  the four stored curves alone (stage 150's linear interpolation). Per condition: the median over seeds, then over
  128, 512 and 1,024 units. R1's W_0 is the median over conditions of the same inverses.
- **P2, the type readings without the curves:** per type (F, H, S), condition and width:
  - the median over that condition's worlds (5 per D) of each world's seed-median raw held-out TwoNN, at
    D = 10, 16, 20, 25, 30 and 35;
  - the D at which it equals ADNI's seed-median raw held-out TwoNN without the near-twins at that width (linear,
    first crossing; "below 10" or "above 35" outside);
  - then the median over the four conditions, then over 128, 512 and 1,024 units.
  - No world is dropped and the stored curves are not used.
- Added 17:49, after the first run of P1 and P2: P1 again on stage 244's own held-out values (with the
  near-twins), for comparison.

### Read: check R (18 Dec 17:50; `recal/recal.txt`, `recal/recal.json`, `recal/posthoc_raw.txt`)

- **R1: W_0 without the near-twins is 24.67 over 128–1,024 units (was 15.44).**
  - Seed medians: 64 units 24.35, 128 units 26.18, 512 units 24.67, 1,024 units 23.92. All 12 codes read in range.
  - E512 (512-unit curves, described): 32.23 for seed 42; seeds 1 and 2 are out of range (above the gentle curves).
  - R1 check: the 128-unit curves at 393 read people give 25.72 / 25.23 / 26.72, against 26.18 / 25.60 / 27.03 on
    the stored curves, so about 0.4 lower.
- **R2 as defined: F 22.8, H 20.1, S 29.5. Not usable.** At D ≥ 20, 6–80 of each type's 80 world cells per D fall
  out of range and are dropped, all from the top, so the medians there are biased low (S worlds read 0.8–8.4 below
  their own D).
- **Post hoc P1 (described): ADNI's W_0 depends on the curvature condition.**
  - Gentle conditions (σ 0.75) read 30.86 (uniform) and 27.99 (gaussian); curved ones (σ 1.5) read 20.42 and 19.78.
  - With the near-twins (stage 244's values) the same four read 18.03, 16.71, 14.17 and 12.52.
  - So the band across conditions doubled, from 5.5 to 11.1.
- **Post hoc P2 (described):** the D whose worlds read ADNI's raw held-out TwoNN (the median over conditions, then
  over widths) is **18.3 for F** (14.6–24.7 across conditions), 19.1 for H and 25.8 for S.
  - S lands on W_0. That checks the method: S worlds read their own D at D = 10 and 16.
- **For the user's rewording (finding 9 and A1 are unchanged):**
  - ADNI's held-out width at 2 mm, calibrated with no view noise and without the near-twins, is about 24–25: 24.7 on
    the stored curves, about 0.4 less on curves at 393 people.
    - Its band is 20–31, set by how curved the code's map is assumed to be. It was 15.4, band 12.5–18.
  - Where the T1–FLAIR disagreement is noise in few directions (stage 244, rule 2), the worlds that read like ADNI
    have D ≈ 18 (15–25 across conditions). So the width may be nearer 18, not 10. The no-noise reading overshoots
    them by about 6, as stage 244 found at D = 10–16.
  - Not redone: the pooled readings (W_pool,0, 19–21). They still hold all 5 pairs and need the codes on the cluster.

## Applied: finding 9 and A1 reworded (19 Dec 13:07; the user: "Reword them")

- **HANDOFF finding 9:**
  - It now gives ADNI's held-out width at 2 mm as about 25, without one of each of the 3 near-twin pairs: raw TwoNN
    22.8–24.2, and W_0 24.7 in a band of 20–31 across the curves' curvature conditions.
  - It says the width may be nearer 18 where the disagreement is noise in few directions (15–25).
  - Training subsets read 29–32 against 22.8–24.2 held out; the pooled 19–21 still holds all 5 pairs.
  - Added: stage 244's disagreement readings were made with the near-twins in, and its worlds stop at 16 latents.
  - A "Corrected 19 Dec" note keeps the old wording ("at most about 15 … may be nearer 10").
- **paper/CLAIMS.md A1:** the claim, evidence and status columns say the same. It stays DESCRIBED, with a
  "Corrected 19 Dec" note.
- **Pointers:** HANDOFF rows 242 and 244 now point to checks B and R.
- **Not changed:** the paper's .tex drafts, which do not quote the width.
