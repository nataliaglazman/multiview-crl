### Stage 294: does R_stop's lead on labels come from content ae512 lacks, or from how R_stop lays out content ae512 also holds? (no training; claimed 21 Dec 13:53, rules written 21 Dec 13:53–14:20, before this stage's code or any of its results; desktop session 7cb2b6d1; the user: "Labels from the lead", answering "Next, test which labels R_stop's lead directions carry (comparison 3)?")

- **Why.**
  - Stage 281: R_stop reads stage 281's features better than ae512 on 73% of the 661 (FreeSurfer whole: mean .235
    against .203; own parts .078 against .069). Its largest leads are on features ae512 also reads.
  - Stage 287: R_stop's top 20 holds content ae512's code does not predict (G_R +.129), thin and spread over about
    16 directions; labels name little of it. Stage 289: that content is not a smooth bend of ae512's.
  - Stage 291 (Codex): within each code's top 20, the parts the other model does not predict read no labels
    (FreeSurfer whole −.009 for R_stop's), and the two top-20 blocks read FreeSurfer alike (.109 against .108). So
    R_stop's label lead is not in its top 20, which is all stage 287 looked at.
  - **The question:** split R_stop's whole 512-unit code into the part ae512's code predicts (S, the shared part)
    and the rest (U, the extra part), and re-read stage 281's features from each with stage 281's reader. If S keeps
    R_stop's lead, the lead comes from how R_stop lays out content ae512 also holds. If S reads no better than ae512
    and the lead needs U, it comes from content ae512 lacks.
  - Why not split by stage 287's lead directions, as first proposed: those directions are about 70% predictable from
    ae512 (R² about .7 each), so each mixes shared and extra content; and they sit in the top 20, where there is no
    label lead to split.
- **Known before these rules:** every result in HANDOFF and the stage notes by 21 Dec 13:50, including stage 281's
  per-feature reads (R_stop's M over the 506 FreeSurfer features .1563, ae512's .1361, so a lead of +.0202; the 155
  clinical labels in the rules .2255 against .1895), stage 287's and 289's results, stage 291's result and its
  descriptive label reads of the top-20 parts, and stage 292's rules (its result was not in by 13:50).

#### Codes (exports on the cluster; nothing is trained)

- R_stop and ae512 exactly as stages 281, 287 and 289: stage 272's exports at its stops (8,000 / 16,000 / 8,000 steps
  for seeds 42 / 1 / 2) and stage 175's `ae96_u512_s{seed}/trained.npz`. The same 1,552 people in one order: 1,121
  the encoders trained on, 431 new.
- **Pairs:** R_stop seed s with ae512 seed s (s = 42, 1, 2). The seed numbers mean nothing across the two pipelines;
  the pairing is fixed here so it cannot be chosen later.

#### The parts (per pair and view)

- z = R_stop seed s's code, standardized per unit on the 1,121 training people (as `seed_stability.reduce`).
- **S, the shared part:** z predicted from ae512 seed s's code in the same view, cross-fitted over the five folds of
  all 1,552 people that stage 287's measure used. In each fold: ae512's code standardized on the fitting rows, then
  ridge with a penalty per unit chosen by leave-one-out from stage 260's wide ridge grid (17 penalties, 10⁻³ to
  10⁵): the label reader's own ridge stage. Each person's S comes from a map fitted without that person.
  - Linear, so S is a linear function of ae512's code (one map per fold): it holds no information ae512's code lacks.
    Any lead S has over ae512 is a matter of layout.
- **U, the extra part:** U = z − S.
- **S_AA, a control (described):** ae512 seed s's code (standardized on the training people) predicted the same way
  from ae512 seed s′ (42 from 1, 1 from 2, 2 from 42): ae512's content in ae512's own layout, through the same kind of
  projection.

#### The reads (stage 281's, unchanged)

- Stage 281's features (FreeSurfer whole and own parts, 253 each, on 982 people with 272 held out; the clinical
  labels, 155 in its rules) and its reader: stage 187's K′ with stage 260's wide grids (`core281.read_group`), cross-
  fitted over five folds of the people with each label, clinical labels residualized on acquisition inside each fold,
  R² on the held-out people, resamples of the held-out people shared by every code (stage 181's seed for FreeSurfer,
  281 for each clinical group).
- Codes read: R_stop (R), ae512 (A), S, U and S_AA, three seeds each, both views.
- **Per feature f and code c:** r_c(f), the seeds' median of the view-averaged held-out R² (stage 281's statistic).
  Per seed: r_c,s(f).
- **M_c** = the mean of r_c(f) over the 506 FreeSurfer features, readable or not (stage 292's primary score). Per seed:
  M_c,s, the mean of r_c,s(f).

#### Rule A

- **L = M_R − M_A**, R_stop's lead. Rule A is read only if L's 95% interval lies above 0; otherwise "no lead to
  split".
- **d = M_S − (M_R + M_A) / 2:** where the shared part's read sits against the midpoint between ae512's and R_stop's.
  With L > 0, d > 0 means S keeps more than half of R_stop's lead.
- Intervals: the 1,000 paired resamples of the 272 held-out people, d recomputed on each. Per seed:
  d_s = M_S,s − (M_R,s + M_A,s) / 2.
- Readings:
  - **"Layout: R_stop's lead comes from how it lays out content ae512 also holds"** if d's interval lies above 0 and
    d_s > 0 for all three seeds.
  - **"Content: R_stop's lead needs content ae512 lacks"** if d's interval lies below 0 and d_s < 0 for all three
    seeds.
  - **"Split"** otherwise.

#### Described (no rule)

- φ = (M_S − M_A) / L, the share of the lead S keeps, with its interval; L, d and φ per table (whole, own) and per
  family, and over the 155 clinical labels.
- **What the extra part reads:** M_U and U's reads per table and family, with intervals; the features where U reads
  .10 or more, listed.
- M_S − M_R: what dropping U costs (negative if U only adds noise for these features).
- **The control:** M_SAA − M_A (how much a projection lifts reads with no change of layout) and M_S − M_SAA.
- How much of z ae512 predicts: S's held-out R² over all units, per seed and view, and U's share of z's variance.
- Per feature: r_S − r_A and r_R − r_S; the largest of each, by family.
- The grid ends per code, as stage 281.

#### Null check N (on the PC, before the job; simulated)

- **The worlds:** stage 281's generator (`sim281.world`: 1,552 people, the first 1,121 "trained"; 25 shared factors
  and 25 of each view's own; every code, seed and view a 512-unit draw of tanh features at gain 1.5 plus unit noise
  .3), its FreeSurfer-like features (254 whole-like with signal share up to .8 and 254 own-like up to .4, on 982
  people with 272 held out) and its reader, with two changes:
  - **Layout worlds (W_L, 10 draws):** ae512's codes also take 5 factors of their own per view at input scale c_A:
    content R lacks and no feature uses. Features use the shared factors only. So all of R's lead is layout.
  - **Content worlds (W_C, 10 draws):** R's codes also take 3 factors of their own (input scale 1, the same in both
    views), which A lacks, and each feature takes a share q of its signal from them. So all of R's lead is content A
    lacks.
- **A pilot sets c_A and q** before the draws: one draw at each of c_A 1, 2, 3 and 4 and of q .05, .1, .2 and .3. Each
  takes the value whose lead L is nearest the real +.020; if none comes within .008 of it, the nearest is used and
  recorded here.
- Each world is read as the real codes (S cross-fitted from A to R; the reads of R, A and S; L, d, its interval and
  the seeds). U and S_AA are not needed.
- **Passes:** each kind passes if at least 8 of its 10 draws give its own reading ("layout" in W_L, "content" in W_C)
  and none gives the other one. If either kind fails, rule A is not read on ADNI: d is only described.
- Recorded per draw: L, d, φ, the seeds' d_s, the reading.

#### Gates (if one fails, nothing is read)

- **R (replica):** the recomputed reads of R_stop and ae512 equal stage 281's (`score.json`) for every one of the 661
  features within 1e-6, so M_R and M_A are .1563 and .1361.
- **T:** the exports are those at stage 272's stops; 1,121 and 431 people.
- **P (parts):** S + U = z within 1e-10, and every S comes from a fold that left its person out.
- **N:** null check N ran and its result is written here before the job is submitted.
- **S:** no subject ID in anything copied back.

#### Plain explanations, named before the results

1. **S is linear.** S holds what a linear map gets from ae512's code. Content ae512 holds only in a curved form falls
   in U and would count as "content ae512 lacks". Against it: stage 289 found R_stop's top-20 lead is not a smooth
   bend, and stage 281's reads are in effect its reader's ridge stage (kernel minus ridge +.0001 at the median).
2. **Projection alone.** S drops what ae512 cannot predict in R_stop's code, R_stop's seed noise included, and a
   cleaner code may read more by itself. S_AA shows how much the same kind of projection lifts ae512's reads with no
   change of layout.
3. **What "layout" means.** S holds no information ae512's code lacks. If S keeps the lead, a reader at this n gets
   the features more easily from R_stop's layout, for example because R_stop's code leaves out the per-scan content
   ae512 keeps (stage 287). With far more people a reader might read ae512's code as well; this stage says nothing
   about information in principle.
4. **Estimation.** S is fitted at this n. What it loses counts against "layout". The layout worlds measure that loss
   at this n.
5. **The pairing.** The pairs are arbitrary; every seed's d_s must agree.
6. **Acquisition.** FreeSurfer is read unadjusted, as in stage 281, so a scanner difference one code carries could
   count as a lead.
7. **The features.** M averages all 506 FreeSurfer features, readable or not (stage 292's choice). Tables and
   families are described.

#### Expectation (before results, low confidence)

- "Layout": S keeps most of R_stop's lead (φ about .7 to 1), because stage 291's extra top-20 parts read no labels
  and R_stop's top-20 block reads FreeSurfer like ae512's.
- U reads little (M_U about .00 to .02).
- S_AA lifts ae512's reads a little (by .00 to .01), less than S does.

#### Runs as

- Null check N on the PC (five processes, two threads each). Then one CPU job on Run:ai (16 cores, h1–h3 excluded,
  as stages 281, 287 and 289), reading the codes and the labels on the cluster. Only aggregates come back: reads per
  feature, code and seed, the resamples' summaries, the parts' R². No subject ID. It writes `stage294/` (the code) and
  `adni/stage294/` (the score) on the cluster.
- The submission needs the user's OK.

#### Scripts and implementation notes (21 Dec, 13:55–14:00, before any result)

- `core294.py` (the parts, the statistics, rule A, the pilot's choice, null check N's pass rule), `sim294.py` (null
  check N: the worlds, the pilot, the draws, the summary), `test_score294.py`. The scorer and the job scripts follow.
- Settled in the code, before any result:
  - S is fitted with sklearn's `RidgeCV(alpha_per_target=True)` on the source standardized on the fitting rows
    (`code_to_code.standardize`), as `score260.make_predict_k`'s ridge stage. The target z is standardized on the
    1,121 training people. The folds are `seed_stability.fold_list(1552)` (5 folds, seed 141).
  - Parts are kept in float64, so gate P reads S + U = z to rounding.
  - M's resamples pool resample b of every group: the two FreeSurfer tables share their resamples (seed 181, the same
    272 people), so M's interval over the 506 features is exact. Clinical groups draw their own, so the clinical
    intervals (described) pool independent draws.
  - In the simulation, the codes keep the real names (`Rstop_s*`, `ae512_s*`), so one function builds the parts for
    both. World kind "0" reproduces `sim281.world` exactly (a test checks it); in L only ae512's codes change, in C
    R's change too (its extra inputs move the random stream).
  - Random streams: world draws as `sim281.world` with seed 294000 + draw (L), 294500 + draw (C), the pilot 294900 + the
    grid's index (L) and 294910 + index (C); the extra factors from stream [294, seed].
- 10 tests pass (the folds; S + U = z; S does not depend on its person's own target nor on the source's scale; the
  parts' names and the control's seeds; rule A's four readings and d, φ, L; M pooling groups; null check N's pass rule
  and the pilot's choice; world 0 equals `sim281.world`; L changes ae512 only; C's features use R's own factors; a
  small draw end to end).
- **Null check N's pilot started 14:01:** four processes of two threads (`sim/pilot_L1.json` c_A 1 and 2,
  `pilot_L2` 3 and 4, `pilot_C1` q .05 and .1, `pilot_C2` .2 and .3).

#### Null check N: pilot (21 Dec, 14:01–14:22; `sim/pilot_*.json`, `sim/pilot_*.log`)

- One world per value, 546–667 s each. M is the mean held-out read over the 508 FreeSurfer-like features; φ =
  (M_S − M_A) / L.

  | world | value | M R / A / S | L [95%] | d [95%] | φ | reading |
  |---|---|---|---|---|---|---|
  | L | c_A 1 | .128 / .125 / .133 | +.004 [+.003, +.005] | +.006 [+.005, +.007] | 2.2 | layout |
  | L | c_A 2 | .139 / .126 / .138 | +.013 [+.011, +.014] | +.006 [+.005, +.006] | .96 | layout |
  | L | **c_A 3** | .149 / .131 / .145 | +.018 [+.017, +.020] | +.005 [+.004, +.006] | .77 | layout |
  | L | c_A 4 | .138 / .112 / .129 | +.026 [+.025, +.028] | +.004 [+.003, +.005] | .66 | layout |
  | C | q .05 | .135 / .128 / .132 | +.008 [+.006, +.009] | +.000 [−.001, +.001] | .53 | split |
  | C | **q .1** | .137 / .122 / .127 | +.015 [+.013, +.017] | −.003 [−.004, −.002] | .33 | content |
  | C | q .2 | .137 / .105 / .110 | +.032 [+.029, +.035] | −.012 [−.014, −.010] | .13 | content |
  | C | q .3 | .132 / .084 / .088 | +.048 [+.044, +.053] | −.021 [−.023, −.018] | .08 | content |

- **c_A = 3** (lead +.018, the nearest to the real +.020, within .008) and **q = .1** (+.015, within .008).
- Described, written after the pilot (no rule changes):
  - In the content worlds S reads above A (by .004–.005) though A lacks only R's own factors: projecting A onto R's
    layout lifts its reads by itself (plain explanation 2; the S_AA control measures this on ADNI). So in these
    worlds φ is about .3 where all of the lead is content, and .7 to .8 where all of it is layout (at leads near .02),
    not 0 and 1. Rule A's midpoint sits between them.
  - The same lift means a pure-content lead below about twice the lift (about .01) would not read "content": at q
    .05 the lead is .008 and the reading is "split". The real lead (+.020) is above that.
- N_L (c_A 3, draws 0–9) and N_C (q .1, draws 0–9) start 14:24: six processes of two threads (`sim/nl_a.json`
  draws 0–3, `nl_b` 4–7, `nl_c` 8–9, `nc_a` 0–3, `nc_b` 4–7, `nc_c` 8–9).

#### The scorer and the job scripts (21 Dec, 14:05–14:25, before any ADNI result)

- `score294.py`: `score` on the cluster (stage 281's loaders and label tables, unchanged: `score281.code_paths`,
  `clinical_labels`, `groups_of`; `own_parts.table` for FreeSurfer; `core281.read_group` with the wide grid for every
  code and part at once, so all codes share each group's folds and resamples), `rules` and the figure on the PC.
  `job_s294.sh` (score294.py add13e68870e, core294.py eba8b9efb0b5; stage 281's module checks and label tables),
  `submit_s294.sh` (`DRY=1` checks only), `wait_s294.sh`.
- Settled in the code, before any result:
  - The image's components and the untrained twins are not loaded (`representations(codes, {}, [], None)`); each code
    is read on its own, so R_stop's and ae512's reads are stage 281's (gate R checks all 661 within 1e-6).
  - score.json keeps, per group and code, the mean read over the group's features on each of the 1,000 resamples
    (that is how M's intervals are built on the PC), and per feature every code's read per seed and view, its ridge
    read and its read on all people.
  - The clinical described values use only the groups in the rules (50 or more held out), each group weighted by its
    count of labels.
  - The figure: M with 95% intervals for every code against the midpoint between ae512 and R_stop; per family (10 or
    more features) ae512, S and R_stop with S's share of the lead. Colours from the dataviz palette's first three slots
    (blue ae512, aqua S, orange R_stop; safe as a set), grey for U and S_AA, every row named.
- 12 tests pass (the 10 above, plus the scorer: its per-feature reads equal `core281.features`' on the same read; the
  rules end to end on stand-in codes, the figure written, and gates R, S, N and P each failing when they should).
- By hand at 14:25: the cluster's stage 281, 260, 251, 208, 222 and 90 modules and `residual.py` have the checksums
  the job checks (the PC's are the same); every input exists; no stage 294 folder exists.

#### Submission authorised (21 Dec, before any ADNI result)

- Asked "Submit stage 294's CPU job (about 2 hours) once the null check passes?", the user answered "Yes, submit
  then". So the one CPU job is submitted without a further question once null check N has run, its result is written
  here, both kinds pass, and the tests, the checks and the dry run pass. If either kind fails, the job waits for a new
  OK.

#### Null check N: result (21 Dec, 15:09; before any ADNI result)

- **Null check N result: layout worlds 10 of 10, content worlds 10 of 10** read their own reading; none reads the other
  one. Both kinds pass, so rule A is read on ADNI (`sim.json`: readable true).
- **Layout worlds (c_A 3):** lead median +.018 (range +.018 to +.020); d median +.005 (+.0045 to +.0056), every interval
  above 0 and every seed above 0; φ median .79 (.74 to .81).
- **Content worlds (q .1):** lead median +.016 (+.014 to +.019); d median −.003 (−.0041 to −.0024), every interval below
  0 and every seed below 0; φ median .31 (.28 to .34).
- Described: S's held-out R² of R's code is .55 to .58 in both kinds. The two kinds' φ do not overlap (.74 at the
  lowest against .34 at the highest). So on ADNI, a φ near .8 looks like these layout worlds and a φ near .3 like these
  content worlds; values between would be a mixture. This is a description of these worlds, not a rule.
- Cost: 576–825 s per draw, six processes, 14:22 to 15:09.

#### Submitted (21 Dec, 15:11)

- Under the user's OK above ("Yes, submit then"), after null check N passed and its result was written here. Before
  submitting, the tests, the checks and the dry run (15:09) all passed.
- `burden-s294`, one CPU job (16 cores requested). The pod ran on dgxa100-d from 15:12. The module origins check
  passed. `wait_s294.sh` (PID 457449) is watching.
- First lines (described): for seed 2, S's held-out R² of R_stop's code is .812 (T1) / .805 (FLAIR), and S_AA's is
  .903 / .918. These are higher than in null check N's worlds (.55–.58). The rules do not depend on this value.

#### Result (21 Dec, 17:25): content. R_stop's lead needs content ae512 lacks

- **The job.** burden-s294 ran 15:12–17:17 (7,483 s) on dgxa100-d: one pod, one exit (exit 0), "stage 294 DONE". It
  used score294.py add13e68870e and core294.py eba8b9efb0b5. The watcher copied back score.json and the logs, with no
  subject IDs in either, and read the rules at 17:19 (`rules.txt`, `rules.json`, `labels.png`, `labels.csv`).
- **Gates.** All pass:
  - R: all 665 features (the 661 in the rules and the 4 clinical labels outside them) match stage 281's R_stop and
    ae512 reads within 6.7e-16. M_R .1563 and M_A .1361 are stage 281's.
  - T: the stops are 8,000 / 16,000 / 8,000.
  - P: the folds partition the people, and S + U − z is at most 8.9e-16.
  - N: 10 of 10 each.
  - S: no subject IDs.
- **Rule A** (the 506 FreeSurfer features):
  - L = +.0202 [+.0111, +.0288], so rule A is read.
  - d = −.0117 [−.0151, −.0083]. Every seed is below 0: −.0134, −.0069, −.0138.
  - **Reading: "content: R_stop's lead needs content ae512 lacks".**
- **Described:**
  - M (95% interval):
    - R_stop .1563 [.1360, .1664]
    - ae512 .1361 [.1189, .1455]
    - shared part S .1345 [.1176, .1428]
    - extra part U −.0016 [−.0090, −.0023]
    - ae512 projected (S_AA) .1324 [.1154, .1413]
  - φ = −.08 [−.57, .13]. S keeps none of the lead; it reads like ae512 itself. In null check N's content worlds φ
    was .28 to .34, and in its layout worlds .74 to .81.
  - The control:
    - On ADNI, projection costs a little; it does not lift reads. S_AA − A = −.0037 [−.0049, −.0026].
    - S − S_AA = +.0021 [−.0028, +.0072], so S reads like any projection of ae512.
    - Even if S is credited back the projection's cost, it keeps about a tenth of the lead, not half.
  - **Dropping U costs the whole lead** (S − R = −.0218 [−.0273, −.0154]), **yet U alone reads about nothing**
    (FreeSurfer −.0016; the clinical labels .0109 [+.0012, +.0128]). No feature reaches .10 from U alone.
  - The intervals of single codes sit about .004 below their points (resample means: R .1515, A .1319, S .1301,
    U −.0055, S_AA .1282). This is because R² computed on resamples of the held-out people runs low by the same amount
    for every code. The reader's resamples are stage 281's (`core281.code_boot`). The bias cancels in L and d, whose
    intervals sit around their points. It shows only where an interval is narrow: U's lies below its point.
  - Tables:
    - FreeSurfer whole: L +.0314, d −.0164 [−.0213, −.0114], φ −.02.
    - FreeSurfer own parts: L +.0090, d −.0069 [−.0099, −.0034], φ −.27.
    - The 155 clinical labels in the rules, adjusted for acquisition: L +.0360 [+.0249, +.0466], d −.0197
      [−.0257, −.0139], seeds −.0178, −.0216, −.0205, φ −.05. The clinical labels give the same reading.
  - Families (ae512, S, R_stop; φ):
    - white matter (101): .232, .228, .276; −.10
    - cognition and diagnosis (12): .160, .160, .201; .01
    - hippocampal subfields (14): .121, .117, .138; −.24
    - vascular and person (12): .109, .110, .117; .09
    - fluids and PET (13): .078, .093, .104; .58. This is the one family where S keeps over half of the lead, and
      it has 13 labels.
    - prognosis (3): no lead.
  - How much of R_stop's code ae512 predicts: S's held-out R² is .74 to .81 (s42 .804 / .795, s1 .743 / .744, s2
    .812 / .805). So U is about a fifth to a quarter of the code. Seed 1, which stopped at 16,000 steps, is the least
    predictable and has the smallest d (−.0069). S_AA's R² is .90 to .93.
  - **The lead is broad.** R_stop is above ae512 on .69 of the FreeSurfer features (215 by more than .02, 46 below by
    more than .02). The top 10 features carry .16 of the summed lead, and the top 100 carry .75. Where R_stop leads,
    S is above the midpoint on .20 of the features.
  - The largest leads (R_stop, ae512, S, U):
    - fourth ventricle (whole) .721, .479, .505, .045
    - WM hypointensities (whole) .544, .381, .355, .089
    - WM hypointensities (own part) .368, .175, .147, .082
    - third ventricle (own part) .393, .239, .247, .035
    - cortical WM (own part) .299, .154, .176, .001
    - cortical GM (whole) .599, .483, .507, .002
    - Clinical: mean diffusivity in the posterior corona radiata (right .497, .304, .320, .066; left .459, .286,
      .302, .076) and UC Davis WMH volume (.393, .279, .260, .067).
  - U alone reads .05 or more only on white-matter lesion and diffusion labels (WM hypointensities .089 / .082,
    md_pcr .066 / .076, wmh_ucd .067, fa_pcr_r .052). Elsewhere it reads about 0, the ventricles and cortex included.
- **What it means, in plain words:**
  - About three quarters of R_stop's code is what ae512's code predicts (linearly). That part reads FreeSurfer and
    the clinical labels just as ae512 does, no better. All of R_stop's lead over ae512 needs the remaining quarter.
  - So the lead is not a better arrangement of what both models hold. R_stop's code holds information about these
    features that ae512's code does not.
  - That information is not a separate block that reads labels on its own. Read alone, the extra quarter gives
    about nothing. It adds only alongside the shared part, as a more exact version of the same reads.
  - This is why "extra" parts read alone have never shown R_stop's lead: stage 287's top-20 content, stage 291's
    distinctive parts, and U here.
  - The one place the extra quarter reads something by itself is white-matter lesion and diffusion labels. There, R_stop
    holds a little lesion content that ae512 lacks outright.
- **Limits and plain explanations (named before the results, read now):**
  - 1, S is linear. "Lacks" means lacks in a form a linear map from ae512's code gets. Against a curved form:
    - Stage 289 found R_stop's top-20 lead is not a smooth bend.
    - The reader's kernel stage reads ae512's code no better than its ridge stage (stage 281).
    - A curve too complex for either reader at this n would still count as "lacks".
  - 2, projection. On ADNI it costs reads; it does not lift them (S_AA − A −.004). So it cannot have hidden a layout
    reading. Credited back, S keeps about .1 of the lead.
  - 3 and 4, estimation at this n. S is fitted on about 1,240 people per fold, and in the layout worlds that cost
    left φ at .74 to .81. On ADNI φ is −.08.
  - 5, the pairing. All three seeds agree.
  - 6, acquisition. FreeSurfer is read unadjusted, but the clinical labels are adjusted for acquisition and give the
    same reading.
  - 7, the features. Both tables and every family but fluids and PET (13 labels) agree.
  - **Written after the result:** the rule's "content" means information, not necessarily new anatomy. R_stop's
    extra quarter may measure the same anatomy (ventricles, cortex) more exactly, which matches U reading nothing
    alone there. The white-matter labels are the only place it looks like content ae512 lacks outright. This stage
    cannot tell those two apart elsewhere.
- **Expectation against the result:** I expected "layout" (S keeping .7 to 1 of the lead). That was wrong: S keeps
  none. U reads about 0, as expected. S_AA costs .004, where I expected a lift of 0 to .01.

#### The figure, redrawn (21 Dec, 17:30; presentation only)

- The first draw had four faults:
  - The extra part's value label hid its minus sign, so it read ".002".
  - Value labels ran into the dashed midpoint line.
  - In three families, ae512's dot was hidden behind S's diamond.
  - The CSV twin put S, ae512 and R_stop under columns named "mean", "lo" and "hi".
- Redrawn:
  - Value labels sit above the dots, with true minus signs.
  - ae512 is a hollow ring, so the diamond shows inside it.
  - A note explains why each interval sits about .004 below its dot.
  - The CSV twin is long-format: panel, row, code, value, lo, hi, share_kept.
- Nothing else changed: rules.txt, rules.json and score.json are byte-identical, and the 12 tests pass.
- The PC's score294.py is now 03ce2d0d0b9f (the figure function only). The cluster's copy that ran `score` stays
  add13e68870e.
