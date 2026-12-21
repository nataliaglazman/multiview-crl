### Stage 287: what does R_stop's code hold that ae512's does not, and where in the brain is it? (no training; claimed 21 Dec 08:47, rules written 21 Dec about 08:50, before this stage's code or any of its results; desktop session 7cb2b6d1; the user's words: "can we also test for any features that the contrastive modle has that the autoencoder doesnt? iw ant to see where those features localise to as well")

- **Why.**
  - Stage 281 read every label we hold from both codes. R_stop reads 6 features that ae512 fails to read, ae512 reads
    1 that R_stop fails, and R_stop reads more on 73% of features. But labels name only what someone measured.
  - The question here needs no labels: **what content does R_stop's code hold that ae512's code does not predict, and
    where in the brain does that content sit?**
  - The study's measure for "content one code holds that another lacks" is stage 219's G: how much of a code another
    seed of the same code predicts, minus how much the other code predicts. (Stage 219: the 20-unit autoencoder
    missed .139 of the 20-unit contrastive code.) Here G is read both ways, split into directions, and each direction
    is mapped onto the scans.
  - **Known before these rules:** every result in HANDOFF and the stage notes by 21 Dec 08:45. That includes stage
    281's per-feature reads and stage 272's agreement: R_stop's seeds predict each other's top 20 at a .969 (all
    people); E512's seeds predict R_stop's at .868, and R_stop's predict E512's at .766. No agreement between R_stop
    and ae512 has been computed, and no direction or map.

#### Codes (exports on the cluster; nothing is trained)

- **R_stop:** stage 272's exports at its stops (8,000 / 16,000 / 8,000 steps for seeds 42 / 1 / 2), as stage 281.
- **ae512:** stage 175's `ae96_u512_s{seed}/trained.npz`, seeds 42, 1, 2, as stage 281.
- **Described only:** ae512's untrained twins (`untrained.npz`: the network before training); the image's 64 principal
  components (stage 187's `image`).
- Every code holds the same 1,552 people in one order: 1,121 the encoders trained on, 431 new (275 validation, 156
  test).

#### The measure

- **Agreement a:** stage 184's, through stage 222's copy of `seed_stability.py` (daf32adad324) with its settings
  unchanged, as stages 260 S and 272 read it:
  - each 512-unit code enters as a target through its top 20 principal components, fitted on the 1,121 training
    people (`seed_stability.reduce`, each view separately);
  - the predictor is another code's whole 512-unit code, in the same view;
  - K′ (ridge, then RBF kernel ridge on its residual), cross-fitted over stage 141's five folds of all 1,552 people;
  - a = 1 − trace(C_y⁻¹ C_r) / 20: every whitened direction of the target counts once;
  - the views are read separately and averaged per pair.
- **a_new:** a on the 431 new people's out-of-fold predictions (stage 236's). Neither code trained on these people,
  so memorised content cannot count as shared.
- **G_R** = the median a_new of R_stop seed → another R_stop seed (6 ordered pairs) minus the median a_new of ae512
  seed → R_stop seed (9 pairs). It is the share of R_stop's top 20 that another R_stop seed predicts and ae512 does
  not.
- **G_A** = the same with the codes swapped: the share of ae512's top 20 that another ae512 seed predicts and R_stop
  does not.
- Intervals: 1,000 resamples of the 431 new people (seed 287), shared by every pair.

#### Rule U (each of G_R and G_A)

- **The margin m** = the larger of .03 and the 95th percentile of |G| over null check N's alike draws (stage 219's
  form).
- **Holds content the other code does not predict:** G ≥ m, with the interval above 0.
- **No difference beyond seed noise:** |G| < m.
- **The other code predicts it better than its own seeds do:** G ≤ −m, with the interval below 0.
- **Unresolved:** anything else.
- Reading: "Yes: R_stop holds content ae512 does not predict" if G_R reads "holds"; otherwise G_R's word. The same for
  ae512 with G_A.

#### Rule D (directions)

- For each R_stop seed i and view, the **difference matrix** D = the mean over the two other R_stop seeds of E(seed →
  i) minus the mean over the three ae512 seeds of E(ae512 seed → i). E(X → i) = I − W C_r W (W = C_y^−½) is the matrix
  whose trace / 20 is a (stage 184's `scores`). D is computed on the 1,121 training people's out-of-fold predictions.
- D's eigenvectors, largest first, are directions of R_stop's top 20, ordered by how much better another R_stop seed
  predicts them than ae512 does. Their eigenvalues add up to 20 × G on those people (with means in place of
  medians).
- Each direction is scored on the 431 new people: **G_k** = the mean R² of its scores from the two other R_stop seeds'
  predictions (R²_rep) minus the mean R² from the three ae512 seeds' predictions (R²_ae).
- A direction counts as **contrastive only** if G_k ≥ θ. **θ** = the larger of .05 and the 95th percentile, over null
  check N's alike draws, of the largest G_k among the 20 directions of one code, seed and view.
- **n_C** = the median over the six cases (three seeds × two views) of the number of counted directions. **n_A** is
  the same with the codes swapped.
- Reading: "R_stop holds n_C directions ae512 does not predict" if n_C ≥ 1; "no single direction beyond noise" if
  n_C = 0. A false n_C ≥ 1 needs a false count in at least four of the six cases. The same for ae512 with n_A.

#### Where each direction sits (described: the maps)

- **Directions mapped:** for each code, the top three directions of each seed and view (in D's order), whether counted
  or not (marked). They are matched across seeds: each other seed's top five against seed 42's top three, by |r| of
  their scores on the new people (Hungarian), with signs aligned. Each direction's matched |r| is described; below .5
  it is named "not one direction across seeds".
- **The part a direction holds that the other code lacks:** its score minus the other code's prediction of it (the
  mean over the other code's three seeds' out-of-fold predictions). For R_stop's directions that is the part ae512
  does not predict; for ae512's, the part R_stop does not predict. Its consensus is the mean over the three seeds of
  their standardized parts.
- **Maps:** the consensus part's Pearson r with every voxel of that view's scans (`residual.standard` within the
  bank's population mask, as stage 187's image components), over all 1,552 people, and over the 431 new people alone
  (the two maps' spatial correlation is described). Also mapped: the whole direction (its score), and, as a reference,
  R_stop's first principal component (seed consensus).
- Described for each map: its strongest clusters (peak r and position), its spatial correlation across seeds, and the
  share of its r² within 2 voxels of the mask's edge, against that shell's share of the mask's voxels.
- **A figure per code:** three orthogonal slices through each map's peak, over the view's mean scan (`maps.png`, with
  CSV twins holding the peaks).
- Maps and mean scans are aggregates over at least 431 people. No subject's scan or code comes back.

#### Naming each mapped direction (described; FreeSurfer and the labels only score)

- The consensus part's r with each FreeSurfer measure (stage 187's table, whole and own parts) on the 272 held-out
  people with anchors (and on all 982), and with every stage 281 clinical label that has at least 50 held-out people.
  The ten largest |r| are listed by name.
- **Checks per direction:**
  - acquisition R² (stage 143's one-hot; cross-fitted ridge; new people);
  - R² from the image's 64 components and from ae512's untrained twin;
  - R² from the other code's three seeds joined (1,536 columns; K′): does any seed of the other code hold it?;
  - the T1 and FLAIR directions' agreement (|r| of the matched consensus scores on new people).

#### Null check N (on the PC, before the job; a simulation at this stage's numbers)

- **The worlds:** stage 281's generator. Each has 1,552 people (the first 1,121 "trained"); 25 latent factors shared
  by every code; and 25 factors per view (each scan's own content), shared by every code that reads that scan. Every
  code, seed and view is a 512-unit draw of random tanh features of the factors (gain 1.5) plus unit noise. One change:
  the shared factors' input scales fall from 1.5 to .3, so that a code's top 20 is defined. Two codes, three seeds
  each, two views, read by this stage's measure, folds and resamples.
- **Calibration (a pilot, before N0):** the unit noise is set so that N0's median top-20 a over all people is within
  .01 of R_stop's .969. It is recorded here with the pilot's values.
- **Alike (N0, 50 draws):** both codes from the same generator. It gives m (the 95th percentile of |G|, both codes
  pooled: 100 values) and θ (the 95th percentile of the largest new-people G_k per case: 600 values, from 50 draws ×
  6 cases × 2 codes).
- **Positive control (P, 20 draws):** two more shared factors, at input scale 1.5, enter R's codes only. P passes if,
  each in at least 80% of draws: G_R reads "holds"; n_C ≥ 1; the two top directions' consensus scores recover the
  planted factors (mean canonical correlation at least .7 on the new people); and G_A reads "no difference". If P
  fails, the design changes before any ADNI read.
- **Curvature only (N_curve, 10 draws; described):** both codes hold the same factors, ae512's through tanh at gain 3
  in place of 1.5 (more curved). Its G_R and G_A say how much G a difference in curvature alone gives at this n.

#### Gates (if one fails, nothing is read)

- **R (replica):** R_stop's median top-20 kernel a over all people equals stage 272's .968716, within .002. This
  checks the codes, the people and the measure.
- **T:** three seeds per code; R_stop's steps are stage 272's stops; every code holds the 1,552 people in one order
  (1,121 / 431).
- **N:** null check N ran, m and θ are written here before the job is submitted, and P passed.
- **S:** no subject ID in anything copied back.

#### Plain explanations, named before the results

1. **Seed noise.** The other seeds are the ceiling, and null check N gives the margins.
2. **Curvature.** A code that holds the same content through a different curved map reads lower with this reader at
   this number of people (stage 261). It raises G_R and G_A alike. N_curve says by how much. A direction that the
   other code's three seeds joined read well is marked.
3. **Memorisation.** R_stop memorises (drop .180). The rules read new people; directions are found on training
   people and scored on new ones.
4. **Scan-specific content.** The contrastive loss drops what is specific to one scan (stage 219: the autoencoder's
   lead was all scan-specific). This should make G_A large. The T1–FLAIR agreement per direction says which kind a
   direction is.
5. **Acquisition.** A session's two scans share the scanner, so a contrastive code can hold it (stage 255: each seed's
   own part carries site). Acquisition R² is given per direction.
6. **Global properties** (head size, overall intensity) give diffuse maps. Described: r with log ICV and the map's
   spread.
7. **Registration and the brain mask.** Content at the brain's edge. The edge share is given per map.
8. **The top 20 only.** Content beyond each code's top 20 components is not seen. Described: G with the top 64.
9. **The pipeline.** The two codes differ in the loss, the moves, the batches, the optimizer and the stopping (stage
   281's explanation 6). This stage cannot say which puts a direction in.
10. **Seeds stop at different steps** (8,000 / 16,000 / 8,000).
11. **A correlation map shows where the scans vary with the direction across people, not where the network looks.**
    A direction tied to ventricle size, for example, lights up wherever ventricle size changes the scan.

#### Described (no rule)

- G_R and G_A on all 1,552 people and with the top 64 components; every pair's a and a_new; each case's spectrum of
  directions (G_k, R²_rep, R²_ae on new people).
- For each mapped direction: its map, names and checks above.

#### Expectation (before results, low confidence)

- G_R about +.05 to +.15: "yes". G_A larger, about +.15 to +.30: "yes", and mostly scan-specific (low T1–FLAIR
  agreement, diffuse maps or the brain's edge).
- n_C 1–4. R_stop's directions sit in the posterior fossa (fourth ventricle, cerebellum), around the third and
  lateral ventricles and in the periventricular white matter. They correlate with the fourth ventricle, the
  hypointensities and white-matter diffusion, where stage 281's largest leads were.
- ae512's directions: overall intensity and contrast patterns, with higher acquisition R² and weak FreeSurfer
  correlations.

#### Runs as

- One CPU job on Run:ai (16 cores), reads only: the codes, the bank's scans (for the maps), FreeSurfer and the labels.
  Only aggregates come back: a, G, spectra, correlations, the maps over at least 431 people and their peaks. No
  subject ID. It writes `stage287/` (the code) and `adni/stage287/` (the score) on the cluster.
- The submission needs the user's OK. Null check N runs on the PC first, on a few threads.

#### Submission authorised (21 Dec, about 09:00, before any result)

- The user: "submit this job without asking me". So the one CPU job is submitted without a further question once the
  scripts are built, null check N has run (m and θ written here, P passing) and the tests and dry run pass. The gates
  still apply: if P fails, the design is fixed first, recorded here, and then the job is submitted.

#### Null check N: calibration (21 Dec, 08:56–09:00, before any real read; `sim/pilot_a.json`, `sim/pilot_b.json`)

- One draw per unit noise, both codes from the same generator (N0's design). Median top-20 a over all people, R's
  seeds predicting each other (target .969 ± .01): noise .3 gives .924; .1 gives .9665; .0 gives .9715. **The unit
  noise is .1** (the nearest to .969; .0 is also inside the band). The noise .6, 1.0 and .2 draws were stopped
  unread: higher noise only lowers a.
- In these pilot draws G is near zero both ways (|G| ≤ .0015) and one draw takes about 65 s on 4 threads.
- N0 (50 draws, in two processes), P (20) and N_curve (10) started 09:00 with noise .1 (`sim/n0_a.json`,
  `sim/n0_b.json`, `sim/p.json`, `sim/curve.json`).

#### Scripts and implementation notes (21 Dec, 09:05–09:25, before any result)

- `core287.py` (the measure, rules U and D, matching, maps), `sim287.py` (null check N), `score287.py` (`score` on the
  cluster, `rules` and the figures on the PC), `test_score287.py` (13 tests on stand-in data: the trace of D equals
  20 × the a difference; a planted direction comes first and is recovered; the rule words; matching; the running map
  sums equal `np.corrcoef`; the bank-to-MNI grid; peaks, edge share and spread; a site only one held-out person has;
  G and its resamples; the sim draw; the scorer end to end, including gate S on an ID and gate N on a failed P).
  `job_s287.sh`, `submit_s287.sh` (all checks first; `DRY=1` checks only), `wait_s287.sh`.
- The job's path puts `stage222/` last: its `warm.py` and `memorisation.py` would otherwise shadow the checkout's and
  stage187's (neither is imported here, and the job checks every module's folder).
- Read against these rules before any result, four places in the scorer were brought in line: the ten largest |r|
  are listed (not six); a direction whose seeds match below .5 is named "not one direction across seeds"; the T1–FLAIR
  agreement matches the consensus scores (the parts' agreement is also given); the clinical labels need only at least
  50 held-out people (an extra floor of 100 people with the label was dropped). Added (described): seed-level maps
  for the whole directions and for PC1, so every map's agreement across seeds is given. The figures write "G_k ≥ θ in
  n of 3 seeds" rather than a summary word.

#### Null check N: result (21 Dec, 10:05, before the job; `sim.json`, draws in `sim/`)

- **Null check N result: m = 0.0300, θ = 0.0500** (both floors bind). Over the 50 alike draws (N0), the 95th
  percentile of |G| is .0009 (100 values, largest .0010), and of the largest new-people G_k per case .0103 (600 values).
  Every N0 draw reads "no difference" both ways; no draw gives n_C or n_A ≥ 1. N0's median top-20 a over all people
  is .966 (calibration target .969 ± .01).
- **P passes**, each check in 20 of 20 draws: G_R "holds" (median +.104), n_C ≥ 1 (median 2: both planted factors),
  recovery ≥ .7 (median .969, lowest .962), G_A "no difference" (median +.004).
- **N_curve (described):** a code more curved than the other (tanh gain 3 against 1.5), with the same content, gives
  G_R +.012 (range +.011 to +.012) and G_A −.010 (−.010 to −.008), and no counted direction. Curvature alone stays
  under m at this n in this world.
- **Described: the interval sits above G when the codes differ.** In P the resamples' 2.5–97.5% interval is centred
  .0045 above G (its low end .0004 above G; width .008); in N0 it is centred on G. A resample holds fewer distinct
  people, so the inverse of its target covariance is biased upward; that lowers the cross pairs' a (lower to begin
  with) more than the own pairs', so G runs higher in resamples. Rule U uses the interval only for its sign when
  |G| ≥ m, so this could change a reading only if G sat within about .004 of m with the interval near 0; no rule
  changes.
- One draw took about 150 s on 3 threads on the loaded PC (four processes beside five other jobs).

#### Submitted (21 Dec, 10:05)

- `submit_s287.sh` passed every check (the tests; null check N recorded above; every module's checksum on the
  cluster; the inputs; no stage 287 folder or job), copied `job_s287.sh`, `score287.py` (df5dea72d0c0) and
  `core287.py` (7cfb65dc6445) into the checkout's `stage287/` and submitted `burden-s287` (one CPU job, 16 cores,
  h1–h3 excluded). Running with one pod at 10:06. `wait_s287.sh` (PID in `wait.pid`) watches, copies back the
  aggregates and reads the rules into `rules.txt`.

#### Reading (21 Dec, 10:20; `rules.txt`, `rules.json`, `score.json`, `maps_R.png`, `maps_A.png`, `maps_pc1.png`, `spectrum.png`)

- The job ran 10:06–10:11 (261 s of scoring, exit 0). `maps.npz` holds 43 numeric volumes (checked on the cluster and
  here). **Gates:** R passes (R_stop's median top-20 a over all people .968716, stage 272's exactly); T, N and S pass.
- **Rule U.** G_R = **+.129** [+.128, +.142] (6 own pairs, 9 cross): **holds. Yes: R_stop holds content ae512 does
  not predict.** G_A = **+.171** [+.172, +.186]: **holds. Yes: ae512 holds content R_stop does not predict.** (Both
  intervals sit a little above G, as null check N showed for codes that differ.)
- **Rule D.** n_C = **16** (per seed and view 16, 17, 16, 16, 15, 16): **R_stop holds 16 directions ae512 does not
  predict.** n_A = **15** (15, 15, 15, 15, 14, 13).
- **Described.**
  - a_new of R_stop's top 20: from its own other seeds .963 (.956–.973), from ae512 .834 (.813–.844). Of ae512's
    top 20: from its own .961 (.953–.962), from R_stop .790 (.777–.806).
  - G_R on all people +.115, with the linear readout +.132, with the top 64 +.255. G_A: +.173, +.174, +.265.
  - **The spectra differ in shape.** R_stop's is flat: its top direction leads by .26–.33, direction 10 by about .1,
    and directions fall under θ from about 16. ae512's is steep: its top direction leads by .54–.85 and the lead
    falls to about .1 by direction 9.
  - **R_stop's top three directions** (consensus of the seeds; T1 and FLAIR): leads .22–.28. R² from its own other
    seeds .94–.96, from ae512 .67–.73, from ae512's three seeds joined .74–.77, from ae512's untrained twin .16–.22,
    from the image's 64 components .27–.39. Acquisition R² of the parts at most 0 (of the whole directions at most
    .10). T1 d3 and FLAIR d2 are "not one direction across seeds" (matched |r| .29–.40).
  - **Their maps are weak** (peak |r| .13–.23 over 1,552 people; one voxel's chance SD is about .025). Three of six
    peak in the fluid space behind the third ventricle, under the back of the corpus callosum (MNI (2, −54, 10),
    (−8, −34, 4), (4, −46, 4); negative r: darker there, that is more fluid, goes with more of the content). Two peak
    at the top of the medial parietal midline ((0, −36, 44), positive; (−6, −38, 60), negative) and one in the left
    parieto-occipital white matter ((−26, −64, 20)). Edge share .10–.13 against the shell's .154; spread .002–.013;
    all people against new people r .40–.54; the seeds' maps r .14–.72. T1–FLAIR agreement of the consensus scores
    .44–.57, of the parts .22–.25.
  - **ae512's top three directions:** leads .37–.82. R² from its own seeds .95–.98, from R_stop .14–.62, from
    R_stop's seeds joined .33–.77, from its untrained twin .57–.82, from the image's 64 components .85–.93.
    Acquisition R² about 0. **Their maps are strong and repeat** (peak |r| .32–.43; the seeds' maps mostly r > .7;
    all against new .80–.94). FLAIR d1 (lead .82; R_stop predicts R² .14): the whole cortex's FLAIR brightness
    against the white matter and corpus callosum. T1 d3 and FLAIR d3: alternating bands along the brain's surface,
    the ventricles and the brainstem (where edges lie). The others: the ventricles' edges and the lower brain
    (brainstem, cerebellum, orbitofrontal and temporal base). T1–FLAIR agreement .19–.55 (FLAIR d1 matches a T1
    direction at .19).
  - **Names.** The rule's list (the ten largest |r| on held-out people) is topped for R_stop's T1 d1 by CSF amyloid
    and tau (p-tau/Aβ42 r −.33). That r rests on 76 held-out people; on all 287 people with CSF it is −.06: chance.
    **Post hoc** (written after the results), each r as z = r √(n − 3) against the Šidák 95% bound for the largest of
    662 labels (3.96; conservative, since labels correlate): two of R_stop's six parts pass. FLAIR d1: left cingulum
    (hippocampal part) MD r +.25 (z 4.6; on all 1,237 people +.13, z 4.6), left uncinate MD +.23 (z 4.2), right
    insula area −.25. T1 d3: left inferior temporal volume −.24 (z 4.0; all 982 people −.12, z 3.6). One of ae512's
    six: FLAIR d2, white-matter FA (right superior fronto-occipital r −.22, z 4.1; anterior limb of the internal
    capsule on all people −.13, z 4.7). For reference, R_stop's first principal component: log ICV r −.71 (z 11.6),
    tapetum MD −.52 (z 9.7).
- **Plain explanations.**
  1. Seed noise: no. The margins came from null check N, where |G| never passed .001, and each mapped direction is
     predicted at R² .94–.98 by its own code's other seeds.
  2. Curvature: open. In N_curve a curvature difference gave G of about ±.01; the real codes may differ in curvature
     more than that world's. The linear and kernel readouts give the same G (+.132 against +.129; +.174 against
     +.171), and joining ae512's three seeds lifts its R² on R_stop's directions only from about .69 to .75.
  3. Memorisation: the rules read new people; G on all people (+.115) is lower than on new (+.129).
  4. Scan-specific content: ae512's lead direction is FLAIR-only (it matches a T1 direction at .19), as expected. For
     R_stop the parts' T1–FLAIR agreement (.22–.25) is not read: with 16 near-equal directions the top three are not
     fixed (two are not one direction across seeds), so matching them across views is ill-posed.
  5. Acquisition: no. Acquisition R² of every mapped part is at most .012.
  6. Global properties: R_stop's parts do not track log ICV and their maps are faint and focal. ae512's FLAIR d1 is
     global (the whole cortex): a scan-level FLAIR contrast.
  7. Registration and the mask: no map gathers at the mask's edge (edge share under the shell's), but ae512's d3
     maps are the banded pattern that differences in where edges lie give.
  8. The top 20 only: with the top 64 both G nearly double (+.255, +.265).
  9. The pipeline; 10. the stops: not separable here. 11. The maps show where the scans vary with the content
     across people, not where the network looks.
- **Expectation against result.** G_R (+.129 in +.05 to +.15) and G_A (+.171 in +.15 to +.30): met. n_C 1–4:
  wrong, 16. The places: partly (the midline fluid behind the third ventricle), not the fourth ventricle or the
  periventricular white matter; the names: diffusion for one direction, not the hypointensities. ae512: contrast
  patterns as expected, but no acquisition.
- **What it says.** R_stop is not ae512 plus a few features. Each code holds a share of its main content that the
  other does not predict (R_stop 13%, ae512 17% of their top 20s). R_stop's share is spread thinly over most of its
  main directions, shows only faintly in the scans (most in the midline fluid behind the third ventricle), is mostly
  not in the image's main components, and our labels name little of it (at most r of about .25). ae512's share sits
  in a few strong image patterns: FLAIR cortex-against-white-matter brightness and where edges lie. That is content
  an autoencoder keeps to redraw a scan and a code trained to match a person's T1 to their FLAIR can drop.
- **Post hoc presentation (10:15, after the results):** the figures' label lines rank by |z| on the held-out people
  (two per direction, * beyond the bound above), not by |r|, so a label measured on few people cannot top them by
  chance. `rules.txt` keeps the rule's |r| list.
- **Map figures redrawn (10:30, presentation only; the user: "can you make the maps a bit clearer? hard to read").**
  `maps_R.png`, `maps_A.png` and `maps_pc1.png` keep their content (each map's three slices through its strongest
  voxel) in a new layout: panels at one height and cropped to the brain; one title and one line per map (lead,
  strongest r and its MNI position, "seeds disagree" below a matched |r| of .5); one colour scale for every map
  (−.3 to .3, saturated from |r| = .1, so the faint R_stop maps and the strong ae512 maps compare directly);
  colour fades out from |r| = .1 to .06 (opacity capped at .85, so anatomy shows under broad patterns); a thin
  outline at |r| ≥ .1, about four times one voxel's chance SD; a ring at the strongest voxel; a headline with each
  figure's range of strongest r against R_stop's first component (.62). The R² values and names left the figures
  (they are in `rules.txt` and above). `maps_peaks.csv` is unchanged. Nothing was re-scored.
