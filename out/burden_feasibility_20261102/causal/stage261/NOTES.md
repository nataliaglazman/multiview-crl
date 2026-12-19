# Stage 261: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 18 Dec 12:16 by desktop session 42dec8a5 (a fork of 28783079, which ran stage 257). The user asked whether the
box's PCA components are the right thing to compare the per-box codes against ("think about the yao paper theory").
Asked "Write rules for a theory-matched check of the existing box codes?", the user said "Write the rules".

### Stage 261: measured the way the theory defines content, do the per-box T1–FLAIR codes capture what the two scans share better than CCA, and are they complete and clean? (no training; one CPU job; no FreeSurfer in any rule; rules written 18 Dec 12:18, before any of its code and before any result)

- **What the result decides:** whether two-view training is worth building region pairings on (box against box, visit
  against visit), or whether a linear method, CCA, does as well with no training. And how far the codes are from what
  the theorem promises.
- **Why not the box's T1 components** (the comparison since stage 213).
  - Yao et al.: a code trained to match two views holds exactly what the views share, all of it and nothing else, up to
    an invertible map. For a box, what both scans share is whatever the T1 box tells about the FLAIR box, and back.
  - The T1 components summarise one scan: the shared part plus what only T1 shows. FreeSurfer is made from T1, so it can
    use T1-only detail that a perfect code drops. Beating or losing to the T1 components on FreeSurfer says how handy a
    summary of T1 the code is, not whether it holds the shared content.
  - The theory does bound a measure made from T1. A T1-side code that holds everything the T1 scan tells about the FLAIR
    scan reads it at least as well as the FLAIR scan does, and at most as well as the whole T1 scan. (The lower edge
    assumes each scan's own details are unrelated once the shared part is known.) Stage 257's reads sit in that window:
    MTL FLAIR .071, codes .139–.149; DGM .087, .113–.131; VENT .370, .401–.415. On VENT the codes read more than the T1
    components (.374), so the components are not even the T1 scan's ceiling. The lower edge is stage 227's R227c, which
    the codes pass.
  - So this stage measures both halves of the promise directly, without labels, against the method that has the same
    goal in linear form.
- **Terms.**
  - **Box:** one of stage 212's 256 grid boxes (GEO256). **Components:** a box's top 64 principal components of one scan,
    fitted on the training people.
  - **Codes:** stage 218's per-box codes after 160,000 steps (32 units per box; seeds 42, 1, 2), exported from both
    encoders: the **T1-side code** (computed from the T1 box) and the **FLAIR-side code** (from the FLAIR box). Each saw
    only its box's voxels (other boxes zeroed) and was trained with shifts of up to 3 voxels.
  - **CCA:** canonical correlation analysis of a box's 64 T1 components against its 64 FLAIR components, fitted on the
    training people: the 32 pairs of directions in which the two scans agree most. When the scans are linear mixtures of
    their latents it finds exactly the shared part, so it is the linear form of the same theorem. Its **T1 side** and
    **FLAIR side** are each scan's 32 variates.
  - **PCA-32:** each scan's top 32 components, a one-scan summary at the codes' width.
  - **W:** stage 257's reader (`core257.read`: stage 254's chain reader with gammas .0003 to .3, alphas .001 to 100,
    components' scale kept or evened out, block weights in steps of 1/4). Every setting is chosen per target column by
    3-fold cross-validation on the training people.
  - **People:** the bank `adni/bank_n4_96`, the images the codes were made from. Everything (components, CCA, every W
    fit) is fitted on its training split: 1,121 people, the codes' own training people. Everything is read on its val
    and test splits: 431 people the codes never trained on (the val split was only watched during training). There is
    no FreeSurfer, so nobody is dropped.
- **Three measures**, per box, on the 431 held-out people:
  - **Shared read, P(rep):** how much of the other scan's box one representation predicts. W predicts the other scan's
    64 components from the representation; P is the share of their variance it predicts (R² around the held-out mean,
    weighted by each component's variance). T1-side representations predict the FLAIR components, FLAIR-side ones the
    T1 components.
  - **Completeness gap, G(rep):** P(the representation beside the box's own 64 components, as two blocks) − P(the
    representation). It asks: once you know the representation, does the rest of the box still help predict the other
    scan? For a complete representation G is about 0.
  - **Cleanliness, Q(rep):** how much of the representation the other scan predicts. W predicts each unit (standardized
    on the training people) from the other scan's 64 components; Q is the R² averaged over the units. A representation
    made only of shared content is predicted from the other scan as far as that scan's noise allows.
  - Each is averaged over the 256 boxes and over both sides. The reference P(own 64 components) is read the same way.
  - **Intervals:** 1,000 resamples of the 431 people (seed 261), the same resamples for every representation, so every
    comparison is paired.
- **Rules.** m is each rule's margin, set by the noise check below and never below .02.
  - **R1, does the training beat the linear method?** Δ1 = P(code) − P(CCA), per seed.
    - **"the training adds":** Δ1 ≥ m with its interval above zero, in two of three seeds;
    - **"CCA does better":** Δ1 ≤ −m with its interval below zero, in two of three seeds;
    - otherwise **"no different"**.
  - **R2, all of it.** G(code), per seed.
    - **"incomplete":** G ≥ m with its interval above zero, in two of three seeds;
    - **"complete":** the whole interval of G below m, in two of three seeds;
    - otherwise **"unresolved"**.
  - **R3, nothing else.** Δ3 = Q(code) − Q(CCA), per seed.
    - **"cleaner than CCA":** Δ3 ≥ m with its interval above zero, in two of three seeds;
    - **"less clean than CCA":** Δ3 ≤ −m with its interval below zero, in two of three seeds;
    - otherwise **"no different"**.
  - **Grid-limited** (not ruled): W takes its largest gamma or its largest alpha in more than a tenth of a
    representation's fits that a rule uses (stage 257's rule, amendment A1 included).
- **Noise check, before any ADNI read** (PC, made-up boxes; `noise261.py`). Two plain explanations could move each
  statistic with no difference in content: sampling noise at 431 people, and the same content held in another form,
  which a kernel readout at 1,121 people reads more or less well (the lesson of stages 240 and 249).
  - **Worlds:** 1,121 fitting and 431 held-out people, 8 boxes. In each box T1 and FLAIR share k latents through smooth
    nonlinear maps into their voxels, and each scan has its own latents and noise. k = 4, 8 or 16, at three levels of how
    well one scan's 64 components predict the other's (about .2, .4 and .6): 9 settings, two draws each, 18 worlds.
  - **Nulls.** (a) Two representations that hold exactly the same shared latents, each through its own coupling flow
    from stage 249 (`noise249.make_flow`). In every world the curvature runs from none to the point where W recovers the
    latents from the curved form at R² .9, in three steps. Statistic: |Δ| as R1 and R3 compute it. (b) A representation that holds all
    the shared latents, curved the same way. Statistic: its G.
  - **Each rule's m** is the larger of .02 and the 95th percentile of its null statistic over all worlds, recorded here
    before any ADNI read. If any m comes out above .05, the stage stops there and goes back to the user.
  - **Power, described:** a representation missing a quarter of the shared latents, and one carrying three T1-only
    latents as well.
- **Gates** (any failure stops the job with no reads):
  - **G1:** the inputs are the ones stage 257 read. The sha256 of the three exports (s42 abfed378303b, s1 ceaa250c1733, s2
    6d1315225163) and the box map (`parcels212.npz` 9d7f0db99139) match, the bank's splits are 1,121 / 275 / 156, and
    every export holds 256 × 32 finite values for every bank person, in the bank's order.
  - **G2:** CCA is computed right. On the training people each side's 32 variates have identity covariance, and their
    cross-covariance is diagonal with the canonical correlations, within 1e-6.
  - **G3:** every feature is finite and every block has its stated width.
  - **G4:** the fitting people are exactly the training split and the reading people exactly val and test; no one is in
    both.
- **Described** (no rule):
  - the three measures for PCA-32 and for CCA, for each side alone, and the reference P(own 64 components);
  - **seed agreement:** each seed's code predicted from another seed's (W, held-out people, R² averaged over units, all
    six ordered pairs). The theorem says two seeds' codes are invertible functions of each other, so 1;
  - **cross-scan agreement of the codes:** the FLAIR-side code predicted from the T1-side code, and back (alignment, the
    training objective's own measure);
  - a map of Δ1, G and Δ3 over the 256 boxes;
  - W's chosen settings and the share of fits at each end of its grid.
- **Plain explanations, named now.**
  - **CCA is fitted to the very components the shared read predicts;** the codes were trained on the box images. The
    target favours CCA. A code can also hold shared content outside the other scan's top 64 components, which the target
    cannot see.
  - **The codes were trained to ignore shifts of up to 3 voxels.** Whatever both scans share at exact positions they
    drop by design, and the components keep it. That alone can make the codes incomplete (R2) with no failure of the
    theory.
  - **T1 and FLAIR were registered to the template separately** in this bank (stage 223: off by a median 1.4 mm at the
    deep grey). The shared content is smaller than the anatomy, for every representation alike.
  - **Scanner and session effects show on both scans,** so the theorem counts them as content, and every representation
    here may carry them. This stage does not separate them.
  - **InfoNCE at a finite temperature** does not force the two sides to be equal, so spare units can carry one scan's
    own detail at a small cost. That would show in R3 and in the cross-scan agreement.
- **What follows** (fixed now; the user decides each).
  - **R1 "the training adds":** two-view training catches shared content that CCA misses. A stage pairing boxes with
    each other (or visits) can be built on trained codes.
  - **R1 "no different" or "CCA does better":** at 32 units the training buys nothing over CCA. Region pairings can start
    with CCA, with no training. The per-box training is not proposed again without a new reason.
  - **R2 "incomplete":** the codes miss shared content their own box holds, so the theorem's first half fails in
    practice here, and blocks built by pairing such codes would miss it too. **"complete":** the codes keep, within m,
    what the box tells about the other scan.
  - **R3 "less clean than CCA":** the codes carry one scan's own detail (or hold the shared content in a form the other
    scan predicts less well). Blocks built by pairing these codes would carry it too.
- **Expectation** (written before any result). A voxel's T1 and FLAIR intensities both move nearly linearly with its
  mix of tissues, so most of what two boxes share should be linear and within CCA's reach: R1 "no different" or "CCA
  does better". R2 "incomplete", from the shift tolerance. R3 "less clean than CCA": the T1-side codes read FreeSurfer
  more than the FLAIR-side ones (MTL +.024 to +.030, stage 223), a sign of T1-only detail.
- **Cost, and what leaves the cluster.** One CPU job (32 cores, about 1 to 2 hours by stage 257's speed), no GPU. Only
  the score report (per box and pooled numbers, intervals, settings shares) and the rules text come back, each checked
  for subject IDs. Nothing per person leaves the cluster.
- **Not decided here:** any pairing stage, and training anything. The build, the noise check and the submission each
  need the user's word.

#### Build (18 Dec 12:25 to 13:15; no ADNI result exists, nothing submitted)

Asked "Build stage 261 and run its noise check on the PC?", the user said "Build it".

- **Code.** `core261.py`: the measures. Reader W is `core254.read_chain` with stage 257's grid (a test checks it gives
  exactly `core257.read`'s predictions and settings), plus CCA and P, G and Q for the point and all 1,000 resamples at
  once. `score261.py`: the job (gates, the 256 boxes in parallel, pooling, the rules, the rules text). `noise261.py`:
  the noise check. `test_score261.py` with `run_test261.sh`; `run_noise261.sh`; `job_s261.sh`, `submit_s261.sh`,
  `wait_s261.sh` (stage 257's pattern: the job always exits 0, only the report, the rules text and the log come back,
  each checked for a subject ID).
- **Readings of the rules** (fixed in the build, before any result).
  - **W centres and scales each block over every row,** as stage 254's reader does (`core254.scaled`), as in stages
    254 and 257. The held-out people's features enter that centring and scaling, never a fit or a choice.
  - **One split per box.** W chooses its settings by 3-fold cross-validation on the 1,121 and fits on all of them;
    every R² is on the 431.
  - **Grid-limited.** A fit is one target column of one box and side. A representation is judged when at least 20 of
    its fits read above .02 (amendment A1's count), pooled over boxes and sides. A rule is grid-limited when any
    representation it uses has more than a tenth of those fits at W's largest gamma or largest alpha.
  - **Q drops a unit that is constant on the training people** (none expected; the report counts them).
  - **Seed agreement and cross-scan agreement:** W alone, the target's units standardized, R² averaged over units.
  - **Gate G0 (added):** the margins file must be the full noise check's (18 worlds of 1,121 and 431 people, 8 boxes)
    with every margin in [.02, .05]; otherwise the job stops before it reads anything. This carries out "if any m comes
    out above .05, the stage stops", and the floor.
  - **Made-up boxes:** 512 voxels; 8 latents of each scan's own; a scan's voxels are its latents through a linear map
    plus a tanh layer of 32 units, its own random weights; t scales the own latents and the noise (SD .5 t). For each k
    and level, t is set by bisection on two calibration boxes of a separate draw, to within .01 of the level.
  - **"In three steps"** is read as three curvatures: none, g*/2 and g*. g* is set per world from its 8 A forms (mean
    recovery .9, within .003).
  - **Representations** are 32 units, built the way stage 249 built its codes: the k latents standardized on the
    fitting people, through the flow, multiplied back, then stage 182's mixing (each latent onto its own orthonormal
    direction, scaled .6 to 1.4). The same representation stands on both sides, as for an ideal code. A and B each
    keep their own flow and mixing at every curvature (`make_flow` draws the same parameters whatever the curvature).
  - **Null (a)** uses all nine pairs (A_i, B_j): two linear forms, linear against curved, and curved against curved.
    **Null (b)** uses the six forms' G. The power items are at no curvature.
- **Tests (made-up data only).** `basics`: CCA's identities and its invariance to a linear map of one side; P and Q
  equal scikit-learn's R² for the point and for resampled people; W equals `core257.read`; the rule words; pooling and
  grid-limited. `sanity`: a made-up box whose content is known. `noise`: the noise check end to end on a small plan.
  `standin`: the whole job on a made-up bank of 256 boxes, then each gate made to bite: G0 (a margin above .05, one
  below .02, the quick plan), G1 (checksum, order, a NaN, width, a missing array), G4 (someone in both splits) and G2
  (an impossible tolerance). Each gate stops the job with no reads.
- **Seen in the sanity test** (a made-up box with 8 shared latents, 600 and 300 people; not a result about ADNI). The
  exact latents read as complete and clean: G −.001, Q .996. Missing a quarter of them gave G +.171; three one-scan
  latents added gave Q .794. CCA's Q was .225: with 8 shared directions, most of its 32 variates are one scan's own
  directions. That is what R3 compares (how each representation fills 32 units), so the rule stands. But the
  expectation "R3 less clean than CCA" may not hold if real boxes share far fewer than 32 directions. The expectation
  stays as written.
- **The quick noise plan** (300 and 100 people, 2 boxes, one world) gave margins R1 .082, R2 .062 and R3 .185. That plan
  only tests the code; its noise is far larger than the full check's.
- **Tests on the final code** (core261.py 8131fa9698b4, score261.py 4cb6b34d405a, noise261.py a4f1a754d674): all
  four parts pass (`test_*.log`); every gate bites in the stand-in.

#### Noise check result (18 Dec 13:10 to 19:05; before any ADNI read): every margin is above .05, so the stage stops

Full plan: 18 worlds, 1,121 and 431 people, 8 boxes, 12 workers at low priority (21,323 s). `noise/margins.json`
(margins.json 873f90862f66), `noise/worlds.json`, `noise/calibration.json`, `noise/noise.log`.

- **Calibration.** t met every level within .01 (P(own) .191 to .611). g* gave recovery .897 to .902 in all 18
  worlds: about 5.5 for 4 shared latents, 2.5 for 8 and 1.7 for 16. At g*/2 the recovery was .970 to .981.
- **Margins** (95th percentile over the worlds; the floor .02 does not bind): **R1 .083, R2 .078, R3 .167.** All three
  are above .05, so by the rules the stage stops here and goes back to the user. Nothing was read on ADNI; the
  submit script refuses these margins (G0 would too).
- **Where they come from** (median, largest, by curvature pair; 0 none, 1 g*/2, 2 g*):

  | pair | P: \|ΔP\| | Q: \|ΔQ\| | G (null b, by curvature) |
  |---|---|---|---|
  | same curvature (00, 11, 22) | ≤ .002, at most .010 | ≤ .004, at most .051 | 0: −.001; 1: +.012 (at most .030); 2: +.064 (at most .082) |
  | none against g*/2 (01) | .022, at most .038 | .046, at most .150 | |
  | g*/2 against g* (12) | .043, at most .071 | .069, at most .168 | |
  | none against g* (02) | .069, at most .095 | .122, at most .289 | |

- **Curvature moves each measure one way only.** In every world and every pair the more curved form of the same
  content reads lower P (by .007 to .095) and lower Q (by .027 to .289), and its G is higher (every step up). So
  curvature alone can produce "CCA does better", "incomplete" and "less clean than CCA", the three outcomes expected
  above. It cannot produce their opposites.
- **Described.** CCA read P .008 to .021 below the exact latents in linear form (same content), with G −.001 to +.004
  (complete) and Q .09 to .47 (its 32 variates hold 4 to 16 shared directions). Power, against A0: missing a quarter
  of the latents, ΔP −.106 (median; −.163 to −.051) and G +.100 (.046 to .158); three of a scan's own latents added,
  ΔQ −.274 (−.453 to −.143). These pass the measured margins in 12, 12 and 13 of 18 worlds.
- **What it means.** At 1,121 fitting people, W charges a representation for the form its content is held in by about
  as much as for missing a quarter of that content. A trained code is a curved function of its box; CCA is linear. So
  any shortfall of the codes against CCA, in shared read, completeness or cleanliness, can be form, not content, at
  the planned margins. This is stage 249's lesson (a null needs curved re-encodings of the same content) measured on
  these three statistics.
- **Not decided here** (the user's choice). Close the stage as stopped; or amend it before any ADNI read to read only
  the outcomes curvature cannot produce ("the training adds", "complete", "cleaner than CCA"), each at m = .025 (the
  largest linear-form gap above, .021, rounded up), and call the other outcomes "not decidable". The expected outcomes
  are the undecidable ones. And "cleaner than CCA" would mostly say that CCA's 32 variates include one scan's own
  directions, not that the codes are clean.

#### Two checks after the stop (plan written 18 Dec 21:55, before any of their results; made-up data only)

The user asked in session d5a01eb4 ("Current running processes overview"): "is there anything else we can do? if cca is
linear is there a non-linear alternative?" That session answered that kernel or deep CCA would not remove the stop
(both sides would be curved, so the charge could fall on either side) and proposed two checks on made-up data.
Asked whether to send them here, the user said "Send them". Only these two checks are approved. Encoding AMIGO's people,
any ADNI read and any amendment of the rules stay the user's decisions. `check261.py`, on the PC; nothing is submitted.

- **Shared set-up.** The noise check's own worlds, t and g* (`noise/calibration.json`), maps, flows and mixings. To
  save time each box is read with the six A and B forms only (no CCA or power items): P of the six forms and of the own
  components, Q of the six forms, and G of the four curved forms (G of the linear forms was −.001 in every world and is
  not recomputed). Leaving the linear forms' G out of the pool can only raise R2's 95th percentile, so a fall under .05
  still counts.
- **Check 1, the reader's grid.** All 18 worlds, boxes 0 and 1 (36 boxes), read again at 1,121 fitting people with
  W's choices kept. Recorded per measure (P, the two-block fit behind G, Q) and per curvature (none, g*/2, g*): the
  share of fits at each end of the gamma grid (.0003, .3) and of the alpha grid (.001, 100), over all fits and over
  those reading above .02.
  - **Rule:** the fits counted are those reading above .02, at least 20 (stage 257's grid rule with amendment A1),
    pooled over the curved forms (g*/2 and g*) of one measure. If more than a tenth of them take the largest gamma, the
    36 boxes are read again with gammas 1, 3 and 10 added. If more than a tenth take the smallest alpha, alphas .0001
    and .00001 are added. The null statistics on the 36 boxes are then compared, the standard grid against the wider one. Otherwise
    the grid does not limit the curved forms, and nothing is read again.
  - **Expectation:** mostly not at the top. For 16 or 8 shared latents a gamma of .3 is already very local on 32
    standardized units. It may bind for k = 4, where the forms span only four directions.
- **Check 2, the fitting size.** Worlds with k = 4, 8 and 16 at P(own) levels .2 and .6, draw 0, boxes 0 and 1 (12
  boxes). The same 1,121 fitting and 431 reading people, plus 1,565 more fitting people drawn from the same maps
  (2,686 = 1,121 + AMIGO's 1,565), all read on the same 431. The forms are the same: each world's g*, flows and
  mixings, with the latents divided by the first 1,121 people's SDs. Components, CCA-free reads and every W fit use the
  2,686.
  - **Measures:** on the 12 boxes, the null statistics at both sizes (the 1,121 values from check 1's reads of the same
    boxes): |ΔP| and |ΔQ| over the nine pairs and G of the curved forms, pooled over the two boxes and both sides. Also
    the 95th percentile over the six worlds at each size, the ratio of each statistic between the sizes, and W's
    recovery of the latents from the g* form at both sizes.
  - **What counts:** the form charge "falls under .05" for a rule if the 95th percentile at 2,686 is under .05. This
    is six worlds of two boxes, a check, not a margin. A fall would call for the full noise check at 2,686 before any
    ADNI read; the user decides.
  - **Expectation:** the charge shrinks but stays above .05 for R3 (now up to .29); R1 and R2 probably above .05 too.
- **Cost:** check 1 about half an hour on 14 workers. Check 2 about 2 hours: each fit costs about 14 times as much,
  roughly n³.

#### Two checks: results (18 Dec 21:51 to 19 Dec 00:43, on the PC; nothing submitted)

`check261.py` (sha 9584011c1b3e) ran through `run_check261.sh` on 14 workers at nice 10 and took 2 h 52 min. Report:
`checks/check261.json` (8c31654496e0); log: `checks/check261.log`. Its plumbing test passes: a box read here equals
noise261's read to 9e-16, and the extra people leave each box's own people untouched.

**Check 1, the reader's grid: not the cause.**
- Of the curved forms' fits reading above .02, few took the largest gamma (.3): P 1.8% (of 5,165), the two-block fit
  behind G 0.5% (of 5,544), Q 0% (of 9,216). That is far under a tenth, so the rule called for no wider gamma grid.
- The smallest alpha (.001) was taken by 10.75% of P's curved fits, just over a tenth. By the rule the 36 boxes were read
  again with alphas .0001 and .00001 added. The margins did not move: R1 .0866, R2 .0825, R3 .1917 on both grids, to
  four decimals. No by-pair median or maximum moved by more than .0007. On the wider grid only 1.2% and 1.5% of the curved
  P fits took the new smallest alpha.
- Counted over all fits, about half of P's fits take the largest gamma (47% for straight forms, 47–49% for curved ones).
  Nearly all of those fits read nothing (R² ≤ .02): they are the other scan's minor components, which no setting reads,
  so the setting picked there is arbitrary. Only fits that read something say anything about the grid. If stage 260's
  part W and stage 264's twins counted their top-gamma shares over all fits, the same may hold there (not checked).
- The straight forms' Q fits all take the smallest gamma, the most nearly linear setting. That is the expected end for a
  straight target, and the grid rule does not count it.

**Check 2, the fitting size: the charge shrinks, but no margin falls under .05.**
- Margins on the 12 boxes (95th percentile over the six worlds), going from 1,121 to 2,686 fitting people, read on the
  same 431: R1 .086 → .065, R2 .081 → .059, R3 .223 → .189.
- Median ratio of each statistic at 2,686 to the same statistic at 1,121 (statistics above .01 at 1,121): |ΔP| .71
  (36), G .71 (17), |ΔQ| .86 (43).
- The straight forms read almost the same at both sizes (P up .001–.006, Q up .000–.005). Every curved form read better
  at 2,686 in every world: P up .005–.037 and Q up .004–.056. G of the g* forms fell in all six worlds, by .002–.033. W
  recovers the latents from the g* form at .81–.91 with 1,121 people and .89–.95 with 2,686.
- A rough guess from two sizes: if the P and G charges keep falling at the rate seen here (about n^−0.33 and n^−0.36),
  R2 would reach .05 at about 4,300 fitting people and R1 at about 6,000. R3's margin falls about n^−0.19, which would
  need millions.
- Why Q's charge falls so slowly. This is reasoning, not measured here. Q asks W to predict a curved function of the
  latents from the other scan's components, and two things charge curvature.
  - One is learning: a curved function of 64 inputs needs many people.
  - The other stays even with unlimited people. When the other scan holds the latents with some noise, a curved
    function of them is always harder to predict than a straight one. For normal latents, as in these worlds, this
    follows from the Gaussian Poincaré inequality, with equality only for straight functions. So "less clean than CCA"
    can come from curvature at any sample size.
  - P and G have no such part. With unlimited people, any invertible form of the content predicts the other scan
    exactly as well as the content does, and adds nothing beside the box's own components. Their charges come from
    learning alone, which is why they shrink faster.

**What it means.** The stop stands, and neither check removes its cause. W's grid is not it. Adding AMIGO's 1,565
people would cut the P and G charges by about 30%, but every margin would stay above .05. Part of Q's charge does not
go away with more people at all. The decision stays with the user: close stage 261 as stopped, or amend it to read only
what curvature cannot give (one-sided, m .025). The checks change neither option.

#### Amendment A1 (19 Dec, written before any ADNI read): read only what curvature cannot produce

Asked "Close stage 261 as stopped, or amend it to read only what curvature cannot give?", the user said "amend it". A1
replaces the rules' margins and words. Everything else stands: the measures, the people, gates G1 to G4, the
grid-limited rule (it still overrides) and the described items.

- **Why.** In the noise check, curvature alone moves each measure one way only: a curved form of the same content reads
  lower P (by up to .095), higher G (up to .08) and lower Q (up to .29) at 1,121 people. Neither a wider grid nor 2,686
  fitting people removes that (the two checks above). So a shortfall of the codes cannot be told from their form, but an
  advantage can, because curvature never produces one.
- **One margin, m = .025, for all three rules, on the side curvature cannot reach.** It is the largest gap the noise
  check found between two straight forms of the same content (the exact latents in linear form over CCA, P +.008 to
  +.021), rounded up. The two straight forms A0 and B0 differ by at most .001 in P and .002 in Q (check 1's 36 boxes).
- **R1:** **"the training adds"** if Δ1 ≥ .025 with its interval above zero, in two of three seeds. Otherwise **"not
  decidable"**.
- **R2:** **"complete"** if the whole interval of G is below .025, in two of three seeds. Otherwise **"not decidable"**.
- **R3:** **"cleaner than CCA"** if Δ3 ≥ .025 with its interval above zero, in two of three seeds. Otherwise **"not
  decidable"**.
- **Withdrawn:** the words "CCA does better" and "no different" (R1), "incomplete" and "unresolved" (R2), and "less clean
  than CCA" and "no different" (R3). Also withdrawn: "if any m comes out above .05, the stage stops there". Gate G0 now
  checks that the margins file is the full noise check's, the one A1 rests on (margins.json 873f90862f66). Its margins
  are reported, not used. Δ1, G and Δ3 are still reported for every seed, whatever the words.
- **What follows** (replaces the list above; the user decides each).
  - **R1 "the training adds":** two-view training catches shared content CCA misses at 32 units, even after paying for
    its curvature. Region pairings can be built on trained codes.
  - **R1 "not decidable":** no evidence that the training buys anything over CCA at 32 units. Region pairings can
    start with CCA, the cheaper method, and a trained code would need another reason.
  - **R2 "complete":** despite their curvature, the codes keep what their box tells about the other scan, within .025.
    The theorem's first half holds in practice here. **"not decidable":** the codes may miss shared content, or may only
    hold it in a curved form. No claim either way.
  - **R3 "cleaner than CCA":** the other scan predicts the codes better than CCA's 32 variates. This says little about
    the codes themselves. When a box shares fewer than 32 directions, CCA's later variates are each scan's own
    directions (CCA's Q was .09 to .47 in the noise check and .225 in the sanity box). So the codes are cleaner than
    CCA's full 32, not shown clean. **"not decidable":** no claim.
- **Expectation** (before any result). R1 "not decidable": most of what two boxes share should be near linear, and both
  of the old expected outcomes land here. R2 "not decidable": the shift tolerance should leave the codes short of
  complete. R3 "cleaner than CCA", for the reason just given.
- **Not decided here:** the submission (one CPU job as planned) needs the user's word.
- **A1 in the code** (19 Dec 13:23 to 13:40). `core261.words_a1` gives the words, with m .025 (`ONE_SIDED`). Gate G0
  now stops unless the margins file is the full plan's and is margins.json 873f90862f66. The submit script checks that
  too, and that this section exists. Tests on the amended code (core261.py 44ecd924403f, score261.py ce7428511d70,
  noise261.py a4f1a754d674): all four parts pass. The stand-in reads R1 and R2 grid-limited and R3 "cleaner than CCA".
  G0 bites on the quick plan and on a full-plan file that is not the one A1 rests on; G1, G2 and G4 bite as before.
  The cluster dry run is clean. Nothing submitted.
- **Submitted** 19 Dec 14:26 (the user: "Submit it"): burden-s261, 32 CPU cores, on dgxa100-d. G1 and G4 passed at the start; `wait_s261.sh` (run/wait.pid) brings back the report and the rules text.
