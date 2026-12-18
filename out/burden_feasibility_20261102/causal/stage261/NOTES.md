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
