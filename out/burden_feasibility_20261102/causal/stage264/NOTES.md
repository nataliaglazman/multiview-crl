# Stage 264: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 18 Dec 13:31 by desktop session b73a1a23 (a fork of d5a01eb4); rules written 18 Dec 13:34, before any code or
result. This session drew stage 221's per-box measures as a figure (`figures/box_identifiability/`, from stage 221's
saved report). Its middle column, seed agreement (median R² .75, range .63–.86 over the 256 boxes), had no reference
from untrained networks, so it could not say that training made the codes agree. Asked "Write the rules for an
untrained-code reference stage?", the user said "Write the rules".

### Stage 264: do stage 221's box codes agree across seeds more than the same networks did before training? (no training; one CPU job; no FreeSurfer or other labels)

- **What the result decides:** what the figure's middle column may say. If the untrained networks agree about as
  much, the column shows what any network finds in a box, not what training identified.
- **Why a reference is needed.** Two plain reasons codes can agree without training:
  - Two networks given the same box see the same image. What varies most between people in a box (how much fluid or
    tissue it holds, scanner differences) can reach both codes even with random weights.
  - Stage 221 reads agreement on each code's shared part only. A narrower part made of a few strong directions is
    easier to predict, so widths must be matched before two kinds of code are compared.
- **Terms.**
  - **Box:** one of stage 212's 256 grid boxes (GEO256), about 21 mm across.
  - **Trained codes:** stage 218's per-box codes after 160,000 steps (32 units per box; seeds 42, 1, 2), from both
    views: the T1-side code (computed from the T1 box) and the FLAIR-side code. These are stage 221's codes and the
    figure's (`adni/stage218/exports/s{seed}_160k.npz`).
  - **Twins:** the same networks before any training step, exported by stage 213 from each run's `model_0.pt`
    (`adni/stage213/exports/s{seed}_untrained.npz`). Stage 218's runs continue stage 216's, which continue stage
    215's, which continue stage 213's, so each twin is exactly where its trained code started. The twins are on the
    cluster already; nothing is trained.
  - **Shared directions:** stage 221's, unchanged (`adni_width.unseen_variates`). CCA (canonical correlation
    analysis) of a code's T1-side units against its FLAIR-side units, on four fifths of the training people. A
    direction is kept when its correlation between the two scans, on the held-out people, is above .5 and above the
    95th percentile of shuffled pairings. (The keep test looks at the held-out people's two scans, never at seed
    agreement; both kinds of code are treated alike.)
  - **Shared part:** the kept directions' T1-side values, in CCA order, for every person. Stage 221 swapped the shared
    part for a chart (a curved compression to fewer units) in 16, 13 and 15 boxes (seeds 42, 1, 2). This stage uses
    the kept directions in every box, so both kinds of code are built the same way.
  - **Seed agreement, A:** for one box, one kind of code and one target seed, how much of that seed's shared part the
    other two seeds' shared parts predict: R² on the held-out people around their mean, averaged over the target's
    directions, then over the two other seeds. Trained codes are predicted from trained codes, twins from twins.
  - **Matched width, k:** for each box, the fewest kept directions among its six codes (three trained, three twins).
    The matched read uses each code's first k kept directions, as predictors and as targets. **(Withdrawn by A2,
    below: only the targets are cut to k; each predictor is the other seed's whole shared part.)**
  - **W:** stage 257's reader (`core257.read`, as stage 261 uses it): kernel ridge with gammas .0003 to .3 and alphas
    .001 to 100, every setting chosen per target column by 3-fold cross-validation on the training people.
  - **People:** the bank `adni/bank_n4_96`, as in stage 221. Everything is fitted on its 1,121 training people (the
    codes' own training people) and read on its 431 val and test people, whom no code trained on.
- **Rule R264** (matched width, read with W; each trained seed against its own twin):
  - d(s) = the median over the boxes of A(trained, seed s) − A(twin, seed s).
  - **Interval:** 1,000 resamples of the 431 people (seed 264). The predictions stay fixed, and the same resamples
    serve both kinds of code, so the difference is paired.
  - A seed **agrees more after training** when d(s) is at least .05 and its 95% interval lies above zero. It **agrees
    less** when d(s) is at most −.05 and its interval lies below zero.
  - **Verdict:** "training raises seed agreement" when 2 or 3 seeds agree more; "training lowers seed agreement" when
    2 or 3 agree less; otherwise "training changes seed agreement by less than .05". **(A1, below, adds
    "unresolved".)**
  - **Why .05.** It is a size, not a noise bound. Box agreements in the figure spread from .63 to .86; a change under
    .05 would not let the figure credit the agreement to training.
  - **Boxes with no shared part:** a box where any twin keeps no direction has k = 0. It is left out of the medians and
    counted. If more than 64 boxes are left out, the verdict adds "in the N boxes where every code shares something".
#### Amendments A1 and A2 (18 Dec 13:49, before any code ran on ADNI and before any result)

- **A1:** when 2 or 3 seeds' intervals are wider than ±.05, the verdict is "unresolved", not "training changes seed
  agreement by less than .05". A wide interval cannot show that a change is small.
- **A2:** in the matched read only the target is cut to its first k directions; the predictor is the other seed's
  whole shared part.
  - **Why.** The made-up test (`test_score264.py`, basics) showed that cutting the predictor too makes a fully
    reproducible code look irreproducible when its directions are about equally strong. Each seed's first k directions
    are then a different slice of the same content, and one seed's slice cannot predict another's.
  - On a made-up box whose trained codes hold six clean shared latents and whose twins hold two noisy ones, the
    withdrawn read gave trained − twins −.10: the trained codes lost for the wrong reason. The amended read gives +.80.
  - The rule still asks the same question: does each seed's strongest shared content (its first k directions, k
    matched across the six codes) turn up in the other seeds' shared parts?
  - W chooses its settings per column, so the matched read is the first k columns of the whole read's fit, with no
    extra read. Stage 221's reader chooses one setting per block, so it reads the cut targets apart (described).

#### Amendment A3 (18 Dec 13:52, before any code ran on ADNI and before any result)

- The sentence "A seed whose interval is wider than ±.05 counts as neither more nor less" (in the noise item below) is
  withdrawn. A wide interval now blocks only the small-change reading:
  - a seed whose d(s) passes the margin with its interval clear of zero still agrees more (or less), however wide the
    interval;
  - a seed that does neither, with an interval wider than ±.05, is **unresolved**, and A1 gives the verdict
    "unresolved" when 2 or 3 seeds are.
- **Why.** In the made-up test (six boxes, 200 read people) the trained codes led their twins by +.65 to +.76, with
  intervals from [.61, .74] to [.70, .83], and the withdrawn sentence read that as "unresolved". It was meant to stop a
  wide interval passing as a small change, not to hide a large one.
- **Also built in:** the scorer checks reader W by a digest of `core257.read`'s source and W's settings, not by the
  whole file. The PC's `core257.py` (12:32) and the cluster's (07:14) differ only in `held_to_old`, stage 257's own gate
  fix, which this stage does not use; the digests match (f574b3d24577).

- **Noise, before the rule.** A single box's paired reads at n = 1,019 had 95% intervals of about ±.016 (stages 211
  and 212). d(s) is a median over up to 256 boxes of paired differences on 431 people, so its interval should sit well
  inside ±.05. The job measures it. A seed whose interval is wider than ±.05 counts as neither more nor less. **(Withdrawn
  by A3, above.)**
- **Gates** (the scoring stops if any fails, and says which):
  - stage 221's report says it read the 160,000-step codes;
  - each export holds every bank person in the bank's order, with finite codes (stage 221's `load_export`);
  - each twin's saved description says untrained, its seed, and stage 213's run of that seed;
  - every unit of every code varies across the training people (a constant unit would break the standardization);
  - **the shared parts rebuild:** for the trained codes, each box's count of kept directions and its first direction's
    correlation between the scans equal stage 221's saved values. The first direction must agree within .0005 (it was
    saved to 4 places); a count may differ only where a direction's correlation lies within .0005 of its threshold;
  - **stage 221's agreement rebuilds:** stage 221's own reader (`block_r2`) on the rebuilt trained shared parts gives
    stage 221's saved seed agreement within .002, in every box that no seed charted;
  - the twins' codes differ from the trained codes.
- **Described** (no rule):
  - **the figure's own measure** for both kinds: A on each code's whole shared part, widths not matched, with each
    kind's count of kept directions beside it. A count of kept directions is not a number of latents (stage 221's
    count was withdrawn on 16 Dec); it is shown only to say how far apart the widths are;
  - the figure's other two columns for the twins: the first direction's correlation between the scans (trained .91,
    shuffled pairs .09) and the share of the shared part that five components of the other 255 boxes predict
    (trained .08);
  - d per box and k per box, on the brain;
  - the share of boxes where training raises A by at least .05, and the share where it lowers A by as much;
  - both reads (matched and whole) with stage 221's reader beside W;
  - **grid-limited:** W takes its largest gamma or its largest alpha in more than a tenth of a kind's fits that the
    rule uses (stage 257's count with its own amendment A1, as stage 261 uses it). The verdict then carries
    "(grid-limited)".
- **Expectation** (written before any code or result):
  - The twins' first shared direction also correlates highly between the scans (above .8): fluid and tissue show in
    both scans and reach any network. If so, the figure's left column says the scans share content, not that training
    found it.
  - The twins keep fewer shared directions than the trained codes, and their shared parts are more global (other boxes
    predict more of them).
  - At matched width, about even odds between "training raises seed agreement" and "changes it by less than .05";
    "lowers" is unlikely. On the whole shared parts (the figure's measure) the twins may agree as much as the trained
    codes, because their parts are narrower.
- **What follows.**
  - "Raises": the middle column shows the twins beside the trained codes (both read with W, at matched width), and the
    figure can say that other seeds find the same content, more than untrained networks do.
  - "Less than .05" or "lowers": the middle column cannot credit training. Drop it from the identifiability figure, or
    show it only with the twins beside it, worded as what any network's shared part does.
  - Either way the left and right columns get their twins (described here), and the figure cites stage 264.
  - The study's adopted box code is now stage 256's (a two-view head on frozen SimCLR features; adopted 18 Dec 13:22).
    If the figure moves to that code, the code needs the same reference. Its untrained heads exist on the cluster, but
    it has no export in stage 218's form yet.
- **Job and data.** One CPU job on Run:ai (16 cores; no charts, so cheaper than stage 221's 2–3 hours), after the
  user's OK. It writes `adni/stage264/` on the cluster. Only the score report (per-box and pooled numbers, intervals,
  settings at the grid's ends) and the rules text come back to the PC; codes and per-person values stay on the cluster.
- **Build** (18 Dec 14:06; the user: "Build it"). Submitted 15:25 (below).
  - `score264.py`: G1, G2 and G5 at load (the six exports' and stage 221's report's checksums, the people in the bank's
    order, finite codes, each export's saved description, reader W's digest). Pass 1 builds each box's six shared parts
    with stage 221's own call, then G3. Pass 2 reads each box (one W read per kind and source seed; stage 221's reader
    for the described items), then G4. Then the other-box shares (stage 221's `global_shares`), the rule and the
    described items.
  - `test_score264.py`, run by `run_test264.sh` (no ADNI data). Both parts pass on `score264.py` f8d30c370f84:
    - **basics:** R² per column against scikit-learn, point and resamples; the words with A1 and A3; the shared part
      equals stage 221's `box_width` without its charts (the same array, count and correlations); W on joined targets
      equals W per target and `core257.read`; the matched read equals W reading the cut targets alone; the old reader
      is `block_r2`.
    - **standin:** three made-up banks (400 fitting and 200 read people, 6 boxes, 32 units), each with a stand-in
      stage 221 report made by stage 221's own functions:
      - twins noisier than the trained codes: "training raises seed agreement (grid-limited)", d +.249, +.262, +.253
        (the twins' fits took W's largest gamma in 15%);
      - twins equal to the trained codes plus a little noise: "training changes seed agreement by less than .05",
        d +.000 in each seed;
      - twins cleaner: "training lowers seed agreement (grid-limited)", d −.258, −.256, −.260;
      - every gate made to fail once: a count and a first direction stage 221 did not save (G3); a seed agreement off
        by .01 (G4; the same in a box one seed charted is not checked); stage 221 on the 80,000-step codes, and a twin
        saved as another seed (G1); a constant unit (G2); a twin equal to its trained code (G5).
  - The tests found the two flaws that A2 and A3 fix (above), before any run on ADNI.
  - `job_s264.sh` runs on the cluster and always exits 0; its last line says DONE or FAILED. `submit_s264.sh` makes
    read-only checks, then copies `score264.py` and `job_s264.sh` into `stage264/` and submits `burden-s264` (CPU,
    16 cores, 32–64 GB); `DRY=1` checks only. `wait_s264.sh` polls every 5 minutes and copies back score.json,
    rules.txt and the log, each checked for a subject ID.
  - **Dry run (14:06): every check passes.** The cluster's six exports and stage 221's report are the pinned files; the
    modules the job imports from `stage221/` and `stage254/` equal the PC's; the cluster's `core257.read` has the pinned
    digest; the bank's id files exist; runai lists jobs; no job, log or result of this stage exists.
  - Expected run time: about an hour on 16 cores (scaled from the stand-in's timings, not measured at full size).
- **Submitted** 18 Dec 15:25 as Run:ai `burden-s264` (the user: "Submit it"): `score264.py` f8d30c370f84 and
  `job_s264.sh` 5d221162e79e copied to `stage264/` with checksums checked; every check of the submit script passed again.
  Running at 15:25:52 on 80 visible CPUs (16 requested). G1, G2 and G5 passed at load: 1,121 fitting people, 431 read
  people, 256 boxes, six codes. The job's image has scikit-learn 1.9.0 (the PC's tests ran on 1.7.2); G3 and G4 check
  that stage 221's counts, first directions and seed agreement are rebuilt there. `wait_s264.sh` watches it (PID in
  `run/wait.pid`, its log `run/wait.log`).
