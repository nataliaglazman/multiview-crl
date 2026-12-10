# Stage 91: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2980–3102 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 91: where is the lesion's section lost? (no training; rules written 30 Nov about 10:50, before its code and any result; the user asked for it)

- **Why.**
  - On the quarter bank (stage 87: the lesion in one of four sections) the section is shared content. Yet the 10-unit
    codes read it at only .79–.92 (expected above .90). The codes that hold all seven factors read it worst: .79–.87,
    against .83–.92 for those that drop one.
  - TailCode pools by averaging over cells (the GAP and the tail means). It keeps how much each channel responds, not
    where. So position can reach the code only through channels that fire for a lesion in one section, and those are
    the same channels that carry its volume.
  - The proposed fix is tail moments: each channel's first spatial moments of its tail map, read by the head through
    weights that start at zero. It helps only if the backbone's map holds the section and the pooling drops it.
  - This stage finds where the section is lost, with no training.
- **Codes.**
  - Stage 87's fifteen runs: S10cb seeds 56–65 and S8cb seeds 56–60. They are on the PC.
  - Their 1,000 test subjects, read with the stored gauge, as every verdict is. Holds come from
    `causal/stage87/detect.json`.
  - Each subject's section is computed as `section_check.py` computes it: the nearest of the four centres to the
    load-weighted centre of its lesion cells.
- **Sources, per run and view.** `section_readout.py export` makes one GPU pass over the test subjects.
  - L: the code, read by 5-fold stratified logistic regression on the standardized code (section_check's readout,
    seed 0).
  - N: the code, read by an RBF support-vector classifier over the same outer folds. Its C is chosen from 1, 10 and 100
    by 3-fold CV inside each training fold; gamma is "scale".
  - P: TailCode's pooled vector, the head's input (448 features after the gauge), read by the better of the two
    classifiers.
  - G: the backbone's GAP (64 features), read by the better of the two classifiers.
  - M: first spatial moments of the trained backbone's map, computed with no training. Coordinates are scaled to
    [-1, 1] per axis. M is the better of two variants, each read by logistic regression (linear, because the proposal
    claims a linear readout):
    - (a) TailCode's tail maps at t = 2, both signs, over the interior cells (384 features);
    - (b) the raw map, over all cells (`models/moment_pool.spatial_moments`, 192 features).
- **Check first.** L must repeat `causal/stage87/sections.txt` to within .01 for every code and view. The exported code
  and GAP must equal the stage's pool exports to within 1e-4. Otherwise stop.
- **Rules.** Each step is a mean over the ten 10-unit codes and both views. It reads "yes" at a gain of .05 or more,
  "no" below .02, and is otherwise unresolved.
  - Step 1, the probe: N − L. Yes means the code holds the section in curves that the linear probe missed.
  - Step 2, the head and loss: P − N. Yes means the head drops what the pooling passes.
  - Step 3, the pooling: M − P. Yes means the backbone's map holds the section and TailCode's pooling drops it.
- **What follows, fixed now:**
  - Step 3 yes: tail moments get one training test, with rules first and Run:ai only with the user's OK. It runs on
    the quarter bank at 10 units, seeds 56–60, paired with S10cb. The moments are taken of whichever map (tails or raw)
    gave M.
  - Step 3 no and step 2 yes: the head or the loss drops the section, and tail moments would not help. The lever is the
    loss; the user decides.
  - Steps 2 and 3 no, with N at least .95: the code already determines the section, and only the evaluation's probe
    changes.
  - Anything else is described, and the user decides.
- **"Complete" from now on, on the quarter bank** (fixed here, before any later run): a code is complete when it holds
  (the seven own parts, as now) and N is at least T. T = min(.95, m − .03), where m is the median over the ten 10-unit
  codes of the best source's accuracy. For stage 87's codes this is reported as a description: how many of the four
  holders pass.
- **Described:**
  - every accuracy, per run and view;
  - the 8-unit codes;
  - holders against failures: does the trade-off sit in the head or in the pooling?
  - burden's own part read from each source (5-fold ridge), so a source that locates the lesion is also checked for
    its volume;
  - M's two variants, each on its own.
- **Expectation, written before any result:**
  - Step 1 no: N within .02 of L, because the code holds the section mostly linearly.
  - Step 2 unresolved: P a few points above N.
  - Step 3 yes: M .95 or more, against P near .90. The backbone knows where the lesion is, and invariant pooling
    keeps only part of that, through channel identity.
  - Of M's variants, the raw moments read better than the tails at t = 2. Each section holds the lesion in about a
    quarter of subjects, so the per-cell normative z-scores there are moderate.
- **Order and limits.**
  - It runs after stage 90's part A frees the GPU.
  - The export should take about 15–25 minutes for the fifteen runs. The scores then run on the CPU (THREADS ≤ 3).
  - Nothing is trained, and `runs/` is only read.
- **Files:** `section_readout.py`, `tests/test_section_readout.py` (7 tests), `causal/stage91/` (`run_stage91.sh`,
  `exports/`, `scores.json`, `stage91.txt`).
- **Started 30 Nov 11:58, about 35 minutes late.** Its queued start was meant to fire when part A ended (11:22) but
  never did.
  - The wait loop used `pgrep -f "adni_width.py part-a"`, which matched the loop's own command line.
  - It was stopped and the stage was started by hand.
  - Nothing ran before that.
- **Read 30 Nov 12:40** (11:58–12:35; `causal/stage91/stage91.txt`). The check passes exactly: L repeats stage 87 to
  .000, and the code and GAP exports are identical to stage 87's.

  | source (the ten 10-unit codes, mean of T1 and FLAIR) | section accuracy |
  |---|---|
  | L, the code, linear | .866 |
  | N, the code, RBF SVM | .938 |
  | P, TailCode's pooled vector (the head's input) | .954 |
  | G, the backbone's GAP | .976 |
  | M, first moments of the map (raw .968; tails at t = 2 .897) | .968 |

  - **Steps.**
    - Step 1 (N − L +.072): yes.
    - Step 2 (P − N +.016): no.
    - Step 3 (M − P +.014): no.
    - N is .938, just under the .95 of the written "steps 2 and 3 no" case, so none of the written cases applies.
      Described; the user decides.
  - **The code already holds the section at about .94, mostly in curves.** Stage 87's .79–.92 was largely its linear
    probe.
    - Under N, holders and failures hold the section alike: .936 against .940. Under L they read .835 against .886.
    - So the trade-off stage 87 saw is mostly a probe effect.
  - **Where the rest goes.**
    - The backbone holds the section at .97–.98; the GAP alone reads .976.
    - The code loses about .04, a little at the pooling and a little at the head.
    - The pooled vector contains the GAP, so its lower reading (.954 against .976) is likely its 448 dimensions over
      1,000 subjects.
    - Tail moments would not fix the section: the pooling keeps it.
    - Raw moments read it as well as the GAP. Tail moments at t = 2 read worse (.897), as expected: at a section's
      cells the lesion is frequent, so the per-cell gauge reads it as normal.
  - **Burden's own part** (T1, 5-fold ridge).
    - Raw moments read .50–.57 in every 10-unit code; the code reads .32–.52; tail moments read .24–.31.
    - Failures with low code values keep burden in the map: s59 .32 in the code against .52 in the raw moments, s65
      .42 against .52.
    - So the backbone keeps burden where the code drops it: the head or the loss, as found before.
    - The pooled vector's −14.97 for c8 s59 is a numerical failure of that one readout, not a reading.
  - **"Complete" with the section** (fixed before this result): T = min(.95, .978 − .03) = .948. One of stage 87's four
    holders passes (s61; N .94 / .96).
  - **8-unit codes:** N .891 against P .937. At matched width the head drops more of the section.
  - **Expectation.**
    - Step 1 no: wrong (yes).
    - Step 2 unresolved: wrong (no, +.016).
    - Step 3 yes: wrong (no).
    - Raw moments above tails: right.
  - **Reading.** On the quarter bank the lesion's section reaches the code at about .94, close to the backbone's .97–.98.
    The readout is not what loses it, so the proposed tail moments are not supported for position. What remains, for
    the section and for burden, sits after the pooling: in the head and the loss.

