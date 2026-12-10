# Stage 167: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12227–12388 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 167: does stage 166's parcel training give each parcel's content as a block when it trains twice as long, or when each parcel's batch comes from its own block's neighbourhoods? (training; rules written 9 Dec about 10:40, before any of its code and before any result; the user asked "How can this be? The parcels can't be that bad" and "Can you think of a way to improve this", then said "Yes" to writing the rules and the batch change)

- **Why.** Stage 166's scores (read from a copy of its `score.json` at 10:11, through its own `score.py rules`; its
  owner recorded the same read in stage 166's block at 10:12, which I had not seen when writing this; noted 10:41):
  - S166 fails: 0 of 5 runs; the blocks hold 16–21 of the 57 entries (floors 0). The median block reads .58 of u;
    61% of entry-runs reach half of u, 7% are under .2.
  - Yet the whole 128-unit code holds every factor (stage 96's kernel hold) in all five seeds, every block is pure
    (32 of 32 at ≥ .80), and each block's TwoNN width is 3.5–3.6 of its 8 units.
  - The loss was still falling at 20,000 steps (seed 166: 6.99 at 2,000, 5.49 at 10,000, 4.63 at 15,000, 3.78 at
    20,000).
  - g09, the central parcel, barely trained: loss 5.4–6.0 at 20,000 against 2.5–4.9 for the others, cross-view
    r .26–.39 against .78–.99. The lesion's fixed site (27, 22, 37) lies in g10, on g09's border.
  - Two readings, not exclusive: the runs are undertrained, or each block lacks the recipe's pressure. Stage 166's
    code batches take neighbours on the whole 128-unit code, so no block is pushed to separate subjects that look
    alike in its own parcel; the recipe without code batches gives no complete codes (stage 85, E2).
- **Arms** (the synthetic main bank `bank_causal_nofield_fixedpos`; stage 151's `geometric` parcels, sha256
  51c60fb3…; 8 units per parcel; seeds 166–170, stage 166's, so every run pairs with a stage 166 run by seed):
  - **A, long:** stage 166's trainer and settings unchanged, 40,000 steps instead of 20,000, records every 2,000.
  - **B, parcel batches:** the same, with `--parcel-batches`:
    - every 500 steps, for each parcel, every training subject's 31 nearest neighbours on that parcel's block (both
      views' 8 units, standardized, `data/cluster_batches.nearest_neighbours`, as the recipe does on its code);
    - one `NeighbourhoodBatchSampler` per parcel (an anchor and 31 of its neighbours, as the recipe draws);
    - at every step each parcel's InfoNCE uses its own batch, cut and jittered for that parcel alone;
    - the loss is unchanged: the mean over parcels of InfoNCE between the T1 and FLAIR blocks.
  - **What else B changes** (limits, not tested here): each step loads 16 batches of images instead of one, so a
    step sees more distinct subjects, and a subject's parcels no longer share one jitter. A per-parcel random-batch
    arm would separate these from the neighbourhoods; it is proposed only if B passes and A does not.
  - Both arms also keep the step-20,000 checkpoint (`model_20000.pt`), which touches no training.
  - **Parity before any submission:** with `--parcel-batches` off, stage 167's `parcel_warm.py` must reproduce stage
    166's `parcel_warm.py` loss trace (GEO16, seed 166, 100 steps, deterministic on the PC). Smoke: both arms for 200
    steps on the PC's 3090, with speed and memory recorded. Until both pass, nothing is submitted.
- **Exports:** stage 166's three per run at 40,000 (trained, floor, moved by stage 165's `tag=2` shifts), and the
  trained blocks at 20,000.
- **Entries and held:** stage 166's, unchanged: 57 entries; held = the block reads ≥ .70 of step A's u in both views;
  a run passes at ≥ 52 of 57 held, including every burden and ventricle entry.
- **Rule L167 (A at 40,000: does training longer give each parcel's content as a block?):** 4 or 5 of 5 runs pass:
  **it does**; 2 or fewer: **it does not**; 3: unresolved. Marked as no evidence of training if the floors hold
  ≥ 50% of the entries.
- **Rule P167 (B at 40,000: do parcel batches give each parcel's content as a block?):** the same thresholds.
- **Rule D167 (do parcel batches add to training longer?):** held entries, B minus A at 40,000, paired by seed.
  - B above A in ≥ 4 seeds and median difference ≥ +5: **parcel batches add**;
  - B below A in ≥ 4 seeds and median ≤ −5: **they cost**;
  - |median| ≤ 2: **no difference**;
  - otherwise unresolved.
- **Rule W167 (the mechanism: do the blocks widen?):** TwoNN width of each block (as stage 166's described part),
  median over blocks and views, then over seeds, at 40,000. B − A ≥ +1.0: **parcel batches widen the blocks**;
  |B − A| < .5: **they do not**; otherwise unresolved.
- **Described:**
  - both arms at 20,000 (held per seed), beside stage 166: A's first 20,000 steps repeat stage 166's schedule, up to
    GPU nondeterminism; B at 20,000 against stage 166 is the batch change at equal steps;
  - S without g09–burden as a must entry (the lesion sits in g10);
  - a matched-width baseline: each parcel's top 8 principal components (stage 165's `components()`, k = 8, unmoved),
    and the blocks' reads as a share of them, for both arms and for stage 166's exports;
  - T166's tolerance reading for both arms; purity; whole-code completeness; per-parcel loss and cross-view r
    (g09's above all).
- **Expectation:** L does not (held about 25–35 of 57; g09 stays the weakest). P is unresolved or does not by the
  letter (held about 35–50), with g09–burden the entry most likely to fail. D adds; W widens.
- **No ADNI gate here:** ADNI parcel training stays stage 166's, which is gated on S166. Any ADNI run from stage 167
  is a new decision.
- **Cost:** 10 Run:ai A100 jobs (`burden-s167-a-sSEED`, `burden-s167-b-sSEED`): A about 6 h at stage 166's
  0.52 s/step; B measured on the smoke. Copy-back, exports and scoring on the PC. Submission needs the user's OK.
- **Built, 9 Dec 11:13 (`causal/stage167/`); not submitted.**
  - `parcel_warm.py` is stage 166's PC copy (9cbf84c8a761) plus `--parcel-batches`, `--keep-step` and
    `export --checkpoint`. Tests: 13 of stage 167's own pass (`test_parcel_batches.py`, `test_score.py`), and stage
    166's 13 trainer tests pass against the copy (`run_tests.sh`, `test.txt`).
  - **Parity passes** (`smoke/parity.txt`): without the flag, the copy reproduces stage 166's `parcel_warm.py` exactly
    (losses and records identical at steps 0, 50 and 100; GEO16, seed 166, deterministic). It ran at 10:47, and again
    at 11:05 after the change below.
  - **A build change, no rule change:** with `--parcel-batches` the training images are held on the GPU
    (`DeviceBank`, 2 × 4.2 GB), read with `Bank.images`' values and layout exactly (unit test; 6 of 6 batches
    identical on the main bank, `smoke/device_bank.txt`). Reading 16 batches a step from the memory-mapped files took
    2.4 s of the first B smoke's 2.97 s/step. Arm A keeps stage 166's reading. The rules' limit still holds: a B step
    sees 16 batches of subjects.
  - **Smokes on the 3090** (seed 166, 200 steps): A 0.74 s/step, peak 14.0 GB, loss 14.32 → 13.25 at steps 100 and
    200 (stage 166's GEO16 smoke: 13.25 at 200). B 0.65 s/step, peak 14.7 GB, loss 12.83 → 11.19; the first B smoke
    (files, 2.97 s/step) gave the same losses. At step 1 the per-parcel neighbourhoods are looser in anatomy than the
    whole code's (spread .835 against .648, median over parcels): an untrained 8-unit block sorts subjects less by
    anatomy than the 128-unit code does. Described only.
  - On the A100 (stage 166's 0.52 against 0.74 s/step on the 3090): A about 6 h, B about 5 h per run.
  - `submit.sh` (checks first; `DRY=1` stops after them), `job.sh`, `wait.sh` (copy-back, 40 exports, `score.py
    score`, then `rules` into `rules.txt`). `score_smoke.sh` runs the scorer end to end on the two smoke runs.
- **Submitted 9 Dec, 11:15** (the user: "Can you run it for me"). `DRY=1` first: every check passed (runai logged in,
  no `burden-s167` job, the run names new on both machines, warm.py 69506dc92387, `stage145/crop_warm.py` and 67 code
  files equal). Then `submit.sh` copied `stage167/parcel_warm.py` (4dfb564afef3), `geo_parcels151.npz` (51c60fb303c7)
  and `job.sh` (391a3139d4ea), created `burden-s167-a-s166`…`s170` and `burden-s167-b-s166`…`s170`, and started
  `wait.sh` (`wait.log`; first poll 11:15: all ten not started yet).
- **Reading fixed 9 Dec, 16:16, before any stage 167 result: the per-block rule stands** (the user: "Ok", after asking
  "So what makes the most sense?"). L167 and P167 count all 57 entries, lr's and brain's included. They are not
  relaxed to local entries only, with lr and brain judged from all blocks together.
  - Why: stage 166's two-view result promises a block its parcel's whole shared content only with negatives drawn
    independently of the rest of the code (whole-code batches pay a block only for what the code as a whole still
    lacks; B's pay it for what the block itself lacks). A166 reads GLOBAL and ASYM, ADNI's counterparts of brain and
    lr, from each block. The blocks use about 3.5 of their 8 units (stage 168's E7), so copies of lr and brain cost
    little.
  - The joint read (all 16 blocks together; stage 168's E5: lr .97, brain .79) is described beside the rules, not a
    pass mark.
  - Entries per factor (step A, u ≥ .30 in both views): brain 13 (not g02 at .299, g12 .15, g15 .14), lr 15 (not
    g09, .24), sulcal 15, temporal 7, thickness 4, burden 2, ventricle 1.
  - What follows, by B's result (any new run needs the user's OK): B holds lr and brain in each block → B's batches
    are proposed for ADNI parcel training. B holds lr but not brain's own part → reported as a precision limit on a
    small signal (brain's u is .36–.51 in its entries), not redesigned. B does not hold lr → the next arm is random
    batches, the theory's own setting, with rules first.

- **Read 10 Dec 05:31** (`rules.txt` and `score.json`, written by `wait.sh` at 02:49; all ten runs finished, 40
  exports). **L167 does not, P167 does not, D167 no difference, W167 they do not widen.**
  - L167: 0 of 5 runs pass; A holds 38, 39, 39, 42, 43 of 57 (median 39); floors 0.
  - P167: 0 of 5; B holds 36–39 (median 37); floors 0.
  - D167: B − A by seed (166–170) −6 −4 +0 −2 −1, median −2: no difference.
  - W167: median block TwoNN width A 3.99, B 3.79 (B − A −.19).
  - **Described: the two arms trade lr for sulcal**, in every seed. Held per factor, A | B (range over seeds): lr
    3–4 | 15 of 15; sulcal 14–15 | 0–1 of 15; brain 11–13 | 12–13 of 13; thickness 4 | 4 of 4; temporal 4–7 | 4–5
    of 7; burden 1 | 1 of 2; ventricle 0 | 0–1 of 1. B's lr reads .63–.95, at or above u in every parcel (.87–.95
    where u is .84–.93); A's read .00–.67 there (one .78) and are held in g02, g12 and g15, where u is lowest (and once each in g01 and g05). B's sulcal reads .04–.49 against u .34–.61; A's are mostly above .70 of u.
  - Counting an entry held if either arm holds it in the same seed gives 51–56 of 57, so neither factor needs more
    than the block's width; but no run would pass even then, because g09–burden is held in neither arm (A .07–.10,
    B −.01 to .02, against u .56). g10–burden is held in both. g09–ventricle reads .38–.45 against .41 needed.
  - At 20,000 B led (22–25 held against A's 16–21, which equal stage 166's); by 40,000 A gained about 22 and B about
    15.
  - Matched width: the blocks read a median 1.26 (A) and 1.28 (B) of their parcel's top 8 components (stage 166's
    blocks .76). T166: A drops .168 (unresolved), B .141 (tolerates), against the components' .289.
  - g09 still trains least: loss 4.6–4.9 in A and 5.8–6.4 in B, against 1.7–2.8 and 2.2–4.9 for the other parcels;
    cross-view r .53–.69 (A) and .17–.48 (B).
  - Every block is pure; the whole code holds every factor in 9 of 10 runs (not B s166). One described value is
    missing (B s168, FLAIR g09 purity: 31 of 31 counted). The scorer's process pool lost a worker once and finished.
  - Against the expectation: L as expected (no), with more held (38–43 against the 25–35 guessed); P no, at the
    bottom of the 35–50 guessed; D and W not as expected (no difference, no widening).
  - **The 16:16 branch:** B holds lr in every block and brain in 12–13 of 13, the branch that proposes B's batches
    for ADNI parcel training. That branch did not foresee B losing sulcal in every parcel, so B is not proposed as
    is; why B drops sulcal is not known yet. **Reference arm for stages 169–171** (more held at 40,000, median over
    seeds): **A** (39 against 37).
  - **Why the trade (post hoc, described only; 10 Dec 05:36; the user asked "Can you explain why this tradeoff is
    happening"):**
    - It is not forgetting: at 20,000 B already held lr in 15 of 15 parcels and sulcal in 0, and A held lr in 2–3
      and sulcal in 3–10, which rose to 14–15 by 40,000.
    - `batch_spread.py` (`batch_spread.json`) asks how much each factor still varies inside each arm's batches. It
      takes the anchor plus its 31 nearest neighbours among the 1,000 test subjects, on the whole code (A) or on each
      block (B, median over parcels other than g09), with standardized columns. Spread is the factor's
      within-neighbourhood variance as a share of its total (1 = random batch, 0 = matched). Medians over seeds:
      - A, whole code: lr .71 untrained → .17 at 20,000 → .19 at 40,000; sulcal .96 → .85 → .65; brain .09 and
        thickness .14 at 40,000.
      - B, own block: lr .88 → .45 → .34; sulcal .96 → .89 → .83; brain .13, thickness .16 at 40,000.
    - Reading: InfoNCE pays a block only for what still tells the subjects in its batch apart. Once the whole code
      carries lr (jointly .97, stage 168's E5), A's whole-code neighbours share lr, so no block is paid for it;
      with brain, lr and thickness matched, sulcal is what is left to separate A's batches, and A learns it late.
      B's neighbours on its own, noisier block still differ in lr (.34). lr is the strongest signal a parcel shows
      (u .84–.93; its top 8 components read it at .43–.87, against .11–.25 for sulcal), so it is learned first.
    - Limits: neighbourhoods are on the test subjects' exports, not the trainer's training-subject neighbourhoods.
  - **Correction, 10 Dec 05:46: B is learning sulcal, later; the trade is a race in B and structural in A**
    (described only; the user asked "Is there a way forward without the mixing batches idea?"). The 05:36 note's
    "never learned in 40,000 steps" was wrong: it read the held counts only.
    - The scorer's own reads (kernel R² of the unique part, lower view, as a share of u, median over the factor's
      entries; per seed): **B sulcal .00–.06 at 20,000 → .29–.42 at 40,000** (held needs .70); **A lr .37–.44 →
      .44–.48**, flat. A sulcal .51–.81 → 1.04–1.36; B lr .95–.98 → 1.01–1.02; brain .59–.75 → .95–1.35 in both.
    - The training record (ridge R² of the full factor every 2,000 steps, lower view, median over entry parcels):
      B learns lr between 6,000 and 16,000 steps (.14 → .77), then sulcal (.04 at 10,000, .11 at 20,000, .34 at
      40,000), rising in every seed over the last 10,000 steps (+.08 to +.16 per 10,000). A's lr creeps (+.01 to
      +.11 per 10,000; .26 at 40,000) while A's sulcal rose from 10,000 on (.10 → .65).
    - So B learns the factors in order of strength and had not finished the second by 40,000; A's lr is starved by
      its batches (matched, spread .17–.19) and barely moves. Training B longer is the plain way forward that this
      predicts; it does not touch g09–burden, whose unique part both arms read at about 0 at 40,000 (the record's
      full-factor read of burden from g09 is .55–.59, through what burden's parents explain).

