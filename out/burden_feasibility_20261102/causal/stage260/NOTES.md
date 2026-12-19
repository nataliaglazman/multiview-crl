### Stage 260: where does C's network drop the anatomy that the autoencoder's encoder keeps at 512 units, and do E512's seeds agree and memorise? (no training; rules written 18 Dec about 11:55, before this stage's code or any of its results; claimed 11:47; the user said "Write the rules" to "Write the rules for the no-training layer check?", then "also run the seed comparison"; desktop session 6abc8f08)

- **Why.**
  - Stage 251 read **the network**. Held out, Δ_net = M(E512) − M(c512) carries on both tables (whole +.046, own
    +.069, every seed apart); the loss and the pipeline add nothing. Δ_net also holds C's prediction term, which
    E512 cannot train with.
  - Found on reading stage 251: C's head is 448 → 100 → 512 (`warm.py`, `TailCode.head`, the hidden width fixed at
    100). c512's code is an affine image of 100 numbers, so it has at most 100 dimensions. Stage 187 fits this (held
    out, whole table): C reads .186, .200 and .182 at 20, 64 and 512 units, and the autoencoder .180, .221 and .240.
    The gap at 64 units (+.021 on both tables) is under the cap.
  - Stage 251's rule fixed what comes next:
    - find where C's network drops it, without training;
    - the fix (the autoencoder's encoder as the ADNI contrastive encoder at width) waits until E512's seed agreement
      and memorisation are read;
    - the prediction term's share is measured only if the layers do not settle it.
  - Stage 254 found that the shared box readout's grid stops early. Stage 187's reader has a small grid of its own
    and saves no settings:
    - the kernel's gamma × width is .25, .5 or 1, and its alpha .01, .1 or 1;
    - the ridge stage's penalties run from 10⁻³ to 10³.
    Stage 251's "none" for Δ_loss lies within .01 of zero.
  - **Known before these rules:**
    - every result in HANDOFF and the stage notes by 18 Dec 11:50, stage 251's reading included;
    - the gate values copied below from stages 184, 188 and 251.
    Nothing of this stage.

- **Part L: where C's network drops it** (no training; the final checkpoints of c512, stage 150, and E512, stage 251;
  seeds 42, 1, 2).
  - **Representations.** Per view, for all 1,552 subjects. Each comes from its run's final checkpoint by the export's
    own path: stage 228's `export228.load`, and the pool recalibrated on the bank's training images as
    `adni_width.export` does.
    - **C-map:** c512's backbone map (64 channels on 24³), averaged over 4 × 4 × 4 blocks to 6³: 13,824 values.
    - **C-pool:** TailCode's gauged pooled vector, the head's input: 448 values.
    - **C-hidden:** the head's 100 hidden units, after the LeakyReLU.
    - **C-code:** the head's first 512 outputs (stage 150's export).
    - **E-map:** E512's encoder before its linear map: 64 channels on 6³ after the last GELU, 13,824 values.
    - **E-code:** E512's 512 outputs (stage 251's export).
  - **Equal rank.** Each representation is cut to its top 100 principal components, written X:100:
    - columns standardized, and components fitted, on the 1,121 subjects the encoders trained on;
    - each view separately, as stage 184 reduced its wide codes (`seed_stability.reduce`).
    100 is C's hidden width and the largest rank c512 can have, so C-hidden and C-code lose nothing by the cut.
  - **Measure.** Stage 187's M held out, on both tables, exactly as stage 251 reads it: the same anchors, folds,
    resamples and readable measures (the image's), and the seeds' median per measure.
  - **Pieces** (held out, both tables):
    - **Δ_rank = M(E-code:100) − M(C-code:100):** Δ_net at equal rank.
    - **Δ_maps = M(E-map:100) − M(C-map:100):** the two networks' maps.
    - **Δ_pool = M(C-map:100) − M(C-pool:100):** what TailCode's pooling drops.
    - **Δ_head = M(C-pool:100) − M(C-hidden:100):** what the 100 hidden units drop.
    - Described, to complete the sum:
      - Δ_Eout = M(E-code:100) − M(E-map:100);
      - Δ_Cout = M(C-hidden:100) − M(C-code:100), expected about 0 because the code is an affine image of the hidden
        units.
      - Δ_rank = Δ_Eout + Δ_maps + Δ_pool + Δ_head + Δ_Cout, exactly.
  - **Words:** stage 251's.
    - carries: Δ ≥ .03, interval above 0, every seed of the first above every seed of the second;
    - none: |Δ| ≤ .01 with the interval within ±.03;
    - reverses: the mirror of carries;
    - part: anything else.
    A piece is named if it carries on both tables.
  - **Reading (fixed before results).**
    - **Δ_rank none on both tables: the cap.** At equal rank E512 reads like c512. What c512 lacks lies beyond 100
      dimensions, or in how the reader weighs a code at full width.
      - Fix: widen C's hidden layer.
      - Next: C with a wider hidden layer, a training stage with its own rules.
    - **Otherwise, each named piece:**
      - **The pooling** (Δ_pool): TailCode's whole-map and tail means drop anatomy that C's map holds.
        - Fix: a readout of the map that keeps its layout. The autoencoder's encoder is one; Part S decides whether it
          is adopted.
      - **The hidden layer** (Δ_head): the 100 hidden units drop what the 448 pooled values hold at equal rank.
        - Fix: widen the hidden layer.
      - **The maps** (Δ_maps): C's map already holds less at equal rank. C's map is trained through TailCode and with
        the prediction term.
        - Next: stage 251's step, c512 retrained with `--predict-weight 0` (training, rules then).
    - **Δ_rank carries and no piece named:** spread over C's layers. Described.
    - Anything else is described.
  - **Plain explanations, named before the results.**
    - **Averaging C's map to 6³** loses its finer layout, while E's map is 6³ by design, so Δ_maps may overstate
      what C's map lacks. If the maps are named, the averaging is named beside them.
    - **Equal weights:** the reader standardizes each column, so the 100 components of X:100 count equally. The same
      holds for every representation here. At full width the reader standardizes units without whitening them, so
      Δ_rank and Δ_net differ by design. Described: every code at full width (stage 251's values) beside its X:100.
    - **100 components keep only part of a 13,824-value map.** Described: each layer's share of variance kept, per
      view and seed.
    - **Seed noise:** the seed condition and the margins.
  - **Gates.** If any fails, Part L is not read.
    - **E (the export's path):** each recomputed C-code and E-code equals its export (stage 150's, stage 251's) within
      10⁻⁴ of that unit's SD, per view, for every subject.
    - **R:** M of c512 and E512 at full width, read in this job, equals stage 251's held out within .002: whole
      .181832 and .227639, own .118369 and .187444.
    - **T:** three seeds of every representation.

- **Part W: stage 251's words under a wider grid** (no training; stage 251's codes).
  - **The wide reader:** stage 187's, with only the grids widened, and every fit's chosen settings saved:
    - the kernel's gamma × width: 1/16, 1/8, 1/4, 1/2, 1, 2 and 4;
    - its alpha: 10⁻³ to 10², six values;
    - the ridge stage's penalties: 10⁻³ to 10⁵, 17 values.
    The old grid is a subset of each.
  - **Rule W:** stage 251's three pieces are re-read with the wide reader by stage 251's rule (c512, E512, P512 and
    ae512, held out, both tables).
    - **stand:** every piece keeps its word on both tables;
    - **change:** otherwise, each changed word named.
  - **Gate O:** the job's copy of the reader, run on the old grid, reproduces stage 251's M for the four codes within
    .0005.
  - **Described:**
    - the share of fits at each end of each grid, for the old and wide readers;
    - Part L's pieces under the wide reader.

- **Part S: E512's seed agreement and memorisation** (no training; exports only).
  - **Codes:** E512 (stage 251), c512 (stage 150) and ae512 (stage 175), seeds 42, 1, 2, for every subject (1,121
    training, 431 new). P512 (stage 251) is described.
  - **Agreement a:** stage 184's, through stage 222's copy of `seed_stability.py` with its settings unchanged, read the
    way stage 184 read its 64-unit codes:
    - each seed's whole code predicts each other seed's top 20 principal components, fitted on the training subjects;
    - K′, five folds over all 1,552 subjects, views read separately and averaged;
    - the median over the six ordered pairs;
    - intervals from 1,000 subject resamples (seed 184), shared by every arm.
  - **Margin m = .03:** stage 184's null at n = 1,552 with three seeds per arm (95th percentile of |D| .022). Stage
    184 used it for its 64-unit cell too.
  - **Rule A:** D = a(E512) − a(c512).
    - **agrees more:** D ≥ m with the interval above 0;
    - **no different:** |D| < m;
    - **agrees less:** D ≤ −m with the interval below 0;
    - anything else is described.
  - **Memorisation:** stage 188's measure, through stage 222's copy of `memorisation.py` with its settings unchanged.
    Each 512-unit code enters as its top 20 principal components, fitted on the training subjects, so that stage
    188's simulation (20-unit codes at this n) still sets d* = .027.
  - **Rule M,** for E512 and for c512, stage 188's words:
    - **memorised:** in every seed the own part's drop d ≥ d* and its memorised share ≥ .5;
    - **not memorised:** in every seed d < d*;
    - **partly:** anything else.
  - **Gate A:** stage 188's, on ae512. Its own part may drop by d* or more in at most one seed; otherwise rule M reads
    "unresolved".
  - **Gates.** If R or T fails, Part S is not read.
    - **R_S:** stage 184's 64-unit top-20 cell is reproduced: the median kernel a of c64 .653065 and of ae64 .963985,
      each within .002.
    - **R_M:** stage 188's 20-unit contrastive own-part drops are reproduced: .489357, .444611 and .460270 (seeds 42,
      1, 2), each within .002.
    - **T:** at least two seeds per arm, every export holding the same subjects in the same order.
  - **Reading (fixed before results).**
    - **The fix goes ahead** if rule A is not "agrees less" and E512's rule M word is no worse than c512's (not
      memorised, then partly, then memorised). The autoencoder's encoder becomes the ADNI contrastive encoder at width
      in the stages that follow, each with its own rules.
    - **The fix waits** if A reads "agrees less" or E512 memorises more than c512. E512 then buys anatomy at a cost in
      reproducibility or memorisation, and that cost is described.
    - Anything else (A described, M unresolved) is described, and the fix waits.
  - **Described:**
    - a(E512) − a(ae512);
    - P512's a and memorisation;
    - cross-arm a, E512 → c512 and c512 → E512;
    - P (stage 141's variance-weighted share) per arm;
    - each code's participation ratio;
    - the whole code's T1–FLAIR match on new subjects;
    - each seed's line.
  - **Plain explanations, named before the results.**
    - **Top-20 agreement favours codes that concentrate their variance** (stage 184: a contrastive code with
      participation ratio 38 against the autoencoder's 15 read .65 against .96). c512's rank is at most 100. The
      participation ratios are described beside rule A.
    - **The GPU:** c512 trained on A100s, E512 on V100s. At 20 units, CV − C on a read +.009 (stage 222), under m.
    - **Seed noise:** the margin and d* are the nulls'.

- **Expectation (before results), low confidence.**
  - Part L: the pooling named (Δ_pool about +.03 to +.05); Δ_rank carries, so not the cap (the gap was already .021
    at 64 units, under the cap); the maps none or part.
  - Part W: stand.
  - Part S: A "agrees more"; rule M: c512 memorised, E512 partly; so the fix goes ahead. Reasons:
    - E512 retrieves new subjects at top-1 .99–1.00, against c512's .72–.84;
    - E512's train–held-out M gap is .004 on the whole table, against c512's .017.

- **To build (as written before the build).**
  - `layers260.py` (cluster, GPU): Part L's representations from the checkpoints, gate E, the cut to 100
    components. Per-subject arrays stay in `$R/stage260/`.
  - `score260.py`: Part L, W and S scoring (cluster) and rules (PC), reusing stage 251's `anatomy()`, stage 222's
    `seed_stability.py` and `memorisation.py` and stage 187's reader; `test_score260.py`.
  - `job_s260_s.sh`, `job_s260_l.sh`, `submit_s260.sh` and `wait_s260.sh`, adapted from stage 251's.
  - **Checked before submission:**
    - the scorers' tests on stand-in data;
    - the layer path on the synthetic stand-in bank (a short C run at 512 units and stage 251's E512 check runs),
      with gate E;
    - a dry run of each submission.

- **Runs as two jobs.** Only aggregates come back.
  - **`burden-s260-s`:** one CPU job for Part S, reading exports only. The user's "also run the seed comparison"
    covers this submission once it is built and checked.
  - **`burden-s260-l`:** one V100 job for Part L's layers (GPU, minutes), then Parts L and W read on its CPU cores (8
    cores; 16-core requests fill a V100 node's cores before its GPUs, 17 Dec). This submission needs the user's OK.

- **Built: part S** (18 Dec 12:04, before any run; desktop session 6abc8f08). Files (sha256 prefixes):
  - `seeds260.py` (480c0515735c): part S's `score` (cluster) and `rules` (PC). The notes' "To build" named one
    `score260.py` for all three parts; part S has its own file so that it can run before parts L and W are built.
  - `test_seeds260.py` (91cf4652f2b4): 8 tests pass on the PC (13 s). They cover:
    - rule A's words at their boundaries, and the reading;
    - the plan: each wide seed predicts its own arm's other seeds' top 20, and E512 and c512 each other's;
    - stage 184's relabelling;
    - the reduction, which equals `seed_stability.reduce`;
    - the participation ratio on known cases;
    - an end-to-end score and rules run on stand-in exports in the real format, with no subject-ID-shaped string in
      the score;
    - memorisation read on the wide arms' top 20 components;
    - gates R_S and R_M failing at stages 184's and 188's real values and passing at the stand-in's own;
    - gate T stopping the reading when an arm has one seed.
  - `job_s260_s.sh` (80ddca9d9a5f), `wait_s260_s.sh` (8f256232bb08), `submit_s260.sh` (951cda137b9d, part s; part l
    refuses until it is built).
  - **Dry run passes** (`DRY=1 bash .../submit_s260.sh s`):
    - the tests;
    - the cluster's `stage222/seed_stability.py` and `memorisation.py` are stage 222's (daf32adad324, ae0cecd5ed06);
    - no measure copy sits in `stage260/`;
    - all 21 exports are present;
    - part S has not run;
    - Run:ai is logged in.
- **Submitted: part S** (18 Dec 12:05; the user: "also run the seed comparison"). `burden-s260-s` (Run:ai CPU, 16
  cores) started 12:05. `wait_s260_s.sh` (PID 2668941, log `causal/stage260/wait_s.log`) copies `seeds.json` and the
  logs back (checked for subject IDs) and writes `rules_s.txt` and `rules_s.json`.
- **Amendment A1 (18 Dec about 12:09, before any part L code exists or any part L or W result; desktop session
  6abc8f08).** Gates E and R of part L are restated.
  - **Why:**
    - c512 was trained and exported on A100s, where PyTorch's convolutions use TF32 by default, and part L runs on a
      V100. A recomputed code cannot match its export to 10⁻⁴ of a unit's SD.
    - Gate R did not say whether it reads the exports or the recomputed codes.
  - **Gate E (the export's path), now:** per view and unit, every recomputed C-code and E-code has a correlation of
    at least .999 with its export over all 1,552 subjects, and a root mean square difference of at most .01 of the
    unit's SD. A wrong path (another layer, swapped views, the gauge left unrecalibrated) misses by far more. The
    largest difference and the smallest correlation are reported.
  - **Gate R, now:** M of the recomputed full-width codes (c512 and E512), read in this job with the old reader,
    equals stage 251's held-out M within .002: whole .181832 and .227639, own .118369 and .187444. This checks the
    path and the reader together. Gate O (part W) checks the reader alone, on the exports.
  - **Labels:** X:100 is written `Cmap100`, `Cpool100`, `Chidden100`, `Ccode100`, `Emap100` and `Ecode100`, and
    the recomputed full codes `Cfull` and `Efull`.
  - Nothing else changes.
- **Amendment A2 (18 Dec about 12:12, before any part L or W code runs or any result).**
  - **The readable measures:** the wide reader reads M over the measures the old reader's image reads (stage 251's
    192 and 37), so that between the two readers only the reader changes.
  - **Part L runs as two jobs:** `burden-s260-l` (V100: the layers and gate E, minutes), then `burden-s260-l-score`
    (CPU, 16 cores: parts L and W read by both readers), which the watcher submits when the layers are done. The
    user's OK for part L covers both.

## Read: part S (18 Dec 12:22; the watcher wrote `rules_s.txt` at 12:11)

- **Gates pass:** T (three seeds each), R_S (c64 .653065, ae64 .963985: stage 184's exactly), R_M (c20's drops
  .489357, .444611, .460270: stage 188's exactly), A (ae512's own part drops by d* in no seed).
- **Rule A: agrees more.** D = a(E512) − a(c512) = +.3117 [+.3090, +.3195] (E512 .917, seeds .912–.919; c512 .605).
- **Rule M: E512 memorised, c512 memorised.** E512's own part agrees across views at .564 / .554 / .552 on training
  subjects and .097 / .065 / .113 on new ones (drops .467, .490, .439; memorised shares .83, .88, .80). c512: drops
  .418, .451, .433 (shares .87, .88, .91).
- **Reading: the fix goes ahead** (A is not "agrees less"; E512's word is no worse than c512's).
- **Expectations:** agrees more and the fix goes ahead, as written; E512 was expected "partly" and is memorised.
- **Described:**
  - P512 .957 and ae512 .972. E512 − ae512 −.055 [−.060, −.054]; P512 − E512 +.040 [+.038, +.045].
  - Cross-arm, top 20: E512 predicts c512's at .674 (median of 9 pairs); c512 predicts E512's at .567.
  - Participation ratio (512 units): E512 74–81, c512 50–53, P512 42–54, ae512 39–43 (c64 38–41, ae64 19–21).
  - ae512 and P512 are not memorised: own parts at most .025 on training subjects, drops at most .017.
- **What it says:**
  - Seed agreement follows the network: c512 .605, E512 .917; the loss adds a little (P512 .957, ae512 .972).
  - Memorisation follows the loss: both InfoNCE codes memorise, on either network; neither reconstruction code does,
    on either pipeline.
  - Adopting E512 closes the agreement gap and stage 251's anatomy gap, but keeps InfoNCE's memorised own part. That
    part is training subjects' alone, so held-out reads exclude it.
  - At 20 units the same network agreed like C (stage 222's E, .744 against CV .733; ae20 .887) and memorised like it.
    The network's gain appears only in the wide code.
- I saw ae512's memorisation lines in the job's log before the result (12:06); nothing was changed for them.

## Built so far: part L (18 Dec 12:24)

- `layers260.py` (481e003fdb45) writes one run's layers by its export's own path; `score260.py` (1b4d75bfdf3e) reads them and
  stage 251's codes with the old and the wide reader.
- **Stand-in check passes** (`check_layers260.sh` → `check_layers260.txt`; stage 251's 64³ stand-in bank, CPU):
  - a c512-like run trained 4 steps with the root's warm.py and exported with the cluster's adni_width.py;
  - stage 251's E512 check run and its export;
  - gate E is exact for both (correlation 1.0, RMS 0: same device as the export), every output has the export's
    shape, and a second call refuses.
  - The stand-in has 64 training subjects, so its cuts keep 64 components; ADNI's 1,121 give the 100 the rules name.
- Still to do before asking to submit: `score260.py`'s tests, the job, watcher and submit scripts, a dry run.

## Part X: the two seed comparisons on one test (rules written 18 Dec 12:39, before any code or result of part X)

The user, after part S: "can we also run the comparative test between the two seed comparisons?"

- **Why:** the two agreement numbers come from different tests, so .917 (E512) cannot be set against .744 (E20).
  - Part S, at 512 units: each seed's whole code predicts each other seed's top 20 principal components.
  - Stage 222, at 20 units: each seed's 20-unit code predicts each other seed's whole code.
- **The matched test, a20:** every code is cut to its top 20 principal components (seed_stability.reduce: each view
  standardized and fitted on the 1,121 training subjects). Then stage 184's a, with the cut code of each seed
  predicting each other seed's cut code (20 → 20):
  - K', five folds over all 1,552 subjects, views averaged;
  - the median over the six ordered pairs, with intervals from stage 184's shared resamples of subjects.
  - For a 20-unit code the cut keeps all of it, rotated and rescaled.
- **Arms** (each width pair on one GPU type):
  - E20 (stage 222's E, V100) and E512 (stage 251, V100);
  - C20 (stage 131's c20, A100) and c512 (stage 150, A100).
  - Described: ae20 (stage 157) and ae512 (stage 175); CV (stage 220, C on V100s).
- **Rules:**
  - **Rule W_E:** D = a20(E512) − a20(E20). "Wider agrees more" if D ≥ .03 and its interval is above 0; "no different"
    if |D| < .03; "wider agrees less" if D ≤ −.03 and its interval is below 0; else described.
  - **Rule W_C:** the same words for a20(c512) − a20(C20).
  - **Rule I:** I = [a20(E512) − a20(c512)] − [a20(E20) − a20(C20)], paired over the same resamples. Words: the
    network's gain "grows with width" (I ≥ .03, interval above 0), "no different" (|I| < .03), "shrinks with width"
    (I ≤ −.03, interval below 0), else described.
  - The margin .03 is stage 184's (its null's 95th percentile |D| was .022 at 1,552 subjects with three seeds).
- **Gates:**
  - **R_X:** recomputed in the same job, the old tests reproduce their values within .002. Stage 222's 20-unit test
    gives E20 .743810 and C20 .723885; part S's test gives E512 .917144 and c512 .605422.
  - **T:** three seeds per arm. If a gate fails, nothing is read.
- **Reading:** "wider agrees more" for E says a 20-unit E code is less reproducible than E512's 20 leading directions,
  so the width itself buys agreement. Rule I says whether the network's advantage is a wide-code effect.
- **Plain explanations:**
  - The matched test still compares different objects: a 20-unit code holds all it has in 20 directions, while a
    512-unit code's top 20 are only its leading part.
  - Top-20 agreement favours codes that concentrate their variance (stage 184).
  - GPU types are matched within each width pair, not across networks (as in part S and stage 251).
- **Expectations:** a20(E512) a little below .917 (20 predictors instead of 512) and well above a20(E20) (about
  .74): W_E "wider agrees more". a20(c512) about .55–.60, below a20(C20) (about .72): W_C "wider agrees less".
  I "grows with width".
- **Runs:** one CPU job, `burden-s260-x` (16 cores, 64G, not h1–h3), on the existing exports; aggregates only. The
  user's request covers this one submission, as "also run the seed comparison" covered part S.

## Built and submitted: part X (18 Dec 15:33, before any part X result)

- **Code:** `matched260.py` (d2f49b57d339) reuses stage 222's `seed_stability.py` (daf32adad324) and part S's
  `seeds260.load` unchanged. One `plan_pairs` call holds:
  - the matched pairs (each arm's cut code → each other seed's cut code);
  - gate R_X's old tests: E20 and C20 whole → whole, and E512 and c512 whole → top 20, both relabelled as part S did.
  - The interaction I comes from the four arms' per-resample medians over the same resamples.
- **Tests:** `test_matched260.py` (5e6ce213b070), 10 tests passing on stand-in exports. They check that:
  - the plan stays within each arm;
  - the cut is `seed_stability.reduce`;
  - I is paired, and equals the difference of the two cells' D;
  - both old tests give the same medians when read alongside other arms' targets, as stage 222 and part S read them
    (to 1e-10);
  - the words switch at the boundaries;
  - gates R_X and T stop the reading.
- **Scripts:** `job_s260_x.sh` (f1fe45ce98aa), `wait_s260_x.sh` (87a9b3f587d9), part x of `submit_s260.sh`
  (70660d682d11).
  - Unlike part S's submit, it excludes h1–h3.
  - The dry run passed: all 21 exports were on the cluster, and the measures were stage 222's copies.
- **Submitted** `burden-s260-x` at 15:33 (CPU, 16 cores, 64G, h1–h3 excluded). The watcher (PID 2793775) copies the
  aggregates back and writes `rules_x.txt`.

## Read: part X (18 Dec 15:49; the job ran 15:33–15:38 and the watcher wrote `rules_x.txt` at 15:40)

- **Gates pass.** T: three seeds per arm. R_X: both old tests reproduce exactly (E20 .743810, C20 .723885, E512
  .917144, c512 .605422).
- **Rule W_E: wider agrees less.** a20(E512) .663 (pairs .656–.700) against a20(E20) .744 (.730–.774): D −.081
  [−.090, −.076]. I expected "wider agrees more", which was wrong.
- **Rule W_C: wider agrees less.** a20(c512) .392 (.377–.406) against a20(C20) .720 (.699–.782): D −.328 [−.336,
  −.324]. As expected.
- **Rule I: grows with width.** I = +.247 [+.238, +.256]. E's network leads C's by .024 at 20 units on this test
  (.020 on stage 222's) and by .271 at 512 units. As expected.
- **Described:**
  - ae512 .836 against ae20 .886 (D −.050): wider agrees less here too.
  - CV − C20 +.010: the GPU type, under the margin.
  - The pooled share P follows a in every arm.
- **What it says:**
  - On the matched test, a 512-unit code's 20 leading directions are less reproducible across seeds than a 20-unit
    code's 20 directions. This holds for all three networks.
  - Part S's .917 for E512 came from the 512-unit predictor, the whole code reaching the other seed's top 20. It
    does not mean the seeds share their top 20.
  - Widening costs E's network far less than C's (−.08 against −.33). So the network's advantage is mostly a
    wide-code effect.
- **Plain explanation (post hoc, not tested): the cut.**
  - The last direction kept is barely reproduced in the wide contrastive codes: E512 .005 and c512 −.004, against
    E20 .143 and C20 .030 (each arm's median of the least-reproduced direction).
  - A wide code that spreads its variance (E512's participation ratio is 74–81) has neighbours of similar variance
    on both sides of the 20th direction, and their order can change between seeds.
  - ae512, which concentrates its variance (39–43), keeps its last direction (.250) but still reads below ae20.
  - The test compares a code with its leading part, as the rules' first plain explanation said.

## Built: parts L and W (18 Dec 16:05; dry run passed, not submitted: needs the user's OK)

- **Files:** `job_s260_l.sh` (bc19a08fc601; V100: layers for C and E, seeds 42, 1, 2), `job_s260_l_score.sh`
  (11ad96a4ee1a; CPU: `score260.py score`), `wait_s260_l.sh` (ddbdcbb05a58; watches the layers, then submits
  `burden-s260-l-score` and watches it, copies the aggregates back, reads the rules into `rules_l.txt`),
  `submit_s260.sh l` (39af24d2e6e3). One OK covers both jobs (amendment A2). Both exclude h1–h3; the V100 job also
  excludes dgxa100-a–d.
- **Checks:**
  - `test_score260.py` (87ec6ac5fd84): 13 tests. The old grid's predictor equals stage 187's `recross.predict_k`
    exactly, and `read` equals `retrain.read` exactly with every fit counted. Verdict words follow stage 251's.
  - The layer check passes with the PC's root `warm.py` and with the cluster's (69506dc92387; it adds options only):
    `check_layers260.txt`, `check_layers260_cw.txt` (C gate E: correlation 1.0, RMS 0).
  - The cluster's code is the PC's. Its `panel_check.py` and `pool_check.py` sit in `stage90/` (92e7c6423f08,
    2f8b736fe7ea, the PC's root copies), so the score job's import check expects that path.

## Submitted: parts L and W (18 Dec 16:41; the user: "Submit both")

- `burden-s260-l` (V100) runs on dgx1-a, not an excluded node. Its import checks passed. The first network (C, seed 42)
  finished at once, and its gate E passes (correlation .999998, RMS .002 of the SD).
- `wait_s260_l.sh` (PID 2830930, log `wait_l.log`) submits `burden-s260-l-score` (CPU, not h1–h3) when the six
  layer files are done. It then copies the aggregates back and reads the rules into `rules_l.txt`.

## Read: parts L and W (18 Dec 17:53; `burden-s260-l-score` ran 16:55–17:48 on dgx1-a, and the watcher wrote `rules_l.txt` at 17:49)

- **Gates pass.**
  - E: C's recomputed codes match within RMS .0017–.0021 of each unit's SD (correlation ≥ .999998; Amendment A1's
    gate), and E's exactly.
  - R: c512 and E512 at full width reproduce stage 251's M within .002.
  - T: three seeds of every representation.
  - O: the job's old reader reproduces stage 251's M for the four codes within .0005.
- **Part L: THE POOLING** (held out, old reader, as the rules read it).
  - **Δ_rank carries on both tables:** whole +.046 [+.033, +.060], own +.063 [+.046, +.080], seeds separated. So it
    is not the cap: at 100 components E512's code still reads more than c512's.
  - **The pooling carries on both tables:** whole +.053 [+.030, +.075], own +.057 [+.024, +.088], seeds separated.
    It is the only piece named.
  - The hidden layer: none on the whole table (+.002 [−.019, +.028]), part on own (+.003 [−.025, +.032]).
  - The maps: part on both tables, and negative: whole −.029 [−.039, −.018], own −.029 [−.041, −.018]. At 100
    components C's map reads more than E's map.
    - 100 components keep 74–76% of C's map's variance but only 55–58% of E's. So this says how the cut treats the
      two maps, not that C's backbone holds more overall.
    - Averaging C's map to 6³ could only lower it, so the averaging does not explain the sign.
  - Described: Δ_Eout +.021 whole and +.032 own (E's linear map gathers anatomy that its map's top 100 components
    miss); Δ_Cout +.000. The pieces add to Δ_rank exactly: .0205 − .0290 + .0526 + .0019 + .0001 = .0461.
  - Under the wide reader the words are the same, except that the hidden layer reads part on the whole table and
    none on own.
  - **What follows (the rules):** TailCode's whole-map and tail means drop anatomy that C's map holds. The fix is a
    readout of the map that keeps its layout. The autoencoder's encoder is one, and part S (read 12:22) said it goes
    ahead.
  - Expectation met: "the pooling named (Δ_pool about +.03 to +.05); Δ_rank carries; the maps none or part".
- **Part W: RULE W CHANGE, one word.** Under the wide reader, stage 251's loss piece on the whole table moves from
  none to part: +.010 [−.000, +.019] (old reader +.004 [−.007, +.015]).
  - Every other word stands. Δ_net carries on both tables (wide: whole +.037, own +.061). Δ_loss on own stays none
    (+.001). Δ_pipe stays none on both.
  - So stage 251's headline holds: the network carries and the loss does not. Under the wider grid the loss may add
    up to about .01 on the whole table.
  - Expectation was "stand".
- **Described: the grids.**
  - Old reader: 98% of fits picked the top kernel gamma, 100% the top alpha, and 56% (whole) or 90% (own) the top
    ridge penalty. Stage 187's grid stops early, as stage 254 found for the box reader.
  - Wide reader: the ridge stage is off its ends (0–1%), but the kernel still picks the top gamma in every fit and
    the top alpha in 70–78%. The kernel stage is being regularized toward nothing.
  - M rises by .001–.012 under the wide reader.
- M held out (whole, old reader): C's map .220, pool .168, hidden .166, code .166, full width .182; E's map .191,
  code .212, full width .228; P512 .231; ae512 .240.
