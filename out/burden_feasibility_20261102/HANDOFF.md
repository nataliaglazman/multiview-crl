# Burden feasibility: handoff (rewritten 27 Nov 2026)

This file holds what matters now: the goal, how to run things, the findings the paper rests on, what is running and
what comes next. The full history to 27 Nov, merged from both sessions' copies, is in `HANDOFF_archive_20261127.md`.
Its section 7 (items 1–70) and section 9 (each stage's rules, written before its results) are the record behind
everything here. Item and stage numbers below, and "HANDOFF section 9" in scripts' docstrings, refer to that archive.
Repo-wide conventions are in `CLAUDE.md` at the root.

## 1. Where things stand

- **The paper: "identifiable in theory, missed in practice".** Yao et al.'s multiview theorem says a contrastive code
  as wide as the shared content (matched width) is a one-to-one function of that content. On a synthetic paired
  T1/FLAIR brain-MRI bank with a known causal model, the matched-width code (8 units for 7 factors) keeps all seven
  factors in only about half of training runs, and no change to training fixes that.
- **The method: identify wide, chart narrow.** Train slightly wider (10 units), keep the run whose code best
  predicts the other runs' codes, and compress it with a non-linear chart. On fresh seeds (stage 85) the wide codes,
  the pick and the label-free width (7) replicate, but the chart at the rule's width (|C|) dropped a factor in 2 of 5
  codes (rule E1 fails), and in 4 of 4 with the lesion in one of four sections (stage 87, S1 fails). One unit wider
  it has held in 17 of 17. Where the lesion's position is shared, complete wide codes are rare (sections 4 of 10,
  drawn bank 0 of 19), and without code batches there are none.
- **30 Nov, 09:29:** stage 86b (seed 4 to 180,000 steps) submitted as `burden-s86b-cont` (one A100, about 6–9
  hours). A watcher on the PC scores it when its log says DONE (`causal/stage86b/wait.log`, then `summary.txt`).
  Stages 85, 86 and 87 are read (section 6, items 71–73).
- **30 Nov, about 10:15:** stage 90's rules are written (the label-free width on ADNI, section 6). Part A runs on the
  PC; B and C wait for the user's OK to use the cluster.
- **30 Nov, about 10:50:** stage 91's rules are written (where the quarter bank's section is lost; no training;
  section 6). It runs on the PC after stage 90's part A.
- **30 Nov, 12:49:** stage 90 C (three ADNI code-batch seeds at 20 units) submitted as `burden-s90-c`.
- **30 Nov, about 13:00:** stage 92's rules are written. It covers the quarter bank at 11 units (two Run:ai jobs) and
  the backbone's shared part charted (PC, no training); section 6.
- **Paper draft:** the theory section is `paper/theory-matched-width-draft.tex` (four `\todo` notes for the user).
- **Not committed:** everything since `79ba8bc` in this checkout (stages 75–77, 84–86, `pool_check.py`,
  `panel_check.py`, `continue_check.py`, `warm.py --sufficiency-weight`, tests). The other session's work (stages
  78–83, items 63–66) is on `fork/temporal009-attention-full-width` at `7fab9e7`. Merge and commit only when the user
  asks; the archive already holds both sides' text.

## 2. How we work with the user

- **Rules before results.** Every stage gets written rules (what counts as works and fails) and an expectation in
  this file before any of its results exist. A change after that is recorded with its reason, and only before results.
  Read results against the rules; report misses plainly.
- **Ask before:** any new Run:ai submission, any commit or push, anything destructive. Commit only when asked; name
  files explicitly in `git add` (the tree holds the user's unrelated uncommitted work); end messages with the
  attribution line.
- **Agents run on the PC directly** (`ng24@sie114-u-pc`, RTX 3090, repo `~/projects/multiview-crl`) and reach Run:ai
  over `ssh aicheadnode`.
- **Never edit `run_pc.sh` in place while a stage runs:** bash reads it by offset. Edit a copy and `mv` it over, or
  append below the running block.
- **Run heavy reports one at a time** (`style_audit.py`, bundles, audits): 16 CPUs, and each uses many threads.
- **Another Claude session may be working in the same tree** (it writes under `causal/stage78`–`83`). Do not touch
  its files; agree stage numbers before using one (the next free number is 93).
- **Writing style:** define every term at first use; plain words and short sentences; numbers as T1 / FLAIR.
- **Keep this file current:** a stage's rules before its results, its reading as a finding after.

## 3. Setup

### Data

- **`bank.py`** renders synthetic subjects: 64³ volumes, 2,000 / 400 / 1,000 train / validation / test subjects.
  Each subject has 7 anatomical factors drawn from a known causal model (an SCM, structural causal model):
  ```text
  brain → ventricle → burden → temporal ← thickness ← brain;  temporal → sulcal;  lr (left–right) alone
  ```
  Each child is `leaky_relu(weighted parents) + 0.4 × its own noise`. A factor's **own part** is that noise: the
  variation its causes do not explain. Each view (T1, FLAIR) has its own style (gain, bias, noise level), drawn
  independently, so style is not shared content.
- **`bank_causal_nofield_fixedpos`, the main bank:** the multiplicative intensity field off, the lesion at a fixed
  site. The shared content is the 7 factors (|C| = 7). Matched width under the cosine is |C| + 1 = 8 units.
- **`bank_causal_nofield`, the drawn bank:** the same with the lesion's position drawn, so |C| = 10 (the factors and
  the lesion's x, y, z); matched width 11. Its position is a near-unique fingerprint that takes about half a narrow
  code (item 39), which is why the fixed bank became the main one.
- **`residual_bank.py`** adds each view's normative residual (the scan minus the training mean and its first 16
  principal components).
- **ADNI:** `adni_bank.py` writes paired ADNI scans in the same layout for `warm.py --real` (stage 68, Run:ai).

### The model and the frozen recipe

- **`warm.py BANK RUN cold STEPS EVERY [options]`** trains one encoder pair.
- **The frozen recipe** (every matched-width and wide run since stage 64):
  ```text
  --pool tail --t1key t1_04 --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
  --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units N --seed S;  20,000 steps, evals every 2,000
  ```
  - Input: the scan and its normative residual as two channels. Separate T1 and FLAIR conv backbones give a 64-channel
    16³ map.
  - TailCode pooling (`--pool tail`): the map's average (GAP) plus rectified tails over the interior cells, 448
    features, a per-view BatchNorm gauge, then a head shared by the views; the code is its first N outputs.
  - InfoNCE (temperature .1, cosine on codes standardized per batch, the other view's codes as negatives).
  - Code batches: every 500 steps each batch is rebuilt as an anchor and 31 of its nearest subjects in the current
    code (no labels), so the loss pays for what the code does not yet separate.
  - Independent jitter: each view gets its own random 2-voxel / 3° move every step.
  - The prediction term: each view's code predicts the other view's whitened GAP (from a momentum copy) through a
    linear map.
  - Each of the residual, the jitter and the prediction term is needed; the tails keep a narrow code linearly
    readable; code batches beat uniform batches on everything (items 41, 42, 44).

### Holding all seven factors: the rule

- A code **holds** when, on the 1,000 test subjects and in both views, the own-parts spectrum's last value (the R² of
  the least-recovered direction of the seven own parts) and the ventricle–burden worst direction are each at least
  .40 (`holds.py`, `own_directions.py`, via `pool_check.py`). "Last value" near 0 means one own-part direction is lost.
- Raw factor R² misleads on the causal bank (a code can read burden .73 from its causes alone); read own parts.

### Tools in use

| tool | what it does |
|---|---|
| `causal_bundle.py RUN OUT.npz` | a run's test codes, latents and own parts (needed by every score below) |
| `pool_check.py export / detect` | exports codes and GAP (`causal/pool/RUN.npz`); `detect OUT.json LABEL=RUN...`: holds, last values, worst direction and ρ1 per run, by cell |
| `panel_check.py` | cross-seed completeness (stage 84 A), the chart-width rule (84 B), and stage 85's `panel` and `pipeline` |
| `chart_check.py` | the non-linear chart of a wide code (`--units U`, `--certificate`: held-out rebuild error with a bootstrap bound) |
| `continue_check.py`, `long_check.py` | trajectories of continued runs (stages 86, 81) |
| `style_audit.py OUT.json RUN...` | each view's gain, bias and noise read from the code against a null |
| `gap_content.py` | factors read from the code and from the backbone's GAP (stage 77) |
| `eval.causal.tabular_benchmark`, `block_tabular.py` | downstream: effect estimation (AIPW, linear and rbf learners) and causal discovery with tabular variables |

### Running things

- **Python and paths:** `/home/ng24/miniconda3/envs/monai_env/bin/python`, from the repo root, with
  `PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.`. Tests: `python -m unittest
  tests.test_NAME` (no pytest). Results stay on the PC (`runs/`, `logs/`, `causal/`; `*.json` is git-ignored).
- **`run_pc.sh STAGE...`** runs numbered PC stages (`DRY=1` prints, `PARALLEL`, `PY`); finished arms are skipped.
  Newer stages keep their scripts in `causal/stageNN/` instead.
- **Run:ai.** Host `aicheadnode` (ssh, BatchMode). Checkout `/nfs/home/nglazman/crl-2/multiview-crl` at `3b83c41`,
  whose tracked `warm.py` is the one every A100 recipe run used. Untracked there: `runai_warm.sh` (this checkout's
  version: one run per call, `WARM` and `THREADS` variables) and job folders `stage77/`, `stage83/`, `stage85/`,
  `stage86/`.
  - Submit as `submit_stage85.sh` does: `runai training standard submit NAME --project nglazman --image
    aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --host-path
    path=/nfs,mount=/nfs,readwrite --command -- bash -c "..."`. Check names are new on both machines first.
  - Timing: one 20,000-step run alone about 2 hours; five side by side in one job about 3.5–4 hours.
  - Copy finished runs back with `scp -r` after checking the log ends in `DONE`.
  - **Name hazard:** the cluster's `runs/` holds stage 74's 8- and 10-unit runs at seeds 42, 3, 4 under exactly the
    names of this PC's stage 64–65 runs. Never copy those back.
  - The same seed can hold on one GPU type and fail on another (stage 71a): compare arms on one GPU type.

## 4. Findings the paper rests on

1. **Matched width holds about half the time.** The frozen recipe at 8 units on the main bank holds in 3 of 5 seeds
   on the PC (stage 64) and 5 of 10 on A100s (seeds 6–15, stage 76 B); about half of 8- and 9-unit codes hold
   (item 51). Which seeds hold is a lottery, and the GPU type changes it (items 50, 51, 58, 61).
2. **What is lost, and to what.** A failing code loses one own-part direction outright, usually in the
   ventricle–burden plane, and spends that unit on a curve: a non-linear function of factors it already holds.
   Holders spend one unit on curves, failures two (items 46, 56, 58). Wider codes put every unit past the seventh into
   curves (joint functions of several factors, boosted R² about .75), never style or new content, and their intrinsic
   dimension is the factors' (TwoNN 6.36 for 16-unit codes against 6.37 for the true factors) (items 63, 64). No code
   carries style at any width (items 23, 63).
3. **No change to training makes 8 units reliable.** One bank, 5–10 seeds each: a faster code-batch rebuild (items
   49, 50), prediction weight 3 (49), a compressed 10-unit start (52), a harmonic penalty (54, worse), temperature 1
   (56, worse), a projector head at the code's width (58), a wider 16-output projector (69: 2 of 10), a sufficiency
   term on what the views share beyond the code (67: 0 of 10; it also degraded the backbone), and a fresh head on a
   frozen backbone (65: 0 of 3).
4. **Longer training helps slowly and not always.** 10,000 more steps repaired no seed (item 52). 40,000 more (three
   times the recipe) repaired seed 42, whose lost direction rose steadily from .01 to .44 and held at the last
   checkpoint, while seed 4's stayed at .00–.03 as its gap moved between burden and left–right (item 70). To 120,000
   steps (six times the recipe, stage 86, item 72) seed 42 stays complete (last .57 / .55) and seed 4's last value
   creeps from .01 to .10, a quarter of the way to holding, its gap settling on left–right.
5. **ρ1, a failure detector at matched width, with limits.** ρ1 is the top held-out canonical correlation between the
   two views' backbone features once each is regressed on its own code (`pool_check.py detect`). At 8 units failures
   read higher than holders in 69 of 69 within-cell pairs, and the lowest ρ1 among three runs held whenever one did
   (items 59, 61). It fails at 9–10 units (7 of 10 pairs, item 60). It is measured against the run's own backbone,
   so training on it lowers it without fixing the code (items 65, 67): use it only to rank runs of one recipe.
6. **Identify wide, chart narrow: reliable at |C| + 1, not at |C| (stages 82, 85 and 87, items 66, 71 and 73).** A
   non-linear chart (an MLP autoencoder, shared by the views, of the wide code's whitened shared canonical directions,
   fitted on training subjects) brings a holding 9- or 10-unit code to 8 units without loss: it holds wherever its
   parent holds (13 of 13), own parts within .05. At 7 units it holds in 7 of 9; the two failures (stage 85) drop a
   weak direction and spend units on curves, as matched-width training does. With the lesion in one of four sections
   (|C| = 8, the section counted as one dimension) the chart holds at 9 units in 4 of 4 and at 8 in 0 of 4, each
   failure losing part of burden. In all: at |C| 7 of 13, at |C| + 1 17 of 17. The best linear compression never
   holds. Wider parents
   chart worse (at 8 units 12-unit parents 2 of 3, 16-unit 0 of 2; at 7 units none, stage 89 A). Downstream, stage
   82's charts match their parents: effect estimates with the rbf learner within .02, discovery of image–tabular
   edges F1 .88–.94 against .88–.96 (the true own parts .98).
7. **Label-free checks for both steps (stages 84, 85 and 87, items 68, 71 and 73).**
   - Which wide code is complete: score each run by how much of the other runs' shared content its code predicts
     (worst direction, against the other run's own other view as the ceiling). The complete code scores higher in 10
     of 10 pairs at 9–10 units (ρ1: 7) and 68 of 69 at 8; among any three runs the top score is complete in 194 of 196
     triples that contain a complete one (stage 85: 10 of 10, every code complete). It needs a complete run among
     those compared. It is weaker where failures miss narrowly: on the sections bank 16 of 24 pairs, and the top of
     three is complete in 62 of 100 triples (a random pick 48; stage 87).
   - The chart's width: the smallest width at which the chart rebuilds the wide code within .10 (worst direction, 95%
     bound) is 7 = |C| for every complete 10-unit code (9 of 9; 6 units: .135–.31), and 8 on the sections bank (9 of
     10 codes: the section takes one dimension); incomplete codes read one less (stage 84's seed 4: 6; stage 85's
     drawn-bank codes: 9 in 7 of 10). The bound gives the width but does not certify the chart at it: incomplete
     charts read .025–.026 at 7 units from 10-unit parents (holders up to .033), .042–.082 from 12- and 16-unit
     parents (stage 89 A), and .010–.029 at 8 units on the sections bank (stage 87).
8. **What two views cannot give.** They identify the shared block, not its factors: the units are mixtures at every
   width, label-free discovery on them is at the mixing baseline, and the causal graph needs anchors (measured
   factors) (items 33–36, 40, 43). The paper's causal claims run on the block plus anchors.
9. **ADNI so far.** The 24-unit recipe trained on ADNI (stage 68). Its evaluated code dipped mid-training because
   evaluation read TailCode's gauge through stored running statistics; recomputed on clean training images, the dip
   is gone (stage 73). On the synthetic bank the stored statistics change one hold verdict of 55 (stage 78). The
   method of findings 6–7 has not run on ADNI.
10. **Where the method stops (stages 79, 85 and 87, items 71 and 73).** It needs a complete wide code to start from.
    Without code batches no 10-unit code is complete (0 of 5; every factor weaker, brain's own part most). On the drawn
    bank, where the lesion's exact position is shared content, none is at 12–16 units (0 of 19: stage 79's nine, stage
    85's ten): burden's and sulcal's own parts stay at .23–.44, while the codes keep the lesion's position (stage 89
    C). With only the lesion's section shared (one of four), 4 of 10 10-unit codes are complete and matched width
    holds in 0 of 5, again losing burden or sulcal: a coarse position still crowds them out (stage 87).

## 5. Theory (draft: `paper/theory-matched-width-draft.tex`)

- Yao et al.'s result is two certificates. Alignment makes the code depend on content only, at any width. Maximum
  entropy at matched width makes it one-to-one, through a lemma that needs equal dimensions and an exact uniform
  density.
- With 2,000 subjects the entropy term sees uniformity only at the batch's resolution, so a curve of well-read factors
  can stand in for the weakest factor's dimension, and alignment prefers the curve: finding 2.
- The construction keeps alignment (in a slightly wide code, where curves get their own units) and replaces entropy
  by reconstruction. If the wide code is one-to-one and the chart has a left inverse on its image, the chart's code
  is one-to-one at width |C| (two-line proof). The rebuild error bounds, per direction, what the chart leaves
  undetermined, on held-out subjects.
- Not covered by the theory: that the wide code is complete (measured; checked by finding 7), and code batches and the
  linear prediction term (they only matter for the entropy step, which the construction does not use).
- Likely reviewer objections, and what answers them: one bank and few seeds (stage 85); dependence on code batches
  (stage 85, F10uni); a bespoke hold threshold (report threshold sweeps and standard metrics); no ADNI ground truth
  (anchors); a thin theorem (frame the contribution as diagnosis, a certified construction and a label-free width).

## 6. Running now (rules fixed before the runs; full text in the archive's section 9)

### Stage 85: the method on fresh seeds, a second bank, and without code batches

- **Arms** (Run:ai, five seeds side by side per A100 job; the checkout's tracked `warm.py`; submitted 27 Nov 10:08):
  - F10cb: main bank, 10 units, the frozen recipe, seeds 36–40 (`..._fixedpos_abl_codebatch_predict1_c10_20k_a100_sN`,
    labels `c10_acb_sN`);
  - F10uni: the same with `--uniform` in place of code batches, seeds 36–40 (`..._fixedpos_predict1_c10_20k_a100_sN`,
    `c10_auni_sN`);
  - D13cb: the drawn bank, 13 units (|C| + 3), the frozen recipe, seeds 46–55 (`..._causal_nofield_abl_codebatch_
    predict1_c13_20k_a100_sN`, `c13_dcb_sN`).
- **Scoring:** holds per wide code; cross-seed scores within each arm; every wide code charted at |C| − 1, |C| and
  |C| + 1 units with certificates; then, per triple of an arm's seeds, keep the top cross-seed score, chart it at its
  rule width (the smallest of the three whose worst-direction bound is at most .10, else the widest), and count a
  success if that chart holds.
- **Rules:** E1 (F10cb) works if at least 8 of the 10 triples succeed, fails at 5 or fewer. E2 (D13cb) works at 80%
  of the 120 triples or more, fails at 50% or less. E3: the wide code rests on code batches if F10uni holds in at
  least 2 fewer seeds than F10cb.
- **Expectation:** F10cb holds in 3–5 and E1 works; F10uni holds in 0–2 (rests on code batches); D13cb holds in 4–8,
  E2 unresolved or works, the width rule gives 10.
- **Files:** `causal/stage85/` (`job.sh`, `submit_stage85.sh`, `score_stage85.sh`, `wait_and_score.sh`). The watcher
  (`wait.log`) polls every 10 minutes and runs `FETCH=1 score_stage85.sh` (about four hours on the PC) when all
  twenty runs log `DONE`. Results: `pipeline.txt`, `detect.txt`, `panel.txt`, `chart_*.txt`, `style_audit.txt`.
- **Early look (27 Nov 14:55; the 5 of 20 runs then finished; not the verdict).** Copied, bundled and exported as the
  scoring does (the watcher reuses these files); holds read by `pool_check.py detect` into a scratch folder.
  - F10uni s39 and s40 fail clearly: last .16 / .13 and .03 / .00. Even brain's own part is .44–.61 (about .94 with
    code batches).
  - D13cb s49, s52 and s55 fail clearly: last −.01 / −.01, .02 / .00 and .19 / .23. Burden's own part is .28–.39 and
    sulcal's .25–.38, as in stage 79's 12- to 16-unit codes on this bank (none of nine holds; stage 89). E2 looks
    headed for a fail; the expectation (4–8 of 10 hold) looks wrong.
- **Read 27 Nov 22:00 (item 71):**

  | rule | result | verdict | expectation |
  |---|---|---|---|
  | E1, F10cb: 8 of 10 triples | 4 of 10 | fails | works: wrong |
  | E2, D13cb: 80% of 120 triples | 0 of 120 (no 13-unit code holds) | fails | unresolved or works: wrong |
  | E3, F10uni against F10cb | holds in 0 of 5 against 5 of 5 | rests on code batches | right |

  - **F10cb: the label-free steps replicate; the 7-unit chart does not.** All five wide codes hold (last .54–.63);
    the top cross-seed score picks a holder in 10 of 10 triples; the width rule reads 7 in all five (bounds .135–.286
    at 6 units, .012–.026 at 7). But the 7-unit chart holds in 3 of 5. Seed 37's loses most of ventricle's own part
    (.84 / .79 in the parent, .47 / .43 in the chart; last .33 / .31); seed 40's misses narrowly (last .36 / .36).
    Both failing charts spend units on curves (2 and 1); the three holding charts have none. The 6 triples that
    picked seed 37 or 40 failed. Every 8-unit chart holds (bounds .002–.007).
  - **The bound gives |C| but does not certify the chart there.** The failing 7-unit charts read .025 and .026,
    inside the range of stage 82's holding ones (up to .033); stage 89 A's failing 7-unit charts of wider parents
    read .042–.082.
  - **Across stages 82 and 85:** 7-unit charts of holding 10-unit codes hold in 7 of 9, 8-unit charts in 13 of 13.
    Post hoc, not the rule: charting at |C| + 1 = 8 would have succeeded in 10 of 10 triples.
  - **D13cb: no 13-unit code holds** (last −.01 to .26). In all ten, burden's and sulcal's own parts are the weakest
    (.30–.39 and .23–.44), as in stage 79's 12- to 16-unit codes, none of which held. The width rule reads 9 in 7 of
    10 and 10 in 3: one short of |C| = 10, as incomplete codes read (stage 84 B's seed 4, stage 89 C). Cross-seed
    scores .56–.86; ρ1 .59–.73. No code carries style (gain, bias and noise R² at most .02; the untrained twins'
    gain .16–.53).
  - **F10uni: without code batches no code holds** (last .00–.16). Every factor is weaker, brain's own part most
    (.15–.61, against about .94 with code batches); ρ1 .46–.59.
  - **Reading.** On the main bank the method's label-free steps (a complete wide code, picked by the cross-seed
    score, and its width) replicate on fresh seeds, and they need code batches. Its last step, the chart at |C|, is
    not reliable: it can drop a weak direction for a curve, as matched-width training does, and the rebuild bound
    does not see it. At |C| + 1 the chart has held every time. On the drawn bank no wide code is complete, so the
    method has nothing to chart. Charting at |C| + 1 is a post hoc change: it needs fresh seeds and its own rules
    before the paper claims it.

### Stage 86: slow learning or a stable trade?

- **Runs:** stage 81's two codes continued from their 60,000-step models to 120,000 steps (same flags and seeds,
  `--init-run`, a checkpoint every 10,000), both in one A100 job (`burden-s86-cont`, submitted 27 Nov 10:36).
- **Rules:** seed 4 is repaired if it holds at some checkpoint and every later one; a stable trade if its last value
  stays under .10 in both views at every checkpoint; otherwise unresolved. Seed 42 is stable if it holds at every
  checkpoint; lost if it fails at 120,000. Seed 4 repaired means both failures were slow learning; a stable trade
  means at least one matched-width failure is not.
- **Expectation:** seed 4 a stable trade (its ventricle–burden direction crosses .40 by about 80,000, its gap does
  not close); seed 42 stable.
- **Files:** `causal/stage86/`, `continue_check.py`. Its watcher scores it after stage 85's scoring finishes.
- **Early look (27 Nov 15:00; checkpoints to 80,000 for seed 42 and 90,000 for seed 4, copied into a scratch folder;
  not the verdict).** Their bundles under `causal/` are re-made by the watcher's scoring.
  - Seed 42 holds at every checkpoint, its last value rising: .44 / .43 at 60,000, .49 / .45, .52 / .50 at 80,000.
  - Seed 4 fails at every checkpoint, its last value .01–.03 in both views. The lost direction no longer rotates
    (left–right +.61, ventricle +.56, burden −.45 at each); left–right's own part is .47–.50 (seed 42: .81–.85). Its
    ventricle–burden worst reads .35, then .38 / .41 at 90,000.
  - So far: seed 4 a stable trade, seed 42 stable, as expected.
- **Read 27 Nov 22:08 (item 72): seed 42 stable, seed 4 unresolved, so stage 86 is unresolved.**

  | steps | seed 42: last T1 / FLAIR | seed 4: last T1 / FLAIR | seed 4: ventricle–burden worst |
  |---|---|---|---|
  | 60,000 (the start) | .44 / .43 holds | .01 / .01 | .35 / .34 |
  | 80,000 | .52 / .50 holds | .03 / .03 | .35 / .35 |
  | 100,000 | .55 / .55 holds | .07 / .07 | .42 / .44 |
  | 120,000 | .57 / .55 holds | .09 / .10 | .47 / .47 |

  - Seed 42 holds at all seven checkpoints and keeps improving; its curves fall from 2 to 1. Expectation: right.
  - Seed 4 fails at every checkpoint. Its last value stays under .10 through 110,000 and reaches .1046 in FLAIR at
    120,000, so by .005 at the last checkpoint it is not a stable trade. The ventricle–burden direction crosses .40
    at 100,000 (expected about 80,000). The lost direction settles on left–right (weight +.61 → +.72, own part .47 →
    .42), with ventricle and burden falling behind it.
  - **Reading.** Neither failure is a fixed trade: both lost directions move with training. But seed 4's rises about
    .015 per 10,000 steps, so at six times the recipe it is a quarter of the way to holding. In practice a
    matched-width failure is not repaired by any affordable training, which fits stage 88's reading (a slightly worse
    optimum that training leaves slowly).

### Stage 86b: seed 4 to 180,000 steps (rules written 28 Nov about 01:10, before the run; the user asked for it)

- **Why.** At 120,000 steps seed 4's last value had crept from .01 to .10, about .015 per 10,000 steps (stage 86).
  Does it go on to hold, keep creeping, or stop?
- **Run:** stage 86's seed 4 continued 60,000 more steps from its final model (the same weights as its scored
  120,000-step checkpoint) to 180,000, nine times the recipe: the same flags and seed, `--init-run`, a checkpoint every
  10,000, one A100 job (`burden-s86b-cont`). The submit script checks that the cluster's start model is the PC's and
  that its `warm.py` is the one stage 86 ran (sha256).
- **Rules** (seed 4, both views; the start is stage 86's reading at 120,000, last .09 / .10):
  - repaired: it holds at some checkpoint and at every later one;
  - still creeping: not repaired, and its last value averaged over 170,000 and 180,000 is at least .15 in both views
    (.05 or more above the start);
  - stalled: neither.
  - Repaired means seed 4's failure was slow learning, repaired by nine times the recipe; still creeping, slow
    learning that no affordable training repairs; stalled, the repair stops short of holding.
- **Expectation:** still creeping. At stage 86's pace (.015–.02 per 10,000 steps) the last value reaches about .20 at
  180,000, far from .40.
- **Files:** `causal/stage86b/` (`job.sh`, `submit_stage86b.sh`, `score_stage86b.sh`, `wait_and_score.sh`);
  `continue_check.py --stage 86b` (2 more tests; stage 86's summary reproduces unchanged).
- **Submitted 30 Nov 09:29** (the checks passed: start model sha256 `b3fdca7c…`, warm.py stage 86's). The watcher
  (`wait_and_score.sh`, log `wait.log`) fetches and scores when the run logs DONE.

### Stage 87: the lesion in one of four sections (rules written 27 Nov before the bank, its code or any run)

- **Why.** On the drawn bank the lesion's exact position is a near-unique fingerprint that crowds the weak factors out
  of a narrow code (item 39). Does a coarse position, which of four sections of the white matter holds the lesion,
  still crowd them out at matched width, and does the method handle it? The user asked for it (4 sections, both
  arms) and agreed to the Run:ai jobs.
- **The bank** `bank_causal_nofield_sections4` (`bank.py --lesion-position sections`): the drawn bank's subjects,
  anatomy, lesion sizes, style and noise draws. Each lesion's section is the nearest of four centres to the position
  the renderer drew for it (its own draw, so no new randomness); the lesion goes to the admissible white-matter voxel
  nearest that centre, which moves only with the anatomy, as on the fixed bank. The four centres: k-means (k = 4,
  seed 0) of the drawn lesion positions of the drawn bank's 2,000 training subjects (each the load-weighted centre of
  its `train_cells`). Shared content: the seven factors and a four-level section.
- **Checks before any training:** on a small bank (`--sizes 208 32 160`), every array equals the drawn bank's except
  where the lesion is (cells, volume, and the images near it), and `zc` is identical; each section holds 15–35% of
  subjects; the spread of lesion centres within each section is reported.
- **Arms** (Run:ai, five seeds side by side per A100 job, the checkout's tracked `warm.py`, the frozen recipe):
  - S10cb: 10 units, seeds 56–65 (two jobs), labels `c10_scb_sN`;
  - S8cb: 8 units, seeds 56–60 (one job), labels `c8_scb_sN`.
- **Scoring** as stage 85: holds; cross-seed scores within each arm; the 10-unit codes charted at 6, 7, 8 and 9 units
  with certificates; the pipeline per triple (the top cross-seed score among three, charted at its rule width: the
  smallest of the four widths whose worst-direction bound is at most .10, else the widest). Plus the section read from
  each code (5-fold logistic regression on test subjects, against 25% chance) and a style audit of the 10-unit codes.
- **Rules (fixed before any run):**
  - S1, the method (S10cb): works if the pipeline succeeds in at least 80% of the 120 triples; fails at 50% or fewer;
    otherwise unresolved.
  - S2, crowding at matched width (S8cb): five seeds only show a large gap, so 0–1 of 5 holding reads "the coarse
    position crowds out the weak factors" (the fixed bank: 5 of 10), and 2 or more reads "no clear crowding".
  - Described: the hold counts; the rule widths (7, or 8 if the section takes a dimension); the section's accuracy from
    the 8- and 10-unit codes; the pick's accuracy; ρ1 by hold at 8 units.
- **Expectation, written before:** S1 works and the rule width is 8 in most codes (the section takes one dimension);
  S8cb holds in 0–2 of 5; the codes read the section at above 90%.
- **Built 27 Nov** (`bank.py --lesion-position sections`: `drawn_voxel`, `section_of`, `SECTION_CENTRES` (23, 27, 32),
  (24, 37, 31), (40, 32, 37), (40, 31, 27), which split the white matter left/right and then front/back; 5 tests in
  `tests/test_bank_sections.py`; `section_check.py`; `panel_check.py pipeline --stage 87`, 2 more tests).
  - The k-means sections held 23–27% of the drawn bank's training subjects.
  - Small-bank check (208 / 32 / 160 subjects, both banks rendered fresh): `zc` identical in every split; section
    shares .19–.34; lesion-centre spread within a section 1.0–1.6 voxels (SD). Not bit for bit outside the lesion,
    as the check was worded: lesion volumes differ only at float rounding (under .0005 voxels on a mean of 87), and
    1–5% of image voxels away from the lesion differ by at most .001 (image SD .18–.42), float16 rounding of each
    scan's normalization, which moves slightly with the lesion. Read as passing.
  - The full bank: `bank_causal_nofield_sections4` → `/data/natalia/synthetic_banks/bank_causal_nofield_sections4`
    (rendered with 14 workers, then `residual_bank.py ... t1_04 flair`).
  - Scripts: `causal/stage87/` (`job.sh UNITS SEED...`, `submit_stage87.sh`, which also copies and checks the bank on
    the cluster, `score_stage87.sh`, `wait_and_score.sh`, which waits for stages 85 and 86 to be scored first).
  - The full bank (12:22): sections .23–.27 of training subjects (.19–.30 in validation and test), `zc` identical to
    the drawn bank's in every split, 6.8 GB. A 40-step smoke run of the 10-unit arm trained and evaluated.
- **Submitted 27 Nov 12:25** as `burden-s87-s10a` (10 units, seeds 56–60), `-s10b` (61–65) and `-s8` (8 units, 56–60);
  the bank was copied to the cluster and checked (every file's size, and the sha256 of four arrays). The watcher
  (`causal/stage87/wait.log`) scores them after stages 85 and 86.
- **Early look (27 Nov 14:55; the 2 of 15 runs then finished; not the verdict).** S10cb s57 and s58 both fail
  narrowly, last .37 / .40. In s57 the weak direction mixes ventricle, thickness and sulcal (worst .49 / .49); in s58
  it is burden (own part .43 / .47; worst .39 / .42). They read the section at .89 / .90 and .86 / .83 (chance .25).
  The scoring path (bundle, detect, `section_check.py`) ran cleanly on this bank.
- **Run:ai's login had expired by 14:48.** The watchers still count finished runs from the logs, but no longer see a
  failed job; `runai login` on `aicheadnode` restores that.
- **Read 28 Nov 00:50 (item 73): S1 fails; S2 reads crowding.** All fifteen runs finished. Outputs in
  `causal/stage87/` (`pipeline.txt`, `detect.txt`, `panel.txt`, `chart_c10_scb_u{6,7,8,9}.txt`, `sections.txt`,
  `style_audit.txt`).

  | rule | result | verdict | expectation |
  |---|---|---|---|
  | S1, S10cb: 80% of 120 triples | 0 of 120 | fails | works: wrong |
  | S2, S8cb: 0–1 of 5 holding | 0 of 5 | the coarse position crowds out the weak factors | 0–2 of 5: right |

  - **S10cb: 4 of 10 wide codes hold** (seeds 56, 60, 61, 63; last .42–.50). Four of the six failures miss narrowly
    (last .37–.43), two clearly (.16–.24). On the main bank 9 of 10 10-unit codes held (stages 82 and 85); on the
    drawn bank 0 of 19 at 12–16 units.
  - **The pick is weaker here.** The top cross-seed score holds in 62 of the 100 triples that contain a holder (a
    random pick: 48); the complete code scores higher in 16 of 24 pairs. The top-scoring code (seed 65, .90) misses
    narrowly (last .38 / .40). ρ1 at 10 units: AUC .82, 16 of 24 pairs.
  - **The width rule reads 8 in 9 of 10 codes** (7 in seed 59, a failure), as expected if the section takes one
    dimension. Bounds by width: 6 units .18–.34, 7 .03–.13, 8 .005–.043, 9 .001–.002.
  - **The 8-unit chart fails in all four complete codes** (last .14–.39), though its bound is .010–.029. Burden's own
    part falls in all four (by .05–.20), sulcal's in one (.64 / .67 → .34 / .34). Every 9-unit chart of a complete
    code holds. Post hoc, not the rule: charting at the rule's width + 1 would have succeeded in 62 of 120 triples
    (52%), limited by the four complete codes.
  - **S8cb: 0 of 5 hold** (last −.02 to .10). The weakest own part is burden's in three (.17–.35) and sulcal's in two
    (.23–.42), as on the drawn bank. ρ1 .57–.71 (no holder to compare).
  - **The section** is read at .79–.92 from the 10-unit codes (mean .86 / .87; complete codes .79–.87, the rest
    .83–.92) and .64–.89 from the 8-unit codes (mean .79 / .79), against chance .25. Expected above .90: wrong.
  - **No code carries style** (gain, bias and noise R² at most .05; the untrained twins' gain .19–.45).
  - **Reading.** A coarse position (one of four sections) still crowds the weak factors out at matched width, and
    complete wide codes become rarer (4 of 10). The method fails at its last step, as in stage 85 but every time: the
    rule counts the section as one dimension, and the chart at the rule's width drops part of burden in every
    complete code, while one unit wider holds. Across stages 82, 85 and 87 the chart at |C| (the section counted as
    one) holds in 7 of 13 complete codes, and at |C| + 1 in 17 of 17.

### Stage 88: do alignment and entropy tell a complete 8-unit code from an incomplete one? (no training; rules written 27 Nov about 12:25, before any of its results)

- **Why.** Section 5's account of the matched-width failure has three claims, none measured. (1) At the resolution a
  batch sees, a code that drops the weakest own-part direction and bends a curve through the freed unit is spread as
  evenly as a complete code: entropy cannot tell them apart. (2) The curve is better aligned across the views, because
  each view reads the weakest own part only partly: alignment prefers the curve. (3) So the objective does not prefer
  the complete code. If complete codes reach a lower loss instead, failures are worse optima of the same objective (an
  optimization failure, as item 70's slow repair suggests), and the theory section must say so.
- **Codes.** The fixed bank's 8-unit codes with hold verdicts, from the stored-gauge exports in `causal/pool/` (as
  every verdict): stage 75's nine cells × seeds 42, 2–5 (`pool_check.ARMS`, verdicts by `pool_check.verdicts`) and
  stage 76 B's ten A100 codes (seeds 6–15, `causal/stage76/new_seeds.json`).
  - **Pairs:** each holder with each failure of the same cell. The rules use the 59 pairs of the cells whose InfoNCE
    acts on the code itself (e500, e100, cont, red, pca, harm, ae500). The two projector cells' 10 pairs (proj64,
    aproj64: their loss acts on a head's output, and they have no logs on the PC) and tau1 (no holder) are described.
- **The loss's two parts** (`entropy_alignment.py`, the training's InfoNCE exactly: temperature .1, cosine, each
  view's code standardized per unit over the batch, the other view's codes as the negatives, both directions). On a
  batch the loss is the sum of:
  - the alignment part, −2 × the mean cosine between a subject's T1 and FLAIR codes ÷ .1;
  - the entropy part, the mean over rows and columns of log Σ exp(cosine ÷ .1). Lower means the subjects are more
    spread out.
  - Three resolutions on the 2,000 training subjects: code batches as training builds them (each subject with its 31
    nearest neighbours in the code, both views standardized and concatenated, `cb.nearest_neighbours`; 2,000
    batches); uniform batches of 32 (2,000, the same subjects for every code); the whole set (one batch of 2,000).
- **The objective as trained:** the logged InfoNCE (`global`) and prediction term over each run's last 2,000 steps
  (the mean of its last 40 logged 50-step averages, `logs/RUN.log`).
- **Rules** (P = the share of the 59 pairs in which the failure's value is lower; training subjects):
  - A, alignment (the whole set's alignment part): the theory is supported if P ≥ .75 (failures better aligned),
    contradicted if P ≤ .25; otherwise mixed.
  - E1, entropy at the training's resolution (the entropy part in code batches): cannot tell them apart (supported)
    if .30 ≤ P ≤ .70; tells them apart (contradicted) if P ≤ .20 or P ≥ .80; otherwise unresolved.
  - E2, entropy over the whole set: holders more spread (supported) if P ≤ .25; contradicted if P ≥ .50; otherwise
    unresolved.
  - O, the objective as trained (logged InfoNCE): does not prefer complete codes (supported) if P ≥ .40; prefers them
    (contradicted: failures are worse optima) if P ≤ .20; otherwise unresolved.
- **Described:** the same on the 1,000 test subjects; the entropy part in uniform batches; the code-batch alignment
  part and loss; each code's smallest canonical correlation between its views (fitted on training subjects, read on
  test subjects: the worst-aligned direction); TwoNN of each view's code on the sphere; the logged prediction term
  and the sum; the paired differences' sizes against the spread between seeds; the projector cells and tau1; and
  stage 82b's 8-unit charts of the five 10-unit parents beside the parents (not trained on InfoNCE, so they show only
  what the loss would say about a complete code).
- **Check first:** the script's loss equals the trainer's `infonce_loss` on random codes, and its two parts sum to it
  (a unit test).
- **Expectation, written before any result:** A supported; E1 cannot tell them apart; E2 supported; O unresolved,
  leaning to holders (P .20–.40), because 40,000 more steps slowly repaired seed 42 (item 70), so the loss's slope
  points to completeness, weakly. Failures' smallest canonical correlation higher than holders'. The charts align as
  well as their parents and spread less.
- **Files:** `causal/stage88/` (`entropy_alignment.txt`, `.json`); `tests/test_entropy_alignment.py` (7 tests; the
  parts sum to the trainer's `infonce_loss` to 6 decimals).
- **Read 27 Nov about 12:45** (59 pairs, training subjects; P = the share of pairs in which the failure's value is lower):

  | rule | P | failure − holder, median | seed SD | verdict | expectation |
  |---|---|---|---|---|---|
  | A, alignment over the whole set | .49 | +.008 | .121 | mixed | supported: wrong |
  | E1, entropy in code batches | .54 | −.007 | .160 | supported: cannot tell them apart | right |
  | E2, entropy over the whole set | .44 | +.080 | .673 | unresolved | supported: wrong |
  | O, logged training InfoNCE | .20 (12 of 59) | +.016 | .027 | unresolved, one pair from contradicted | right |

  - **Alignment is at its floor in every code.** The T1–FLAIR cosine is .955–.992 (the part's floor is −20, the codes
    read −19.1 to −19.8), and each code's worst-aligned canonical direction reads r .895 in holders and .894 in
    failures (medians). Alignment pays nothing for the weak own part here, so the draft's "alignment prefers the
    curve" is not seen. Measured on clean images; training aligned independently jittered views.
  - **The loss's entropy estimate cannot see the lost direction at any resolution 2,000 subjects allow:** P .54 in
    code batches, .44 in uniform batches, .44 over all 2,000. It does see a gross loss of spread: tau1's codes (3–4
    own directions) read 20.3–20.9 in code batches against 18.2–19.3. TwoNN leans the theory's way (failures lower in
    71% of pairs, median −.30 against a seed SD of .37).
  - **The objective as trained prefers complete codes, weakly.** Holders' training InfoNCE is lower in 47 of 59 pairs
    and in 6 of 7 cells' means, by a median .016 (about 6% of the loss; seed SD .027). Post hoc, not in the rules:
    within cells the training loss falls as the code's last value rises (rank correlation −.55 over 40 codes). Not
    reliably: a failure has its cell's lowest training loss in two cells (ae500 s8, last .01, the lowest of all ten
    A100 runs; pca s3).
  - Described: recomputed on the exports, the code-batch loss is lower for holders in 64% of pairs (training
    subjects) and 75% (test). The projector cells match the rule cells (test code-batch loss higher for failures in 10
    of 10 pairs). The 8-unit charts align slightly less well than their parents (−19.3 to −19.5 against −19.5 to
    −19.8), spread more over the whole set (25.8–26.2 against 27.2–28.8) and have a higher code-batch loss (.62–.78
    against .44–.69).
  - **Reading.** Section 5's claim (1) holds, and more broadly than written: InfoNCE's entropy estimate is blind to one
    lost direction at every resolution 2,000 subjects allow. Claim (2) is not supported: every code is aligned near
    the floor, so alignment does not trade the weak direction away. Claim (3) needs softening: the objective prefers
    the complete code, but by less than the spread between seeds and not in every run. A failure looks like a
    slightly worse optimum that training leaves slowly or not at all (items 52, 70; stage 86), which also fits the
    seed and GPU lottery (finding 1). Changing the theory text is the user's call.

### Stage 89: label-free width checks (no training; rules written 27 Nov about 12:55, before any of its results; the user asked for it)

- **Why.** The method needs |C| twice: to train "slightly wide" and to chart down. Stage 84 B's chart width gives |C|
  without labels, but only from 10-unit parents on one bank. On ADNI |C| is unknown, so the rule must also work from a
  parent wider than needed (A), its .10 bound must not be tuned (B), it must hold on a second bank (C), and a second
  estimate that does not use the chart would make it credible (D).
- **A, the chart's width from too-wide parents (fixed bank).** Parents: stage 74's 12- and 16-unit A100 codes (seeds
  42, 3, 4; exports in `causal/pool/` from stage 82b, which found every 12-unit code holding and the 16-unit s3 and s4
  holding, s42 failing). Each charted by `chart_check.py --certificate`, unchanged, at 6, 7, 8 and 9 units. Width
  rule as stage 84 B: the smallest charted width whose worst-direction 95% bound is at most .10, else the widest.
  - Rule A: works if the rule reads 7 in all five holding parents; fails if it reads 7 in three or fewer; otherwise
    unresolved.
  - Described: every bound; whether the chart at the rule width holds; the failing parent.
- **B, the bound's threshold band (no new fits).** Per parent, the band of thresholds that gives the same width: from
  its bound at the rule width up to its lowest bound at any narrower width. Per family (one bank, one parent width),
  the band common to its holding parents.
  - Rule B, per family whose holding parents all read |C|: the .10 bound is not tuned if the common band contains .05
    to .15. Families that do not read |C| are described. Stage 84 B's 10-unit family is already known ([.033, .172),
    restated, not a new result); A's and C's families and stage 85's (when scored) are new.
- **C, stage 79 scored, plus the chart's width on the drawn bank (|C| = 10).**
  - Stage 79's 27 runs and logs are copied from the cluster, read-only, into `causal/stage89/runs79/`. None of their
    names exists on the PC (checked). Scored as `run_pc.sh 79` would score them: `width_sweep.py` measure and score
    (`--latents 10`), `width_rules.py` (`--latents 10 --bank bank_causal_nofield --borrowed-offset 0.63`), the style
    audit. Its rules are the archive's section 9 (stage 79, 26 Nov), unchanged. The per-seed reports the cluster's jobs
    wrote are not read.
  - The chart's width (new): the 12-, 14- and 16-unit codes (|C| + 2, + 4, + 6) charted at 9, 10 and 11 units with
    certificates, as stage 85 charts D13cb. Holds: the seven factors' own parts, as every drawn-bank verdict.
  - Rule C: the chart's width works on the drawn bank if it reads 10 in every holding 12-unit parent; fails if it
    reads 10 in none; otherwise unresolved. The 14- and 16-unit parents are described, as A's question on this bank.
  - Described: the lesion centre (3 of the 10 latents, which the hold rule does not cover) read from each parent's code
    and chart (5-fold kernel ridge R² on test subjects).
- **D, cross-width completeness (a new rule, no chart).**
  - Idea: every content-only code is a function of the content, and a wider code's spare units are curves of the same
    content (item 63). So a code holding all the content predicts every wider code's shared content, and a code
    missing a direction cannot. The narrowest width at which some seed's code does so is the cosine's matched width
    |C| + 1.
  - Codes: each bank's sweep at every width. Fixed bank: stage 74's A100 codes (4, 5, 6, 7, 8, 9, 10, 12 and 16 units
    × seeds 42, 3, 4). The 4- to 10-unit runs are copied read-only into `causal/stage89/runs74/` and exported into
    `causal/stage89/pool74/`, because the 8- to 10-unit names are this PC's stage 64–65 runs; 12 and 16 come from
    `causal/pool/`. Drawn bank: stage 79's 27 codes.
  - Score: q(A | B) of `panel_check.py` (least squares plus RBF kernel ridge from A's shared variates to B's, worst
    direction, against B's own other view) for every code A against each of the bank's three 16-unit codes B (B ≠ A).
    A's score is the minimum over the Bs; a width's score is its best seed's.
  - k_D = the smallest width whose score is within 5% of the range (narrowest width's score to the highest width's
    score) below the highest, the convention of E-W's rules 1 and 3.
  - Rule D, per bank: passes if k_D is within one unit of |C| + 1 (8 fixed, 11 drawn). Passing on both banks gives |C|
    = k_D − 1 without labels or a chart.
  - Described: each width's score per seed; the scores beside width_sweep's own-part reference (k_own).
- **Expectation, written before any result.**
  - A fails: the rule reads 7 where the 8-unit chart held (12-unit s42 and s3) and wider elsewhere (12-unit s4, both
    16-unit holders), because the chart's finite-sample limit (item 66) also inflates its rebuild error.
  - B passes for the 10-unit and drawn 12-unit families.
  - C: stage 79's own expectation stands (rule 1 overshoots; rule 2 passes with the bank's own offset and is marginal
    with the borrowed one; rule 3 noisy). The chart reads 10 in the holding 12-unit parents (works).
  - D: passes on both banks (8 fixed; 11 or 12 drawn, the lesion position arriving late).
- **Order and limits.** No training and no Run:ai jobs. If stage 85's scoring starts (its `wait.log` stops counting
  runs), every heavy part here runs with at most 4 threads until 85 is scored. `runs/` and `run_pc.sh` are untouched.
- **Files:** `causal/stage89/` (`runs79/`, `runs74/`, `pool74/`, `chart_{a,c}_u*.txt`/`.json`, `charts/`, `width_*`,
  `cross_width.*`, `width_checks.txt`/`.json` (A, B, C), `run_stage89.sh`, `figures/` with `.csv` twins);
  `width_checks.py`; `plot_stage88_89.py`. The bands went into `width_checks.txt`, not a separate `bands.txt`.
- **Read 27 Nov about 15:50; style audit read 16:00:**

  | part | rule | result | verdict | expectation |
  |---|---|---|---|---|
  | A, too-wide parents | 7 in all 5 holding parents | 7 in 4 of 5 (12-unit 3 of 3; 16-unit s3 7, s4 8) | unresolved | fails: wrong |
  | B, threshold band | contains .05–.15 | 10-unit [.033, .172) passes; 12-unit [.077, .191) fails | mixed | passes: wrong for 12 |
  | C, stage 79's rule 1 | elbow within 1 of 11 | 8 (per seed 14, 8, 10) | fails | overshoot: wrong direction |
  | C, rule 2, own offset | within 1 of 11 | 9.54 → 11 (per seed 10, 11, 11) | passes | right |
  | C, rule 2, borrowed .63 | within 1 of 11 | 8.26 → 9 | does not transfer | right |
  | C, rule 3 | within 1 of 11 | 8 (per seed 10, 9, 8) | fails | noisy: right |
  | C, the chart's width | 10 in every holding 12-unit parent | no drawn-bank parent holds | described only | works: not testable |
  | D, fixed bank | k_D within 1 of 8 | 10 | fails | passes: wrong |
  | D, drawn bank | k_D within 1 of 11 | 16 | fails | passes: wrong |

  - **A: from wider parents the bound lets an incomplete chart through.** Every 7-unit chart of a 12- or 16-unit
    parent fails the hold rule, yet their bounds are .042–.082, under .10. The 10-unit parents' 7-unit charts held at
    .010–.033. So the .10 bound certifies |C| from 10-unit parents only; from wider ones a lost own part costs less
    than .10 of a whitened direction. 8-unit charts hold for 12-unit s42 and s3 only (as stage 82b).
  - **C: no drawn-bank code holds at any width** (12, 14, 16 units; stage 79's own-part reference saturates at 14,
    weakest factor .35 at 16). Their charts read 9 in 7 of 9 parents (10 once, 11 once): one short of |C|, like stage
    84's incomplete seed 4. Every chart keeps the lesion centre (R² .83–.96, as its parent .82–.94): the position
    takes the capacity and the weak factors go, as in item 39. Stage 85's D13cb is the drawn-bank test with holders.
  - **D: on the fixed bank the score jumps exactly at |C| + 1** (best of 3 seeds: .10 at 7 units, .75 at 8) and then
    creeps to .89 at 16, so the 5% rule reads 10. A largest-jump rule would read 8 (post hoc, not the written rule).
    On the drawn bank it rises steadily to 16 with no jump (.29 at 10, .45 at 11, .60 at 12, .79 at 16), as expected
    when no code is complete.
  - **Style (stage 79's audit): no code carries style at any width on the drawn bank either.** Each view's gain,
    bias and noise read at most .01 from the trained codes (boosting ≤ 0), against up to .41 (.52 boosted) from
    the untrained twins; the pooled features keep gain (~.6). As item 63 on the fixed bank.
  - **Reading.** On the main bank the label-free signals point at the right width (A reads 7 from 12-unit parents; D
    jumps at 8), but both written rules are too loose or too strict: the chart's .10 bound passes incomplete charts
    from parents wider than |C| + 3, and D's 5% plateau overshoots. The drawn bank cannot test either rule because
    nothing is complete there. For ADNI: train near |C| + 3 (where the bound and the holds agree) rather than wide,
    so the two-pass procedure needs its first pass's width estimate from D's jump or from TwoNN, both checked only on
    the fixed bank. Figures: `causal/stage89/figures/stage89_charts.png`, `stage89_D.png`, `stage79.png`.

### Stage 90: the label-free width on ADNI (rules written 30 Nov about 10:15, before any of its results; the user asked for it)

- **Why.** The method needs ADNI's |C| twice: to train slightly wide (about |C| + 3) and to chart down (to |C| + 1).
  - The procedure, agreed on 30 Nov after stage 89, has three steps:
    1. a first guess from the chart's width of any wide code;
    2. three seeds at the guess + 3, the cross-seed pick, and its chart's width k;
    3. the pick charted at k + 1.
  - On the synthetic banks the chart's width read within one of |C| in all 20 parents that stage 89 tabulated
    (10–16 units, both banks, complete or not). From parents |C| + 3 wide it read exactly |C| in 9 of 9 complete
    codes.
  - ADNI has no |C| to check against. So its rules ask two things: is the reading stable and sharp, and does the
    chart keep what the code shares? Part A first checks that the rule survives ADNI's smaller sample.
- **Terms.**
  - The chart's width (stage 84 B's rule): the smallest charted width whose worst-direction 95% rebuild bound is at
    most .10.
  - The band: the thresholds that give the same width (stage 89 B).
  - The knee: the width after the largest one-step drop in the bound. It was post hoc in stage 89; here it is
    described only, never a rule.
  - The cross-seed score: a code's smallest q over the other codes of its group (`panel_check.py`; stage 84 A).
  - s: the number of shared canonical directions that chart_check's step 1 keeps.
- **Subjects, as ADNI has them** (kept: 1,121 / 275 / 156 training / validation / test).
  - Charts and the score's kernel maps are fitted on training subjects. A fifth of them (224) are held out for early
    stopping, as chart_check holds out 400 of 2,000.
  - Certificates and scores are read on the 431 validation and test subjects. Nothing in training reads them:
    validation subjects only feed the logged evals.
  - Charts follow chart_check's steps 1–2 and its certificate, otherwise unchanged (5 restarts).
- **A, the rule at ADNI's sample size (fixed bank; PC; no training).**
  - Parents: stage 84's five 10-unit codes (seeds 42, 2, 3, 4, 5; s4 fails, the others hold). They come from their
    stage 75 exports in `causal/pool/`, as stage 84 B read them.
  - Each draw keeps 1,121 of the 2,000 training subjects and 431 of the 1,000 test subjects. Three draws (seeds 0, 1,
    2). Charts at 5, 6, 7 and 8 units.
  - Rule A:
    - works (the rule carries to ADNI's size) if it reads 7 in every holding parent in every draw (12 of 12);
    - fails if, in any draw, it reads 7 in two or fewer of the four;
    - is otherwise unresolved.
  - If A fails, B still runs (described only) and C waits for the user.
  - Described:
    - every bound, band and knee;
    - whether each chart holds, on all 1,000 test subjects (the hold rule as defined);
    - each 7- and 8-unit chart's cross-seed score against the other four parents, beside its parent's score. This is
      the synthetic evidence for rule 3's margins.
- **B, the first guess (ADNI; cluster; no training).**
  - Codes: the two 24-unit uniform-batch runs of stage 68's recipe, `adni_predict1_c24_20k` (seed 42) and
    `adni_predict1_c24_20k_s1` (seed 1; stage 73). The running-gauge arm is a different recipe and is left out.
  - Each view's code is exported for every split, with the gauge recomputed over clean training images (stage 73).
  - Each code is charted at every width from 2 to s − 1.
  - k0 = the reading of the code with the higher cross-seed score (each code scored against the other).
  - If k0 > s − 3, the parent has fewer than three directions to spare and is too narrow to judge. C then trains at
    32 units first, and its pick's reading becomes k0.
  - Described: the other code's reading, every band and knee, s, and each code's TwoNN (plain and on the sphere).
- **C, three seeds at k0 + 3 (ADNI; Run:ai; training).**
  - The recipe is stage 68's with code batches in place of uniform batches, as the method needs (finding 10):
    ```text
    --pool tail --t1key t1 --real --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units N --seed S;  20,000 steps, evals every 2,000
    ```
  - N = k0 + 3; seeds 42, 1 and 2. One A100 job runs the three side by side (about 3–3.5 hours, as stage 73).
  - The codes are exported and charted as in B, at every width from 2 to s − 1.
  - The pick: the top cross-seed score of the three. k1 = the pick's reading.
  - If k1 differs from k0 by two or more, C runs once more at k1 + 3, and its pick's reading k2 is compared with k1.
- **D, the final code.** The last pick charted at k + 1, where k is its reading. It gets a certificate and a
  cross-seed score against the other two codes of its pass.
- **Rules.** ADNI has no |C| to hit, so each rule asks for what the synthetic banks showed wherever the method worked.
  - Rule 1, a stable width: works if k1 is within one of k0, or, after the one repeat, if k2 is within one of k1. It
    fails if k2 is not within one of k1.
  - Rule 2, a sharp width: works if the pick's band at k contains .05–.15 (the 10-unit fixed-bank family's band was
    [.033, .172)); fails otherwise. If it fails, the width depends on the threshold: report the bound against width,
    and give k as "the width at .10", not as ADNI's |C|.
  - Rule 3, the chart keeps the shared content: works if the final chart's cross-seed score is at least its parent's
    minus .05; fails if it is below its parent's minus .10; otherwise unresolved.
- **Expectation, written before any result:**
  - A works. Complete 7-unit charts read .010–.033 at full size, so there is room under .10. Charts that hold score
    within .05 of their parents.
  - B: s is 24 or close; k0 is between 10 and 18; the two codes' readings are within two of each other.
  - Rule 1 works.
  - Rule 2 fails. Real anatomy, and the scanner that a session's two views share, should lower the bound gradually,
    with no step like the fixed bank's (.135–.31 at 6 units, .010–.033 at 7).
  - Rule 3 works.
- **Not in this stage:**
  - FreeSurfer anchors. The table (`data_local/freesurfer.csv`) is on the Mac, and its match to the scans is not
    built. They are the next check of the final code.
  - D's cross-width sweep on ADNI (about 24 runs).
  - The |C| + 1 test on fresh synthetic seeds (section 7, step 1).
- **Order and limits.**
  - A runs first, on the PC.
  - B and C each wait for the user's OK: copying scripts to the cluster, each Run:ai submission, and copying results
    back. Where ADNI-derived codes are charted, on the cluster or copied to the PC, is also the user's call.
  - Heavy parts run one at a time (THREADS ≤ 3). `runs/`, `run_pc.sh` and stage 86b are untouched.
  - On ADNI a session's two views share their scanner, so the shared content, and with it the width, includes
    acquisition.
- **Files:**
  - `adni_width.py`: export, chart, score, read, part A.
  - `tests/test_adni_width.py`: 15 tests.
  - `causal/stage90/`:
    - part A: `run_stage90.sh`, `part_a_draw{0,1,2}.json`, `part_a.txt`;
    - B: `job_b.sh`, `submit_b.sh`, `wait_b.sh`, and `b/` with B's aggregate reports.
- **Status, 30 Nov.**
  - A started about 10:28 on the PC (three draws side by side).
  - B was submitted at 10:33 as `burden-s90-b`, with the user's OK.
  - The user chose to run both the export and the charts on the cluster.
    - The four scripts the checkout lacks (`adni_width.py`, `chart_check.py`, `panel_check.py`, `pool_check.py`) were
      copied into its untracked `stage90/` folder, checksums checked.
    - ADNI's per-subject codes stay in the cluster checkout's `adni/stage90/`. Only aggregate reports come back.
  - B runs beside A, so B's reading counts as the first guess only if A works.
- **B, read 30 Nov 11:00** (`burden-s90-b` ran 10:33–10:58; `causal/stage90/b/b.txt`). The first guess is k0 = 17,
  pending A.

  | code | s | reads | band | knee | cross-seed score | TwoNN T1 / FLAIR (on the sphere) |
  |---|---|---|---|---|---|---|
  | `adni_predict1_c24_20k` (seed 42) | 24 | 14 | [.082, .113) | 7 | −.348 | 10.22 / 10.31 (9.77 / 10.05) |
  | `adni_predict1_c24_20k_s1` (seed 1), the pick | 24 | 17 | [.080, .123) | 13 | −.060 | 12.30 / 12.83 (11.98 / 12.52) |

  - **The pick and k0.** The pick is seed 1, the higher of two negative scores, so k0 = 17. That is not too narrow
    (17 ≤ s − 3 = 21). If A works, C trains three seeds at 20 units.
  - **No sharp width.** The bound falls steadily from about 1.1 at 2 units to .01 at 23, with no step like the fixed
    bank's. Both bands are narrower than .05–.15 (rule 2's test, formally applied to C's pick).
  - **The two seeds disagree:** they read 14 and 17.
  - **Expectation.** s 24 or close: right. k0 between 10 and 18: right. The two readings within two of each other:
    wrong.
  - **Why both cross-seed scores are negative** (described; the 11:30 reading below was corrected at 12:00 by B′).
    - The score is a worst-direction measure. Its ceiling is each code's own other view, read on the 431 validation
      and test subjects, which the encoder never saw.
    - That ceiling is only .28–.36 here (T1 / FLAIR), against about .9 on the synthetic banks.
    - At 11:30 this was read as "the weakest directions agree at only about r .55 on unseen subjects, because the
      codes memorize their training subjects". **B′ measured it directly, and that reading was wrong.**
      - On unseen subjects the 24 canonical directions agree at r .70–.98 (20 of 24 above .8).
      - On the held-out training subjects they agree at .85–.99.
      - So the codes memorize a little, but every direction stays clearly shared on new subjects.
    - The low ceiling belongs to the score's own measure: the worst generalized direction of a kernel map, chosen on
      training subjects and read out of sample. It is not the agreement of any canonical direction.
    - What stands: the score cannot pick a complete code on these codes.
- **Recorded 30 Nov about 10:26, before any of part A's draws: rule 3's margins may not fit.**
  - What was run: a smoke run of `adni_width.py part-a` checked the code end to end. It used draw seed 99 (not one of
    A's three), 7 units only and 1 restart. Its output is kept as `causal/stage90/smoke_draw99.json`.
  - What it showed: 7-unit charts that held scored .10–.34 below their parents' cross-seed scores, about as far as
    charts that failed (.17–.30).
  - A likely reason: a chart drops its parent's curve units, so a kernel map from it predicts another code's curves
    less well even when no content is lost.
  - So rule 3 is set from part A's scores before it is first applied (in D, after C), as follows.
    - If every holding chart's gap (chart minus parent) lies above every failing chart's, rule 3 works at or above
      the lowest holding gap and fails at or below the highest failing gap.
    - If the gaps overlap, rule 3 is described only.
  - No other rule changes.
- **A, read 30 Nov 11:25** (10:28–11:22; `causal/stage90/part_a.txt`). Rule A works, so B's k0 = 17 stands as the
  first guess.
  - **The rule reads 7 in every holding parent in every draw** (12 of 12) at ADNI's sample sizes.
  - **Bands:** 10 of the 12 holder bands contain .05–.15. The two misses are s3's [.054, .151) and [.040, .142).
  - **The knee does worse here:** it reads 7 in only 8 of 12 holder cases (6 in the rest). The post hoc knee idea
    from stage 89 is weaker at this size.
  - **Charts:** 7-unit charts of holding parents hold in 10 of 12 (s3 fails in draws 1 and 2). 8-unit charts hold in
    12 of 12: |C| + 1 again.
  - **The failing parent s4 reads 7 in all three draws** (6 at full size; its bound at 6 units is .102, .148, .129).
    At ADNI's size an incomplete code can read |C|.
  - **Rule 3 is described only, as recorded above.**
    - Holding charts' gaps (chart minus parent cross-seed score) run from −.278 to −.010.
    - Failing charts' gaps run from −.159 to −.001.
    - The two ranges overlap. A failing parent's chart sits close to its parent only because the parent's own score
      is already low.
  - **Expectation.** A works: right. Holding charts within .05 of their parents: wrong.
- **B′, a rule change: shared directions judged on unseen subjects.** Recorded 30 Nov about 11:45, before C and
  before any re-read result; the user asked for the re-read first.
  - **Why.** B showed that the ADNI codes partly memorize their training subjects. Chart_check's step 1 keeps a
    direction by its agreement on held-out training subjects, so it can keep directions that are shared only on
    subjects the encoder saw.
  - **From now on, on ADNI**, step 1 keeps a canonical direction only if its cross-view correlation on the 431
    subjects the encoder never saw (validation and test) beats both .5 and a shuffled-pairing null's 95th percentile
    on those subjects.
    - The directions are still fitted on the training subjects' fitting rows.
    - The charts, the certificates and the cross-seed score use the directions kept this way. Certificates and scores
      stay on the same 431 subjects.
    - This uses those subjects twice, mildly. The keep test asks whether a direction agrees across views; the
      certificate asks how well the chart rebuilds it.
  - **Effect on the procedure.**
    - B is re-read this way as B′: no training, one cluster job.
    - The B′ pick's reading replaces 17 as k0. The too-narrow test and C (k0 + 3) follow unchanged.
    - C's codes are read the same way.
  - **Described:**
    - each direction's correlation on unseen subjects, beside its correlation on the held-out training subjects;
    - how many directions pass .8 and .9 on unseen subjects;
    - the re-read charts' bands and knees.
  - **Expectation, written before the re-read.** On unseen subjects the weakest directions agree at about .55. So most
    directions still pass .5, and the reading moves little (within two of B's).
    - If so, ADNI's width is set by directions that are shared but mostly view-private on new subjects, which the
      chart has to rebuild.
    - How the chart should treat those is the user's call.
  - **Submitted 30 Nov 11:31** as `burden-s90-b2`, with the user's OK.
    - Built: `adni_width.py --agree-on unseen` (`unseen_variates`; 17 tests, two of them on a toy code that memorized
      one direction).
    - Scripts: `causal/stage90/job_b2.sh`, `submit_b2.sh`, `wait_b2.sh`.
    - The cluster's `stage90/adni_width.py` was replaced by this version (sha256 `6a74d7aa…`). With the default
      `--agree-on training` it behaves exactly as B's.
    - Reports come back to `causal/stage90/b2/`.
  - **B′, read 30 Nov 12:00** (11:31–11:54; `causal/stage90/b2/b2.txt`): nothing changes; k0 = 17 stands.
    - Every direction passes the unseen-subject test in both codes (24 of 24). The charts, bounds, readings (14 and
      17), bands and scores are B's exactly.
    - Unseen-subject agreement:

      | code | above .5 | above .8 | above .9 | lowest | held-out training subjects |
      |---|---|---|---|---|---|
      | `adni_predict1_c24_20k` | 24 | 20 | 9 | .70 | 23 of 24 above .9 |
      | `adni_predict1_c24_20k_s1` | 24 | 20 | 6 | .74 | 23 of 24 above .9 |

    - **Expectation:** "most directions pass .5 and the reading moves little". Right: all of them pass, and it does
      not move.
    - **Reading.** All 24 units of ADNI's codes carry shared content, with agreement falling gradually across
      directions. The chart's bound also falls gradually (B). So on ADNI the width is a tolerance on a smooth curve,
      not a sharp |C|: 14 or 17 at .10, depending on the seed.
    - Per the rules, C trains three code-batch seeds at k0 + 3 = 20 units.
- **C submitted 30 Nov 12:49** as `burden-s90-c`, with the user's OK. One A100.
  - Training: `adni_codebatch_predict1_c20_20k_s{42,1,2}`, three seeds side by side, in `adni/runs` and `adni/logs`.
    About 3.5–4.5 hours.
  - Analysis, in the same job (about 40 minutes):
    - export, then charts with B′'s keep test (chart codes saved);
    - the cross-seed score;
    - the read against k0 = 17 (rules 1 and 2);
    - D, the pick charted at k + 1 (`final_c.json`).
  - `adni_width.py` gained `final` (18 tests); the cluster's copy is now sha256 `04369a9e…`.
  - `causal/stage90/job_c.sh`, `submit_c.sh`, `wait_c.sh`. The watcher copies the aggregate reports to
    `causal/stage90/c/`.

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

### Stage 92: the quarter bank at the method's width, and a chart of the backbone (rules written 30 Nov about 13:00, before any of its runs, code or results; the user asked for both)

- **Why.** Stage 91 found two things on the quarter bank. The code holds the section at about .94 (nonlinearly),
  against the backbone's .97–.98. And the backbone keeps burden's own part where failing codes drop it. So what
  remains is lost in the head and the loss. Two ways at it:
  - **A: train at the method's width.** Stage 87 trained 10 units, but this bank's |C| is 8 (the seven factors, with
    the section counted as one), so that was |C| + 2. On the fixed bank |C| + 2 (9 units) held about half the time
    (item 51) and |C| + 3 (10 units) held 9 of 10. Stage 87's 4 of 10 fits the first. A trains at the method's
    |C| + 3 = 11 units.
  - **B: chart the backbone, no training.** Two views remove style by construction, so the backbone's shared part (GAP
    and first moments of the map, both views) is a content source that never passed through the head. B charts it,
    as the method charts a wide code, to see whether it is complete where the codes are not. It is a diagnostic
    only: CCA after training is not the method (archive §9).
- **"Complete" on this bank**, as fixed by stage 91 before its results: the seven own parts hold (the hold rule), and
  the section is read at N ≥ .948. N is an RBF SVM, 5-fold, on test subjects, the mean of T1 and FLAIR.
- **A: 11 units (Run:ai).**
  - S11cb: the frozen recipe at 11 units on `bank_causal_nofield_sections4`, seeds 56–65. These are S10cb's seeds, so
    each pair shares its data order and init seed.
  - Run through stage 87's `job.sh` (the checkout's tracked `warm.py`) as two A100 jobs of five side by side,
    `burden-s92-s11a` and `burden-s92-s11b`; about 3.5–4 hours.
  - Scored on the PC as stage 87 was:
    - the runs copied back; bundles;
    - `pool_check.py detect`;
    - the section by `section_readout.py`'s N and L;
    - charts at 7, 8, 9 and 10 units with certificates, saved so that their section can be read;
    - `panel_check.py panel`.
  - **Rule A1, complete wide codes:** works if at least 8 of the 10 S11cb codes are complete; fails at 5 or fewer;
    otherwise unresolved.
  - **Rule A2, the chart at the rule's width + 1:** every complete code's chart at its rule's width + 1 must hold and
    read the section at N ≥ .948. Works if all do; fails if half or fewer do; otherwise unresolved.
  - Described:
    - holds by the old rule;
    - N and L per code, and burden's own part;
    - rule widths and bands;
    - S11cb against S10cb, seed by seed;
    - the cross-seed scores' ranks.
  - **Expectation:**
    - A1 unresolved, with 6–7 of 10 complete. More codes should hold than at 10 units, but the section's N bar is
      strict.
    - A2 works: charts at |C| + 1 have held 17 of 17.
- **B: the backbone's shared part, charted (PC, no training).**
  - Runs: stage 87's fifteen (S10cb and S8cb).
  - Features per view, for the 2,000 training and 1,000 test subjects: the backbone's GAP (64) and the map's raw first
    moments (`models.moment_pool.spatial_moments`, 192). One GPU pass (`backbone_chart.py export`); no gauge is
    involved.
  - Chart:
    - chart_check's step 1 on those 256 features: CCA on the training fitting rows, directions kept by held-out
      agreement above max(.5, null);
    - then its chart at 8, 9 and 10 units (5 restarts), with certificates;
    - holds and the section's N on the 1,000 test subjects.
  - **Rule B, on S10cb's ten backbones:** the backbone's 9-unit chart (|C| + 1) is complete in at least 8 of 10 — the
    backbone route keeps what the head drops (works). It fails at 5 or fewer; otherwise unresolved.
  - Described:
    - the 8- and 10-unit charts;
    - S8cb's five backbones;
    - in each run, the backbone chart beside its code, complete or not;
    - s, the number of kept directions;
    - bounds and the rule's width.
  - **Expectation:**
    - Works for S10cb (8–10 of 10): the backbone keeps burden at .50–.57 and the section at .98 (stage 91).
    - S8cb's backbones lose more, 2–3 of 5: stage 47 found that narrow training costs the backbone too.
- **Order and limits.**
  - B runs now on the PC's GPU, for about 1.5–2 hours. It ends before stage 86b's scoring there, around 18:30.
  - A's two jobs were submitted with the user's OK (given 30 Nov about 13:00), beside stage 90 C on the cluster.
  - A's scoring runs on the PC after B.
  - `runs/` gets A's ten runs under new names, checked on both machines first.
- **Files:** `backbone_chart.py`, `tests/test_backbone_chart.py`, and `causal/stage92/` (`submit_a.sh`, `wait_a.sh`,
  `score_a.sh`, `b/`).

### Not scored: stage 79 (scored in stage 89 C, 27 Nov; the section below is the earlier note)

- Stage 74's width sweep repeated on the drawn bank (do the label-free width rules land on 11?). Its three Run:ai jobs
  (`burden-s79-width-*`) have completed; rules in the archive's section 9.

## 7. Next steps (proposed)

1. Stages 85 and 87 failed at the chart (at |C|: 7 of 13 hold; at |C| + 1: 17 of 17, post hoc) and where no wide
   code is complete. For the user to decide: test charting at |C| + 1 on fresh main-bank seeds, rules first (Run:ai,
   about three hours of training), or present the chart at |C| as unreliable and |C| + 1 as the width that has held.
   Either way code batches are part of the method (E3); present them as conditioned negatives.
2. Where the lesion's position is shared (stage 87: 4 of 10 complete wide codes; drawn bank: 0 of 19) the method
   rarely has a complete code to chart. Say so in the paper as its limit, unless the user wants it tested further.
3. ADNI: stage 90 (rules written 30 Nov). First guess from the 24-unit codes' charts; three code-batch seeds at the
   guess + 3; the pick charted at its reading + 1. FreeSurfer anchors come after it. The gauge is recomputed before
   any export (stage 73).
4. The paper: resolve the theory draft's `\todo` notes; threshold sweeps and standard metrics for the hold rule.
5. Housekeeping: score stage 79 (the other session's); merge the two branches and commit when the user asks.

## 8. Recent stages at a glance

| stage | question | verdict | item |
|---|---|---|---|
| 64 | 8, 9, 10 units at five seeds | about half hold at 8 and 9 units | 51 |
| 65 | compressed 10-unit start; 10,000 more steps | no more holds | 52 |
| 66, 67 | label-free signals to choose runs (top-1; measured anchors) | top-1 passes narrowly; anchors choose well | 53, 55 |
| 68, 73 | the recipe on ADNI; why its evaluated code dipped | the gauge's stored statistics | archive §10 |
| 60, 70, 71, 71a | harmonic penalty; temperature; projector head | none helps; two hurt | 54, 56, 58 |
| 72 | a suggested local loss | would not target the lost factor | 57 |
| 74 | width sweep, fixed bank | spare units are curves; the loss's elbow overshoots | 63, 64 |
| 75, 76 | ρ1 as a detector; merging runs | ρ1 works at 8 units, not at 9–10; merging fails | 59–61 |
| 77 | a sufficiency term | 0 of 10, worse | 67 |
| 78 | stored versus recomputed gauge on synthetic codes | one verdict of 55 moves | archive §9 |
| 80 | a fresh head on a frozen failing backbone | 0 of 3 | 65 |
| 81 | 40,000 more steps on two failures | one repaired, slowly | 70 |
| 82 | identify wide, chart narrow | works (8 of 8; 7 units 4 of 4) | 66 |
| 83 | a 16-output projector | 2 of 10 | 69 |
| 84 | label-free completeness; chart width | both work | 68 |
| 85 | the method on fresh seeds, a second bank, without code batches | E1 fails (7-unit chart 3 of 5; 8 units 5 of 5), E2 fails (no complete wide code), needs code batches | 71 |
| 86 | 120,000 steps on two failures | unresolved: one stays repaired; the other creeps to .10 | 72 |
| 86b | seed 4 to 180,000 steps | submitted 30 Nov 09:29; about 6–9 hours | – |
| 87 | the lesion in one of four sections: the method and matched width | S1 fails (0 of 120: 4 of 10 wide codes complete; every 8-unit chart fails, every 9-unit one holds), S2: the position crowds (0 of 5) | 73 |
| 88 | do alignment and entropy tell a complete 8-unit code from an incomplete one? | entropy is blind to the lost direction; alignment sits at its floor; the loss prefers complete codes weakly (47 of 59 pairs) | – |
| 89 | label-free width checks | A unresolved (7 in 4 of 5), B mixed, C only TwoNN with its own offset passes, D fails on both banks (post hoc: jump at 8 on the fixed bank) | – |
| 90 | the label-free width on ADNI | A works (7 in 12 of 12 at ADNI's size); B and B′: k0 17 (seeds 14, 17), all 24 directions shared on unseen subjects, no sharp width; C waits for the user | – |
| 91 | where is the quarter bank's section lost (code, head, pooling)? | mostly a probe effect: code .94 nonlinear (.87 linear), backbone .98; not the pooling; burden lost after it | – |
| 92 | the quarter bank at 11 units (|C| + 3); the backbone's shared part charted | rules written 30 Nov; A on Run:ai, B on the PC | – |

## 9. Tried and dropped (do not retry without a new reason)

- For burden's precision on the drawn bank (items 1–32): more negatives (`--queue`), a running gauge, a Barlow Twins
  term on the code, group dropout, hard-negative weighting, the patch loss under jitter, wider heads, remainder units,
  critic weights, tail or pooled-vector prediction targets, a sharper 32-component residual for narrow codes.
- Lesion-specific tools (a lesion-blind third view, lesion filters): rejected by the user, who wants generic levers.
- More subjects: not available on ADNI.
- Two views as proxies for each other (proximal two-stage least squares, item 37); own parts by variance
  heterogeneity across age or sex (item 38); the theory's bridge (stage 46b, item 38): none removes the gap.
- At 8 units: every lever in finding 3.
