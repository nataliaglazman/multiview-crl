# Burden feasibility: handoff (rewritten 27 Nov 2026)

This file holds what matters now: the goal, how to run things, the findings the paper rests on, what is running and
what comes next. The full history to 27 Nov, merged from both sessions' copies, is in `HANDOFF_archive_20261127.md`.
Its section 7 (items 1–70) and section 9 (each stage's rules, written before its results) are the record behind
everything here. Item and stage numbers below, and "HANDOFF section 9" in scripts' docstrings, refer to that archive.
Repo-wide conventions are in `CLAUDE.md` at the root.

**Since 10 Dec 2026 this file is short.** At 1.16 MB it had grown past what a session can read whole, so it was
split. Nothing was reworded: each part moved verbatim. The file as it stood is kept byte for byte in
`HANDOFF_archive_20261210.md` (a record; do not edit it), and `HANDOFF_split_20261210.json` lists where each of
its line ranges went.

- **Read this file whole before working.** It holds the goal, how we work (section 2, with the stage-number list),
  setup, the findings the paper rests on, the theory's outline, the one-line verdicts of recent stages and of the
  stages the findings cite (section 8), next steps and what was dropped.
- **A stage's rules and readings** are in `causal/stageN/NOTES.md` (section 6 lists the exceptions). Read the notes of
  every stage you work on or cite.
- **The theory checks** (S1 onwards) are in `HANDOFF_checks.md`; **the dated log** (section 1's entries until 10 Dec 2026) is
  in `HANDOFF_log.md`.
- **Older verdicts and stage claims.** Section 8's rows for other stages below 227 (but 221) are in `HANDOFF_verdicts.md`;
  who claimed each stage number, when and on what request is in `STAGES_CLAIMED.md`. Both moved verbatim on
  15 Dec 2026, when this file had grown back to 169 KB; the file as it stood is `HANDOFF_archive_20261215.md`.
- **Where to write.** A stage's rules and readings go in its `NOTES.md`, rules before results as before. Its verdict
  goes in section 8 and is kept current: a correction changes the row too, and marks the withdrawn sentence where it
  stands in the notes. Dated entries go at the end of `HANDOFF_log.md`. No stage detail goes in this file.
- **Keep this file under 80 KB** (`wc -c HANDOFF.md`) so a session can read it in one go. Past that, move section
  8's oldest rows that sections 1 and 4 do not cite, verbatim, to the top of `HANDOFF_verdicts.md`'s table.

## 1. Where things stand

- **The paper: "identifiable in theory, missed in practice".** Yao et al.'s multiview theorem says a contrastive code
  as wide as the shared content (matched width) is a one-to-one function of that content. On a synthetic paired
  T1/FLAIR brain-MRI bank with a known causal model, the matched-width code (8 units for 7 factors) keeps all seven
  factors in only about half of training runs, and no change to training fixes that.
- **The method: identify wide, chart narrow.** Train slightly wider (10 units), keep the run whose code best
  predicts the other runs' codes, and compress it with a non-linear chart. On fresh seeds (stages 85 and 97) the wide
  codes, the pick and the label-free width (7) replicate. Read non-linearly, charts at the rule's width (|C|) are
  complete in 28 of 28 on both banks (stages 96 and 97); the linear hold rule passes 14 of 28. So what fails at |C|
  is linear readability, not content. One unit wider, charts pass the linear rule in 25 of 27 (stage 97: 8 of 10).
  Where the lesion's position is shared, complete wide codes are rare (sections 4 of 10, drawn bank 0 of 19), and
  without code batches there are none.
- **3 Dec, about 11:25: the user's decision on the criterion.** "the thing is i don't think we need to chase linear
  readability; we need consistent completeness, even if it's non-linear".
  - **The target is completeness:** every own part's kernel R² at least .7 of the readings' ceiling, in both views,
    and consistently across seeds. The linear hold rule is described from now on, not required.
  - **Read this way, the crops (S12, S13) are complete in every crop arm:** 6 of 6 at 7, 11 and 18 units, against
    0–3 of 6 for whole views at the same widths.
  - **But read on the whole view, crops plus whole views at 7 units are not complete (0 of 6).** And on the main
    bank the method's charts already hold when read non-linearly (stage 96: 18 of 18 at |C|; stage 97: 10 of 10).
  - **The open comparison is crops against the method itself,** and on the harder banks.
  - **Corrected 3 Dec about 15:45** (a read-only search of both handoff files, checked against the source lines).
    - The counts above are not all the same measure. Stage 96's and 97's are the kernel hold: both kernel-ridge
      values at least .40 in both views (line "A code holds non-linearly …" in stage 96). They are not .7 of the
      ceiling, a rule used only in the simulations S6–S13.
    - The harder-bank counts I cited before (stage 92 A's 5 of 10, stage 85 E2's none; also finding 10's 0 of 5,
      0 of 19 and 4 of 10) are linear hold counts. Stage 92's adds a section-accuracy condition.
    - So the harder banks were never read non-linearly, and whether the method's completeness is inconsistent there
      is open. Stage 116 reads them (section 6).
- **Paper draft:** the theory section is `paper/theory-matched-width-draft.tex` (four `\todo` notes for the user).
- **Not committed:** everything since `79ba8bc` in this checkout (stages 75–77, 84–86, `pool_check.py`,
  `panel_check.py`, `continue_check.py`, `warm.py --sufficiency-weight`, tests). The other session's work (stages
  78–83, items 63–66) is on `fork/temporal009-attention-full-width` at `7fab9e7`. Merge and commit only when the user
  asks; the archive already holds both sides' text.

- **The dated log** of what happened when (this section's entries until 10 Dec 2026) is in `HANDOFF_log.md`. New
  entries go at its end.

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
- **ADNI per-subject data stays on the cluster** (the user's rule since stage 90): codes, exports, subject-id files
  and the bank's manifest stay in the cluster checkout (`adni/`). Only aggregate reports (curves, accuracies,
  counts) come back to the PC. Anything per subject needs the user's explicit OK first. (On 1 Dec this session
  copied stage 90's exports to its scratchpad for about 20 minutes before the other session pointed to the rule; the
  copies were deleted.)
- **Another Claude session may be working in the same tree** (it writes under `causal/stage78`–`83`). Do not touch
  its files; agree stage numbers before using one (the next free number is 255). Each claim (whose, what, when, the user's words, where it writes)
  goes at the top of `STAGES_CLAIMED.md`; raise the next free number here in the same edit.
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
   (item 51). Which seeds hold is a lottery, and the GPU type changes it (items 50, 51, 58, 61). A failure costs the
   causal outputs: across 15 codes, the failures' effect bias is .115 / .113 against the holders' .067 / .057 (rbf
   learner; tabular covariates alone .60), and their image–tabular F1 is .09–.11 lower (stage 95, item 75).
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
   creeps from .01 to .10, a quarter of the way to holding, its gap settling on left–right. To 180,000 steps (nine
   times, stage 86b, item 74) seed 4 still fails. Its last value reaches .19 / .16, under half the .40 it needs, and
   since 130,000 it has gained only about .005–.01 per 10,000 steps. A larger step does not speed it usefully (stage
   93, item 77): over 20,000 more steps, three times the rate ends .02 / .03 above the recipe's rate, and ten times the
   rate drops the last value to .07–.12. Twenty times the recipe does not repair it either (stage 103, item 86).
   From 200,000 to 400,000 steps its last value moves from .20 / .22 to .22 / .22 (+.0013 / +.0004 per 10,000), and
   it fails at every scored checkpoint: the creep has stopped.
5. **ρ1, a failure detector at matched width, with limits.** ρ1 is the top held-out canonical correlation between the
   two views' backbone features once each is regressed on its own code (`pool_check.py detect`). At 8 units failures
   read higher than holders in 69 of 69 within-cell pairs, and the lowest ρ1 among three runs held whenever one did
   (items 59, 61). It fails at 9–10 units (7 of 10 pairs, item 60). It is measured against the run's own backbone,
   so training on it lowers it without fixing the code (items 65, 67): use it only to rank runs of one recipe.
6. **Identify wide, chart narrow: complete at |C| read non-linearly, linearly readable at |C| + 1 (stages 82, 85, 87,
   96, 97 and 99, items 66, 71, 73, 76, 78 and 79).** Read non-linearly (kernel ridge), the charts at exactly |C| of holding
   parents are complete in 18 of 18 on both banks, while the hold rule's linear readout passes 8 of 18. On ten fresh
   seeds (stage 97) that is 10 of 10 (linearly 6 of 10), and one unit wider the linear rule passes 8 of 10. Below,
   "holds" is the linear rule. A
   non-linear chart (an MLP autoencoder, shared by the views, of the wide code's whitened shared canonical directions,
   fitted on training subjects) brings a holding 9- or 10-unit code to 8 units without loss: it holds wherever its
   parent holds (13 of 13), own parts within .05. At 7 units it holds in 7 of 9; the two failures (stage 85) drop a
   weak direction and spend units on curves, as matched-width training does. With the lesion in one of four sections
   (|C| = 8, the section counted as one dimension) the chart holds at 9 units in 4 of 4 and at 8 in 0 of 4, each
   failure losing part of burden. In all: at |C| 7 of 13, at |C| + 1 17 of 17; with stage 97, 13 of 23 and 25 of
   27. The best linear compression never holds. Wider parents
   chart worse (at 8 units 12-unit parents 2 of 3, 16-unit 0 of 2; at 7 units none, stage 89 A). Downstream, stage
   82's charts match their parents: effect estimates with the rbf learner within .02, discovery of image–tabular
   edges F1 .88–.94 against .88–.96 (the true own parts .98). Over all ten main-bank charts (stage 95, item 75), 8 of 9
   with a holding parent keep its estimates. The charts' bias is .077 / .066, against .067 / .057 for codes trained at
   8 units that hold and .115 / .113 for those that fail. Linear adjustment reads the charts worse (.117 / .113). On
   fresh seeds (stage 97) 7 of 10 keep their parent's estimates; the other three's bias is .021–.026 higher in T1,
   and on average the charts sit .01 above their parents (.092 / .080 against .080 / .073). Training far wider
   (stage 99, item 79) costs the estimates nothing: complete 16-, 24- and 32-unit codes sit at .083 / .069, .076 /
   .069 and .082 / .078. Their charts cost more the wider the parent (8-unit charts .105 / .086, .113 / .103 and
   .130 / .115), as their rebuild bounds at 8 units grow (.05–.08 from 16 units, .12–.37 from 24 and 32). So the
   chart serves completeness at |C| and linear readability, not the estimates, and is best taken from a parent
   slightly wider than |C|. On independent factors (stage 102, item 81) every complete code and every 7- and 8-unit
   chart still holds all seven factors read non-linearly (linearly 6 and 8 of 10 charts, as on the main bank, but
   not the same ones). Readouts fitted on the main bank lose .1–.2 R² there on the factors with causes.
7. **Label-free checks for both steps (stages 84, 85 and 87, items 68, 71 and 73).**
   - Which wide code is complete: score each run by how much of the other runs' shared content its code predicts
     (worst direction, against the other run's own other view as the ceiling). The complete code scores higher in 10
     of 10 pairs at 9–10 units (ρ1: 7) and 68 of 69 at 8; among any three runs the top score is complete in 194 of 196
     triples that contain a complete one (stage 85: 10 of 10, every code complete; stage 97 again had every code
     complete, so it adds no test). It needs a complete run among
     those compared. It is weaker where failures miss narrowly: on the sections bank 16 of 24 pairs, and the top of
     three is complete in 62 of 100 triples (a random pick 48; stage 87).
   - The chart's width: the smallest width at which the chart rebuilds the wide code within .10 (worst direction, 95%
     bound) is 7 = |C| for every complete 10-unit code (9 of 9, and 10 of 10 on fresh seeds in stage 97; 6 units:
     .135–.31), and 8 on the sections bank (9 of
     10 codes: the section takes one dimension); incomplete codes read one less (stage 84's seed 4: 6; stage 85's
     drawn-bank codes: 9 in 7 of 10). The bound gives the width but does not certify the chart at it: incomplete
     charts read .025–.026 at 7 units from 10-unit parents (holders up to .033), .042–.082 from 12- and 16-unit
     parents (stage 89 A), and .010–.029 at 8 units on the sections bank (stage 87).
8. **What two views cannot give.** They identify the shared block, not its factors: the units are mixtures at every
   width, label-free discovery on them is at the mixing baseline, and the causal graph needs anchors (measured
   factors) (items 33–36, 40, 43). The paper's causal claims run on the block plus anchors.
9. **ADNI so far.** The 24-unit recipe trained on ADNI (stage 68). Its evaluated code dipped mid-training because
   evaluation read TailCode's gauge through stored running statistics; recomputed on clean training images, the dip
   is gone (stage 73). On the synthetic bank the stored statistics change one hold verdict of 55 (stage 78). Stage 90
   ran the method's width step on ADNI: the chart width follows the trained width (rule 1 fails). The rule read |C|
   on synthetic codes at ADNI's size (stage 90 A) but fails on codes with the boxes' agreement (stage 221, post hoc),
   so on ADNI's codes it is uncontrolled. The FreeSurfer anatomy needs 8–12 units (stage 105). On the 396 held-out
   subjects (never trained on), ADNI's shared width is at most about 15 at 2 mm: raw TwoNN 14.8–15.4 at 128–1,024
   units, and 14.0–16.8 (median 15.4) read on synthetic curves with no view noise (stage 244). The calibration at
   measured view noise does not fit ADNI's codes. Their held-out T1–FLAIR disagreement is not even noise: a single
   view reads +1.8 above the views' mean, against +6.6 for even noise, and the disagreement uses fewer directions and
   is not tied to neighbours in the code (stage 244). That calibration over-corrects, so held-out readings fall below
   its 7-latent curve (stage 242). Post hoc, where the disagreement is noise in few directions, the no-noise reading
   sits 5–6 above the true width, so the held-out width may be nearer 10. Pooled readings add the 1,016 training
   subjects, whose memorised codes read wider (raw TwoNN 29–32 against 14–16 held out, at equal numbers; stage 242)
   and 19–21 on the no-noise curves. Stage 150's pooled 15–16 at 2 mm (calibrated at measured view noise, flat from
   32 to 1,024 units) and about 14 at 3 mm from 256 units (stages 114, 150) rest on both effects, which pull opposite
   ways; 3 mm is not read held out.
   **Corrected 17 Dec** (the user: "Apply the proposal", stage 244): this gave the width as about 15–16 at 2 mm from
   the pooled codes calibrated at measured view noise, said it may read high because they pool training subjects, and
   said held-out subjects alone are not read.
   **Corrected 16 Dec** (the user: "Correct them"): this said the method had not run on ADNI and that the width has no
   plateau, still rising at 64 units (stages 107–109); stage 150 (read 11 Dec) superseded that.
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
- **The theory checks** (S1 onwards), each with its rules (written before its results) and readings, are in
  `HANDOFF_checks.md`. New checks go at its end.

## 6. Stage notes (moved out of this file on 10 Dec 2026)

- Each stage's rules (written before its results) and readings are in `causal/stageN/NOTES.md`, for stages 85 to 172.
  A new stage's rules go in its own `NOTES.md` before its results, as before. Its verdict goes in section 8.
- In the file of the stage they belong to: Stage 86b (`causal/stage86/NOTES.md`); Stage 104 B
  (`causal/stage104/NOTES.md`); Stage 114 follow-up (`causal/stage114/NOTES.md`); Stage 115b
  (`causal/stage115/NOTES.md`); Stage 115b follow-up (`causal/stage115/NOTES.md`); Stage 117b
  (`causal/stage117/NOTES.md`); Not scored: stage 79 (`causal/stage79/NOTES.md`); Stage 161 follow-up
  (`causal/stage161/NOTES.md`).
- Folders made for the notes alone: `causal/stage79`, `causal/stage153`, `causal/stage163`.
- Stages before 85: section 9 of `HANDOFF_archive_20261127.md`.

## 7. Next steps (proposed)

1. Stages 85 and 87 failed at the chart (at |C|: 7 of 13 hold; at |C| + 1: 17 of 17, post hoc) and where no wide
   code is complete. For the user to decide: test charting at |C| + 1 on fresh main-bank seeds, rules first (Run:ai,
   about three hours of training), or present the chart at |C| as unreliable and |C| + 1 as the width that has held.
   Either way code batches are part of the method (E3); present them as conditioned negatives.
2. Where the lesion's position is shared, complete wide codes are rare: stage 87 had 4 of 10 holding wide codes at
   10 units, and the drawn bank 0 of 19. At 11 units (stage 92 A), 5 of 10 are complete, and the cross-seed score
   finds them. But the label-free width reads |C| − 1 there, so the chart at its width + 1 fails (2 of 5). At
   |C| + 1 it held 5 of 5 (post hoc). For the user: a width rule that holds on this bank (rules first), or present
   it as the method's limit.
3. ADNI: stage 90 is done. The label-free width follows the trained width (16 units read 9–10, 20 read 10–13, 24
   read 14–17), so rule 1 fails and ADNI has no stable |C| at these widths. For the user: a wider pass (for example
   32 units) to see whether the reading levels off, or treat ADNI's width as a chosen tolerance and check what the
   code keeps, against FreeSurfer anchors. The gauge is recomputed before any export (stage 73).
4. The paper: resolve the theory draft's `\todo` notes; threshold sweeps and standard metrics for the hold rule.
5. Housekeeping: score stage 79 (the other session's); merge the two branches and commit when the user asks.
6. Longitudinal (`LONGITUDINAL_PROPOSAL.md`, updated 10 Dec):
   - Step 0 ran as stage 162 (read 10 Dec, section 8).
   - The ADNI steps' inputs were settled on 10 Dec (proposal section 0).
     - The brain masks are SynthStrip 1.6 on BET's output, reproduced on 16 scans.
     - BET (FSL 6.0.7.19's, reinstalled in `~/fsl`) reproduces the stored BET outputs exactly on the same 16 scans.
     - The user's tables (`new_data_2/`) replace the image list.
     - The download list is image IDs, written at the user's request (the 855-subject list returned about 13,000
       scans).
       - Use `/data/natalia/longitudinal/ida_image_ids_all.txt`, outside the repo: 1,690 IDs, about 77 GB.
       - The list covers 840 of the 937 picked ADNI3/4 sessions with both views (progression 74 of 77).
       - It came from the tables plus the user's IDA export, via `longitudinal_ida_ids.py`.
       - `ida_image_ids_added.txt` holds the 277 IDs not in the first list (`ida_image_ids.txt`, 1,414).
       - 97 picks are dropped. Most are ADNI4 visits whose T1 (or every series) is not in IDA yet, so a later export
         may recover them.
     - dcm2niix 1.0.20240202 gives identical data but different names. Use 1.0.20211006, the version that made the
       stored files.
     - Registration cannot be reproduced exactly.
       - The stored runs were on this PC's GPU (a Turing card then). Rebuilt for the 3090, GPU `reg_aladin` runs,
         but it is not repeatable (0.6–4.9 mm run to run).
       - The CPU path is repeatable and lands 0.3–2.5 mm from the stored transforms.
     - The user agreed (10 Dec, "Yes, both"): visit 1 of the longitudinal subjects is re-registered with the same CPU
       path as visit 2.
   - Downloaded 10 Dec into `/data/natalia/longitudinal/ADNI` (1,688 of 1,690 IDs).
     - Nothing goes into the visit-1 trees (`/data/natalia/ADNI`, `ADNI_FLAIR`): `scan_identity` stops identifying a
       subject's scan once a folder holds two visits.
     - One stable ADNI4 T1 waits on image 10864495, its same-day replacement. Rerun `manifest` once it is unzipped.
   - Preprocessing started 10 Dec, about 20:30, about 7 hours: `longitudinal_preproc.py run` (proposal section 0).
     - It covers 838 visit-2 sessions and the 662 subjects' visit 1, all from DICOM.
     - Outputs go to `/data/natalia/longitudinal/<visit1|visit2>/<stage>/`. Failures are in `logs/<stage>.log`.
     - It resumes where it stopped if rerun.
     - Done 11 Dec. 1 session failed registration (head far off-centre in the header). After `select` (the bank's
       rule; `/data/natalia/longitudinal/selected.csv`), 797 sessions / 635 subjects have both visits kept
       (close 363, progression 69, stable 365). Details are in proposal section 0.
   - Time as a view is a follow-up after 22 Jan.

## 8. Recent stages at a glance

Rows for stages 221 and 227 on and for the stages sections 1 and 4 cite. The rest (moved 15 and 16 Dec 2026) are in
`HANDOFF_verdicts.md`; a correction to one of those changes its row there.

| stage | question | verdict | item |
|---|---|---|---|
| 254 | does the readout shared since stage 212 understate ADNI's box reads (its kernel settings stop too early; one box reads both sides; R254a), and with a repaired readout do the 64-, 16- and 4-parcels around a box add to the box and the whole brain (R254b; MTL, DGM, lobar thickness; T1)? Stage 234's bank and pyramid, stage 235's targets. No training | rules written 17 Dec (desktop session 28783079; the user: "Write the rules"); noise check, build and submission to come, each on the user's OK | pending | – |
| 253 | do code batches built in the export's gauge change what the ADNI recipe learns? Arm G: stage 220's recipe with every rebuild coded in the recomputed gauge (`--rebuild-gauge recomputed`), seeds 42, 1, 2, V100, against CV: rule A (a_new, 431 new subjects) and rule M (stage 240's M, 272 held out), stage 246's margins (m_A .0685, m_M .01) | rules written 17 Dec 13:10 (session c9201e90; the user: "Set it up", after stage 248's reading); to build; three V100 jobs and scoring need the user's OK | pending | – |
| 252 | do frozen features from three public pretrained 3D networks (anatomix; OpenMind ResEnc-L, masked autoencoder and SimCLR) read the MTL and DGM own parts better than the same 256 boxes' T1 components and than their random twins (R252: both by .05, intervals above zero)? It decides whether two-view training should start from such features. No training | rules written 17 Dec 13:01, built by 15:50 (session 1ffe2e43, for 6abc8f08): the tests pass, on the real networks too; the .05 margin holds (no pass in 120 simulated null runs; a true gain of .07 passes about 3 times in 4); submitted 17 Dec 15:50 (the user: "Submit it"), running | pending | – |
| 251 | does the loss or the network carry the 2 mm autoencoder's 512-unit anatomy lead (held out, ae512 − c512: whole +.059, own +.066)? The InfoNCE (E512, stage 222's E) and the reconstruction loss (P512, stage 228's P), each on the autoencoder's encoder at 512 units on C's pipeline, seeds 42, 1, 2; stage 187's M held out; the gap splits into Δ_net, Δ_loss and Δ_pipe, which add up to it; a piece carries at ≥ .03 with its interval above 0 and its seeds separated, and is named if it carries on both tables | rules written 17 Dec 13:05 (desktop session 6abc8f08, after its evaluation; the user: "Write the rules"); built 17 Dec 14:15 (the user: "Build it"; a 512-unit smoke of both arms, the export path and the submission's dry run pass; NOTES "Built"); submitted 17 Dec 14:20 (the user: "Submit them"): six V100 jobs running at about 1.85 s/step, done about 01:00–02:00 on 18 Dec; `wait_s251.sh` (PID 2045863) then submits the scoring job and writes `rules.txt`. Expectation: no piece named (spread) | pending | – |
| 250 | does the matched width (8 units) become reliable when the frozen recipe trains on ten times the synthetic subjects (20,000 in place of 2,000), seeds 6–15, paired with stage 76 B (6 of 10 complete, 5 hold)? A control for claim C4. Rule R, codes complete read non-linearly: 9 or 10 rewords C4, 8 unresolved, 7 or fewer C4 stands | rules written 17 Dec about 13:00 (session 097eb1a4, for 6abc8f08); S16's simulation on a fixed 20,000 is complete in 3 of 3 (0 of 3 on 2,000). On the user's OK: bank built, gates pass (15:51); `burden-s250-a`, `-b` (A100) submitted 15:56, queued | pending | – |
| 249 | does stage 240's joined-seed gain (Δ_J +.030 on both tables, held out) exceed what seeds holding one content through differently curved maps read? Rule J's margin re-derived from N0R (stage 240's N0 with every seed carrying the same directions through its own invertible coupling flow), calibrated blind to Δ_J on C's a_new, cross-seed share, own-part agreement across the views, M, readable counts and Δ_K; power from N1R (N1 at q = 6 with N0R's flows); stage 240's Δ_J re-read (rule J′: stands / not shown). Simulation on the PC only, no ADNI data | rules written 17 Dec 10:43 (desktop session 772b0187, which ran the audit of a Codex review; the user: "write the rules for the new stage 240 check"). Known before: the audit's pilot (`pilot/`: identical-content seeds through curved flows read a_new .62–.67 and whole Δ_J +.021 to +.025, but their own parts agree .70–.72 across the views on new subjects against C's .13–.23, so it is not the null). Built 11:11 (`noise249.py`, `test_noise249.py`, `run_noise249.sh`): fast tests and G2 pass; G1 in full failed as written on round-off alone (scores within 1.0e-15, arrays bitwise), so correction 1 (11:17) reads it as arrays bitwise, scores within 1e-12, and it passes; calibration done 12:23: no pair passed, so the null is the written fallback (γ .75, fingerprint .18, noise .05, κ 1) and every reading carries "with an uncalibrated null" (misses a_new .60 and M(W) whole .163; curving enough for C's own-part agreement on new subjects makes seeds agree less than C's; a declared low-noise probe meets those but lifts the cross-seed share to .93). Near-miss settings described (20 draws each). Margin and power draws running from 12:56 (8 workers, `sim/chain.log`) | pending | – |
| 248 | do ADNI code batches pick other neighbours under TailCode's stored BatchNorm gauge than under the recomputed one (each subject's 31; stage 220's CV checkpoints)? No training | rules 17 Dec 10:40, A1 11:25 (session c9201e90, for 772b0187's audit); submitted 11:46 (the user: "Submit it"; `burden-s248`, CPU); read 13:05 (gates pass) | **R248a partly different, R248b near: the median subject's batch kept 22–25 of its 31 (gauge noise alone 29–30); the swapped-in ones sat just beyond (K 16–19 against 16).** Stage 131's finals alike. O does not follow the logs' stored-gauge top-1 collapse (ρ −.11). Synthetic C (described): O .48–.68, K 20–33. Arm: stage 253 (the user: "Set it up") | – |
| 247 | does a box's 1 mm-only part add to its 2 mm part (stage 245's follow-up, after T1's 1 mm-only detail alone read DGM .061)? Each of stage 212's 256 boxes read with its 2 mm part's top 64 components and its 1 mm-only part's top 64 together, against the 2 mm part's 64 alone and its 128 (width control), T1 and FLAIR, stage 235's corrected readout (R247: "adds" if together beats both by at least .035, intervals above zero). No training | rules written 17 Dec 09:38 (session 774476b4; the user: "sure" to "Should I set it up?"); built, stand-in test passes (planted T1 DGM +.894 adds; null −.009 to +.002); submitted 09:53 (`burden-s247`, CPU; `wait_s247.sh`); read 10:19 (gates pass: 36 anchor reads of stage 245 exact) | **R247: no different in either scan (together minus the 2 mm part: T1 MTL −.005, DGM −.015; FLAIR MTL −.015, DGM +.001).** Read beside the 2 mm part's 64 components, the 1 mm-only part's 64 add nothing: T1 DGM .125 against .140. Extra features cost this readout (the 2 mm part's 128 read .118), and the 1 mm-only components beat that width control by only +.007 [−.014, +.027]. So T1's 1 mm-only signal (.061 alone) is what the 2 mm image already holds. Rule: 2 mm stays; no 1 mm box model. A gain under about .03 is not ruled out | – |
| 246 | does training on about 2.5 times as many people make the 2 mm 20-unit contrastive seeds agree more on ADNI's 431 new subjects (R246A: a_new), keep more of what they carry in common (R246R: s / w), read more FreeSurfer anatomy (R246M: M, held out) and still gain from joining seeds (rule J)? Stage 220's recipe on the 1,121 plus about 1,676 AMIGO people with T1 + 3D FLAIR (140 ADNI outside the bank, SABRE 769, EPAD 456, PREVENT-AD 232, POPPY 79), against CV; 50,000 steps, read at 20,000 | rules written 17 Dec 09:35 (desktop session 9fa814cf; the user: "let's do step 1"; all four cohorts agreed, preprocessing on the cluster). 17 Dec 11:50: AMIGO's ADNI3 copies lack orientation (correction 2): 1,635 people, 99 ADNI. Simulation: m_A .069, m_M .01; check M passes, check R fails (24%). Correction 3 (user's choices): R described only; gate P on 20 people's PC-stored visit-1 scans (copy OK'd). Copy, export checks pass; extra bank 1,565 kept (gate E passes). Gate P failed (15:13: one of 20 lost to QC); correction 4 (user: "Correct and submit") counts QC losses: P passes. **Training submitted 15:40 (`burden-s246-b-s{42,1,2}`, V100, ~27 h); early read at step 20k (user's choice): export ~02:30 by `early246.sh`; scoring needs OK** | pending | – |
| 245 | what do ADNI's 1 mm boxes hold that the 2 mm boxes do not? Each 1 mm box (stage 243's) split per person into its 2 mm part and its 1 mm-only part, T1 and FLAIR: average images (back), one person's panel (kept on the cluster), per box the 1 mm-only share of the person-to-person variance and what the top 64 components keep of each part, the 1 mm-only part read alone (R245: "carries size information" if its best-box read is at least .035), sharpness by direction. No training | rules written 17 Dec 08:15 (session 774476b4; the user: "can you show me the 1mm vs 2mm images. this result doesnt make sense to me", then "yeah let's do that"); built, stand-in test passes (08:32; planted 1 mm-only T1 DGM +.884, null −.003 to +.001); submitted 08:59 after the user's `runai login` (`burden-s245`, CPU; `wait_s245.sh`); read 09:27 (gates pass: 18 anchor reads of stage 243 exact; the split adds up) | **R245: T1 DGM carries (.061), T1 MTL no (.032), FLAIR MTL no (−.008), DGM no (.019).** The 1 mm box's top 64 components keep 77% of its 2 mm part but 8% of its 1 mm-only part, so stage 243 read 1 mm boxes almost as 2 mm boxes. The 1 mm-only detail is about a fifth of how people differ in a box (median .21 T1, .22 FLAIR) and is structured (own top 64 hold .41, white noise .10). Open: new information or a copy of the 2 mm part (the parts read together are not yet read). Rule: a trained 1 mm readout is worth proposing; the user decides *(Answered 17 Dec 10:21 by stage 247: a copy. Read together, the two parts read no more than the 2 mm part, so no 1 mm box model.)* | – |
| 244 | what is ADNI's T1–FLAIR disagreement on held-out subjects: does it raise TwoNN as the calibrations' even noise does (the larger single view's TwoNN against the views' mean), does it use fewer directions (participation ratio), and do subjects close in the mean code disagree alike? Stage 150's fifteen 2 mm codes, the 396 held-out subjects, no training | rules written 17 Dec about 08:15 (desktop session 5fd737e4; the user: "Write the rules"); the worlds' disagreement sized to ADNI's measured held-out ν (08:18, before any result: stage 108's sizing measures up to a quarter more; stage 242's rule H reading stands either way, stage 150's curves carry more noise than its codes, described); correction 1 (08:26) from the PC simulation: rule 3's cut 0 (the even-noise 95th percentile called plain noise tied). Cuts: S_V ≤ +5.52 not even noise, ≥ +8.16 more; S_P ≤ .870 fewer directions; S_N ≥ 0 tied; gate P passes (power 1.0 against smooth worlds, false calls ≤ .10). Built 08:35 (tests pass); submitted 08:59 ("Submit after login"), DONE 08:59; read 09:07 (gate G passes) | 1: not even noise (S_V +1.80; even noise +6.60, few directions +1.99); 2: fewer directions (S_P .515); 3: not shown (S_N −.032): the few-directions pattern. Described: the same people disagree most in every seed (+.37 to +.52); calibrated with no view noise, held-out reads 14.0–16.8 (median 15.4), pooled 19.1–20.8; post hoc, that reading overshoots few-direction worlds by 5–6. Finding 9 and A1 updated 17 Dec (the user: "Apply the proposal") | – |
| 243 | does 1 mm show more of the MTL and DGM own parts than 2 mm in stage 212's 256 boxes, FLAIR (R243a) and T1 (R243b) read apart (each box's top 64 components, bank_n4_192 against bank_n4_96, stage 235's corrected readout, margin .035)? No training | rules 16 Dec 21:23 (session 774476b4; the user: "would 1mm help", then "let's do it"); A1 21:38: at 112 stand-in subjects a null read "more" (+.043, the readout's loss to noise differs by size when subjects are few), so the test uses ADNI's 1,019 (null gaps −.011 to +.001; planted 1 mm pattern +.879 "more"); rules unchanged. Built 22:36, dry run passes; submitted 22:36 (one CPU job, burden-s243), ran to 22:59; read 23:02 | **No different: 1 mm shows no more of the MTL and DGM own parts than 2 mm, in either scan.** *(Narrowed 17 Dec by stage 245: true of each box's top 64 components, which keep about 8% of its 1 mm-only detail; T1's 1 mm-only detail alone reads DGM .061.)* Gates pass (G1 12 reads exact; alignment r 1.0000). Corrected 1 mm minus 2 mm: FLAIR MTL −.000, DGM +.000; T1 MTL −.007 [−.011, −.003], DGM −.004; the same boxes win (214; 028, 121); 256 components read less at both sizes. FLAIR's half-of-T1 read comes from its contrast, not its voxel size. Expected "no different" (right) | – |
| 242 | does ADNI's TwoNN width read wider on the 1,016 training subjects than on the 396 held-out ones at equal numbers (rule M), and does the width calibrated on held-out subjects alone differ from stage 150's pooled 15–16 (rule H)? Stage 150's fifteen 2 mm codes (32–1,024 units), no training | rules written 16 Dec about 20:30 (desktop session 5fd737e4; the user: "Write the rules"); correction 1 (21:05–21:09) from the PC simulation: one pooled statistic per rule, rule H over 128–1,024 units (held-out calibration unreadable at 32, 64), one-sided cuts from the null at D 14 and 16 (S_H ≤ −1.072 reads high, S_M ≥ +1.126 training wider); H catches memorisation of stage 188's size in 45–90% of worlds, false calls 5%; H high quotes the range W_ho–W_pool. Built 21:27 (the user: "Build the scorer"): tests pass, gate C reproduces at 32 units, dry run passes; submitted 21:29 (the user: "Submit the job"); read 22:00 | **M: training reads wider** (S_M +14.68, cut +1.126; simulation's largest +3.51): raw TwoNN at 128–1,024 units 29–32 on training subjects, 14–16 held out; held-out views disagree five times more (.20–.24 against .03–.04). **H incomplete:** held-out readings fall below the held-out calibration's 7-latent code, because ADNI's disagreement is not its even noise (post hoc: halving raises ADNI's readings, lowers the generator's). Finding 9 and A1 unchanged by rule; to the user | – |
| 241 | how much of the low ADNI own-part reads comes from how own parts are defined and read: on stage 227's aligned bank (1,014 subjects, stage 235's honest targets), does the T1 box read MTL and DGM own parts better when the base drops the near-copies (N: the CSF spaces a group's structures wall, asymmetry indices built from its columns; R241a), when the box's features have the base taken out of them first (conditional read C; R241b), and does stage 234's whole-brain gain close under C (R241c)? G (GLOBAL only) and the per-box codes described | rules written 16 Dec about 17:30 (desktop session a8d51fa3; the user: "Write the rules", then "yes, write the rules"); margin (22:37): m_ab = m_c = .02 (floor; null FP 1%, 0%); built 17 Dec, test passes; submitted 08:59 (`burden-s241`; the user: "Submit it") | pending | – |
| 240 | do the 2 mm 20-unit contrastive seeds' seed-specific directions carry anatomy: does the part of each C seed that the other two reproduce (stage 188's shared part) read stage 187's FreeSurfer table and own parts as well as the whole code (rule K), and do the three seeds joined read more (rule J), on the 272 held-out subjects, margins from a null simulation? | rules written 16 Dec about 16:00 (desktop session 9fa814cf; the user: "Write the rules"); correction 1 at 17:45 from the null's pilot: rule K cannot see anatomy one seed holds alone (M takes the seeds' median), so that question rests on rule J; N1's strengths set on Δ_J. Simulation (PC, from 17:51): N0's 200 draws done 19:34, margins at the .01 floor on both tables, N0 check passes (100% and 99.5%); N1 at q = 6 check passes (adds 94.5% and 100%); J20 fallback weak (12.5% and 63%), noted. Scorer, tests (23 pass) and job scripts built 22:10; simulation done 22:24; DRY=1 dry run passed 22:28; burden-s240 submitted 17 Dec 08:04 on the user's OK, done 17 Dec 08:08 | **Each seed holds anatomy the others lack: the three seeds joined read clearly more than one.** Gates pass (G1 and G2 exact). Held-out, both tables K keeps and J adds: whole Δ_K +.002 [−.003, +.009], Δ_J +.030 [+.017, +.042]; own Δ_K −.002, Δ_J +.030 [+.019, +.041] (margins .01; S_J passes, so read with J, not J20). The CV replica reads the same (Δ_J +.033, +.031). Described: J reads more than the 64-unit codes on whole (+.016 [+.003, +.029]), equal on own; M(J) .216 against the image's .197 on whole; O alone reads below zero but above noise (+.033, +.023); largest Δ_J gains on volumes (fourth and third ventricle, WM hypointensities, cerebellum, total and cortical GM/WM). Expected whole: J adds nothing (wrong); own: K keeps, J adds at about the margin (right, at 3× the margin) | – |
| 239 | what is each box's shared width by calibrated TwoNN (stage 108's protocol and synthetic calibration rebuilt at 32 units, the bank's sizes and the boxes' noise ratios) on stage 218's 160,000-step box codes, and can it see small widths there (positive control, in- and out-of-family)? R239: per-box widths measured / partly / unmeasured | rules written 16 Dec 15:24 (session 774476b4; the user: "we need the width to satisfy the theory of yao", then "yes"); amended 15:45 and 15:48 (GRIDE at n1 = 32 for full-scale TwoNN, calibration by measured noise, trust per width); build paused 15:52 (single-scale estimators cannot read 1–2 latents at n = 1,552); **rule replaced 16:20** before any ADNI read (the user chose "Scale-curve redesign"): each box's width = the nearest reference GRIDE curve over n1 = 1–256 (sine and tanh references), trusted per width where codes are recovered against the other family's references (simulation: widths 1–5 always, 6 mostly, 8+ by family); test passes; calibration (PC, 16:29) and burden-s239 (CPU measure, started 16:27) done, read 16:33 | **R239 unmeasured (7% of 256 boxes measured).** At the boxes' noise (.10–.26) widths 1–5 (6 in two bands) are trusted; 169 boxes read wider (K 8–12, seeds agreeing), 61 fit no reference, 18 read 4–5 on weak fits, none 1–3: no small per-box width, and no particular larger one. Every box's curve starts below the references and rises from n1 = 1 to 2 (the views' disagreement is not the references' even noise) | – |
| 238 | does the per-box T1–FLAIR code trained with code batches (each box's batch an anchor and its 63 nearest training subjects in that box's current code, rebuilt every 500 steps, no labels) read the MTL and DGM own parts better than stage 213's plain box code at 20,000 steps (R238a, stage 235's corrected readout, margin .035, 2 of 3 seeds), and is each box's leading direction less predictable from the other boxes' (R238b)? | rules written 16 Dec 14:57 (session 774476b4; the user: "yes to 1 and code batches"); built 16:07 (copy check exact, both tests pass); submitted by 16:14 (the user: "Check and submit"); all three seeds pre-empted and restarted on V100s; scored 18:54, read 19:01 | **No different: code batches change neither the MTL and DGM reads (R238a) nor box redundancy (R238b).** Gates pass (G1 21 reads exact; G3 spread .32–.68 after the first rebuild). Corrected MTL +.020, −.004, +.009; DGM −.006, −.021, −.001; redundancy .781–.785 against .781–.788 (m_b .05). Stage 218's 160k plain code still reads DGM .03–.05 higher and the T1 components .07–.08 higher; on DGM the trained codes read no better than their untrained twins (+.002–.008). Expected MTL "more" (wrong), DGM and R238b "no different" (right) | – |
| 236 | do stages 201–228's agreement verdicts (pooled a; 1,121 of 1,552 subjects trained on) stand on the 431 new subjects (rule E), and where does each difference lie: shared s, scan-specific a_new − s, own-scan w (rule H)? Validation and test rows apart | rules 16 Dec 12:45 (desktop session 9d193a28, from aab5d21a's audit); 10 tests and dry run pass; submitted 13:00 with the user's OK (`burden-s236`, CPU), read 13:20 | **6 of 12 earlier agreement verdicts change on new subjects; no recipe change of 201–228 reproduces more shared content (none reads H1).** Gates pass; C − CV level. W205 − C, R206 − C/CV "more" → no difference; D205 − C → less (−.035); 222: A222 agrees less, E222 "the network, part of it" (+.084) but scan-specific only (H5). AE − C stands (+.184) but reads H3 (s −.053, scan-specific +.236): proposes ae20 stop serving as an agreement target and pooled-a rows carry new-subject values. Described: T196 − C reads H1 (s +.090); seed pairs span about twice the a_new interval | – |
| 235 | do the own-part verdicts of stages 212, 213, 218, 223 and 227 stand with targets that do not share the readout's folds (`core235.py`, stage 209's design)? | rules 16 Dec 12:32 (desktop session 1b1fe883, for aab5d21a's audit); submitted 14:48 (the user: "Yes, submit"); read 15:25 | **all 16 stand**, also at margin .035; honest targets move the codes against the boxes up by .002–.016; stage 230 should use `core235`'s targets; `causal/stage235/NOTES.md` | – |
| 234 | on stage 227's aligned bank, does a GEO256 box read together with the larger parcels that contain it (a nested pyramid merged from the 256 boxes on coordinates: 64, 16, 4, whole brain) read the MTL and DGM own parts better than the box alone at the same width (R234a: P, the box's 64 components and 16 from each ancestor, against W, its 128 components), and is any gain only the whole brain's (R234b: P against X, the box and the whole brain's 64)? T1 ruled, FLAIR described; stage 230's folds, readout and training-fold choice | rules written 16 Dec about 12:20 (desktop session ffff046c; the user: "can we try to combine the parcels at different coarseness levels in some way? e.g. finding features at different scales", then "Write the rules"); amendment A1 12:25, before any result (R234a's third verdict is "no different": the null's intervals are about ±.02); margin m = .030 from the noise check (13:06; at the .02 floor a third of nulls would give a call); built and stand-in tested 13:36 (the user: "Build it"; `test_score234.log` passes, with a noise-FLAIR check); `DRY=1` submit passes 13:37; submitted 13:38 with the user's OK ("Yes, submit"; `burden-s234`, CPU; running 13:39; `wait_s234.sh` copies back the aggregates); read 14:06 | **R234a adds** in both groups (P − W MTL +.037, DGM +.065); **R234b: MTL unresolved, DGM the whole brain carries it** (P − X +.010 / +.007, a middle-scale gain of m excluded in both; X − W +.027 / +.057). B reproduces stage 227 exactly. But W (128 components) reads below B (64) by about .02, so against stage 227's reader the gain is MTL +.018 (under m) and DGM +.042 (whole brain alone +.035). The larger parcels alone hardly read the own parts (whole brain .017 / .020): a suppressor, most likely the own parts' definition (minus what the rest of the brain predicts), not scale. FLAIR shows no DGM gain at m. No trained pyramid (section 9); the rules' "whole-brain summary beside every box read" waits for the user's word. W is stage 230's arm C (parity check) | – |
| 233 | does the number of training subjects set the 2 mm 20-unit contrastive code's seed agreement: trained on a fixed random half (560) of the 1,121 training subjects (H, stage 131's recipe, seeds 42, 1, 2, V100), do its seeds agree less than stage 220's CV on the 431 new subjects (rule N: a_new), and is the drop in the content both scans show (rule F: s, stage 219's split), margin .03 from stage 219's null? | rules written 16 Dec about 12:15 (desktop session 31465f16; the user asked "so what in the world could be causing the low cross-seed stability?", then said "Write the rules"); tests the account that 1,121 subjects pin down only part of a 20-unit code and each seed fills the rest its own way; step 10,000 (equal passes per subject) described, read one way only; built 16 Dec about 14:10 (stage 220's trainer copy with `--train-rows`, an export that recomputes the gauge over the half, `score233.py`; nine rule changes before any run, among them the half's make-up read without age or sex, which the bank lacks); copy and export checks, 8 tests and the dry run pass; submitted 16 Dec 14:13 after the user's "Yes, submit": `burden-s233-h-s{42,1,2}` running on V100s, each log naming the half; `causal/stage233/wait_s233.sh` submits the scoring and reads the rules (results expected about 01:00 on 17 Dec) | pending | – |
| 237 | does tau PET's link to cognition hold across subsamples once its two measures are one node? With them merged (standardized sum), on stage 232's own 100 80% subsamples per seed of A1's 303 subjects: is the merged node adjacent to the composite cognition node (R237b) and, with the ten scores kept, to a score (R237a), robust at .70 in two seeds? Gates: A1's graphs and stage 232's correlation matrices rebuilt (G1); stage 232's unmerged composite shares reproduced exactly (G2) | rules written 16 Dec 13:26 (desktop session b2b16421; the user: "Yes, set it up"), after a noise check at n 303 (R237b robust in F, F2 and FR, .40/.00 in D, never in N; R237a reads whether one score keeps its own link: F .87–.90, D .97–1.00, FR .30–.57, F2 .13–.23); the full-sample graphs were already known (stage 232's post hoc); built; stand-in test passes; dry run passes (14:00); submitted 14:00:57 with the user's OK ("Yes, submit"; `burden-s237`, CPU); ran 14:01–14:05; read 14:07 | **both robust: tau PET links to cognition once its two measures are one node.** G1 passes (matrices equal stage 232's exactly); G2 passes (unmerged shares .23/.33/.38 as stage 232's). R237b **robust** (merged node – composite 1.00/1.00/1.00; no other biomarker in any subsample). R237a **robust** (merged node – a score .74/.86/.79; ADAS-13 .71/.82/.78, MoCA ≤ .06). Paired: merged-only 77/67/62, unmerged-only 0. Box 224 – composite .84/.99/.58. Expectation right on both. Limits: subsamples share 4/5 of subjects (stability, not replication); direction comes from the tiers (stage 232's sink post hoc: a shared cause such as disease stage fits too). Graphs of biomarkers and cognition should merge near-copies |
| 232 | does PC miss the biomarker–cognition link in stage 225 A1's 40% graph (303 subjects) because the ten scores screen each other? For the biomarker–score pairs with R² at least .13 given tier 0 (24 on stage 229's numbers, all tau PET or pTau217), are they independent given the other nine scores (R232a: at least .80 screen, at most .20 do not)? With the ten scores replaced by their first principal component, is a biomarker adjacent to it in at least .70 of 100 80% subsamples in two seeds (R232b)? | rules written 16 Dec 12:13 (desktop session b2b16421; the user asked "can we test for this" about stage 229's post-hoc explanation, and to "triple check that everything in this analysis makes sense"), after a noise check on simulated data at n 303: both rules separate the explanation from direct links, the composite gains no false edge, and an empty ten-score graph does not tell the two apart. Built and stand-in tested 12:15 (`test_score232.log` passes); dry run passes; submitted 12:24 with the user's OK ("Yes, submit"; `burden-s232`, CPU); ran 12:25–12:35; read 12:53 | **mixed: the scores screen each other, but one composite score does not bring the link back; post hoc, the three tau markers hide it from each other.** G1 passes; `audit232_exact.py` rebuilds every full-sample graph and test from the returned correlation matrices. R232a **screen** (21 of 24 strong pairs independent given tier 0 and the other nine scores; the three that stay are with ADAS-13). R232b **does not appear** (.23/.33/.38; no biomarker in any full-sample graph; the composite links to box 224, .83/.97/.47). Expectation: R232a right, R232b wrong. Post hoc (exact, `posthoc232_composite.py`): the composite's partial r with tau PET given tier 0 is .57, but given the other two tau markers each one's own part is r .13–.15 (p .012–.025), short of the .148 PC needs at n 303. In the noise check's worlds the composite read tau PET better than ADAS-13 (R² .36–.40 against .34–.35) and entorhinal's own part was r .22–.23; in ADNI it reads it worse (.33 against .35). Each score alone (described): delayed logical memory and delayed RAVLT link to entorhinal tau PET (.98, .81 of subsamples), MoCA and Trails B to meta-temporal (.62, .49), ADAS-13 only .35–.54. So stage 229's "no biomarker–cognition edge" is PC missing a real link shared by near-copies on both sides, at α .01 on 303 subjects. **Post hoc, tau PET merged** (12:58; the user: "Yes, check it"; reading fixed in NOTES first; exact, full sample, `posthoc232_merged.py`): **merging brings the link back** in 3 of 3 seeds. The merged node links to the composite (r .59 given tier 0; .37–.39 given the other biomarkers and the 32 boxes, p ≤ 7e-10), and to ADAS-13 with the ten scores kept. So the two tau PET measures (r .874) were what hid the link. The arrow's direction comes from the tiers; robustness across subsamples is not tested |
| 231 | stage 209 at 64 units: does a 64-unit contrastive code (2 mm stage 150, 1 mm stage 210) add to FreeSurfer's table (with ASHS ICV and acquisition) in predicting the 14 ASHS subfields (rule G), and does the 1 mm-only content add beyond three 2 mm codes (rule P)? Stage 209's pipeline unchanged; margins from its simulation rerun at 64 units; the 20-unit groups re-read in the same job (gate A: stage 209's G and P within .0005); W = G(64) − G(20) described | rules written 16 Dec 11:35 (multiview-crl-e0; after stage 210 the user said "yes" to writing them); built 11:43 (8 tests pass); simulated 12:03–12:24 (m_G −.020, twice stage 209's kernel cost; m_P .0083; power 1.00 at .02/.05); after the user's "yes", dry run passed and `burden-s231` (CPU) submitted 12:30; `wait_s231.sh` (PID in `causal/stage231/wait.pid`) reads the rules | G 2 mm and 1 mm **UNRESOLVED** (C2 −.013, C1 −.017; every seed below 0; m_G −.020), P **DOES NOT** (+.004); gate A exact; W: C1 −.012 [−.019, −.008], others about 0; no 64-unit code adds to FreeSurfer's table, and the 1 mm-only trace at 20 units is gone (read 16 Dec 12:34) |
| 229 | (A) with box 214 (left hippocampus–amygdala) added to stage 225's 70% graph, does box 224's link to cognition move to it (R229a, across 80% subsamples; R229b, a planted check that PC tells the two apart)? (B) how firm are A1's biomarker edges and arrows inside tier 1 across 80% subsamples of its 303 subjects (R229c), and what does no biomarker–cognition edge rule out (R229d)? | rules written 16 Dec 10:40 (desktop session d60ac7d7; the user: "Yes, write rules", then "also can we review the biomarker edges?") after noise checks on realistic stand-ins; built and stand-in tested 10:55; dry run passes; submitted 10:56 with the user's OK ("Yes, submit"; `burden-s229`, CPU); ran 10:57–11:13; read 12:18 (desktop session b2b16421; the user: "can you read the stage 229 results?", then "triple check that everything in this analysis makes sense") | **box 224's link is shared with box 214; A1's biomarker skeleton and four of its arrows are robust across subsamples but are not causal order; "no biomarker–cognition edge" does not mean "no link".** G1–G3 pass. R229a **neither box carries it alone** (d −.53/+.89/+.07; f224 .06/.89/.12, f214 .59/.00/.05; f224 without box 214 .81/.92/.60): the box whose node reads ADAS-13 more strongly takes the link (R² given tier 0 .172 against .141 in seed 42, .165 against .112 in seed 1; close in seed 2 and lost from both), so by the rules the reading names both, as medial temporal. R229b **separates** (planted outcomes found on their own box in 189–192 of 192 runs, on the other box in 0). R229c: all eight edges **robust** (.77–1.00); NfL → pTau217, NfL → GFAP, pTau217 → Aβ42/40 and tau PET meta-temporal → pTau217 **robust** (.72–.96), GFAP → pTau217 **fragile** (.41–.46). R229d: s80_bio **.16** (R² .13 given tier 0; at .08 Aβ42/40 1.00, GFAP .92, NfL .69, the tau PET measures and pTau217 .29–.33). Expectations: R229a (box 224) wrong; R229c partly wrong (the NfL edges and four arrows firmer than expected); R229d right at its second value. The real biomarker–score R² given tier 0 reach .35 (tau PET meta-temporal – ADAS-13) with no edge; any biomarker–score edge appears in .19–.31 of subsamples. **Audit** (after the results; `audit229_exact8.py`): PC on the 8 × 8 correlations of APOE4, age and the six biomarkers reproduces A1's biomarker subgraph exactly. The colliders at pTau217 come from the biomarkers' own correlations: entorhinal tau PET separates meta-temporal tau PET from GFAP and NfL, and pTau217 makes them dependent. The cognitive scores in the stored sets are not needed. pTau217 → Aβ42/40 and NfL → GFAP follow by Meek's rule 1, the second from a borderline separation (age and GFAP given NfL, p .012). 80% subsamples overstate how firm such arrows are. Disease stage is a likely hidden common cause in a cross-sectional sample. rules.txt labels box070 – age – nfl a collider, but the tiers forbid arrows into age (a label slip; no rule uses it). The plain explanation for the missing edge (the scores screen each other) is tested in stage 232: they do, but that is not why the edge is missing (see its row) |
| 228 | does C's pipeline carry the 2 mm seed-agreement gap: does the autoencoder's encoder with its reconstruction loss, on C's pipeline (P, the fourth cell of stage 222's network × objective table), agree like CV or like ae20 (rule P), and do removing the shifts and rotations (P−J, rule J) or the residual channel (P−Q, rule Q) raise its agreement, margin .03? | rules written 16 Dec about 09:45 (desktop session af482f27; the user: "can we do the ablations with shifts and rotations etc.?"); built 16 Dec about 10:10 (the user: "Build it"): one trainer change (`--recon-only` with `--backbone ae`), copy check passes (recipe, A and E unchanged exactly; P, PJ, PQ train and export; the InfoNCE trains nothing in P, shown by tripling it), export check passes, 14 scorer tests pass, `DRY=1` submit passes; submitted 16 Dec 10:17 with the user's OK ("Yes, submit"): `burden-s228-{p,pj,pq}-s{42,1,2}` (V100, all nine running by 10:20); `wait_s228.sh` (PID in `causal/stage228/wait.pid`) submits `burden-s228-score` after them and reads the rules. **Stopped, not scored (found 16 Dec 12:40, desktop session 81035b23):** all nine jobs left Run:ai about 11:55 (not listed; describe: "workload not found"); their logs stop at steps 3,750–3,900 (P, PJ) and 6,300–7,000 (PQ) of 20,000 with no error; the watcher exited at 12:08 (gate T); cause not recorded. A rerun needs the user's OK, and `submit_s228.sh` refuses while the partial runs and logs exist | not run | – |
| 230 | is FLAIR's DGM shortfall the reader's or the scan's: do better label-free readers (M: 4 boxes together, G: 512 boxes, C: 128 components, A: acquisition removed from the components) raise the FLAIR read (R230a) and close the gap to T1 (R230b), on stage 227's aligned bank? | rules written 16 Dec about 11:00 (desktop session 1434213d; the user: "Write the rules"); margin from a null simulation before the scorer is built; not built | pending | – |
| 227 | does aligning each FLAIR to its own T1 (stage 224 under A1) change the boxes' FLAIR read of the MTL and DGM own parts (R227a), and do stage 223's R223a and R223b hold on the aligned bank (R227b, R227c), on matched subjects? | rules written 16 Dec about 08:53 (desktop session 1434213d; the user: "Use it, drop the 13"); aligned FLAIRs copied to the cluster 09:00 (sha256 equal); `bank227.py` rebuilds `adni/bank_n4_96_coreg` (old rows minus the held-back, T1 copied, FLAIR through `adni_bank.prepare`), `score227.py` re-reads; both stand-in tests and the dry run pass 09:55; submitted with the user's OK ("Submit it"): `burden-s227` failed at its module check (no SimpleITK in the image), resubmitted 10:03 as `burden-s227b`; G1 passes (24 of 24 exact); 11 of the 13 dropped are in the bank; ran 10:03–10:39, read 10:44 | **R227a: alignment does not change the FLAIR read** (MTL +.003, DGM +.005, intervals cross zero); **R227b: the T1 bar overstates** (MTL +.053, DGM +.064); **R227c: above** (MTL 3 of 3, DGM 2 of 3). Gates pass (G1 24 of 24 exact; box Dice .966 to .973; pass 1 recomputes stage 223 exactly); 1,014 matched subjects. Misregistration is not why FLAIR reads less; stage 223's suspension lifted. Aligned bank `adni/bank_n4_96_coreg` (residuals built) kept on the cluster | – |
| 221 | (amendment A1) what is each box's label-free width (the paper's chart rule on the shared part of its T1–FLAIR codes, widths 1–8), are the blocks at that width the same across seeds, and what do they track (R221: at least half the boxes have a shared part in every seed, and the cross-seed block R² median is at least .70)? (first written: canonical components at .20) | rules written 15 Dec 13:46 (the user: "yes"); first written by mistake into stage 219's folder, moved 15 Dec 13:47; built and stand-in tested 14:03; amendment A1 14:47: per-box label-free width (the paper's chart rule) and features at that width; rebuilt and stand-in tested 17:11 (the width rule finds a toy box's true width 2); the width code copied into stage221/ and the global share parallelised, test passes 17:59; stage 218 read 18:09: the rule takes the 160,000-step codes; submitted 18:11 (the user: "Check and submit"; `burden-s221`, CPU, about 2–4 h; `wait_s221.sh` copies back the aggregates) ; read 22:25 | **R221 passes by its letter** (every box shares a part; blocks agree across seeds, median R² .754), **but 239–241 of 256 boxes per seed are wider than 8** (median 25 shared directions; width-8 bound median .83, need .10): *no small per-box width (withdrawn post hoc 16 Dec 15:05)*; global share .08; box 214 tracks the left temporal horn (.22) and age (.30) **Post hoc 16 Dec 15:05: the width rule fails a positive control. Simulated codes with 4, 8 or 16 shared latents all read "wider than 8" (bounds at width 8 .50–.92), so the per-box width is unmeasured, not shown to be large. CLAIMS A1 uses the same rule and needs the same control** |
| 64 | 8, 9, 10 units at five seeds | about half hold at 8 and 9 units | 51 |
| 68, 73 | the recipe on ADNI; why its evaluated code dipped | the gauge's stored statistics | archive §10 |
| 75, 76 | ρ1 as a detector; merging runs | ρ1 works at 8 units, not at 9–10; merging fails | 59–61 |
| 77 | a sufficiency term | 0 of 10, worse | 67 |
| 78 | stored versus recomputed gauge on synthetic codes | one verdict of 55 moves | archive §9 |
| 82 | identify wide, chart narrow | works (8 of 8; 7 units 4 of 4) | 66 |
| 84 | label-free completeness; chart width | both work | 68 |
| 85 | the method on fresh seeds, a second bank, without code batches | E1 fails (7-unit chart 3 of 5; 8 units 5 of 5), E2 fails (no complete wide code), needs code batches | 71 |
| 86 | 120,000 steps on two failures | unresolved: one stays repaired; the other creeps to .10 | 72 |
| 86b | seed 4 to 180,000 steps | still creeping: last .09 / .10 → .19 / .16, never holds; about .005–.01 per 10,000 steps since 130,000 | 74 |
| 87 | the lesion in one of four sections: the method and matched width | S1 fails (0 of 120: 4 of 10 wide codes complete; every 8-unit chart fails, every 9-unit one holds), S2: the position crowds (0 of 5) | 73 |
| 89 | label-free width checks | A unresolved (7 in 4 of 5), B mixed, C only TwoNN with its own offset passes, D fails on both banks (post hoc: jump at 8 on the fixed bank) | – |
| 92 | the quarter bank at 11 units (|C| + 3); the backbone's shared part charted | A1 fails (5 of 10 complete, every holder; the cross-seed pick is complete, 25/25 pairs), A2 fails (2 of 5: the width reads 7, one under |C|; 9-unit charts 5 of 5, post hoc); B fails (0 of 10 backbone charts hold) | – |
| 116 | are the harder banks' codes complete when read non-linearly (stage 96's kernel readout, existing codes)? | references 15 of 15; quarter 10u 8 of 10 (linear 4) and 11u 7 of 10 (linear 5); drawn 0 of 19 at 12–16u; no code batches 0 of 5; quarter 8u 0 of 5; main 8u recipe 6 of 10, AnInfoNCE and Euclidean E 7 of 10, plain batches 0 of 20. The quarter bank's linear failures were mostly non-linear encoding; the drawn bank's and matched width's are real | – |
| 109 | does ADNI's TwoNN level off in wider codes (48 and 64 units, stage 90's recipe, three seeds each)? | rule W keeps growing: medians 13.75 at 48 and 14.65 at 64 against 11.08 at 32; calibrated (post hoc) about 14 against 11; subsets do not fall; no levelling off by 64 units (expectation, unresolved, wrong) | 87 |
| 107 | a width estimate that does not follow the code's width (banks first) | R1: TwoNN trusted (medians 6.6–7.4 on the main bank at 8–32 units, |C| = 7); E1 bottleneck fails (8–20, follows the width); E2 local PCA fails (8–10); Levina–Bickel unresolved (5.5–6.3). R2: TwoNN tracks (9.2 on the drawn bank, |C| = 10). P0 ambiguous. R3 (ADNI) unresolved: TwoNN 8.3 / 10.0 / 9.8 / 11.1 at 16 / 20 / 24 / 32 units, not noise-inflated, near the anchor width; about 10 (stage 108: true widths 7.6–10.8) at these widths; for wider codes see stages 109, 113, 114 and 127. | 84 |
| 105 | do ADNI's codes hold FreeSurfer anatomy, and does the method's chart keep it? (no training; run on the PC) | H1 works (5–6 of 6 adjusted anchors ≥ .10 above the untrained twin in every pick and view; asymmetry's passes are an artefact of negative R²); H2 unresolved (27 of 28 drops ≤ .05; thickness in T1 .055, from the 20-unit pick's chart at 14); anchors need 8–9 / 9–12 / 12–15 units at 16 / 20 / 32 (readings 9–10 / 10–13 / 19–23); 64 image PCA scores read as much; site .03–.09 (chance .024) | 83 |
| 103 | does seed 4 repair if trained much longer (200,000 → 400,000 steps at the recipe's rate)? | plateau, does not repair: last .20 / .22 → .22 / .22 (+.0013 / +.0004 per 10,000), fails at 250k–400k; the creep stopped (expectation, still creeping, wrong) | 86 |
| 102 | on independent factors (`bank_nofield_fixedpos`), do codes and charts fitted on the main bank still hold the factors, and do frozen readouts transfer? | K1 works (8 of 8 holders), K2 works (10 of 10 10-unit codes), K3 works (10 of 10 7-unit charts read non-linearly); K4 fails (median worst drop .22: caused factors lose .1–.2, root factors nothing). Completeness carries over; frozen readouts do not | 81 |
| 99 | too wide: do the causal estimates get worse at 16–32 units, and does charting down to 7–8 bring them back? | V1 fails (24 and 32 units .079 / .074 against 10 units .080 / .073: too wide costs nothing); V2 fails (their 8-unit charts .121 / .109, worse); V3 unresolved (+.029 / +.029). Charts cost more the wider the parent; all 15 codes complete | 79 |
| 97 | the method end to end on fresh seeds 66–75 (10 units; pick; width; charts at 7 and 8 read both ways; causal answers) | F1 works (10 of 10 complete), F2 works (not a test: every code complete), F3 works (7 in 10 of 10), F4 works (10 of 10 charts at \|C\| complete read non-linearly); F5 unresolved (8 of 10 charts at \|C\| + 1 linearly readable), F6 unresolved (78% of triples), F7 unresolved (7 of 10 keep the causal estimates; the rest .021–.026 over) | 78 |
| 96 | charts at exactly |C| read non-linearly; discovery with a non-linear decoder | A1 works (18 of 18 charts at \|C\| complete read non-linearly; 8 of 18 linearly), A2 works (1 of 7 trained failures, the near miss s15), A3 works (0 of 4 6-unit charts); B1 works (with a non-linear decoder the charts match the 8-unit holders on discovery within .004) | 76 |
| 95 | what matched width costs the causal estimates; do 10 → 8 charts keep them? | R1 works (8 of 9 charts keep their parent's estimates); R2 supported (failures: bias .115 against .067, F1 −.09 to −.11); R3 unresolved by .0002 (charts .077: 79–83% of the gap closed; the rest is the 10-unit parents') | 75 |

## 9. Tried and dropped (do not retry without a new reason)

- For burden's precision on the drawn bank (items 1–32): more negatives (`--queue`), a running gauge, a Barlow Twins
  term on the code, group dropout, hard-negative weighting, the patch loss under jitter, wider heads, remainder units,
  critic weights, tail or pooled-vector prediction targets, a sharper 32-component residual for narrow codes.
- Lesion-specific tools (a lesion-blind third view, lesion filters): rejected by the user, who wants generic levers.
- A trained multi-scale (pyramid) code over agnostic parcels: in stage 234 the 64-, 16- and 4-parcels add at most .02 to a box
  read beyond the whole brain (a gain of .03 excluded for the MTL and DGM own parts). The whole brain beside the box
  is what adds.
- More subjects: not available on ADNI.
- Two views as proxies for each other (proximal two-stage least squares, item 37); own parts by variance
  heterogeneity across age or sex (item 38); the theory's bridge (stage 46b, item 38): none removes the gap.
- At 8 units: every lever in finding 3.
- A higher learning rate for a slowly repairing matched-width failure (stage 93, item 77): three times the rate adds
  .02–.03 over 20,000 steps, within the checkpoint scatter; ten times damages the code.
- Codex's worst-direction prediction term against fixed references (image summaries, an untrained network; stage
  101): the references do not hold the weak own parts, and the gap neither marks failing codes nor points at the
  lost direction. It works only against a complete wide code, which is the method itself.
