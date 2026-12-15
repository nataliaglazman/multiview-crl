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
- **Older verdicts and stage claims.** Section 8's rows for other stages below 200 are in `HANDOFF_verdicts.md`;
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
  its files; agree stage numbers before using one (the next free number is 226). Each claim (whose, what, when, the user's words, where it writes)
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
   is gone (stage 73). On the synthetic bank the stored statistics change one hold verdict of 55 (stage 78). The
   method of findings 6–7 has not run on ADNI. ADNI's shared width has no plateau: the FreeSurfer anatomy needs 8–12
   units (stage 105), while TwoNN on the two views' averaged code reads about 8–11 at 16–32 units and still rises,
   to 13.75 at 48 and 14.65 at 64 (about 14 calibrated) (stages 107–109, items 84, 85, 87).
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

Rows for stages 200 on and for the stages sections 1 and 4 cite. The rest (15 Dec 2026) are in
`HANDOFF_verdicts.md`; a correction to one of those changes its row there.

| stage | question | verdict | item |
|---|---|---|---|
| 224 | (amended from a split of the per-box codes, dropped after its noise check) does registering each subject's FLAIR rigidly to its own T1 work: at least 98% of subjects corrected, the residual at the deep grey under 0.1 mm (median), the T1–FLAIR mask Dice up? | rules written 15 Dec 22:35 (desktop session 4de5af39; the user: "Yes, co-register"); self-test passes (a known 2.5–3 mm, 1–2° move corrected back within .026 mm); 6-subject trial: 5 corrected (residual .02–.15 mm), 1 held back by the plausibility rule (8.6°, mask Dice .892); running on the PC since 22:38 (`coreg224.py`, 10 workers; writes `/data/natalia/ADNI_flair_on_t1/`, outside the repo); nothing copied to the cluster | pending |
| 223 | how much of the MTL and DGM own parts can a T1–FLAIR content code hold: do stage 212's 256 boxes read them less from FLAIR than from T1 (R223a: T1 minus FLAIR at least .02, paired interval above zero), and where do the per-box codes sit against the FLAIR read (R223b: above, level or below by .02 with the interval clear of zero, in 2 of 3 seeds)? | rules written 15 Dec 18:00 (desktop session 4de5af39; the user: "Write the rules"); noise check first (`noise223.py`: the .02 rule fires 0–4% with no difference at n = 1,019); built and tested 18:36 (`test_score223.log` passes: the masks, T1 boxes and codes recompute exactly; each check bites, including noise in place of the bank's FLAIR); codes: 160,000 steps (stage 218 no different); dry run passes; submitted 15 Dec 18:37 with the user's OK (`burden-s223`, CPU; `wait_s223.sh`, PID in `run/wait.pid`); read 18:57 | **R223a: the T1 bar overstates** for MTL (T1 .094 / FLAIR .037, +.057 [+.043, +.072]) and DGM (.136 / .062, +.074 [+.051, +.099]); VENT level (+.016). **R223b: above** for MTL (+.064 to +.067, 3 of 3) and DGM (+.031, +.043; s2 +.023 level). By the rules the per-box codes hold at least what both scans show, the DGM shortfall against the T1 components is expected of a T1–FLAIR code, and the FLAIR read is the bar. Described: the two views' codes differ (T1-view over FLAIR-view: MTL +.024 to +.030, DGM +.042 to +.048), the FLAIR-view code is level with the FLAIR read on DGM, so claim "at least the FLAIR read" only; next lever is the partner scan (e.g. a second-visit T1), the user decides **Caveat 15 Dec 22:29: the bank's T1 and FLAIR were registered to MNI separately, never to each other; FLAIR to its own T1 (rigid, mutual information, 150 random subjects) is off by a median 1.4 mm at the deep grey (90th percentile 4.3 mm; controls pass). The FLAIR read mixes contrast with registration, so the reading above is suspended until FLAIR is co-registered and re-read (`causal/stage223/NOTES.md`, `align_check.txt`).** |
| 222 | is the 2 mm 20-unit seed-agreement gap (stage 184: contrastive .724 against the autoencoder's .887) the objective's or the network's: does reconstruction alone on the contrastive network (A) agree like the autoencoder (rule O), and does the recipe's InfoNCE on the autoencoder's encoder (E) agree like it (rule N), against CV (or C) and ae20, margin .03? | rules written 15 Dec about 14:05 (desktop session 21539cb7; the user: "Draft the rules"); built 15 Dec about 19:00 (the user: "Build it"): copy check and export check pass, 13 scorer tests pass, `DRY=1` submit passes; gate L for E amended before any run (L1: training InfoNCE halves, since an untrained E already matches the views); submitted 15 Dec 19:07 with the user's OK ("Yes, submit"): `burden-s222-{a,e}-s{42,1,2}` (V100); `wait_s222.sh` submits the scoring job after them and stage 220's CV, then reads the rules; gate L for A amended about 19:30, before its results (L2, the user: "Yes, amend"): its training reconstruction loss must halve, the held-out loss is described | pending | 
| 220 | does cross-view reconstruction (X: each view's code rebuilds the other view's scan) make the 2 mm 20-unit contrastive seeds agree more (rule S) without lowering the T1–FLAIR match (rule V) or costing anatomy (A, F), against C retrained on V100s (CV); and does stage 206's R hold against CV? | rules written 15 Dec; built (copy check passes: flags off and R unchanged exactly; 11 scorer tests pass); dry run passes; submitted 15 Dec 14:31 with the user's OK (`burden-s220-{x,cv}-s{42,1,2}`, V100 only); `wait_s220.sh` (PID in `wait.pid`) scores (`burden-s220-score`) and reads the rules | pending | – |
| 219 | does stage 206's reconstruction code R keep C's content (rule K: R predicting C against another C seed; G: what the 20-unit autoencoder misses), and is its extra seed agreement in what T1 and FLAIR share or specific to each scan (rule H: cross-seed, cross-view agreement on new subjects)? | rules written 15 Dec (notes overwritten by another session at 13:46 and restored unchanged); built (9 tests pass; simulation: m_H .03, both checks pass); dry run passes; submitted 15 Dec 14:33 with the user's OK (`burden-s219`, CPU), read 14:36 | **K: LOSES PART** (R predicts a C seed .632 against another C seed's .724, D_K −.092 [−.099, −.086]; G +.139 holds: the 20-unit autoencoder misses C content, and R keeps about a third of it, κ .34). **H: SHARED CONTENT DISPLACED** (new subjects: what both scans share and another seed reproduces, R .505 against C .566, Δ_s −.060 [−.075, −.049]; same-view gain only +.027). R's extra agreement is scan-specific content every seed learns alike (a_new − s .18 against C's .09, the autoencoder's .33), in place of part of the shared content. Expectation (K keeps) wrong | – |
| 225 | do the per-box codes' most stable shared directions (one per box, the 32 boxes most stable across seeds) connect to cognition in a tiered PC graph beyond a permutation null, and the same across seeds (R225: (a) box–cognition adjacencies above the null's 95th percentile in 2 of 3 seeds; (b) at least half found in two seeds)? | rules written 15 Dec 22:31 (after stage 221 the user chose "Top shared directions"); built and stand-in tested 22:39 (the user: "go ahead"); submitted 22:40 (the user: "Check and submit"; `burden-s225`) | pending |
| 221 | (amendment A1) what is each box's label-free width (the paper's chart rule on the shared part of its T1–FLAIR codes, widths 1–8), are the blocks at that width the same across seeds, and what do they track (R221: at least half the boxes have a shared part in every seed, and the cross-seed block R² median is at least .70)? (first written: canonical components at .20) | rules written 15 Dec 13:46 (the user: "yes"); first written by mistake into stage 219's folder, moved 15 Dec 13:47; built and stand-in tested 14:03; amendment A1 14:47: per-box label-free width (the paper's chart rule) and features at that width; rebuilt and stand-in tested 17:11 (the width rule finds a toy box's true width 2); the width code copied into stage221/ and the global share parallelised, test passes 17:59; stage 218 read 18:09: the rule takes the 160,000-step codes; submitted 18:11 (the user: "Check and submit"; `burden-s221`, CPU, about 2–4 h; `wait_s221.sh` copies back the aggregates) ; read 22:25 | **R221 passes by its letter** (every box shares a part; blocks agree across seeds, median R² .754), **but 239–241 of 256 boxes per seed are wider than 8** (median 25 shared directions; width-8 bound median .83, need .10): no small per-box width; global share .08; box 214 tracks the left temporal horn (.22) and age (.30) |
| 218 | do the per-box T1–FLAIR codes read the MTL and DGM own parts better after 160,000 steps than after 80,000 (R218: at least .02 with the paired interval clear of zero, in 2 of 3 seeds)? | rules written 15 Dec 13:35 (the user: "let's double the training"); built and tested, submitted 13:41 (`burden-s218-s42`, `-s1`, `-s2`; `wait_s218.sh` submits the scoring job); scored, read 18:09 | **no different** for MTL (+.005 to +.008) and DGM (−.003 to +.010); at 160,000 steps MTL .101–.104 (components .094, intervals cross zero), DGM .085–.105 (.136, below), VENT .19–.22 (.17, above); against 20,000 steps MTL +.02, DGM +.03 |
| 217 | do stage 212's 256 boxes read the MTL and DGM own parts better from their 1 mm T1 voxels than from their 2 mm voxels (R217: at least .02 with the paired interval clear of zero)? | rules written 15 Dec 12:45 (the user: "can we run PCA on a 1mm 256-parcel image to compare the 2mm PCA?"); built and tested, submitted 12:57 (`burden-s217`, CPU; `wait_s217.sh`); read 15 Dec 13:08 (checks pass; alignment r 1.0000) | R217: MTL no different (1 mm .087 against 2 mm .094), DGM no different (.133 against .136); the same boxes win. 2 mm stays the resolution for regional reads |
| 216 | do the per-box T1–FLAIR codes read the MTL and DGM own parts better after 80,000 steps than after 40,000 (R216: at least .02 with the paired interval clear of zero, in 2 of 3 seeds)? | rules written 15 Dec 11:04 (the user: "yeah let's do that"); built and tested, submitted 11:11 (`burden-s216-s42`, `-s1`, `-s2`; `wait_s216.sh` submits the scoring job); read 15 Dec 13:30 (checks pass) | R216: MTL no different (+.005 to +.015), DGM no different (−.004 to +.018) against 40,000 steps. Described: against 20,000 steps, DGM +.018 to +.027 and MTL +.010 to +.016; at 80,000 MTL equals the components (.095–.096 against .094), DGM .076–.097 against .136, VENT .21 against .17 |
| 215 | do stage 213's per-box T1–FLAIR codes read the MTL and DGM own parts better after 40,000 steps than after 20,000 (R215: at least .02 with the paired interval clear of zero, in 2 of 3 seeds)? | rules written 15 Dec 07:10 (the user: "let's continue the ADNI training to see if it improves"); built and tested, submitted 07:22 (`burden-s215-s42`, `-s1`, `-s2`; `wait_s215.sh` submits the scoring job); read 15 Dec 08:55 (checks pass) | R215: MTL no different (+.001 to +.005), DGM no different (+.007 to +.023, one seed over .02); still .055 below the components. Val loss 2.13 to 1.80 without moving the reads: 20,000 steps is enough |
| 214 | on ADNI, does the per-box InfoNCE code read the DGM own part when each box's T1 is paired with a second, separately augmented copy of the same T1 instead of FLAIR (R214a: against the box's T1 components; R214b: DGM at least .02 above stage 213's T1–FLAIR code in 2 of 3 seeds)? | rules written 15 Dec 06:57 (the user: "Ok let's do that"); toy check failed by its letter 07:00 (the T1–FLAIR code kept the T1-only latent at .42–.71, rule at most .3); amendment A1 15 Dec 07:10: the user said "Let's run the t1-t1 run", so it runs; built and tested, submitted 07:22 (`burden-s214-s42`, `-s1`, `-s2`; `wait_s214.sh` submits the scoring job); read 15 Dec 08:55 (checks pass) | R214a: MTL less (.017–.030 against .094), DGM less (.032–.056 against .136); R214b: it does not (DGM .016–.025 below stage 213's T1–FLAIR code). Top-1 1.00: two copies of one scan are matched by details that do not track the measures. The FLAIR pairing is what makes the per-box code keep anatomy; it does not explain the deep-grey shortfall |
| 213 | on ADNI, does a two-view InfoNCE code learned per box (stage 212's 256 boxes; one encoder per view shared by the boxes; each box's T1 against the same person's FLAIR; 32 units per box) read the MTL and DGM own parts better than the box's T1 components (R213: at least .02 more with the paired interval above zero, in 2 of 3 seeds)? | rules written 14 Dec 23:11 (the user: "why don't we just follow the theory and learn the representation per parcel?", then "With infonce"); amendment A1 23:14 (window 26³, before any result); built and stand-in tested 14 Dec 23:30 (loss = the recipe's InfoNCE to 3e-17; toy boxes' latents read at R² .94–.97 vs .17 random; 53 min per seed and 10.2 GB on the PC's GPU); submitted 23:32 on the user's "Check and submit" (`burden-s213-s42`, `-s1`, `-s2`, any GPU); `wait_s213.sh` submits `burden-s213-score` (CPU) when all three are DONE; trained 23:32–01:36, scored 01:40–01:59, read 15 Dec 02:01 (checks pass) | R213: MTL no different (codes .081–.086 against the components' .094; gains −.008 to −.014, intervals cross zero); DGM less (codes .057–.072 against .136, all three seeds worse). The same boxes win (214; 121/028). Described: the codes read VENT's own part more (.21 against .17) and carry a little more scanner (.05 against .03); no memorisation (val top-1 .75). Plain explanation (untested): InfoNCE keeps what both scans show, and deep grey's contrast is weak on FLAIR |
| 212 | on ADNI, do parcels learned from the T1 scans (Ward clustering of voxels by co-variation across training subjects, cut at 64/128/256; no labels, no warps) read the MTL and DGM own parts better than grid boxes of the same number (R212: at least .02 more, paired interval above zero) and as well as the anatomical masks (at least mask − .02: .063 MTL, .117 DGM), with the parcel chosen on training folds only? | rules written 14 Dec 19:51 (the user: "so how do improve the parcel idea?", then "Let's try that"); built and stand-in tested 14 Dec 20:24 (fast readout = kernel_r2 to 2e-15; selection simulation at n = 1,019: plain best of 40 .114 where ten parcels carry .077, chosen on training folds .084); submitted 20:37 as `burden-s212` (CPU) on the user's "Check and submit"; `wait_s212.sh` watches it; ran 20:37–20:52, read 14 Dec 20:58 (checks pass) | R212: MTL no better than boxes, both reach the mask (boxes .094 [.077, .109], learned .082, mask .083); DGM worse than boxes (boxes .136 [.113, .156], learned .075, mask .137). Every fold chose a 256-box parcel for both groups: the box count is the lever; 256 boxes read both own parts at the masks' level, label-free. Stage 200's best-of-64 DGM .132 is .114 chosen fairly |
| 211 | on ADNI, does 3DINO-ViT (pretrained without labels on about 100,000 3D scans), read frozen through the GEO16 grid parcels, read the medial temporal and deep grey own parts better than its random-weight twin and the T1 components (R211: at least .05 above both; .133 MTL, .187 DGM)? | rules written 14 Dec 16:03 (the user: "let's just start with 3dino"); built and stand-in tested 16:26 (the real 3DINO weights on the PC's GPU); amendment A1 16:34 (the user asked "wait are we averaging instead of dense readouts?": each parcel's tokens now read side by side; averages described), rebuilt and tested 16:55; submitted 16:56 as burden-s211 (the user: "yes"), started 16:56 on a V100, done 18:05; read 18:08 | **R211: IT DOES NOT.** Best parcel MTL .086 (twin .073, bar .083), DGM .094 (twin .042, bar .137); needs .133/.187. Pretraining adds about .05 for DGM over random weights and the same parcel's intensities, nothing for MTL; pooled into one vector (class or mean token) 3DINO keeps almost none of either (.01–.03), like our codes. Checks pass (VENT raw .77; cluster model = PC's) | `causal/stage211/NOTES.md` |
| 210 | train the 1 mm contrastive code at 64 units (stage 157's recipe, `--content-units 64`), three seeds on CREATE, so 1 mm and 2 mm can be compared at matched width (stages 207 and 209 were at 20 units) | rules written 14 Dec about 14:40 (multiview-crl-e0); CREATE checked read-only (stage 157's stage folder and bank intact); built 14:38; dry run passes; submitted 14:39 on CREATE (seed 42: jobs 39302594–96, seed 1: 39302597–99, seed 2: 39302600–02; three 48-hour links each); `wait_s210.sh` streams exports to Run:ai's `adni/stage210/exports/`; all three started 20:44–20:59 on arc-hpc-comp202 (A100 80GB), 58,803 MiB each, about 5.7–6.0 s/step (about 32 h per seed) | pending |
| 209 | does any code add to FreeSurfer's table (with acquisition) in predicting the ASHS subfields, when both are fitted together (rule G, per resolution), and does the 1 mm-only content add beyond three 2 mm codes (rule P)? Stage 208's corrected design | rules written 14 Dec about 14:05 (multiview-crl-e0); built 14:08 (7 tests pass, including that no held row's prediction sees its own target); simulation 14:06–14:19 (m_G −.010, m_P .0085; P's null false positives 5%; power 1.00 for P at .02 and G at .05); dry run passes; submitted 14:21 as `burden-s209` (CPU), ran 14:21–14:23; read 14:25 | **G 2 mm: ADDS NOTHING DETECTABLE; G 1 mm: UNRESOLVED; P: CARRIES (barely)**. Base (table, ICV, acquisition) R² .391. G: C2 −.010, C1 −.004, A2 −.007, A1 −.005 (null −.014; power +.07 to +.10): no code adds to FreeSurfer's table on the subfields. P +.010 [+.005, +.016] against m_P .0085 (null 97.5th pct .011; a .02 share gives +.067): the 1 mm-only content carries at most a trace. Δ (C1 − C2) +.006. Small positive gains on ERC and BA36 for every code (a lead, not ruled). Tau: G negative for every code. Details in `causal/stage209/NOTES.md` |
| 208 | do the codes read the hippocampal subfields beyond FreeSurfer's table (ASHS, the user's 14 Dec table), and is stage 207's 1 mm-only content that finer anatomy? Tau PET described | rules written 14 Dec about 13:00 (multiview-crl-e0); tables copied to `adni/stage208/tables/` 12:56 (sha256 equal); ASHS QC decoded (0 unusable … 4 very good; ≥ 2 kept); amendment A1 13:07 (1 mm generator matched to stage 207: spread .7, share .12; three signal levels, margins from the nearest); built 13:10 (13 tests pass); simulation 13:07–13:47 (m_F .009–.015, m_P .010–.011; P finds a .02 1 mm-only share in 95–100% of runs, F in 0–20%); the user said "yes"; dry run passes after pointing panel_check at stage90/; submitted 13:50 as `burden-s208` (CPU), ran 13:50–13:52; read 13:54 | **F: NO DIFFERENCE BEYOND NOISE; P: CARRIES (unconfirmed)**. 778 subjects. Every code reads the beyond-FreeSurfer subfield targets below zero (M −.03 to −.04): post hoc, the residualization was cross-fitted on the readout's own folds, which biases every R² down (a synthetic code with nothing beyond the table: −.053); the simulation never entered that regime, so P's margin is not validated. Whole subfields (ICV only): M C2 .115, C1 .119, A2 .129, A1 .129; 1 mm − 2 mm +.004; P (whole) +.032 [+.018, +.044], so the 1 mm-only content carries subfield-volume information, not shown to be finer. Tau whole M .065–.076 (417). A corrected test (table + code against table, cross-fitted together) is needed. Details in `causal/stage208/NOTES.md` |
| 207 | does the 1 mm contrastive code hold content the 2 mm code does not (rule R: A1, what the other 1 mm seeds predict of a 1 mm code beyond the 2 mm codes; A2 the reverse)? Stage 157's 1 mm seeds against stage 131's 2 mm seeds, 20 units, no training | rules written 14 Dec about 11:15 (multiview-crl-e0); built 11:25 (14 tests pass); calibration: spread 0.6 gives the null's W .86, as stage 188's; amendment A1 11:25 (the null's A within ±.002, so g* near zero: A1 − A2 described); simulation 11:23–12:06: g* .0049, null 76/80 same content; power fell with size (.95/.75/.45 at .02/.05/.10) because 1 mm-only content leaks into A2 (.06–.14 of A1); amendment A2 12:07: each side against g* + 0.2 × the other (null 77/80, power 1.00 at all three); the user said "yes" to the dry run and submission; dry run passes (after a fix: the checksum loop had checked only seed 42); submitted 12:09 as `burden-s207` (CPU), ran 12:09–12:11; read 12:13 | **R: 1 MM ADDS** (amendment A2; as first written: they differ). A1 +.091 [+.084, +.097], A2 +.017 [+.015, +.019]; D = A1 − A2 +.074 [+.067, +.081]; every 1 mm target .067–.105. W 1 mm .814, 2 mm .865; X 1 mm from 2 mm .712, 2 mm from 1 mm .806 (2 mm mostly contained in 1 mm). The 1 mm-only part reads anatomy .159 and acquisition .092 (whole code .253/.038): about .015 of the code is table anatomy the 2 mm codes lack, too little to move a table readout; most of the part is unnamed. A2 is above the simulated leak (.005 at this size), so about .01 of 2 mm-only content may be real. Network change (reach in mm) and finer image not separable. Details in `causal/stage207/NOTES.md` |
| 206 | does adding a reconstruction term (R: each view's code rebuilds its clean scan through stage 144's decoder, weight set at step 1) make the 2 mm 20-unit contrastive seeds agree more without costing anatomy (rules S, A, F; B reported)? | rules written 14 Dec; built (runs from stage 205's files); copy check and dry run pass; submitted 14 Dec 12:27 with the user's OK (`burden-s206-r-s{42,1,2}`, A100; resubmitted 17:50 with any GPU, see 205); `wait_s205.sh` scores with stage 205; scored with 205, read 13:30 | **A REMEDY:** agree more (D +.051 [+.046, +.056]; a .775 against .724), A level (−.001), F level (+.006), memorises less (Δ_B +.286). Its seed-specific part is small (own-part match .21 on training subjects against C's .57–.72), but still mostly memorised (share .82–.86); the 64-unit autoencoders predict it more (.81 against .74); its T1–FLAIR match is lower (new subjects .70–.72 against .81–.82). Trained on V100, C on A100. **Qualified by stage 219:** R's extra agreement is scan-specific and displaces part of the content T1 and FLAIR share (K loses part, H shared content displaced); the reading "a remedy" stands under 206's rules but is not a fix for the shared content | – |
| 205 | do a smaller backbone (N: channels halved), weight decay 0.1 (W) or head dropout 0.2 (D) make the 2 mm 20-unit contrastive code memorise less (rule B) and its seeds agree more (S) without costing anatomy (A, F)? | rules written 14 Dec; built (12 scorer tests pass); copy check passes (`check_copy.txt`), dry run passes; submitted 14 Dec 12:27 with the user's OK (`burden-s205-{n,w,d}-s{42,1,2}`, A100); four preempted at 14:29, so the ten not running were resubmitted 17:50 on the user's OK with any GPU (A100 or V100) and a job script that restarts a preempted run from step 0 (`resubmit_s205.sh`); `wait_s205.sh` (PID in `wait.pid`) scores (`burden-s205-score`) and reads the rules; scored 15 Dec 13:21, read 13:30 | N: agree less (D −.098), memorises more (Δ_B −.086), whole table unresolved (−.023). W: agree more at the margin (D +.030 [+.025, +.035]), memorisation no difference, A level, F unresolved (−.011). D: **costs anatomy** (F −.040), memorises less (Δ_B +.200), agreement no difference. All arms trained on V100, C on A100 | – |
| 204 | do the 2 mm uniform-batch seeds agree more earlier in training (rule E: best step against 20,000) or at each seed's held-out-loss minimum (rule L), from stage 193's checkpoint exports? | rules written 14 Dec; built (5 tests pass; dry run passes); submitted 14 Dec 10:29 with the user's OK (`burden-s204`); read 10:40 | **E: AGREEMENT FALLS LATE** (peak a .786 at 10,000 against .721 at 20,000, Δ_E +.064 [+.059, +.071]); **L: NO HELP** (held-out loss lowest at 18,000–20,000; Δ_L −.005). An earlier code agrees more, but no label-free signal finds it; anatomy (stage 193) .162 at 10,000 against .181 at 20,000 | – |
| 203 | on ADNI, do stage 197's stretch maps read the medial temporal and deep grey own parts better through several grids read together (P: GEO8+GEO16+GEO64; S: three 64-box grids from k-means seeds 156, 157, 158) than through GEO64 alone at the same width (R203: P or S at least .05 above W704 or W1536)? | rules written 14 Dec 09:05 (the user: "Yes sure"); built and stand-in tested 10:21; submitted 14 Dec 10:24 as burden-s203 (the user: "yes"); **withdrawn 14 Dec 10:39, no verdict**: the user dropped stretch maps and warping ("i dont want to use either"); job deleted with the user's OK after its checks passed, before the sets were read | |
| 202 | does a cycling temperature (Y: the global InfoNCE's τ on a cosine between 1.0 and 0.1, period 4,000 steps, Kukleva et al. 2023) make the 2 mm 20-unit contrastive code's seeds agree more (rule S: D in stage 184's a, margin .03) without costing anatomy, whole table (rule A) or the measures' own parts (rule F, new; stage 187's margins)? Stage 131's recipe retrained (seeds 42, 1, 2) with a copy of stage 201's warm.py, against stage 131's codes; stage 196's T described | rules written 14 Dec about 08:37 (knowing stages 196 and 201 and the literature in the log); built 09:20 (21 tests pass; check_copy passes: flag off and a flat cycle leave the original's model exactly); dry run passes; after the user's "yes", three A100 jobs submitted 09:22 (`burden-s202-s{42,1,2}`); `wait_s202.sh` (PID in `causal/stage202/wait.pid`) submits `burden-s202-score` and reads the rules; seed 42 lost to a preemption at 11:05 (its retry refused the partial run folder) and its job deleted 16:57 on the user's "delete it", so scoring runs on seeds 1 and 2 (gate T: at least two); seed 1 done 17:05; seed 2 preempted about 17:38 at step 16,600 (no resume), its partial folder renamed `.preempted` 23:40 on the user's "Let's do 1", so its pending retry trains from step 0 | **Y COSTS ANATOMY, NO GAIN IN AGREEMENT** (two seeds; read 15 Dec 14:51): D −.052 [−.069, −.041], Δ_A −.033, Δ_F −.053; P higher (.936 against .810), but two directions do not carry across seeds |
| 201 | do i-Mix (X: each step one view mixed between two subjects, λ ~ Beta(1, 1), soft targets on both partners) or a linear code head (L: TailCode's two-layer head made one linear map) make the 2 mm 20-unit contrastive code memorise less (rule B: Δ in stage 188's own-part drop, margin .08), its seeds agree more (rule S: D in stage 184's a, margin .03), without costing anatomy (rule A: Δ in stage 187's M, margins .03/.01/.03)? Stage 131's recipe retrained per arm (seeds 42, 1, 2) with a copy of the cluster's warm.py, against stage 131's codes; stage 196's rules and scoring | rules written 13 Dec about 20:33 (knowing stage 196's results and the literature in the log, 19:49); built 21:21 (21 tests pass; check_copy passes: with both flags off the copy leaves the original's model exactly on a stand-in bank); dry run passes; after the user's `runai login`, six A100 jobs submitted 21:38 (`burden-s201-{imix,linhead}-s{42,1,2}`), done 14 Dec 02:46–05:22; scored 05:22–05:33 (`burden-s201-score`); read 05:40 | GATES G, A, T PASS (C's replicas exact). X, i-Mix: LESS MEMORISATION, NO GAIN IN AGREEMENT. B less memorisation (Δ_B +.404, five times the margin; own-part drops .05–.09 against C's .45–.49); S agree less (D −.039 [−.048, −.032]); A level (Δ_A −.005 [−.012, +.001]). L, linear head: described as it comes. B more memorisation (Δ_B −.254); S agree less (D −.072 [−.077, −.067]); A level (Δ_A +.005 [−.000, +.011]). Described: X's own parts hardly agree across the views even on training subjects (.06–.17, C .57–.72), so its seed-specific part is noise, neither memorised identity nor shared content. Weighted by variance, X's seeds share as much as C's (P .83 against .81); the loss is in the weaker directions. Neither arm loses the measures' own parts (X +.006, L +.020 [+.013, +.027]). L tells new subjects apart best (top-1 .97–.98). Expectations: X half right, L wrong. Neither remedy makes the seeds agree. Taken with stage 196, memorisation and seed agreement move separately |
| 200 | on ADNI, do stage 197's stretch maps read the medial temporal and deep grey own parts through agnostic grid parcels (k-means on coordinates; GEO8, GEO16, and a new GEO64 of about 4,500 voxels each) instead of anatomical crops (R200: GEO64's best parcel at least .05 above the anatomical T1 intensity reads, .08 and .14)? | rules written 13 Dec 20:27 (the user: "Sure"); built and stand-in tested 21:07; submitted 13 Dec 21:39 as burden-s200; read 14 Dec 00:02: **partly (DG-DGM)**. GEO64's best parcel reads DGM's own part at .35 from the stretch maps (T1 intensity .14, gain +.22) and MTL's at .11 (gain +.03). Selection null about zero. Finer grids keep more of the anatomical stretch read (DGM 56/75/90%, MTL 58/59/67% for GEO8/16/64). Next, the user decides: a learned-warp model with grid parcels (rules first) | |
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
- More subjects: not available on ADNI.
- Two views as proxies for each other (proximal two-stage least squares, item 37); own parts by variance
  heterogeneity across age or sex (item 38); the theory's bridge (stage 46b, item 38): none removes the gap.
- At 8 units: every lever in finding 3.
- A higher learning rate for a slowly repairing matched-width failure (stage 93, item 77): three times the rate adds
  .02–.03 over 20,000 steps, within the checkpoint scatter; ten times damages the code.
- Codex's worst-direction prediction term against fixed references (image summaries, an untrained network; stage
  101): the references do not hold the weak own parts, and the gap neither marks failing codes nor points at the
  lost direction. It works only against a complete wide code, which is the method itself.
