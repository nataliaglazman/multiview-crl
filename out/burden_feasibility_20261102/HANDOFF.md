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
- **Older verdicts and stage claims.** Section 8's rows for other stages below 230 (but 221) are in `HANDOFF_verdicts.md`;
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
  its files; agree stage numbers before using one (the next free number is 275). Each claim (whose, what, when, the user's words, where it writes)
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
| `causal/stage257/core257.py` `read` | reader W, the standard for box reads since 18 Dec (stage 257): stage 254's `read_chain`, gamma to .3; save settings, flag grid ends; never beside old reads |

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
   frozen backbone (65: 0 of 3). Nor do ten times the training subjects, with memorising gone: 4 of 10 complete at
   the same 20,000 steps (stage 250) and 7 of 10 at 200,000, where each subject is seen as often as before (stage
   259), against 6 of 10; three codes never gain burden's own part.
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
   subjects (never trained on), 3 pairs are near-twins: different IDs, scans correlating .84–.96 (stage 262 check B,
   post hoc). A near-twin's nearest neighbour is far closer than its second, so these few pairs dominate TwoNN's sum
   and pull it down. Without one of each, ADNI's held-out shared width at 2 mm reads about 25: raw TwoNN 22.8–24.2 at
   128–1,024 units, and 24.7 read on stage 244's synthetic curves with no view noise, in a band of 20–31 set by how
   curved the code's map is assumed to be (stage 262 check R). The calibration at measured view noise does not fit
   ADNI's codes. Their held-out T1–FLAIR disagreement is not even noise: a single view reads +1.8 above the views'
   mean, against +6.6 for even noise, and the disagreement uses fewer directions and is not tied to neighbours in the
   code (stage 244; read with the near-twins in, and simulated only up to 16 latents). That calibration
   over-corrects, so held-out readings fall below its 7-latent curve (stage 242). Post hoc, where the disagreement is
   noise in few directions, the no-noise reading sits about 6 above the true width, so the held-out width may be
   nearer 18 (15–25 across the curves' conditions; stage 262 check R). Pooled readings add the 1,016 training
   subjects, whose memorised codes read wider (raw TwoNN 29–32 against 22.8–24.2 held out; stages 242 and 262; no
   training subject has a near-twin), and 19–21 on the no-noise curves with all 5 near-twin pairs in (2 join a
   training and a held-out person; not redone). Stage 150's pooled 15–16 at 2 mm (calibrated at measured view noise,
   flat from 32 to 1,024 units) and about 14 at 3 mm from 256 units (stages 114, 150) rest on all three effects; 3 mm
   is not read held out.
   **Corrected 19 Dec** (the user: "Reword them", after stage 262's checks B and R): this said the held-out width is
   at most about 15 at 2 mm (raw TwoNN 14.8–15.4; 14.0–16.8, median 15.4, on the no-noise curves) and may be nearer
   10, all read with the 3 near-twin pairs in.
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

Rows for stages 221, 242, 244 and 255 on and for the stages sections 1 and 4 cite. The rest (moved 15–20 Dec 2026) are in
`HANDOFF_verdicts.md`; a correction to one of those changes its row there.

| stage | question | verdict | item |
|---|---|---|---|
| 274 | does a smaller readout stop scan-only E512 memorising? Stage 267 R's job (the scan alone) with the 13,824 → 512 linear map (7.08 M weights, 94% of all) replaced: G averages 2 × 2 × 2 cells to 3³, then one linear map (885,248); S runs one small network (64 → 512 → 512) at every 6³ cell, then the average over cells (295,936). Seeds 42, 1, 2, V100, 20,000 steps; read against R with stage 267's rules (memorisation, seed agreement, held-out anatomy) | claimed 20 Dec 00:33, rules about 00:45 (desktop session 2861382a; the user: "shrink the 13,824 → 512 map … can you test this"); built 10:25: copy check, check96, 17 tests and a dry run pass; awaiting the user's OK to submit six V100 jobs | Expected: G no help or reduces it, not enough; S reduces it, not enough, maybe at an anatomy cost. No results yet. | – |
| 273 | does C's higher-resolution feature extractor improve the spatial encoder on the scan alone? H: stage 267 R's job (E512 on the scan alone) with E's four convolutions replaced by C's backbone (64 channels on 24³), each 4 × 4 × 4 block averaged to 6³, then E512's flatten and one linear map to 512 units; seeds 42, 1, 2, V100, 20,000 steps; read against R with stage 267's rules (memorisation, top-20 a, held-out M) | claimed 19 Dec 22:26, rules 22:40 (a desktop session forked from 2861382a; the user: "can you also test this", on a pasted hybrid design: raw scan → C's extractor → local averaging to 6³ → flatten → 512 → contrastive); built 23:02 (17 tests; copy check and dry run pass); submitted 23:53 (the user: "Submit it"), refused by Run:ai's admission webhook (nothing ran), resubmitted 23:59 (`burden-s273-h-s{42,1,2}`, V100; `wait_s273.sh`, PID in `causal/stage273/wait.pid`, submits the scoring); ran 23:59 to 07:28 (one pod each, no restarts; 1.1–1.3 s a step against R's 0.8), scored 07:29–07:47; read 07:48. Expected: anatomy level or unresolved (Δ_A −.01 to +.03), so "no better" or "unresolved"; memorisation no difference | **Not decided at three seeds: C's extractor reads a little more anatomy than E's encoder on the scan alone, less than the rules' margin, at no cost.** Gates pass (R_R exact). H memorised: drops .278 / .257 / .284 (median .278 against R's .305; Δ_B +.027, no difference). Held-out M .288 whole / .251 own against R's .276 / .231: Δ_A +.012 [+.001, +.023] and +.020 [+.004, +.039], both unresolved (above 0, under .03). a .962 against .966, no different. Described: every H seed reads more than every R seed on both tables; against E512 +.061 / +.064, of which the input gives +.049 / +.043 (stage 267's R); held-out InfoNCE .030–.033 against R's .055–.057; at step 10,000 H already reads as at 20,000 (.286 / .248) but memorises earlier (drop .249 against R's .123). Expectation held |
| 272 | does scan-only E512 with early stopping stop memorising? Stage 267's R runs (the scan alone), their checkpoints every 2,000 steps exported; stage 267's stopping rule (the lowest held-out InfoNCE on the 275 validation people); R_stop read against E512 (the two levers together) and against its own step 20,000 (early stopping added to scan only); stage 267's rules and words; no training | claimed 19 Dec 22:13, rules about 22:20 (desktop session 2861382a; the user: "Set it up", on the offer to test scan-only input with early stopping from the saved checkpoints); R's logged validation curve, known before the rules, is flat from about 4,000 steps, so the rule picks 8,000 steps (seed 2) and 8,000–16,000 (seeds 42 and 1), not 2,000–6,000 as for E512; built 22:34 (29 tests; dry run passes); submitted 22:38 (the user: "Submit it"; `burden-s272`, one CPU job, exports about 85 s each; `wait_s272.sh`, PID in `causal/stage272/wait.pid`, copies back and reads the rules); scored by 23:55, read 23:57. Expected: R_stop's drop .10–.20, memorised; against E512 reduces it, not enough, with anatomy and agreement gains | **Scan only with early stopping still memorises: reduces it, not enough, at no cost.** Gates pass (R_R: the re-exports give stage 267's R exactly). Stops 8,000 / 16,000 / 8,000; drops .180 / .235 / .113 (median .180 against E512's .467 and R20's .305); against E512 gains anatomy (held-out M .281 / .232, +.053 / +.045) and agreement (a .969); against R20 anatomy level, a no different. Described: no checkpoint has every seed under d*; at 2,000 steps the drop is .047 (partly; seed 42 alone under d*, .024), with held-out M .262 / .203; M peaks at 8,000 steps |
| 271 | do small heads trained between two parcels' frozen inputs recover what both hold (Yao et al.'s intersection; Codex's pairwise experiment)? Stage 171's 16 untied parcel codes (8 units, seeds 166–170); per pair, heads at \|S\| + 1 units (InfoNCE plus 10 × alignment) and linear CCA at \|S\|; truth from each block's own reads; kept at .70 of the inputs' weakest read, left out below .10; a gate on oracle inputs; no encoder training | claimed 19 Dec 14:53, rules 16:05 (desktop session a2ff1eda; the user: "can you implement this from codex"); run on the PC, read 23:57. Expected: the heads pass the gate, R271 unresolved, R271m survives | **Gate: the heads pass (111 of 120 oracle pairs), CCA fails (92; it leaks a one-parcel factor at .10–.16 on curved inputs). R271: the heads do not recover the codes' intersections** (a_all .55–.65; a_U at most .50 in 4 of 5 seeds, seed 170 exactly on the line). They lose sulcal's weak own part and keep about .1 of g09's own ventricle and burden, alike in every head and encoder seed (agreement .997 / .96). **R271p: nor the scan components'** (7 of 120). R271n holds at 1,121 subjects; R271m does not survive remixing (Δ −.17 to −.42). Known before the rules: stage 171's blocks carry whole-brain content through the residual channel, so most pairs share the same five factors |
| 270 | Four anatomy readouts on fixed E512 codes at 10k and 20k | 19 Dec, checks pass | Joint highest (+.0046–.0057), below .010. Against wider tuning all intervals span zero. |
| 269 | E512 anatomy from raw, direction or magnitude at 10k and 20k | 19 Dec, checks pass | Raw leads direction by .0079–.0154 R². Magnitude alone never reliably above zero. |
| 268 | Do three E512 seeds together improve anatomy prediction over one at 10k and 20k? | 19 Dec 09:01, burden-s268, checks pass | **Gain in all four comparisons.** At 10k, whole R² .2363 → .2492, residual .1893 → .2025. At 20k, .2276 → .2417 and .1874 → .2013. All paired 95% intervals above zero. Reducing the joined features to 512 principal components loses the gain. Memorisation untested. |
| 267 | what drives E512's memorisation (stage 188's own-part drop .44–.49, d* .027)? Four arms, each E512's job with one change: V, VICReg (Bardes et al. 2022; 25 / 25 / 1, on the raw code, E512's code batches) in place of the InfoNCE; K, early stopping (a checkpoint every 1,000 steps; the lowest held-out InfoNCE on the 275 validation people picks the step; read against its own step 20,000); W, one encoder for both views; R, the scan alone (E512's start with the residual channel cut). Seeds 42, 1, 2, V100, 20,000 steps; stage 266's rules and words, per lever | claimed 19 Dec 08:51, rules about 09:10 (desktop session 2861382a; the user: "can you create tests for all of these to see their effects of memorisation", on a list of four levers); built 09:24 (copy check: K's flags give stage 228's weights exactly, effective rank within 1e-5; W tied; R's start is E512's cut; 31 tests; dry run passes); submitted 09:36–09:38 (the user: "Submit it", then "Logged in" after Run:ai's login had lapsed; `burden-s267-{v,k,w,r}-s{42,1,2}`, V100; `wait_s267.sh`, PID in `causal/stage267/wait.pid`, submits the scoring); ran 09:37 to 20:40 (one pod each, no restarts; the first watcher had marked 11 jobs failed on a false Run:ai "Failed" and was replaced at 13:05), scored 20:42–22:06; read 22:07. Expected: no lever sufficient; K reduces it most (stops at 2,000–6,000), V and W no help | **No lever stops it alone: early stopping and removing the residual each reduce it, not enough; VICReg and a shared encoder are no help.** Gates pass (R exact). V: drops .432 / .387 / .436 (Δ_B +.035) at large costs (held-out M −.114 whole, −.109 own; a .667 against .917): pushing people apart is not what drives it. K: stops at 5,000 / 2,000 / 5,000; drop .206 against its own step 20,000's .384 (Δ_B +.179; partly), M level, a more (.951 against .900); no checkpoint, even step 1,000 (.065–.102), is under d* in every seed. W: .426, M level, a no different. R (scan only): .274 / .310 / .305 (Δ_B +.162), gains anatomy (held-out M +.049 / +.043, to .276 / .231, above stage 251's ae512 .240 / .185, not paired) and agrees more (a .966). Described: K20, E512 rerun, drops .384 against .467, a gap the size of rule B's margin; K's M peaks at 3,000–6,000 steps |
| 266 | is stronger image augmentation enough to stop E512 (stage 251's 512-unit InfoNCE on the autoencoder's encoder) memorising its training people (stage 188's own-part drop .44–.49, d* .027)? E512 retrained with each view's own draw of larger rigid moves plus intensity changes (gamma, smooth brightness field, noise; the residual recomputed from the augmented scan; no scaling or warps), two arms: moderate (5 voxels, 8°, gamma ±.3, field .10, noise .05) and strong (8 voxels, 15°, gamma ±.5, field .20, blur up to 1 voxel, noise .10); seeds 42, 1, 2, V100, 20,000 steps; against E512. Sufficient (the user's choice): every seed's drop under d* (stage 188's "not memorised"), held-out M not costing (.03, both tables) and top-20 a not less (.03); rule B (Δ_B ≥ .08) reads "reduces it, not enough" | claimed 18 Dec 17:18, rules 17:20 (a session started by 9dc31f2d; the user: "Check whether augmentations of images are sufficient to prevent memorisation", then chose "Moderate + strong" and "Below noise, no cost"); built 17:44 (copy check exact with the flags off; residual recomputed within float16 rounding; 14 + 13 tests; dry run passes); submitted 20:48 (the user: "Submit it"; `burden-s266-{m,s}-s{42,1,2}`, V100; `wait_s266.sh`, PID in `causal/stage266/wait.pid`, submits the scoring); ran 20:49 to 19 Dec 07:28, scored 07:33–07:48 (dgx1-a, one pod each, no retries); read 08:05. Expected: not sufficient (both arms reduce it, neither below d*; strong may cost anatomy) | **Augmentation is not sufficient: both arms "reduce it, not enough".** Gates pass (R exact). Moderate: drops .267 / .277 / .281 (Δ_B +.19), held-out M level (whole −.010, own −.008), a no different (.938 vs .917). Strong: drops .129 / .169 / .129 (Δ_B +.34; still 4.8–6.3 × d*), M unresolved (whole −.015 [−.031, +.003], own −.020 [−.040, −.002]), a no different (.934). Described: augmentation shrinks each seed's own part (training agreement .55 → .34 → .18) rather than making it general (memorised share .72–.88 throughout); codes narrow (participation ratio 77 → 46 → 27); shared-part drop .26 → .14 → .13 (ae512 ~0); new-people agreement rises (.58 → .67 → .71). Strong at step 10,000 still drops .09–.11 and costs M (whole −.025, own −.027, both below zero). Brain stays in the box. Moves and intensity not separated | – |
| 265 | do the recipe's TailCode, its BatchNorm gauge and its cross-view prediction term add anything put back on E512 (stage 251's 512-unit InfoNCE on the autoencoder's encoder)? Arms, each E512's job plus one change: T (TailCode's 448 features of E's 64-channel 6³ map, BatchNorm gauge, beside the flattened map in E's linear map, new columns from zero), Tr (T with the running gauge), P (each view's code predicts the other view's whitened GAP of E's map from a momentum copy, weight 1), TP (both); seeds 42, 1, 2, V100, 20,000 steps; E512 reused. Stage 187's held-out M (old reader rules, stage 260 W's wide reader described; stage 251's words, margin .03 and the seed condition), part S's top-20 a (m .03), stage 188's memorisation; a piece is put back if it adds on both tables and a is not less | rules 18 Dec 17:30 (a session started by 9dc31f2d; the user: "Do ablation studies for tailcode and cross-view prediction features", "2×2 on E512", "Beside E's linear map", "Recipe's term, GAP target", "Old reader rules, wide described", "can you also run ablations for batchnorm?", "TailCode's BN gauge"). Built and checked 18 Dec; amendment A1 before any run (the user: "Scale to E's map"): the tail features scaled to E's untrained map, since at unit size the branch collapsed the code on the stand-in. Submitted 21:17 (the user: "Submit the jobs"), ran to 07:00, read 19 Dec 08:00; every gate passes | **Leave both out.** TailCode: M none (whole +.003, own −.004), a no different; but its branch holds ≈.00002 of the code's variance at step 20,000, so E left it idle: this does not say a used TailCode adds nothing. **The prediction term costs** (whole −.049 [−.064, −.033], own −.064 [−.078, −.044], every seed below E512's; a .659 against .917; still memorised, share .93–.98; held-out InfoNCE 1.3 against .18); TP the same. Gauge: none, so the rules prefer the running gauge (weak: it fed an idle branch). Expected all none (the prediction term's cost: wrong) | – |
| 264 | do stage 221's box codes (stage 218's: 160,000 steps, 32 units, seeds 42, 1, 2) agree across seeds more than the same networks did before training (stage 213's untrained twins)? Stage 221's shared directions rebuilt for both kinds (no charts); seed agreement A = R² of one seed's shared part from the other seeds', read with W on the 431 held-out people at matched target width (each seed's first k directions, k the box's fewest kept among its six codes, predicted from the other seeds' whole shared parts: amendment A2). R264: d(s) = median over boxes of A(trained s) − A(twin s); at least .05 with its interval above zero in 2 or 3 seeds "training raises seed agreement", at most −.05 below zero "lowers", otherwise "changes it by less than .05". No training | claimed 18 Dec 13:31, rules 13:34 (desktop session b73a1a23, a fork of d5a01eb4; the user: "Write the rules", after this session's box identifiability figure, whose middle column had no untrained reference); amendments A1–A3 13:49–13:52 before any result, found by the made-up tests (A2: only the target is cut to k; A3: a wide interval blocks only the small-change reading); built and tested 14:06 (the user: "Build it"), dry run passes; submitted 15:25 as `burden-s264` (the user: "Submit it"), ran 15:25–15:48, every gate passes (G3: all 768 box-seeds rebuild stage 221's; G4: 236 boxes to 2.2e-16); read 15:55; figure redrawn 16:03 (the user: "Redraw it") | **R264: training raises seed agreement (grid-limited).** At matched width the trained codes agree .954, their untrained twins .616: d +.328 [+.323, +.341], +.339 [+.331, +.350], +.342 [+.334, +.352]; every one of the 228 boxes read rises by at least .05 (28 left out: a twin shares nothing). The twins' fits took W's largest gamma in 45%; stage 221's reader, whose gammas reach higher for their 2-direction parts, reads them the same (.615; post hoc). Described: whole parts (the figure's measure) .755 against .580; kept directions 25 against 2; first direction r .91 against .69 (shuffled .09); other-box share .08 against .39. Expected even odds (it raises) and the twins' first r above .8 (wrong) | – |
| 263 | as one block node in stage 237's graph (303 people; age, sex, APOE4; pTau217, Aβ42/40, NfL, GFAP, merged tau PET; composite cognition; stage 232's 100 80% subsamples per seed), does E512's code (its T1 code's top 20 components) link to the disease nodes more often than its untrained twin's? Stage 115b's design and rule B2: Δ_s = Σ over the six disease nodes of f(E512) − f(twin); at least .5 in all three seeds "training adds links" (1.0 until the noise check), below .5 in two "adds none". Linear block test (Fisher z; partial canonical correlations where the image is a side). No training | claimed 18 Dec 12:54, rules 13:00 (desktop session 5783f9ed, started by 6abc8f08; the user: "also can we test the causal discovery on these outputs?", then chose "Block, stage 237's graph", "E512's untrained twin", "Linear block test"); the user kept 20 components; noise check (14:24): no false "adds" in the null (0 of 100), but at 1.0 "adds" in only 7.5% when training triples the R², as the image links almost only through cognition; the user lowered the line to .5 (15:26; 75%, still 0% false); built; stand-in tests and dry run pass (15:52); `burden-s263` ran 15:54–16:02 (dgx1-a); gates pass | **unresolved** (Δ +.56 / +.50 / +.12; seed 1 on the line): cognition is the only node linked, E512's block in .94–1.00 of subsamples, its twin's in .47 / .47 / .94; no biomarker links to either, though E512's block reads more of each (cognition separates them) | – |
| 262 | does E512's held-out TwoNN width keep rising as new people are added (ADNI's 396 held-out plus stage 246's 1,565 AMIGO people, none seen in training; n 250 → 1,961), so that ADNI's "at most about 15" was the number of people? Gate C: a positive control of known widths (10–45, two generator families, F-type noise sized to E512's) must order the widths and separate 15 from 30 on the rise, else unmeasured. Rule K: cohorts adding width. No training | rules 18 Dec 12:34 (desktop session 6abc8f08; the user: "can we run twonn on the whole amigo test set?", then "Write the rules"); submitted 16:42 (`burden-s262`, CPU; the user: "Submit both"), read 17:01 | **Unmeasured at this number of people.** Gates G/X/T pass; K: cohorts do not add (+1.71). Gate C fails in both families: worlds of any width rise +1.3 to +2.6 from 500 to 1,961, so the rise cannot tell 15 from 30. Described: E512's T falls (27.7 at 250 → 5.5 at 1,961); SABRE 2.9, POPPY 1.5. **Check D (post hoc, 17:12): near-duplicates explain the fall.** 19 pairs (5 byte-identical scans; SABRE 14, ADNI 3, POPPY 2) carry 84% of TwoNN's sum; without them the curve rises like the worlds' (28.6 → 32.5, G +2.1), so 'unmeasured' stands. Drop one row per pair in any later use of the extra bank. **Check O (17:21): no overlap** of AMIGO's 98 ADNI rows with the bank (by ID or code); the 3 ADNI pairs lie inside ADNI's own held-out set, where stage 244 read its width. **Check B (17:35): they moved it**: without 3 of the 396, held-out TwoNN at 128–1,024 units is 22.8–24.2, not 14.8–15.4; 2 train–held-out near-twin pairs (a small leak). **Check R (17:50): W_0 without them 24.7** (was 15.4; 20–31 across curvature conditions); post hoc, few-direction worlds that read like ADNI have D ≈ 18 (was ~10). Finding 9 and A1 reworded 19 Dec 13:07 (the user: "Reword them") | – |
| 261 | measured the way Yao et al. define content (what T1 and FLAIR share: all of it, nothing else), do stage 218's per-box codes (160,000 steps, 32 units, seeds 42, 1, 2) capture it better than CCA at the same width, and are they complete and clean? Fitted on the bank's 1,121 training people, read on its 431 held-out people, no FreeSurfer in any rule. R1: code − CCA on the share of the other scan's box each predicts; R2: does the rest of the box add to the code; R3: code − CCA on the share of each the other scan predicts. Margins from a noise check with curved re-encodings (stage 249's flows), at least .02 | claimed 18 Dec 12:16, rules 12:18 (desktop session 42dec8a5, a fork of 28783079; the user, after asking whether the box's PCA components are the right comparison under the theory: "Write the rules"); built 13:15 (the user: "Build it"), tests pass; noise check on the PC 13:10 to 19:05; two made-up-data checks on the PC 18 Dec 21:51 to 19 Dec 00:43 (the user, via session d5a01eb4: "Send them"); amended (A1) 13:23; submitted 14:26 (the user: "Submit it"), burden-s261 on 32 CPU cores, wait_s261.sh scores and reads the rules | **Stopped at the noise check; nothing read on ADNI.** Margins R1 .083, R2 .078, R3 .167, all above the .05 ceiling. At 1,121 people a curved form of the same content always reads lower P (by up to .095) and Q (up to .29) and higher G (up to .08), about as much as missing a quarter of it, so curvature alone can give the three expected outcomes. Two checks on made-up data: W's grid is not the cause (a wider grid moves no margin); with 2,686 fitting people the margins fall only to R1 .065, R2 .059, R3 .189. Amendment A1 (19 Dec 13:23, the user: "amend it"), before any ADNI read: each rule reads only what curvature cannot give ("the training adds", "complete", "cleaner than CCA"; m .025), otherwise "not decidable". Expected: R1, R2 not decidable; R3 cleaner | – |
| 260 | after 251's "the network", no training. L: where c512's network drops it (its map averaged to 6³, 448 pooled values, 100 hidden units, code, each at 100 components, against E512's map and code; the cap if Δ_rank is none). W: 251's words with a wider kernel grid, settings saved. S: E512's seed agreement (stage 184's top-20 a, m .03) and memorisation (stage 188's, d* .027) against c512; the fix goes ahead unless E512 agrees less or memorises more. X: the same top-20 a at 20 and 512 units in E's and C's networks (W_E, W_C) and the gap's change (I) | rules 18 Dec 11:55 (desktop session 6abc8f08; the user: "Write the rules", "also run the seed comparison"); part S submitted 12:05 (`burden-s260-s`, CPU), read 12:22; X (the user: "can we also run the comparative test between the two seed comaprisons?") rules 12:39, run 15:33, read 15:49; `-l` (V100, L and W) submitted 16:41 (the user: "Submit both"), `-l-score` ran 16:55–17:48, read 17:53 | **S: the fix goes ahead.** Agrees more: a E512 .917 against c512 .605 (D +.312 [+.309, +.320]). Both memorised (own-part drops: E512 .44–.49, c512 .42–.45); ae512 and P512 are not, so memorisation follows the InfoNCE. **X: wider agrees less in every network:** E 20 → 512 units .744 → .663 (−.081 [−.090, −.076]; I expected more), C .720 → .392 (−.328); I +.247, so the network's lead is mostly a wide-code effect. **L: the pooling.** Δ_pool carries (whole +.053, own +.057, seeds separated); Δ_rank carries, so not the cap; hidden layer none/part; maps part and negative (at 100 components C's map reads more than E's; the cut keeps 75% of C's map, 56% of E's). Fix: a readout that keeps the map's layout; E's encoder is one (S: goes ahead). **W: change, one word:** 251's whole-table loss none → part (+.010) under the wider grid; the network still carries. Its kernel still picks the top gamma in every fit | – |
| 259 | does the matched width become reliable when stage 250's ten 8-unit codes train on to 200,000 steps on the 20,000 synthetic subjects, so that each subject is seen as often as in stage 76 B (320 times)? Nine blocks of 20,000 steps per seed, seeds 6–15, A100s. Rule R259, codes complete at 200,000 steps read non-linearly: 9 or 10 rewords C4, 8 unresolved, 7 or fewer C4 stands with both controls | rules 18 Dec 09:08 (session 097eb1a4; the user: "Write the rules"); built and tested 09:38 (trainer copy with `--carry-state`, 17 unit tests); submitted on Run:ai 09:44 (the user: "Submit it"), stopped there nine times in 15 h; moved to CREATE 19 Dec 01:06 (the user: "can you run the synthetic dataset on the create cluster instead"; one A100, job 39386072); 90 blocks done 20 Dec 09:04; read 09:34 (gates pass; the reference re-reads 6 and 5); the Run:ai jobs `burden-s259-a`, `-b` are suspended: do not resume | **R259: C4 stands, with both controls. 7 of 10 complete at 200,000 steps on 20,000 subjects (linear 0 of 10), against 4 of 10 at 20,000 steps and 6 of 10 (5) on 2,000.** Complete at the ten block ends: 4, 6, 6, 6, 6, 7, 7, 7, 7, 7; none lost. s9, s11, s12 lack burden's own part and never moved. The codes pass their best: every factor's linear reading falls from 60,000 steps (lesion volume .79 → .57, brain .94 → .68), and from 140,000 other own parts wear down non-linearly too (the seven's lowest value .71–.77 → .54–.77). No memorising (+.003). Limits: 7 of 10 leaves a rate of .9 possible (7.0%); blocks on two clusters. Nothing more is trained (notes, `final.png`) | – |
| 258 | where did stage 248's swapped-in neighbours sit? Per subject, the recomputed-code ranks (and distances against its 31st) of its stored-gauge neighbours that are not among its 31 recomputed-gauge neighbours, on stage 248's checkpoints (CV's nine rebuild checkpoints ruled; stage 131's finals and synthetic C described), against the gauge's own noise and training's drift. No training | claimed 17 Dec 22:24 (desktop session 25b1445a, after checking two claims of a Codex review; the user: "Correct and measure"); rules written 22:30 (R258 "near": S, the swapped-in subjects' median rank, ≤ 62 at all nine rebuild checkpoints; "far": ≥ 112 at 5 of 9 in 2 seeds); built, stand-in test 36 of 36, dry run passes (22:38). C (synthetic, described): S 49–68 against gauge noise's 32–33, at 1.08–1.13 times the 31st's distance. submitted 22:42 on the user's "Submit it" (`burden-s258`, CPU); read 23:39 (G0 passes: stage 248's figures exact) | **R258 near: the swapped-in subjects sat at median rank 41–48 (at or under 62 at all 27 checkpoints; nine in ten within 64–94), 1.035–1.051 times the 31st's distance; gauge noise swaps at 33, training's drift at 40–55.** Stage 248's "just beyond" returns as measured. B alike (42–48); synthetic C 49–68 among 2,000 subjects | – |
| 257 | do the verdicts that compare different kinds or widths of features, all read with the old readout, stand with the repaired one (stage 254's, with a wider gamma grid)? Per-box T1–FLAIR codes against T1 and FLAIR components (218, 223/227), the whole brain beside a box (241), 1 mm-only detail beside 2 mm (247), public pretrained networks against T1 components (252), each by its own rule and margin. No training | claimed 17 Dec 21:27 (session 28783079; the user: "Write the rules", "Build it", "Submit them", "Fix and rerun", "Submit early", "Run the diagnostic", "Make A5 and rerun"); rules 22:25; built 18 Dec 00:24; three jobs 07:14–09:46, read 09:47; amendment A4 10:59; V5 rerun (`burden-s257-c`) 11:58–12:48, read 12:50; V6 (`-d`) stopped on G2 again (3.7e-04, unmoved by A4); diagnostic 12:25: a rounding tie (one measure, one person; reads move ≤ 1.4e-06); amendment A5 made 12:33 ("Make A5 and rerun"), tested 13:45; `burden-s257-e` (V6) 13:46–14:59, read 15:03 | **V1–V4: all eight stand** (codes − T1: MTL "no different", narrowly, −.018, −.016, −.008; DGM "less"; codes above FLAIR; T1 over FLAIR; whole brain: MTL closed, DGM adds +.055); no set at the grid's end. **V5: all four stand** (1 mm-only beside 2 mm: −.003 to −.002 under W; O's width cost is gone); no 1 mm box model, 2 mm stays. **V6: five stand, MAE on DGM changes clearly, "not better" → "better"** (+.076 [+.056, +.097] over T1 components; O +.041); SimCLR's DGM pass is firm (+.110). **17 of 18 stand; none grid-limited, so W is the standard box readout (adopted 18 Dec 20:50, "Adopt it").** G2 passed V6 under A5 (one tie up to rounding) | – |
| 256 | does a two-view (T1–FLAIR) code trained on SimCLR's frozen features keep the regional anatomy they hold (stage 252)? Small heads per box on its 4 mm channel averages, 32 units, stage 213's InfoNCE, seeds 42, 1, 2, each head read only on people it never saw; R256: MTL or DGM is kept if two of three seeds read ≥ .03 above stage 218's codes and the T1 components, intervals above zero | rules 17 Dec 18:42 (session 1ffe2e43; the user: "Write the rules", "once you have built and prepared the run, submit it", then "Build and submit" for each later job); `burden-s256` (one V100) ran 22:15–23:29, read 23:41; then on CPU, each with rules before its reads: re-read with stage 257's reader W (rules 23:40) `burden-s256-w` ran 18 Dec 08:05–09:54, read 10:06; width control (R256b, rules 11:00) `burden-s256-c` ran 12:23–13:12, read 13:18; export for everyone in the bank (R256x, rules 13:37) `burden-s256-x` ran 14:14–15:11, read 15:21; all gates pass in each | **R256 stands under the repaired reader W (O gives the same words): MTL kept, 3 of 3 seeds (.220–.225; +.079 to +.085 over stage 218's codes, +.068 to +.073 over the T1 components at .152); DGM not kept, 0 of 3 (.184–.189; +.015 to +.021 over the T1 components, intervals span zero).** **Described: under W the code reads less than the frozen features it is made from** (their 64 components: MTL .269, DGM .242, VENT .423): MTL −.044 to −.049, DGM −.053 to −.058, VENT −.026 to −.033, intervals below zero. **Width control (R256b, W): MTL not separated** (the code reads .014–.019 below 32 plain components of the features, short of .03; the 32 read .0297 below the 64, .0003 short of the margin); **DGM the width's** (the code reads as the 32 do; the 32 read .054 below the 64). The code reads above its untrained start on every group (+.02 to +.09). The T1 side reads MTL .097 above the FLAIR side, so much of what is kept is T1's own. **Adopted as the study's ADNI box code (the user, 18 Dec 13:20: "Adopt it").** **Export accepted (R256x, W):** heads fitted once on the 1,121 training people read level with the cross-fitted code in every seed and group (−.002 to +.009, intervals span zero). **Load it from the cluster's `adni/stage256/exports/s{seed}.npz`** (stage 218's form, 1,552 people, both scans; `score218.load_view`); `head_s{seed}.pt` codes new people. Training SimCLR itself with the two-view loss can still be proposed (R256; the user decides); R256b proposes nothing new. Post-hoc: at 32 units the code is no better than 32 plain components of the frozen features on these T1 reads, and 64 read more | – |
| 250 | does the matched width (8 units) become reliable when the frozen recipe trains on ten times the synthetic subjects (20,000 in place of 2,000), seeds 6–15, paired with stage 76 B (6 of 10 complete, 5 hold)? A control for claim C4. Rule R, codes complete read non-linearly: 9 or 10 rewords C4, 8 unresolved, 7 or fewer C4 stands | rules 17 Dec about 13:00 (session 097eb1a4, for 6abc8f08); submitted 15:47 and 15:56 (the user: "Submit it"; bank gates pass; `burden-s250-a`, `-b`, A100s, 22:45–07:28, one restart that repeats exactly); read 18 Dec 07:50 (the reference re-reads 6 and 5) | **Rule R: C4 stands. 4 of 10 complete on 20,000 subjects (linear 3 of 10), against 6 of 10 (5 of 10) on 2,000; a true rate of .9 gives this in .015% of cases.** Memorising is gone (training minus test subjects in finding the other view −.003, against +.073) and the batches are tighter (anatomy spread .37 against .50); eight of ten seeds change sides. Limit: equal steps only. On 20,000 subjects burden is learned later (first read at .75 at steps 10,000–18,000 in the four complete codes, never in the six others; 6,000–12,000 on 2,000) and the codes were still improving at the last step. Five of the six failures lack burden's own part. Longer training on 20,000 subjects is untried; C4's added wording names "at the same number of steps" (notes) | – |
| 255 | is stage 240's joined-seed gain, or each C seed's own part, scanner content rather than anatomy? Rule S: stage 240's held-out Δ_J re-read with the acquisition labels (site, protocols, phase, field strength) removed from codes and targets inside each readout fold (stage 249's margins; a ratio margin if M(W) falls below N0R's range); rule A: stage 106's audit on each seed's own part O (site, T1 protocol, ADNI4) against label shuffles | rules written 17 Dec about 17:20 (desktop session 772b0187; the user: "Yes, after 249", "Write them now"); built about 18:30 (`core255.py`, `score255.py`, `test_score255.py`; 13 fast tests pass); **check P passes** (18:54; 20 draws each: a scanner-made gain reads "not shown" 20 of 20 after removal, Δ_J +.028 → +.011; an anatomy-made gain "stands" 20 of 20, +.034 → +.033); job scripts written; dry run passes (18:57); submitted 19:28 (the user: "Submit it"; `burden-s255`, CPU; score255.py 19ada0c20d16, core255.py be4e958cbb87; `wait_s255.sh`); read 19:40 (gates pass, G1 exact; the PC's re-read equals the job's) | **Rule S stands on both tables, with an uncalibrated null: with the acquisition labels removed from codes and targets inside each fold, Δ_J +.023 (whole, against .016) and +.026 (own, against .014); the removal takes off about a quarter (−.007 whole).** Rule A: each seed's own part carries site and protocol above chance, but less than the shared part (site .038 against S .064, chance .023). 27% of subjects sit at pooled small sites (check P's world 16%); scan quality untested | – |
| 244 | what is ADNI's T1–FLAIR disagreement on held-out subjects: does it raise TwoNN as the calibrations' even noise does (the larger single view's TwoNN against the views' mean), does it use fewer directions (participation ratio), and do subjects close in the mean code disagree alike? Stage 150's fifteen 2 mm codes, the 396 held-out subjects, no training | rules written 17 Dec about 08:15 (desktop session 5fd737e4; the user: "Write the rules"); the worlds' disagreement sized to ADNI's measured held-out ν (08:18, before any result: stage 108's sizing measures up to a quarter more; stage 242's rule H reading stands either way, stage 150's curves carry more noise than its codes, described); correction 1 (08:26) from the PC simulation: rule 3's cut 0 (the even-noise 95th percentile called plain noise tied). Cuts: S_V ≤ +5.52 not even noise, ≥ +8.16 more; S_P ≤ .870 fewer directions; S_N ≥ 0 tied; gate P passes (power 1.0 against smooth worlds, false calls ≤ .10). Built 08:35 (tests pass); submitted 08:59 ("Submit after login"), DONE 08:59; read 09:07 (gate G passes) | 1: not even noise (S_V +1.80; even noise +6.60, few directions +1.99); 2: fewer directions (S_P .515); 3: not shown (S_N −.032): the few-directions pattern. Described: the same people disagree most in every seed (+.37 to +.52); calibrated with no view noise, held-out reads 14.0–16.8 (median 15.4), pooled 19.1–20.8; post hoc, that reading overshoots few-direction worlds by 5–6. Finding 9 and A1 updated 17 Dec (the user: "Apply the proposal"). Stage 262 checks B and R: 3 near-twin pairs pulled these down; without them 24.7 (20–31), few-direction ≈ 18; finding 9 and A1 reworded 19 Dec | – |
| 242 | does ADNI's TwoNN width read wider on the 1,016 training subjects than on the 396 held-out ones at equal numbers (rule M), and does the width calibrated on held-out subjects alone differ from stage 150's pooled 15–16 (rule H)? Stage 150's fifteen 2 mm codes (32–1,024 units), no training | rules written 16 Dec about 20:30 (desktop session 5fd737e4; the user: "Write the rules"); correction 1 (21:05–21:09) from the PC simulation: one pooled statistic per rule, rule H over 128–1,024 units (held-out calibration unreadable at 32, 64), one-sided cuts from the null at D 14 and 16 (S_H ≤ −1.072 reads high, S_M ≥ +1.126 training wider); H catches memorisation of stage 188's size in 45–90% of worlds, false calls 5%; H high quotes the range W_ho–W_pool. Built 21:27 (the user: "Build the scorer"): tests pass, gate C reproduces at 32 units, dry run passes; submitted 21:29 (the user: "Submit the job"); read 22:00 | **M: training reads wider** (S_M +14.68, cut +1.126; simulation's largest +3.51): raw TwoNN at 128–1,024 units 29–32 on training subjects, 14–16 held out; held-out views disagree five times more (.20–.24 against .03–.04). **H incomplete:** held-out readings fall below the held-out calibration's 7-latent code, because ADNI's disagreement is not its even noise (post hoc: halving raises ADNI's readings, lowers the generator's). Finding 9 and A1 unchanged by rule; to the user. Stage 262 check B: 3 held-out near-twin pairs (none among training subjects) pulled held-out down; without them it reads 22.8–24.2 | – |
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
- **(Reopened by stage 254, 17 Dec; see its row.)** A trained multi-scale (pyramid) code over agnostic parcels: in stage 234 the 64-, 16- and 4-parcels add at most .02 to a box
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
