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
  its files; agree stage numbers before using one (the next free number is 507). Each claim (whose, what, when, the user's words, where it writes)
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
  - **A moved run can resume (stage 301).** `causal/stage301/warm.py` (stage 267's trainer plus `--resume-every
    N`) run through `causal/stage301/run_resumable.sh LOG RUN ASIDE -- COMMAND` (set `PY`) continues a stopped run
    from its last save, in the same files as an unbroken run where training is deterministic (the recipe on A100s:
    4 of 4 runs, stage 295); a save from another GPU type, trainer or arguments is refused (step 0). Gate W names
    trainer 74919e5963e4. Not with `--queue` or `--remainder-units`. **Frozen:** stage 295's Run:ai jobs run
    sha-checked copies from the checkout's `out/burden_feasibility_20261102/stage301/`; never change them there or
    here; revise in a new folder.
  - **E's command is not deterministic on the PC's 3090** (stage 301; the recipe is): a restart from step 0 there
    is a new draw. V100s and A100s not checked.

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
   - Time as a view: stages 319 and 327 (ADNI), read 23 Dec: no gain from pairing across visits, and the code follows a person's change 13% less; stage 321 (simulated scans), read 24 Dec: far pairs drop what changes and keep what lasts, but find burden two to three times later.

## 8. Recent stages at a glance

Recent rows, stage 328 and the stages sections 1 and 4 cite. The rest (moved 15–31 Dec 2026) are in
`HANDOFF_verdicts.md`; a correction to one of those changes its row there.

| stage | question | verdict | item |
|---|---|---|---|
| 504 | do the 16 parcels still add when the whole-brain network sees the same 1 mm scans (493's three copies)? ADNI and four other studies, no training | rules frozen 1 Jan before any number; Natalia's yes 06:38; 14 planted faults refused on made-up people; gates pass, recounted | **THE PARCELS STILL ADD, IN FOUR OTHER STUDIES:** +.034 [.031, .038] at the same agreement (beside the 2 mm network +.041), for a reader taken to the other scan type +.048; ADNI's 272 CAN'T TELL (+.012 [.005, .018]). Parcels trained on blurred scans add as much (one copy). **Looking closely counts, not separate networks:** one 1 mm network with 256 small matches (421) in their place does as well for the usual reader (+.007), but is .045 behind for a reader taken to the other scan type, so the parcels stay. **1 mm against 2 mm: NOT MORE** in the four studies either (+.008 [.005, .011]; thickness gains most, ventricles lose), nothing beside the parcels (+.001): **the finished system stays new network at 2 mm, parcels, .65 trips.** `causal/stage504/NOTES.md` |
| 499 | do the 16 parcels still add to the new network in four other studies (1,354 people) when T1 and FLAIR have to agree as well? Three copies, no training | rules frozen 31 Dec before any number; Natalia's yes 19:15; reader mended on made-up data before the freeze; gates pass, recounted | **YES, AND ONE FIXED STEP FROM ADNI IS ENOUGH.** At the same agreement +.041 [.037, .044] over two copies of the new network, +.053 for a reader taken to the other scan type. **The finished system** (new network, parcels, fixed step) reads .417 and agrees .697, against .377 and .673 (new network), .380 and .675 (formula), .350 and .646 (usual); ahead in each study. It is the regions, not their 1 mm scans (504). `causal/stage499/NOTES.md` |
| 503 | a network that must also tell the other scan's fine detail (418's attempt 24) learns the answers by heart: does asking about blends of two people help? One network, 2 mm, seed 42 | by the fork; Natalia's yes about 20:25, as it reports; rules first, one word changed before its numbers; gates pass, recounted | **HALF WAY by the rules, in substance NO GAIN:** reads .286 (attempt 24 .293, usual .268, LD .323), agreement .205 (usual .599); at the usual agreement .260, WORSE than LD (−.049 [−.058, −.040]). Recall is only weakened (error .27 in training people, .80 in new ones). The fork advises against more copies. Worktree `stage482-biomarker-graphs` |
| 502 | how little can the formula be told (Natalia: "How agnostic is our formula?")? Its filters left out or of random sizes, on real scans; nothing set by hand where the truth is known | by the fork; lab PC, no training; rules first, two changes before any result was opened; gates pass, recounted | **ON REAL SCANS ITS LEAD HANGS ON THE RANDOM FILTERS:** at the usual network's agreement the scan's own voxels read .245, the usual network .266, our filters .310, random sizes .304 (CAN'T TELL, −.006 [−.022, .005]). **Where the truth is known, with nothing set by hand, it keeps the weak shared content that contrastive loses,** in 3 of 3 settings (at 2% contrast both fail): the loss drops it, not the data. It is CCA on random features (2014) and has to be named so. Worktree `stage482-biomarker-graphs` |
| 501 | is the new network (481, 487, its answers) steadier between two scans of one person than the formula it is asked with? Three copies, public repeat scans | rules frozen 31 Dec before any number; Natalia's yes 19:15; no training, lab PC; gates pass, recounted | **THE FORMULA IS AS STEADY:** another scanner .097 against .090 (+.007 [.004, .009], line .010), strong movement .132 against .132 (+.001 [−.003, .004], line .014). Both far steadier than the usual network (.155, .235). With 492, 493 and 496: **nothing measured so far needs the trained whole-brain network.** `causal/stage501/NOTES.md` |
| 500 | would one network know more if it were asked for shared patterns region by region too? By formula, 2 mm, no network | rules frozen 31 Dec before any number; Natalia's yes 19:15; no training; gates pass, recounted | **TOO LITTLE** (bar +.015): +.010 [.005, .014] at the same agreement, small but real and shared (other scan type's reader +.015); only +.004 [−.001, .009] more than the same task from other filters. The gain lies in the own parts (+.018). The trained region networks joined with the new one hold .011 more than this formula, so the parcels stay networks of their own. `causal/stage500/NOTES.md` |
| 498 | stage 497's merged graph (lesions from FLAIR, six FreeSurfer measures) for 496's versions | by the fork; Natalia's yes, in the idle job; rules first; gates pass, recounted | Public model, recipe minus plain head: **NO CLEAR DIFFERENCE** (+.008 [−.025, .040]). 2 mm: exact **FORMULA DOES AS WELL** as the new network (F1 .671 and .671; usual .574). Worktree `stage482-biomarker-graphs` |
| 497 | can a measure made from FLAIR stand in the causal graph? UC Davis's lesion volume (its method also uses T1), 256 people, 2 mm, three copies | by the fork, lab PC; rules first; gates pass, recounted | **BETTER GRAPH** than the usual network with it in place of the T1 lesion node: +.097 [.044, .150] (.671 against .574; T1 node +.096), and with it beside all seven FreeSurfer measures: +.085 [.030, .141]. Use one lesion measure, not both: about half of their links are missed. Worktree `stage482-biomarker-graphs` |
| 496 | does a plain T1-FLAIR contrastive head on a large public model (OpenMind SimCLR, 1 mm, stage 256's features) leave out shared content too, and does the new recipe bring it back? And the exact formula against the new network in graphs | by the fork; Natalia's yes; one processor job; rules first; gates pass, recounted | **LEAVES OUT SHARED CONTENT:** recipe .363, plain head .337, +.026 [.018, .033] (from FLAIR alone +.023 [.014, .032]), agreement .622 against .588; the plain head COSTS .030 against the model's own features. Graphs: NO CLEAR DIFFERENCE. **2 mm graphs: the exact FORMULA DOES AS WELL as the new network** (F1 .663 against .657, .631 against .640). Worktree `stage482-biomarker-graphs` |
| 495 | does the better graph take the network, or does the formula it is asked with do as well? 2 mm, known links | by the fork, lab PC; rules first, one change before results; gates pass, recounted; formula refitted on the 783 training people whose scans are here | **CAN'T TELL:** network's code minus formula +.033 [−.000, .067]; its answers +.051 [.008, .094], but there the formula was the more aligned. **Replaced by 496:** the exact formula does as well. **The formula alone shows the trade-off:** agreement .26 to .85, F1 .68 to .51. **Also from FLAIR alone** (+.057 [.007, .106] lost), so it is not only that FreeSurfer comes from T1; from FLAIR alone the new network reads +.030 [.020, .041] more than the usual one. Worktree `stage482-biomarker-graphs` |
| 494 | why does alignment cost graph score? Swapping parts of the readings, three copies | by the fork of session c307db05, lab PC; rules first; gates pass, recounted | T1 and FLAIR **MATCH LESS** on what a region has of its own (.76 against .90 for the general pattern). Putting only that part back restores the score (.582 to .666; before .669), the general pattern alone half of it (.623); by the rule **CAN'T TELL**, missed by .002 (+.043 [−.002, .088]). The same for the new network against the usual one. Worktree `stage482-biomarker-graphs` |
| 493 | does the new network gain from 1 mm scans? Part 1 without training: what it would be asked for at 1 mm. Part 2: three copies trained on 1 mm scans | rules frozen 31 Dec before any number; Natalia's yes 19:15 and 20:25; gates pass, recounted | **IT HOLDS AT 1 MM, THE 2 MM NETWORK STAYS** (1 Jan). Against the usual 1 mm network: agreement the same (.641, .639; +.002 [−.011, .016]), reading .316 against .269 (+.047 [.034, .062], every copy). Against the 2 mm network +.011 [.006, .015] at the same agreement, under the bar of .015, for 5 times the training (four other studies +.008, 504). At 1 mm the gain is in reading only: the usual network agrees as well there (.605 at 2 mm). Part 1: the numbers asked for, made by formula, read .318 at 1 mm and .310 at 2 mm; the network equals them at both sizes, so a task can be judged without training. `causal/stage493/NOTES.md` |
| 492 | what do the 16 parcels (330) add to the new network (487), when T1 and FLAIR have to agree as well? Three copies; does either hold in four other studies? | rules frozen 31 Dec before any number; Natalia's yes 14:48; no training; gates pass, recounted | **PARCELS ADD SHARED DETAIL:** +.019 [.011, .027] over two copies of the new network at the same agreement (.326 against .307), +.025 for a reader taken to the other scan type. 2 mm parcels +.013, just short: regions or finer scans CAN'T TELL. **1,354 people of four other studies:** new network **HOLDS**, .377 against .350, agreement .673 against .646; with the parcels .433 (+.052), agreement .585. The formula without a network does as well there (.380). `causal/stage492/NOTES.md` |
| 491 | graphs with known links from three copies of the new network (481, 487) | by the fork of session c307db05, lab PC; rules first; gates pass, recounted | **Its code: BETTER GRAPH** than contrastive (F1 .657 against .584, +.073 [.013, .134], every copy). **Its answers: NO CLEAR DIFFERENCE** (.639, +.055 [−.010, .120]). Both beat the autoencoder; against LD's final version (.640) CAN'T TELL. Hippocampus links not regained. Worktree `stage482-biomarker-graphs` |
| 490 | are the "shared" and "specific" parts of a code what we call them? Saved networks | by the fork of session c307db05, lab PC; rules first; gate 3 on a line, explained | **OPEN by the rules:** shared is right (.87–.95); specific is MIXED (.35–.69 shared), 1–9% of FLAIR's detail. Added after reading: of the gain, 49% (LD) and 92% (481, one copy) lies where T1 and FLAIR agree |
| 489 | do the better graphs survive the draft's own two steps (projection, then alignment)? LD, three copies, saved networks | by the fork of session c307db05, on the lab PC; rules before results; gates pass, recounted | **NO CLEAR DIFFERENCE for the final representation** against the usual network: F1 .640 against .584, +.056 [−.008, .120]. Before the alignment better: LD .682 (+.098), projected .669 (+.085 [.031, .138], added after reading). Cost of both steps CAN'T TELL (−.042 [−.086, .001]); aligned twice .582. The alignment takes 11% of what is specific to a measure, 6% of the whole: HIT HARDER. **Draw graphs before the alignment.** Worktree `stage482-biomarker-graphs` |
| 488 | do 482's better graphs survive in the new network (481), its answers and its code? Saved codes, seed 42 | by the fork of session c307db05, on the lab PC; rules before results; gates pass, recounted | **BETTER GRAPH than contrastive and the autoencoder** where the true links are known (F1 answers .638, code .662, against .584, .526); the answers only just (+.054 [.001, .106]). **The alignment costs part of the gain:** answers LOSE SOME against the agnostic .690 (−.052 [−.100, −.005]). Answers or code: CAN'T TELL. Worktree `stage482-biomarker-graphs` |
| 487 | does the new network (481, its answers) hold in three copies, and can it replace the draft's hand-made fine detail (LD)? Two new trainings, seeds 1 and 2 | rules frozen 31 Dec before any number; Natalia's yes; gates pass, recounted | **IT HOLDS, USE IT IN PLACE OF THE HAND-MADE TASK:** agreement .641 (usual .605), reading .306 (.266; +.040 [.026, .052]), in every copy. At the same agreement NO WORSE than LD after the step (+.003 [−.011, .015]), without hand-made targets or a step after training. Same 272 people as ever; other studies: 492 |
| 486 | are the new network's (481) own answers a better aligned code than its code, and is it steadier between scans? No training, seed 42 | rules frozen 31 Dec before any number; Natalia's yes; gates pass, recounted | **USE THE ANSWERS:** agreement .641 (code .512, usual .599), reading .307 (.321, .268), nothing applied after training; NO WORSE than the step (−.002 [−.007, .003]), a little less of the faintest third (.091 against .101). Keep the answers' own sizes. Rescans: steadier than 476, and than usual when scanner or movement changes. `causal/stage486/NOTES.md` |
| 484 | Agnostic | Effective rank 62 to 161, larger rescan shifts | `causal/stage484/NOTES.md` |
| 483 | Twice the shared score but lower agreement? | First 64 pairs span 90% of original variance, 35% agnostic. More people close 6.5% of the R² gap. Gaussian ridge adds .002 to both. | `causal/stage483/NOTES.md` |
| 482 | does the agnostic code (476 F) give better causal graphs with biomarkers than contrastive and the autoencoder? Saved codes | by a fork of session c307db05, on the lab PC; rules before results | **BETTER GRAPH than both** where the true links are known (F1 .690 against .584, .526); real markers CAN'T TELL (.196 against .172, .184). Worktree `stage482-biomarker-graphs` |
| 481 | can alignment be built into the agnostic network's training (476 F)? One 2 mm run, seed 42 | rules frozen 31 Dec before any number; Natalia's yes 08:18; gates pass, recounted | **NOT ENOUGH BY ITSELF, nearly free:** agreement .23 to .51 (usual .60), reading .321 (was .322, usual .268). NO WORSE than the step after training (+.009 [−.002, .019]). With a third of a trip added .60 and .314. `causal/stage481/NOTES.md` |
| 477–480 | gaps of the draft "Invariant but Not Sufficient": does the repair hold? | Natalia's yes 30 Dec 18:30; read 30 Dec; gates pass, recounted | **477:** fine detail (LD) brings the implanted factor back from FLAIR (.64, was .30), not T1 (.01); small matches (RC) can't tell. **478:** after LD the T1 and FLAIR codes agree less (.35, was .61). **479:** LD holds in four other studies, .406 against .350. **480:** region-specific content .15 to .25, most still missing. Wording: `causal/stage477/proposed-text-477-480.md` |
| 469 | 2 mm, equally hard small matches in both: does the lead hold in 1,354 people of four other studies? No training | rules frozen 30 Dec before any reading; Natalia's yes; gates pass | **LEAD** +.044 [.041, .047], .421 against .377; +.024 over the autoencoder's better version (.397). Small matches alone .418. `causal/stage469/RESULTS.md` |
| 467 | is a code split into a T1-FLAIR half and a small-matches half worth training? Saved 2 mm codes, no training | rules frozen 30 Dec before any reading; Natalia's yes 08:37; gates pass, recounted | Rule: **WORTH TRAINING**, +.024 and +.017 over the two autoencoders. **Advice: don't**, no more lead than stage 462 has. `causal/stage467/NOTES.md` |
| 473 | Can scanner and motion effects be removed from the three 2 mm codes? | **Yes, with a cost.** One T1 direction cuts shared motion error 88–89%. Eight per view cut scanner error 62–64%. Both beat random removal even at equal variance. Independent R² changes by at most .0011, simulated bias rises .003 / .006. Contrastive keeps its lead. | `causal/stage473/RESULTS.md` |
| 470 | Do the stage 462 results hold at 1 mm with two independent movements in each model? | by Codex; rules 30 Dec before training; read 31 Dec 20:38 GMT by its own watcher; recounted (entered by session c307db05) | **YES, the lead holds at 1 mm** (bar +.015). Own parts, three copies, 272 people: contrastive with the local task .148, autoencoder with the same task .129: +.018 [.014, .022] (2 mm +.022), each copy +.016 to +.022; all measures as they are +.030 [.022, .037]. **Most of it is the local task:** alone it reads .143, and the whole-brain match adds +.005 [.002, .008]. `causal/stage470/RESULTS.md` |
| 462 | Does the whole-brain match help at 2 mm with independent movements in both controls? | **PROCEED to 1 mm.** Own parts +.0222 over reconstruction and +.0039 over local alone. Whole measures +.0234 and +.0005. | `causal/stage462/RESULTS.md` |
| 461 | What could help contrastive beat the autoencoder? | 30 Dec, saved group scores and 36 small simulations on the PC | **Change the local target.** Keep the whole-brain T1–FLAIR match. Matching independently moved copies of the same scan locally gains .0102 on ADNI and .0299 on AMIGO at 2 mm. Give the autoencoder the same second copy next. Equal gradients failed in simulation. `causal/stage461/RESULTS.md` |
| 455 | Do the codes detect different signals? Does combining them help? | 29 Dec, simulation. Mixed at 128 numbers reads .8403 against .8245 contrastive, .7974 reconstruction, +.0158 just passes. Contrastive detects more own parts by summed correlations, reconstruction wins for whole measures and strongest component. Mixed detection misses at 272. | causal/stage455/RESULTS.md |
| 435 | Do matches within fours selected on ten shared training patterns improve the faintest 64 own parts over random fours? 2 mm ADNI, fine detail in both | Rules before training, 29 Dec 2026. Six V100 runs started 14:17 GMT. Seeds 42, 1, 2 | **No gain.** Faint R² .1009 matched, .1006 random, +.00024 [−.00123, +.00169]. Contrastive with fine detail alone .1014. Bias unchanged. No growing lead over the fine-detail autoencoder. Verified 15:58, `causal/stage435/NOTES.md` |
| 396 | Can joining three existing whole-brain runs on ADNI widen the contrastive lead over the same join for autoencoders? | 28 Dec, approved one CPU job. Rules in `causal/stage396/NOTES.md` | pending |
| 442 | can the saved 2 mm networks be taught to forget scanner and movement? A third more training, ten runs | rules frozen 29 Dec 18:00 GMT before training; Natalia's yes 17:17 and 18:10; 10.4 GPU hours; gates pass, recounted | **30 Dec: movement .44 to .30, ratio .68 against the line .67: NO, just; scanner NO (.86); against the autoencoder given the same: movement level, scanner YES, just (.39 against .52)**; the two-versions penalty and one-scanner batches add nothing; `causal/stage442/NOTES.md` |
| 439 | do the saved codes ignore scanner and movement? 766 public scans of the same people | rules frozen 29 Dec 18:07 GMT before any network saw a public scan; Natalia's yes 16:19; no training; gates pass, recounted | **30 Dec: NO: contrastive shifts less than the tuned autoencoder in units of its own readings (movement .41 against .50), misses the line, and not at all less in units of the measures (ratio 1.00); stage 266's additions NO.** Described: ONE direction out of the finished code takes the movement shift to .07 in other people, ADNI reading -.004, both kinds of network; one movement study only. Learned from ADNI instead: made-up movement makes it worse (1.14), scanner models halve the scanner shift but cost .035 of the reading: both NO; `causal/stage439/NOTES.md` |
| 440 | does memorising make contrastive's lead over the tuned autoencoder small? 2 mm, saved codes | rules frozen 29 Dec 16:39 GMT; Natalia's yes 16:38; one job without a GPU; gates pass, recounted | **CANNOT TELL:** extra cost +.007 [−.005, +.018] with both scans; one scan +.000 [−.011, +.010]. Contrastive memorises strongly (drop .403, autoencoder .003). AMIGO people do not lower it (as stage 290). `causal/stage440/NOTES.md` |
| 441 | the same people, new to one network and trained on by another: does memorising hide part of contrastive's lead? stage 438's networks, saved codes | rules frozen 29 Dec 17:00 GMT; Natalia's yes 16:58; one job without a GPU; gates pass, recounted | **CANNOT TELL:** extra cost +.003 [−.006, +.011] with both scans (split a +.011, b −.005); one scan −.003 [−.010, +.004], it does not by this route. `causal/stage441/NOTES.md` |
| 463 | does the tuned 2 mm lead hold in other studies for networks trained on two other ADNI splits? No training | rules frozen; Natalia's tap 30 Dec 06:52; gates pass, recounted | **CLEAR LEAD** +.050 [.044, .056], .368 against .318, four of four pairs; no small matches in either. `causal/stage463/RESULTS.md` |
| 460 | do contrastive's leads over the autoencoder hold in 1,354 people of four other studies? Both scans, no training | rules frozen before any new AMIGO code; Natalia's yes 30 Dec 06:08 and 06:16; gates pass, recounted | 1 mm, small matches in both: **LEVEL**, .402 against .404. 2 mm, own-scan small matches in both: **LEAD**, .421 against .397, +.024 [.021, .027]. 2 mm, both tuned: **LEAD**, .373 against .319 (tuning gave this autoencoder nothing here). Bias goes the same way (level, .008, .027 less). |
| 447 | do contrastive networks still hold more of the measures' own parts once both kinds have small matches? Saved codes | rules frozen 29 Dec 19:31; Natalia's "Both jobs" 19:14; gates pass, recounted | **ABOUT THE SAME** at 2 mm: +.004 [-.005, .012] in the faintest 64 (.091, .088), +.002 [-.004, .009] in all 253. Contrastive with own-scan matches +.009, +.013: under the line, can't tell. Small matches bring both kinds own parts (contrastive +.017, autoencoder +.045). 1 mm (30 Dec): ABOUT THE SAME too, +.008 [.001, .015] and +.006 [.001, .011] |
| 437 | is contrastive still ahead inside (8 mm layer) when both networks are tuned? 2 mm, saved networks, ADNI's 272 | rules frozen 29 Dec 15:45 GMT; Natalia's yes 15:41; one job without a GPU; gates pass, readings recounted | **NO CLEAR LEAD INSIDE:** .310 against .303, +.006 [.000, .012]. Codes .283 against .238, +.045 [.028, .064]. Bias (described): inside .006 less, codes .017 (usual adjustment .019). `causal/stage437/RESULTS.md` |
| 432 | is the lead inside due to the matching, or to seeing pairs? 2 mm autoencoder that draws the other scan, seeds 42, 1, 2 | rules frozen 29 Dec before the jobs; Natalia's yes 11:11; gates pass, recounted 15:28 | **IT IS THE MATCHING:** .309 against .240, +.069 [.059, .081], 3 of 3; bias .047 less. But the tuned autoencoder reads .303 inside: say "than an autoencoder trained with the same settings". `causal/stage432/RESULTS.md` |
| 472 | does the autoencoder's version of whole brain + 16 parcels hold in AMIGO, and is ours ahead? Saved 1 mm networks, no training | rules frozen 30 Dec before any reading; Natalia's yes 14:13; one export, one scoring job; checks pass | **THE AUTOENCODER'S JOIN HOLDS IN NEW PEOPLE**: +.028 [.025, .030]. Ours less the autoencoder's: **SMALL LEAD**, .447 against .444, +.004 [.000, .008], no larger than between two copies of our own parcels. Described: FLAIR alone +.040, T1 alone +.003; bias .009 and .005 less. Autoencoder parcels trained once. `causal/stage472/NOTES.md` |
| 466 | does a third, smaller parcel size (64) add to the whole brain + 16 parcels, and does weighing the sizes per kind of measure help? Does the join hold in AMIGO? Saved 1 mm codes, no training | rules frozen 30 Dec before any reading; Natalia's yes 07:44; one job without a GPU; gates pass | Third size **CAN'T TELL**: +.006 [.002, .011] over three copies, line .010. Weighing **NO GAIN WORTH HAVING**: +.003. Bias **NO CLEAR DIFFERENCE**. **JOINING TWO SIZES HOLDS IN NEW PEOPLE** (1,354): +.030 and +.025 over two copies of either part. Described: 12 medial temporal measures +.036. The 64 parcels trained once. `causal/stage466/NOTES.md` |
| 457 | does our joined code (16 parcels and the small-matches whole-brain code) beat the autoencoder's version? Saved 1 mm codes, no training | rules frozen 29 Dec before any reading; Natalia's yes 21:20; one job without a GPU; gates pass | **CAN'T TELL** on reading: .348 against .335, +.012 [.006, .020], line .015. **NO CLEAR DIFFERENCE** on bias: .358 against .364 (usual .443 against .446). Described: one scan alone +.015 (T1), +.042 (FLAIR). Autoencoder parcels trained once. `causal/stage457/NOTES.md` |
| 454 | does the join of the 16 parcels and the small-matches whole-brain code leave less bias, and what still adds to it? Saved 1 mm codes, no training | rules frozen 29 Dec before any reading; Natalia's yes 20:27; one job without a GPU; gates pass | **LEAVES LESS:** bias .358 against .376 for the parcels, .018 [.015, .022] less (usual adjustment .443 against .460), halved 66 of 245 against 54. Small matches inside four parcels beside it: **NOTHING LEFT TO GAIN**, +.004 [.002, .006]. Against two whole-brain copies: **PARCELS ADD**, +.013 [.006, .018], but +.007 and +.006 in the other seeds. `causal/stage454/NOTES.md` |
| 453 | would parcels gain from separate numbers for small matches? Saved 1 mm codes joined, no training | rules frozen 29 Dec before any reading; Natalia's yes 20:20; one job without a GPU; gates pass | **WORTH TRAINING:** four parcels, plain with small matches less two plain copies +.018 [.013, .023] (one copy). **ADDS:** 16 parcels with the small-matches whole-brain code .352 against .329 with the usual one, +.024 [.018, .030], 3 of 3. The other 15 parcels tell .36 of a parcel's code; the leftover still finds its person (.915 against .978). `causal/stage453/NOTES.md` |
| 262 | does E512's held-out TwoNN width keep rising as new people are added (ADNI's 396 held-out plus stage 246's 1,565 AMIGO people, none seen in training; n 250 → 1,961), so that ADNI's "at most about 15" was the number of people? Gate C: a positive control of known widths (10–45, two generator families, F-type noise sized to E512's) must order the widths and separate 15 from 30 on the rise, else unmeasured. Rule K: cohorts adding width. No training | rules 18 Dec 12:34 (desktop session 6abc8f08; the user: "can we run twonn on the whole amigo test set?", then "Write the rules"); submitted 16:42 (`burden-s262`, CPU; the user: "Submit both"), read 17:01 | **Unmeasured at this number of people.** Gates G/X/T pass; K: cohorts do not add (+1.71). Gate C fails in both families: worlds of any width rise +1.3 to +2.6 from 500 to 1,961, so the rise cannot tell 15 from 30. Described: E512's T falls (27.7 at 250 → 5.5 at 1,961); SABRE 2.9, POPPY 1.5. **Check D (post hoc, 17:12): near-duplicates explain the fall.** 19 pairs (5 byte-identical scans; SABRE 14, ADNI 3, POPPY 2) carry 84% of TwoNN's sum; without them the curve rises like the worlds' (28.6 → 32.5, G +2.1), so 'unmeasured' stands. Drop one row per pair in any later use of the extra bank. **Check O (17:21): no overlap** of AMIGO's 98 ADNI rows with the bank (by ID or code); the 3 ADNI pairs lie inside ADNI's own held-out set, where stage 244 read its width. **Check B (17:35): they moved it**: without 3 of the 396, held-out TwoNN at 128–1,024 units is 22.8–24.2, not 14.8–15.4; 2 train–held-out near-twin pairs (a small leak). **Check R (17:50): W_0 without them 24.7** (was 15.4; 20–31 across curvature conditions); post hoc, few-direction worlds that read like ADNI have D ≈ 18 (was ~10). Finding 9 and A1 reworded 19 Dec 13:07 (the user: "Reword them") | – |
| 259 | does the matched width become reliable when stage 250's ten 8-unit codes train on to 200,000 steps on the 20,000 synthetic subjects, so that each subject is seen as often as in stage 76 B (320 times)? Nine blocks of 20,000 steps per seed, seeds 6–15, A100s. Rule R259, codes complete at 200,000 steps read non-linearly: 9 or 10 rewords C4, 8 unresolved, 7 or fewer C4 stands with both controls | rules 18 Dec 09:08 (session 097eb1a4; the user: "Write the rules"); built and tested 09:38 (trainer copy with `--carry-state`, 17 unit tests); submitted on Run:ai 09:44 (the user: "Submit it"), stopped there nine times in 15 h; moved to CREATE 19 Dec 01:06 (the user: "can you run the synthetic dataset on the create cluster instead"; one A100, job 39386072); 90 blocks done 20 Dec 09:04; read 09:34 (gates pass; the reference re-reads 6 and 5); the Run:ai jobs `burden-s259-a`, `-b` are suspended: do not resume | **R259: C4 stands, with both controls. 7 of 10 complete at 200,000 steps on 20,000 subjects (linear 0 of 10), against 4 of 10 at 20,000 steps and 6 of 10 (5) on 2,000.** Complete at the ten block ends: 4, 6, 6, 6, 6, 7, 7, 7, 7, 7; none lost. s9, s11, s12 lack burden's own part and never moved. The codes pass their best: every factor's linear reading falls from 60,000 steps (lesion volume .79 → .57, brain .94 → .68), and from 140,000 other own parts wear down non-linearly too (the seven's lowest value .71–.77 → .54–.77). No memorising (+.003). Limits: 7 of 10 leaves a rate of .9 possible (7.0%); blocks on two clusters. Nothing more is trained (notes, `final.png`) | – |
| 250 | does the matched width (8 units) become reliable when the frozen recipe trains on ten times the synthetic subjects (20,000 in place of 2,000), seeds 6–15, paired with stage 76 B (6 of 10 complete, 5 hold)? A control for claim C4. Rule R, codes complete read non-linearly: 9 or 10 rewords C4, 8 unresolved, 7 or fewer C4 stands | rules 17 Dec about 13:00 (session 097eb1a4, for 6abc8f08); submitted 15:47 and 15:56 (the user: "Submit it"; bank gates pass; `burden-s250-a`, `-b`, A100s, 22:45–07:28, one restart that repeats exactly); read 18 Dec 07:50 (the reference re-reads 6 and 5) | **Rule R: C4 stands. 4 of 10 complete on 20,000 subjects (linear 3 of 10), against 6 of 10 (5 of 10) on 2,000; a true rate of .9 gives this in .015% of cases.** Memorising is gone (training minus test subjects in finding the other view −.003, against +.073) and the batches are tighter (anatomy spread .37 against .50); eight of ten seeds change sides. Limit: equal steps only. On 20,000 subjects burden is learned later (first read at .75 at steps 10,000–18,000 in the four complete codes, never in the six others; 6,000–12,000 on 2,000) and the codes were still improving at the last step. Five of the six failures lack burden's own part. Longer training on 20,000 subjects is untried; C4's added wording names "at the same number of steps" (notes) | – |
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

- Matching the contrast of 1 and 2 mm spots between T1 and FLAIR through the final code (stage 402): harms the ADNI codes. Before any local task,
  check without training that its exact answers add something beside the ordinary code. Stage 415's larger boxes on learned features did help.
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
