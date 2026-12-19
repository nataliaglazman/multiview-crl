### Stage 266: is stronger image augmentation enough to stop E512 memorising its training people? (training; claimed 18 Dec 17:18, rules written 18 Dec about 17:20, before this stage's code or any of its runs; a session started by desktop session 9dc31f2d for study 4 of the user's four ADNI studies of 18 Dec, the user's words: "Check whether augmentations of images are sufficient to prevent memorisation"; the user chose "Moderate + strong" for the arms and "Below noise, no cost" for what counts as sufficient)

- **Why.**
  - E512 is the network contrastive model adopted after stage 260 part S. It is the recipe's InfoNCE on the
    autoencoder's encoder (`train_ae.py`'s four stride-2 convolutions, flatten, one linear map to 512 units), trained on
    C's pipeline (stage 251). It agrees across seeds (top-20 a .917) and reads held-out anatomy well (M .228 whole,
    .187 own parts).
  - It memorises (stage 260 S). Memorisation is stage 188's measure. The **own part** of a seed's code is the part the
    other seeds do not predict. Among training people a person's T1 and FLAIR own parts agree (.55–.56); among new
    people they hardly do (.07–.11). The **drop** (training agreement minus new agreement) is .467, .490 and .439 for
    seeds 42, 1 and 2. The noise level for a drop, d*, is .027 (stage 188's simulation).
  - The memorisation follows the InfoNCE: c512 memorises too, while ae512 and P512 (reconstruction, the second on
    E512's own network and pipeline) do not.
  - What lowered it before:
    - more people: 2.5 times as many brought the 20-unit code's drop from .42–.44 to .15–.18 (stage 246);
    - ten times the synthetic subjects removed it (stage 250);
    - i-Mix (mixing two people's scans in one view, stage 201) brought C's drop to .05–.09, still above d*, and the
      seeds agreed less;
    - head dropout lowered it but cost anatomy (stage 205).
  - Image moves matter: without its shifts and rotations the contrastive code memorised more (stage 187 J: drop
    .74–.75 against .57–.60) and read less anatomy (M .213 → .128). On the synthetic bank a 2-voxel shift per view
    removed most memorising (archive finding 4).
  - E512 trains with each view moved on its own by up to 3 voxels (6 mm) and 3° about each axis. Stage 188's notes
    list "stronger augmentation" as a lever that was never tried. This stage tries it.
- **Known before these rules:** every result in HANDOFF and the stage notes by 18 Dec 17:15, stages 188, 246, 250,
  251 and 260 S included. Nothing of this stage.

#### Arms

- **E512 retrained with stronger augmentation, in two arms.** Seeds 42, 1, 2 each; 512 units; 20,000 steps; a
  checkpoint every 2,000 steps; the last step exported, as stage 251's E512. Every other setting is E512's: two input
  channels (the scan and its normative residual), code batches (an anchor and its 31 nearest people in the arm's own
  code, rebuilt every 500 steps), AdamW at 1e-4 with the recipe's clip, InfoNCE (temperature .1, cosine on codes
  standardized per batch, cross-view negatives), no prediction term.
- **The augmentation** is applied to the training batches of the InfoNCE only. The code-batch rebuilds, every
  evaluation and the export read clean scans, as now. Each row (one view of one person) gets its own random draw, so
  the two views of a person get different draws, as the shifts do now. In order:
  1. **Intensity** (the scan channel, inside its own brain: the voxels that are not 0; outside stays 0):
     - the brain's values are rescaled to [0, 1] by their own minimum and maximum;
     - **gamma:** each value is raised to the power γ = exp(u), u uniform in [−g, g];
     - **brightness field:** each value is multiplied by exp(f), where f is a smooth field: normal values with SD b on
       a 4 × 4 × 4 grid of control points, upsampled trilinearly to the 96³ grid;
     - **blur** (strong arm only): a Gaussian of SD σ voxels, σ uniform in [0, 1], applied within the brain (the
       blurred image divided by the blurred brain mask, so the edge does not darken);
     - **noise:** normal noise of SD n times the brain's SD at that point, inside the brain;
     - the brain is z-scored again (mean 0, SD 1 over its voxels), the bank's own normalisation (`adni_bank.py` step 4).
  2. **The residual channel recomputed** from the augmented scan, as `residual_bank.py` computes it: the scan
     z-scored over its brain, minus the training mean image, minus its projection on the 16 largest training PCA
     directions (the bank's `basis_{t1,flair}.npz`), divided by the bank's residual scale, 0 outside the population
     mask. The residual is a function of the scan, so a scan with changed intensities gets its own residual.
  3. **Rigid move:** the trainer's own `jitter()`, both channels together, a shift of up to s voxels and a rotation of
     up to r degrees about each axis, trilinear, 0 outside the box.
- **The two arms:**

  | | E512 (stage 251) | moderate (EM) | strong (ES) |
  |---|---|---|---|
  | shift s (voxels; 2 mm each) | 3 | 5 | 8 |
  | rotation r (degrees per axis) | 3 | 8 | 15 |
  | gamma g (γ from exp(−g) to exp(g)) | none | .3 (.74–1.35) | .5 (.61–1.65) |
  | brightness field SD b | none | .10 | .20 |
  | blur σ (voxels) | none | none | 0–1 |
  | noise n (brain SDs) | none | .05 | .10 |

- **Left out on purpose:** scaling and elastic warps. The scans are only rigidly registered to MNI (`adni_bank.py`),
  so head size and local shape are anatomy, which FreeSurfer's table measures. Changing them in one view would give
  the two views different anatomy, and the InfoNCE would learn to ignore it. Random crops are left out for a similar
  reason: they remove anatomy from one view. The strong arm's large moves already push some brain edge out of the box
  (described below).
- **Runs** on V100-32GB, as E512's did (stage 251's six jobs all logged `Tesla V100-SXM2-32GB`). Run names
  `adni_n4_96_codebatch_predict0_c512_20k_aeenc_aug{mod,str}_s{seed}`.

#### Readings

- **Reference: E512** (stage 251's exports, seeds 42, 1, 2), the same network, loss, pipeline, steps and GPU type.
- **Memorisation:** stage 188's measure as stage 260 S read it: stage 222's copy of `memorisation.py` (ae0cecd5ed06)
  unchanged, each 512-unit code entering as its top 20 principal components fitted on the training people, so that
  stage 188's simulation (20-unit codes at this n) still sets d* = .027. 1,121 training people; 431 new (validation
  and test).
- **Seed agreement a:** stage 260 S's top-20 a: stage 222's copy of `seed_stability.py` (daf32adad324) unchanged; each
  seed's whole code predicts each other seed's top 20 principal components (fitted on the training people), K′ over
  five folds of all 1,552 people, views averaged, the median over the six ordered pairs; intervals from 1,000 subject
  resamples (seed 184) shared by every arm.
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()` (score251.py), with the codes changed:
  the seeds' median view-averaged kernel R², averaged over the measures the image reads (192 measures of the whole
  table; 37 own parts), on the **272 held-out people** (never trained on); intervals from stage 181's subject resamples
  (seed 181), shared by every code.

#### Rules, for each arm against E512

- **Rule M (stage 188's words, the arm alone):**
  - **not memorised:** in every seed the own part's drop d < d* (.027);
  - **memorised:** in every seed d ≥ d* and the memorised share (1 − new agreement / training agreement) ≥ .5;
  - **partly:** anything else.
- **Rule B (how much less):** Δ_B = E512's median drop − the arm's median drop. Margin .08 (stage 188's simulation, as
  stages 189, 201 and 205 used it).
  - **less memorisation:** Δ_B ≥ .08; **no difference:** |Δ_B| < .08; **more:** Δ_B ≤ −.08.
- **Rule A (anatomy cost), on each table (whole and own), held out:** Δ_A = M(arm) − M(E512), paired resamples.
  Stage 187's margins.
  - **costs anatomy:** Δ_A ≤ −.03 with its interval below 0;
  - **gains anatomy:** Δ_A ≥ .03 with its interval above 0;
  - **level:** |Δ_A| ≤ .01 with its interval inside ±.03;
  - **unresolved:** anything else.
- **Rule S (seed agreement cost):** D = a(arm) − a(E512). Margin .03 (stage 184's null at n = 1,552 with three seeds
  per arm).
  - **agrees less:** D ≤ −.03 with its interval below 0; **agrees more:** D ≥ .03 with its interval above 0;
    **no different:** |D| < .03; **unresolved:** anything else.
- **Reading per arm (fixed before results; the user's choice, "Below noise, no cost"):**
  - **Sufficient:** rule M "not memorised"; rule A not "costs anatomy" on either table; rule S not "agrees less"; and
    no unresolved cost whose point is at or below −.03 (rule A on either table, or rule S).
  - **Prevents memorisation, at a cost:** "not memorised", with rule A "costs anatomy" on a table or rule S "agrees
    less". The cost is named.
  - **Prevents memorisation, cost unresolved:** "not memorised", no cost word, but an unresolved cost whose point is at
    or below −.03.
  - **Reduces it, not enough:** not "not memorised", with rule B "less memorisation". Its costs are named.
  - **No help:** rule B "no difference" or "more".
- **The answer to the user's question:** augmentation **is sufficient** if at least one arm reads "sufficient". If an
  arm prevents memorisation only at a cost, the answer is "it can prevent memorisation, at that cost". If neither arm
  reaches "not memorised", **augmentation is not sufficient**, and how far each arm got (rule B and its drops) is
  reported with its costs.

#### Gates (if R or T fails, nothing is read; if L fails for a seed, that seed is dropped and gate T reapplied)

- **R_M:** E512's own-part drops, recomputed in this job, equal stage 260 S's: .466824, .489592, .439119 (seeds 42,
  1, 2), each within .002.
- **R_S:** E512's median top-20 a equals stage 260 S's .917144 within .002.
- **R_A:** E512's held-out M equals stage 251's: .227639 (whole) and .187444 (own), each within .002.
- **A (stage 188's):** ae512's own part (stage 175) drops by d* or more in at most one seed (stage 260 S: .017, .008,
  .006); otherwise rule M reads "unresolved".
- **T:** at least two seeds per arm trained to step 20,000 and exported, every export holding the same people in the
  same order as E512's. With two seeds, the reading says so.
- **L (trained):** for every seed, the training InfoNCE's 50-step average at step 20,000 is at most half its step-50
  value (stage 222's L1; E512: 1.80–2.49 → .004–.005).

#### Plain explanations, named before the results

- **The code is simply fitted less.** Stronger augmentation makes the training InfoNCE harder, so the code may be
  coarser and memorise less for that reason alone. Rule A reads the anatomy directly, and rule S the agreement.
  Described: each run's training InfoNCE and top-1 among training and new people at step 20,000, and each code's
  participation ratio.
- **Large moves undo the encoder's strength.** E512's network carried stage 251's anatomy gain because it keeps the
  map's layout (flatten, then one linear map). Moves of 8 voxels and 15° push the linear map towards ignoring layout.
  That would show as an anatomy cost in the strong arm and not, or less, in the moderate one.
- **Brain edge leaves the box.** At 96³ voxels the brain nearly fills the box from front to back, so large moves
  push its edge out in one view. Described: the mean share of brain voxels moved out of the box under each arm's
  moves, on 64 training scans (an aggregate, computed on the cluster).
- **The residual channel takes the intensity change hard** (added 18 Dec about 17:40, from the build's picture on
  synthetic scans, before any run). The residual removes the training mean and 16 PCA directions, which do not hold
  smooth brightness changes, and is then scaled up (×1/.20 on the synthetic bank). So in the strong arm the
  recomputed residual is dominated by the brightness field and gamma (`augment_examples.png`). An anatomy cost in the
  strong arm may come from the residual channel rather than the scan. Described: ADNI's residual scales (each run's
  log), beside the synthetic .20 / .24.
- **Equal steps, not equal convergence.** Under heavier augmentation the code may still be learning at step 20,000,
  and memorisation may grow later. Described: each arm's step-10,000 export, its drop beside E512's step-10,000 drop.
- **Top 20 components, a 20-unit null.** As in stage 260 S, so d* applies; the participation ratios are described
  beside rule M.
- **Seed noise:** three seeds per arm; the margins and d* come from simulations at this n (stages 184 and 188).
- **The GPU:** E512 and both arms train on V100-32GB. A job on another GPU is described and does not enter the rules.

#### Described (no rule)

- Every seed's own-part training and new agreement, drop and memorised share; the whole code's and shared part's
  drops; the cross-seed share.
- M on all 982 people with FreeSurfer anchors, and every seed's held-out M; both tables.
- Cross-arm agreement: E512's seeds predict each arm's top 20, and each arm's E512's.
- Each run's step-20,000 log lines (training InfoNCE, top-1 among training and new people, held-out InfoNCE) and its
  GPU.
- The step-10,000 exports: drop and held-out M.
- The share of brain voxels the moves push out of the box (above).

#### Expectation (before results, low confidence)

- Moderate: rule B "less memorisation" (median drop about .30), rule M "memorised" or "partly"; anatomy level;
  agreement no different. "Reduces it, not enough".
- Strong: rule B "less memorisation" (median drop about .20), rule M "partly"; anatomy costs on the whole table
  (large moves against a layout-keeping network) or unresolved; agreement no different.
- So: **augmentation is not sufficient.** Reasons: i-Mix, which rewrites one view far more than any of these
  augmentations, still left C's drop at .05–.09; 2.5 times as many people left .15–.18; and E512's training InfoNCE
  falls to .005, so the network has room to fit harder pairs too.

#### To build (as written before the build)

- `warm.py`: a copy of stage 228's trainer (9a37181e57fe) with `--aug-gamma`, `--aug-bias`, `--aug-blur` and
  `--aug-noise`, and the residual recomputed when any is on. With these flags off, it trains exactly as stage 228's
  copy does.
- `augment266.py` (the augmentation, torch, importable by the trainer and the tests) and `test_augment266.py`: each
  step on known inputs; outside the brain stays 0; the brain is z-scored after; the two views get different draws;
  the residual recomputed from a clean scan equals the bank's stored residual within its float16 rounding.
- `check_copy266.py`: on the synthetic stand-in bank (stage 251's), with every new flag off, the copy's weights after
  some steps equal stage 228's copy's bitwise, under E512's flags; with the flags on, the run trains, the views get
  different draws, and the export reads clean scans.
- `score266.py` (cluster scoring and PC rules): stage 260 S's memorisation and agreement and stage 251's `anatomy()`,
  the arms added; the gates; `test_score266.py`.
- `job_train.sh`, `submit_s266.sh`, `wait_s266.sh`, `job_s266_score.sh`, adapted from stage 251's. V100 jobs ask for 8
  CPU cores (16-core requests fill a V100 node's cores before its GPUs, 17 Dec).
- A picture of the augmentation on synthetic stand-in scans (never an ADNI person's) for the user to see the
  strengths before submitting.
- **Checked before submission:** the tests; the copy check; a short run of both arms on the stand-in bank that
  exports; a dry run of the submission.

#### Runs as

- Six V100-32GB training jobs (about 11 hours each; E512 took about 10.5), then one CPU scoring job. Only aggregates
  come back. Each submission needs the user's OK.

#### Built (18 Dec 17:44, before any run)

- Files (sha256 prefixes): `warm.py` b5692ff4cf3c (stage 228's copy 9a37181e57fe plus the four `--aug-*` flags, their
  checks, the augmenter's set-up and one hook before `jitter()`), `augment266.py` 59a3c048bfe7, `test_augment266.py`
  60bfe032f579, `check_copy266.py` b1c9c57354b3, `score266.py` c57325a723a6, `test_score266.py` dfc169c0400e,
  `job_train.sh` d9b08b318356, `job_s266_score.sh` ab7aa664f60c, `submit_s266.sh` 210b29d2d9aa, `wait_s266.sh`
  67007d4ebc62, `augment_picture266.py` ae734a211ebf.
- **How the build meets the rules, and one detail they left open.** The residual's population mask and scale are read
  off the bank's stored training residuals (the voxels the first 16 rows leave non-zero; the least-squares ratio), so
  the recomputation matches the stored residuals at any bank size. The trainer refuses to start unless 16 clean
  training scans per view give back their stored residuals within float16 rounding (|difference| ≤ .001 × |stored| +
  .0001), and the job refuses to export a run whose log lacks that passing line. The intensity draws come from their own
  torch generator (seed + 266).
- **`test_augment266.py`: 14 tests pass** (3 s): with every setting off the output is the z-scored input; outside the
  brain stays 0 and the brain is z-scored after every setting; each row (and each view of one person) gets its own
  draw; gamma keeps the order of values; the field is smooth; blur is the identity at σ 0 and smooths; noise has its
  size (r = 1/√1.01 within .002); strong changes a scan more than moderate; the global torch random state is untouched;
  on the synthetic bank, recomputed residuals equal the stored ones on held-out rows (worst .47 of the tolerance), a
  40-row stand-in reads the same mask and scale, a wrong basis is refused, and the augmenter's residual channel is the
  new scan's.
- **`check_copy266.txt`: CHECK COPY 266 PASSES** (synthetic stand-in bank, 64 training and 32 validation subjects, 6
  steps, CPU):
  - off, with E512's flags and with the moderate arm's moves alone: largest difference from stage 228's copy 0, report
    history equal, no augmentation lines;
  - on, both arms: a passing residual line; the augmenter called once per training step (6 of 6), each call changing
    the scan; `jitter()` moved exactly the augmenter's output at every step and nothing augmented the evaluations; the
    network starts from E512's untrained weights; the flags recorded in the report; each arm differs from the same moves
    without intensity changes;
  - refused: an `--aug` flag without `--backbone ae`, and a negative value;
  - export (stage 228's export228.py and warm.py, the cluster's adni_width.py 04369a9e05ec), final and mid-run: finite
    512-unit codes equal to the trained encoders on clean scans (largest difference 0), IDs in order.
- **`test_score266.py`: 13 tests pass** (21 s): the words at their boundaries; every reading and the answer; the code
  paths equal stages 251's and 260's and the job's run names and moves; the agreement plan; gate L from log lines in the
  trainer's format; end to end on stand-in exports (made-up IDs never reach the score; memorisation as built; the real
  gates stop the stand-in; at the stand-in's own gates the rules read; one seed fails gate T for that arm only).
- **GPU:** a 20-step strong-arm run on the PC's RTX 3090 (stand-in bank) trains and passes its residual check. At ADNI's
  batch (64 rows of 2 × 96³, made-up data) the augmentation takes 33 ms (moderate) and 46 ms (strong) per step on the
  3090, against E512's 1.5 s per step, at 2.4 GiB.
- **Picture** (`augment_examples.png`, synthetic stand-in subject; the synthetic scans z-scored first, since that bank
  is not z-scored as ADNI's is): see the plain explanation on the residual channel above.
- **Dry run passes** (`DRY=1 submit_s266.sh`, 17:43): the tests; `check_copy266.txt` for these files; the cluster's
  stage 228 trainer and export, root `warm.py`, `adni_width.py`, `seeds260.py`, stage 222's measures, `score251.py`,
  `code_audit.py`, `reference/flags.txt` and stage 187's modules are the expected files; no `stage90/warm.py` and no
  `reference/` in stage 228 or 266; every input present (the bank's basis files and stored residuals, E512's exports and
  logs, ae512, the anchors); no stage 266 run, folder or job; Run:ai logged in. It prints six submissions (V100, 8
  cores, the A100 nodes and h1–h3 excluded).
- Submission needs the user's OK (`submit_s266.sh` from the repo root).
- **Submitted** 18 Dec 20:48 (the user: "Submit it", answering "Submit the six V100 training jobs … to Run:ai, with the
  watcher that then submits one CPU scoring job?"): `burden-s266-{m,s}-s{42,1,2}`. The submission rechecked everything
  the dry run did. `wait_s266.sh` (PID 2951299, log `causal/stage266/wait.log`) submits `burden-s266-score` when the six
  are done, copies the aggregates back and writes `rules.txt` and `rules.json`.
- **Started** 20:49, all six on V100-SXM2-32GB. On ADNI the residual check passes in every job. Population mask 187,091
  voxels; scales T1 .600034, FLAIR .658837; clean training rows against the stored residuals, worst T1 .00195 (.468 of
  the tolerance), FLAIR .00376 (.472). Step 0 matches E512's untrained start per seed (val top-1 .871 / .895 / .916 for
  s1 / s2 / s42). Training runs at 2.27–2.37 s per step, so about 13 h to step 20,000 plus the exports.

#### Read (19 Dec 08:05; `rules.txt`, `rules.json`, `score.json`, `edges.json`, `finals.txt`)

- **Ran:** six V100 jobs 18 Dec 20:49 to 19 Dec 05:58–07:28, then `burden-s266-score` (CPU) 07:33–07:48, all on dgx1-a.
  The Run:ai pods table shows one pod per job, all Succeeded. No retry, eviction or move appears in the events, so no
  run restarted. 1,552 people (1,121 training, 431 new); no export missing.
- **Gates all pass.** R_M .466824 / .489592 / .439119 and R_S .917144 are exact, R_A .227639 / .187444 exact, gate A
  passes (ae512 .017 / .008 / .006). Gate L: training InfoNCE moderate 5.03–5.50 → .007–.009 and strong 7.06–7.09 →
  .029–.031. Gate T: three seeds per arm.
- **Moderate (EM): reduces it, not enough.**
  - Rule M memorised: own-part drops .267 / .277 / .281 (s42 / s1 / s2), shares .82 / .85 / .78.
  - Rule B: Δ_B = .467 − .277 = +.190, less memorisation.
  - Rule A held out: level on both tables (whole −.0099 [−.0269, +.0064], own −.0081 [−.0241, +.0061]).
  - Rule S: no different (D +.021 [+.019, +.025]; a .938 against .917).
- **Strong (ES): reduces it, not enough.**
  - Rule M memorised: drops .129 / .169 / .129, shares .80 / .88 / .72. Every seed is still 4.8–6.3 times d*.
  - Rule B: Δ_B = .467 − .129 = +.337, less memorisation.
  - Rule A held out: unresolved on both tables (whole −.0151 [−.0310, +.0029], own −.0204 [−.0404, −.0020]). Neither
    point reaches −.03, but the own table's interval lies below zero.
  - Rule S: no different (D +.017 [+.014, +.021]).
- **Answer: augmentation is not sufficient.** Neither arm reaches "not memorised". The moderate arm removes about 40%
  of E512's own-part drop at no measurable cost. The strong arm removes about 70% and loses some anatomy (own table
  −.020, unresolved). As expected before results, except that the strong arm's drop (median .129) went lower than the
  expected .20, and the rule read "memorised", not "partly".
- **What changed, in plain terms (described).** Augmentation shrinks each seed's own part rather than making it
  general. On training people the own part's T1–FLAIR agreement falls .55–.56 (E512) → .33–.36 (EM) → .16–.19 (ES).
  The memorised share of what is left stays .72–.88 in every seed of every arm. The codes also narrow: participation
  ratio 74–81 → 45–47 → 27–28 (of 512 units). The cross-seed share rises (.78–.81 → .86–.88 → .89–.90), and so does
  a, by less than the margin. What the seeds share is memorised less but not removed: shared-part drop E512
  .25–.26 → EM .14 → ES .13–.14, against ae512's −.01 to +.01. The whole code's agreement on new people rises
  .56–.60 → .67–.68 → .70–.73, so augmentation does help the code carry over to new people.
- **The named plain explanations.**
  - **Fitted less:** partly. Every arm still matches training pairs almost perfectly (top-1 among training people
    .99–1.00; training InfoNCE .007–.009 moderate, .03 strong, against E512's .004–.005). Held-out InfoNCE falls from
    .18–.19 to .10–.12, so the network does not fit the task worse. It fits it with fewer directions (participation
    ratio above).
  - **Large moves undo the encoder's strength:** consistent with the strong arm only. Its held-out M is lower on both
    tables, and the moderate arm's is level. ES's code predicts E512's top 20 at .759 (median of 9 pairs), against
    .834 for EM's. So ES keeps less of E512's main directions.
  - **Brain edge leaves the box:** no. Mean share of brain voxels moved out: E512 0, EM ≤ .0001, ES .0002 (T1) and
    .0008 (FLAIR); worst of 256 draws .014.
  - **Residual channel:** smaller on ADNI than on the synthetic picture. ADNI's residual scales are .600 (T1) and
    .659 (FLAIR), so the residual is scaled up about 1.6 times, not 4–5 times (.20 / .24 synthetic). An intensity
    effect is not excluded. Nothing here separates it from the moves, since each arm changes both together.
  - **Equal steps:** the drop grows from step 10,000 to 20,000 in every arm. E512 .340–.394 → .439–.490; EM
    .166–.213 → .267–.281; ES .087–.112 → .129–.169. Stopping early plus strong augmentation (ES at 10k) still
    leaves 3.2–4.1 times d*. Against E512 at 10k it costs held-out M: whole −.025 [−.040, −.008], own −.027
    [−.050, −.006], both intervals below zero.
- **Described, no rule.** M on all 982 anchored people:
  - whole: E512 .2313, EM .2255, ES .2234;
  - own: E512 .2161, EM .2090, ES .2012.
- **What is not shown.**
  - No intermediate strength was run, and none stronger.
  - The moves and the intensity changes were not separated.
  - Gamma, field and noise were not tried one at a time.
  - Whether a stronger arm could reach d* is not measured. To get there, the own part on training people would have
    to shrink to about the size of ae512's (.01–.03), with the strong arm already costing some anatomy.
