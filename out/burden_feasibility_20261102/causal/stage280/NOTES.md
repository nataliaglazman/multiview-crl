### Stage 280: do scan only, G's coarser grid and early stopping together stop E512 memorising? (no training; claimed 20 Dec 18:21, rules written 20 Dec 18:24, before this stage's code or any of its exports; desktop session 2861382a; the user's words: "let's run scan-only, G's grid and early stopping on the adni dataset")

- **Why.**
  - Three changes to E512 (stage 251's 512-unit InfoNCE on the autoencoder's encoder) each reduced its memorisation,
    not enough:
    - **scan only** (stage 267's arm R: the residual input channel removed): median drop .467 → .305;
    - **early stopping** by the validation loss, on R (stage 272's R_stop): .305 → .180;
    - **G's coarser grid** (stage 274: on R, a 2 × 2 × 2 average to 3³ before the linear map, 1,728 → 512): .305 →
      .223, at no anatomy cost.
  - The **drop** is stage 188's memorisation measure: how much better a person's T1 and FLAIR **own parts** (the part
    of a seed's code the other seeds do not predict) agree among training people than among new people. In every seed
    under d* (.027) is **not memorised**.
  - The three were never combined. Stage 274's G runs kept a checkpoint every 2,000 steps and logged their validation
    loss at the same steps, so early stopping on G needs only exports and scoring, as stage 272 did for R.
- **Known before these rules:** every result in HANDOFF and the stage notes by 20 Dec 18:20, stage 274's included, and
  G's logged validation curve (its runs' `report.json`, read on the cluster at 18:23; aggregates, four decimals):

  | G's held-out InfoNCE on the 275 validation people | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 | 14,000 | 16,000 | 18,000 | 20,000 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | seed 42 | .0899 | .0735 | .0585 | .0525 | .0487 | .0700 | .0449 | .0438 | .0427 | **.0419** |
  | seed 1 | .0895 | .0679 | .0592 | .0544 | .0518 | .0473 | .0506 | **.0437** | .0457 | .0453 |
  | seed 2 | .0874 | .0691 | .0596 | .0531 | .0491 | .0470 | .0468 | .0441 | **.0436** | .0440 |

  - So the stopping rule below picks **20,000 steps for seed 42, 16,000 for seed 1 and 18,000 for seed 2**. G's
    validation loss keeps falling almost to the end; R's was flat from about 4,000 steps (stage 272) and E512's rose
    after 6,000 (stage 267). So the rule stops G late.
  - G's drops at steps 10,000 (.119 / .108 / .122 for seeds 42 / 1 / 2) and 20,000 (.213 / .231 / .223) are known.
    Seed 42 stops at 20,000, so its stopping point's drop (.213) is known; seeds 1's and 2's (16,000, 18,000) are not.
  - R's trajectory (stage 272, described there): median drop .047 at 2,000 steps, .076 at 4,000, .093 at 6,000, .136
    at 8,000, .123 at 10,000, .106 at 12,000, .213 at 14,000, .198 at 16,000, .305 at 18,000 and 20,000. G's other
    checkpoints are not known.

#### The arm

- **G's runs** are stage 274's: `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_grid3_s{42,1,2}`, stage 267
  R's job (the scan alone) with `--readout grid3`, 20,000 steps, a checkpoint every 2,000 steps. Nothing is trained.
- **Exports:** all ten checkpoints per seed (2,000 to 20,000 steps), on clean scans, with stage 274's export
  (`export274.py` 9be5c7821dcb: stage 228's export, unchanged but for importing stage 274's `warm.py`, whose loader
  builds the grid readout), in one CPU job. Each checkpoint is exported from a folder holding the run's report and a
  link to that checkpoint as `model.pt`, as stage 272's job did; the export's recorded step must be the checkpoint's.
  Steps 10,000 and 20,000 are exported again too, so the whole trajectory comes from one job and one device; gate R_G
  checks them against stage 274's.
- **The stopping point** of a seed: stage 267's rule, unchanged, as stage 272 used it. Among its checkpoints (2,000 to
  20,000, every 2,000), the one with the lowest held-out loss in the trainer's evaluation, the earlier one on a tie.
  The held-out loss is the training InfoNCE on consecutive batches of 32 of the 275 validation people's clean codes,
  read from the run's `report.json`. The pick uses no test person and no label.
- **G_stop** is each seed's code at its stopping point; **G20** is its code at step 20,000.
- **R_stop** is stage 272's (stage 267's R at 8,000 / 16,000 / 8,000 steps for seeds 42 / 1 / 2; stage 272's
  exports), scored again here.

#### Readings (stage 267's measures and words, unchanged)

- **Memorisation:** stage 188's measure as stages 260 S, 266, 267, 272 and 274 read it: stage 222's `memorisation.py`
  (ae0cecd5ed06) on each 512-unit code's top 20 principal components fitted on the training people (d* = .027); each
  seed's own part against the other seeds of its own side (G_stop and R_stop: the other seeds' stopping points). 1,121
  training people; 431 new (275 validation and 156 test).
- **Seed agreement a:** stage 260 S's top-20 a (stage 222's `seed_stability.py`, daf32adad324).
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`: the seeds' median view-averaged kernel
  R², averaged over the measures the image reads (whole table; own parts), on the 272 held-out people.
- **Three readings of G_stop, each with stage 267's rules M, B, A and S and its reading words:**
  1. **Against E512** (stage 251's exports): **the three levers together.** The answer: "scan only with the coarser
     grid and early stopping is sufficient / prevents it, at a cost / prevents it, cost unresolved / reduces it, not
     enough / is no help".
  2. **Against R_stop** (stage 272's, scan only with early stopping): **the grid added to the other two.** The answer:
     "the coarser grid on scan only with early stopping is sufficient / …", in the same words.
  3. **Against G20** (the same runs at step 20,000, paired): **early stopping added to scan only with the grid.** The
     answer: "early stopping on scan only with the coarser grid is sufficient / …", in the same words. If every read
     seed stops at step 20,000, it reads **does not stop early** and its rules are not read.

#### Rules (stage 267's, unchanged; the reference is E512, R_stop or G20 by reading)

- **Rule M (G_stop alone):** **not memorised:** in every seed d < d* (.027); **memorised:** in every seed d ≥ d* and
  the memorised share (1 − new agreement / training agreement) ≥ .5; **partly:** anything else.
- **Rule B:** Δ_B = the reference's median drop − G_stop's median drop; margin .08. **less memorisation:** Δ_B ≥ .08;
  **no difference:** |Δ_B| < .08; **more memorisation:** Δ_B ≤ −.08.
- **Rule A (anatomy), each table (whole, own), held out:** Δ_A = M(G_stop) − M(reference), paired resamples.
  **costs anatomy:** Δ_A ≤ −.03, interval below 0; **gains anatomy:** Δ_A ≥ .03, interval above 0; **level:**
  |Δ_A| ≤ .01, interval inside ±.03; **unresolved:** anything else.
- **Rule S:** D = a(G_stop) − a(reference); margin .03. **agrees less:** D ≤ −.03, interval below 0; **agrees more:**
  D ≥ .03, interval above 0; **no different:** |D| < .03; **unresolved:** anything else.
- **Reading:** **sufficient:** "not memorised", rule A not "costs anatomy" on either table, rule S not "agrees less",
  and no unresolved cost whose point is at or below −.03; **prevents memorisation, at a cost:** "not memorised" with
  a cost word (named); **prevents memorisation, cost unresolved:** "not memorised", no cost word, an unresolved cost at
  or below −.03; **reduces it, not enough:** not "not memorised", rule B "less memorisation" (costs named); **no
  help:** rule B "no difference" or "more memorisation".

#### Gates (if R_M, R_S, R_A, R_G, R_272 or T fails, nothing is read)

- **R_M, R_S, R_A (stage 267's):** E512's own-part drops equal stage 260 S's (.466824, .489592, .439119), its median
  top-20 a equals .917144 and its held-out M equals stage 251's (.227639 whole, .187444 own), each within .002.
- **R_G (the re-exports):** G's step-20,000 and step-10,000 codes exported here give stage 274's drops for G (.212754,
  .231084, .223076) and G_10k (.118569, .107559, .121629), G20's held-out M is stage 274's G's (.277074 whole,
  .233097 own) and its median top-20 a is stage 274's (.966794), each within .002.
- **R_272 (R_stop scored again):** R_stop's own-part drops are stage 272's (.179809, .234971, .113000), its held-out M
  is stage 272's (.280704 whole, .232381 own) and its median top-20 a is stage 272's (.968716), each within .002.
- **A (stage 188's):** ae512's own part (stage 175) drops by d* or more in at most one seed; otherwise rule M reads
  "unresolved".
- **T:** a seed counts if its validation curve holds all eleven evaluations (0 to 20,000, every 2,000, finite) and all
  ten checkpoints are exported, each export holding E512's people in E512's order and recording its checkpoint's
  step. At least two seeds; with two, the readings say so.
- **P (the pick):** the stopping points the cluster scored are the ones the rule gives from the curves in `score.json`,
  re-derived on the PC; the curve files copied back equal those curves; the log's three-decimal losses agree with
  them.
- G's runs passed stage 274's gate L (the training InfoNCE fell from 3.2–3.9 to .007).

#### Plain explanations, named before the results

- **G's validation loss does not turn up.** The rule stops where it is lowest, which for G is at 16,000–20,000 steps.
  So G_stop is "G at about 16,000–20,000 steps", and reading 3 may well say early stopping adds nothing. Early
  stopping here means this rule, stage 267's, unchanged. A fixed earlier step is another lever ("train less"): the
  trajectory describes it, but no rule reads it, since a step chosen now would be chosen knowing stage 272's R
  trajectory and G's step-10,000 drops.
- **A flat end picks by noise.** From 14,000 steps G's validation losses differ in the third decimal (.0419–.0506), so
  which late checkpoint a seed stops at is close to chance.
- **Seed 42's stop is its step 20,000,** whose drop (.213) is known. In reading 3 seed 42 is compared with itself;
  seeds 1 and 2 with their own step 20,000.
- **Seeds at different steps.** Each own part is read against codes from other steps, as K_stop's and R_stop's were.
- **Neighbouring checkpoints swing.** In stage 272, R's median drop was .213 / .198 / .305 at 14,000 / 16,000 / 18,000
  steps. Described: every checkpoint's drops.
- **Rerun noise.** Readings 1 and 2 compare different runs: in stage 267 a rerun of E512 moved the median drop by .083,
  about rule B's margin. Reading 3 compares checkpoints of the same runs.
- **Less training.** An earlier code is narrower and may memorise less for that reason alone. Rule A reads the
  anatomy; each code's participation ratio is described.
- **The pick uses the validation people,** who are 275 of the 431 new people in the memorisation measure and part of
  the 272 held-out people in M. Described: G_stop's and G20's drops with the 156 test people alone (no d* at that n).
- **The device.** The exports run on CPU, stage 274's on GPU: the same weights, rounding apart. Gate R_G.

#### Described (no rule)

- Every seed's own-part training and new agreement, drop and memorised share; the whole code's drops.
- **G's trajectory**, at every 2,000 steps from 2,000 to 20,000: each seed's drop and the step's rule M word, held-out
  M on both tables, a, participation ratio; the validation curves; each seed's stopping point; the earliest step, if
  any, at which every seed's drop is under d*, with its M. Stage 272's R trajectory is quoted beside it, not scored
  again.
- The largest difference between the re-exported step-10,000 and step-20,000 codes and stage 274's exports of them.
- Cross-arm agreement: E512's seeds predict G_stop's top 20, and G_stop's E512's.
- M on all 982 people with FreeSurfer anchors, both tables, every code.

#### Expectation (before results, low confidence)

- **Stopping points** 20,000 / 16,000 / 18,000 (from the curves above).
- **G_stop's median drop about .18–.23:** seed 42's is .213 (known); seeds 1 and 2 stop 2,000–4,000 steps before the
  end, between their step-10,000 and step-20,000 drops and nearer the latter. Rule M "memorised".
- **Reading 1 (against E512): reduces it, not enough,** with gains: anatomy on both tables (G at 20,000 reads .277 /
  .233 held out against E512's .228 / .187) and agreement (.967 against .917).
- **Reading 2 (against R_stop's .180): no help** (no difference in memorisation); anatomy level; agreement no
  different.
- **Reading 3 (against G20): no help** (Δ_B under .08); anatomy level.
- **Trajectory:** G's drop at 2,000 steps about .03–.06, like R's .047; probably no step with every seed under d*.
- So the three together memorise about as much as scan only with early stopping: the grid and early stopping do not
  add up, because with the grid the validation loss keeps falling and the rule stops late.

#### To build

- `score280.py` (cluster scoring and PC rules; stage 272's scorer adapted: sides E512, G at each checkpoint, G_stop,
  R_stop from stage 272's exports, and ae512; the stopping rule on G's curves; the three readings; gates R_G and R_272)
  and `test_score280.py`.
- `job_s280.sh` (one CPU job: G's checkpoint folders, the thirty exports with `export274.py` and their step check, the
  validation curves, the comparison with stage 274's exports, the scoring), `submit_s280.sh` (with `DRY=1`) and
  `wait_s280.sh` (stage 272's watcher).
- **Checked before submission:** the tests; a dry run of the submission.

#### Runs as

- One CPU job (16 cores): thirty exports, then the scoring. Only aggregates come back. Writes `stage280/` (the code)
  and `adni/stage280/` (checkpoint folders whose `model.pt` links to the run's checkpoint, exports, curves, scores) on
  the cluster; stage 272's and 274's folders are only read. The submission needs the user's OK.

#### Built (20 Dec, 18:33; nothing submitted)

- **Files** (sha256, first 12 characters): `score280.py` 78f72ec34a50 (stage 272's scorer adapted: sides E512, G at each
  checkpoint, G_stop, R_stop from stage 272's exports, and ae512; the three readings; gates R_G and R_272),
  `test_score280.py` d6c905cbd8c9, `job_s280.sh` 19bd540a5836, `submit_s280.sh` a2e5ab30dda8, `wait_s280.sh`
  99493cd5aa5c.
- **Tests: 27 pass** (about 40 s). The rule words, the reading, the answer words, the margins and gates R_M, R_S, R_A
  equal stages 272's and 267's on a grid of inputs; so does the stopping rule. The four-decimal curves above give
  20,000 / 16,000 / 18,000. Stage 274's copied-back `finals.txt` parses to eleven evaluations per G seed, each within
  the log's rounding of those curves (seed 2's 16,000, 18,000 and 20,000 all print .044; the job reads the full
  precision). The paths match stages 251, 260, 272 and 274 and the job; the job names this scorer's checksum. Gates
  R_G's and R_272's constants equal stage 274's and 272's `score.json` to six decimals, and R_stop's steps are stage
  272's stopping points. End to end on stand-in exports: the three readings at the stand-in's own gates (a whole-table
  cost named in reading 3 only, an own-table gain in reading 2); the real gates refuse the stand-in, and so do gate R_G
  alone and gate R_272 alone; an R_stop export recording another step fails gate R_272; one seed fails gate T; a wrong
  export step or a wrong pick drops that seed; a curve still falling at 20,000 reads "does not stop early" in reading
  3 only.
- **Dry run** (`DRY=1 bash submit_s280.sh`, 18:32): every check passes: the tests; the job names `score280.py`; the
  cluster's stage 274 `warm.py` (e881358e74d9) and `export274.py` (9be5c7821dcb), the root `warm.py`, `adni_width.py`,
  the measures, `code_audit.py` and `stage187/` are the expected ones; G's thirty checkpoints, reports and logs, stage
  274's G exports and DONE files, stage 272's three R_stop exports, E512's and ae512's exports, the bank and the
  anchors are on the cluster; no stage 280 folder exists; Run:ai is logged in and no `burden-s280` job exists.
- **Choices made in the build, as stage 272's:** each checkpoint folder's `model.pt` links to the run's checkpoint;
  a bad export is removed and made again; gate R_G needs all three seeds; the submit script submits the one job and the
  watcher only waits, copies back and reads the rules.
- **Runs as:** one CPU job, `burden-s280` (16 cores requested, 32 at most, 64–128 GB), about 1.5–2 hours: thirty
  exports of about 85 s each, then about 40 minutes of scoring (stage 272's job took 1 h 17 min).

#### Submitted (20 Dec 18:35, on the user's "Submit it")

- `submit_s280.sh` passed every check again (the tests; the checksums; the inputs; no stage 280 folder; Run:ai logged
  in, no `burden-s280` job), copied `job_s280.sh` and `score280.py` (checksums equal) and submitted `burden-s280`
  (CPU). The watcher `wait_s280.sh` runs under `setsid` (PID 4065419, in `wait.pid`; log `wait.log`).
- **First check (18:39):** running since 18:36:17 (one pod), the export importing stage 274's `warm.py` on CPU. Seed
  42's curve holds all eleven evaluations, its lowest held-out loss at step 20,000, as the curves above say. The first
  export took 107 s and recorded its step (the job's check), so the thirty exports should end about 19:30 and the
  scoring about 20:15.

#### Repair (20 Dec, 20:40): four of this stage's files were overwritten on the PC

- **What happened.** At 18:37 Codex's deploy script on the Mac copied its own files into this folder by `scp`. It
  still numbered its freezing test 280 then; it is now stage 282, in `causal/stage282/`. Four of this stage's files
  were overwritten: `NOTES.md`, `score280.py`, `submit_s280.sh` and `wait_s280.sh`. The 18:39 "Submitted" section
  above was appended to Codex's NOTES by mistake.
- **The job was not affected.** It ran the cluster's copies of `job_s280.sh` (19bd540a5836) and `score280.py`
  (78f72ec34a50), made at submission, and logged that checksum.
- **The watcher was.** Bash reads a script as it runs. After the overwrite the watcher's loop, already read, ran on
  and saw "stage 280 DONE" at 20:33; then it read the end of Codex's file and stopped with a syntax error, before
  copying anything back.
- **Repair.** The four files were rebuilt from this session's transcript (the 18:24 rules; the 18:32 commands that
  wrote the submit script and made the watcher from stage 272's; the 18:33 and 18:39 additions) and, for
  `score280.py`, from the cluster's copy. Their checksums equal those recorded at 18:33 ("Built" above). Codex's
  fifteen files were moved unchanged to `codex_copy_1837/`, with a README. During the rebuild one replayed command
  still began with a `cd` to this folder and appended the 18:33 "Built" section to Codex's NOTES copy; it was cut back
  to its 18:39 bytes (7,254) at once.
- **Collected.** The restored watcher was run again at 20:40, from memory (`bash -c "$(cat wait_s280.sh)"`, so a
  change to the file cannot stop it; log `wait_rerun.log`; the first run's log `wait.log` is kept). It copied back the
  aggregates, each checked for subject IDs, and read the rules at 20:42 with the scorer written before the results.

#### Results (20 Dec 20:42; `rules.txt`, `rules.json`, `score.json`, `finals.txt`; read by the rules above, unchanged)

- **Run.** One CPU job, 18:36–20:32: thirty exports (107–126 s each, done 19:39), then 53 minutes of scoring.
- **Every gate passes.** P: each seed's stop is the rule's (20,000 / 16,000 / 18,000), and the log agrees. T: all
  three seeds. R_M, R_S, R_A: E512 exactly as stage 260 S and stage 251 scored it. R_G: the CPU re-exports give stage
  274's G and G_10k drops, M and a to six decimals (largest code difference 5.2e-07). R_272: R_stop exactly as stage
  272 scored it. A: ae512 not memorised (median drop .008).
- **The answers:**
  1. **Against E512: scan only with the coarser grid and early stopping reduces it, not enough.** G_stop is memorised
     in every seed: drops .231 / .217 / .256 (seeds 42 / 1 / 2), median .231 against E512's .467 (Δ_B +.236). It
     gains anatomy (held-out M .279 whole and .234 own, against .228 and .187; Δ_A +.051 and +.046) and seed
     agreement (a .968 against .917).
  2. **Against R_stop: the coarser grid on scan only with early stopping is no help.** Δ_B = .180 − .231 = −.051, no
     difference by rule B; anatomy level (Δ_A −.002 and +.001); agreement no different (.968 against .969).
  3. **Against G20: early stopping on scan only with the coarser grid is no help.** Δ_B −.008; anatomy level; agreement
     no different. The rule stops at 16,000–20,000 steps, so G_stop is nearly G at its end.
- **Seed 42's drop is .231 here, not its known .213.** Its stop is step 20,000, but its own part is read against
  seeds 1 and 2 at their stops (16,000 and 18,000), as the plain explanations said.
- **G's trajectory (described).** The median drop rises from .041 at 2,000 steps to .223 at 20,000: alike R's early
  (.041 against .047 at 2,000; .080 against .076 at 4,000), slower late (.223 against R's .305 at 20,000). No
  checkpoint has every seed under d* (.027), not even 2,000 (.052 / .039 / .041). Held-out M is level from 4,000 steps
  on (whole .276–.280); own M rises slowly (.212 at 2,000, .233–.235 at 18,000–20,000). As the drop grows, seed
  agreement falls (.985 → .967) and the participation ratio rises (21 → 42).
- **The test people alone** (156; no d* at that n): G_stop's drops .222 / .231 / .232, G20's .205 / .238 / .241, E512's
  .473 / .481 / .462. Choosing the stop with the validation people does not flatter G_stop.
- **Against the expectation:** as expected. The stops; the median drop .231, at the top of .18–.23; the three readings;
  the drop at 2,000 steps (.041, inside .03–.06); no checkpoint under d*.
- **So** the three levers together memorise about as much as scan only with early stopping (.231 against .180, within
  rule B's margin). They do not add up: with the grid the validation loss keeps falling, so the rule stops late. And
  memorisation is there from the first checkpoint, so no stopping point removes it.
