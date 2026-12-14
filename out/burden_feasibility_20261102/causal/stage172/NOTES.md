# Stage 172: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12713–12805 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 172: is stage 167's lr-for-sulcal trade a race? Does arm B, trained to 80,000 steps, hold its parcels' sulcal as well as lr, and does stage 169's dense readout give g09 its burden? (training; rules written 10 Dec 05:51, before any of its code and before any run; the user asked "Is there a way forward without the mixing batches idea?", then said "Ok let's do that. Submit when you've written.")

- **Why** (stage 167, read 10 Dec 05:31, correction 05:46):
  - Neither arm passes. A holds sulcal (14–15 of 15 entries) but not lr (3–4 of 15); B holds lr (15) but not sulcal
    (0–1).
  - B's sulcal is rising: the scorer's reads went from .00–.06 of u at 20,000 steps to .29–.42 at 40,000 (median over
    the 15 sulcal entries, per seed; held needs .70), and the training record's sulcal read rose in every seed over
    the last 10,000 steps (+.08 to +.16 per 10,000). A's lr is flat (.37–.44 → .44–.48 of u), starved by A's batches
    (lr spread .17–.19 inside them). So B may hold both if trained longer; A cannot get lr that way.
  - g09–burden, a must entry, is read at about 0 by both arms at 40,000, so training time alone cannot make a run
    pass. Stage 169's dense readout (rules 9 Dec 22:43) keeps where things lie in the parcel, which the averaged
    summary (TailCode) does not: in the supervised check the lesion's position read at R² 0 through GAP against
    .92/.89/.69 flattened.
- **Arms** (the main bank `bank_causal_nofield_fixedpos`; stage 151's `geometric` parcels, sha256 51c60fb3…; 8 units
  per parcel; seeds 166–170, stage 167's, paired by seed):
  - **B80:** stage 167's arm B unchanged (`--parcel-batches`), 80,000 steps instead of 40,000; records every 2,000;
    the step-40,000 model kept (`--keep-step 40000`, which touches no training).
  - **D80:** the same with stage 169's `--readout dense`.
  - The trainer for both is stage 169's `parcel_warm.py` (1c4cf0e35da4), copied unchanged to `causal/stage172/`;
    without `--readout dense` it reproduces stage 167's exactly with both batch kinds (stage 169's parity, 9 Dec).
    Its reports say "stage": "169", the file's origin.
- **Checks before any submission:** the copy is byte-identical to stage 169's file; stage 169's tests and stage
  167's trainer tests pass against it; a D80 smoke (seed 166, 200 steps, `--parcel-batches --readout dense`) on the
  PC's 3090 finishes, with speed and peak memory recorded, and its four exports are written; the scorer runs end to
  end on smoke exports.
- **Exports** per run, on the 1,000 test subjects: trained (80,000), at40000 (the kept model), the floor (untrained)
  and trained moved by stage 165's tag-2 shifts.
- **Entries and held:** stage 166's, unchanged: 57 entries; held = the block reads ≥ .70 of u in both views; a run
  passes at ≥ 52 of 57 held, including every burden and ventricle entry. The component baselines (64 components
  unmoved and moved, 8 unmoved) are stage 167's `score.json`'s, reused: they depend only on the bank and the parcels.
- **Rule R172 (the race: does B, trained longer, hold sulcal while keeping lr?):** B80 at 80,000, per seed, the
  sulcal entries held (of 15) and the lr entries held (of 15).
  - sulcal ≥ 12 and lr ≥ 13 in ≥ 4 of 5 seeds: **the trade was a race; B holds both**;
  - sulcal ≤ 5 in ≥ 4 of 5 seeds: **sulcal stalls in B**;
  - otherwise unresolved, with the per-seed counts.
- **Rule L172 (stage 166's rule at 80,000, each arm):** 4 or 5 of 5 runs pass: **yes**; 2 or fewer: **no**; 3:
  unresolved; marked as no evidence of training if the floors hold ≥ 50% of the entries.
- **Rule G172 (does the dense readout give g09 its burden?):** D80 at 80,000: g09–burden held in ≥ 4 of 5 runs:
  **it does**; in ≤ 1: **it does not**; otherwise unresolved.
- **Rule D172 (does the dense readout add on the whole?):** held entries, D80 minus B80 at 80,000, paired by seed:
  D80 above in ≥ 4 seeds and median ≥ +5: **adds**; below in ≥ 4 seeds and median ≤ −5: **costs**; |median| ≤ 2:
  **no difference**; otherwise unresolved.
- **Described:**
  - held per factor and seed at 40,000 and 80,000 in both arms; B80 at 40,000 beside stage 167's B at 40,000, same
    seed (the same settings, up to GPU nondeterminism);
  - each arm without g09–burden as a must entry;
  - each factor's share of u (median over its entries), g09–burden's above all, in both arms at both steps;
  - the training record's per-factor reads every 2,000 steps (sulcal and lr above all);
  - T166's tolerance reading for both arms (the dense readout keeps position, so it may tolerate the shift less);
    block width (TwoNN); the matched-width share; purity; whole-code completeness; per-parcel loss and g09's
    cross-view r.
- **Expectation** (moderate confidence for R172, low for G172 and D172): R172 "the trade was a race" (B's sulcal rose
  about .35 of u from 20,000 to 40,000 and needs about .30 more), with lr kept at 15 of 15; L172 no for B80
  (g09–burden); G172 unresolved or "does not"; D172 unresolved.
- **A risk, noted 10 Dec 05:58, before any run:** the bank has 2,000 training subjects, so by 80,000 steps each
  parcel has seen each subject about 1,280 times (640 at 40,000). Check S16 found that a fixed training set can be
  memorised late in training, lowering every read. Stage 167's reads were still rising at 40,000; the training
  record (every 2,000 steps) and the step-40,000 export will show a late fall if there is one. No rule changes.
- **Built, 10 Dec 06:15 (`causal/stage172/`); not yet submitted.**
  - `parcel_warm.py` is stage 169's file unchanged (1c4cf0e35da4). `run_tests.sh` (`test.txt`): the file is identical,
    and 34 tests pass against it: 7 of stage 172's own (`test_score.py`: the four rules at their thresholds, the
    share of u, the record's reads, `summarize`), stage 166's 13 trainer tests, stage 167's 8 and stage 169's 6.
  - **D80 smoke** (seed 166, 200 steps, `--parcel-batches --readout dense`, never run together before): exit 0,
    0.61 s/step on the 3090 (stage 167's B smoke 0.65), peak 15.0 GB; all four exports written. On the A100 (stage
    167's B: 0.44 against 0.65 s/step on the 3090) about 0.41 s/step, so about 9 h per D80 run.
  - **Scorer smoke:** `score.py` read the eight smoke exports (D80's, and B80's from stage 167's B smoke run,
    exported by this copy) and wrote the main reads; `smoke_rules.py` then ran every line of the rules text with the
    record, curves and described parts attached (stage 167's real B s166 run standing in). Numbers meaningless at 200
    steps.
  - `job.sh` (0f44f94f4d17), `submit.sh` (03af40dcd077; checks first, `DRY=1` stops after them), `wait.sh`
    (410c04d562dd; copy-back, 40 exports, `score.py score`, then `rules` into `rules.txt`), `score.py`
    (0678334488a9).
  - The smoke's scorer was stopped by hand at 06:26 during its described part (stage 166's `described_one`,
    unchanged), after the main reads and the full rules text had run, as stage 167's scorer smoke was; noted in
    `smoke.log`.
  - **06:27: `DRY=1 submit.sh` stops at runai: its token on aicheadnode has expired.** The other checks, run by
    hand read-only, pass: warm.py 69506dc92387, reference/flags.txt, the wrapper, stage145/crop_warm.py (9f5e68d281c0)
    and the 67 code files equal on both machines; no stage 172 run or log exists there. Submission waits for the
    user's `runai login`.
- **Stages 169–171, amended before any of their runs:** stage 169 as written (A's batches, 40,000) is not run;
  D80 is its readout on B's batches. If stages 170 or 171 are ever run, their reference arm is B80, in place of
  "the stage 167 arm with more held entries at 40,000"; their seeds and rules are otherwise unchanged.
- **Cost:** 10 Run:ai A100 jobs (`burden-s172-b80-sSEED`, `burden-s172-d80-sSEED`). Stage 167's B runs took about
  5 h for 40,000 steps (0.44 s/step), so B80 about 10 h each; D80 from the smoke. Copy-back, 40 exports and scoring
  on the PC (stage 167's scoring took about 2.5 h). The user has OK'd submission once these rules are written.
- **Submitted 10 Dec 09:19.** The user logged in to Run:ai on aicheadnode (it answered from 09:18) and said "done,
  submit it". `DRY=1 submit.sh` passed every check at 09:18. `submit.sh` then copied parcel_warm.py (1c4cf0e35da4),
  geo_parcels151.npz (51c60fb303c7) and job.sh (0f44f94f4d17) into the cluster's `stage172/`, checked their checksums
  and created `burden-s172-{b80,d80}-s{166..170}`. By 09:20, B80 seeds 166–169 were training. Their logs show the
  tail readout, `--keep-step 40000 --parcel-batches`, warm.py 69506dc92387 and parcels 51c60fb303c7. B80 seed 170
  and the five D80 jobs were waiting for A100s. `wait.sh` (PID 1038914, log `causal/stage172/wait.log`) watches; it
  copies back, exports and scores into `rules.txt`.

- **Early read of B80, started 10 Dec 12:33 (the user's OK to export B80's runs as they finish; rules unchanged).**
  R172 and B80's L172 need only B80's five runs. `early_b80.sh` (5d919e8ff185, log `early_b80.log`) polls the
  cluster and copies each finished B80 run back, under a temporary name and then moved, so `wait.sh` never meets a
  partial run. It exports each run on the PC as `wait.sh` would, then scores B80 alone with `early_b80.py`
  (a1c1bbe95648): score.py's code unchanged, with ARMS = ("b80",) and no described part, written to
  `score_b80.json` and `early_b80.txt`. `wait.sh` skips the runs and exports already here. Its full scoring of all
  ten runs is the record; where the two differ, the full scoring stands. The B80 exports at 40,000 are also stage
  171's reference.
- **Interim look at the training records, 10 Dec 18:34, before any scoring (described only; no rule changes).** The
  record is the trainer's ridge R² of the full factor, lower view, median over the factor's entry parcels. It is not
  the rules' kernel read of each factor's own part against u.
  - **B80, seeds 166–169 at 74,000 and seed 170 at 66,000:**
    - sulcal rose from .22–.43 at 40,000 to .51–.68 at 60,000, and since then has levelled at .60–.69;
    - lr stayed at .85–.89 throughout;
    - g09's burden read is .59–.64;
    - no late fall so far.
  - **D80, seed 166 at 66,000:**
    - its reads were already high at 20,000: lr .90, sulcal .76, temporal .89, g09 burden .77;
    - since 40,000 they have fallen: lr .89 → .74, temporal .84 → .72, brain .94 → .88, sulcal .76 → .70. g09's
      burden read (.75) and burden (.72) held.
    - This is the late fall the 05:58 risk note named, here in the dense arm. The rules are read at 80,000 as written;
      the at40000 export shows the 40,000-step state beside them.
- **A described check of D80 seed 166, set up 10 Dec 18:56, before its run finished.** The user asked for it
  ("can we do this") after the 18:34 look; the rules are unchanged, and D80's other seeds run as written. When seed
  166 logs DONE, `early_d80_s166.sh` (0adb3eaf5001, log `early_d80_s166.log`) does three things:
  - copies the run back, as `wait.sh` would;
  - exports its four sets;
  - reads seed 166 at 40,000 and 80,000 with `d80_s166_score.py` (f05234ae846d), into `d80_s166.json` and `d80_s166.txt`.

  The reads are score.py's, unchanged: no described part, and B80 seed 166 beside it once `early_b80.sh` has
  exported that run. It asks whether the training record's fall after 40,000 is a fall in the rules' own-part reads,
  and whether g09 holds burden's own part at 40,000. No rule is read from one seed; the full scoring is the record.
- **The seed-166 check, read 10 Dec 20:16 (`d80_s166.txt`; described, one seed, no rule read):**
  - **D80 seed 166 holds 57 of 57 at 40,000 and 57 of 57 at 80,000, with every must entry, so it passes both
    times.** g09–burden's share of u is .89 at 40,000 and .86 at 80,000. Each factor's median share is 1.01–1.80
    at both steps, falling by at most .07. The training record's fall after 40,000 (18:34; the trainer's linear read
    of the full factor) therefore does not show in the rules' kernel reads of each factor's own part. That fall is
    most likely the code turning more non-linear, not content lost.
  - **B80 seed 166 holds 36 at 40,000 (stage 167's B at seed 166: 36) and 54 at 80,000.**
    - Sulcal went from 0 to 14 of 15, and lr stayed at 15 of 15. This seed meets R172's per-seed bar for "a race".
    - g09–ventricle is held at 80,000 (share .66 → .78).
    - g09–burden is not held (share .03 → .06), so the run fails only on it.
  - Checked first: every crop zeroes the voxels outside its parcel before the backbone (`cut`), and the dense readout
    zeroes the cells the parcel does not reach. So g09's burden read comes from g09's own voxels, not from the
    lesion's site in g10.
  - D80's blocks are wider than B80's (TwoNN median 4.72 → 5.04 against 3.71 → 4.30). The shift drop at 80,000 is
    +.205 for D80 and +.227 for B80.
- **Early read of B80, 10 Dec 21:03 (`early_b80.txt`; the full scoring of all ten runs is the record):**
  - **R172: the trade was a race; B holds both.** Sulcal / lr held of 15 by seed: 14/15, 15/15, 14/15, 14/15, 15/15.
  - **L172 (B80): no, 0 of 5 pass.** Held at 80,000: 54, 56, 54, 55, 56 of 57 (at 40,000: 36–39, the same as
    stage 167's B seed for seed). Every run fails only on g09–burden (share of u .06 at seed 166). g09–ventricle and
    g10–burden are held in all five.
  - Floors hold 0. There is no late fall: every factor's median share of u rose from 40,000 to 80,000 (sulcal .35 →
    1.08).
- **Read 11 Dec 07:50, from `score.json`'s main scores (written 06:31). The described part, purity and whole-code
  holds, was still running; `rules.txt` follows when it ends.**
  - **R172: the trade was a race; B holds both** (sulcal / lr of 15: 14/15, 15/15, 14/15, 14/15, 15/15).
  - **L172, B80: no** (0 of 5). It holds 54–56 of 57, and every run fails only on g09–burden: share of u .03–.06,
    and .48 at seed 170.
  - **L172, D80: yes, each parcel's content as a block** (5 of 5). Every run holds 57 of 57 at 80,000, and at
    40,000 too. This is the first parcel arm to pass stage 166's rule.
  - **G172: the dense readout gives g09 its burden** (held in 5 of 5; share of u .85–.88).
  - **D172: no difference** (D80 − B80 at 80,000: +3, +1, +3, +2, +1; median +2). By 80,000, B80 has caught up on
    everything but g09–burden. At 40,000 the gap is 57 against 36–39 (described).
  - Described:
    - D80's shares of u hold from 40,000 to 80,000 (each factor within .08), although its training record's linear
      lr read falls from .90 to .66.
    - D80's g09 loss is .39–.53 with cross-view r .93–.94, against B80's 4.95–5.54 and .42–.68.
    - T166 is unresolved for both arms: drops +.214 and +.216, against the components' +.289.
    - The floors hold 0.
  - Against the 05:51 expectation: R172 was right; L172 for B80 was right; G172 was wrong (expected unresolved or
    "does not"); D172 at 80,000 matched "unresolved or no difference".
  - **Stage 179's gate (L172 for D80 = yes) is met.** It still needs the user's OK for the cluster smoke run and the
    three ADNI jobs.
- **Full scoring done 11 Dec 10:03 (`rules.txt`, `score.json` with the described part): every verdict as read at
  07:50.** Described: block purity has a median of 1.01–1.02, with 32 of 32 blocks ≥ .80 in every run of both arms;
  the whole 128-unit code holds every factor's own part (kernel) in all ten runs.
