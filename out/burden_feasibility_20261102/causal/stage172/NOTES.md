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
