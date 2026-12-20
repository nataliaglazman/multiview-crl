# Stage 275: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 275: without the residual channel, do stage 171's parcel encoders hold only their parcel's anatomy, and do stage 271's pairwise heads then recover what pairs of parcels share? (training on CREATE; claimed 20 Dec 12:13 by desktop session a2ff1eda; rules written 20 Dec 12:40, before any run of the new arm beyond a 200-step smoke and before any result; the user: "yes drop the residual and retrain", after stage 271)

- **Why.**
  - Stage 171's encoders see only their parcel's voxels, in two channels: the scan and its normative residual. The
    residual is the scan minus 16 whole-brain principal components after whole-brain z-scoring. Each subject's
    component scores come from the whole brain, so subtracting them writes whole-brain content into every parcel's
    residual (stage 271, known item 2).
  - So every block but g09's holds brain, thickness, temporal, lr and sulcal, whatever its scan shows. Most parcel
    pairs then share the same five factors, and stage 271's pairwise test had little to leave out.
  - Dropping the residual leaves each encoder its parcel's scan alone. Codex's pairwise route (stage 271) and its
    later priorities need blocks that hold their own region's content.
- **Known before the rules** (from files already on the PC):
  1. Against stage 151's step A table (each parcel's 64 scan components, a factor's own part at .10 or more in both
     views, with stage 271's band: in at .13 or more, out below .07), stage 171's blocks hold **10 entries the scans
     show as out**, in every seed: temporal in the eight parcels whose scans show none, and g09's thickness and
     sulcal. They miss 0–1 entries the scans show as in (g13's sulcal in seed 167). Step A has 72 entries in, 38 out
     and 2 borderline.
  2. Stage 271 (rules 19 Dec 16:05): on oracle inputs the heads (InfoNCE plus 10 × alignment) recover 111 of 120
     pairs. On stage 171's codes they do not recover the intersections (a_all .55–.65; a_U at most .50 in 4 of 5
     seeds), and on the parcels' 64 scan components they recover 7 of 120, losing weaker shared factors. So the
     heads may fail here too, whatever the blocks hold.
- **The arm** (seeds 166–170): stage 171's untied runs exactly (the bank `bank_causal_nofield_fixedpos`, stage 151's
  16 geometric parcels 51c60fb3…, 8 units per parcel, `--parcel-batches --untied`, 40,000 steps, records every
  2,000, the step-20,000 model kept) with one change, `--no-residual`.
  - The trainer is `causal/stage275/parcel_warm.py`: stage 171's (4d589a57b8b5) plus the flag. Every bank it and its
    export read has the residual channel replaced by zeros, and the residual files are not opened. The model keeps the
    two-channel input, so it starts from stage 171's weights exactly. A zero channel adds nothing to any activation
    and its weights get no gradient from the data, so the network sees the scan alone.
  - Without the flag the trainer is stage 171's (tested: identical images; stage 171's four untying tests pass).
  - Runs: `ssl_geo16pb_untied_nores_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100_s{seed}`.
- **The reference:** stage 171's runs at the same seeds (stage 271's `inputs/codes_s{seed}.npz` and
  `known/code_reads.json`).
- **Exports** (the PC, from the copied-back runs): each run's codes for the 2,000 training and 1,000 test subjects
  (stage 271's export, with this trainer), and its untrained export.
- **Reads:** each block's seven factor own parts per view (stage 271's `known_reads.py`: stage 145's C1 readout on the
  1,000 test subjects), giving each block's in / out / borderline status per factor with stage 271's band.
- **Rule R275a (are the blocks local?):** per seed, **extra** = entries out in step A and in in the block.
  - Extra at most 2 in at least 4 of 5 seeds: **the blocks hold only what their scans show**.
  - Extra at least 6 in at least 4 of 5 seeds: **they still hold more than their scans show**.
  - Otherwise **unresolved**.
- **Rule R275b (Codex's pairwise test on local blocks):** stage 271's method H unchanged (heads, settings, head seeds
  0–2, truth from each block's own reads with the band, the four reads, kept and excluded lines, a pair recovered in
  at least 2 of 3 head seeds), on the new codes. R271's rule and words:
  - a_all and a_U both at least .80 in at least 4 of 5 seeds: **the heads recover the codes' intersections**;
  - either at most .50 in at least 4 of 5 seeds: **they do not**;
  - otherwise **unresolved**.
  - The gate is not rerun: H passed it in stage 271 and nothing in H changes.
- **Described:**
  - missing = entries in in step A and out in the block, per seed; each factor's reads against stage 171's;
  - the training record's per-factor reads and losses against stage 171's at the same steps;
  - for R275b: per-seed shares against stage 271's (Δ), pair kinds (Codex's, by S), missing and leaking factors,
    exclusion reads, InfoNCE alone (I) and the untrained heads (F) at head seed 0, label-free head-seed agreement.
- **Expectation** (before any result):
  - R275a: the blocks hold only what their scans show (moderate: each encoder now sees its parcel's scan alone, but
    a trained network may read more than 64 components do).
  - Missing grows: some sulcal or thickness the residual had carried is lost (low).
  - R275b: they do not (moderate: on the scan components the heads lost weaker shared factors).
- **Run:** five jobs on CREATE's `biomed_a100_gpu` (one A100 80GB each, 28 cores), one per seed, about 6 hours each
  (stage 171's smoke: .53 s a step on an A100). The bank's training files and stage 145's `crop_warm.py` are copied
  there first. Exports and reads on the PC, one stage at a time. Synthetic only. Submission needs the user's OK.
- **Built 20 Dec 12:24** (`causal/stage275/`; sha256 in `logs/build_sha.txt`: parcel_warm.py 22520b9ab5dd).
  - Tests: 11 pass (`test_noresidual.py` 4: without the flag the images equal stage 171's exactly, with it the scan
    channel is unchanged and the residual channel zero, the residual files never opened; `test_untied.py`, stage
    171's 4 untying tests against this copy; `test_score275.py` 3: stage 171's reads give its known 10 extra entries,
    step A against itself none, the rule's words).
  - **Smoke** (`smoke.sh`, the PC's 3090, seed 166, 200 steps): exit 0, peak 14.9 GB, .66 s a step (stage 171's
    smoke .78); the report records `no_residual: true`; the trained and untrained exports are written. Mean loss at
    step 200: 11.11 (stage 171's smoke 12.20; described, means little at 200 steps). `export275.py` on the smoke
    run equals the trainer's own export exactly; `reads275.py` and stage 271's driver read its codes.
  - **CREATE:** every training, model, data and utils file and runai_warm.sh there equal the PC's, and its warm.py
    is the recipe's (69506dc9). `create/copy.sh` copied the bank's training files, stage 145's crop_warm.py, the
    trainer, the parcels and the job script; 14 files have the same sha256 on both sides. `DRY=1 create/submit.sh`
    passes. Next: a 200-step test job there, then the five 40,000-step jobs (`s275`, array 166–170) and
    `wait.sh`, which copies back and runs the PC part. The user's "yes drop the residual and retrain" is taken as
    the OK to train on CREATE, the synthetic runs' cluster since 19 Dec.
- **Submitted 20 Dec 12:36** (job array `39417718`, `s275`, seeds 166–170 on `biomed_a100_gpu`). At 12:30 all 24 A100s
  there were in use (the queue estimated a start about 01:30 on 21 Dec). The first request (28 cores, 96 GB) would
  not have fitted the single-GPU nodes even once free, because other jobs hold some of their cores and memory, so
  the jobs ask 12 cores and 48 GB. The 200-step test job was cancelled unstarted: the code there equals the PC's,
  whose smoke passed. Each run's step-0 record will be compared with the smoke's. `wait.sh` (PID in `wait.pid`,
  log `logs/wait.log`) polls every 10 minutes, stops on a traceback, and then copies back, exports, reads and scores
  into `run/rules.txt`.
