# Stage 166: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12012–12226 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 166: does contrastive training on label-free geometric parcels give each parcel's content as a block, without the fixed-voxel components' sensitivity to position, and does it read ADNI's regions better? (training; rules written 8 Dec 19:10, before any of its code and before any result; the user asked "was the contrastive model ever trained using the GEO8 ro 16 crops? would that be worthwhile", then said "Yes, write rules")

- **Why.**
  - The geometric parcels have only been read through fixed-voxel principal components (stages 151, 156, 158, 161).
    Those components depend on where anatomy sits: stage 165's synthetic control found that a shift of up to 2
    voxels costs a crop's own readout .19.
  - Crop training ran once, as stage 145's step C, on four hand-drawn synthetic crops. It failed rule C1 (0 of 5)
    because small crops gave the loss too little: L (8 cells) and V (44) read .07–.22, while T and C read .44–.61.
  - GEO16's parcels are all large (synthetic: 5,018–5,889 voxels, boxes about 25³), and no label placed them.
  - Two-view theory (Yao et al. 2024): InfoNCE between a parcel's T1 and FLAIR identifies the block of what the
    parcel shows in both views. A conv encoder trained with jitter should read that content wherever it sits in the
    parcel.
- **Parcels: GEO16 on both datasets; GEO8 is not trained.** GEO16 is where step A finds the most pieces: synthetic
  5 (stage 151); ADNI 4 under stage 158's k = 1, against GEO8's 2.
  - Synthetic: stage 151's `geometric` parcels (`causal/stage151/parcels.npz`, sha256 51c60fb3…).
  - ADNI: stage 156's GEO16, read from that job's `work/parcels.npz` on the cluster (population aggregates).
- **Trainer: stage 145's `crop_warm.py`, with the 16 parcels in place of its four crops.**
  - A new `parcel_warm.py` imports it and sets only the crop names and masks. For ADNI it also passes `real=True` to
    `warm.Bank`, which `crop_warm.py` does not do, and uses stage 131's flags (`--t1key t1 --real --residual
    --jitter 3 --rotate 3`).
  - Everything else is stage 145's:
    - one jitter and rotation per subject and view, shared by its parcels;
    - voxels outside the parcel set to zero, with the mask as a channel;
    - one backbone per view;
    - one TailCode per parcel over its own cells, with a head shared by the two views;
    - 8 units per parcel (128 per view);
    - the loss is the mean over parcels of InfoNCE between the T1 and FLAIR blocks, with no cross-parcel term;
    - code batches every 500 steps (31 neighbours) on the 128-unit code;
    - batch 32, 20,000 steps.
  - If an A100 cannot hold 16 parcels at once, the parcels run one at a time with their gradients accumulated. Each
    parcel already has its own pool and statistics, so the loss is unchanged.
  - **Parity, before any parcel run:** with stage 145's four crops, seed 81 and 200 steps on the PC, `parcel_warm.py`
    must reproduce `crop_warm.py`'s loss trace. Until it does, nothing is submitted.
  - **Seeds:** synthetic 166–170; ADNI 42, 1 and 2 (stage 131's, so each run pairs with a whole-brain code). Each
    run's untrained export is its floor.
- **Exports.**
  - Synthetic: the 16 blocks per view on the 1,000 test subjects, unshifted and moved by stage 165's shifts
    (`crop_readout.shifts(n, tag=2)`: up to 2 voxels per axis, the same in both views).
  - ADNI: every bank subject's blocks, kept on the cluster.
- **Rule S166 (synthetic: does each parcel's block hold what its parcel shows?):**
  - **Entries:** each (parcel, factor) with step A's unique R² u ≥ .30 in both views (stage 151's
    `geometric/step_a.json`).
  - **Held:** an entry is held in a run when the parcel's block reads the factor's unique part (stage 145's C1
    readout) at ≥ .70 of u, in both views.
  - **A run passes** when it holds ≥ 90% of the entries, including every entry of burden and ventricle, the factors
    that show in two parcels or fewer.
  - **Verdict:** 4 or 5 of 5 runs: **parcel training gives each parcel's content as a block**; 2 or fewer: **it
    does not**; 3: unresolved.
  - If the floors hold ≥ 50% of the entries, the verdict is marked as no evidence of training.
- **Rule T166 (synthetic: does the trained block tolerate misalignment?):**
  - On S166's entries, compare each block's readout on the shifted test subjects with its unshifted readout.
  - Do the same for step A's 64 fixed-voxel components, as stage 165's A0: fitted on training subjects moved by
    `tag=1` for the shifted reading, and on unmoved ones for the unshifted reading.
  - **Drop** = median over entries of unshifted minus shifted, in the lower view, median over runs.
  - **Verdict:**
    - if the components drop less than .05: **the shift does not matter for these parcels** (no verdict);
    - block drop ≤ half the components' drop: **the trained blocks tolerate the misalignment that costs the
      components**;
    - block drop ≥ the components' drop: **they do not**;
    - otherwise unresolved.
- **Gate:** ADNI training is proposed only if S166 passes; T166 does not gate. Every submission needs the user's OK.
- **Rule A166 (ADNI: do the trained blocks read their parcels' anatomy better than the parcels' components?):**
  - **Readout:** each measure group's kernel R² from each parcel's block, with stage 156's readout and targets
    unchanged (GLOBAL, VENT, MTL, THICK, DGM, WMH, ASYM; acquisition-residualized as stage 156). Lower view, median
    over the three seeds.
  - **Baseline:** the same readout from the parcel's 64 components. The job recomputes stage 156's cached readout and
    stops unless it matches within .02, as stage 165 does.
  - **Entries:** the (parcel, group) pairs where the block or the components read ≥ .10, so either side can pick an
    entry.
  - **Verdict:**
    - median gain ≥ .05 and ≥ 2/3 of the entries gaining: **the trained parcels read their regions better than
      their fixed-voxel components**;
    - median gain ≤ −.05: **worse**;
    - otherwise **no different**.
  - The floors are described.
- **Described.**
  - Synthetic:
    - purity (stage 145's .80 line);
    - the whole 128-unit code's completeness (stage 96's kernel hold), and burden's own part against stage 149's M10
      codes (.61–.67);
    - stage 161's pair sharing between blocks;
    - each block's TwoNN width; the training curves.
  - ADNI:
    - the whole 128-unit parcel code against the 2 mm whole-brain codes (C20, C32, C64). The widths differ, which is
      said wherever this is quoted;
    - stage 158's step A with the blocks in place of the components (the pieces);
    - stage 161's pair sharing;
    - acquisition read from each block (stage 148's one-hots), since a parcel's two-view content can be the
      scanner;
    - TwoNN widths, curves and floors.
- **Expectation** (written before any result):
  - S166 passes (confidence moderate): every parcel is about the size at which stage 145's T and C learned. The risk
    is burden (u .56 in g09, .36 in g10), a small lesion in a 5,000-voxel parcel. The 8 units may go to brain, lr and
    ventricle first, so burden's entries are the likely miss.
  - T166: the blocks tolerate the shift (moderate), because training already jitters by up to 2 voxels.
  - A166: better (low). If stage 165 finds that the labels limit any image readout, A166 cannot rise above that
    limit.
- **Run.**
  - PC: tests, the parity check, and a 200-step GEO16 smoke run that times a step.
  - Synthetic training: Run:ai A100s, one job per seed (5 jobs), with the user's OK; scored on the PC.
  - ADNI: three A100 jobs and one CPU scoring job, only after S166 and with the user's OK. Per-subject exports stay
    on the cluster; aggregates come back after the subject-ID check.
  - Files under `causal/stage166/`.
- **Build (8 Dec, 21:00–23:35; the user said "Yes, build it" after the plan was explained, with multi-scale parcels
  deferred to a later stage).** No synthetic or ADNI training run yet; nothing submitted.
  - `causal/stage166/parcel_warm.py` imports stage 145's `crop_warm.py` (unchanged) and its recipe `warm.py`
    (sha256 69506dc9…, unchanged).
    - **Departure from "sets only the crop names and masks":** `crop_warm.py` binds `CROPS`, `MASKS` and `MARGIN`
      when it defines its functions. So `parcel_warm.py` rewrites the five that name the crops (`cut`, `build`,
      `codes`, `calibrate`, `evaluate`) with the parcel names as an argument, and reuses the rest (`boxes`,
      `visible`, `box_keep`, `blocks`, `load_warm`). The parity check below is the guard.
  - Additions, none touching the loss:
    - parcels from any int map (`--parcels FILE --key KEY`, named g00… in label order; `--parcels stage145` gives
      stage 145's four crops);
    - each box's margin from the largest jitter on the bank's grid: 8 on synthetic 64³ (stage 145's), 10 on ADNI's
      96³ at jitter 3 and rotate 3;
    - `--group G`: cuts and back-propagates G parcels at a time. Each group draws the same per-row transform (the
      augmentation generator is rewound for each group), and the gradient is summed;
    - `--real`: no latents; each record reads per-block cross-view r and top-1 on val;
    - per-parcel blocks in every export, so a later multi-scale stage can join child blocks without retraining;
    - synthetic exports moved by stage 165's held-out shifts (`--shift-tag 2`); real exports hold every bank
      subject per split, in one `.npz`.
  - **Tests:** `test_parcel_warm.py`, 13 pass (`test.txt`). They check that:
    - GEO16 is stage 151's 16 parcels in step A's order (5,018–5,889 voxels, disjoint, sha256 51c60fb3);
    - the boxes hold every jittered parcel on 64³ (all 64 sign extremes) and on a padded 96³ grid at ADNI's
      jitter;
    - on stage 145's crops, the build and the cut equal `crop_warm.py`'s exactly;
    - grouped cuts equal ungrouped ones, and grouped backward gives the same gradient;
    - each block reads only its parcel;
    - the held-out shifts are stage 165's.
  - **Parity (`smoke/parity.txt`): passes.** `crop_warm.py` and `parcel_warm.py --parcels stage145` ran at seed 81
    for 200 steps on the PC's RTX 3090, both deterministic through a wrapper (neither script changed). Their losses
    and test records are identical at steps 0, 100 and 200. The losses also equal stage 145's own 7 Dec smoke log to
    3 decimals (mean 14.947 → 13.071). A first run (`smoke/smoke_1.log`) stopped on a bug in the comparison line,
    not in the trainer; the traces were already identical.
  - **GEO16 smoke** (seed 166, 200 steps, all 16 parcels in one group):
    - 0.74 s/step on the 3090, peak GPU memory 14.0 GB. About 2× stage 145's step; 20,000 steps is about 4 h on
      the 3090 per seed;
    - loss 14.84 → 13.25;
    - every block reads brain best at step 200 (T1/FLAIR R² .29–.79; g09, the central parcel, lowest at .29/.29).
      That is a smoke observation, not a result;
    - exports run: trained, floor and shifted, each with 1,000 rows and 128 units. After 200 steps a block's units
      correlate .16–.47 between unshifted and shifted subjects (described, not T166).
  - **Real path:** `--real --group 8 --jitter 3 --rotate 3` on the synthetic bank read as a real one, 100 steps:
    0.82 s/step, cross-view r per block .13–.16 → .41–.51. The real export wrote train, val and test blocks
    (2,000/400/1,000 × 128).
  - **Submission (8 Dec, 23:50; the user said "Yes, submit"): blocked on the cluster's Run:ai login.** The
    scripts are written:
    - `job.sh`: one seed, 20,000 steps, a record every 2,000, through `runai_warm.sh` with
      `WARM=stage166/parcel_warm.py`;
    - `submit.sh`: five jobs, `burden-s166-s166`…`s170`, one A100 each with 8–16 CPUs;
    - `wait.sh`: copies the runs back, then exports trained, floor and shifted blocks on the PC into
      `causal/stage166/exports/`.

    Run names are `ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_20k_a100_sSEED`. The dry run stops
    at "the token has expired". The checks after it, run by hand, pass:
    - the cluster's `warm.py` is 69506dc9…, and `stage145/crop_warm.py` there is the PC's;
    - the 67 code files are equal on both machines;
    - the bank, `reference/flags.txt` and `runai_warm.sh`'s `WARM` are present.

  - **Submitted 9 Dec, 00:06** (after the user logged in and said "Logged in, submit"). `submit.sh`'s checks
    passed. It copied `stage166/parcel_warm.py` (07e5409e…), `geo_parcels151.npz` (51c60fb3…) and `job.sh`
    (d83ec0ed…), then created `burden-s166-s166`…`s170` (`submit.log`). At 00:08 they were Pending or Creating.
    `wait.sh` is watching (`wait.log`); it copies the runs back and makes the 15 exports.
  - **Scorer (9 Dec, 00:10–00:55; the user said "Yes, write it"):** `score.py` (score, rules) and `test_score.py`
    (7 tests pass). Entries are step A's 57; the must-hold ones are g09 ventricle, g09 burden and g10 burden. A run
    passes at 52 of 57 held, including all three. T166's components are stage 165's A0, recomputed for each parcel.
    - `score.sh` waits for `wait.sh` to finish (`wait.sh` was running, so it wasn't edited), then scores into
      `score.json` and `rules.txt`; it is running in the background (`score.log`).
    - **Smoke scoring:** the 200-step seed-166 exports, scored end to end in 30 min with 6 jobs
      (`smoke/rules_smoke.txt`; one run, so verdicts not read).
      - The recomputed components reproduce step A's u on every entry exactly.
      - The held-out shift costs them a median .29.
      - The 200-step blocks hold 0 of 57 entries, as expected that early.
    - **T166 caveat found on the smoke:** a block that reads little cannot drop much, so T166 said "tolerate" on the
      smoke (blocks .05 against components .29) although the blocks read .12 against the components' .49.
      - The rule is unchanged.
      - `rules.txt` now prints each side's unmoved level beside its drop.
      - Whether to add a guard (for example, T166 read only when the blocks' unmoved level reaches a set share of the
        components') is the user's decision, to be made before the runs finish.
      - **Rule revision, 9 Dec 08:18 (user: "Yes, add the guard"; before any trained run's score was read):** T166
        is read only when the blocks' unmoved level is at least half the components'. Level = median over the 57
        entries of the lower-view unmoved read; for the blocks, the median over runs of each run's level.
        - Below that, T166 says "not read".
        - The order is unchanged otherwise: components drop < .05 still gives "no verdict" first.
        - In `score.py` (`T_LEVEL` = .5, `verdict_t166`); 7 tests pass. On the smoke it now gives "not read"
          (levels .49 vs .12).
    - **Runs at 00:49:** 4 running, s170 pending. s166 is at step 4,450, about 0.52 s/step on an A100, so about
      3 h per seed.
    - **9 Dec, 08:15: all 5 seeds trained (DONE by 06:36, no tracebacks); the PC exports failed, now redone.**
      - The runs recorded the cluster's flattened parcel path (`out/.../stage166/geo_parcels151.npz`), absent on the PC,
        so wait.sh wrote 0 of 15 exports and score.sh did not score.
      - Fix: `parcel_warm.py export --parcels FILE` (the masks' sha must still equal the run's; stage 151's
        `parcels.npz` is 51c60fb3…, the same). 13 tests pass.
      - `causal/stage166/finish.sh` redoes the 15 exports and runs `score.py score` (log `finish.log`). It does not
        run `rules`: the verdicts wait for the user's decision on the T166 guard.
    - **9 Dec, 10:12: synthetic scored (`causal/stage166/rules.txt`, `score.json`). S166: does not. T166: tolerates
      (guard passed). A166 is not run: its gate needs S166 to pass.**
      - S166: 0 of 5 runs pass; they hold 16, 16, 16, 21 and 21 of the 57 entries (floors 0). Must-hold entries:
        g10|burden holds in every run; g09|burden never does (reads .00–.04 against u .56); g09|ventricle never does
        (.21–.37 against .59).
      - What the blocks miss: lr in the 12 parcels where u is about .9 (they read about .35; the 3 parcels where u is
        .36–.64 hold); temporal in g00, g03 and g12 (about .00). They hold temporal in g06, g11, g14 and g15 (about
        .67).
      - T166: components drop .289; blocks drop .108 (median over runs, .101–.119). Levels .49 and .32, so the guard
        passes (.32 ≥ .245) and .108 ≤ .145 gives "tolerate".
        - Caveat (described, not a rule): the components lose most on lr, sulcal, thickness and temporal, the
          factors the blocks read least. Part of the smaller drop may be that the blocks hold less to lose.
      - Described: every block is pure (purity median 1.01, 32 of 32 ≥ .80 in every run). Each block is about 3.5
        dimensions wide (TwoNN) of its 8 units. The whole 128-unit code passes the kernel hold in every run (floor
        fails). Loss about 7.0 → 3.7–4.1.
      - Plain reading: each parcel's T1–FLAIR InfoNCE keeps a few strong shared signals per parcel, about 3–4
        dimensions, not all of the parcel's content. The content is in the code as a whole, but not each factor in its
        own parcel's block.

