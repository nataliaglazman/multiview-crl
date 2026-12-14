# Stage 171: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12657–12712 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 171: does each parcel keep its content as a block when it has its own backbones instead of sharing one pair with every other parcel? (training; rules written 9 Dec 23:06, before any of its code, before any stage 167 result, and before any run; the user asked "Finally have we tried to have separate networks for different parcels instead of one shared one?", then "Write up stage 171")

- **Why.**
  - In every image trainer so far (stages 145, 166, 167) one conv backbone per view (T1, FLAIR) serves all 16
    parcels; only the summary and head (TailCode) are the parcel's own. The 64 channels must serve every parcel at
    once, so parcels compete for them, and a channel tuned to one parcel's content is the same filter in another's.
  - Separate networks were used only off images: checks S12 and S13 (one MLP per crop and view on simulated
    readings; at the correct width the crops were complete in 6 of 6 seeds) and stage 160 (one MLP per crop and view
    on crop features). Yao et al.'s setting, which stage 160 followed, has one encoder per view; here a view is a
    parcel in one modality.
  - Against: each parcel's loss still pays only for what its two views share, which untying does not change, and
    stage 168's E7 found the trained blocks already 97% factor content. Sharing may help the weak parcels: g09 barely
    trained with the shared filters, and alone it learns from its own region only.
- **Reference arm, fixed now:** as stages 169's and 170's (the stage 167 arm with more held entries at 40,000, A if
  tied); stage 171 takes its batches and is paired with it by seed.
- **The arm** (bank, parcels, seeds, steps, records and the step-20,000 checkpoint as stage 169's): the reference arm
  with one change. The backbones are untied: each parcel gets its own copy of the recipe's two backbones (T1 and
  FLAIR, with the widened input), every copy starting from the reference's own initialization at that seed. So at
  step 0 the arm is the reference exactly, and every difference comes from the parcels no longer sharing weights.
  - Each parcel's crops go through its own pair; its TailCode, head and loss are unchanged.
  - The optimizer (AdamW, lr 1e-4) and its per-weight steps are the recipe's. The gradient clip (2.0) is the
    recipe's, over all parameters; the total norm now adds 16 backbones' gradients where the reference had their sum
    in one, so the clip binds differently (a limit, described: the share of steps clipped in each arm, from the logs
    where recorded).
  - Cost: about 15 M parameters against about 0.9 M (32 backbones of about 0.47 M), plus optimizer state. Each
    parcel already has its own forward pass, so time per step should be close to the reference's; the smoke measures
    it.
- **Checks before any submission:** without the new flag the trainer reproduces stage 167's (as stage 169's parity);
  with it, the step-0 record equals the reference's exactly (one shared start); a 200-step smoke with speed and peak
  memory and its four exports.
- **Exports, entries, held and the floor:** as stage 169's. The floor (untrained) is the reference's floor, since the
  start is shared.
- **Rule U171 (do untied backbones give each parcel's content as a block?):** 4 or 5 of 5 runs pass: **they do**; 2
  or fewer: **they do not**; 3: unresolved; marked as no evidence of training if the floors hold ≥ 50%.
- **Rule D171 (does untying add to the reference arm?):** D169's thresholds, untied minus reference, paired by seed.
- **Described:** held per factor and seed (lr and brain above all); held per parcel, g09's in particular; at 20,000
  steps; the shift drop; TwoNN width per block; per-parcel loss and cross-view r; how far each parcel's backbones
  move from the shared start (relative weight change at 40,000); the joint read of lr and brain; the clipping.
- **Expectation** (confidence low): D no difference or unresolved (median within ±4); per-parcel losses lower than
  the reference's (more capacity) without more entries held; g09 no better or worse; U does not by the letter.
- **Cost:** 5 Run:ai A100 jobs (`burden-s171-sSEED`), time from the smoke. **Nothing is submitted before stage 167
  is read and the user chooses** among stages 169–171 and the 16:16 plan's random-batch arm.
- **Built, 9 Dec 23:18 (`causal/stage171/`, `parcel_warm.py` 4d589a57b8b5); not submitted.**
  - `parcel_warm.py` is stage 167's (4dfb564afef3) plus `--untied` (`Untied`, `encoder`, `blocks`); without it,
    stage 167's. Tests: 4 of its own (`test_untied.py`: the copies start equal in value but not in memory and give
    the shared model's blocks; one parcel's loss moves only its copy; the shared path is crop_warm's), and stage
    166's and 167's 21 trainer tests pass against the copy.
  - **Parity passes** (`smoke/parity.txt`, `smoke.sh`): without the flag identical to stage 167 with both batch
    kinds (against stage 169's deterministic stage 167 runs); with `--untied` the step-0 record equals stage 167's
    exactly (one shared start). Mean loss at steps 50 and 100: 14.63 and 13.71 untied against 14.84 and 14.32 shared
    (described).
  - **Smoke** (seed 166, 200 steps, arm A's batches): 0.74 s/step (stage 167's A smoke 0.74), peak 14.3 GB; 15.1 M
    backbone parameters; mean loss 12.20 at step 200 (13.25 shared). The four exports are written.
- **Amended 10 Dec 05:51, before any run (stage 172's block):** if run, the reference arm is stage 172's B80, in
  place of the stage 167 arm with more held entries at 40,000.

- **Run as a test: amended 10 Dec 12:34, before any run.** The user asked "could we maybe run the separate networks
  idea on the cluster as a test?", then said "yes" to stage 171 as written (5 seeds, 40,000 steps, B's batches) on
  CREATE. CREATE turned out to be fully booked (below), so the runs go to Run:ai, which waits for the user's OK.
  - **The arm:** stage 172's B80 settings (`--parcel-batches`, stage 151's geometric parcels 51c60fb3…, 8 units per
    parcel, the tail readout) with `--untied`. 40,000 steps (stage 169's, as the rules fix them), records every 2,000,
    the step-20,000 model kept (`--keep-step 20000`), seeds 166–170. The trainer is stage 171's `parcel_warm.py`
    (4d589a57b8b5), unchanged. Runs are named
    `ssl_geo16pb_untied_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100_sSEED`.
  - **The reference, as the 05:51 amendment and the rules' 40,000 steps fix it:** B80's step-40,000 model (stage
    172's `at40000` export), same seed. B80's learning rate is constant (AdamW, no schedule), so its model at 40,000
    is a 40,000-step run of the same settings. The floor is the reference's (B80's `untrained` export). The untied
    arm's own untrained export is checked equal to it, since the two share one start.
  - **U171 and D171 are read at 40,000.** U171 is read on the untied runs. D171 compares held entries, untied minus
    B80 at 40,000, per seed, with D169's thresholds: above in ≥ 4 seeds and median ≥ +5, **untying adds**; below in
    ≥ 4 seeds and median ≤ −5, **it costs**; |median| ≤ 2, **no difference**; otherwise unresolved.
  - **Known before any run:** at 40,000, stage 167's B held sulcal in 0–1 of 15 parcels and 0 of 5 runs passed. So
    U171 will very likely read "they do not" by the letter, and D171 is the informative rule. The expectation is
    unchanged (low confidence).
  - **Exports per run** (1,000 test subjects): trained (40,000), at20000, untrained, shifttag2.
  - **Described, added:** the training record's per-factor reads every 2,000 steps against B80's at the same steps
    (sulcal and g09–burden above all). The share of clipped steps is not in the logs (the trainer does not record
    it), so it is not described.
  - **Where:** at 12:29 every CREATE GPU (A100, H200, L40S, both A100 partitions) was in use, with 331 jobs pending on
    `gpu`. `sbatch --test-only` estimated starts from 12 Dec (preemptible) to 19 Dec, and the user's fair-share
    there is 0.01. So the runs are 5 Run:ai A100 jobs (`burden-s171-sSEED`), queued behind stage 172's waiting D80
    jobs.
  - **Second smoke, 10 Dec 12:20 (`smoke_b.sh` b105b9330fd4, `smoke/smoke_b_summary.txt`):** `--untied
    --parcel-batches`, never run together before, seed 166, 200 steps on the PC's 3090. Exit 0, peak 15.4 GB,
    0.78 s/step (stage 167's B smoke: 0.65). That is about 0.53 s/step on an A100, so about 6 h per run.
- **Built 10 Dec 16:34; submitted 16:36** (the user: "sure", to submitting on Run:ai).
  - Scripts: `job.sh` (533f4e2f46d1), `submit.sh` (78687ebe8c54), `wait.sh` (869ba94a03c8), `score.py`
    (555f5b42bbb6), `test_score.py` (8dbf06a2d0c8) and `run_tests.sh` (94d636613b11, writing `test.txt`).
  - Tests: 30 pass against the trainer (4d589a57b8b5): stage 171's own 9 (4 for untying, 5 for the scorer), stage
    166's 13 and stage 167's 8.
  - **Scorer smoke** (`smoke/score_smoke.json`, `smoke/rules_smoke.txt`): every line of the rules text ran, in 14
    minutes for one seed. The numbers mean nothing at 200 steps. It used:
    - the second smoke's four exports, with its step-100 model standing in for step 20,000;
    - stage 172's smoke exports as the reference;
    - stage 167's real B run at seed 166, standing in for B80's training record.

    The untied arm's untrained export read exactly as the reference's (largest difference .000): one shared start.
  - The scorer reads:
    - the joint read of lr and brain as stage 168's E5 (all of a factor's entry parcels' blocks together);
    - how far each parcel's backbones moved from the shared start, rebuilt by the trainer's own `build()`;
    - the training record against B80's every 10,000 steps.
  - `DRY=1 submit.sh` passed every check at 16:34. `submit.sh` copied parcel_warm.py (4d589a57b8b5),
    geo_parcels151.npz (51c60fb303c7) and job.sh into the cluster's `stage171/`, checked their checksums, and
    created `burden-s171-s{166..170}` at 16:36. The jobs are queued behind stage 172's four waiting D80 jobs.
    `wait.sh` (PID 1257894, log `wait.log`) watches. It copies back, exports, waits for B80's reference exports, and
    scores into `rules.txt`.
- **Read 11 Dec 17:45 (`rules.txt`, `score.json`; scored 10:06–13:48).**
  - **U171: untied backbones give each parcel's content as a block** (5 of 5 pass at 40,000; 53, 55, 55, 55, 53 of
    57 held, every must entry included; the floors hold 0).
  - **D171: untying adds** (untied minus B80 at 40,000: +17, +16, +16, +18, +16; median +16).
  - Per factor at 40,000, untied against B80:
    - sulcal 11–13 of 15 against 0–1;
    - temporal 7 against 4–5;
    - ventricle 1 against 0–1;
    - burden 2 against 1.
  - g09–burden's share of u is .73–.84, against B80's −.02–.03. Untying is enough to give g09 its burden, with the
    averaged readout (TailCode) unchanged.
  - Described:
    - at 20,000 the untied arm holds 42–48, against stage 167's B 22–25;
    - the training record's sulcal read is .69 at 40,000, against .34;
    - g09's cross-view r is .89–.94, against .17–.48;
    - each parcel's backbones moved .67–.68 of their norm from the shared start by 40,000 (g09 a little less);
    - the joint read is lr .97 and brain .90–.93 (B80 .85–.89);
    - T166 is unresolved (drop +.169, against the components' +.289);
    - the untied floor equals B80's exactly.
  - **Against the expectation** ("no difference", low confidence): wrong. Untying the backbones does much of what
    stage 172's dense readout does: all must entries and fast learning, with 2–4 sulcal entries still short at
    40,000. So g09's missing burden in B was not the averaging alone: a shared backbone with an averaged summary
    loses it. Separate backbones (with averaging) recover it, and so does a position-keeping readout (with a shared
    backbone).
