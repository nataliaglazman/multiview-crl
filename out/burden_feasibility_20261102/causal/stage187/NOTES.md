### Stage 187: is the wide autoencoder's lead the contrastive recipe's shifts and rotations, or too little training? (training; rules written 11 Dec about 13:15, after stage 185 was read and before this stage's code exists or any of its results; the user said "ok let's do both" to "(b) retrain the 2 mm contrastive model at 64 units without shifts or rotations, 3 seeds … optionally also a 512-unit arm trained longer")

- **Why.** Stage 185 named two plain alternatives to InfoNCE suppression:
  - edge-of-field invariance learned from the recipe's shifts and rotations (stage 186 tests the pattern without
    training);
  - under-training at width: stage 150's wide codes trained a fixed 20,000 steps; the autoencoders ran to patience.
- **Arms** (stage 150's recipe and trainer `warm.py` on `bank_n4_96`: `--pool tail --t1key t1 --real --residual
  --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours 31`; seeds
  42, 1 and 2; one A100 job per arm and seed):
  - **B1, no moves:** 64 units, `--jitter 0 --rotate 0`, 20,000 steps from cold. It is compared with stage 150's
    64-unit codes (`--jitter 3 --rotate 3`, same seeds).
  - **B2, longer:** stage 150's 512-unit runs continued for 20,000 more steps from their final models (`--init-run
    RUN/model.pt`, `--jitter 3 --rotate 3`). The learning-rate schedule and optimizer restart, so this is a warm
    restart, not one 40,000-step run.
  - Each run is exported as stage 150 exported (`stage90/adni_width.py export`).
- **Scoring** (one Run:ai CPU job after the arms): stage 185's pipeline (stage 181 part B's readout and targets) with
  the new codes beside stage 150's and the autoencoders. The groups are stage 186's exposed and unexposed measures.
  - **Replica gate:** stage 185's M for c64, c512 and ae64, ae512 reproduce within .002.
- **Rule J: do the moves cost the contrastive code the edge anatomy?** Whole readable measures, at 64 units. Per
  group: Δ_g = M_g(B1) − M_g(stage 150's 64-unit codes), seeds' median, views averaged, with paired intervals.
  - **Moves explain the edge deficit:** Δ_exposed ≥ .03 with its interval above 0, and Δ_exposed − Δ_unexposed ≥ .02
    with its interval above 0.
  - **Not the moves:** Δ_exposed − Δ_unexposed within ±.01 with its interval within ±.03.
  - **Partly:** otherwise.
  - **Not read:** a group under 10 measures (stage 186's groups), or fewer than 2 B1 seeds.
  - Described:
    - D64 (autoencoder − B1) overall and per group, against stage 185's +.025;
    - own parts;
    - the held-out subjects alone;
    - each run's final train and validation top-1 (memorization risk without moves);
    - ST128SV.
- **Rule L: were the 512-unit codes under-trained?** ΔL = M(B2) − M(stage 150's 512-unit codes), whole readable
  measures.
  - **Under-trained:** ΔL ≥ .03 with its interval above 0.
  - **Trained enough:** |ΔL| ≤ .01 with its interval within ±.03.
  - **Unresolved:** otherwise. **Not read:** fewer than 2 B2 seeds.
  - Described: own parts; D512 (autoencoder − B2) against stage 185's +.061.
- **Expectation** (low confidence): J partly (B1 gains at the edge, but some of the deficit stays); L trained enough.
- **Run.** Six A100 jobs, about 6 hours each (stage 150's 64- and 512-unit runs took 5.2–6.3 hours), then the CPU
  scoring job. Only exports (per-subject codes, which stay on the cluster) and aggregates are written; only aggregates
  come back.
- **Training submitted 11 Dec 13:16** as `burden-s187-{noaug64,long512}-s{42,1,2}` (six Run:ai A100 jobs), under the
  user's "ok let's do both". All six were pending at 13:17.
  - `job_s187.sh` (1da06c053a45): one arm and seed, then the export.
  - `submit_s187.sh` (23a542d2a4d4): checks that the cluster's `warm.py` (69506dc92387, dated 25 Nov, before stage
    150's training) and `stage90/adni_width.py` (04369a9e05ec) are unchanged, that the three 512-unit models exist,
    and that no run or job of these names exists.
  - With `--jitter 0 --rotate 0`, `warm.py`'s `jitter` is the identity, used by both training and its readouts. With
    moves, content leaving the box is filled with zeros (`grid_sample`, `padding_mode="zeros"`), the mechanism stage
    186 measures.
  - The scoring code is written after stage 186's exposure table exists and before any 187 run finishes.
- **Amendment A1 (11 Dec about 13:20, before any stage 187 run has started or any result).** Stage 186's box
  exposure leaves only 6 exposed measures (the frontal poles), so rule J's groups cannot be read as written.
  - **Rule J is now on the whole readable table:** Δ = M(B1) − M(stage 150's 64-unit codes).
    - **The moves cost anatomy:** Δ ≥ .03 with its interval above 0.
    - **Not the moves:** |Δ| ≤ .01 with its interval within ±.03.
    - **Partly:** otherwise. **Not read:** fewer than 2 B1 seeds.
  - Described: Δ on the posterior fossa set (stage 186 A2), on stage 186's pooling-exposure thirds, and on the frontal
    poles.
  - Rule L is unchanged.
- **Training done (recorded 12 Dec 09:18, multiview-crl-e0).** All six runs finished and exported (`adni/stage187/{noaug64,long512}/exports/`, DONE markers):
  - 64 units without moves, seeds 1, 2, 42: 11 Dec 19:34, 20:54, 21:37;
  - 512 units continued to 40,000 steps, seeds 42, 2, 1: 12 Dec 02:14, 02:19, 03:01.
  - The build note above said the scoring code would be written before any run finished; it was not. It will be written before any result is looked at: no export has been opened and no training-log number read (only each log's start, GPU and DONE lines).
- **Amendment A2 (12 Dec 09:27, multiview-crl-e0; after stage 188 was read on 11 Dec at 17:54, before any stage 187
  result: no export opened, no training-log number read).** The user said "Yes" (12 Dec) to scoring stage 187 with
  stage 188's memorisation measure added as a described check.
  - **Named ends for a code that reads less.** As written, A1's "partly" (J) and rule L's "unresolved" would also
    cover a retrained code that reads clearly less than its comparison. Those cases get their own names; every other
    threshold is unchanged.
    - J: **the moves help** (the code reads less without them): Δ ≤ −.03 with its interval below 0.
    - L: **longer training costs anatomy:** ΔL ≤ −.03 with its interval below 0. Stage 188 makes this case plausible:
      the contrastive code memorises its training subjects, so 20,000 more steps may spend more of it on identity.
  - **The replica gate** is read on the whole measures and the own parts (stage 185 reports M for both): c64, c512,
    ae64 and ae512 within .002.
  - **Described: stage 188's memorisation measure** (its `memorisation.py`, ae0cecd5ed06, pinned unchanged) on six
    groups of seeds 42, 1 and 2: stage 150's 64- and 512-unit codes, B1, B2, and stage 175's 64- and 512-unit
    autoencoders as controls. Stage 188's d* (.027) was simulated for 20-unit codes; it is quoted, not used for a
    verdict.
    - Expectation (low confidence): B1's own-part drops exceed those of stage 150's 64-unit codes (without moves,
      identity is easier to match across the views); B2's exceed those of stage 150's 512-unit codes.
  - **Described: the training logs' evaluations** for B1, B2 and their stage 150 comparisons: validation and training
    top-1 and held-out loss every 2,000 steps. The last row is rule J's "final train and validation top-1".
  - **"The held-out subjects alone"** means the cross-fitted predictions scored on the held-out subjects only (as stage
    181's held-out R²), for Δ, ΔL and the D's, with resamples of those subjects.
  - Rule L's ΔL and both D's are also described on A1's groups (posterior fossa, pooling-exposure thirds, frontal
    poles).
- **Scoring built (12 Dec 09:34, multiview-crl-e0), before any result.**
  - `retrain.py` (55e0c082e721) is stage 185's pipeline with B1 and B2 beside stage 150's codes. It adds the
    held-out-only reading, stage 186's groups, stage 188's measure and the run logs' evaluation rows. The rules follow
    A1 and A2.
  - Pinned beside it, unchanged:
    - stage 185's modules (the same hashes as stage 185's `submit_s185.sh`);
    - stage 186's `edge.py` (ceebdb3a5878);
    - stage 188's `memorisation.py` (ae0cecd5ed06).
  - `test_retrain.py` (eae33abadfc4): 10 tests pass, on stand-ins.
    - The reference codes' M equals `width.statistics`'s exactly; each contrast is the paired difference of its two Ms.
    - Planted gains and losses read as such, and the verdicts cover A2's new ends.
    - An incomplete group is "not read" and skipped by the memorisation step.
    - The log parser handles stage 150's evaluation line, and the replica gate refuses the verdicts at a .003 gap.
  - A smoke run on fake codes (`smoke187.py` in the session scratchpad) ran score and rules end to end. It is a code
    test, not a result.
  - `job_s187_score.sh` (f125fd0eb8b7), `submit_s187_score.sh` (e89c74d41d5d), `wait_s187_score.sh` (03cdb01f655e).
    The dry run passes every check up to the Run:ai login, whose token had expired. Not submitted yet.
- **Scoring submitted (12 Dec 13:00, multiview-crl-e0)**, under the user's "Yes" of 09:34, once the user had renewed
  the Run:ai login. No result had been seen.
  - `submit_s187_score.sh` passed every check again: the hashes, the tests, stage 185's score.json, the inputs, and
    stage 186's exposure and labels. It copied the files to the cluster with checksums.
  - `burden-s187-score` (CPU) started at 13:00:52, and its log shows every module imported from `stage187`.
  - `wait_s187_score.sh` watches (PID 3038836 in `wait_score.pid`, log `wait_score.log`). It writes
    `causal/stage187/rules.txt`. Expected: about 20 minutes, possibly longer, since the memorisation step was not timed
    at full size.
- **Read (12 Dec 13:19–13:25, multiview-crl-e0).** `burden-s187-score` finished at 13:19, about 19 minutes. Its
  `score.json` and logs came back, each checked on the cluster for subject IDs, and the watcher wrote `rules.txt` and
  `rules.json`. All three seeds of every group were read (the readout's subjects 710 + 272; 253 measures, 192 readable whole, 37
  readable own parts).
  - **Replica: holds** (largest gap .0000 over c64, c512, ae64 and ae512, whole and own).
  - **Rule J: THE MOVES HELP.** Δ = M(B1) − M(stage 150's c64) = −.085 [−.095, −.074] (M .128 against .213).
  - **Rule L: LONGER TRAINING COSTS ANATOMY.** ΔL = M(B2) − M(stage 150's c512) = −.040 [−.047, −.035] (M .158
    against .199). As built, this is 20,000 more steps after a warm restart (learning-rate schedule and optimizer
    restarted), not one 40,000-step run.
  - Both expectations written on 11 Dec were wrong (J partly; L trained enough). A2's memorisation expectation held:
    every B1 seed's own-part drop (+.736 to +.753) is above every c64 seed's (+.568 to +.596), and every B2 seed's
    (+.881 to +.884) is above every c512 seed's (+.541 to +.623).
  - Described:
    - **The held-out subjects alone:** Δ −.086 [−.111, −.063], the same as on all subjects; ΔL −.024 [−.035, −.012],
      smaller than on all subjects. Own parts: Δ −.120 [−.131, −.109] and ΔL −.036 [−.045, −.028]; held-out alone
      −.104 [−.120, −.085] and −.013 [−.029, +.001]. So longer training's cost falls more on the training subjects;
      on new subjects' own parts it cannot be told from 0.
    - **The autoencoders' lead grows:** D64 (ae64 − B1) +.110 [+.101, +.119] against stage 185's +.025; D512 (ae512 −
      B2) +.101 [+.093, +.110] against +.061.
    - **A1's groups:** posterior fossa (n 6) Δ −.238 against −.077 for the rest, ΔL −.082 against −.037.
      Pooling-exposure thirds: Δ top −.069, bottom −.092 (difference +.023 [+.010, +.034]); ΔL difference +.006
      [−.003, +.014]. Frontal poles: n 0, as in stage 186 (none of the six box-exposed measures is readable).
    - **Training logs.** Without moves the 64-unit code memorises from the start: training top-1 1.000 against
      validation top-1 .11–.17 at 20,000 steps (held-out loss 3.9–4.5 against stage 150's .71–.73). Its train − val
      gap is already +.73 at step 2,000 (stage 150's c64: +.12). B2's log counts steps from the restart (its step
      2,000 is step 22,000 overall, and `rules.txt`'s "(step 20000)" is 40,000 overall). At 40,000 steps B2's
      validation top-1 is .80–.87 (c512 at 20,000: .72–.84), held-out loss 1.15–1.44 (1.20–1.61) and train − val gap
      +.155 (+.194). Retrieval on new subjects did not get worse with longer training; anatomy and the own part's
      transfer did.
    - **Memorisation** (stage 188's measure; d* .027 was simulated for 20-unit codes and is quoted only). The own
      part's cross-view agreement, training → new subjects: c64 .61–.63 → .04–.05; B1 .73–.75 → about 0; c512 .55–.65
      → .01–.03; B2 .88–.89 → about 0. The autoencoders' own parts agree nowhere (about 0 → 0), as in stage 188.
      Cross-seed agreement: c64 .66, B1 .22, c512 .54, B2 .37, ae64 .95, ae512 .93. The smoke run's caveat (a shared
      part near 1.0 at 512 units) did not appear: shared agreement on training subjects is .83–.92.
    - **ST128SV** (seeds' medians, T1 | FLAIR): B1 .25 | .27 against c64 .38 | .41; B2 .38 | .40 against c512 .46 |
      .49; ae64 .30 | .37; ae512 .32 | .50; the image .32 | .49.
  - **Plain reading.** With 1,121 training subjects, each seen about 570 times in 20,000 steps, the contrastive task
    (match each subject's two scans) can be solved by memorising who is who. Shifts and rotations make that harder. Without them the code memorises almost completely
    and reads far less anatomy, on training and new subjects alike. Training longer lets it memorise more, and anatomy
    falls while retrieval on new subjects holds. This is ordinary overfitting at small n. Neither of stage 185's plain
    alternatives explains the autoencoders' lead: the moves do not cost anatomy, and more training does not help.
    Both results go the way stage 188's memorisation reading predicts.
  - Not shown: when anatomy peaks during training, or whether anything that limits memorisation (more subjects,
    stronger moves, stopping early) closes the gap. A checkpointed learning-curve run, offered on 12 Dec and not
    approved, would answer the first.
- **Correction (12 Dec 18:36, multiview-crl-e0).** The read entry's plain reading first said "710 training subjects",
  and HANDOFF said "overfitting at n = 710". 710 is the anatomy readout's training set. The contrastive models trained
  on 1,121 subjects (stage 188's measure counts 1,121 training and 431 new). Both places are corrected; nothing else
  changes.
