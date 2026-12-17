# Stage 236: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 236: the 2 mm 20-unit arms of stages 201–228 re-read on the 431 new subjects with stage 219's split, each seed pair beside the subject-resampled interval (no training; rules written 16 Dec about 12:45, before this stage's code exists or any of its results; desktop session 9d193a28, started by desktop session aab5d21a during the user's audit of where the results might be going wrong)

- **Why.**
  - **Pooled a.** Stage 184's seed agreement a is cross-fitted over all 1,552 subjects, and 1,121 of them are the
    subjects every encoder trained on. Stage 188 found each contrastive seed's own part memorised: its T1–FLAIR match
    is .57–.72 on training subjects and .13–.23 on new ones. So an arm that memorises more or less than its reference
    moves pooled a partly through subjects it trained on.
  - **The stages it judged.** Stages 201, 202, 205, 206, 220, 222 and 228 judged their arms by pooled a, against C or
    CV. Stages 222 and 228 also judge against the autoencoder ae20's .887 (table under rule E).
  - **What stage 219 found on the 431 new subjects.**
    - C's a_new is .658, not .724.
    - ae20's lead over C (+.184) is all specific to one scan: +.236 scan-specific, −.053 shared. On the content both
      scans show, ae20 sits below C, so "agree like ae20" is not a target there.
    - C's own seed problem lies inside the shared content: another seed reproduces 77% of what one seed's two scans
      share (s .566 of w .737).
  - **Two more problems.**
    - **ae20's checkpoint.** ae20 keeps, per view, the epoch with the lowest validation loss (`train_ae.py`, patience
      50). The validation split is 275 of the 431 new subjects, so its checkpoint was chosen on subjects the measure
      scores. The contrastive arms keep their last step. Stage 228's described "best" exports choose on the same 275
      (`warm.py --real` holds out the validation split). No arm trained on the 156 test subjects or chose a
      checkpoint on them.
    - **The intervals.** They resample subjects with the three seeds fixed and the readouts not refitted, so they
      leave out seed-to-seed variation. In stage 219's simulation of two arms drawn alike (431 subjects, three seeds
      each, 200 draws), the interval of Δa_new excluded 0 in 47% of draws, and that of Δs in 48%. (Computed 16 Dec
      about 12:40 from `stage219/sim.json`, before these rules.) The margin, not the interval, guards against seed
      noise.
  - **Known before these rules:** every stage read by 16 Dec 12:40.
    - That includes the pooled-a verdicts in rule E's table and stage 219's new-subject values for C, R and ae20.
      C: a_new .658, s .566, w .737. R: .685, .505, .589. ae20: .842, .513, .522. So R's and ae20's readings here
      are not blind.
    - Stage 228's arms are training; none of its results exists. *Withdrawn 16 Dec 12:58, before any result: stage
      228's nine training jobs left Run:ai at about 11:55, at steps 3,750–7,000 of 20,000, with nothing exported
      (`HANDOFF_log.md`, 16 Dec 12:40, desktop session 81035b23). Its arms exist only if the user has stage 228 rerun;
      the rules for them stand unchanged for that case.*
    - Stage 233 (half the training subjects, read on a_new and s) is written and building. This stage trains nothing,
      scores no arm of stage 233's, and does not overlap it.
- **Terms** (stage 219's).
  - **New subjects:** the bank's 275 validation and 156 test subjects, outside its 1,121 training subjects. Every
    readout below is cross-fitted over five folds within the 431 new subjects.
  - **a_new:** seed i's code predicts seed j's code, the same view (i ≠ j). It is stage 184's a: the K′ readout, every
    whitened direction of the target counted once, views read separately and averaged.
  - **s:** seed i's T1 code predicts seed j's FLAIR code and i's FLAIR code predicts j's T1 code, averaged (i ≠ j). It
    is the share of j's code that both scans show and another seed reproduces.
  - **w:** s with j = i: the share of a seed's code that its own T1 and FLAIR codes share.
  - **a_new − s:** what another seed reproduces but only one scan shows ("scan-specific").
  - **s / w:** of what a seed's two scans share, the share another seed reproduces.
  - Per arm, a_new and s are medians over the six ordered seed pairs, w over the three seeds.
- **Arms.** The exports on the cluster, unchanged, under its `adni/` folder; `…` stands for
  `adni_n4_96_codebatch_predict1_c20_20k`, and S for the seed (42, 1, 2 unless stated).

  | label | what | export |
  |---|---|---|
  | C | stage 131's recipe (A100) | `stage131/exports/…_j3_sS.npz` |
  | CV | the same recipe on V100 (stage 220) | `stage220/exports/…_j3_v100_sS.npz` |
  | AE | ae20: stage 157's 20-unit 2 mm autoencoder | `stage157/ae96_u20_sS/trained.npz` |
  | X201 | i-Mix (stage 201's X) | `stage201/exports/…_j3_imix_sS.npz` |
  | L201 | a linear code head (stage 201's L) | `stage201/exports/…_j3_linhead_sS.npz` |
  | Y202 | a cycling temperature (stage 202's Y); seeds 1 and 2 only, seed 42 was never exported | `stage202/exports/…_j3_taucycle_sS.npz` |
  | T196 | temperature .3 (stage 196's T, described by stage 202) | `stage196/exports/…_j3_tau03_sS.npz` |
  | N205 | channels halved | `stage205/exports/…_j3_bscale05_sS.npz` |
  | W205 | weight decay .1 | `stage205/exports/…_j3_wd01_sS.npz` |
  | D205 | head dropout .2 | `stage205/exports/…_j3_hdrop02_sS.npz` |
  | R206 | each view's code rebuilds its own scan | `stage206/exports/…_j3_recon_sS.npz` |
  | X220 | each view's code rebuilds the other view's scan (stage 220's X) | `stage220/exports/…_j3_xrecon_sS.npz` |
  | A222 | reconstruction alone on C's network | `stage222/exports/adni_n4_96_codebatch_predict0_c20_20k_j3_recononly_sS.npz` |
  | E222 | the InfoNCE on the autoencoder's encoder | `stage222/exports/adni_n4_96_codebatch_predict0_c20_20k_j3_aeenc_sS.npz` |
  | A222k, E222k | A222 and E222 at step 10,000 (described) | `stage222/exports_10k/…_sS_step10k.npz` |
  | P228, PJ228, PQ228 | stage 228's P, P−J and P−Q | `stage228/exports/adni_n4_96_codebatch_predict0_c20_20k_{j3_aerecon, j0_aerecon, j3_nores_aerecon}_sS.npz` |
  | P228k, PJ228k, PQ228k | the same at step 10,000 (described) | `stage228/exports_10k/…_sS_step10k.npz` |
  | P228b, PJ228b, PQ228b | the same at the kept checkpoint with the lowest validation reconstruction loss (described) | `stage228/exports_best/…_sS_best.npz` |

  - Stage 228's exports do not exist yet: its nine jobs are training. *Withdrawn 16 Dec 12:58, before any result: the
    jobs stopped at about 11:55 with nothing exported (see "Known before these rules"); a rerun needs the user's OK.*
    The job scores whatever is on the cluster when it runs and names what is missing. Stage 228's arms are then
    scored by the same scorer, unchanged, in a second job once they exist. Every value depends only on the codes, the
    folds and the resamples, and the last two are fixed by the number of subjects, so the first job's values do not
    change in the second.
  - Not included: stage 189's uniform batches and stage 196's stronger moves, which stage 228 cites as inert on pooled
    a. The same scorer can add them; that would be recorded here before any result.
- **Measure.** Stage 219's `recon_check.py` (f96c11f2fbc5): its pair plans (`cross_plan`) and statistics
  (`cross_sets`, `described`), through stage 205's copies of `seed_stability.py` (daf32adad324) and `batches.py`
  (101e156ede24), all unchanged.
  - Settings: K′, five folds within the new subjects (fold seed 141), every whitened direction once, views separately
    and averaged, medians over ordered pairs, 1,000 resamples of the new subjects shared by every arm (seed 184).
  - One addition, in this stage's code: the same cross-fitted predictions are also scored on the validation rows alone
    and on the test rows alone, with resamples drawn within each set (described).
- **Gates.** If G or T fails, nothing is read.
  - **G (the scorer):** C's, R206's and ae20's a_new, s and w reproduce stage 219's within .002.
  - **T (the exports):** every export holds the same subjects in the same order (1,121 training, then 275 validation
    and 156 test). An arm with fewer than two seeds on the cluster is not read, and is named.
  - **P (pooled replica, per arm):** each arm's pooled a (all 1,552 subjects, stage 184's design, the median over its
    ordered pairs) reproduces the median its stage reported, within .002 (values in rule E's table). It shows that the
    files scored are the ones the verdicts used. An arm that fails P is not read. Where no value was reported
    (stage 228's arms, if stage 228 has not been read), P is not checked, and that is named.
- **Margins**, set from stage 219's simulation before any result here: m is the larger of .03 and the 95th percentile
  of |Δ| between two arms drawn alike.
  - **a_new .03** (95th percentile .029), **s .03** (.027), **a_new − s .03** (.020), **w .035** (.034).
- **Verdict wording.** For a difference D = arm − reference in one statistic:
  - **more:** D ≥ m, with the interval above 0;
  - **less:** D ≤ −m, with the interval below 0;
  - **level:** |D| < m;
  - otherwise **unresolved**.
  - The medians are taken over the same pairs, so D(a_new) = D(s) + D(a_new − s) exactly.
- **Seeds, beside every value.**
  - Each seed pair's value is reported beside the median and its subject-resampled interval, with the pair's own
    interval: a_new and s per ordered pair (six) and per unordered pair (three: the mean of its two directions), w per
    seed (three). Y202 has one pair of seeds.
  - **Seeds separate** (reported with every comparison): every unordered-pair value of the arm lies on the same side of
    every one of the reference's (for w, every seed's value). A verdict of more or less whose seeds do not separate is
    named **seed-sensitive** beside it. Level verdicts carry no flag.
  - **One real draw of seed noise:** C against CV, stage 131's recipe on two GPU types (level on pooled a, stage 220).
    If |C − CV| ≥ m in a statistic, the margin understates real seed noise for that statistic, and every verdict on
    it is named **provisional**.
- **Rule E (does each earlier verdict on agreement stand on the new subjects?)**
  - Each ruled comparison below is read again on a_new, with its stage's wording and the margin .03. Rule S: agree
    more, no difference beyond seed noise, agree less, unresolved. Rules O, N and P: their own wording, with D and Δ
    taken on a_new. Rules J and Q are read only if rule P reads "the pipeline" (all or part), as in stage 228.
  - **Stands** if the new verdict is the earlier one; otherwise **changes**, with the new verdict named.

  | comparison | rule | pooled a: arm (reference) | earlier verdict (D) |
  |---|---|---|---|
  | AE − C | 184 S | .887425 (C .723885) | autoencoder more stable (+.164) |
  | X201 − C | 201 S | .684993 | agree less (−.039) |
  | L201 − C | 201 S | .651848 | agree less (−.072) |
  | Y202 − C | 202 S | .672383 (two pairs) | agree less (−.052) |
  | N205 − C | 205 S | .625697 | agree less (−.098) |
  | W205 − C | 205 S | .753918 | agree more (+.030) |
  | D205 − C | 205 S | .725641 | no difference beyond seed noise (+.002) |
  | R206 − C | 206 S | .774543 | agree more (+.051) |
  | X220 − CV | 220 S | .738247 (CV .733219) | no difference beyond seed noise (+.005) |
  | R206 − CV | 220 S | .774543 | agree more (+.041) |
  | A222 against CV and AE | 222 O | .715304 | not the objective (D_A −.018, Δ_A −.172) |
  | E222 against CV and AE | 222 N | .743810 | not the network (D_E +.011, Δ_E −.144) |
  | P228 against CV and AE | 228 P | not yet reported | pending |
  | PJ228 − P228, PQ228 − P228 | 228 J, Q | not yet reported | pending |

  - Described with the same wording: T196 − C (pooled .794930, +.071), CV − C (+.009), W205 − CV (+.021), AE − CV
    (+.154), A222 − C (−.009), E222 − C (+.020), A222k − A222 (.588586, −.127), E222k − E222 (.769924, +.026), and
    stage 228's step-10,000 and best exports against their last step.
- **Rule H (where each difference lies)**, for every comparison above, ruled or described. The verdicts on D(s),
  D(a_new − s) and D(w) are named by this table, checked in order:
  1. D(s) more and D(w) not less: **more of the shared content reproduced**. For an arm against its reference this is
     a fix for the seed problem in the shared content.
  2. D(s) more and D(w) less: **more reproduced of a smaller shared content**.
  3. D(s) less and D(a_new − s) more: **shared content traded for scan-specific agreement** (stage 219's reading of R,
     "shared content displaced").
  4. D(s) less otherwise: **less of the shared content reproduced**.
  5. D(s) level and D(a_new − s) more: **more scan-specific agreement only**.
  6. D(s) level and D(a_new − s) less: **less scan-specific agreement only**.
  7. D(s) level and D(a_new − s) level: **no difference in either part**.
  8. Anything else: **unresolved**.
- **Reading for the set (fixed before results).**
  - Each arm's rule H reading against its stage's reference is the stage's answer for that arm on new subjects.
  - If no arm reads 1, no recipe change tried in stages 201–228 fixes the seed problem in the shared content.
  - Whatever the readings, the handoff proposes to the user that section 8's rows built on pooled a carry this stage's
    new-subject values. If AE − C reads 3, 4 or 5, it also proposes that ae20 stop serving as an agreement target.
- **Described.**
  - Per arm: a_new, s, w, a_new − s and s / w, with intervals; P (variance-weighted) beside each; the number of target
    directions another seed predicts at R² ≥ .9 and ≥ .5 (a_new and s); pooled a beside a_new.
  - **Validation (275) against test (156) rows,** for every arm and statistic, from the same predictions, with
    intervals drawn within each set. No margin is set for either set alone.
  - **The selection check:** each arm's a_new on the validation rows minus its a_new on the test rows. If ae20's
    exceeds the median over the last-step contrastive arms by at least .03, ae20's validation choice is named as
    raising its validation rows, and every comparison with ae20 is also given on the test rows. Otherwise the
    431-subject reading stands for ae20. Stage 228's best exports are read the same way.
  - ae20's chosen epoch, epochs run and stopping, per view and seed (its `training.json`; aggregates).
  - **The checkpoint policy:** step 10,000 against step 20,000 (A222, E222, stage 228's arms), and stage 228's
    best-validation exports against their last step.
- **Plain explanations, named before the results.**
  - **Seed noise:** three seeds per arm (Y202 two). The margins are the null's; C − CV is one real draw.
  - **The readout's fitting set.** On the new subjects each readout fits on about 345 subjects, not about 1,242 as
    when pooled. So a_new sits below pooled a for every arm for that reason alone, memorised or not: ae20, which
    memorises nothing, also drops (.887 to .842). Arms are compared at the same n.
  - **The checkpoint choice:** ae20 and stage 228's best exports choose on the validation rows, so the validation and
    test rows are read apart.
  - **The GPU:** C ran on A100 and every other contrastive arm on V100. Each comparison keeps its stage's reference;
    C − CV is described.
- **Expectation (before results), low confidence.**
  - Gates pass.
  - Rule E: R206 − C changes to "no difference" (stage 219 read Δ_new +.027 [+.018, +.037]); W205 − C changes to "no
    difference"; X201 − C changes to "no difference" (i-Mix memorises far less, so part of its pooled deficit is C's
    training subjects); the "agree less" verdicts of L201, N205 and Y202 stand; stage 222's O and N stand.
  - Rule H: R206 and X220 read "shared content traded for scan-specific agreement", with w less (their T1–FLAIR match
    on new subjects is lower, stage 220's V); A222 and E222 "less of the shared content reproduced"; T196 "more of the
    shared content reproduced" (at anatomy's cost, stage 196); the rest level. AE − C as stage 219. No arm other than
    T196 reads 1.
  - The selection check: ae20's validation-minus-test a_new within .03 of the last-step arms'.
  - Reasons: stage 219's split, stage 220's V and stage 188's memorisation.
- **To build.**
  - `rescore236.py`: `score` (cluster, CPU) and `rules` (PC). Stage 219's `recon_check.py` and stage 205's
    `seed_stability.py`, `batches.py` and `memorisation.py` are copied unchanged beside it; the submit script checks
    their checksums.
  - Tests: every verdict and reading on made-up values; the row-split scoring equals `plan_pairs` exactly on all rows;
    `score` and `rules` end to end on stand-in exports with made-up subject IDs, run as subprocesses so the exit status
    is checked.
  - Dry run: the exports are present, no stage 236 folder or job exists on the cluster, and Run:ai is logged in.
- **Runs as** one CPU Run:ai job (`burden-s236`) reading the exports where they are, then a second for stage 228's arms
  once they exist. Only aggregates come back (`score.json` and logs, checked for anything shaped like a subject ID).
  Each job needs the user's OK.
- **Built (16 Dec about 12:55; desktop session 9d193a28; no ADNI result seen).** Not submitted: the job needs the
  user's OK.
  - **Files.** `rescore236.py` c54e9b0643b7 (`score` on the cluster, `rules` on the PC; it also keeps every pair's record on all new rows, as stage 219 did); `test_rescore236.py`
    116dcf10d65f; `job_s236.sh` 56b1738b1f17; `submit_s236.sh` d564b85f1896. Beside them, unchanged: stage 219's
    `recon_check.py` (f96c11f2fbc5) and stage 205's `seed_stability.py` (daf32adad324), `batches.py` (101e156ede24)
    and `memorisation.py` (ae0cecd5ed06).
  - **What the scorer does.**
    - Each arm's pooled a over all 1,552 subjects (gate P).
    - On the new subjects, one cross-fit per predictor (stage 219's `cross_plan`), scored on all 431 rows, on the 275
      validation rows and on the 156 test rows. On all rows this equals `plan_pairs` exactly (a test checks it).
    - Per arm and statistic, every ordered pair's value with its own interval, the unordered pairs (w: the seeds),
      and the shared-direction counts. Every comparison's D for a_new, s, w and a_new − s, with intervals from the
      shared resamples and whether the seeds separate.
    - ae20's chosen epochs from its `training.json`.
  - **Made explicit in code, before any result.**
    - "The last-step contrastive arms" of the selection check are the arms trained with the InfoNCE and exported at
      step 20,000: C, CV, X201, L201, Y202, T196, N205, W205, D205, R206, X220 and E222. The arms whose checkpoint was
      chosen on the validation rows are ae20 and stage 228's three best exports.
    - "Seeds separate" counts the values on each side. Y202 has one seed pair (one value for a_new, s and a_new − s,
      two for w), so its separation is a weak check, and the output says how many values each side has.
    - Rule H treats an unresolved D(w) as "not less" (the rule's letter).
  - **Found while building, before any result: the per-arm interval sits below its point.** At this design
    (431 subjects, 20 units; two simulated arms drawn alike, `recon_check.sim_codes`), stage 184's resampled a sits
    about .015 below the point for a_new, s and w. Resampled rows repeat, which biases each resample's a down. So the
    percentile interval of one arm's median can miss its own point (for example .502 [.479, .494]).
    - Comparisons are differences, where the shift cancels (D's intervals in the same draws held their points), so no
      rule is affected.
    - Per-arm and per-pair spreads are therefore reported as ± half the interval's width, with the raw bounds kept
      in `score.json`. Each statistic also states how far its seed pairs span against that width.
    - The same simulation gave two arms drawn alike D(s) +.028 [+.017, +.037] and D(a_new) +.023 [+.014, +.034]:
      intervals clear of zero with no difference, below the .03 margin. This is the second problem in the Why above.
  - **Tests** (`python -m unittest test_rescore236.py` from the repo root; 10 pass in about 15 s):
    - each verdict word and rule H's eight readings on made-up values;
    - rules O, N, P, J and Q and stage 222's joint reading, checked equal to stages 222's and 228's own functions on
      a grid;
    - the row-split scoring equal to `plan_pairs` on all rows, and a subset scored from the same predictions;
    - D(a_new) = D(s) + D(a_new − s), and the pair counts (six ordered, three unordered, three seeds);
    - rule E's stands and changes, rule H's readings, the set's reading, the provisional flag, gates G and P, and the
      selection check, all on made-up scores;
    - `score` and `rules` end to end as subprocesses (exit status checked) on stand-in exports in the cluster's layout
      with ADNI-shaped made-up IDs, which never reach the output; Y202 with two seeds; stage 228 missing. Gate G fails
      on stand-ins, as it should; with the gates set to the stand-ins' own values, every section of the reading runs.
  - **Dry run passes** (16 Dec 12:53, rerun 13:00 after the last change, `dry_run.txt`): the tests pass, the copied modules are unchanged, all 47
    required exports are on the cluster (16 arms; Y202 two seeds), stage 228's 27 exports are not there yet, no
    `adni/stage236`, `stage236/` or `burden-s236` job exists, and Run:ai is logged in.
  - **To run** (each needs the user's OK): `bash out/burden_feasibility_20261102/causal/stage236/submit_s236.sh` (one
    CPU job, `burden-s236`, about 10 minutes; it waits, copies back `score.json` and logs checked for subject IDs, and
    writes `rules.txt`). Once stage 228's arms are exported: `TAG=s228 bash …/submit_s236.sh` (`burden-s236-s228`,
    `score_s228.json`, `rules_s228.txt`), which refuses if the scorer on the cluster has changed since the first job.
    That second job applies only if stage 228 is rerun (its jobs stopped at about 11:55 on 16 Dec).
- **Submitted 16 Dec 13:00 with the user's OK ("Submit it"):** `burden-s236` (CPU), by `submit_s236.sh` with the files
  checked above unchanged (`submit.log`). The script waits for the job (PID in `wait.pid`), copies back `score.json`
  and the logs checked for subject IDs, and writes `rules.txt`.
- **Read (16 Dec 13:20; desktop session 9d193a28).** `burden-s236` ran 13:00–13:12 in one attempt (`logs/score.log`).
  `score.json`, the logs, `rules.txt` and `rules.json` hold nothing shaped like a subject ID (checked). Read from
  `rules.txt` against the rules above.
  - **Gates.** G passes exactly: C's, R206's and ae20's nine values equal stage 219's to six decimals. T passes
    (1,121, 275 and 156 subjects in every export). P passes for all 16 arms: every pooled a equals its stage's to six
    decimals. Y202 is read on its two seeds. Stage 228's 27 exports are absent, so its arms and rules P, J and Q are
    not read. C − CV: a_new −.003, s +.004, w −.001, a_new − s −.007, all within the margins, so no verdict is
    provisional.
  - **Rule E: 6 of the 12 rulings stand, 6 change.**
    - **Stand:** AE − C agree more (+.184 [+.178, +.199]); X201 − C agree less (−.042 [−.069, −.019]); L201 − C agree
      less (−.036, seed-sensitive); Y202 − C agree less (−.104, one seed pair); N205 − C agree less (−.108);
      X220 − CV no difference (−.028 [−.040, −.018]).
    - **Change:** W205 − C agree more → no difference (+.019 [+.008, +.030]); R206 − C agree more → no difference
      (+.027 [+.018, +.037], seeds overlap); R206 − CV agree more → no difference (+.024 [+.016, +.032]); D205 − C no
      difference → agree less (−.035 [−.064, −.020]); 222 O "not the objective" → described (A222 agrees less than
      CV: D_A −.105 [−.198, −.058], Δ_A −.286 [−.383, −.241]); 222 N "not the network" → "the network, part of it"
      (D_E +.084 [+.076, +.096], Δ_E −.097 [−.109, −.090]); stage 222 together, "neither swap moves agreement" →
      described as it comes (O described; N part of it).
    - **Near the margin (within .006):** D205 −.035, R206 − C +.027, R206 − CV +.024, X220 − CV −.028. Their rule E
      wording rests on the margin. Their rule H readings do not: D(s) is at least .056 from 0 in each.
  - **Rule H, each arm against its stage's reference** (D(s), D(a_new − s), D(w)):
    - AE − C **3** (−.053, +.236, −.214); X201 − C **3** (−.113, +.071, −.216); L201 − C **4** (−.055, level +.019,
      −.065); Y202 − C **3** (−.159, +.055, +.036 more; one seed pair); N205 − C **4** (−.101, level −.008, −.103);
      W205 − C **7** (+.017, +.002, +.031, all level); D205 − C **3** (−.118, +.083, level −.031); R206 − C **3**
      (−.060, +.087, −.148); R206 − CV **3** (−.056, +.080, −.149); X220 − CV **3** (−.061, +.034, −.156; the
      scan-specific part is .004 past the margin, and without it the reading is 4); A222 − CV **3** (−.318, +.213,
      −.477); E222 − CV **5** (level +.022, +.062, −.048 less).
    - **Described:** T196 − C **1** (+.090 [+.075, +.107], −.003, +.095; seeds separate on s and w); CV − C 7;
      W205 − CV 7; AE − CV 3; A222 − C 3; E222 − C 5; A222 − AE 4; E222 − AE 1 (+.070, −.167, +.167); A222k − A222 4
      (its scan-specific part unresolved); E222k − E222 7.
  - **Reading for the set.**
    - **No arm reads 1 against its stage's reference,** so no recipe change tried in stages 201–228 fixes the seed
      problem in the shared content. On the shared content every ruled arm is level (W205, E222) or below its
      reference. Where an arm gains, it gains scan-specific agreement: R206 (+.087 against C), X220 (+.034 against
      CV), E222 (+.062 against CV).
    - **AE − C reads 3,** so the handoff proposes to the user that ae20 stop serving as an agreement target.
    - **The handoff proposes to the user** that section 8's rows built on pooled a (stages 201, 202, 205, 206, 220 and
      222) carry these new-subject values.
  - **Described.**
    - **Seed pairs against the interval.** On a_new, C's six ordered pairs run .628–.706 (unordered .644–.681). That
      span is 2.0 times the width of C's subject-resampled interval (±.009). The ratio is 1.9 for ae20, 2.2 for R206,
      2.5 for E222 and 4.5 for T196 (pairs .671–.804). On s, C's span is 0.9 times. So for a_new the interval leaves
      out about half the seed spread, as the audit said. The margins, from the null, still cover C − CV.
    - **Validation against test rows.** Every arm agrees less on the 156 test rows than on the 275 validation rows
      (a_new: the last-step contrastive arms +.020 to +.100, median +.031). That is shared by every arm, so it comes
      from the test rows or their smaller number. **Selection check:** ae20's difference is +.009, under the median,
      so its validation-chosen epoch shows no sign of raising its validation rows. The 431-subject reading stands
      for ae20.
    - **ae20's training:** best epochs 33–104, each run stopped by patience 50 after 83–154 epochs; validation loss
      T1 .259–.261, FLAIR .314–.316.
    - **Checkpoint policy:** at step 10,000 against 20,000, A222k − A222 reads 4 (both seeds unstable: A222k's
      ordered-pair intervals ±.09 to ±.20), and E222k − E222 reads 7.
  - **Expectation.**
    - **Right on:** the gates; W205 and R206 changing to no difference; L201, N205 and Y202 standing; R206 and X220
      reading 3 with w less; T196 reading 1; AE − C as in stage 219; the selection check.
    - **Wrong on:** X201 (its "less" stands; no difference was expected); stage 222's O and N (both change; they were
      expected to stand); D205 (changes to less, not expected); A222 and E222 (3 and 5, not 4); "the rest level"
      (X201, Y202 and D205 read 3; L201 and N205 read 4).
