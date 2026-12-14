### Stage 201: two remedies for memorisation from the literature, at 2 mm: i-Mix (X) and a linear code head (L) (training; rules written 13 Dec about 20:33, before this stage's code exists or any of its runs; the user said "Okay let's do that" to the proposal of one stage with these two arms, three seeds each, scored with stage 196's rules and run overnight, multiview-crl-e0)

- **Why.**
  - Stage 196: neither stronger shifts and rotations (M) nor a softer InfoNCE (T) fights memorisation. T makes the
    seeds agree more, but its code reads less anatomy.
  - The literature (HANDOFF_log, 13 Dec 19:49) offers an explanation for both.
    - If the augmented views of different samples never overlap, the contrastive loss has many equally good
      minimisers, some useless downstream, and the architecture and training procedure pick among them (Saunshi et
      al. 2022; HaoChen & Ma 2023).
    - Our code tells training subjects apart almost perfectly (cross-view top-1 among training subjects .88–1.00 at
      step 20,000), so we are in that regime. Each seed landing on a different minimiser is the seed disagreement.
    - Contrastive learning generalises through augmentations that make different samples' views overlap (Wang et
      al. 2022). Bigger shifts and rotations never make two subjects overlap, which fits M's null.
  - Two remedies from that literature, each one change to stage 131's recipe:
    - **X, i-Mix (Lee et al. 2021).** Mixing one view of two subjects puts training points between subjects: the
      overlap the theory says is missing. Its authors report it helps most when the training set is small or good
      augmentations are not known, both true here.
    - **L, a linear code head.** The function class is the other lever. HaoChen & Ma 2023: a limited-capacity
      encoder can recover structure an expressive one misses. Saunshi et al.'s toy example: at the same contrastive
      loss, a linear model scores 99.5% downstream against an MLP's 74%. TailCode's head (pooled features → 100,
      LeakyReLU → 24 outputs) becomes one linear map. Meehan et al. 2023 find that with SimCLR-like losses the
      backbone also memorises, so this may not be enough.
  - **Known before these rules:** stage 196's results (all three arms), stages 184, 187–189 and 193, and the
    literature in the log entry. Nothing of either arm has been run.
- **Arms.** Stage 131's 2 mm recipe: `bank_n4_96 cold 20000 2000 --pool tail --t1key t1 --real --residual --jitter 3
  --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --content-units 20 --code-batches 500
  --code-neighbours 31 --seed S`. The trainer is a copy of the cluster's `warm.py` (69506dc92387, stage 131's) in
  `stage201/warm.py`, with two flags added, both off by default. With both off it must compute the recipe's loss
  (checked before submission: the original and the copy, same seed and stand-in bank, give the same loss at every
  step).
  - **C, the reference:** stage 131's codes, seeds 42, 1 and 2, not retrained (training is deterministic per seed).
  - **X:** `--imix`. Seeds 42, 1, 2.
    - Each step, after the shifts and rotations, one view of the batch is mixed: T1 on odd steps, FLAIR on even
      ones. Subject i's mixed scan is λ times its own plus 1 − λ times subject π(i)'s, in both channels (image and
      residual).
    - λ is one draw per step from Beta(1, 1) (uniform, the paper's default), and π is a random permutation of the
      batch. Both come from their own random stream, so the batches and moves draw as they would without the flag.
    - The mixed scans go through their view's encoder and TailCode with the batch's own statistics. TailCode's
      running statistics are left to the clean pass, so the exported code is standardised by clean scans as in C.
    - The global InfoNCE is taken between the mixed codes and the other view's clean codes. Both are standardised
      over the batch, with cosine similarity and the recipe's temperature (0.1), as in the recipe's loss. The
      targets are soft: λ on the subject itself and 1 − λ on its partner, in both directions (mixed to clean and
      clean to mixed). At λ = 1 it is the recipe's loss.
    - The clean pass keeps the recipe's cross-view prediction term and TailCode's statistics. Its InfoNCE is logged
      (as `global`, comparable with C's training loss), not trained.
  - **L:** `--linear-head`. TailCode's head becomes one linear map from the pooled features to its 24 outputs, in
    place of the two-layer MLP. Everything else as C. Seeds 42, 1, 2.
  - Both new arms keep a checkpoint every 2,000 steps (`--keep-checkpoints`) for later reads; the rules read step
    20,000. One A100 job per run, six in all. Each is exported as stage 131's were (`stage90/adni_width.py export`,
    04369a9e05ec), with the copy imported as `warm`, so a linear head loads.
- **Scoring:** stage 196's `remedies.py`, copied with its arm and run names changed and otherwise unchanged:
  - memorisation: stage 188's measure on each arm's seeds;
  - seed agreement: stage 184's a, every ordered pair within each arm;
  - anatomy: stage 187's readout, M over the 192 readable measures (whole table, all subjects, for the rule).
  - The same modules (`batches.py`, `memorisation.py`, `seed_stability.py`, hashes 101e156ede24, ae0cecd5ed06,
    daf32adad324) and the same settings (five folds, 1,000 subject resamples, stage 181's seed).
- **Gates** (stage 196's):
  - **G:** C's own-part drops, recomputed in the same job, equal stage 188's (.4894, .4446, .4603) within .005.
  - **A:** C's M (whole and own) equals stage 187's c20 (.185, .105) within .002.
  - **T:** an arm is read only with at least two seeds trained to step 20,000 and exported.
  - If G or A fails, nothing is read.
- **Rules, for each new arm (X and L) against C** (stage 196's, word for word):
  - **Rule B (memorisation).** Δ_B = C's median own-part drop − the arm's. Margin .08 (stage 188's simulation).
    - **Less memorisation:** Δ_B ≥ .08.
    - **No difference:** |Δ_B| < .08.
    - **More memorisation:** Δ_B ≤ −.08.
  - **Rule S (seed agreement).** D = the arm's median a over its ordered pairs − C's, with its interval from the shared
    resamples. Margin .03 (stage 184's null at n = 1,552 with three seeds per arm).
    - **Agree more:** D ≥ .03 with its interval above 0.
    - **Agree less:** D ≤ −.03 with its interval below 0.
    - **No difference beyond seed noise:** |D| < .03.
    - **Unresolved:** otherwise.
  - **Rule A (anatomy).** Δ_A = the arm's M − C's (whole table, all subjects), paired resamples. Stage 187's margins.
    - **Costs anatomy:** Δ_A ≤ −.03 with its interval below 0.
    - **Gains anatomy:** Δ_A ≥ .03 with its interval above 0.
    - **Level:** |Δ_A| ≤ .01 with its interval inside ±.03.
    - **Unresolved:** otherwise.
  - **Reading each arm (fixed before results):**
    - **Fights memorisation:** B less memorisation, S agree more, and A not "costs anatomy".
    - **Costs anatomy:** A costs anatomy, whatever B and S say.
    - **Less memorisation, no gain in agreement:** B less memorisation and S not "agree more".
    - **No effect:** B no difference and S no difference beyond seed noise.
    - Anything else is described as it comes.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds per arm; the margins come from stages 188 and 184's simulations at this n.
  - **A coarser code** (as T in stage 196): it would memorise less and agree more for that reason alone. Rule A reads
    anatomy directly. Described: cross-view top-1 among training and new subjects, the measures' own parts, and what
    stage 175's 64-unit autoencoders predict of each code.
  - **Mixed scans are not real brains (X):** a code trained on them may read less of real anatomy. Rule A shows it.
  - **Less training on clean pairs (X):** X never trains the InfoNCE on clean pairs. If it memorises less only because
    it discriminates clean pairs less, its training top-1 falls as T's did (described).
  - **Fewer parameters (L):** if L reads less anatomy, part of the reading lived in the head's hidden layer.
- **Described:** as stage 196: rule M on each arm alone; each arm's own-part and whole-code agreement among training
  and new subjects; M on held-out subjects and on the measures' own parts; the autoencoders' a onto each arm; each
  run's step-20,000 log lines (X's clean InfoNCE and its i-Mix loss both).
- **Expectations (before results).** My expectations were wrong for both of stage 196's arms, so all are low
  confidence.
  - X: fights memorisation (Δ_B ≥ .08, D ≥ .03, anatomy level), on the literature's small-data reports.
  - L: no effect; with SimCLR-like losses the backbone memorises too (Meehan et al. 2023).
- **Built (13 Dec 21:21, multiview-crl-e0).**
  - `warm.py`: the cluster's warm.py (69506dc92387) with `--imix` and `--linear-head` added (d826e988b995). `HERE` now finds `reference/flags.txt` in the nearest folder up, so the copy reads the recipe's flags from `stage201/` too.
  - `test_stage201.py` (10 tests pass): at λ = 1 the i-Mix loss equals the recipe's InfoNCE; at λ = 0 it equals the recipe's InfoNCE on the partners; it is linear in λ. The default head is the recipe's and takes the same random draws. A linear head's state loads into a TailCode built with the recipe's head.
  - `check_copy.py` → `check_copy.txt`: **CHECK COPY PASSES.** On a synthetic stand-in bank (64 training and 32 validation subjects of `bank_causal_nofield_sections4`, CPU, 6 steps, the recipe's flags), the original and the copy with both flags off leave all 75 tensors identical and equal reports. `--imix` trains, and its step-0 evaluation equals the original's. `--linear-head` trains and loads through `code_audit.load_run` with the copy imported as `warm`.
  - `remedies.py`: stage 196's with the arm and run names changed, plus one described-only addition: X's step-20,000 log line puts the trained i-Mix term before the clean InfoNCE, so both are read. `test_remedies.py`: 11 tests pass (stage 196's 10 with the arms renamed, plus that line).
  - Job scripts: `job_s201.sh`, `job_s201_score.sh`, `submit_s201.sh` and `wait_s201.sh` (stage 196's, adapted). The export runs `stage90/adni_width.py` with the copy first on the path; `stage90/` has no warm.py, which the submit script checks.
  - **Dry run:** every check passes up to Run:ai, whose login token on the cluster has expired. Nothing is submitted until the user logs in again.
- **Submitted (13 Dec 21:38, multiview-crl-e0).** After the user logged in to Run:ai again ("I've logged in"), `submit_s201.sh` passed every check, copied `warm.py` (d826e988b995), the job scripts and the scoring code into the checkout's `stage201/` (checksums checked), and submitted the six A100 jobs `burden-s201-{imix,linhead}-s{42,1,2}`. `wait_s201.sh` (PID 3996812, `wait.pid`) submits `burden-s201-score` once they end and reads the rules. The linear-head runs should take about as long as stage 196's (6–9 h); the i-Mix runs encode one view twice per step, so about 1.5 times that.
- **Read (14 Dec 05:35–05:40, multiview-crl-e0).** All six runs trained to step 20,000 and exported, each in one attempt started 21:39. A retried pod would have logged a refusal, since the job script will not overwrite a run. The linear-head runs ended 02:46–03:56 and the i-Mix runs 04:02–05:22. `burden-s201-score` ran 05:22–05:33. Nothing copied back holds a subject ID.
  - **Gates G, A and T pass.** C's own-part drops equal stage 188's exactly (.4894, .4446, .4603), and its M equals stage 187's c20 exactly (whole .185, the measures' own parts .105). Both arms have all three seeds.
  - **Arm X (i-Mix): LESS MEMORISATION, NO GAIN IN AGREEMENT.**
    - Rule B: less memorisation. Δ_B = +.404, five times the margin. X's own-part drops are .088, .052 and .056, against C's .489, .445 and .460.
    - Rule S: agree less. D = −.039 [−.048, −.032], just past the margin; a .685 against C's .724. The reading's "no gain" is in fact a small loss.
    - Rule A: level. Δ_A = −.005 [−.012, +.001]; M .180 against .185.
  - **Arm L (linear head): described as it comes (B more memorisation, S agree less, A level).**
    - Rule B: more memorisation. Δ_B = −.254. L's drops are .712, .729 and .714.
    - Rule S: agree less. D = −.072 [−.077, −.067]; a .652.
    - Rule A: level. Δ_A = +.005 [−.000, +.011]; M .190.
  - **Described.**
    - X's own parts hardly agree across the views, even on training subjects: .17, .06 and .07 (C .72, .57, .62; L .87, .87, .88). On new subjects they reach .08, .005 and .009 (C .23, .13, .16; L .16, .14, .17). X's drop is small because there is little agreement to lose. Rule M on each arm alone says both are memorised (X's shares .52, .91, .86; L's .82, .84, .81).
    - X's own parts are not smaller. The other two seeds' codes predict as much of X's code on new subjects as of C's: stage 188's cross-seed share is .83–.89 against .86–.88 (L .79–.81). So X's seed-specific part is mostly what stage 188 calls noise: it agrees between the views for neither training nor new subjects.
    - Weighted by variance, X's seeds share at least as much as C's: stage 184's P (kernel) is .828 against .810 (L .676). X's lower a comes from its weaker directions. Its 9th to 17th of 20 directions agree across seeds .82 → .36, against C's .85 → .54 (medians over ordered pairs and views). Its strongest eight are about as shared as C's (.98–.85 against .99–.87).
    - Whole-code agreement between the views on training subjects: C .96–.97, X .80, L .98. On new subjects: C .81–.82, X .68–.71, L .70–.71.
    - Anatomy on held-out subjects: Δ X −.009 [−.022, +.004], L −.005 [−.015, +.003].
    - Anatomy on the measures' own parts (37 readable): C .105, X .111, L .126. Δ X +.006 [−.001, +.014]; Δ L +.020 [+.013, +.027] (held-out +.019 [+.005, +.030]). Neither arm loses the finest anatomy (T lost .047 in stage 196), and L reads a little more of it.
    - The 64-unit autoencoders onto each arm (a, kernel | ridge): C .739 | .596, X .680 | .614, L .711 | .679.
    - Step 20,000:
      - cross-view top-1 among new subjects: X .80–.85, L .97–.98 (C .65–.93);
      - top-1 among training subjects: X .960–.975, L 1.00 (C .88–1.00);
      - held-out loss: X .72–.82, L .16–.23 (C .43–1.10);
      - training loss: X .17–.18 (its clean InfoNCE, logged, not trained), L .013 (C .02);
      - X's i-Mix loss: 2.23–2.56.
  - **Against the expectations.**
    - X: half right. It memorises far less with anatomy level, as expected, but its seeds agree a little less, not more.
    - L: wrong. I expected no effect; it memorises more and its seeds agree less.
  - **Plain explanations.**
    - Seed noise: X's Δ_B is five times stage 188's margin and L's three times. L's D is more than twice stage 184's margin; X's D is just past it (its interval ends at −.032).
    - A coarser code does not fit X. A coarser code memorises less and agrees more, as T did in stage 196 while losing the finest anatomy. X agrees less and keeps the finest anatomy.
    - Mixed scans are not real brains (X): ruled out by rule A.
    - Less training on clean pairs (X): partly. X still tells training subjects apart (top-1 .960–.975; T fell to .32–.67), but less confidently. Its clean training loss is .17–.18 against C's .02 at the same temperature, and its whole code agrees less between the views.
    - Fewer parameters (L): ruled out; L reads no less anatomy.
  - **What it means.**
    - Neither remedy makes the seeds agree. By a, which counts every direction once, both make them agree less.
    - i-Mix removes most of the memorised identity at no cost to anatomy. The seed-specific part does not become shared, though. It becomes variance that matches neither the other view nor the other seeds, mostly in the code's weaker directions.
    - Taken with stage 196, memorisation and seed agreement move separately. A softer loss raised agreement without changing memorisation; i-Mix lowers memorisation without raising agreement. Removing memorisation does not by itself make the code consistent across seeds.
    - A linear head memorises more and agrees less, though it tells new subjects apart best (top-1 .97–.98).
    - Each run's checkpoints (every 2,000 steps) stay on the cluster in `adni/runs/`.
