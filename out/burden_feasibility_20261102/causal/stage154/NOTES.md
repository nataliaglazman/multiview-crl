# Stage 154: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 10024–10198 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 154: does stage 141's gap survive when each autoencoder sees both scans, and what is the autoencoders' own left-over? (no training; rules written 7 Dec about 22:45, before its code ran and before any of its results; the user asked "can you explain why this is happening? or at least theorize? i would have guessed if there was no contrastive learning a decent amount of the autoencoder code would be spent on style", then said "Yes, draft rules" to a stage that redoes stage 141's gap with both views and names the autoencoder's left-over)

- **Why.**
  - Stage 141's P(Y | X) gives the predictor only the target's own scan (`code_to_code.read_pair`): the T1
    autoencoder predicts the T1 contrastive code, the FLAIR autoencoder the FLAIR one. A contrastive code is trained
    to agree with the other scan, so it can hold what the other scan shows and its own scan's autoencoder had no
    reason to keep. G counts that even when the other scan's autoencoder holds it.
  - Stage 148's leak check gives the autoencoders both scans. In its cluster log (the job still running), they
    predict .42 (C147) and .20 (C1) of the contrastive left-over's top five directions; its rules read over .10 as
    leaking.
  - The other direction: stage 148's swapped arm A1 (the 64³ autoencoder's left-over that the contrastive code
    cannot predict) is associated with 7 of 29 labels on B10 and with 13 once acquisition is in the base (log
    counts, not ruled). Stage 141 (described): the contrastive codes predict .50–.67 of each autoencoder's code, the
    other autoencoder .85–.92. Stage 125: the autoencoders read the T1 protocol at .20–.26, the contrastive codes at
    .03–.05.
  - This session's reading, untested: the autoencoders' own left-over is mostly acquisition style plus biology that
    only one scan shows (T1 grey/white contrast, FLAIR hyperintensities, each scan's quality). Both left-overs then
    correlate with cognition because ageing and disease touch the whole image. The theorem's "style" means "not
    shared by the two scans", not "irrelevant". This stage tests the parts that need no training.
- **Seen when these rules were written:** stage 148's log counts for C147 and C1 (all four bases) and for A1 on
  B10, B10 + acquisition and strong; C147's and C1's shares and leaks; stage 147's per-label table. Not seen: A1's
  strong + acquisition count, its share and leak, any naming of A1's left-over, any both-scan gap.
- **Part A0, the synthetic control (on the PC).** Stage 141's part A unchanged (stage 123's bundles, 1,000
  subjects, five fixed folds, the same partners and predictors per seed), except that every predictor and every
  partner gets both views side by side. The target is still one view; the views are read separately and averaged.
  - The known answer: the autoencoder misses burden's own part in both views (stages 123 and 136), so a both-view
    gap must stay open, and the own parts must close it.
  - **Rule P2: does the both-view gap still see a gap that is there in both views?** At 10 and 16 units:
    - **Sees it** if the median both-view gap is at least .02 at both widths, every contrastive seed's gap is above
      0, and adding every factor's own part (`z_own`, stage 135's `augment`) closes at least half of the median at
      both widths.
    - **Blind** if the median is below .01 at both widths.
    - Otherwise partly. 8 units is described.
  - Described: the both-view gap with burden's own part alone added, and the same-view gap beside it.
- **Part A, ADNI: rule V.** Stage 141's part B with both views:
  - Targets: seeds 42, 1 and 2's 20-unit codes (stage 131's 3 mm exports), each view read separately.
  - Partners: the other two seeds, each view cut to its top 14 components (fitted on the training subjects), both
    views side by side (28 columns).
  - Predictors: the 64³ and the 16³ autoencoder, each with both views side by side (28 columns).
  - Fitted on the training split, read on validation and test (1,121 and 431 subjects), with stage 141's 1,000
    paired bootstrap resamples. G_both is the median gap over the three seeds, per autoencoder.
  - **Rule V: does the gap survive when the autoencoder sees both scans?** Read only if P2 sees it (with a caveat if
    partly; not read if blind).
    - **Survives** if, for both autoencoders, G_both ≥ .05 with its interval above 0, and G_both is at least half
      of stage 141's G (.070 for the 64³, .052 for the 16³).
    - **Per scan only** if G_both ≤ .02 for both, each interval's upper end at most .05.
    - Otherwise partly.
  - Described: both autoencoders and both views as one predictor (56 columns, against the 28-column partners); each
    target view separately; the other scan's autoencoder alone (the T1 code from the FLAIR autoencoder, and the
    reverse); the image's 64 components with both views; ridge beside the kernel.
- **Part B, the autoencoder's own left-over: rules D, N and X.**
  - The content: stage 143's `content` with stage 148's A1 roles. Y is the 64³ autoencoder (seed 42), E the
    contrastive seed 42 cut to its top 14 components, and the partners the 64³ autoencoder's seeds 1 and 2 (stage
    148's part A). Per view, on all 1,552 subjects, in stage 141's five folds. R̂_A1 is the part of the
    autoencoder's code that the contrastive code cannot predict and the other autoencoder seeds can.
  - Stage 143's label families, readout, **rule D** (concentrated ≥ .60, diffuse < .40), **rule N** (named, shared,
    weakly named, unnamed; scan statistics and geometry by their gain over anatomy) and maps (described), unchanged,
    on R̂_A1.
  - **Rule X: is each left-over specific to its own scan?** For each view and each left-over (R̂_A1, and stage
    143's contrastive R̂ as the reference):
    - Its top three scores are residualized on acquisition (stage 143's one-hot family; ridge, out of fold).
    - Each scan's image (its 64 components, stage 141's `image`) reads the residuals: stage 105's kernel readout,
      pooled R² over five folds.
    - Specificity S = R²(own scan) − R²(other scan), averaged over the views.
    - **Unreadable** if the own scan reads R̂_A1's residuals below .10 in both views.
    - **Scan-specific** if S ≥ .10 for R̂_A1 and S ≤ .05 for the contrastive R̂.
    - **Not scan-specific** if S ≤ .05 for R̂_A1.
    - Otherwise partly.
  - Described: rule N's wording for directions 2 and 3; every family's R² per direction and view; plasma; X without
    the acquisition step; X's S for each whole code (both autoencoders, seed 42's contrastive code) as references;
    R̂_A1's share beside stage 148's.
- **Replicas** (otherwise that part is not read):
  - A0: stage 141's same-view synthetic gaps, every seed and width, within .005.
  - A: stage 141's same-view G (+.140, +.103) and each seed's gap within .005.
  - B: stage 143's contrastive shares (.062 / .057 with both autoencoders, .164 / .159 with the 64³) within .005.
    R̂_A1's shares are checked against stage 148's A1 shares (within .005) once its `score.json` is back.
- **Expectation** (written before any result; confidence low):
  - P2 sees it, with the synthetic both-view gap about half the same-view one (the other view's autoencoder reads
    the factors this view's under-reads), closed by the own parts.
  - V partly or survives: G_both a quarter to a half below stage 141's G (about .07–.10 for the 64³, .05–.08 for
    the 16³), going by stage 148's C1 leak (.20). With both autoencoders and both views together, about .03.
  - D partly or concentrated. N names R̂_A1's first direction by acquisition, or shares it between acquisition and
    scan statistics, at least in T1; the views may differ.
  - X scan-specific: the own scan reads R̂_A1 .10–.20 better than the other; the contrastive R̂ within .05, or
    lower from its own scan.
  - Maps: T1 along the cortical ribbon and grey–white boundary, FLAIR in periventricular white matter; the brain's
    edge instead if acquisition dominates.
  - The reading is wrong if N names R̂_A1 by anatomy or leaves it unnamed with acquisition under .10, or if X is
    not scan-specific.
- **Run.**
  - A0 on the PC: CPU, `nice -n 10`, two threads per process, after S16 and stage 153's runs and never beside a
    report audit (check `ps` and this section's tail first). About 15–30 minutes.
  - A and B: one CPU-only Run:ai job (`burden-s154`), submitted only with the user's OK and after stage 148's job
    ends (it uses 148's two new autoencoder seeds, and their A1 share is B's replica). It reads the 3 mm exports, the
    three 64³ autoencoder seeds, the 16³ autoencoder, the bank's images and the tables on the cluster. Only
    `score.json` and `maps.npz` (aggregates, checked for subject IDs in the job) come back.
  - The code is built after these rules: `causal/stage154/both_views.py`, with pinned copies of stage 141's
    `code_to_code.py`, stage 143's `name_content.py`, stage 148's `swap_tests.py` and their modules. Tests on
    stand-in data come first: V must read "per scan only" when the other view's predictor holds the target's content
    and "survives" when it does not; X must separate a scan-specific signal from a shared one.
- **Built 7 Dec about 22:57, before any result** (`causal/stage154/`; the user said "Yes, build it").
  - `both_views.py`, with pinned copies of stage 148's thirteen modules (same sha256 as stage 148's). Parts A0 and A
    call stage 141's functions unchanged (`one_task`, `width_statistics`, `read_pair`, `gap_block`); "both" gives the
    predictor and the partners both views side by side, and the target stays one view. Part B builds R̂_A1 from
    `swap_tests.ARMS["A1"]` with stage 143's `content`, and stage 143's contrastive R̂ with its `build`; A1's top
    three directions go through stage 143's families, readout and rules D and N unchanged.
  - Choices fixed before any result:
    - X residualizes on acquisition with ridge (stage 143's penalty grid, one penalty per direction, five folds seeded
      154). It reads on the subjects with acquisition labels. The readout's pooled R² standardizes each direction, so
      the three weigh equally.
    - V's halves are half of stage 141's G as its `score.json` holds it.
    - The described "other scan's autoencoder alone" is read against the target view's partners (stage 141's
      ceiling).
    - Part B is read only once R̂_A1's shares match stage 148's A1 shares. Until stage 148's `score.json` is back,
      the rules print B's numbers and say "pending".
  - Tests (`test_both_views.py`, 19, on stand-ins; about 2 minutes on 2 threads) pass:
    - V reads "per scan only" when each view's autoencoder lacks a factor the other view's holds (both-view G under
      .02 against own-view G over .05), and "survives" when both views lack it.
    - X separates a scan-specific left-over (S over .4) from a shared one (|S| under .05), and calls a left-over
      that is pure acquisition unreadable (raw own-scan R² over .5, residual under .1).
    - The same-view mode reproduces stage 141's synthetic and ADNI numbers exactly, and R̂_A1's shares equal stage
      148's `arm_content`.
    - In a stand-in where each view's autoencoder lacks a different factor, the both-view synthetic gap fell to .007
      from the same-view .15, so P2 does not call that "sees it".
  - Run: `run_a0.sh` uses stage 155's busy check (no heavy report on the PC, load under 8). It then runs the tests,
    A0 (6 jobs × 2 threads, nice 10, into `synthetic.json`) and P2 (into `rules_synthetic.txt`).
    - About 23:10, after the S16 session's warning (pool workers pinned to two cores, section 5's 23:02 note), a
      guard (PID 3448354; log `causal/stage154/affinity_guard.log`) checks every process under `run_a0.sh` once a
      minute. It runs `taskset -a -p -c 0-15` on any whose threads are restricted, and nothing else. A0's workers
      import no torch, and the runner's mask was 0-15.
- **Read 8 Dec about 08:15** (`causal/stage154/rules.txt`, `rules_synthetic.txt`, `figures/`). A0 ran 01:27–01:37
  after S16; the guard found no pinned process. The job ran 00:27–00:36; its watcher skipped the rules because A0 was
  not done, so they were run by hand at 08:10.
  - Replicas: A0 75 of 75 gaps exact; A 8 of 8 exact (G .140 and .103); B stage 143's shares 4 of 4 and stage 148's
    A1 shares 2 of 2 (.463 / .414).
  - **P2: sees it.** Both-view synthetic gap .042 / .049 / .120 at 8 / 10 / 16 units (same-view .058 / .066 / .150);
    every seed above 0; own parts close .75 / .68 / .67. Giving the autoencoder both views removes a fifth to a
    quarter of the synthetic gap, and the rest is burden, as built.
  - **V: partly.** 64³: G_both .062 [.045, .078], above .05 but under half of .140 (.070). 16³: G_both .005
    [−.008, .018], i.e. per scan only. Described: per view, 64³ .059 / .064 and 16³ .010 / .001; both autoencoders
    with both scans (56 columns) −.042 [−.054, −.028], so together they predict the contrastive codes better than
    the other contrastive seeds do; the other scan's autoencoder alone .179 / .154; the image with both scans .020
    [.009, .034]; ridge G_both .217 / .203.
  - **D: concentrated** (top three directions .57 in T1, .63 in FLAIR; mean .60).
  - **N: named by geometry, in both views (reads as nuisance).** First direction: geometry over anatomy .66 (T1)
    and .73 (FLAIR), every other family under .10; directions 2 and 3 named or weakly named by geometry too; plasma 0.
    Geometry here is each scan's brain-mask size and centroid in the box, beyond FreeSurfer's anatomy.
  - **X: scan-specific.** R̂_A1 is read from its own scan's image at .85 / .88 and from the other's at .37 / .40 (S
    +.48; +.52 without the acquisition step); the contrastive left-over .35 / .33 and .40 / .39 (S +.01). Whole codes:
    ae64 +.23, ae16 +.21, the contrastive seed 42 +.03.
  - Maps: every direction correlates with large parts of the brain (first directions 51% and 39% of voxels beyond the
    shuffle threshold, peaks r .54 / .59), as a global geometry signal would.
  - Against the expectation: P2 and X as expected; V lower than expected for the 16³ (gone, not .05–.08); N named by
    geometry, not acquisition (acquisition under .10 everywhere). By the rules' own test the reading is not wrong
    (not anatomy, X scan-specific), but the left-over is where and how big each scan's brain is, not scanner
    protocol or scan-only biology.
  - What it means: stage 141's "the autoencoder misses contrastive content" was mostly the one-scan comparison; only
    the 64³ autoencoder keeps a small gap. Stage 148's A1 associations (13 of 29, not_white .098) come from a
    left-over that is each scan's brain geometry; brain size and head position can track age, atrophy and
    population.
  - The ADNI job: `job_s154.sh`, `submit_s154.sh` and `wait_s154.sh`.
    - `submit_s154.sh` checks the pinned modules, the replicas' sources (stage 141's `synthetic.json` and
      `score.json`, stage 143's `score.json`), the tests, every input on the cluster (the bank's PCA bases among
      them) and Run:ai. It refuses until stage 148's log ends with DONE. `DRY=1` makes the checks only.
    - Not submitted: it needs the user's OK.
  - 7 Dec about 23:00: **submission approved** ("Yes, after 148"), and queued with `after_148.sh`.
    - Inputs checked read-only on the cluster at 22:59: all 25 there, the four table checksums as expected, no
      `adni/stage154` yet.
    - The Run:ai token had expired, so the script waits for stage 148's DONE and then for a working `runai login`.
      It stops without submitting if stage 148's logs show an error, or after 36 hours. The user logged in again at
      about 23:02, and the job listing works.
    - Seen after the build, while reading stage 148's log for the job's timing: A1's strong + acquisition count (13
      of 29), its content shares (T1 .463, FLAIR .414; replica B's target) and its leak (.048). Nothing in this stage
      changed after that.

