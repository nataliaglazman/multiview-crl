# Stage 90: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2560–2979 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 90: the label-free width on ADNI (rules written 30 Nov about 10:15, before any of its results; the user asked for it)

- **Why.** The method needs ADNI's |C| twice: to train slightly wide (about |C| + 3) and to chart down (to |C| + 1).
  - The procedure, agreed on 30 Nov after stage 89, has three steps:
    1. a first guess from the chart's width of any wide code;
    2. three seeds at the guess + 3, the cross-seed pick, and its chart's width k;
    3. the pick charted at k + 1.
  - On the synthetic banks the chart's width read within one of |C| in all 20 parents that stage 89 tabulated
    (10–16 units, both banks, complete or not). From parents |C| + 3 wide it read exactly |C| in 9 of 9 complete
    codes.
  - ADNI has no |C| to check against. So its rules ask two things: is the reading stable and sharp, and does the
    chart keep what the code shares? Part A first checks that the rule survives ADNI's smaller sample.
- **Terms.**
  - The chart's width (stage 84 B's rule): the smallest charted width whose worst-direction 95% rebuild bound is at
    most .10.
  - The band: the thresholds that give the same width (stage 89 B).
  - The knee: the width after the largest one-step drop in the bound. It was post hoc in stage 89; here it is
    described only, never a rule.
  - The cross-seed score: a code's smallest q over the other codes of its group (`panel_check.py`; stage 84 A).
  - s: the number of shared canonical directions that chart_check's step 1 keeps.
- **Subjects, as ADNI has them** (kept: 1,121 / 275 / 156 training / validation / test).
  - Charts and the score's kernel maps are fitted on training subjects. A fifth of them (224) are held out for early
    stopping, as chart_check holds out 400 of 2,000.
  - Certificates and scores are read on the 431 validation and test subjects. Nothing in training reads them:
    validation subjects only feed the logged evals.
  - Charts follow chart_check's steps 1–2 and its certificate, otherwise unchanged (5 restarts).
- **A, the rule at ADNI's sample size (fixed bank; PC; no training).**
  - Parents: stage 84's five 10-unit codes (seeds 42, 2, 3, 4, 5; s4 fails, the others hold). They come from their
    stage 75 exports in `causal/pool/`, as stage 84 B read them.
  - Each draw keeps 1,121 of the 2,000 training subjects and 431 of the 1,000 test subjects. Three draws (seeds 0, 1,
    2). Charts at 5, 6, 7 and 8 units.
  - Rule A:
    - works (the rule carries to ADNI's size) if it reads 7 in every holding parent in every draw (12 of 12);
    - fails if, in any draw, it reads 7 in two or fewer of the four;
    - is otherwise unresolved.
  - If A fails, B still runs (described only) and C waits for the user.
  - Described:
    - every bound, band and knee;
    - whether each chart holds, on all 1,000 test subjects (the hold rule as defined);
    - each 7- and 8-unit chart's cross-seed score against the other four parents, beside its parent's score. This is
      the synthetic evidence for rule 3's margins.
- **B, the first guess (ADNI; cluster; no training).**
  - Codes: the two 24-unit uniform-batch runs of stage 68's recipe, `adni_predict1_c24_20k` (seed 42) and
    `adni_predict1_c24_20k_s1` (seed 1; stage 73). The running-gauge arm is a different recipe and is left out.
  - Each view's code is exported for every split, with the gauge recomputed over clean training images (stage 73).
  - Each code is charted at every width from 2 to s − 1.
  - k0 = the reading of the code with the higher cross-seed score (each code scored against the other).
  - If k0 > s − 3, the parent has fewer than three directions to spare and is too narrow to judge. C then trains at
    32 units first, and its pick's reading becomes k0.
  - Described: the other code's reading, every band and knee, s, and each code's TwoNN (plain and on the sphere).
- **C, three seeds at k0 + 3 (ADNI; Run:ai; training).**
  - The recipe is stage 68's with code batches in place of uniform batches, as the method needs (finding 10):
    ```text
    --pool tail --t1key t1 --real --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units N --seed S;  20,000 steps, evals every 2,000
    ```
  - N = k0 + 3; seeds 42, 1 and 2. One A100 job runs the three side by side (about 3–3.5 hours, as stage 73).
  - The codes are exported and charted as in B, at every width from 2 to s − 1.
  - The pick: the top cross-seed score of the three. k1 = the pick's reading.
  - If k1 differs from k0 by two or more, C runs once more at k1 + 3, and its pick's reading k2 is compared with k1.
- **D, the final code.** The last pick charted at k + 1, where k is its reading. It gets a certificate and a
  cross-seed score against the other two codes of its pass.
- **Rules.** ADNI has no |C| to hit, so each rule asks for what the synthetic banks showed wherever the method worked.
  - Rule 1, a stable width: works if k1 is within one of k0, or, after the one repeat, if k2 is within one of k1. It
    fails if k2 is not within one of k1.
  - Rule 2, a sharp width: works if the pick's band at k contains .05–.15 (the 10-unit fixed-bank family's band was
    [.033, .172)); fails otherwise. If it fails, the width depends on the threshold: report the bound against width,
    and give k as "the width at .10", not as ADNI's |C|.
  - Rule 3, the chart keeps the shared content: works if the final chart's cross-seed score is at least its parent's
    minus .05; fails if it is below its parent's minus .10; otherwise unresolved.
- **Expectation, written before any result:**
  - A works. Complete 7-unit charts read .010–.033 at full size, so there is room under .10. Charts that hold score
    within .05 of their parents.
  - B: s is 24 or close; k0 is between 10 and 18; the two codes' readings are within two of each other.
  - Rule 1 works.
  - Rule 2 fails. Real anatomy, and the scanner that a session's two views share, should lower the bound gradually,
    with no step like the fixed bank's (.135–.31 at 6 units, .010–.033 at 7).
  - Rule 3 works.
- **Not in this stage:**
  - FreeSurfer anchors. The table (`data_local/freesurfer.csv`) is on the Mac, and its match to the scans is not
    built. They are the next check of the final code.
  - D's cross-width sweep on ADNI (about 24 runs).
  - The |C| + 1 test on fresh synthetic seeds (section 7, step 1).
- **Order and limits.**
  - A runs first, on the PC.
  - B and C each wait for the user's OK: copying scripts to the cluster, each Run:ai submission, and copying results
    back. Where ADNI-derived codes are charted, on the cluster or copied to the PC, is also the user's call.
  - Heavy parts run one at a time (THREADS ≤ 3). `runs/`, `run_pc.sh` and stage 86b are untouched.
  - On ADNI a session's two views share their scanner, so the shared content, and with it the width, includes
    acquisition.
- **Files:**
  - `adni_width.py`: export, chart, score, read, part A.
  - `tests/test_adni_width.py`: 15 tests.
  - `causal/stage90/`:
    - part A: `run_stage90.sh`, `part_a_draw{0,1,2}.json`, `part_a.txt`;
    - B: `job_b.sh`, `submit_b.sh`, `wait_b.sh`, and `b/` with B's aggregate reports.
- **Status, 30 Nov.**
  - A started about 10:28 on the PC (three draws side by side).
  - B was submitted at 10:33 as `burden-s90-b`, with the user's OK.
  - The user chose to run both the export and the charts on the cluster.
    - The four scripts the checkout lacks (`adni_width.py`, `chart_check.py`, `panel_check.py`, `pool_check.py`) were
      copied into its untracked `stage90/` folder, checksums checked.
    - ADNI's per-subject codes stay in the cluster checkout's `adni/stage90/`. Only aggregate reports come back.
  - B runs beside A, so B's reading counts as the first guess only if A works.
- **B, read 30 Nov 11:00** (`burden-s90-b` ran 10:33–10:58; `causal/stage90/b/b.txt`). The first guess is k0 = 17,
  pending A.

  | code | s | reads | band | knee | cross-seed score | TwoNN T1 / FLAIR (on the sphere) |
  |---|---|---|---|---|---|---|
  | `adni_predict1_c24_20k` (seed 42) | 24 | 14 | [.082, .113) | 7 | −.348 | 10.22 / 10.31 (9.77 / 10.05) |
  | `adni_predict1_c24_20k_s1` (seed 1), the pick | 24 | 17 | [.080, .123) | 13 | −.060 | 12.30 / 12.83 (11.98 / 12.52) |

  - **The pick and k0.** The pick is seed 1, the higher of two negative scores, so k0 = 17. That is not too narrow
    (17 ≤ s − 3 = 21). If A works, C trains three seeds at 20 units.
  - **No sharp width.** The bound falls steadily from about 1.1 at 2 units to .01 at 23, with no step like the fixed
    bank's. Both bands are narrower than .05–.15 (rule 2's test, formally applied to C's pick).
  - **The two seeds disagree:** they read 14 and 17.
  - **Expectation.** s 24 or close: right. k0 between 10 and 18: right. The two readings within two of each other:
    wrong.
  - **Why both cross-seed scores are negative** (described; the 11:30 reading below was corrected at 12:00 by B′).
    - The score is a worst-direction measure. Its ceiling is each code's own other view, read on the 431 validation
      and test subjects, which the encoder never saw.
    - That ceiling is only .28–.36 here (T1 / FLAIR), against about .9 on the synthetic banks.
    - At 11:30 this was read as "the weakest directions agree at only about r .55 on unseen subjects, because the
      codes memorize their training subjects". **B′ measured it directly, and that reading was wrong.**
      - On unseen subjects the 24 canonical directions agree at r .70–.98 (20 of 24 above .8).
      - On the held-out training subjects they agree at .85–.99.
      - So the codes memorize a little, but every direction stays clearly shared on new subjects.
    - The low ceiling belongs to the score's own measure: the worst generalized direction of a kernel map, chosen on
      training subjects and read out of sample. It is not the agreement of any canonical direction.
    - What stands: the score cannot pick a complete code on these codes.
- **Recorded 30 Nov about 10:26, before any of part A's draws: rule 3's margins may not fit.**
  - What was run: a smoke run of `adni_width.py part-a` checked the code end to end. It used draw seed 99 (not one of
    A's three), 7 units only and 1 restart. Its output is kept as `causal/stage90/smoke_draw99.json`.
  - What it showed: 7-unit charts that held scored .10–.34 below their parents' cross-seed scores, about as far as
    charts that failed (.17–.30).
  - A likely reason: a chart drops its parent's curve units, so a kernel map from it predicts another code's curves
    less well even when no content is lost.
  - So rule 3 is set from part A's scores before it is first applied (in D, after C), as follows.
    - If every holding chart's gap (chart minus parent) lies above every failing chart's, rule 3 works at or above
      the lowest holding gap and fails at or below the highest failing gap.
    - If the gaps overlap, rule 3 is described only.
  - No other rule changes.
- **A, read 30 Nov 11:25** (10:28–11:22; `causal/stage90/part_a.txt`). Rule A works, so B's k0 = 17 stands as the
  first guess.
  - **The rule reads 7 in every holding parent in every draw** (12 of 12) at ADNI's sample sizes.
  - **Bands:** 10 of the 12 holder bands contain .05–.15. The two misses are s3's [.054, .151) and [.040, .142).
  - **The knee does worse here:** it reads 7 in only 8 of 12 holder cases (6 in the rest). The post hoc knee idea
    from stage 89 is weaker at this size.
  - **Charts:** 7-unit charts of holding parents hold in 10 of 12 (s3 fails in draws 1 and 2). 8-unit charts hold in
    12 of 12: |C| + 1 again.
  - **The failing parent s4 reads 7 in all three draws** (6 at full size; its bound at 6 units is .102, .148, .129).
    At ADNI's size an incomplete code can read |C|.
  - **Rule 3 is described only, as recorded above.**
    - Holding charts' gaps (chart minus parent cross-seed score) run from −.278 to −.010.
    - Failing charts' gaps run from −.159 to −.001.
    - The two ranges overlap. A failing parent's chart sits close to its parent only because the parent's own score
      is already low.
  - **Expectation.** A works: right. Holding charts within .05 of their parents: wrong.
- **B′, a rule change: shared directions judged on unseen subjects.** Recorded 30 Nov about 11:45, before C and
  before any re-read result; the user asked for the re-read first.
  - **Why.** B showed that the ADNI codes partly memorize their training subjects. Chart_check's step 1 keeps a
    direction by its agreement on held-out training subjects, so it can keep directions that are shared only on
    subjects the encoder saw.
  - **From now on, on ADNI**, step 1 keeps a canonical direction only if its cross-view correlation on the 431
    subjects the encoder never saw (validation and test) beats both .5 and a shuffled-pairing null's 95th percentile
    on those subjects.
    - The directions are still fitted on the training subjects' fitting rows.
    - The charts, the certificates and the cross-seed score use the directions kept this way. Certificates and scores
      stay on the same 431 subjects.
    - This uses those subjects twice, mildly. The keep test asks whether a direction agrees across views; the
      certificate asks how well the chart rebuilds it.
  - **Effect on the procedure.**
    - B is re-read this way as B′: no training, one cluster job.
    - The B′ pick's reading replaces 17 as k0. The too-narrow test and C (k0 + 3) follow unchanged.
    - C's codes are read the same way.
  - **Described:**
    - each direction's correlation on unseen subjects, beside its correlation on the held-out training subjects;
    - how many directions pass .8 and .9 on unseen subjects;
    - the re-read charts' bands and knees.
  - **Expectation, written before the re-read.** On unseen subjects the weakest directions agree at about .55. So most
    directions still pass .5, and the reading moves little (within two of B's).
    - If so, ADNI's width is set by directions that are shared but mostly view-private on new subjects, which the
      chart has to rebuild.
    - How the chart should treat those is the user's call.
  - **Submitted 30 Nov 11:31** as `burden-s90-b2`, with the user's OK.
    - Built: `adni_width.py --agree-on unseen` (`unseen_variates`; 17 tests, two of them on a toy code that memorized
      one direction).
    - Scripts: `causal/stage90/job_b2.sh`, `submit_b2.sh`, `wait_b2.sh`.
    - The cluster's `stage90/adni_width.py` was replaced by this version (sha256 `6a74d7aa…`). With the default
      `--agree-on training` it behaves exactly as B's.
    - Reports come back to `causal/stage90/b2/`.
  - **B′, read 30 Nov 12:00** (11:31–11:54; `causal/stage90/b2/b2.txt`): nothing changes; k0 = 17 stands.
    - Every direction passes the unseen-subject test in both codes (24 of 24). The charts, bounds, readings (14 and
      17), bands and scores are B's exactly.
    - Unseen-subject agreement:

      | code | above .5 | above .8 | above .9 | lowest | held-out training subjects |
      |---|---|---|---|---|---|
      | `adni_predict1_c24_20k` | 24 | 20 | 9 | .70 | 23 of 24 above .9 |
      | `adni_predict1_c24_20k_s1` | 24 | 20 | 6 | .74 | 23 of 24 above .9 |

    - **Expectation:** "most directions pass .5 and the reading moves little". Right: all of them pass, and it does
      not move.
    - **Reading.** All 24 units of ADNI's codes carry shared content, with agreement falling gradually across
      directions. The chart's bound also falls gradually (B). So on ADNI the width is a tolerance on a smooth curve,
      not a sharp |C|: 14 or 17 at .10, depending on the seed.
    - Per the rules, C trains three code-batch seeds at k0 + 3 = 20 units.
- **C submitted 30 Nov 12:49** as `burden-s90-c`, with the user's OK. One A100.
  - Training: `adni_codebatch_predict1_c20_20k_s{42,1,2}`, three seeds side by side, in `adni/runs` and `adni/logs`.
    About 3.5–4.5 hours.
  - Analysis, in the same job (about 40 minutes):
    - export, then charts with B′'s keep test (chart codes saved);
    - the cross-seed score;
    - the read against k0 = 17 (rules 1 and 2);
    - D, the pick charted at k + 1 (`final_c.json`).
  - `adni_width.py` gained `final` (18 tests); the cluster's copy is now sha256 `04369a9e…`.
  - `causal/stage90/job_c.sh`, `submit_c.sh`, `wait_c.sh`. The watcher copies the aggregate reports to
    `causal/stage90/c/`.
- **C, read 30 Nov about 16:55** (`burden-s90-c` ran 12:50–16:44: training 3.5 hours, analysis 25 minutes;
  `causal/stage90/c/c.txt` and `final_c.json`). The pick reads k1 = 13, four below k0 = 17. So by rule 1, C runs
  once more at k1 + 3 = 16 units. That is a new Run:ai job and waits for the user's OK.

  | code | s | reads | band | knee | cross-seed score | TwoNN T1 / FLAIR (on the sphere) |
  |---|---|---|---|---|---|---|
  | `adni_codebatch_predict1_c20_20k_s42`, the pick | 20 | 13 | [.047, .243) | 10 | .207 | 11.12 / 11.63 (10.86 / 10.93) |
  | `adni_codebatch_predict1_c20_20k_s1` | 20 | 13 | [.063, .129) | 11 | .194 | 11.59 / 11.38 (11.07 / 11.02) |
  | `adni_codebatch_predict1_c20_20k_s2` | 20 | 10 | [.041, .419) | 10 | −.672 | 9.56 / 10.16 (9.15 / 9.87) |

  - **Rule 1: not decided until the repeat.** The repeat's pick reading, k2, is compared with 13. Within one, rule
    1 works; otherwise it fails.
    - The two top codes both read 13, so k1 does not hang on their near-tie (.207 against .194).
    - B's codes used uniform batches. C's use code batches, the method's recipe. So the move from 17 to 13 mixes the
      recipe change with the seed-to-seed spread (B's two seeds read 14 and 17).
  - **Rule 2: works, narrowly.** The pick's band [.047, .243) contains .05–.15; its low end is .047.
    - The pick's bound steps from .243 at 12 units to .047 at 13, a step like the fixed bank's.
    - s1's curve is gradual (.129 at 12 units, .063 at 13). s2 steps at 10 (.419 to .041).
  - **Rule 3: described only** (recorded at 10:26, and fixed that way when part A's gaps overlapped).
    - D, the pick charted at 14 units: worst-direction bound .025 on the unseen subjects.
    - Its cross-seed score is .185, against its parent's .207 (gap −.021).
  - **Every direction is shared on unseen subjects** (B′'s keep test): 20 of 20 in all three codes.
    - Above .8: 16, 18 and 19 of 20 (s42, s1, s2). Above .9: 8, 8 and 9.
    - The lowest are .76, .73 and .76.
  - **Code batches lift the score.** Two of the three scores are positive (.207 and .194). B's uniform-batch codes
    scored −.348 and −.060. The ceilings (each code's own other view) are .24–.41.
  - **s2 is the outlier, and the score ranks it last.** It reads 10 and scores −.672.
    - Its training ended at cross-view retrieval top-1 .615 on validation subjects (.773 on training subjects),
      under its running gauge. The other two seeds ended at .875–.896 (1.000).
    - Under the recomputed gauge, which the export uses, s2 is at .931 against .951–.953.
  - **Expectation.** Rule 1 works: not yet known. Rule 2 fails: wrong (it works). Rule 3 works: described only.
- **The repeat (C2), planned 30 Nov about 17:00, before it is submitted or any of its results exist.**
  - The rules are unchanged. Three seeds (42, 1, 2) at 16 units, `adni_codebatch_predict1_c16_20k_s*`. One A100
    job, `burden-s90-c2`, takes about 4 hours (C took 3 h 55 min).
  - It is read as C was, with `read --previous 13 --repeat`. D moves to its pick, charted at k2 + 1. C's D above is
    then described only.
  - Two points, recorded now so the reading cannot choose them:
    - Rule 2 stays applied to C's pick, as B's reading said. The repeat's pick's band is described.
    - The read prints B's too-narrow advice ("train at 32 units first") when k > s − 3. With s at most 16, a
      reading of 14 or 15 triggers it. In the repeat that line is described only, and rule 1 decides as written.
  - Scripts: `causal/stage90/job_c2.sh`, `submit_c2.sh`, `wait_c2.sh`. Reports come back to `causal/stage90/c2/`.
    The cluster's `stage90/adni_width.py` is reused unchanged (sha256 `04369a9e…`).
  - **Expectation, written before it runs: k2 is 12–14, so rule 1 works after the repeat.** Confidence is moderate.
    - For: the two top 20-unit codes read 13, and TwoNN puts both views near 11 at 20 and 24 units.
    - Against: if the reading follows the parent's width (11 or less at 16 units), ADNI's width is a tolerance tied
      to how wide the code is trained, not a fixed number.
  - **C2 submitted 30 Nov 16:57** as `burden-s90-c2`, with the user's OK (given about 16:56). The dry run's checks
    passed. `job_c2.sh` was copied to the cluster's `stage90/` (sha256 `27495cc0…`). The watcher, `wait_c2.sh`, logs
    to `causal/stage90/c2_wait.log`. Expected done about 21:00.
- **C2, read 30 Nov about 20:05** (`burden-s90-c2` ran 16:57–19:57: training 2 h 40 min; `causal/stage90/c2/c2.txt`
  and `final_c2.json`). **Rule 1 fails:** the repeat's pick reads k2 = 10, three below k1 = 13.

  | code | s | reads | band | knee | cross-seed score | TwoNN T1 / FLAIR (on the sphere) |
  |---|---|---|---|---|---|---|
  | `adni_codebatch_predict1_c16_20k_s2`, the pick | 16 | 10 | [.077, .534) | 10 | .409 | 10.61 / 10.67 (10.24 / 10.31) |
  | `adni_codebatch_predict1_c16_20k_s42` | 16 | 9 | [.048, .103) | 8 | −.219 | 9.25 / 9.13 (8.93 / 8.48) |
  | `adni_codebatch_predict1_c16_20k_s1` | 16 | 10 | [.068, .179) | 8 | −.255 | 8.79 / 9.76 (8.83 / 8.98) |

  - **The reading follows the trained width.** Every pass's codes, by the written worst-direction rule:
    - 24 units (B, uniform batches): 14 and 17;
    - 20 units (C): 13, 13 and 10;
    - 16 units (C2): 10, 10 and 9.

    TwoNN falls with width too: 10.2–12.8, then 9.6–11.6, then 8.5–10.7.
  - **Every direction is still shared on unseen subjects** (16 of 16 in all three codes; 15–16 above .8; the lowest
    .79–.84). So at each width tried, the codes fill their units with content the two views share on new subjects.
  - **Rule 2 stays as decided on C's pick** (works), as recorded before C2.
    - The repeat's pick's band, [.077, .534), does not contain .05–.15. Its bound steps from .553 at 9 units to
      .077 at 10.
  - **D on the repeat's pick (11 units), described only:** worst-direction bound .044. Its cross-seed score is .433,
    against its parent's .409 (+.024).
  - **The pick changed seat.** s2 was C's lowest score (−.672) and is C2's top (.409); the other two now score below
    zero. The ceilings are .47–.57, against C's .24–.41.
  - **Post hoc, described only: the total-loss reading tracks the width too.** With a .25 cut-off it reads:
    - 20 and 21 at 24 units;
    - 13, 14 and 12 at 20 units;
    - 9, 10 and 11 at 16 units.

    So the trend is not the worst-direction rule's looseness. On the synthetic banks that looseness pulls readings
    down as the code widens; on ADNI the readings rise with it.
  - **Expectation:** k2 12–14 and rule 1 works: wrong. The "against" case written before C2 holds.
  - **Stage 90's verdicts:**
    - A works;
    - rule 1 fails;
    - rule 2 works on C's pick (narrowly);
    - rule 3 is described only.
  - **Reading.** On ADNI this procedure finds no stable width. At 16–24 units the codes use every unit for content
    both views share on new subjects. The chart's width is then a tolerance tied to the trained width (about the
    width − 6), not ADNI's |C|. ADNI's shared content, anatomy plus the scanner a session's views share, is at least
    as wide as the widest code tried, or has no sharp width.
- **C3, one pass at 32 units (rules written 1 Dec about 10:05, before it is submitted or any of its results exist;
  the user asked for it).** It changes none of stage 90's verdicts above.
  - **Why.** C2 leaves two readings open:
    - the reading levels off once the code is wide enough (ADNI has a width, and 16–20 units were too narrow to show
      it);
    - or it keeps following the trained width (no width within reach).

    A pass at 32 units, 12 above C's, tells them apart. B's too-narrow line names the same width.
  - **What runs.** As C2, at 32 units: three seeds (42, 1, 2), `adni_codebatch_predict1_c32_20k_s*`, in one A100
    job, `burden-s90-c3`.
    - About 4–5 hours: training 2.7–3.5 hours as before, then charts at every width from 2 to 31. Widths at or past s
      are skipped.
    - `read` runs with no `--previous`: stage 90's rule 1 is decided, so it prints no rule 1 line. Its rule 2 line is
      described only.
    - D, the pick charted at k3 + 1, is described only.
  - **Rule E, on the pick's reading k3** (the cross-seed pick, read by the written worst-direction rule: bound at most
    .10):
    - **11–15, levels off: works.** k3 is within two of C's 13. ADNI then has a label-free width of about 13–15, and
      the 16-unit codes were too narrow to show it.
    - **19 or more, keeps climbing: fails.** At least half of the 12 units added since C show up in the reading. The
      width then follows the trained width up to 32 units, and we report that.
    - **Anything else (10 or less, or 16–18): unresolved**, described as it falls.
  - **Described only:**
    - the other two codes' readings, and every band;
    - the total-loss reading at the .25 cut-off (post hoc on C2);
    - TwoNN, and how many directions are shared on unseen subjects;
    - the too-narrow line (k3 > s − 3), and D.
  - **Expectation, written before it runs: rule E fails, with k3 about 19–24.** Confidence is moderate.
    - For: three passes rise with width under both rules (worst direction and total loss). Every direction stays
      shared on unseen subjects. TwoNN rises with width too (8.5–10.7 at 16 units, 9.6–11.6 at 20, 10.2–12.8 at 24).
    - Against: TwoNN stays under 13 at every width. If the extra units carry non-linear functions of content about 13
      wide, a 13–15-unit chart rebuilds them and the reading stays put.
  - **Read beside a control (added 1 Dec about 10:35, before any result of C3 or stage 99; described only).**
    - The risk: a climbing reading could come from the rule on wide parents rather than from ADNI. On the synthetic
      banks the rule read within one of |C| from parents up to 16 units (stage 89), but no parent there was as wide
      as ADNI's.
    - The control: stage 99 (the other session's) trains main-bank codes at 24 and 32 units (|C| = 7). It charts
      them at 7 and 8 units with certificates.
    - I read those bounds read-only, from `causal/stage99/chart_u8.json` (keys `s99_c24_f99_s*` and
      `s99_c32_f99_s*`; `certificate.worst_upper95`).
    - The read covers all ten parents, complete or not, since on ADNI no label picks codes either. The complete ones
      (`detect.json`) are shown apart.
      - 8 or more of the ten meet .10 at 8 units: the rule does not climb from wide parents where |C| is known, so a
        climb on ADNI is ADNI's.
      - 5 or fewer: the rule itself climbs from wide parents, and C3 cannot separate ADNI's content from the rule.
      - 6 or 7: unresolved.
  - Scripts: `causal/stage90/job_c3.sh`, `submit_c3.sh`, `wait_c3.sh`. Reports come back to `causal/stage90/c3/`.
    The cluster's `stage90/adni_width.py` is reused unchanged (sha256 `04369a9e…`).
  - **C3 submitted 1 Dec 10:03** as `burden-s90-c3`, with the user's OK (given about 10:00).
    - The first try, at 10:01, stopped at the submit step: the Run:ai login on `aicheadnode` had expired. The user
      logged in again.
    - `submit_c3.sh` now stops at its first check when `runai` cannot list jobs.
    - `job_c3.sh` was copied to the cluster's `stage90/` (sha256 `11e72075…`).
    - The watcher, `wait_c3.sh`, logs to `causal/stage90/c3_wait.log`. Expected done about 14:00–15:00.
- **C3, read 1 Dec about 15:50** (`burden-s90-c3` ran 10:04–15:44: training about 4.5 hours, charts at 2–31 units
  about an hour; `causal/stage90/c3/c3.txt`). **Rule E fails: the reading keeps climbing.** The pick reads k3 = 23,
  and the other two seeds read 19 and 20. All three are at or above the 19 that means "keeps climbing".

  | code | s | reads | band | knee | cross-seed score | TwoNN T1 / FLAIR |
  |---|---|---|---|---|---|---|
  | `adni_codebatch_predict1_c32_20k_s1`, the pick | 32 | 23 | [.059, .137) | 11 | −.999 | 14.34 / 13.78 |
  | `adni_codebatch_predict1_c32_20k_s42` | 32 | 20 | [.080, .113) | 14 | −1.883 | 12.64 / 12.70 |
  | `adni_codebatch_predict1_c32_20k_s2` | 32 | 19 | [.086, .150) | 16 | −2.048 | 11.58 / 11.68 |

  - **The series** (worst-direction rule, picks in bold): 16 units **10** (9, 10); 20 units **13** (13, 10); 24
    units 14 and 17 (uniform batches); 32 units **23** (19, 20). The reading is about .6–.7 of the trained width,
    with no sign of levelling off.
  - **Described:**
    - The total-loss reading at .25 is 27, 28 and 28.
    - Every direction is still shared on unseen subjects (32 of 32 above .5; 20–24 above .8; 7–12 above .9).
    - TwoNN rises slowly (11.6–14.3, against 10.2–12.8 at 24 units).
    - The cross-seed scores are all negative (−1.0 to −2.0): the seeds agree less with one another than at 16
      and 20 units.
    - Rule 2's band misses .05–.15. The too-narrow line is not triggered (23 ≤ 29). D, the pick at 24 units, has
      bound .054.
  - **Expectation** (fails, k3 about 19–24): right.
  - **Reading.** On ADNI the label-free width follows the trained width up to 32 units. Each wider code fills its
    extra units with directions both views share on new subjects, more weakly the further down the list. There is
    no gap within reach: a continuum of shared content, as today's simulations suggest real anatomy, with its many
    coupled measures, would give.
    - **Not final until the control:** stage 99's 7- and 8-unit chart bounds for the main bank's 24- and 32-unit
      parents (rule written above) show whether the rule itself climbs on wide parents. They arrive with the
      other session's scoring, about 19:30–20:00.
- **C3's control, read 1 Dec about 18:55** (`causal/stage99/chart_u8.json` and `chart_u7.json`, finished 18:34 and
  18:39; read-only; `certificate.worst_upper95`). **0 of the 10 meet .10 at 8 units, so by the rule the rule itself
  climbs from wide parents.** C3 cannot separate ADNI's content from the rule.

  | main-bank parent (\|C\| = 7) | 8-unit worst bound | 7-unit worst bound | holds (`detect.json`) |
  |---|---|---|---|
  | 16 units, s76–80 (described) | .047–.075 (5 of 5 ≤ .10) | .076–.138 (3 of 5) | 5 of 5 |
  | 24 units, s76–80 | .122, .271, .143, .247, .255 | .200–.367 | 5 of 5 |
  | 32 units, s76–80 | .340, .372, .191, .263, .363 | .262–.505 | 5 of 5 |

  - All ten wide parents hold (last .60–.68), so the complete ones are the same ten, and 0 of 10 meet .10 among
    them too.
  - The bound grows with parent width: the 8-unit median is about .055 at 16 units, .247 at 24 and .340 at 32.
    Even the mean bound at 8 units reaches .065–.139 from 32-unit parents.
  - **Reading.**
    - Where \|C\| is known, a wide parent fills its extra units with shared directions that an 8-unit chart cannot
      rebuild to within .10. So the chart-rebuild rule reads more than \|C\| from parents 3–5 times wider than the
      content.
    - It reads within one of \|C\| from 16-unit parents, as stage 89 found, but not from 24 or 32.
    - So ADNI's climb (9–10 at 16 units, 10–13 at 20, 19–23 at 32) is not evidence that ADNI's content is that
      wide.
    - The bank validates the rule from parents up to about 2.3 times \|C\| (16 units at \|C\| = 7), and it fails at
      3.4 times (24 units).
    - Suppose the limit scales with the content's width. Then ADNI's 16- and 20-unit parents fall inside it, for
      content 9–13 wide, and they read 9–10 and 10–13. So ADNI's shared content is about 9–13 wide.
    - The scaling is an assumption. A bank control at 20 units would test it.
    - (Corrected about 19:10. The first version of this reading called only the 16-unit reading trustworthy.)

