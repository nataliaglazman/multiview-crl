# Stage 85: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2144–2204 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 85: the method on fresh seeds, a second bank, and without code batches

- **Arms** (Run:ai, five seeds side by side per A100 job; the checkout's tracked `warm.py`; submitted 27 Nov 10:08):
  - F10cb: main bank, 10 units, the frozen recipe, seeds 36–40 (`..._fixedpos_abl_codebatch_predict1_c10_20k_a100_sN`,
    labels `c10_acb_sN`);
  - F10uni: the same with `--uniform` in place of code batches, seeds 36–40 (`..._fixedpos_predict1_c10_20k_a100_sN`,
    `c10_auni_sN`);
  - D13cb: the drawn bank, 13 units (|C| + 3), the frozen recipe, seeds 46–55 (`..._causal_nofield_abl_codebatch_
    predict1_c13_20k_a100_sN`, `c13_dcb_sN`).
- **Scoring:** holds per wide code; cross-seed scores within each arm; every wide code charted at |C| − 1, |C| and
  |C| + 1 units with certificates; then, per triple of an arm's seeds, keep the top cross-seed score, chart it at its
  rule width (the smallest of the three whose worst-direction bound is at most .10, else the widest), and count a
  success if that chart holds.
- **Rules:** E1 (F10cb) works if at least 8 of the 10 triples succeed, fails at 5 or fewer. E2 (D13cb) works at 80%
  of the 120 triples or more, fails at 50% or less. E3: the wide code rests on code batches if F10uni holds in at
  least 2 fewer seeds than F10cb.
- **Expectation:** F10cb holds in 3–5 and E1 works; F10uni holds in 0–2 (rests on code batches); D13cb holds in 4–8,
  E2 unresolved or works, the width rule gives 10.
- **Files:** `causal/stage85/` (`job.sh`, `submit_stage85.sh`, `score_stage85.sh`, `wait_and_score.sh`). The watcher
  (`wait.log`) polls every 10 minutes and runs `FETCH=1 score_stage85.sh` (about four hours on the PC) when all
  twenty runs log `DONE`. Results: `pipeline.txt`, `detect.txt`, `panel.txt`, `chart_*.txt`, `style_audit.txt`.
- **Early look (27 Nov 14:55; the 5 of 20 runs then finished; not the verdict).** Copied, bundled and exported as the
  scoring does (the watcher reuses these files); holds read by `pool_check.py detect` into a scratch folder.
  - F10uni s39 and s40 fail clearly: last .16 / .13 and .03 / .00. Even brain's own part is .44–.61 (about .94 with
    code batches).
  - D13cb s49, s52 and s55 fail clearly: last −.01 / −.01, .02 / .00 and .19 / .23. Burden's own part is .28–.39 and
    sulcal's .25–.38, as in stage 79's 12- to 16-unit codes on this bank (none of nine holds; stage 89). E2 looks
    headed for a fail; the expectation (4–8 of 10 hold) looks wrong.
- **Read 27 Nov 22:00 (item 71):**

  | rule | result | verdict | expectation |
  |---|---|---|---|
  | E1, F10cb: 8 of 10 triples | 4 of 10 | fails | works: wrong |
  | E2, D13cb: 80% of 120 triples | 0 of 120 (no 13-unit code holds) | fails | unresolved or works: wrong |
  | E3, F10uni against F10cb | holds in 0 of 5 against 5 of 5 | rests on code batches | right |

  - **F10cb: the label-free steps replicate; the 7-unit chart does not.** All five wide codes hold (last .54–.63);
    the top cross-seed score picks a holder in 10 of 10 triples; the width rule reads 7 in all five (bounds .135–.286
    at 6 units, .012–.026 at 7). But the 7-unit chart holds in 3 of 5. Seed 37's loses most of ventricle's own part
    (.84 / .79 in the parent, .47 / .43 in the chart; last .33 / .31); seed 40's misses narrowly (last .36 / .36).
    Both failing charts spend units on curves (2 and 1); the three holding charts have none. The 6 triples that
    picked seed 37 or 40 failed. Every 8-unit chart holds (bounds .002–.007).
  - **The bound gives |C| but does not certify the chart there.** The failing 7-unit charts read .025 and .026,
    inside the range of stage 82's holding ones (up to .033); stage 89 A's failing 7-unit charts of wider parents
    read .042–.082.
  - **Across stages 82 and 85:** 7-unit charts of holding 10-unit codes hold in 7 of 9, 8-unit charts in 13 of 13.
    Post hoc, not the rule: charting at |C| + 1 = 8 would have succeeded in 10 of 10 triples.
  - **D13cb: no 13-unit code holds** (last −.01 to .26). In all ten, burden's and sulcal's own parts are the weakest
    (.30–.39 and .23–.44), as in stage 79's 12- to 16-unit codes, none of which held. The width rule reads 9 in 7 of
    10 and 10 in 3: one short of |C| = 10, as incomplete codes read (stage 84 B's seed 4, stage 89 C). Cross-seed
    scores .56–.86; ρ1 .59–.73. No code carries style (gain, bias and noise R² at most .02; the untrained twins'
    gain .16–.53).
  - **F10uni: without code batches no code holds** (last .00–.16). Every factor is weaker, brain's own part most
    (.15–.61, against about .94 with code batches); ρ1 .46–.59.
  - **Reading.** On the main bank the method's label-free steps (a complete wide code, picked by the cross-seed
    score, and its width) replicate on fresh seeds, and they need code batches. Its last step, the chart at |C|, is
    not reliable: it can drop a weak direction for a curve, as matched-width training does, and the rebuild bound
    does not see it. At |C| + 1 the chart has held every time. On the drawn bank no wide code is complete, so the
    method has nothing to chart. Charting at |C| + 1 is a post hoc change: it needs fresh seeds and its own rules
    before the paper claims it.

