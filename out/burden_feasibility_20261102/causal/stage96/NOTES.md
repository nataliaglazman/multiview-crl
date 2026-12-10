# Stage 96: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3446–3542 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 96: are charts at exactly |C| complete when read non-linearly, and does a non-linear decoder change stage 95's discovery? (no training; rules written 30 Nov about 20:35, before any of its results; the user asked for it)

- **Why.**
  - The hold rule reads own parts with a ridge readout, which is linear. Yao et al.'s theorem promises only a
    one-to-one function of the content, linear or not.
  - A check on 30 Nov, made after seeing results and with no rules, suggested that charts at |C| keep every own part
    non-linearly while failing the linear rule:
    - five quarter-bank charts read .51–.57 with kernel ridge;
    - four 8-unit codes trained directly did not (.11–.25).
  - The benchmark's discovery task also decodes the factors linearly.
  - This stage tests both with rules.
- **A, codes.** All on test subjects. The own parts come from a bundle of the same bank, with its rows checked.
  - **The charts at |C| of parents that hold** (18):
    - Main bank (|C| = 7), 7-unit charts of 10-unit parents: stage 82's four (s42, s2, s3, s5; saved), and stage
      85's five (s36–40), charted again with `chart_check.py --units 7 --certificate --save` (labels `s96_…`).
    - Quarter bank (|C| = 8), 8-unit charts: stage 92's five (11-unit parents s57, s58, s59, s60, s63; saved), and
      stage 87's four 10-unit parents that hold (s56, s60, s61, s63), charted again at 8 units the same way.
    - **Check first:** each re-chart repeats its stage's verdict, with its own parts within .02. Otherwise stop.
    - By the linear rule, 8 of the 18 hold (main 7 of 9, quarter 1 of 9).
  - **Controls:**
    - stage 95's 8-unit codes trained directly on the main bank (8 holders, 7 failures);
    - stage 92's 6-unit charts of parents that hold (s57–s60): six units cannot hold seven own parts one-to-one;
    - for description only, the charts at |C| + 1: the main bank's ten 8-unit charts (stage 95) and the quarter
      bank's five 9-unit charts (stage 92).
  - **Readouts.** Per code and view, 5-fold on the 1,000 test subjects, two measures each read two ways:
    - the measures: the own-parts spectrum's last value, and the ventricle–burden plane's worst direction;
    - read by the hold rule's ridge, and by kernel ridge with an RBF kernel (penalty and width chosen by 3-fold CV
      inside each training fold).

    A code holds non-linearly when both kernel-ridge values are at least .40 in both views.
- **A's rules:**
  - A1, charts at |C| are complete when read non-linearly: works if at least 16 of the 18 hold non-linearly; fails at
    12 or fewer; otherwise unresolved.
  - A2, the readout does not rescue real losses: at most 1 of the 7 trained failures holds non-linearly. Otherwise
    A1 is not read, because the readout is too permissive.
  - A3, a dimension control: none of the four 6-unit charts holds non-linearly. Otherwise A1 is not read.
  - Described: both readouts for every code; each chart's rebuild bound; the quarter bank's section, from stages 87
    and 92.
- **B, discovery read non-linearly.**
  - A new `--decoder rbf` option in `eval.causal.tabular_benchmark` decodes the factors by kernel ridge, chosen by
    3-fold CV on the fitting rows. The default, ridge, is unchanged, and a unit test covers both.
  - It runs on stage 95's 35 bundles, with the linear learner and task seeds 0–9.
  - B1, charts match the 8-unit holders on discovery:
    - works if the charts of parents that hold (9) are within .02 of the holders on both measures, mean
      image–tabular F1 and mean PC F1, in both views;
    - fails if either measure is .04 or more below;
    - otherwise unresolved.
  - Described: every group's F1s with both decoders, the failures', and the readout R².
- **Expectation:**
  - A1 works (17–18 of 18), A2 works (0–1 of 7), A3 none.
  - B1 works: the charts' PC F1 rises about .03 with the non-linear decoder, and the failures stay about .08 below.
- **What follows, fixed now.**
  - If A1 works, the paper states completeness in two senses: one-to-one (read non-linearly), and linearly
    readable. The chart at |C| then reaches the theorem's conclusion, and |C| + 1 adds linear readability.
  - If A1 fails, charts at |C| lose content, and |C| + 1 stays the claim.
- **Order and limits.**
  - The nine charts run on the GPU first, for about 30–45 minutes.
  - The readouts and the benchmark then run on the CPU, with 4 threads at low priority, before stage 93's scoring
    (about midnight).
  - Nothing is trained, and `runs/` is only read.
- **Files:** `causal/stage96/`: `run_stage96.sh`, `nonlinear_complete.py`, `charts_*.txt`, `check.txt`, `a.json`,
  `a.txt`, `tabular_rbfdecoder.json`, `.txt`, `summary.txt`.
- **Read 30 Nov 20:35 (item 76; ran 20:01–20:26, `causal/stage96/summary.txt`).** The check passes: all nine
  re-charts repeat their stage's verdict, with identical own parts.

  | codes | hold, ridge | hold, kernel ridge | weaker view's last value, kernel |
  |---|---|---|---|
  | main bank, charts at \|C\| = 7 | 7 of 9 | 9 of 9 | .59–.64 |
  | quarter bank, charts at \|C\| = 8 | 1 of 9 | 9 of 9 | .48–.57 |
  | trained at 8 units, holders | 8 of 8 | 8 of 8 | .60–.67 |
  | trained at 8 units, failures | 0 of 7 | 1 of 7 (s15) | .07–.28, and s15 .56 |
  | 6-unit quarter-bank charts (control) | 0 of 4 | 0 of 4 | .29–.34 |
  | charts at \|C\| + 1, both banks | 14 of 14 | 14 of 14 | .58–.65 |
  | the failing parent s4's 7-unit chart | 0 of 1 | 0 of 1 | .18 |

  - **A1 works:** 18 of 18 charts at |C| hold read non-linearly. **A2 works:** 1 of 7 trained failures holds that way.
    It is s15, the near miss (ridge .30 / .26, kernel .59 / .56). **A3 works:** 0 of 4.
  - **B1 works.**
    - With the rbf decoder the charts' image–tabular F1 is .946 / .959 and their PC F1 .902 / .922. The holders read
      .942 / .955 and .903 / .918.
    - The decoder raised the charts' F1 by .015–.046.
    - The failures rose too, to .898 / .890 and .873 / .871, and stay .03–.07 below the holders.
  - **Expectation:** A1–A3 and B1 right. "Failures about .08 below" was too large: they are .03–.07 below.
  - **Reading.**
    - Charts at exactly |C| are complete in the theorem's sense on both banks: every own part can be recovered from
      them, non-linearly, in 18 of 18. What they lack is linear readability (8 of 18 by the hold rule). One more
      unit gives both (14 of 14).
    - The non-linear readout is not lenient. Six of the 7 matched-width failures stay incomplete under it (.07–.28),
      and the 6-unit charts fail (.29–.34). So training at matched width really loses content, and the charts do
      not.
    - Read non-linearly, the charts match the 8-unit runs that held on discovery (within .004), as they did on
      effects with the rbf learner (stage 95).
    - As the rules fixed before:
      - the paper states completeness in two senses: one-to-one, read non-linearly; and linearly readable;
      - the chart at |C| reaches the theorem's conclusion;
      - |C| + 1 adds linear readability.

