# Stage 95: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3356–3445 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 95: what matched width costs the causal estimates, and whether the chart keeps them (no training; rules written 30 Nov about 19:25, before any new result; the user asked for it)

- **Why.** The user asked how much matched-width failures change the causal estimates, and to measure the charted
  10 → 8 codes. Stage 82 benchmarked five charts, one per seed; stage 56 benchmarked one 8-unit failure. This stage
  puts every main-bank code of the frozen recipe at 8 and 10 units through one benchmark.
- **Codes** (fixed bank, code batches, 20,000 steps; the 1,000 test subjects; verdicts as recorded, stored gauge):
  - P10, the 10-unit parents: PC seeds 42, 2, 3, 4, 5 (stage 84; s4 fails) and A100 seeds 36–40 (stage 85; all
    hold).
  - C8, their 8-unit charts.
    - Stage 82's five saved charts.
    - Stage 85's five, charted again with `chart_check.py --units 8 --certificate --save`. Their labels are
      `s95_c10_acb_sN`, saved in `causal/stage82/charts/` with the other session's OK.
    - **Check first:** each repeats stage 85's verdict, with its own parts within .02 in both views. Otherwise stop.
    - `causal/stage95/chart_bundles.py` makes the bundles: the parent's bundle with the chart's codes in place of
      the parent's. It rebuilds stage 82's five chart bundles exactly (every array identical).
  - M8, the 8-unit codes trained directly: PC seeds 42, 2, 3, 4, 5 (stage 64; s2, s3 and s5 hold) and A100 seeds
    6–15 (stage 76 B; s6 and s10–s13 hold). That is 8 holders and 7 failures.
- **Benchmark** (`eval.causal.tabular_benchmark --view each`, task seeds 0–9, as in stage 82):
  - the linear learner, for effects and discovery; the rbf learner, for effects only;
  - the true effect is 1, and bias is the mean estimate minus 1;
  - adjusting for the tabular covariates alone leaves a bias of .60.
- **Rules.** Each applies to both views. Effects are read by the rbf learner's bias, discovery by the linear run's
  image–tabular F1.
  - R1, the chart keeps its parent's causal estimates: for each holding parent (9), the chart's bias is within .02 of
    its parent's and its F1 within .05. Works at 8 or 9 of 9; fails at 6 or fewer; otherwise unresolved.
  - R2, a matched-width failure costs causal accuracy.
    - Supported if, in both views, the M8 failures' mean bias is at least .02 above the M8 holders' or their mean F1
      at least .04 below.
    - Not supported if, in both views, the bias gap is under .01 and the F1 gap under .02.
    - Otherwise unresolved.
  - R3, charting removes that cost.
    - Works if, in both views, the charts of holding parents have a mean bias at most .01 above the M8 holders' and
      at least .02 below the M8 failures'.
    - Fails if their mean bias is not below the failures'.
    - Otherwise unresolved.
- **Described:**
  - every arm: bias, MAE, PC F1, image–tabular F1 by direction, orientation;
  - the linear learner's biases (the charts are non-linear codes; in stage 82 linear adjustment read them .02–.06
    worse than their parents);
  - the failing parent s4 and its chart; the seed spreads.
- **Expectation:**
  - R1 works: stage 82's charts were within .012 of their parents with the rbf learner.
  - R2 supported, but small: about +.03 in bias and −.06 in F1. Stage 56's one failure read +.04 and −.08 against
    a 10-unit code.
  - R3 works.
- **Order and limits.**
  - The five charts run on the GPU after the other session's stage 92 A′ check, for about 15 minutes.
  - The benchmark runs on the CPU alone, with 4 threads at low priority, for about 30–60 minutes.
  - Nothing is trained, and `runs/` is only read.
- **Files:** `causal/stage95/`: `run_stage95.sh`, `chart_bundles.py`, `summary.py`, `bundles/`, `charts.txt`,
  `tabular.txt`, `tabular_rbf.txt`, `summary.txt`.
- **Read 30 Nov 19:55 (item 75; ran 19:15–19:49, `causal/stage95/summary.txt`).**
  - **Check: passes.** The five re-charted codes repeat stage 85's verdicts, with own parts identical to three
    decimals. Stage 82's five chart bundles were rebuilt exactly.

  | codes (means over seeds), T1 / FLAIR | effect bias, rbf | effect bias, linear | image–tabular F1 | PC F1 |
  |---|---|---|---|---|
  | P10, 10-unit parents that hold (9) | .074 / .062 | .088 / .081 | .947 / .936 | .906 / .899 |
  | C8, their 8-unit charts (9) | .077 / .066 | .117 / .113 | .931 / .928 | .888 / .876 |
  | M8, trained at 8 units, holders (8) | .067 / .057 | .078 / .071 | .936 / .942 | .931 / .918 |
  | M8, trained at 8 units, failures (7) | .115 / .113 | .136 / .131 | .831 / .856 | .848 / .837 |
  | the failing parent s4 → its chart | .131 / .130 → .134 / .138 | .159 / .155 → .193 / .212 | .862 / .837 → .841 / .853 | |

  (Tabular covariates alone leave .60; the true factors −.005.)
  - **R1 works:** 8 of 9 charts keep their parent's estimates. The one miss, s37, is image–tabular F1 −.054 in T1
    against the .05 allowed; its bias is within .002.
  - **R2 supported, and larger than expected.** The failures' bias is +.048 / +.056 above the holders', and their F1
    .105 / .086 below. Adjusting for a failing code removes 81% of the image-driven confounding; for a holder,
    89–90%. The failures vary: .074–.156 in T1. The mildest is s15, the near miss (last .30 / .26).
  - **R3 unresolved, by .0002.**
    - The charts' mean bias is .0102 / .0094 above the holders' (allowed: .01) and .038 / .047 below the
      failures'. They close 79% / 83% of the failures' gap.
    - The rest is their parents': the charts are within .004 of their 10-unit parents, which sit .007 / .005 above
      the 8-unit holders.
  - **With linear adjustment the charts read worse:** .117 / .113, against .078 / .071 for the 8-unit holders. As in
    stage 82, a chart holds the factors in curved form, so linear AIPW uses it less well.
  - **Expectation:**
    - R1 works: right.
    - R2 supported but small: supported, and the cost is larger than expected (+.05 bias and −.09 to −.11 F1,
      against the expected +.03 and −.06).
    - R3 works: wrong, unresolved by .0002.
  - **Reading.**
    - A matched-width failure costs the causal outputs. The effect bias nearly doubles (.06 → .11), and discovery
      misses about two edges.
    - A chart of a complete 10-unit code gives its parent's causal answers at 8 units when a flexible learner reads
      it.
    - So identify wide, chart narrow recovers most of what a lucky matched-width run gets. It leaves about .01 of
      bias, which belongs to the 10-unit parent, not the chart.
    - A chart cannot repair an incomplete parent: s4's chart is as biased as its parent.

