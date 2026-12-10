# Stage 129: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7052–7114 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 129: charted with the method's chart instead of cut to shared directions, do the 64- and 256-unit codes show plasma-marker information or image links that the autoencoder does not? (no training; rules written 4 Dec about 15:58, before its code ran and before any result; the user said "let's do this" to: chart the 64- and 256-unit codes after the 32-component reduction, to 14 units and 17, then rerun the same analyses)

- **Why.** Stages 118 and 126 cut the wide codes to their top 14 or 32 shared directions. The method compresses them
  with its chart instead, and at 16 and 20 units the construction mattered: the charts found p-tau217 and NfL beyond
  age and sex in 4 of 4 seed-views, the top 14 shared directions of the same codes in 2 of 4. A chart can hold no
  more than the directions it compresses (stage 126: nothing the autoencoder lacks), but it may test differently.
- **Charts.** Per 64- and 256-unit code (seeds 42, 1 and 2):
  - each view standardized and reduced to 32 principal components on the fitting subjects, exactly as stage 118's
    `shared_directions` does (the reduction stage 118 needed because CCA on 256 units per view fits noise);
  - then stage 90's `adni_width.py chart`, unchanged (committed copy 04369a9e05ec): its unseen-agreement keep test,
    the shared MLP chart with 5 restarts, at 14 units (the autoencoder's width) and 17 (about ADNI's calibrated
    width at 256 units).
- **Twins:** as for stage 117b's charts, each untrained twin's top 14 or 17 shared directions (stage 118's
  construction at that width).
- **Analyses** (per width group and chart width; stage 126's, unchanged): marker tests, part S, stage 121's graphs
  and stage 119's full-sample graphs and consensus.
- **Rule M, a marker the autoencoder lacks:** Aβ42/40 (the only plasma marker stage 124's autoencoder lacks in both
  views) in 5 or more of 6 trained seed-views (kernel, p < .01 given age and sex), twins 1 or fewer: the chart **shows
  what the autoencoder lacks** at that width; otherwise not.
- **Rule K, NfL restored:** NfL in 5 or more of 6 trained seed-views under the kernel test (32 directions: 2 and 0 of
  6; 14 directions: 6 and 5): restored; 1 or fewer: not restored; otherwise partly.
- **Rule D:** a plasma marker adjacent to the image under both tests (solid or majority) in the trained consensus and
  not in the twins': a new direct link.
- **Described:** each chart's rebuild certificate and kept directions; every marker count against 14 and 32
  directions and the autoencoder; NfL and MMSE shares; the consensus graphs; part S.
- **Expectation** (confidence low): M not shown at any width. K partly at 64 units (3–4 of 6), not restored at 256.
  D none. p-tau217 6 of 6 throughout.
- **Run:** one CPU-only Run:ai job, `burden-s129`: charting (six codes in parallel) then the analyses, under an hour.
  Reduced exports and charts stay on the cluster; only aggregates come back.
- **Submitted 4 Dec 15:58** as `burden-s129`.
  - `test_chart_graph.py` passed (2 tests). The reduction keeps stage 118's subspace: its strong canonical
    correlations agree within .002. CCA's ridge acts on standardized components here and on raw ones in stage 118,
    so the weak ones differ by up to .006.
  - The chart steps ran end to end with the committed `adni_width.py`, loaded from git.
  - `DRY=1 submit_s129.sh` passed every check (`adni_width.py` 04369a9e05ec, `chart_check.py` 978d7496f9c3).
  - Files: `chart_graph.py` 9c153a58e256, `job_s129.sh` 68abcb4b5cbe.
- **Read 4 Dec 16:23** (`causal/stage129/rules.txt`, `s129.txt`; the job ran 15:58–16:20, with charting about 3
  minutes). **M: not shown at any width. K: restored at 64 units, partly at 256. D: none.**
  - **The charts are lossy.** The unseen keep test keeps 30–32 shared directions per code. The worst direction's
    rebuild error is .42–.62 at 14 units and .37–.44 at 17 (64-unit parents), and .66–.74 and .52–.67 (256-unit
    parents). Usable charts on the synthetic banks stay under .10.
  - **Trained seed-views with kernel p < .01 given age and sex** (chart; 14 and 32 directions in brackets; twins):
    - 64 units, chart 14: p-tau217 5 (6, 6), Aβ42/40 0, NfL 5 (6, 2), GFAP 3 (1, 1); twins 0.
    - 64 units, chart 17: p-tau217 6, Aβ42/40 0, NfL 6, GFAP 4; twins 0.
    - 256 units, chart 14: p-tau217 6 (twins 1), Aβ42/40 1 (3, 1), NfL 4 (5, 0), GFAP 4 (4, 1).
    - 256 units, chart 17: p-tau217 4 (twins 1), Aβ42/40 3, NfL 4, GFAP 3.
    - MMSE: 6 of 6 for codes and twins throughout.
  - **Rule D:** no plasma marker is adjacent to the image under both tests.
    - NfL–image shares are .02–.09.
    - MMSE–image shares are .36–.81 (spline test). They are lower than at 32 directions (.95, .99).
  - **Part S:** NfL and MMSE together remove p-tau217's link in every linked key at every chart width (1.00); alone,
    NfL .00–1.00 and MMSE .25–1.00.
  - **Expectation:** M right, D right. K wrong both ways: NfL is fully restored at 64 units and partly at 256, where
    I expected partly and not.
  - **Reading.**
    - The method's chart of the wide codes shows nothing the autoencoder lacks. Aβ42/40 reaches at most 3 of 6.
    - The kernel test's NfL comes back once the block is compact again, which confirms that stage 126's loss was
      test power, not information.
    - In the graph the image's marker information still runs through MMSE, never through a direct plasma-marker
      edge.
    - Charting 30-odd shared directions into 14–17 units is far too lossy to call these the method's charts in the
      sense of the synthetic results.

