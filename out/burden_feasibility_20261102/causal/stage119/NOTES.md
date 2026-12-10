# Stage 119: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6254–6301 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 119: the consensus graphs with MMSE as a sink (rules written 4 Dec about 09:15, before its code ran; the user asked "can we also run the graph with MMSE being a sink node? ie it can't have outgoing edges", then "but can we do it as quickly as possible")

- **Design.** Stages 117b's and 118's graphs, re-run with one change to the background knowledge: stage 115's (no
  edge into age, sex or APOE4) plus no edge out of MMSE (`causal/stage119/sink_graph.py`, `--sinks mmse`; generic, any
  node can be a sink). Four groups, one CPU-only Run:ai job each (`submit_s119.sh`, `job_s119.sh`): charts (117b's
  state: the 16- and 20-unit picks' method charts, 11 and 14 units, against their twins) and refs, c64, c256 (118's
  state: the top 14 shared directions). Same subjects (570 all, 163 held out), nodes, tests (linear with age as a
  spline; kernel with age as one column), alpha .01, PC and FCI.
- **Full-sample graphs only**, for speed (the user asked for it as quickly as possible): the consensus tiers read only
  the full-sample graphs, so the subsample shares (the image-share table) are not re-run. Each graph is computed in two
  versions on one shared group test, so the second reuses the first's p-values: `knowledge` (as before) and `sink`.
- **Checks (stop if either fails):** the knowledge version must reproduce the earlier full-sample edges exactly
  (117b's `graphs_117b.json`, 115b's `blocks.json` for the charts' PC with the kernel test, 118's `graphs.json`);
  and no sink-version edge may have anything but an arrowhead at MMSE.
- **What can change.** causal-learn removes an edge without a test only when both directions are forbidden; the sink
  forbids one, so PC's skeleton cannot change: only its orientations can (every edge at MMSE becomes `x --> mmse`;
  colliders that need an edge out of MMSE are skipped, and Meek's rules propagate). FCI's adjacencies can change,
  because its Possible-D-SEP step reads the orientations.
- **Read (descriptive, no rule):** per group, algorithm, subset and representation, the consensus under 118's tiers
  in both versions: which edges keep, change mark or tier, appear or drop; and per run, how many graphs change at all.
- **Expectation (written before the runs):** PC's adjacencies identical by construction; image–MMSE reads
  `image --> mmse` wherever drawn, which removes the orientation flip between widths seen in stage 118; FCI's
  `MMSE --> image` via education's R1 propagation (117b) disappears; FCI's adjacencies change in at most a few graphs,
  and no consensus adjacency at the image changes.
- **Ran** 4 Dec, submitted about 09:16 (the user's OK: "All four jobs"; auto mode had blocked the first attempt), four
  CPU jobs, each done in 3–6 minutes (kernel CPU seconds: charts 1392, refs 730, c64 1998, c256 2122). Reports in
  `causal/stage119/{charts,refs,c64,c256}/` (`s119.json`, `s119.txt`, `consensus.json`). Tests: `test_sink_graph.py`,
  5 pass.
- **Checks.** No sink-version graph has an edge out of MMSE (0 of 320). The knowledge version reproduces 318 of 320
  earlier full-sample graphs exactly; the 2 that do not are 64-unit twins, FLAIR, FCI with the kernel test (seeds 42
  and 2), and both differ only at APOE4–p-tau217 (stage 118: `ptau217 <-- ab42_40`; now `apoe4 --> ptau217`,
  `ptau217 --> ab42_40`). Cause not found: the kernel test is deterministic as written, and FCI's output did not change
  with Python's hash seed on 24 synthetic graphs (6 seeds). Effect: one consensus edge, c64 FCI twin (all), APOE4 →
  p-tau217 inconsistent (118) → solid (re-run). The sink comparison is paired within stage 119 (both versions in one
  process from the same p-values), so it is unaffected; the page compares the sink against the re-run.
- **Read.** The sink changes no adjacency in any graph, PC or FCI (0 of 320; FCI could have, through Possible-D-SEP,
  and did not). Graphs whose marks change: PC 1–7 per run of 16–24, FCI 8–14. In every consensus (all subjects) the
  MMSE–image edge, where drawn, becomes `image --> mmse` (it was `?-?` under PC, `?->` or `<->` under FCI, and its
  orientation flipped between widths in stage 118); FCI's `education o-> mmse` becomes `education --> mmse`. Every
  other edge at MMSE already pointed into it (p-tau217, GFAP, education under PC). One knock-on: 64 units, FCI, trained
  code, NfL–image (one test, linear only) turns from `nfl ?-> image` to `nfl <-- image`: the arrowhead at the image
  came from the collider `nfl --> image <-- mmse`, which the sink forbids. Held-out consensus: nothing changes.
- **Against the expectation:** all four parts right (PC adjacencies identical; image → MMSE wherever drawn; FCI's
  MMSE → image gone; no consensus adjacency at the image changes), and FCI's adjacencies changed in no graph rather
  than a few; the NfL–image re-orientation at 64 units was not anticipated.
- **Artifact** v6 (`https://claude.ai/artifact/S1B386nspfi7RF1YsHVrcj`): a Knowledge switch under the consensus
  view; with the sink on, the note lists what changed against the same run without it.

