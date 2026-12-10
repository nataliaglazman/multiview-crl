# Stage 155: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 10199–10341 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 155: do the method's charts carry step A's pieces where their 10-unit parents miss brain and burden? (no training; rules written 7 Dec about 22:40, before its code ran and before any of its results; the user asked "can you further explain the region sub block stages conclusions", then said "Yes, draft rules" to running stage 149's read map on stage 97's 7- and 8-unit charts)

- **Why.**
  - Stage 149's read map passes its ceiling (4 of 5, ventricle missed) but finds only 2 of 4 pieces in M10: brain in 1
    of 10 codes, burden in 7. Read after that result (described there): the trained codes have more crop-readable
    directions than step A has factors (M10's ranks V 3, L 4, T 8, C 6 against 2, 3, 5, 4). Brain trades coverage
    against purity, and burden fails in exactly the three codes where L reads a second direction (s68, s70, s72).
  - The reading behind this stage, formed after stage 149's results: the extra directions are M10's three spare
    units. By claim C3, a code wider than |C| puts every extra unit into curves, non-linear functions of factors it
    already holds. A crop reads a curve of a factor it shows, so the curve enters that crop's subspace and spoils the
    intersections. Consistent with it (described, post hoc): the recipe trained at 8 units (C8, one spare unit) reads
    V 3, L 3, T 6, C 5 and recovers brain in 6 of 10; the untrained floor reads V 2, L 1, T 2, C 2 and recovers brain
    in 2 of 3.
  - The ceiling could not see this: its perfect 10-unit code (b) fills the spare units with independent noise,
    which no crop reads.
  - **Pre-rule check** (7 Dec about 22:30, before these rules; `causal/stage155/unique_share_pre.py` and `.txt`): the
    share of each whitened direction that the rest of the code does not predict (cross-fitted kernel ridge,
    crop_gate's GRID and folds). Stage 153 keeps a candidate only where a crop reads this part.
    - Ceiling (a) median .94 (.83–1.01); (b) .99 (.93–1.02); a curve ceiling (the factors plus three smooth
      functions of them, rotated as (b)) .08 (.01–.55).
    - M10 s66 .31 in both views (smallest .02–.03); s67 .61 (T1; smallest .18).
    - s66's 7-unit chart .83 / .86 (smallest .73); its 8-unit chart .59 / .68 (smallest .23–.28).
    - So M10's directions are partly functions of each other, while the 7-unit chart's are nearly as independent as
      the factors.
  - The method's charts at |C| have no spare units. If the spare directions are why M10 misses brain and burden,
    stage 149's map should find every piece in the 7-unit charts of the same codes. The 8-unit charts (one spare
    unit) sit between.
  - The risk the other way: a chart at |C| is a non-linear map of its parent. Stage 97's 7-unit charts are complete
    read non-linearly in 10 of 10 (F4) but pass the linear rule in only 6 (s67, s68, s72 and s73 fail). A factor
    folded across two chart directions may be split by a map built from linear subspaces.
- **Seen when these rules were written:** stage 149's records (its ceilings, M10, C8, AE10 and the floor, the
  region-to-code table); stage 97's chart records (F4, the linear rule and the own parts per seed); the pre-rule
  check. **Not seen:** any region map on a chart, any chart's crop ranks, the curve ceiling's region map.
- **Codes** (no training): stage 97's bundles `causal/stage97/bundles/c7_s66`–`s75` (7 units) and `c8_s66`–`s75`
  (8 units). Each is the chart of the M10 code that stage 149 read at the same seed (`causal/stage97/bundles.txt`:
  built from `causal/stage82/charts/s97_c10_f97_s{seed}_u{7,8}.npz` and that parent), on the bank's 1,000 test
  subjects; `z_content` is checked against them, as stage 149 checks.
- **The map: stage 149's, unchanged** (`read_map.score_code`). The code is whitened at revision 1; each crop reads it
  (kernel ridge from the other view's crop features, crop_gate's GRID, inner 3-fold CV, cross-fitted over 5 folds);
  U_r is the span of the directions read at held-out R² ≥ .10; step A's signatures, widest first; common directions
  at cos ≥ .9; peeling at .5; coverage ≥ .70 and purity ≥ .80, each defined only where its denominator reads at .10
  or more; recovered means both, in both views.
- **Pieces counted:** the four that stage 149's ceiling recovers (brain, thickness + lr + sulcal, burden, temporal),
  as rule B2 counts them. Ventricle is described only. Stage 149's gate stands; parity reruns it.
- **Rule H7 (does the method's chart at |C| carry step A's pieces?):** a piece is carried if it is recovered in at
  least 8 of the 10 7-unit charts.
  - all four carried: **the chart at |C| carries step A's pieces, found from the images without labels**;
  - two or fewer: **it does not**;
  - three: unresolved.
  - A carried piece that stage 149's M10 floor also recovers (2 or more of 3: brain) is marked: it is no evidence
    of training, and the verdict is quoted with the mark.
- **Rule H8:** the same on the ten 8-unit charts.
- **Reading, fixed now:**
  - If H7 carries all four where rule B2 carried two, the spare directions are the likely cause of B2's misses, and
    the chart at |C| is where the method reads regional sub-blocks. ADNI would need its own rules.
  - If H7 says it does not, the spare-direction reading is not enough: the charts' non-linearity or the map itself
    is the limit, and the region line waits until after 22 Jan (the user's call).
- **Parity, before any chart is scored** (nothing is scored until both pass):
  - stage 149's ceiling records (a), (b) and (c), reproduced through this stage's code to 1e-6;
  - stage 149's record for M10 s66 (both views: ranks, dims, coverage, purity, recovered), to 1e-6.
- **Described:**
  - per seed, the pieces each chart recovers beside its parent's (stage 149), with the chart's linear rule (stage
    97): does burden's recovery follow the linear rule?
  - each crop's rank against step A's counts (2, 3, 5, 4), the ceiling's (3, 3, 5, 4) and M10's (3, 4, 8, 6), and
    the overlaps;
  - per piece, dims, coverage and purity beside stage 149's M10 and C8;
  - the region-to-code table at both chart widths;
  - **the curve ceiling (d):** the seven factors plus brain², brain × lr and tanh(ventricle + thickness), each
    standardized, rotated by stage 149's fixed matrix (seed 149). Do noise-free curves reproduce M10's misses?
  - the unique-share table for every code read here (M10's ten, both chart widths, both views) and the ceilings.
- **Expectation** (written before any result; confidence low):
  - H7: all four carried, brain marked. The likely miss is burden in the charts that fail the linear rule (s67, s68,
    s72, s73).
  - H8: three carried, brain the likely miss (near C8's 6 of 10).
  - The 7-unit charts' ranks equal the ceiling's (3, 3, 5, 4) in at least three of the four crops in most codes.
  - The curve ceiling loses brain's piece (two directions, purity under .80), as M10 does.
- **Run:** on the PC at `nice -n 10`, threads capped at 2, one report at a time: after S16's grid, never beside
  stage 153's or 154's PC runs (check `ps` and this section's tail first). Parity about 10 minutes, the 20 charts
  about 25, the curve ceiling and the unique shares about 10. Not ADNI.
- **Code** (built only with the user's OK): `causal/stage155/chart_map.py`, calling stage 149's `read_map` unchanged
  with chart family labels, plus the curve ceiling and the unique-share table; `run.sh` runs parity, the charts,
  the described parts, then `summary.txt`. Stage 153 (the region-map session's, not built) could add the same
  charts; it would then read a different map on the same codes.
- **Built 7 Dec about 22:53** (the user said "Yes, build it"; nothing scored yet):
  - `causal/stage155/chart_map.py`:
    - `parity`: reruns stage 149's ceiling records (a), (b) and (c), compared in full, and M10 s66, compared on the
      rules' fields; also reruns stage 149's gate. It writes `parity.txt`, and `score` refuses unless that file's
      last line is "parity: passes".
    - `score`: the 20 charts (families CHART7 and CHART8) and the curve ceiling (d) (CEILING_D), all through
      `read_map.score_code`, into `charts.json`. Every chart's `z_content` is checked against the bank's test
      subjects.
    - `unique` writes `unique.json`; `rules` writes `summary.txt`.
  - `test_chart_map.py`: 14 tests, all pass.
    - The H verdicts and the floor mark on constructed counts.
    - The curve ceiling uses stage 149's rotation, and its code is the pre-rule check's.
    - A chart with permuted rows or the wrong width is refused.
    - The unique share is near 1 for independent directions and near 0 for a curve of another direction.
    - The summary's tables build on stage 149's M10 records relabelled as charts. H7 then reads 2 of 4, B2's count.
  - Described only, added in the code before any result:
    - M10 s66's full record (every field) against stage 149's;
    - burden's recovery against the chart's linear rule, per width;
    - the code-views whose crop ranks equal ceiling (a)'s in at least 3 of 4 crops.
  - `run.sh` started 22:53 (PID 3434987, under `setsid`; log `run.log`; lock `run.lock`).
    - It waits while any of these runs: S16's grid, stage 153's `rev_map.py`, stage 154's `both_views.py` and its
      pinned copies, the region-map stages' scripts or `run_pc.sh`. It also waits while the load is over 8, and
      rechecks once after a random 1–3 minutes.
    - Then, in order: the toy test; parity (`--jobs 4`, stops on failure); charts and curve (`--jobs 6`); unique
      shares (`--jobs 6`); the summary. All at `nice -n 10`, 2 threads per process.
    - About an hour once it starts.
  - 23:12: `affinity_guard.sh` (PID 3449365), after the S16 session's 23:02 note that parallel CPU jobs on this PC
    can have their threads pinned to two cores.
    - Every minute while `run.sh` runs, it checks every Python process under `run.sh`. Any with a thread allowed
      fewer than CPUs 0–15 is widened with `taskset -a -p -c 0-15` (placement does not change results).
    - It logs each process's CPU masks after its first minute, and every fix, to `affinity.log`.
    - It never touches S16's or any other stage's processes. It was tested on a dummy pinned to CPUs 0 and 8, which
      it widened.
- **Run 8 Dec 00:47–01:23** (waited for S16 until 00:47). Toy test OK. Parity passes: ceilings (a), (b), (c) and
  M10 s66 match stage 149 in every field. The guard found no pinned process (`affinity.log`: every process 0–15).
- **Read 8 Dec about 01:30** (`causal/stage155/summary.txt`):
  - **Rule H7: 2 of 4 carried, "it does not".** The 7-unit charts recover brain 7, thickness + lr + sulcal 9,
    burden 5 and temporal 9 of 10 (M10: 1, 10, 7, 9).
  - **Rule H8: 2 of 4, "it does not".** The 8-unit charts recover brain 4, thickness + lr + sulcal 10, burden 1 and
    temporal 10.
  - **Reading, fixed in the rules:** the spare-direction reading is not enough; the charts' non-linearity or the
    map itself is the limit, and the region line waits until after 22 Jan (the user's call).
  - Described, what the reading does explain:
    - Crop ranks: the 7-unit charts read V 2, L 3, T 5, C 4, step A's own counts. 16 of 20 code-views equal
      ceiling (a)'s ranks in at least 3 of 4 crops (8-unit charts: 0 of 20). M10's extra crop-readable directions
      are gone at |C|.
    - Unique shares: medians .42 / .45 (M10) → .86 / .87 (7-unit) → .74 / .76 (8-unit).
    - The curve ceiling (d), noise-free, reproduces M10's failure: ranks V 5, L 4, T 8, C 7; brain lost (2 dims,
      purity .73–.77); unique share median .08. Curves do break the map, and that is brain's miss.
    - Brain rises from 1 to 7 of 10 in the 7-unit charts, just under the line. Brain is also the piece the
      untrained floor recovers (2 of 3).
  - Described, what it does not explain: burden.
    - Burden falls from 7 (M10) to 5 (7-unit) and 1 (8-unit), with no link to the chart's linear rule (3 of 6
      that pass, 2 of 4 that fail).
    - Burden's medians sit near the lines (7-unit: coverage .87, purity .86; 8-unit purity .79), and its whole R²
      is low in every family (.62–.65 against the ceiling's .97–.98). The code holds burden only partly, so its
      piece passes or fails on noise. This matches stage 145 step C, where the lesion block barely trained.
  - Expectations: H7 all four, wrong; H8 three, wrong (two); ranks equal the ceiling's, right; the curve ceiling
    loses brain, right.

