# Stage 152: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9785–9919 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 152: does a read map conditioned on the crops outside each piece's signature pass its ceiling, and do the trained codes then carry step A's pieces? (no training; rules written 7 Dec about 18:20, before its code ran and before any of its results; the user asked "is there a further way to improve this", then said "Yes, draft rules" to a conditional read map)

- **Why.** Stage 149's map counts a code direction as read by a crop when the crop predicts it at held-out R² of .10
  or more. That is raw readability. Step A used unique readability for the factors, and the two differ a lot:
  - T reads ventricle at .63 raw and −.02 unique; V reads burden at .64 and .00; V and L read thickness at .50–.53
    and .00.
  - The bank's causal model is non-linear (leaky ReLU edges), so these leaks add directions to a crop's read subspace.
    M10's crops read V 3, L 4, T 8, C 6 directions, against step A's 2, 3, 5, 4.
  - **Checked 7 Dec about 18:15, after stage 149's results and before these rules:** in stage 149's ceiling (a),
    ventricle's found direction weights the standardized factors brain −1.27, ventricle +1.19, thickness +.40,
    burden +.34, temporal +.30. The best single direction for ventricle's target weights thickness −.45, burden −.08,
    temporal −.09, and would reach coverage .83, against the found direction's .57. V and L read thickness, burden
    and temporal through their correlations with brain and ventricle, so U_V ∩ U_L tilts toward them.
  - Stage 149 peels wider pieces out of narrower ones but never narrower ones out of wider. A direction leaked into
    every crop therefore lands in brain's piece (M10's brain: 2 directions, purity .72–.79), and one leaked into V
    and L lands in ventricle's.
- **The conditional read map** (per code and view; the code whitened at revision 1, as stage 149):
  - **A read from a set of crops:** kernel ridge from the other view's features of those crops side by side
    (`causal/stage145/crop_pcs.npz`, each standardized) to the whitened code. It uses `crop_gate`'s GRID with gamma
    divided by the number of crops (the same kernel width per feature as one crop), one setting for every code
    direction picked by inner 3-fold CV, cross-fitted over 5 folds. For one crop this is stage 149's read,
    unchanged. A read from no crop leaves the code's whole covariance.
  - **What crop r reads beyond a set B:** the code directions whose held-out R² rises by .10 or more when r's
    features join B's (generalized eigenvectors of the residual covariance from B minus that from B plus r, relative
    to the code's covariance). This is step A's line, applied to unique readability.
  - **Each piece, narrowest signature first:** the directions common (cos ≥ .9) to what every crop in its signature
    reads beyond the crops outside it. Brain's signature has no crop outside it, so its read is stage 149's plain read.
  - **Peeling runs the other way from stage 149:** each piece loses the directions of every piece whose signature
    its own strictly contains, keeping directions with at least .5 of their length. The crops outside a signature
    show every wider piece, so conditioning on them already removes the wider pieces from a narrower one.
  - **Scores as stages 145 and 149, unchanged:** coverage ≥ .70 and purity ≥ .80, each ratio defined only where its
    denominator reads at .10 or more; recovered means both, in both views.
  - 11 reads per code and view (each crop alone; V+L, T+C, V+T+C, L+T+C, V+L+T, V+L+C; all four), against stage
    149's 4.
- **Code and checks, before the ceiling runs.** `causal/stage152/cond_map.py` reuses stage 149's read, intersection,
  peeling and scoring.
  - **Parity:** on the ceiling codes, its single-crop reads reproduce stage 149's (every direction's R², to 1e-6).
    With conditioning off and peeling in stage 149's direction, it reproduces stage 149's ceiling records.
  - **A toy test** (`test_cond_map.py`): factor a shows in every crop; b, c and e each show in one crop; e depends on
    a² strongly enough that the crops not showing e read its direction at R² of about .36. Stage 149's map must lose
    e or contaminate a's piece there, and this map must recover every piece.
  - If parity or the test fails, nothing is scored until they pass.
- **Gate: the ceiling, run first and alone.** Stage 149's (a) the seven true factors and (b) the perfect 10-unit code
  (seed 149).
  - **Rule D1 (does conditioning fix the map?):**
    - 5 of 5 in both views, in both (a) and (b): **conditioning fixes the map**;
    - at least 4 of 5 in both, but not 5 of 5 in both: **it passes the gate as stage 149's map did, but does not
      fix it**. The codes are then read on the pieces both (a) and (b) recover;
    - 3 or fewer in either: **the conditional map fails its ceiling**. No code is read, and there is no tuning and no
      second version in this stage.
  - Described: (c), the tanh code; stage 149's map beside it.
- **Codes** (only if the gate passes): stage 145's step B bundles (M10 s66–75, AE10 s66–75, the M10 floor s66–68, C8
  s6–15) and step C's five crop codes with their floors.
- **Rule D2 (with this map, does the trained whole-view code carry step A's pieces?):** a piece the ceiling recovers
  in both (a) and (b) is carried if it is recovered in at least 8 of the 10 M10 codes.
  - every such piece carried: **the whole-view code carries the pieces, found from the images without labels**;
  - half of them or fewer: **it does not**;
  - otherwise unresolved.
  - A carried piece that the floor also recovers (2 or more of 3) is marked: it is no evidence of training, and the
    verdict is quoted with the mark.
- **Described:**
  - C8, AE10, the floors and the crop codes (C3's count, at least 4 of 5, under this map);
  - per family and piece, the recovered counts, dims, coverage and purity beside stage 149's, and which codes change;
  - the conditional region-to-code table: per piece, the R² each crop of its signature adds beyond the crops outside
    it (median over codes and views);
  - **the mechanism check** for what I told the user: in M10, the kernel R² of ventricle's target from stage 149's
    brain piece (in the codes where it has 2 directions) against that from this map's brain piece.
- **Part B, the label-free parcels.** Rules written now, after stage 151's step A (5 pieces: brain + lr | thickness +
  sulcal | temporal | burden | ventricle) and before its ceiling or codes. It runs only if part A's gate passes.
  - The same map on stage 151's 16 geometric parcels (its step A pieces, targets and features), with its own ceiling
    and stage 151's gate: at least 80% of the pieces, rounded up, in both views, in both (a) and (b).
  - **Rule D2p:** as D2, on M10 and the M10 floor only, to keep the cost down.
  - Described: stage 151's region-to-code figure redrawn from this map.
- **Expectation** (written before any result):
  - D1: conditioning fixes the map, 5 of 5 in (a) and (b) (confidence moderate). Ventricle's piece comes out near the
    best single direction (coverage about .8).
  - D2: M10 carries 4 of 5, unresolved (confidence low). Burden passes in the three codes stage 149 missed, and
    brain's purity rises. Brain or ventricle is the likely miss: if M10 holds them in shared directions, no linear map
    splits them.
  - The floor still recovers brain (marked). AE10 still loses burden and temporal. The crop codes stay at 2 or 3 of 4
    (confidence low).
  - Part B: harder than part A (intersections over many parcels); no further expectation.
- **Run:** on the PC at `nice -n 10`, threads capped at 2, one report at a time, after stage 151's `run.sh`.
  - Part A: the ceiling takes minutes; the codes about 2–2.5 hours (11 reads against stage 149's 4).
  - Part B: about 3 hours.
  - Not ADNI.
- **Built 7 Dec about 18:30** (the user's "Yes, build it"): `causal/stage152/cond_map.py`, `test_cond_map.py`,
  `run.sh`.
  - `cond_map.py` reuses stage 149's read (unchanged for one crop), intersection, peeling and scoring. It adds
    reads from several crops, "what r reads beyond B", the narrow-first pieces and the reversed peeling.
  - **The toy test passes (8 tests).** With e at k = .6, R1 and R2 read e's direction, so stage 149's map gives
    a's piece 2 directions and loses e. The conditional map recovers all four pieces, each at correlation > .95 with
    its factor's linear residual. A one-crop read matches `read_map.read_subspace` to 1e-10.
  - A smoke test on stage 149's records, dressed with random fields, exercised the summary and part B's figure.
    Its numbers are fake and stay in the scratchpad.
  - `run.sh` started 18:31 (`causal/stage152/run.log`). It waits for stage 151's `run.sh`, then runs: the test;
    parity (it stops if that fails); the ceiling (it stops if the gate fails); M10, AE10, the floors and C8; the
    crop codes; part B's ceiling, then M10 and the floor if part B's gate passes; `summary.txt`.
  - Stage 151's ceiling on the parcels failed at 18:22, just after these rules were written: its map recovers
    brain + lr in no code-view (no direction is common to all 16 parcels). Part B tests the conditional map there.
- **Read 7 Dec about 19:00** (`run.sh` finished 18:55; `causal/stage152/summary.txt`, `hand/ceiling.json`). The toy
  test passes; parity passes (single-crop reads and stage 149's records, all three ceilings, both views).
  - **Rule D1: the conditional map fails its ceiling.** (a) 3 of 5 and (b) 3 of 5: brain no, ventricle yes,
    thickness + lr + sulcal no, burden yes, temporal yes. (c) 2 of 5 (ventricle also lost). Stage 149's map: 4 of 5
    in each (ventricle the miss). No code is read and part B does not run. As the rules say, there is no tuning and
    no second version in this stage.
  - Ventricle is fixed, as expected: coverage .81–.83, purity .88–.93. Brain has no direction in (a) or (b).
    Thickness + lr + sulcal: coverage .68 (T1 code, (a)) or purity .69–.75 (the other three code-views). The
    expectation (5 of 5, confidence moderate) was wrong.
  - Described, read after the result (ceiling (a), mostly the T1 code read from FLAIR crops; scratchpad scripts,
    not kept):
    - Brain's plain candidate is one clean direction (standardized weights brain −.95, every other ≤ .16). But the
      narrower pieces hold 7 directions in the 7-unit code (8 in the FLAIR code), against the expected 6
      (1 + 3 + 1 + 1). They span the whole code, so the reversed peeling leaves brain's direction 0.00 of its length.
    - The extra directions come from wider pieces' factors that a crop shows **more clearly** than the crops outside
      its signature, not from factors only it shows. V and L read brain's direction at .57 and .68, T and C at .88
      and .90. So "beyond V + L", both T and C add brain (thickness + lr + sulcal's directions load brain −.74/+.75,
      ventricle +.55/−.40). C, which does not show ventricle, raises ventricle's direction from .45 (V + L) to .71
      (V + L + C) by supplying brain.
    - A factor shown in two crops is read better from both. Temporal's second direction (thickness +.86) is read at
      .38 from C alone, .47 from V + L + C and .57 with T added: a gain of .10, at the line.
    - Reading crops side by side reads some directions slightly worse than one crop alone (C .88 → V + L + C .84 on
      one thickness + lr + sulcal direction). This is minor.
    - So "what a crop reads beyond the crops outside" counts "shows it more clearly" as well as "shows it alone".
      Peeling narrower pieces out of wider ones then empties brain.
  - Not run: rule D2, the mechanism check, the crop codes, part B.
  - The fix suggested after stage 151 (the widest piece as everything read minus the narrower pieces) would not
    work: here the narrower pieces already fill the code.
  - **Proposed next, not yet agreed with the user:** reverse the map. Ask which code directions each crop's image
    depends on once the whole code is known (code → crop), rather than which directions the crop predicts.
    - This is partial observability's own definition, and the one step A uses for the factors (unique readability
      given the other factors). Leaks through correlated or non-linearly related factors drop out, and crops are
      never compared with each other.
    - Stage 149's intersections and peeling then apply unchanged.

