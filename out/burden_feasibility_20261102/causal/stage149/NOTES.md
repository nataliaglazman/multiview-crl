# Stage 149: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9506–9641 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 149: read the other way (each crop reading the code), does a region map find step A's pieces, first from the true factors and then from trained codes? (no training; rules written 7 Dec about 14:20, before its code ran and before any result; the user said "Yes, draft rules" to a replacement for stage 145's step B map that must pass a ceiling first)

- **Why.** Stage 145's step B map recovers 0 of 5 pieces from the seven true factors (revision 1's ceiling), so it
  cannot judge a code.
  - It fits each crop's image linearly from the code. The images are non-linear in factors that the bank's causal model
    correlates, so the fit leans on factors outside the crop.
  - Its variance-weighted rank also drops a crop's weaker factors.
- **The map, read the other way.** Per code and view, the code is whitened on every component above numerical zero
  (stage 145's revision 1).
  - **Each crop reads the code.** A kernel ridge regression goes from the other view's crop features to the whitened
    code:
    - the features are those steps A and B read (`causal/stage145/crop_pcs.npz`, 64 training-fitted components,
      standardized);
    - the hyperparameters come from `crop_gate`'s GRID, one setting shared by every code direction, so the result
      does not depend on the code's basis. Inner 3-fold CV picks it on the mean held-out R²;
    - predictions are cross-fitted over 5 folds.
  - U_r is the span of the code directions the crop reads at held-out R² of .10 or more (step A's line, measured on
    code directions): the eigenvectors of the cross-fitted residual covariance with eigenvalue .90 or less.
  - **Why it should work:** what a crop shows of the code depends only on the factors the crop shows. A direction of
    a factor outside the crop enters only through non-linear dependence on the crop's factors, which the .10 line is
    meant to remove.
  - **Pieces and scores as stage 145's step B, unchanged:**
    - step A's signatures, widest first;
    - common directions at cos ≥ .9;
    - peeling, keeping directions with at least .5 of their length;
    - coverage ≥ .70 and purity ≥ .80, each ratio defined only where its denominator reads at .10 or more;
    - recovered means both, in both views.
- **Code:** `causal/stage149/read_map.py`, reusing `region_map.py`'s intersection, peeling and scoring.
  - Its test (`test_read_map.py`, before the ceiling runs) is a toy with a non-linear causal model and crops that are
    non-linear in their factors.
  - The test must show step B's map losing a shared direction there and this map recovering every piece.
- **Gate: the ceiling, run first and alone.**
  - (a) the seven true factors (test subjects);
  - (b) a perfect 10-unit code: the seven factors plus three independent standard normal columns, rotated by a fixed
    random orthogonal matrix (seed 149).
  - **The map passes** if it recovers at least 4 of the 5 pieces in both views, in both (a) and (b). A piece missed
    in either is dropped from the rules below, and this is said wherever they are quoted.
  - **3 or fewer in either: the map fails its ceiling.** No code is read and the stage ends with a diagnosis. There
    is no tuning and no second version in this stage.
  - Described: step B's map on (b), and (c), (b) passed through an elementwise tanh and whitened again (a mildly
    non-linear perfect code).
- **Codes** (only if the gate passes):
  - stage 145's step B bundles: M10 s66–75, C8 s6–15, AE10 s66–75, the M10 floor s66–68;
  - after step C, its five crop codes and their untrained floors.
- **Rule B2 (does a trained whole-view code carry the pieces):** a piece the ceiling recovers is carried if it is
  recovered in at least 8 of the 10 M10 codes.
  - every such piece carried: **the whole-view code carries the pieces, found from the images without labels**;
  - half of them or fewer: **it does not**;
  - otherwise unresolved.
- **Rule C3 (does crop training give the pieces; written before step C's results):** a piece the ceiling recovers is
  carried if it is recovered in at least 4 of the 5 crop codes. Same three outcomes, with the verdict **crop training
  gives the pieces** or **it does not**. It sits beside stage 145's C2, which uses the failed map.
- **Described:**
  - C8, AE10 and the floors, as stage 145;
  - each crop's rank (the number of directions it reads) against step A's counts, and the overlaps;
  - **the region-to-code table**, the answer to "how different parts of the image relate to the code": per family,
    for each piece's directions, the held-out R² each crop reads them at (median over codes and views), beside the
    same table for the ceiling.
- **Expectation** (written before any result):
  - The ceiling passes, 5 of 5 in (a) and (b) (confidence moderate). Brain's piece is the most fragile: V shows
    brain at .10/.11. Here, though, a direction is measured given only the crop's own factors, which should put it
    above the line.
  - M10 is unresolved, 3–4 of 5 carried (confidence low). The likely miss is burden's piece: burden is every code's
    weakest own part, .61–.67.
  - AE10 loses burden's piece. The floor carries none. C3 is unresolved (confidence low).
- **Run:** on the PC at `nice -n 10`, threads capped at 2, one report at a time. The ceiling takes minutes; the codes
  take about 40 minutes. The codes are not run while stage 145's `score.sh` runs. Not ADNI: if B2 works, ADNI needs
  its own rules.
- **Built 7 Dec about 14:25:** `causal/stage149/read_map.py`, `test_read_map.py` (5 tests pass), `score_codes.sh`.
  - The toy has factors a, b (linear in a), c, and e. Part of e is a's square, but e shows in no crop that both R1
    and R2 see.
  - On it, step B's map gives R1 and R2 rank 3 and a 2-dimensional overlap, pulling in e. The read map gets every rank
    and overlap right and recovers all four pieces, each at correlation > .95 with its factor's linear residual.
  - Stage 145's `score.sh` now also waits for `read_map.py` and `score_codes.sh`.
- **Gate read 7 Dec about 14:35** (`ceiling.json`, `ceiling.txt`): **it passes, 4 of 5 in both (a) and (b).
  Ventricle's piece is missed in both, so rules B2 and C3 count 4 pieces: brain, thickness + lr + sulcal, burden,
  temporal.**
  - Coverage and purity, (a) reading FLAIR / T1 crops:
    - brain .95/.89 and .95/.90;
    - thickness + lr + sulcal .88/.84 and .99/.98;
    - burden .84/.83 and .96/.94;
    - temporal .88/.88 and .99/1.00.
  - Ventricle's piece gets 1 direction with purity .88/.82, but coverage only .57/.50.
  - The read map's ranks: V 3 (step A 2), L 3, T 5, C 4. Overlaps match step A in (a): V–L 2, T–C 4, and 1 for the
    brain-only pairs. In (b), V–T is 2.
  - The region-to-code table hints at why ventricle fails: its direction is also read by T and C at about .28, where
    ventricle does not show. V's third direction (V reads 3 where step A has 2) likely mixes into the piece. Not
    checked further.
  - Described:
    - (c), the tanh code, also gets 4 of 5. There ventricle's coverage passes (.70/.71) but its purity fails in one
      view (.80/.76).
    - Step B's map on (b) recovers 0 of 5 (V–L 0), as on (a) in stage 145.
- **Codes read 7 Dec about 15:10** (`score_codes.sh` 14:31–15:07; `read_map_codes.json`, `read_map_c8.json`,
  `read_map.txt`). **Rule B2: 2 of the 4 pieces the ceiling recovers are carried, "it does not".**
  - Recovered, of 10 M10 codes: thickness + lr + sulcal 10, temporal 9, burden 7 (one short of the line), brain 1.
    Ventricle 0 (not counted).
  - The others:
    - C8: brain 6, thickness + lr + sulcal 10, burden 6, temporal 10;
    - AE10: brain 1, thickness + lr + sulcal 10, burden 0, temporal 0 (it loses burden and its child temporal);
    - the floor: brain 2 of 3, nothing else. Brain's piece is in an untrained code, so it is no evidence of
      training.
  - **Why brain and burden miss (described, read after the result):**
    - The trained codes have more crop-readable directions than step A has factors. M10 ranks are V 3, L 4, T 8,
      C 6 against 2, 3, 5, 4; overlaps are V–T, V–C, L–T and L–C 2 against 1, and T–C 6 against 4. The ceiling's
      spare directions were noise, so the gate did not test this.
    - Brain trades coverage against purity. With 2 directions coverage is .85–.93 but purity .72–.79. With 1,
      purity passes in most but coverage is .38–.79.
    - Burden fails in exactly the three codes (s68, s70, s72) where L reads a second direction there: purity
      .76–.79 in one view. In the other seven it has coverage .83–.95 and purity .86–.97.
  - **The region-to-code table, M10** (held-out R² at which each crop reads the piece's directions, median):
    - brain: V .55, L .66, T .87, C .87;
    - thickness + lr + sulcal: V .05, L .08, T .74, C .70;
    - burden: V .02, L .52, T .11, C .11;
    - temporal: V −.01, L −.02, T .69, C −.08;
    - ventricle's direction is read everywhere (V .51, L .49, T .64, C .62), so it is not a ventricle direction.
    - For thickness + lr + sulcal, burden and temporal, the trained code has a sub-block that the crops pick out in
      step A's pattern, found without labels. Brain and ventricle do not separate cleanly.
  - The expectation (unresolved, 3–4 of 5, burden the likely miss) was wrong: brain is the main miss, and burden is
    one code short.
  - **Step C:** stage 145's `score.sh` now also runs this map on the crop codes for rule C3
    (`read_map_crops.json`, `read_map_with_crops.txt`).
- **C3 read 7 Dec about 18:05** (scored 17:50–18:03; `read_map_crops.json`, `read_map_with_crops.txt`). **Rule C3:
  2 of the 4 pieces the ceiling recovers are carried, "it does not".**
  - Recovered, of 5 crop codes: thickness + lr + sulcal 5, temporal 5, brain 0, burden 0 (ventricle 0, not
    counted). The crop floors recover none.
  - These are the same two pieces M10 carries under B2. Crop training adds neither brain nor burden.
  - **Why (described, read after the result):** the crop codes have far more crop-readable directions than
    factors.
    - Ranks are V 8, L 9, T 16, C 12, against step A's 2, 3, 5, 4 (M10: 3, 4, 8, 6). The T–C overlap is 10 against 4.
    - Burden's piece gets 6 directions, with coverage .69 and purity .79. Brain's coverage is .67.
    - The untrained crop floors read no direction at .10 in any crop.
  - Region-to-code table, crop codes: burden's directions are read by L at .40 (M10 .52) and by T and C at .11;
    temporal's by T at .41 (M10 .69).
  - The expectation (C3 unresolved, confidence low) was wrong: it does not. This agrees with C1 (0 of 5 runs):
    the small crops' blocks barely train.

