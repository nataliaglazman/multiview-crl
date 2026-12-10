# Stage 153: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9920–10023 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 153: does a map built from which code directions each crop's image depends on pass its ceiling, and do the trained codes then carry step A's pieces? (no training; rules written 7 Dec about 20:30, before its code ran and before any of its results; after stage 152 failed its ceiling, the user said "Yes, draft rules" to reversing the map)

- **Why.**
  - Stage 149's map counts the code directions a crop predicts. The bank's edges are non-linear (leaky ReLU), so a
    crop that shows brain also predicts part of ventricle's direction. Ventricle's piece tilts (coverage .57,
    against .83 for the best single direction).
  - Stage 152 counted what a crop predicts beyond the crops outside the signature. That also counts factors a crop
    shows more clearly than those crops: V and L read brain's direction at .57–.68, T and C at .88–.90. The narrower
    pieces filled the code and brain's piece came out empty (3 of 5).
  - Step A decides "shows" from the image's side. A factor shows in a crop when the crop reads the factor's unique
    part (what the other six factors do not explain, by kernel ridge) at R² .10 or more. The same rule works with
    the code's directions in place of the factors, and then needs no labels: the code stands in for the factors.
  - If a code is an invertible linear map of the factors, a crop's image depends on exactly the span of the
    directions of the factors it shows. A leak (a crop predicting a factor through one it shows) is not in that
    span, and no crop is compared with another.
- **The reversed map** (per code and view; the code whitened at revision 1, as stages 149 and 152):
  - **Candidate directions (a decoder).**
    - Kernel ridge from the whitened code to the other view's crop features (`causal/stage145/crop_pcs.npz`, 64
      PCs, standardized), cross-fitted over crop_gate's 5 folds.
    - It uses crop_gate's GRID, with one setting for all 64 outputs picked by inner 3-fold CV.
    - On each held-out subject, the Jacobian of the fitted map (analytic for the RBF kernel). The crop's gradient
      matrix is the mean of JᵀJ over subjects.
    - Its eigenvectors, largest first, are the crop's candidates (outer product of gradients). Directions the image
      does not depend on have eigenvalues near zero.
  - **Which candidates the crop shows (step A's rule).**
    - A candidate u's unique part is u·z minus its cross-fitted kernel-ridge prediction from the code's other
      directions (the other candidates, as coordinates; `crop_gate.residual`, unchanged).
    - The crop shows u when `crop_gate.kernel_r2` reads u's unique part from the crop's features at .10 or more
      (step A's readout and line, unchanged).
    - Every candidate is tested. The crop's subspace is the span of the candidates it shows.
  - **Pieces, peeling and scores: stage 149's, unchanged.** Only the crops' subspaces change.
    - `region_map.find_pieces`: widest signature first, the directions common (cos ≥ .9) to the signature crops'
      subspaces, minus wider pieces' directions, keeping those with ≥ .5 of their length.
    - `read_map.score_pieces`: coverage ≥ .70 and purity ≥ .80, each ratio defined only where its denominator reads
      at .10 or more. Recovered means both, in both views.
- **Code and checks, before the ceiling runs** (`causal/stage153/rev_map.py`, `test_rev_map.py`, `run.sh`).
  - **Step A parity:** take the seven true factors as the code (standardized, not whitened), the unit vectors as
    candidates and each view's own crop features. The unique R² must then reproduce step A's table
    (`causal/stage145/factor_map.json`, every crop, factor and view) to 1e-6.
  - **Stage 149 parity:** with each crop's subspace taken from stage 149's read instead, it reproduces stage 149's
    ceiling records (dims, coverage, purity, recovered) to 1e-6.
  - **Unit tests:**
    - The analytic Jacobian matches finite differences of the fitted map (relative error under 1e-4).
    - A toy in which (i) a factor e shown in one crop is a strong non-linear function (a²) of a factor a that every
      crop shows, and (ii) a shows weakly in one crop and clearly in the others.
    - On the toy, stage 149's map must contaminate or lose a piece, and stage 152's must lose a's piece.
    - This map must recover every piece: one direction each, at correlation > .95 with its factor's linear residual
      on the wider pieces' factors, with each crop's subspace at its true rank.
  - If a parity check or a test fails, nothing is scored until it passes.
- **Gate: the ceiling, run first and alone.** Stage 149's (a) the seven true factors and (b) the perfect 10-unit code
  (seed 149).
  - **Rule E1 (does reading from the code's side give a map that passes its ceiling?):**
    - 5 of 5 in both views, in both (a) and (b): **the reversed map passes its ceiling in full**;
    - at least 4 of 5 in both, but not 5 of 5 in both: **it passes the gate as stage 149's map did**. The codes are
      then read on the pieces both (a) and (b) recover;
    - 3 or fewer in either: **the reversed map fails its ceiling**. No code is read, and there is no tuning and no
      second version in this stage.
  - Described:
    - (c), the tanh code;
    - each crop's rank against step A's count (V 2, L 3, T 5, C 4) and stage 149's (V 3, L 3, T 5, C 4 in (a));
    - in (a), the smallest principal-angle cosine between each crop's subspace and the true one (the span of the
      directions of the factors step A says it shows);
    - **the same map with each crop's rank set to step A's count** (its top candidates, no unique-part test), from
      the same decoders. It takes step A's labels through the counts, so it is not a rule.
- **Codes** (only if the gate passes): stage 145's step B bundles (M10 s66–75, AE10 s66–75, the M10 floor s66–68,
  C8 s6–15), then step C's five crop codes with their floors (last: at 32 units they are the slowest).
- **Rule E2 (with this map, does the trained whole-view code carry step A's pieces?):** a piece the ceiling
  recovers in both (a) and (b) is carried if it is recovered in at least 8 of the 10 M10 codes.
  - every such piece carried: **the whole-view code carries the pieces, found from the images without labels**;
  - half of them or fewer: **it does not**;
  - otherwise unresolved.
  - A carried piece that the floor also recovers (2 or more of 3) is marked: it is no evidence of training, and the
    verdict is quoted with the mark.
- **Described:**
  - C8, AE10, the floors and the crop codes (C3's count under this map, at least 4 of 5);
  - per family and piece, the recovered counts, dims, coverage and purity beside stage 149's;
  - M10's crop ranks against step A's counts and stage 149's (V 3, L 4, T 8, C 6 against 2, 3, 5, 4);
  - the region-to-code table: per piece and crop, the share of the crop's dependence (its gradient matrix's
    trace) along the piece's directions, median over codes and views.
- **Part B, stage 151's 16 geometric parcels.** It runs only if part A's gate passes.
  - The same map on stage 151's step A (brain + lr | thickness + sulcal | temporal | burden | ventricle), features
    and targets, with its own ceiling and stage 151's gate: at least 4 of 5 in both views, in both (a) and (b).
  - **Rule E2p:** as E2, on M10 and the M10 floor only.
  - Described: stage 151's region-to-code figure redrawn from this map (the dependence shares, M10's median).
  - **Not added: the whole image as a 17th crop.** The user asked about this, to catch brain + lr. The whole image
    shows every factor, so every signature would gain it and no piece would change. Brain + lr's intersection
    would only get one more subspace. Brain + lr already shows in all 16 parcels; what failed in stage 151 was
    lining up one code direction across 16 reads that leaks had tilted differently. This map has no leaks, so part
    B tests the 16-parcel intersection again.
- **Expectation** (written before any result):
  - E1: the reversed map passes its ceiling in full, 5 of 5 (confidence low to moderate).
    - The likely miss is brain in V: step A reads brain's unique part in V at .10 and .11, on the line. If V's
      subspace loses brain's direction, brain's and ventricle's pieces both fail, and so does E1 (3 of 5).
    - Each crop's rank in (a) equals step A's count in at least 3 of the 4 crops.
  - The described variant with step A's counts: 5 of 5 in (a) and (b) (confidence moderate).
  - E2: unresolved, 4 of 5 (confidence low). Brain's purity rises above stage 149's (.72–.79 in M10).
  - Part B: its gate fails (confidence low to moderate). Brain's unique R² is .14–.15 in g12 and g15, so the
    16-parcel intersection stays fragile.
- **Run:** on the PC at `nice -n 10`, threads capped at 2, 6 jobs split by code, view and crop, one report at a time.
  - Each crop costs one decoder and two kernel fits per code unit: about 3 minutes at 10 units and 9 at 32.
  - The ceiling with both parity checks takes about 40 minutes. Then part A's codes take about 2.5 hours, part B
    about 4.5 hours and the crop codes about 2 hours, last. About 9–10 hours in all, overnight.
  - Not ADNI.

