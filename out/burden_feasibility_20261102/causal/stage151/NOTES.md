# Stage 151: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9672–9784 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 151: do crops placed without the factors separate pieces, and does a trained code carry them? (no training; rules written 7 Dec about 17:55, before its code ran and before any result; the user asked "can you create crops that are more agnostic to the underlying latent features?", then said "Yes, draft rules")

- **Why.** Stage 137's four crops were drawn around the bank's known factors: V at the ventricles, L at the lesion
  site (`crop_gate.LESION_VOXEL`), T at the temporal centres. So step A's 5 pieces partly reflect what we knew about
  the generator. On ADNI there is no generator to draw from. This stage asks whether crops that no factor placed still
  separate sub-combinations, and whether the codes carry them.
- **Already known (stated so the rules are not blind to it).** Step A described a label-free grid: 8 boxes of 16³
  with at least 500 voxels in the population mask, all touching the centre. It gave 3 pieces: brain + ventricle + lr
  + sulcal in every box, burden in 1 box, temporal in 4. Thickness showed in none (best box .07).
- **The crops, fixed before any scoring.** `causal/stage151/parcels.npz`, built 7 Dec 17:50 by `parcels.py`
  from the first 1,000 training subjects' images only. No factor, label or test subject was read.
  - sha256: parcels.npz `51c60fb3…2738e`, parcels.py `29be6608…ca6c6`.
  - **Primary: `geometric`, 16 parcels.** k-means (seed 151) on the coordinates of the 84,295 voxels whose sd across
    training subjects is above 2% of the maximum in either view. 5,018–5,889 voxels each.
  - **Described only:** `covary` (16 parcels from voxel intensity profiles; they come out as shells, so they follow
    the factors indirectly) and `geometric` at 32 parcels (built the same way, written to a separate file). Neither
    replaces the primary set, whatever they show.
- **Step A on the parcels, unchanged from stage 145.** Per parcel and view: 64 principal components of the parcel's
  voxels, fitted on training subjects; kernel ridge (`crop_gate`'s readout) on the test subjects.
  - A factor shows in a parcel when its unique R² (the part the other six factors do not explain) is at least .10
    in both views.
  - Signature = the parcels it shows in; pieces = factors with one signature; lattice targets = residuals on the
    factors of every piece whose signature strictly contains its own.
  - The factors only score and name the pieces. They never place a crop.
- **Rule A151 (do label-free crops separate as many pieces as the hand-drawn ones?)**, step A's thresholds:
  - 5 pieces or more: **label-free crops separate as many pieces as the hand-drawn crops**;
  - 3 or fewer: **they separate fewer**;
  - 4: unresolved.
  - The read map below runs if there are at least 3 pieces, whatever the verdict. With 2 or fewer the stage ends at
    step A.
- **The read map, stage 149's, unchanged except for the crops.** Each parcel reads the code: kernel ridge from the
  other view's parcel features to the code whitened at revision 1. U_r = the directions read at held-out R² ≥ .10;
  intersections at cos ≥ .9; peeling at .5; coverage ≥ .70 and purity ≥ .80; recovered = both, in both views.
- **Parity check, before any parcel is scored.** The generalized code, given stage 137's four crops, must reproduce
  step A's `factor_map.json` and stage 149's `ceiling.json` to 1e-6. If it does not, nothing is scored until it does.
- **Gate: the ceiling, run first and alone.** Stage 149's (a) the seven true factors and (b) the perfect 10-unit
  code (seed 149).
  - **Passes** if it recovers at least 80% of the pieces (rounded up: 3 of 3, 4 of 4, 4 of 5, 5 of 6, 6 of 7) in both
    views, in both (a) and (b). A piece missed in either is dropped from rule B151, and this is said wherever it is
    quoted.
  - Otherwise **the map fails its ceiling on these parcels**: no code is read, and the stage ends with a diagnosis.
    No tuning, no second version.
- **Codes** (only if the gate passes): stage 145's step B bundles (M10 s66–75, C8 s6–15, AE10 s66–75, the M10 floor
  s66–68) and step C's five crop codes with their floors.
- **Rule B151 (does the trained whole-view code carry the label-free pieces?):** a piece the ceiling recovers is
  carried if it is recovered in at least 8 of the 10 M10 codes.
  - every such piece carried: **the whole-view code carries the pieces of crops placed without labels**;
  - half or fewer: **it does not**;
  - otherwise unresolved.
  - A carried piece that the floor also recovers (2 or more of 3) is marked: it is no evidence of training, and the
    verdict is quoted with the mark.
- **Described:**
  - C8, AE10, the floors and the crop codes, as stage 149;
  - each parcel's rank and the overlaps against step A's counts;
  - **the region-to-code table and its map**: for each piece's directions, the held-out R² each parcel reads them at
    (median over M10 codes and views), painted onto the parcels over one test subject. This is the picture of how
    image parts relate to the code;
  - which pieces have the same factors as step A's hand-drawn pieces;
  - stability of the signatures: every factor–parcel entry within .03 of the .10 line, and the pieces at lines .08
    and .12;
  - step A (only) on `covary` and on 32 geometric parcels.
- **Expectation** (written before any result):
  - Step A on the 16 geometric parcels gives 4–5 pieces (confidence low). Ventricle and burden show in the central
    parcels only, so they leave the wide piece; temporal shows in the lower lateral parcels; brain and lr show in most
    parcels. Thickness shows in few or none, as in step A's grid.
  - Risk: burden may show nowhere, if the lesion site is a small share of its parcel's variation.
  - The ceiling passes (confidence moderate). M10 is unresolved (confidence low), with brain's piece the likely miss
    again.
- **Run:** on the PC at `nice -n 10`, threads capped at 2, one report at a time, after stage 145's `score.sh` (stage
  149's C3) finishes. Step A takes about an hour across the three parcel sets; the ceiling minutes; the codes about
  3 hours (16 parcels against stage 149's 4). Not ADNI: if it works, ADNI needs its own rules and the user's OK for
  per-subject work.
- **Built 7 Dec about 18:00** (the user's "Yes, build it"): `causal/stage151/parcel_map.py` and `run.sh`.
  - `parcel_map.py` calls stage 145's step A functions and stage 149's read map with the crops as an argument (only
    the per-crop loops are new). It checks parcels.npz's hash before use. `parcels_k32.npz`: 32 geometric parcels,
    2,354–2,902 voxels.
  - The parity check compares step A's regions, signatures, pieces, features and targets, and stage 149's ceiling
    records (a), (b), (c), at 1e-6. Its records of step B's map on (b) are not compared: that is not the read map.
  - A smoke test on fake records exercised the rules text and the figure (`render/region_code.png`: per piece, step
    A's unique R², the ceiling's and M10's read R², painted on the parcels, the signature outlined).
  - `run.sh` started 18:02 (`run.log`). It waits for stage 145's `score.sh`, then: parity (stops if it fails), step
    A on geometric, the ceiling (stops at fewer than 3 pieces or a failed gate), M10/AE10/floors/C8, the crop codes,
    step A on covary and geometric32, then `summary.txt`.
- **Parity passed 18:09** (`causal/stage151/hand/parity.txt`): step A's regions, signatures, pieces, features and
  targets, and stage 149's ceiling records (a), (b), (c), all match (largest difference 0).
- **Read 7 Dec about 18:50** (`run.sh` 18:04–18:45; `summary.txt`, `render/region_code.png`). **Rule A151: 5
  pieces, "label-free crops separate as many pieces as the hand-drawn crops". The gate fails: the read map recovers
  2 of 5 pieces from the true factors (a), 0 from the perfect code (b), so no code is read and B151 has no verdict.**
  - **Step A's pieces:**
    - brain + lr shows in all 16 parcels;
    - thickness + sulcal in 15 (all but the core parcel g09);
    - temporal in 8, the lower lateral parcels;
    - burden in g09 (unique R² .56) and g10 (.36);
    - ventricle in g09 only (.59).
    Temporal, burden and ventricle match hand-drawn pieces. lr joins brain because it shows in every parcel (.24–.93).
  - Stable: one factor–parcel entry is within .03 of the line (temporal in g09, .101), and the pieces are the same at
    lines .08 and .12. The expectation (4–5 pieces) held. The risk that burden shows nowhere did not happen.
  - **The ceiling** ((a) / (b), per view):
    - brain + lr gets no direction: none is common to all 16 parcels' reads at cos .9;
    - thickness + sulcal gets 2 directions, coverage .66–.71;
    - temporal gets 1, coverage .55–.71;
    - burden is recovered in (a) but has purity .74 in one view of (b);
    - ventricle is recovered in (a), and has no direction in one view of (b).
    The expectation (the ceiling passes) was wrong.
  - Described, read after the result: brain + lr's piece is empty, so nothing is peeled from the pieces below it.
    Burden's 3–4 directions then carry brain, and in the figure most parcels read them at about .5–.7.
  - Described: the co-varying parcels give 6 pieces (lr | sulcal | brain | temporal | burden | ventricle; thickness
    shows nowhere). **32 geometric parcels give 7 pieces, every factor alone**: lr in 32, brain 31, sulcal 31,
    thickness 25, temporal 15, ventricle 4, burden 1.
  - So the images' partial observability is there without hand-drawn crops. What fails is the map's "common to
    every crop in the signature" step when a signature holds many parcels. Stage 152's part B finds brain + lr the
    same way (no parcel lies outside its signature), so it is likely to fail its gate for the same reason.

