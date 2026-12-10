# Stage 137: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7764–7882 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 137: do region-crop views make an image code complete at |C|? (S13's design on the synthetic bank's images; rules written 5 Dec about 18:55, before its code ran and before any result; the user said "Ok let's do that" to S13's design on images, after hearing that S12–S13 pass under completeness)

- **Why.**
  - In the simulator, region-crop views gave a code complete at exactly |C|: S13's dense crops were complete in 6 of
    6, against 0 of 6 for two whole views at 7 units. The ventricle and lesion units were clean (.96).
  - Both checks were dropped under the linear hold rule. Under completeness, the user's criterion since 3 Dec, they
    work.
  - Nothing has been built on images.
- **Bank:** the main bank (`bank_causal_nofield_fixedpos`, 64³), with the residual channel as in the recipe.
- **Crops**, fixed now from the renderer's geometry (coordinates `linspace(−1, 1, 64)` per axis, x y z = array axes):
  - **Lesion centre:** bank.py's FIXED_CENTRE, voxel (27, 22, 37), coordinates (−.14, −.30, .17), at distance .37
    from the centre. 56% of subjects get exactly this voxel; the SD is 2.7 voxels.
  - **Ventricle crop V:** distance < .30 from the centre, minus a ball of radius .17 around the lesion centre. The
    ventricles reach .28 at most, and the white matter's edge is at .34 or more.
  - **Lesion crop L:** a ball of radius .17 (5.4 voxels) around the lesion centre, restricted to distances .29–.40,
    which leaves out the ventricles and the cortex.
  - **Temporal crop T:** two balls of radius .25 at (±.30, .05, −.35), the renderer's bump centres, read as one view.
  - **Cortex crop C:** the superior slab z > .35 inside distance .80, where the temporal bump is under 1e-4.
  - **What S12 assumed each crop shows:**
    - V: the ventricle alone;
    - L: burden (on this bank also a little ventricle);
    - T: temporal and the four global factors (brain, thickness, sulcal, lr);
    - C: the four global factors.
- **Step A, the geometry gate** (CPU, no training):
  - **Readout:** per crop and view, the crop's raw voxels are reduced to 64 principal components (fitted on training
    subjects), then read by kernel ridge (stage 96's grid, 5-fold, on the 1,000 test subjects).
  - **Shows f:** the crop's factor f reads at R² ≥ .50.
  - **Leaks f** (a factor outside the crop's set): f's part not explained by the crop's own factors (kernel ridge on
    the true factors, cross-fitted) reads at R² ≥ .10.
  - **Passes** if, in both views:
    - V shows ventricle and leaks nothing;
    - L shows burden and leaks nothing except ventricle;
    - T shows temporal;
    - C shows at least three of the four global factors and leaks neither ventricle, burden nor temporal.
  - **If it fails:** the boundaries may be revised once, judged on the validation subjects. The gate then reruns on
    the test subjects, and a second failure stops the stage.
- **Step B, training** (GPU; only after the gate passes; submission needs the user's OK):
  - **Crops arm `crop7`:**
    - **Encoder:** one backbone per modality (the recipe's conv backbone, two channels with the residual), applied
      to each crop's sub-volume. Tail pooling within the crop, then one head per crop, shared by the two modalities.
    - **Code:** one 7-unit code laid out as S13's: ventricle 1, lesion 1, global 4, temporal 1. Each head writes
      only its crop's blocks: V the ventricle unit, L the lesion unit, C the global block, T the global block and the
      temporal unit.
    - **Loss:** stage 111's Euclidean InfoNCE (τ .2) on the units each positive pair shares, averaged over pairs.
    - **Positives across modalities only** (a T1 crop with a FLAIR crop), because a scan's crops share its style:
      V–V, L–L, C–C, T–T, C–T and T–C (six pairs).
    - **Training:** code batches every 500 steps on the exported code of both modalities, 31 neighbours; per-view
      jitter of 2 voxels and 3°; AdamW 1e-4, batches of 32, 20,000 steps.
    - **No prediction term**, since S13 had none.
    - **Exported code per view:** V, L, C's global block and T's temporal unit.
  - **Control `whole7`:** stage 111's `warm_euc.py` at 7 units with the same flags, without the prediction term (two
    whole views).
  - **Seeds and jobs:** 76–80 in each arm, in two A100 jobs of five.
- **Step C, scoring** (PC):
  - crop bundles, from a new exporter in `causal_bundle.py`'s format, on the test subjects, with the untrained floor;
  - stage 96's kernel readout, and stage 135's per-factor readout;
  - block purity, and the effect benchmark with stage 123's settings.
- **Rule K, completeness at |C|:**
  - crops complete in at least 4 of 5 and the control in at most 2 of 5: **crop views give completeness at |C| on
    images**;
  - crops in at most 2 of 5: **they do not**;
  - otherwise unresolved.
  - For context: the cosine recipe at 8 units is complete in 6 of 10, and the chart at 7 units in 28 of 28.
- **Rule P, clean local blocks:** per code, the share of the ventricle unit's variance that the ventricle factor
  explains, and the share of the lesion unit's that burden explains (kernel), each as the median over five codes and
  both views.
  - Both at least .80: **clean** (S13: .95).
  - Either at most .50: **not clean**.
  - Otherwise: **partly**.
- **Described:**
  - the per-factor own parts, what the global block holds, and the temporal unit (S13: .39);
  - linear readability, and style read from the code;
  - the effect benchmark against the recipe;
  - the training curves.
- **Expectation** (confidence low):
  - The gate passes for V, T and C; L leaks some ventricle, which is allowed.
  - K: crops complete in 3–5 of 5 (S13's 6 of 6 was a best case without the images' style or the lesion's weak
    contrast), and the control in 0–2.
  - P: clean.
- **Run:** step A on the PC (minutes). Step B needs a new trainer (`causal/stage137/crop_warm.py`, built on
  `warm_euc.py`), with tests and a smoke run first, then two A100 jobs of about 3–5 hours.
- **Step A read 5 Dec about 19:00** (`causal/stage137/crop_gate.py`; `gate_test.txt`, then `gate_test_r1.txt`). **The
  gate fails twice, so the stage stops before any training. On this bank the two local crops cannot be made local.**
  - **First gate** (test subjects; R² of each crop's own factor, then the leaks):
    - V: ventricle .96 / .94; leaks brain .25 / .30.
    - L: burden .86 / .88; leaks brain .64 / .63, thickness .14, lr .16–.19 (ventricle .31, allowed).
    - T: temporal .91 / .89. It also leaked ventricle .53 / .48, because its balls reach to .21 from the centre, into
      the ventricles; the rule did not check T's leaks.
    - C passes: brain, thickness, lr and sulcal read at .73–.96, and it leaks nothing (≤ .00).
  - **Why L leaks:** the lesion's "fixed" centre moves with the anatomy. On the validation subjects, its offset from
    voxel (27, 22, 37) correlates with brain size at −.43, −.67 and +.58 on the three axes. It also correlates with
    ventricle, thickness and lr, because set_position's rule follows the white matter.
  - **So any crop that sees the lesion sees where it sits.** The crop edge also cuts the lesion by an amount that
    depends on its position, so the encoder's pooling would not remove the leak either.
  - **The one revision** was chosen on the validation subjects (5 candidates; `masks(revision=1)`):
    - V keeps only the right ventricle (x > .08): leak .08 / .04 on validation.
    - T leaves out everything within .32 of the centre: ventricle leak −.09 / −.06.
    - L: no candidate passed. The thin shell .29–.34 leaked brain .44 / .51; a larger ball .58 / .62.
    - C is unchanged.
  - **Second gate** (test subjects, revision 1):
    - V: ventricle .95 / .93; still leaks brain .16 / .17. The voxel map puts the leak in the crop's outer shell, where
      the white matter's edge reaches for small brains.
    - L: burden .82 / .85; leaks brain .53 / .54 and thickness .11 / .12.
    - T: temporal .90 / .89; no leak (−.03).
    - C passes as before.
  - **Expectation** (V, T and C pass; L leaks only ventricle): wrong for V and L.
  - **Reading.**
    - S13 assumed one-factor crops for the ventricle and the lesion. This bank's images do not give them. The lesion's
      position follows the white matter, and the white matter's edge reaches the ventricle crop.
    - The cortex and temporal crops behave as assumed.
    - This is S11's warning on real anatomy: brain size shows in every region.
    - Making L local needs a bank whose lesion position is truly fixed, plus a smaller ventricle crop: a new bank and
      new references, for the user to decide. No GPU job was prepared or submitted.
- **Closed 6 Dec about 20:10, recorded as a limit.** The user said "Yes let's do that" to closing it rather than
  building a new bank: it is off the paper's main line and would cost days.
  - For the paper's limitations, one sentence: region-crop views give one-factor views only if local structures do
    not follow global anatomy. In this renderer the lesion's position follows the white matter and so brain size,
    and S11 found brain size in every region of real anatomy too.

