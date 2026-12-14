### Stage 186: is stage 185's contrastive deficit an edge-of-field effect of training's shifts and rotations? (no training; rules written 11 Dec about 13:15, after stage 185 was read and before this stage's code exists or any of its results; the user said "ok let's do both" to "(a) test whether the contrastive deficit grows with a structure's closeness to the field edge, across all 192 measures …")

- **Why.**
  - Stage 185's rule U read "suppression": at 512 units the autoencoder's lead (D +.061) sits on measures both scans
    show.
  - Its largest leads are posterior-fossa structures at the bottom edge of the field: cerebellar cortex L/R +.20/+.18,
    brainstem +.17, fourth ventricle +.11. Then come parietal, occipital and orbitofrontal regions (+.11 to +.14).
  - The contrastive recipe shifts each view independently by up to 3 voxels (6 mm) and rotates it up to 3° about
    each axis (`warm.py --jitter 3 --rotate 3`). The autoencoders train without either.
  - Anatomy that these moves carry across the image's edge differs between the two views. An objective that matches
    the views can learn to ignore it. That would be invariance to the augmentation, not InfoNCE suppression.
  - **This stage knows stage 185's top ten.** Its exposure and measure placement come from the atlas alone, fixed
    before any other measure's D is seen.
- **Exposure** (on the PC, from SPM's group atlas `spm/tpm/labels_Neuromorphometrics.nii`; no subject's data):
  - The atlas is resampled by world coordinates (nearest label) onto the bank's 1 mm MNI grid (181×217×181), and each
    label's indicator is reduced to the bank's 2 mm 96³ box with stage 156's `to_bank`. A 2 mm voxel belongs to a
    label when at least half its block does.
  - The field is where `to_bank` of an all-ones 1 mm map is at least .5. Each voxel's distance to the edge is the
    Euclidean distance (in 2 mm voxels) to the nearest voxel outside the field.
  - A voxel's reach under training's moves is 3 + r·sin 3°, where r is its distance (voxels) from the box centre
    (shift plus rotation). A voxel is exposed when its distance to the edge is ≤ its reach.
  - **A measure's exposure** is the share of its structure's voxels that are exposed. The structure is the union of
    its atlas labels, from a fixed table (Desikan region → Neuromorphometrics labels, in `edge.py`, both hemispheres
    as the measure's).
    - Global, white-matter, corpus callosum, hypointensity, choroid, vessel, optic chiasm, fifth-ventricle, CSF and
      ICV measures have no placed structure and are left out (listed).
  - Described: each measure's mean distance from the box centre.
- **D:** stage 185's per-measure D (the autoencoder's minus the contrastive code's R², seeds' median, views averaged;
  stage 181 part B's readout), at 20, 64 and 512 units, whole measures and own parts.
  - **Replica gate:** the readable D at 512 (whole) reproduces stage 185's +.061 within .002, or nothing is read.
- **Rule E: is the deficit at the edge?** On readable, placed whole measures at 512 units:
  - Groups: **exposed** (exposure ≥ .05) and **unexposed** (exposure < .01); D per group with paired intervals, and
    their difference.
  - **Edge explains it:** D_exposed − D_unexposed ≥ .05 with its interval above 0, and D_unexposed ≤ .02 with its
    upper bound ≤ .04.
  - **Edge contributes:** otherwise, D_exposed − D_unexposed ≥ .03 with its interval above 0.
  - **Not the edge:** the difference within ±.01 with its interval within ±.03.
  - **Unresolved:** otherwise. **Not read:** either group under 10 measures.
  - Described: Spearman ρ(D512, exposure) over placed readable measures; the same at 20 and 64 units and for own parts;
    the exposed measures listed with their D.
- **Expectation** (low confidence): edge contributes; the posterior fossa and the frontal and occipital poles are
  exposed, and D_unexposed stays near .04–.05.
- **Run.** Exposure on the PC (aggregate atlas maps only). Then one Run:ai CPU job for D (stage 185's pipeline), with
  the exposure table copied to the cluster. Only aggregates come back.
- **Amendment A1 (11 Dec about 13:18, before any of this stage's code or results).** The edge is the 96³ box's
  boundary, not the field's.
  - `warm.py`'s moves (`grid_sample`, zeros outside) lose only content that leaves the box. `centre_box` pads x and z
    with 3 voxels of zeros around the field (90 of 96) and crops y (108 → 96).
  - Content moved into the x and z padding stays in view, so distance to the field's edge overstates exposure there.
    In y the field fills the box and the two coincide.
  - **A voxel's distance to the edge** is now its distance to the nearest box face, min over axes of min(i, 95 − i) +
    0.5 voxels. It is exposed when that distance ≤ its reach (unchanged: 3 + r·sin 3°).
  - Described: the field-based version as first written.
  - Everything else is unchanged.
- **Amendment A2 (11 Dec about 13:20, after the exposure table and before any of this stage's D).**
  - **The exposure table:** 231 measures placed, 25 not. Only six have box exposure ≥ .05: the left and right frontal
    poles' volume, area and thickness (.27 and .32). 225 are under .01, including the cerebellum, brainstem and
    fourth ventricle (0).
  - **Training's moves cannot carry the posterior fossa out of the box.** Rule E is not read (an exposed group of 6,
    under 10). This is recorded as its outcome, from the atlas alone.
  - **A second plain mechanism, read the same way: TailCode's interior cells.**
    - `warm.py`'s TailCode reads the GAP over all cells of the feature map, but its tail means only over interior
      cells. Those are the 4³-voxel cells whose mean brain occupancy over the bank's first 300 training subjects
      (FLAIR ≠ 0) reaches .9 (`interior_cells`).
    - Anatomy in boundary cells reaches the contrastive code only through the diluted GAP. The autoencoders have no
      such pooling.
  - **A measure's pooling exposure** is the share of its structure's 2 mm voxels in cells outside the interior. The
    occupancy map is computed in the job exactly as `interior_cells` computes it (an aggregate over subjects).
  - **Rule E2: is the deficit where the tails cannot look?** On readable, placed whole measures at 512 units:
    - groups are the top and bottom thirds of pooling exposure; D per group and D_top − D_bottom with paired
      intervals;
    - **pooling explains it:** the difference ≥ .05 with its interval above 0, and D_bottom ≤ .02 with its upper
      bound ≤ .04;
    - **pooling contributes:** otherwise, a difference ≥ .03 with its interval above 0;
    - **not the pooling:** the difference within ±.01 with its interval within ±.03;
    - **unresolved:** otherwise.
  - Described:
    - Spearman ρ(D512, pooling exposure);
    - the same at 20 and 64 units and for own parts;
    - D on the posterior fossa set (left and right cerebellar cortex and white matter, brainstem, fourth ventricle)
      against the other placed measures;
    - rule E's groups as they stand (box exposure).
- **Expectation for E2** (low confidence): pooling contributes. Cortex sits at the boundary too, so the top third is
  mostly cortical, and the deficit there may be smaller than in the posterior fossa.
- **Built, and submitted 11 Dec 13:32 as `burden-s186`** (Run:ai CPU), under "ok let's do both". Files in
  `causal/stage186/`:
  - `edge_map.py` (f5ef2a464111, PC): writes `exposure.json` (35b8031fe796) and `labels_2mm.npz` (7699896b3de7), both
    from SPM's atlas only.
  - `edge.py` (ceebdb3a5878): `interior_voxels` (warm.py's `interior_cells` as a voxel map), `pooling_exposure`,
    `groups_of`, `per_key` (D per measure, rules E and E2, the posterior fossa against the rest, Spearman), and the
    rules with the replica gate.
  - Pinned: stage 185's modules.
  - `test_edge.py` (42d02f615c2e): 4 tests pass.
  - A smoke run on stand-ins (`scratchpad/smoke186.py`, with the real exposure table) ran score and rules end to end.
  - It exposed an empty-group crash on own parts with no readable measure, now guarded.
  - `job_s186.sh` (606141c56d6a); `submit_s186.sh` (e3a4250d6fed), whose checks passed; `wait_s186.sh` (971a63aefe8d).
  - The posterior fossa set, by name: ST17SV, ST76SV (cerebellar cortex), ST18SV, ST77SV (cerebellar white matter),
    ST1SV (brainstem), ST9SV (fourth ventricle).
- **Read 11 Dec 13:42.** The replica holds (gap .0000). Interior cells: 2,253 of 13,824.
  - **Rule E: not read.** None of the six box-exposed measures (the frontal poles) is readable, so the exposed group is
    empty (A2 had recorded this outcome from the atlas).
  - **Rule E2: pooling is not it.** At 512 units, whole measures: top third of pooling exposure D +.066, bottom +.058,
    difference +.008 [−.002, +.017]. Spearman(D512, pooling exposure) +.12 (p .12).
    - Own parts (described; 22 placed, thirds of about 7): the difference is +.050 [+.027, +.071] at 512 and +.032 at
      64. That is a hint on a small set, not ruled.
  - **The posterior fossa is a blind spot at every width, unlike the rest** (described; whole measures):

    | | 20 units | 64 units | 512 units |
    |---|---|---|---|
    | posterior fossa (6 measures) | +.092 [+.063, +.121] | +.101 | +.142 [+.121, +.165] |
    | the other 167 placed measures | +.008 [+.002, +.015] | +.025 | +.061 [+.053, +.070] |
    | own parts: posterior fossa | +.131 | +.114 | +.148 |
    | own parts: the rest | −.018 [−.029, −.006] | +.013 | +.061 |

    - Per measure at 20 units, cerebellar cortex L/R is +.22/+.21; brainstem, fourth ventricle and cerebellar white
      matter are +.01 to +.05. At 512, cerebellar cortex is +.20/+.18, brainstem +.17, fourth ventricle +.12.
    - Pooling exposure does not single it out: cerebellar cortex .57 (all placed measures: median .52, quartiles
      .06–.69); cerebellar white matter .08; brainstem .19; fourth ventricle .01.
  - **Reading.** Two separate things.
    - (1) **A contrastive blind spot for the cerebellar cortex** (and, when wide, the brainstem), present from 20
      units. Neither the box edge nor TailCode's pooling explains it.
    - (2) **The width effect on everything else** (+.008 at 20 units to +.061 at 512), which is general: not at the
      edge, not where the tails cannot look. Stage 187 tests the moves and training length on it.
  - **Plain explanations for (1), named after the result, untested.** The cerebellum may be unreliable *between the
    two scans* for each subject, making it effectively view-specific, which the objective discards by design.
    - ADNI's FLAIR is often 2D with limited inferior coverage and flow artifacts in the posterior fossa.
    - Skull-stripping (SynthStrip on BET) cuts the brainstem and cerebellum at different levels in different scans.
    - Stage 185's image readout read cerebellar cortex from both views (T1 .36, FLAIR .41), which argues against a
      gross coverage gap but not against per-subject inconsistency.
