# Stage 169: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12519–12583 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 169: does each parcel keep its content as a block when its averaged summary (TailCode) is replaced by a dense readout that averages nothing away? (training; rules written 9 Dec 22:43, before any of its code, before any stage 167 result, and before any run; the user asked "Have we tried to run the model without the summaries, and just a network that goes to 8 units?", then "Both")

- **Why.**
  - Stage 166's blocks (and stage 167's, if they fall short) read each parcel through TailCode: a per-cell z-score,
    then averages over the parcel's cells (GAP and tail means), a gauge and a head. Averages keep how strongly a
    channel fires, not where in the parcel. Position within a parcel, including which side, reaches the block only
    through channel identity.
  - The lr factor is a left–right asymmetry, a matter of position. Stage 166's blocks read it at .23–.56 against u
    .84–.93 in its 12 strong parcels (`stage166/rules.txt`), and the 16:16 reading makes holding lr in every block
    the test of stage 167's arm B.
  - What exists: GAP without tails (`--pool gapnorm`, stages 49 and 50) kept the factors at 24 units and lost linear
    readability at 10. No contrastive run has used a readout without averaging; `--conv-readout dense`
    (`models/dense_readout.py`) was used only in a supervised check, where lesion x/y/z read at R² 0 through GAP and
    .92/.89/.69 through the flattened readout.
- **Reference arm, fixed now:** the stage 167 arm with more held entries at 40,000 steps (median over the five
  seeds); A if tied. Stage 169 takes that arm's batches (whole-code neighbourhoods for A, `--parcel-batches` for B)
  and is paired with it by seed.
- **The arm** (the synthetic main bank; stage 151's `geometric` parcels, sha256 51c60fb3…; seeds 166–170; 40,000
  steps; records every 2,000; `model_20000.pt` kept): the reference arm with one change. Each parcel's TailCode is
  replaced by a dense readout of its own:
  - the backbone's map of the parcel's box (8–12 cells per axis on GEO16), with cells the parcel does not reach
    zeroed (the cells TailCode pools over);
  - one stride-2 conv (64 → 64, 4³ kernel, group norm, ReLU), adaptive average to 4³ (the map is 4–6 cells per axis
    after the stride; a 4³ grid keeps every position's own inputs), flattened to 4,096 features;
  - a per-view BatchNorm gauge (no affine), as TailCode's; then the head, shared by the two views:
    Linear(4,096 → 100) → LeakyReLU → Linear(100 → 12); the block is the first 8 outputs, as now.
  - Everything else is the reference arm's: backbone, cut, augmentation, loss (InfoNCE, τ .1, batch-standardized
    cosine, cross-view negatives, mean over parcels), optimizer, batches.
- **Checks before any submission:** without the new flag the stage's trainer reproduces stage 167's exactly (GEO16,
  seed 166, 100 steps, deterministic on the PC, with and without `--parcel-batches`); a 200-step smoke of the dense
  arm with speed and peak memory. Until both pass, nothing is submitted.
- **Exports, entries and held:** stage 167's, unchanged (trained, at20000, untrained, shifttag2; 57 entries; held =
  ≥ .70 of u in both views; a run passes at ≥ 52 of 57 held, including every burden and ventricle entry). The floor
  is this arm's own untrained network (a different head, so a different floor).
- **Rule R169 (does the dense readout give each parcel's content as a block?):** 4 or 5 of 5 runs pass: **it
  does**; 2 or fewer: **it does not**; 3: unresolved; marked as no evidence of training if the floors hold ≥ 50%.
- **Rule D169 (does it add to the reference arm?):** held entries, dense minus reference, paired by seed: dense above
  in ≥ 4 seeds and median ≥ +5: **the dense readout adds**; below in ≥ 4 seeds and median ≤ −5: **it costs**;
  |median| ≤ 2: **no difference**; otherwise unresolved.
- **Rule LR169 (the mechanism named above):** lr entries held (of 15), dense minus reference, paired by seed: above in
  ≥ 4 seeds and median ≥ +3: **the dense readout recovers lr**; |median| ≤ 1: **it does not**; otherwise unresolved.
- **Described:** held per factor and seed; at 20,000 steps; the shift drop (stage 165's tag-2 export; a readout that
  keeps position may also keep the 2-voxel jitter it should ignore); TwoNN width per block; the joint read of lr and
  brain from all 16 blocks; per-parcel loss and cross-view r, g09's above all.
- **Expectation** (confidence low): D adds or is unresolved; LR recovers lr in some parcels (median +2 to +4); R does
  not by the letter, with brain's own part the factor most often short. The shift drop is larger than the
  reference's.
- **Cost:** 5 Run:ai A100 jobs (`burden-s169-sSEED`); the head is larger (about 0.67 M parameters per parcel, 10.8 M
  in all, against TailCode's 45 k), so speed comes from the smoke. Copy-back, exports and scoring on the PC.
  **Nothing is submitted before stage 167 is read and the user chooses.**
- **Built, 9 Dec 23:09 (`causal/stage169/`, `parcel_warm.py` 1c4cf0e35da4); not submitted.**
  - `parcel_warm.py` is stage 167's (4dfb564afef3) plus `--readout dense` (`DenseCode`); `--readout tail`, the
    default, is stage 167's. Tests: 6 of its own (`test_dense.py`: TailCode's interface and width, only visible cells
    read, a pattern moved within the parcel changes the features where the average does not, every GEO16 map size
    fits the 4³ grid), and stage 166's and 167's 21 trainer tests pass against the copy.
  - **Parity passes** (`smoke/parity.txt`, written by `smoke.sh`): without the flag the copy reproduces stage 167's
    `parcel_warm.py` exactly, losses and records at steps 0, 50 and 100, with whole-code batches and with
    `--parcel-batches` (GEO16, seed 166, deterministic on the 3090).
  - **Smoke** (seed 166, 200 steps, arm A's batches): 0.69 s/step, peak 14.2 GB (stage 167's A smoke 0.74 s/step,
    14.0 GB); 673,248 parameters per parcel readout. The four exports are written (128 units, 1,000 test subjects).
    Mean loss at step 200: 7.77 against stage 167's A smoke 13.25. Described only: a readout that keeps position may
    match the two views by spatial detail as well as by content, which the shift drop will show.
- **Amended 10 Dec 05:51, before any run (stage 172's block):** not run as written; stage 172's D80 is this readout on
  arm B's batches at 80,000 steps, read against B80.

