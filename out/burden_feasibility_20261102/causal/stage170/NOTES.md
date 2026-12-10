# Stage 170: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12584–12656 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 170: does each parcel keep its content as a block when it learns its own width, a gate per unit, instead of 8 units for every parcel? (training; rules written 9 Dec 22:43, before any of its code, before any stage 167 result, and before any run; the user asked "Also have we tried to have a gumbel masked units for each parcel instead of just having 8 for all parcels", then "Both")

- **Why.**
  - Every parcel gets 8 units, but parcels carry different amounts: 2 to 5 entries each (g02 2; g00, g03, g06 and
    g11 5). Stage 166's trained blocks narrowed to about 3.5 dimensions of their 8, all of them factor directions
    (stage 168's E7: 97% of block variance is factor content). So the question is not spare units carrying
    nuisance, but whether a width fitted to each parcel, with a cost on every unit, makes the units a parcel keeps
    carry its own entries rather than the factors every parcel shows (brain, lr).
  - What exists: stage 160 learned per-crop gates (binary concrete, cost .01 per kept unit) on crop features, not
    images, and every gate stayed on in every seed. The likely cause: the cost was too small against what InfoNCE
    gains from any unit. `--mask-mode learned_size` in the encoder trainer has never been used in this line, and it
    cannot run with the recipe's batch-standardized code (`encoder_args.py` refuses it: standardizing divides a
    gate back out).
- **Reference arm, fixed now:** as stage 169's (the stage 167 arm with more held entries at 40,000, A if tied); stage
  170 takes its batches and is paired with it by seed.
- **The arm** (bank, parcels, seeds, steps, records and the step-20,000 checkpoint as stage 169's): the reference arm
  with one change. Each parcel gates its head's 12 outputs:
  - a logit per parcel and unit, shared by the two views (a parcel's content is anatomy); at start +2 for the first
    8 units and −2 for the other 4 (expected width 7.5, the reference's 8);
  - each step, one binary-concrete draw per parcel and unit, shared by the batch's rows; its temperature falls
    geometrically from 1 to .05 over the 40,000 steps (stage 160's range);
  - the gate multiplies the block **after** the per-view batch standardization and before the cosine, so it cannot
    be divided back out, and a gate at 0 removes the unit from the cosine;
  - cost: λ × the mean over parcels of the expected width (sum of sigmoid(logit)), added to the loss;
  - the logits train at lr 1e-3 (the network's 1e-4 would move a logit at most about 4 in 40,000 steps), with no
    weight decay (decay would pull every gate to undecided).
  - After training a unit is in the parcel's block when sigmoid(logit) > .5; a block's width is its count of such
    units (0–12). Exports write each parcel's on-units as its block (`blocks` in the meta); a block of width 0 reads
    R² 0 for every factor.
- **λ, fixed before submission by a label-free calibration** (described in the stage's file when it is run): on the
  reference arm's seed-166 model at 40,000 steps, for each parcel and each of its 8 block units, the increase in that
  parcel's InfoNCE when the unit's standardized column is zeroed, averaged over 20 training batches drawn as the arm
  draws them, with its augmentation (fixed generator). λ is the median of the 128 increases: at the trained state,
  about half the units would not pay for themselves. No label is read.
- **Checks before any submission:** without the new flag the trainer reproduces stage 167's (as stage 169's parity);
  a test that the logits receive a gradient through the standardized loss; a 200-step smoke with speed, memory and
  the gates' trace.
- **Exports, entries, held and the floor:** as stage 169's.
- **Rule G170 (do learned widths give each parcel's content as a block?):** 4 or 5 of 5 runs pass: **they do**; 2 or
  fewer: **they do not**; 3: unresolved; marked as no evidence of training if the floors hold ≥ 50%.
- **Rule D170 (do they add to the reference arm?):** D169's thresholds, gated minus reference.
- **Rule K170 (do the widths follow the content?):** per parcel, the learned width (median over seeds and the two
  readings of the logits, which are shared, so one number) against the number of factors with step A's u ≥ .30 in
  both views in that parcel (its entries, 2–5); Spearman over the 16 parcels ≥ .50: **the widths follow the
  content**; ≤ .20: **they do not**; otherwise unresolved. **Marked "gates did not settle"** (stage 160's failure) if
  in ≥ 4 seeds every parcel keeps ≥ 11 of 12 units, or every parcel keeps ≤ 1; G170 and D170 are still reported.
- **Described:** widths per parcel and seed; gate certainty (share of logits with sigmoid outside .1–.9); TwoNN
  width of each block against its learned width; held per factor; at 20,000 steps; the shift drop; the joint read of
  lr and brain; the gates' trace over training.
- **Expectation** (confidence low): the gates settle (not stage 160's failure, because λ is calibrated); widths 2–6,
  the 2-entry parcel (g02) among the narrowest; K follows the content; D is unresolved; G does not by the letter, with lr dropped first in the
  parcels where its u is lowest (g02, g12, g15).
- **Cost:** 5 Run:ai A100 jobs (`burden-s170-sSEED`), about the reference arm's time (the gates add 192 numbers).
  **Nothing is submitted before stage 167 is read and the user chooses.**
- **Built, 9 Dec 23:09 (`causal/stage170/`, `parcel_warm.py` fd6cd022aa1c); not submitted.**
  - `parcel_warm.py` is stage 167's (4dfb564afef3) plus `--gates --gate-cost L [--gate-lr]` (`Gates`, `gated_loss`,
    `temperature`, `gated_layout`); without `--gates` it is stage 167's. `calibrate_cost.py` computes λ as the rules
    say; it runs once the reference arm's seed-166 model is back.
  - Tests: 10 of its own (`test_gates.py`): with every gate at 1 the gated loss equals the recipe's
    `contrastive_loss` on all 12 outputs, and with the first 8 at 1 it equals stage 167's 8-unit loss, exactly; the
    logits get a gradient; a gate applied before standardizing is divided back out (why it comes after); the start
    (widths 8, expected 7.52), the temperature schedule, variable-width layouts and a width-0 block reading 0. Stage
    166's and 167's 21 trainer tests pass against the copy.
  - **Parity passes** (stage 169's `smoke/parity.txt`): without the flag, identical to stage 167 with both batch
    kinds.
  - **Smoke** (seed 166, 200 steps, arm A's batches, cost .05, a smoke value only): 0.74 s/step, peak 14.0 GB; mean
    loss 13.66 at step 200 (stage 167's A smoke 13.25), expected width 7.58; the hard widths stay 8 in every parcel
    (200 steps move a logit at most about .2). The four exports are written.
  - **Still to build before any submission:** stage 167's scorer reads a block by its columns; a width-0 block needs
    a guard (R² 0) in stage 170's scorer.
- **Amended 10 Dec 05:51, before any run (stage 172's block):** if run, the reference arm is stage 172's B80, in
  place of the stage 167 arm with more held entries at 40,000.

