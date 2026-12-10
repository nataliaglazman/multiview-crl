# Stage 168: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 12389–12518 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 168: what limits stage 166's parcel blocks: training time, where the content sits, the bar, or how much each parcel's two views share? (no training; rules written 9 Dec about 11:35, before any of its code and before any new number; the user asked "Can you fully evaluate the results of stage 166 and draw any further conclusions on the training and readout")

- **Data, read only:** stage 166's five runs (`report.json`, logs), exports (trained, floor, moved) and `score.json`;
  stage 151's parcels, step A and targets; the main bank. Outputs in `causal/stage168/`.
- **Already seen before these rules** (stage 166's `rules` output, read 10:15): every entry's block and component
  reads, unmoved and moved; purity; TwoNN width; whole-code completeness. Anything built only from those is marked
  post hoc below. E1 to E5 use numbers not yet computed.
- **E1, was training still improving the reads?**
  - Loss: per parcel, the least-squares slope of the logged 50-step loss over steps 15,000–20,000, per 1,000
    steps, median over seeds. Every parcel ≤ −.05: **the loss was still falling everywhere**; otherwise the
    parcels that level off are listed.
  - Reads: per entry, the training record's ridge R² of the full factor from the parcel's block (lower view), step
    20,000 minus 10,000, median over seeds, then over the 57 entries. ≥ +.03: **the reads were still rising**;
    ≤ +.01: **the reads were flat while the loss fell**; otherwise unresolved. The same for the whole code.
  - Expectation: the loss is still falling in every parcel; the reads rise slowly (unresolved), with lr flat.
- **E2, where does each entry's content sit?** Stage 145's C1 readout (kernel R² of the factor's unique part,
  lower view, median over seeds) from (i) the parcel's block, (ii) the block with the blocks of the parcels it
  touches (6-connected after a 1-voxel dilation), (iii) the whole 128-unit code; each as a share of u.
  - An entry is **elsewhere in the code** if (iii) ≥ .70 of u while (i) < .70; **not in the code** if (iii) < .70.
    Counts are reported.
  - Expectation: most failing entries are elsewhere, with lr's gap the largest; g09's burden comes back in (ii),
    through g10.
- **E3, the bar at matched width:** each parcel's top 8 principal components (stage 165's `components()`, fitted
  on unmoved training subjects), read the same way. The blocks' reads as a share of them, and the entries each run
  holds against this bar (≥ .70 of it in both views).
  - Expectation: the 8 components read less than the 64 (a median of about .85 of u). Against them the blocks hold
    more entries, but still fewer than 52 of 57 in most runs.
- **E4, how much do each parcel's two views share?** Per parcel, CCA between its T1 and its FLAIR voxels (top 64
  principal components per view, fitted on the 2,000 training subjects), with the canonical correlations measured
  on the 1,000 test subjects. k = the number ≥ .50.
  - Spearman ρ across the 16 parcels between k and (a) the blocks' TwoNN width (median over runs and views), and
    (b) the final loss (median over seeds).
  - |ρ| ≥ .50 in the expected direction (k with width +, with loss −): **the shared signal predicts the block**;
    |ρ| < .20: **it does not**; otherwise unresolved.
  - Expectation: g09 has the smallest k, and ρ with width is ≥ .50.
- **E5, are the global factors spread over blocks?** The unique part of lr and of brain, read from the blocks of
  every parcel where that factor is an entry, concatenated, against the median single block (lower view, median
  over seeds). Described. Expectation for lr: about .8 together against about .35 alone.
- **Post hoc (from numbers already seen), described only:**
  - Spearman ρ across the 57 entries between the blocks' share of u and how much of the components' read survives
    the held-out shift (moved ÷ unmoved);
  - temporal in g00, g03 and g12 against g06, g11, g14 and g15;
  - T166's drops relative to each side's unmoved level, on the entries both sides read at ≥ .30;
  - linear (ridge) against kernel reads from the blocks.
- **E6, added 9 Dec 11:39, after E1's numbers and before computing E6:** E1 found lr and brain flat in every block
  (record reads +.007 and +.005 from 10k to 20k) while the whole code reads them at .93 and .96. Hypothesis: code
  batches built on the whole code hold the global factors nearly constant within a batch, so no single block gains by
  encoding them. Check: on each run's test exports, each factor's spread (SD within the 31 nearest neighbours ÷ SD in
  the population, both views' codes, `nearest_neighbours` as training uses it) under whole-code neighbourhoods
  against each block's own neighbourhoods (median over blocks), median over seeds. Supports the hypothesis if lr's
  and brain's whole-code spread is ≤ .5 of their block-neighbourhood spread, while the factors that kept rising
  (sulcal, ventricle, burden) are held less tightly (ratio ≥ .7). Expectation: supports.
- **E7, added 9 Dec 11:56, after E1–E6's numbers and before computing E7:** E4 found 44–46 test canonical
  correlations ≥ .50 between a parcel's two views (g09: 34), against block widths of about 3.5; the main bank renders
  clean content (`reference/flags.txt`: `--synthetic-clean-content`), so no unlabeled anatomy is shared. Check: the
  share of each block's variance that the seven factors explain (cross-fitted kernel ridge from the seven full factors
  to the block's standardized units, test subjects), median over blocks and views, trained against the floors.
  Expectation: trained blocks ≥ .90 (they hold factor content only, just few directions of it); floors lower.
- **Read 9 Dec 12:03 (`causal/stage168/summary.txt`, `light.json`, `heavy.json`, `neighbourhoods.json`,
  `explained.json`). Training was far from finished; nothing is missing from the code; S166 fails on where the content
  sits, not on whether it was learned.**
  - **E1: the loss was still falling everywhere, and the reads were still rising** (median +.032, just over +.03).
    - The mean loss fell faster late than early: 7.05, 6.33, 5.52, 4.72, 3.78 at 2k, 5k, 10k, 15k, 20k. Slopes over
      15k–20k ran −.11 to −.22 per 1,000 steps; g09 was slowest at −.07.
    - Record reads (ridge, full factor), 10k to 20k: sulcal +.30, ventricle +.26, burden +.19, temporal +.06 were
      still climbing; lr +.007 and brain +.005 were flat. g09's cross-view r rose steadily, .06 to .36.
    - Expectation: the loss part right; the reads were expected to be unresolved and came out rising, by a hair.
  - **E2: 0 of 57 entries are missing from the code.** The block holds 19 (median over seeds); the other 38 are
    elsewhere in the code. With its touching parcels' blocks, every factor reaches ≥ 1.07 of u (lr 1.07, temporal
    1.18, burden 1.19, ventricle 1.20, sulcal 1.38, thickness 1.62, brain 1.73).
    - g09–burden: block .04 of u, with neighbours .92 (through g10). g09–ventricle: .58, with neighbours 1.20.
    - Expectation: right on "elsewhere" and on g09's burden; wrong that lr's gap is the largest (brain's and
      thickness's are larger in shares of u).
  - **E3: the 64-component bar is generous.** Each parcel's top 8 components read a median .79 of u. Against them
    the blocks hold 28, 29, 28, 32 and 31 entries (against the 64: 21, 16, 21, 16, 16), and read a median .75 of
    them. Expectation right: more entries, still far from 52.
  - **E4: unresolved** (ρ of k with width −.26, with loss −.27). The two views share far more than a block holds:
    44–46 test canonical correlations ≥ .50 per parcel (the leading ones .96–.98), except g09 with 34. Expectation
    right on g09; wrong that k predicts width (the other 15 parcels barely differ).
  - **E5: the global factors are spread over blocks.** lr: .97 from its 15 parcels' blocks together, .36 from the
    median single block, .96 from the whole code. Brain: .79, .28, .80.
  - **E6: partly.** Whole-code neighbourhoods hold lr nearly constant: its spread is .39 against .86 in a block's own
    neighbourhoods (ratio .45 ≤ .5). Brain's ratio is .65: blocks already sort subjects by brain. Sulcal (1.03),
    ventricle (.78) and burden (.88) are not held tightly. So for lr: a batch built on the whole code barely varies in
    lr, and no block gains by encoding it.
  - **E7: the trained blocks are factor content only (97% of their variance, median; floors 5%), except g09 (41%).**
    Training narrows a block from 7.7 to about 3.5 dimensions (TwoNN, floors against trained), all of them factor
    directions.
  - **Post hoc:**
    - temporal splits on the shift: g00, g03 and g12 (block share .00–.03) are entries whose component read does
      not survive a 2-voxel shift (−.02 to .14); g06, g11, g14 and g15 (.90–1.03) keep .33–.38 of it. Those three are
      position-only signals (the compensating expansion), which no shift-tolerant code should be expected to read.
      Across all 57 entries ρ is −.24, with lr −.55, so this is temporal's pattern only;
    - T166's tolerance is not just the blocks holding less: on the 32 entries both sides read at ≥ .30, the blocks
      lose .38 of their unmoved read under the shift, the components .61;
    - the blocks' reads are mostly linear (ridge .25 against kernel .31, medians).
  - **Also measured (lesion geometry):** the fixed lesion centre (27, 22, 37) lies in g10, 2.2 voxels from g09. A
    median 18% of each subject's lesion (IQR 16–34%) lies in g09, at least 10% in 98% of subjects, so g09–burden is
    real content that g09's block misses.
  - **What changes in earlier readings:**
    - Stage 166's plain reading ("keeps a few strong shared signals per parcel, about 3–4 dimensions") describes a
      run stopped mid-training. Sulcal, ventricle and burden were still being added at 20k, and the narrowness has two
      causes beyond training time: whole-code batches (lr) and g09's weak shared signal.
    - My hypothesis to the user that jitter taught the blocks to ignore lr was wrong. Training jitters each parcel
      with its mask, so lr's displacement relative to the parcel stays visible; lr's component read survives the
      held-out shift (.71 of .91); and lr entries with more shift-robust signal are held less (ρ −.55). E6's batch
      account replaces it.
    - My claim that g09's lesion content is a rare spill-over was wrong: a fifth of the lesion is in g09 in nearly
      every subject.
    - My claim that g09 stalled: it learned slowly, not stalled (cross-view r .06 → .36, still rising).
  - **E8, added 9 Dec 12:07, after the read above and before computing E8 (the user asked "What can we do about
    brain and lr"):** a parcel's top 8 components read lr at .72 (.82 of u) and brain's unique part at .45 (.98 of u),
    against the blocks' .34 and .29, so both are strong, low-dimensional signals the blocks do not keep apart.
    Hypothesis: in a lateral parcel brain (dilation everywhere) and lr (dilation on one side, shrinkage on the other)
    move the same edge, and a block keeps that edge's position, a mixture of brain ± lr. Check: per block, kernel R²
    (crop_gate's readout, lower view, median over seeds) of the standardized full factors brain + lr and brain − lr,
    against brain and lr alone. Supports the mixture if, in the median lr-entry block, the better combination reads
    ≥ .15 above both brain and lr alone, and the sign of the better combination splits the lateral parcels into two
    groups (sides). Expectation: supports.
  - **E8 read 12:17 (`causal/stage168/mixture.json`): does not support, by the letter.** In the median lr-entry
    block, the better of brain + lr and brain − lr reads +.00 above both factors alone (needed +.15). Each block reads
    the full brain factor well (.74–.90) and lr partly (.30–.48). The side split holds cleanly: brain + lr reads
    better in g01, g02, g05, g06, g07, g08, g11 and g15; brain − lr in g00, g03, g04, g10, g12, g13 and g14 (worse
    combination .29–.49, better .78–.89). So the lr a block keeps moves with its own side's edge, but blocks do not
    store a single edge position in place of brain. Brain's shortfall is in its unique part: blocks hold brain at
    about .8–.85, short of the precision its unique part needs, and E1 found that precision flat from 2k to 20k.
  - **For stage 167:** arm A should add the still-rising factors (sulcal, ventricle, burden, g09) but not lr or
    brain, which were flat, so L167 most likely stays "no" (lr alone is 15 entries). Arm B targets lr directly (E6);
    brain's unique part may stay short in both arms.

