# Stage 418: side by side, kinds of measure, the scanner and a cure for it (described only)

Written 29 Dec 2026, ~01:30 GMT, before any of these numbers was made. Processor only, nothing trained. No verdict of an earlier rule is changed by anything here; no attempt is counted.
The reader, the 982 people (scored: the 272 new), the 253 measures and both adjustments are those of RULES_LOCAL.md. Ranges: 1,000 draws of the scored people (and of the three copies).

1. **Side by side**: small matches + 512 local detail; contrastive + 512; the 16 region codes (stage 330, three copies) + 512; the public network S + 512; everything (regions + S + contrastive + small matches + local 512). Whole, own variation, own faint third, lesion load, both biases.
2. **By kind of measure**: whole, own and bias for every set above, and local 512, contrastive, small matches, autoencoder alone.
3. **Is it the scanner?** Scanner, field strength, site, protocol, brain mask, age and sex (stage 384's columns) taken out of the codes (learned on the fitted folds) and of the measures. Readings: from the measures cleaned as stage 384 does (learned on the fitted folds). Bias: the drawn studies need one cleaned measure, so its cleaning is learned on all people (the same for every code).
   Read as: the gain of local detail over contrastive "stands" if at least half of it is left and its range is above 0; otherwise "may be the scanner".
4. **The cure**: each protocol's average, worked out from the 1,121 training people only, taken out of the numbers (T1 protocol for T1, FLAIR protocol for FLAIR); n people's average counts n/(n+5); a protocol without training people is left as it is. Once more with the site instead (seed 42 only). For local detail, contrastive, small matches, sets with both; and for the 1 mm numbers (RULES_1MM.md) if they are there. Then readings, bias, lesion load, and how well the protocol can still be told in new people, with a straight line and with a curve.
5. **A second yardstick**: the labels reader on every local-detail number (seven maps at every second voxel, each at equal spread, products between people), and the same at 1 mm (nine maps, every fourth voxel).
6. **A count**: measured people outside the 982, and how many of the 253 measures they have. No value of theirs is read.
7. **The paper's count** (stage 395): of its 245 measures, those of which a code removes at least half of the bias: the middle of the runs, the gentler adjustment, both scans, the 272 people. First the two old codes must give 52 (16 regions) and 21 (whole brain); if not, no new count is given.

Checks before anything is read: local detail made again gives the saved products (1e-6); the studies are stage 384's (1e-9); everything finite.
