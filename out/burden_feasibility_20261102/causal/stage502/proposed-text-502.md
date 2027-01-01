# Proposed text, stage 502 (nothing in the draft was changed)

**Where:** short draft, Section 5.1, after *Divide*, or as a paragraph of its own in Section 5.2.

**What is lost is in the pairs.** A contrastive network leaves weak shared content out. Is it missing from the pairs? No. Regularised canonical correlation analysis is a closed-form rule for finding what two views share. We keep every pattern whose correlation in held-out pairs is higher than with shuffled partners. No label is used, and the penalty is chosen on held-out pairs. On vectors, this rule keeps all seven weak factors in ten of ten draws (InfoNCE: three of seven). On the drawn landscapes, it keeps the disc and the stripes at 5% contrast in ten and nine of ten draws (InfoNCE: four and six). On the simulated scans, it keeps the spot (R² of 0.69 from T1 and 0.76 from FLAIR; InfoNCE: 0.00 from T1 and 0.04 to 0.24 from FLAIR). At 2% contrast, both fail. So the objective leaves this content out, not the data.

**On brain scans the rule needs a first step.** Applied to voxels, it reads the 253 measures less well than the contrastive network at the same agreement between T1 and FLAIR (R² of 0.25 against 0.27). Applied to the responses of twelve random 3×3×3 filters (sign dropped, averaged nearby), it reads them better (0.31). Three sets of filters with random sizes give 0.31, 0.31 and 0.29.

**The price.** Agreement has to be paid for. If weak patterns are turned down until T1 and FLAIR agree as well as in the contrastive network, the reading falls from 0.33 to 0.31 on brain scans. The same setting (weak patterns turned down, and only those kept that hold 99% of the strength) loses five of the seven weak factors on vectors and the stripes on the landscapes, but keeps the disc and the spot. On the landscapes, the rule without this setting also admits what only one picture shows, its own contrast and brightness (R² of 0.66 to 0.92; InfoNCE: 0.01 to 0.51).

**To cite:** Lopez-Paz et al. (2014), randomised nonlinear component analysis, for CCA on random features.

**Checked against:** `back/answer.txt`. Reading at agreement .605: voxels .245, usual .266, our filters .310, random sizes .310, .313, .290; not turned down .325.
