# Stage 418, attempt F: three levels of detail on simulated brains. Written before any of it was run.

Asked for by the project's coordinator (relays of 28 Dec 2026, 21:31 to 22:05 GMT). Processor only, on the lab PC. Known when this was written: attempts A, C, D1, D2, E1 on the ADNI scans with drawn spots; stage 414's readings of these three sets with its own recipe (spot, T1/FLAIR: .60/.57, .02/.61, .55/.55) and with labels on the whole scan (.49/.67, .56/.69, .42/.66).

**People and scans.** Stage 414's three sets (/data/natalia/stage414), made from other people of stage 302's generator, the faint spot at three places. Each: 1,121 training people without labels, 1,000 new people. So the wish "once with 1,121 training people" is what every set has. T1 and FLAIR, 64 voxels a side.

**Codes of 512 numbers a scan type, learned on the 1,121 training people, nothing tuned again:** stage 418's own functions as frozen (levels418.arms). 0: the loudest patterns of the scans as they are; A: of the equal-spread scans; C: equal spread, numbers that predict the other scan; **D1: the three levels, loudest; D2: the three levels, numbers that predict the other scan.** Described: 64 and 128 numbers; the fine level alone; attempt E1's straight-line layer trained with the contrastive loss, start 1.

**Reader:** stage 414's (over398.one: five folds of the 1,000 new people), each number of a code scaled alike first, as the reader of the drawn spots does. Described: the same without that scaling. Target: each factor's own part, as in stage 414.

**1. Main question, for D1 and for D2 apart.** The factor is the FAINT SPOT, which contrastive and autoencoder networks lose in this generator. The coordinator's words say "lesion load"; the generator also has a factor of that name (burden), which networks keep more often; it is read with the same words beside the spot. **HOLDS in a set: R2 .40 or more from T1 and from FLAIR. WORKS: in 3 of 3 sets; IN PART: 2; NO: fewer.**
**2. What it costs.** The other seven factors against code 0: a factor FALLS if its R2, mean over the two scan types and three sets, is lower by more than .05.

**Described: the bias.** The paper's estimator (stage 303's cost303.py: studies, folds, estimate, unchanged) on the 1,000 new people of each set, 25 simulated studies: every factor drives treatment and outcome (on), or every factor but the spot (off). The code is adjusted for instead of the true factors. Bias on minus bias off is what the spot costs. Beside it: nothing adjusted, every true factor, every true factor but the spot.

**Checks.** All numbers finite; the same reader on stage 414's own 278 loudest patterns gives stage 414's readings within .0001 (set 1); amounts shuffled among people are read below .05 by D1 and D2.

**What cannot be concluded.** Simulated brains; one kind of spot, one strength. The recipe was picked on drawn round spots in ADNI, not here.
