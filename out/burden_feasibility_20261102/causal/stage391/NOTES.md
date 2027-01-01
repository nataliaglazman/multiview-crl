# Stage 391: do the region networks memorise, and is that why contrastive doesn't lead by more? (saved codes, no training)

**STATUS, 28 Dec 2026: DONE, read 09:51 GMT. All gates pass; R1's saved drops repeat within .000005, the second reader agrees.**
Rules: `RULES.md`, frozen before any code. Numbers: `out/rule.txt`.

- **Part 1: yes.** Own-part drop of the 1 mm region networks (F16) .348, .338, .341; the 1 mm whole-brain network (R1) .300, .294, .284; untrained .003; whole-brain autoencoder .004.
  Plain T1-to-FLAIR match, trained on / new: F16 .94 / .63, region autoencoder .63 / .64. This is the reverse of 2 mm, where regions memorised less (stage 305).
- **Part 2, by the rules** (extra cost of teaching the reader on trained-on people, contrastive minus autoencoder, about 218 people taught):

| pair | one scan | both scans |
|---|---|---|
| regions, F16 - Ap | +.006 [-.003, +.014] CANNOT TELL | **+.013 [+.002, +.023] IT HURTS CONTRASTIVE** |
| whole brain, R1 - P1t | +.003 [-.006, +.012] CANNOT TELL | +.004 [-.005, +.014] CANNOT TELL |

- Regions, both scans: the lead is +.019 taught on trained-on people and +.032 taught on new ones. Contrastive's own cost, +.010 [-.006, +.025], is not clear alone.
- The untrained control's cost is about 0 (-.001, -.002): the two groups of people don't differ in a way that matters here.
- Training to step 20,000 instead of the best step: drop .373 against .341, reading the same (.305 / .305 with 710 people).

**Against the expectation:** the drop is larger than guessed (.10 to .25); "hurts" had 10%.

**Limits.** One of four comparisons counts, and Ap is one run, so its luck is not in the interval. Only one way of harm is tested: a reader taught on odd codes. In made-up data (`test391.py`) a personal
part that is just as strong in new people lowers the reading without showing up here. Teaching on 218 new people still reads less than on 710 trained-on ones (.231 against .305), so this is no recipe by itself.
In the trial, two draws of the 710 were used, not ten.
