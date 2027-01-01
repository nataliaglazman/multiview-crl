# Stage 466: a third, smaller parcel size, and measures that weigh the sizes themselves (1 mm)

**DONE. One job, 30 Dec 2026, 08:55 to 09:46 GMT; read 09:47 GMT.** Rules frozen before any reading (`RULES.md`, sha256 dfdc6f25692877c4). All gates pass; the second program agrees to 2.3e-13. Numbers: `back/early.txt`, `back/rule.txt`, `back/result.json`.

| rule | word | numbers (95% intervals over people; line .010) |
|---|---|---|
| 1. whole brain + 16 + 64 parcels less three copies of whole brain + 16 | **CAN'T TELL** | +.006 [.002, .011]; copies +.008, +.005, +.005 |
| 2. shares of the sizes per kind of measure, less plain | **NO GAIN WORTH HAVING** | +.003 [.001, .004] |
| 3. bias left, copies less three sizes | **NO CLEAR DIFFERENCE** | gentler +.004 [-.000, .009]; usual -.001 [-.003, .001] |
| 4. whole brain + 16 parcels in 1,354 AMIGO people | **JOINING TWO SIZES HOLDS IN NEW PEOPLE** | less two whole-brain copies +.030 [.026, .034]; less two parcel copies +.025 [.023, .028] |

Readings, both scans, shares per kind: Best .350, three sizes .367, three copies .361.

Described only:
- The third size gains most on 12 medial temporal measures: +.036 [.026, .047] over three copies; hippocampus +.016; ventricles and lesion load none. Stages 375 and 376 had seen this in the same 272 people, so it is no independent finding.
- Over Best alone +.017 [.013, .021]. T1 alone +.009 over copies, FLAIR alone +.001.
- With three sizes, shares per kind gain +.008 overall but take .013 from the medial temporal measures and .018 from the hippocampus.
- Lead over the autoencoder's join, shares on both sides: +.013 [.006, .021]. There is no 64-parcel autoencoder.
- AMIGO: Best' leaves less bias than both controls by both adjustments (.015 to .029). Hippocampus: +.002 [-.014, .016] over two whole-brain copies. The same comparison in ADNI is smaller against whole-brain copies: +.008 [.003, .013].

Limits: at the end of `RULES.md`. Rule 1 is a mean over all measures, so a gain in one kind can be hidden by what copies gain elsewhere.

Rehearsal: three made-up cases and ten planted faults, all caught. In the case "kinds" rule 1 said NOTHING EXTRA where A THIRD SIZE ADDS had been written down; the expectation was wrong (loud noise, copies gain more elsewhere), see `world466.py`. While rehearsing, two program files of stage 416's rehearsal checkout on the PC were overwritten and put back (08:18 GMT; no results there).
