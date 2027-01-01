# Stage 471, third part: is a made-up brightness change the right stand-in for "scan information"?

Natalia, 30 Dec 2026, 14:28:26 GMT: "are you using the right proxy for scan information also?" Description only, no pass or fail. Saved 2 mm networks, no training, lab PC. Everything listed here is reported.
**Known before writing:** both earlier parts; that the brightness trace is 29% smaller in size with the big match (`big` .0179, `small` .0253) and a third smaller in `one` than in `plain`, though it can be read as well or better; that all 982 people have T1 and FLAIR from the same scanner model; stage 411's likeness of T1's and FLAIR's codes (contrastive .83, autoencoder .71, untrained .55); stage 418's T1 protocol told from the code (autoencoder .57, usual .42).

What theory says a match drops is what ONLY ONE of the two scans shows. A stand-in should be (1) real and (2) shown by one scan only.
| stand-in | real? | one scan only? |
|---|---|---|
| made-up brightness change | no, and never trained on | yes |
| scanner maker, protocol | yes | no: both scans of a visit share the scanner |
| what the other scan can't predict | yes | yes |
| the scan's own real brightness shape, beyond the other scan's and the anatomy | yes | mostly |

Measured for the six networks, three copies, on the 272 new people:
1. **Size check:** is the made-up change as large as real differences? Spread over people of four numbers of a scan's brightness (skewness; 10th, 50th, 90th percentile of the standardised scan) against the spread of what the curve does to them.
2. **What only one scan shows (main):** the 64 strongest directions of a scan's code, each made equally large, predicted by ridge (10 folds inside the 272) from the codes of the 17 other networks side by side, once for the OTHER scan and once for the SAME scan. One-scan share = 1 - R2(other) / R2(same). Also with all 512 numbers scaled alike, and also fitted on the 710 training people.
3. **Scanner maker** (Siemens, GE, Philips) told from each scan's code, five folds inside the 272, balanced accuracy (chance .33); and the maker told from the other scan's code of the same network is the same test on the other scan.
4. **Real brightness shape** of a scan (the four numbers), after taking out by ridge what the 253 measures and the other scan's four numbers say (fitted on the 710): R2 read from that scan's code by the paper's reader.
5. **Real rescans, size in the code:** squared distance between a volunteer's codes on two scanners (20 people, T1 and FLAIR), or still and moving (147, T1), over the mean squared distance between two of the 272.
Differences with intervals (people and copies drawn again): `big` - `small`, `one` - `plain`, `big` - `auto`.

Expected: 2, 3 and 5 put `one` below `plain` and `big` below `small`, moderately; 4 unclear. If so, the first part's sentence "the match does not make the code forget how the scan was taken" was too broad: it holds for whether this one change can be found, not for how much of the code is about the scan.
