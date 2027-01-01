# Talk figures, 23 December 2026

Desktop session 43e31927. The user: "make all of those figures. try to make them loo as simple as possible". `figs.py` draws them from `data/`; `calc.py` made the `data/calc_*.json`. Updated 14:10 GMT with stages 303, 328 and 331.
Nothing here is committed. No ADNI number here is per person.

## Where each panel comes from
| Figure | Panels and stages |
|---|---|
| 1 | a: 279 and 295 (lower of T1 and FLAIR; labelled reader from their gates). b: 307. d: 307 (left pair) and 303 (right pair, 10 units, 15 codes that kept sulcal width, 10 that lost it, T1 and FLAIR averaged); the two pairs use different simulated studies, so compare within a pair. c: 116 and 307; "random batches" are 10-unit codes |
| 2 | both scans, 10 units, stages 97 and 123; whole factors and own parts read by stage 307's reader (`calc_read.json`) |
| 3 | a: 306's 100 studies, controls from 307, PCA = 64 components. b: 306's scorer on 50 studies, only the links between the scan's factors and the other variables (`calc_links.json`), because stage 331 can score only those on ADNI. Stage 329: the lead in a holds in all four ways of adjusting. c: 184 |
| 4 | 302 (the region was placed on the spot) |
| 4b | run 2, below |
| 5 | a: 281 and 314, 253 measures in eight equal groups. b: 288. c: 272 |
| 6 | a: 305 (one scan) and 314 (both). b: 314. c: 315 (1 mm; each model with both scans, read its best way) |
| 7 | a: 323, gentler adjustment, 95% intervals. b: 328, the 1 mm pairs of 512 units, each model with both scans read its best way. c: 331, stage 323's codes, 400 studies, intervals from subsets of 80% of people. d: 288 |
| 8 | a, d: 305. b: 323. c: 320 |

## Run 2: 16 regions against the whole brain in simulation, when nothing is lost
**Described only.** No rules were written: the numbers were first seen while drawing figure 4. Stage 300's regional codes (16 x 8 units) against whole-brain codes of the
same 128 units and the same network, five runs each, both scans.

| | whole brain | 16 regions |
|---|---|---|
| whole factors, mean R2 of seven | .970 | .964 |
| own parts, mean R2 of seven | .925 | .904 |
| bias, seven factors, 100 studies | .019 | .033 |
| causal graph score, scan-to-table links, 50 studies (true factors .901) | .879 | .870 |
| the same over all links (true factors .902) | .891 | .914 |
| agreement between runs, top 20 directions (stage 300) | .965 | .960 |

Reading: regions neither help nor hurt much here. Bias is a little higher and own parts a little lower; the graph is about the same. Checks: `calc.py` repeats a saved whole factor, own part and graph score exactly.
