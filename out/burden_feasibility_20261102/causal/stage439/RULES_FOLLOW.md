# Stage 439, follow-up: can movement and scanner be taken out of a finished code with directions learned from ADNI, not from the volunteers?

The plan is the project's assistant's (04:14 GMT, 30 Dec 2026), after the first results of this stage were seen; what it left open I filled in here, at 04:17 GMT, before any direction was learned from ADNI. No training, no cluster job, no graphics card. This is a
test after the fact on volunteers whose results are known, so a yes needs another movement study.

- **Networks:** 404 D (the two questions), 333, 353; CF and AF described; three copies each.
- **M1:** 500 ADNI training people (the first 500 of the 783 whose scans are here), their T1 with made-up movement: `move442.py` as frozen, every scan moved (still 0), strength 1 for all. One direction = the average change of the T1 code (moved minus own), each unit divided by its spread
  among the readers' 710 people. 2 and 4 directions (described): that one and the main directions of what is left of the changes.
- **S1:** training people here, with the scanner model of their T1's header; models with at least 20 people that have age, sex, head size and diagnosis (nearest visit within a year). Those are taken out of the codes (T1 and FLAIR side by side) by a linear fit; then the average code per model,
  less the mean of these averages; its main directions. The question uses 8, or the number of models less one if that is smaller; 1, 2 and 4 described.
- **S2** (described): the 8 main directions of the difference between two made-up looks (`disturb442.py`, strong) of the same scan, the same 500 people, T1 and FLAIR.
- **Controls:** as many random directions, ten draws from the spread of the training codes; the best case: directions from half of the volunteers, read in the other half (five splits).
- The directions are taken out of the ADNI codes and the volunteers' codes; the readers are fitted again on the 710. The penalty is chosen in ten folds of people, and in each fold the directions are learned without the fold's people. F as in RULES.md, all volunteers, 2,000 draws.
- **Question 1 (97.5%):** with M1, one direction, F of 404 D for movement is at most .67 of what it was, the interval of the difference excludes 0, three of three copies are lower, and the ADNI reading is at most .02 lower. **Question 2:** the same between scanners with S1.
- **Described:** 353 and 333 the same way; contrastive against the autoencoder afterwards; F with the shift in units of the measures' own spread; the cosine between the made-up and the volunteers' real average movement change; measures wrongly called different (73 against 74, 200 draws) after M1;
  is anything true lost: the difference between ADNI test people with dementia and those without memory problems (diagnosis within a year of the scan) in each of the 253 readings, after against before: the slope through 0, for M1, S1 and the volunteers' own directions.
- A second program must give the same F and readings for the two questions.
- The assistant's guess (04:14 GMT): 1 fails narrowly (about .75), 2 fails (about .8), no edge for contrastive.
- Added 04:17 GMT, before any computing: model names with and without "Magnetom" are one model (as in stage 442's groups), which gives 11 models with at least 20 people among the 783.
