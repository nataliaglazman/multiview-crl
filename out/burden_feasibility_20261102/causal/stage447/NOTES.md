# Stage 447: own parts of the networks with small matches

**Asked by** Natalia, 29 Dec 2026, 19:07:27 GMT: "have we also checked the 'own parts' of the latest contrastive model vs the latest autonecoder?" **Approved** on a card, 19:14:20 GMT: "Both jobs" ("Now: the small-matches networks at 2 mm and 1 mm. At about 6 AM: the 1 mm autoencoder, once it is trained. A few minutes each, no GPU, no training."). One try each. Rules as the project's assistant proposed them (19:12 GMT), made exact here before any own part of a network with small matches was read, except those named under "Known before".

A measure's own part is what the other measures cannot predict. This stage asks how much of it a code holds. Everything is stage 418's (`own418.py`, imported unchanged): reader, 982 people in five folds, 272 of them new to the networks, 253 measures, the faintest 64 (`groups419.json`, fixed without any model), 1,000 resamples of the people with the networks drawn again. Only the code files are new, held to checksums. Three networks each (42, 1, 2), last step. T1 and FLAIR side by side; T1 alone, FLAIR alone and the mean of the two beside it.

## Codes

2 mm: one match (333), plain autoencoder (344), tuned contrastive (404's D), tuned autoencoder (353, step 40,000), contrastive with small matches T1-FLAIR (415), contrastive with small matches within a scan (420), autoencoder with small matches within a scan (420). Described only: 64 boxes (430), small matches with 1,024 numbers (428).
1 mm: one match (276), plain autoencoder (344), contrastive with small matches (421). Second job: autoencoder with small matches within a scan (427).

## Gates, before any new number is shown

1. own418's own gate: 333 and 344 give .0748 / .0426 (faintest 64) and .1122 / .0892 (all 253) again, within .0006 of the three-digit numbers, and stage 418's saved rows within .0001, before any other code is opened.
2. The own parts of 353, 404 and the 1 mm pair (means of three, from `stage418/own` and `stage424_faint`) come back within .0005; so does the plain R2 of every code, network by network and for T1, FLAIR and both, as its own stage's scoring has it (`known447.json`; for stage 427 its `result.json`).

If one fails, nothing is read.

## Rules, both scans side by side, once for the faintest 64 and once for all 253

LEADS: at least .015 more, 95% interval above 0, all three networks ahead. ABOUT THE SAME: the whole interval inside -.015 to +.015. CAN'T TELL: anything else.

1. **The question:** contrastive with small matches T1-FLAIR (415) minus the autoencoder with small matches (420).
2. **Like for like:** contrastive with small matches within a scan (420) minus the same autoencoder.
3. **Do small matches bring own parts?** 415 minus 333, and 420's autoencoder minus 344. YES if at least .015 more, interval above 0, three of three; otherwise NOT SHOWN.
4. **1 mm, second job:** contrastive with small matches (421) minus the autoencoder with small matches (427). Sent by the watcher after stage 427's networks are saved and its own scoring has given its readings.

There is no word for the case that the autoencoder is ahead; the number shows it.

Described only: 415 against the tuned autoencoder and against tuned contrastive; the tuned pair; 420's contrastive against one match and against 415; 421 against the plain 1 mm networks; 64 boxes and 1,024 numbers against 415; each scan alone; white-matter lesions, hippocampus, the third, fourth and inferior lateral ventricles.

## Known before

Own parts of 12 structures (stage 428's table): .085 for contrastive with small matches, .082 for the autoencoder with them. The project's assistant's guess: rules 1 and 2 give a lead under .012, so "about the same" or "can't tell"; rule 3 gives yes for both.

## Limits

- The same 272 people as always.
- The faintest third was fixed without any model.
- Own parts still hold shared influences and measurement error.
- Networks share seeds but are no real pairs; three copies make a narrow interval, so all three are asked.
