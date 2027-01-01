# Stage 439: do the saved codes ignore scanner and movement? (and the scoring of stage 442)

Rules: `RULES.md` (frozen 29 Dec 2026 18:07 GMT, before any network saw a public scan). Approved by Natalia 29 Dec 16:19:42 GMT ("Test the saved networks first").

**Verdict (30 Dec 2026):**
- **1 NO.** Contrastive (333) moves less with head movement than the tuned autoencoder in all three pairs, F .409 against .498, difference -.089 [-.121, -.058], but the ratio .82 misses the line .75.
- **2 NO.** Stage 266's additions lower F between scanners against their twin (.340 against .412, ratio .83, line .67); against the tuned autoencoder the ratio .62 passes but ADNI reading is .052 lower (at most .02 allowed).
- No trained code ignores movement: with strong movement predicted age rises 7 to 16 years; 36 to 70% of the 253 measures are wrongly called different (73 people still against 74 others moving; about 5% when all lie still).
- **Described:** taking ONE direction (found in half of the people) out of the code removes nearly all of the movement shift in the other half: contrastive F .41 to .07 (main program), ADNI R2 -.004; tuned autoencoder .50 to .10, -.004. Between scanners it takes more
  directions: 8 bring contrastive from .46 to .19, the autoencoder from .55 to .25.
- `after439.py`, added after the results were seen: the same with the second program's code (F .05 and .06, wrongly different measures 85 and 114 down to 14 and 15 of 253, 13 expected by chance). F sees only shifts that people share: single people's readings still change, root
  mean square .66 to .44 of the spread between people.

Gates: 766 of 766 scans prepared; ten scan checksums and the codes of 31 networks equal the cluster's (five people; largest difference 2e-04 at a mean size of 3.7); no saved codes to compare for untrained, draws and visits networks. 119 scans flagged by `look439.py`, a sample looked at
(real movement ghosting; young, differently shaped brains), none left out, decided before any score. `recount439.py`: F and R2 of the 24 networks the rules name within 3.7e-06.

Limits: 20 people between scanners; movement is one study, one scanner, one instruction, so the direction taken out may be that study's own; young people read with readers fitted in older ones; the cleaning was not one of the questions.

Files: `prep439.py`, `adni439.py` (scans), `look439.py`, `score439.py`, `recount439.py`, `after439.py`; group results in `results/`; everything else in /data/natalia/stage439.

## Correction to the first verdict (30 Dec, 04:45 GMT, `units439.py`, described only)

F divides the shift by the spread of each code's OWN readings. In units of the FreeSurfer measures' own spread, contrastive's lead on movement is gone: 333 against 353 ratio 1.00, difference +.000 [-.012, +.012]; between scanners 1.02. Stage 266's additions against their twin: 1.03.
Stage 442 in these units: Q1 .662 (by rule .680), Q2 .856, Q3 1.15 (the autoencoder shifts less), Q4 .814 (by rule .738, YES). Say: contrastive reads more, it does not ignore more. The added training's gain holds in both units. Without the 119 flagged scans Q1 is .644: right on the line.

## Follow-up: directions learned from ADNI (30 Dec, 05:10 GMT; RULES_FOLLOW.md, results/follow.txt)

1. **NO, worse:** one direction from made-up movement (M1): 404 D F .437 to .499, ratio 1.14, +.062 [+.044, +.080]. The made-up movement moves the code partly against the real one (cosine -.27; 333 -.40; 353 -.24).
2. **NO, because of the reading:** 8 directions between 11 ADNI scanner models (S1): F .451 to .241, ratio .54, -.209 [-.230, -.186], but the ADNI reading falls .035 (.02 allowed). With ONE direction F .281 (.62) and -.018: seen afterwards, a lead only.
Dementia difference (28 against 160 people) kept .95 to 1.01 in all of these. Made-up scanner looks (S2) do nothing. `recount_follow.py` agrees within 7e-08.
Without real scans of moving people the movement direction was not found. The two programs' F after one direction (.067, .050 for 333) differ only by the random halves (`why439.py`). Combined over both halves F comes out near 0 because their errors cancel: don't quote that.

## Check 1 with 12 and 16 directions out (30 Dec, simulated people; results/check1_12_16.log)

The codes hold 20 numbers, so 32 is not possible. More directions do not rescue the autoencoder: false difference left .345 and .499 (lr), .320 and .472 (sulcal) against contrastive's .086 and .077 with 4 out; it then keeps the damage about as well as contrastive.
