# How far does the contrastive lead in own parts hold?

Rule written 29 Dec 2026 08:40:04 GMT, before any number of the tuned autoencoder's own parts was read here. From the project assistant's relay of 29 Dec 08:39:46 GMT.
Saved codes only, no training, no cluster job, group-level results only, nothing committed.

**Rule (point 2).** Contrastive "leads in the faint own parts" if its lead over the tuned autoencoder (stage 353: random batches, 3e-4, 40,000 steps, three runs), with both scans, in the faintest 64 measures
is .015 or more with a 95% interval above 0, codes side by side for both models. Otherwise "can't tell" or "about the same".
- Fixed here: contrastive = the three networks of stage 333 (seeds 42, 1, 2, step 20,000), the "c" of stage 418. Own parts, faintest 64, reader and resamples as in stage 418 (own variation; groups419.json).
- Fixed here: interval = 1,000 resamples of the 272 people, with the networks redrawn. "About the same" = the whole interval lies inside -.015 to +.015; "can't tell" = anything else that is not a lead.
**Description only:** contrastive's two codes averaged against the tuned autoencoder side by side; sites and protocols taken out (point 3); 1 mm (point 4).

**Known before:** untuned autoencoder, both scans, faintest 64: .075 against .043, +.032 [.023, .042]; all 253: .112 against .089. Appendix C.1: .05 / .09 / .19 against .05 / .09 / .17.

## Results (read 29 Dec, 08:42 to 08:46 GMT; saved group-level scores only, no job)

Own parts, R² on 272 new people, mean of three networks, contrastive minus autoencoder [95%, people and networks redrawn].

**Point 1.** C.1's 2 mm numbers are stage 314: contrastive = stage 272's R_stop (6 mm moves, steps 8,000/16,000/8,000), T1 and FLAIR predictions averaged; autoencoder = stage 175's ae512 (a separate network for each scan type), side by side.
Faint / middle / strong / all 253: its best ways +.003 [-.006, .013] / +.001 [-.008, .011] / +.023 [.007, .039] / +.009 [.003, .017]; side by side for both -.009 [-.021, .003] / -.012 [-.023, -.001] / -.003 [-.016, .011] / -.005 [-.013, .002].
Stage 418's pair (stage 333 against 344's Qe: same recipe, 3 mm moves, step 20,000): +.032 faint, +.023 all. Contrastive changed most (faint, side by side .041 to .075; autoencoder .050 to .043). The reader program also differs (stage 304's, stage 384's); its part was not measured.

**Point 2. NOT READ, so the rule gives no word.** Stage 353 saved whole measures only (84 for bias, 157 for the graph). The per-person codes are saved on the cluster; own parts need a new processor job. Averaged stage 333 codes: also never read.

**Point 3, matched pair.** Site averages out: never read for the autoencoder. Stricter saved check (stage 418c, repaired reader): scanner, field strength, site, protocol, brain mask, age and sex in the model, 792 people with all of them, 219 of them new.
Both scans: faint .047 against .023, +.024 [.012, .037]; all 253 .078 against .058, +.020 [.013, .029]. One scan: +.027 [.017, .038]; +.027 [.020, .033]. Tuned: not read.
(Stage 418s2's cov_ files for both scans are the void reader of RULES_C.md, not used.)

**Point 4.** Last step: only contrastive was read (faint .075, all .114 both scans; .068, .107 one scan). The autoencoder's last step (P1e) has a saved code, own parts not read. C.2 is contrastive at its best step (10,000 to 16,000), codes averaged, against the autoencoder at the same steps, side by side.
That pair, side by side for both: faint .071 against .051, +.020 [.012, .029]; all .109 against .094, +.016 [.009, .022]. Averaged contrastive: +.025 [.017, .034]; +.021 [.015, .027]. One scan: +.026 [.019, .034]; +.027 [.021, .032].
C.2's other row (.023): autoencoder at its lowest held-out rebuilding loss (2,000 to 4,000 steps).

## Filled by one processor job (burden-s418-own, 29 Dec 09:05:57 to 09:09:22 GMT; Natalia's "Run it" on the card, 08:50:06 GMT)

Program and frozen rules: `causal/stage418/own/`; all rows: `back/result.txt`, `back/result.json`. Sent once, no failure. Replaces "not read" above.
- **Gate passed:** .0748 / .0426 and .1122 / .0892; stage 418's saved rows come back within 2e-15.
- **Point 2, ruled: LEADS.** Faintest 64, both scans: .075 against .053, +.022 [.012, .032], three of three networks (.020 to .023). All 253: .112 against .094, +.019 [.012, .025]. One scan: .063 / .041, +.023 [.012, .031]; .103 / .076, +.027 [.021, .033].
- Contrastive averaged against tuned (described): .073 / .053, +.019 [.009, .029]; .115 / .094, +.021 [.015, .027].
- Averages out (described), both scans, faintest 64 then all 253. Matched, site: +.028 [.017, .038], +.020 [.014, .026]; protocol: +.031 [.021, .041], +.023 [.018, .029]. Tuned, site: +.017 [.006, .028], +.016 [.009, .022]; protocol: +.021 [.011, .031], +.020 [.014, .026].
- 1 mm, both at step 20,000 (described): .075 / .053, +.021 [.013, .030]; .114 / .096, +.018 [.013, .024]. One scan +.026 [.018, .034]; +.028 [.022, .033].
- Not asked for: tuned minus matched autoencoder, faintest 64 +.011 [.005, .017]; all 253 +.005 [-.001, .010].
- Limits: the same 272 people as always; the matched pair's lead was known when the rule was written; the C.1 pair still shows no lead in the faint third.
