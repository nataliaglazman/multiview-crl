# Stage 463, result (30 Dec 2026, scoring ended 08:18:51 GMT)

**TUNED AGAINST TUNED, CONTRASTIVE'S CODE READS CLEARLY MORE IN OTHER STUDIES, WHICHEVER ADNI PEOPLE IT WAS TRAINED ON: YES.**
2 mm, tuned networks without small matches, two other ADNI splits (stage 438), 1,354 AMIGO people, 146 volumes, both scans: +.0500 [.0442, .0561], .368 against .318; pairs +.0488, +.0543, +.0490, +.0477.

- Split a +.0515 [.0448, .0586], split b +.0484 [.0426, .0542]. Usual split (stage 460): .373 against .319.
- On ADNI itself (stage 438) these splits gave +.019 [.011, .028], the usual split +.048. Why ADNI's lead shrinks and AMIGO's does not was not tested.

Described, no rule:
- T1 alone +.0667 [.0600, .0740]; FLAIR alone +.0512 [.0461, .0565].
- SABRE +.058, EPAD +.029 [.013, .042], PREVENT-AD +.064, POPPY +.047 [.015, .071]; fitted on the other three studies +.053, +.023 [.004, .039], +.076, +.041 [.008, .069].
- No clear lead: lateral ventricles -.006, cerebellum +.005, thalamus +.032 [-.002, .064]. Largest: third ventricle +.176, fourth +.158.
- Bias left: gentler .376 against .398, .022 less [.018, .027]; usual .447 against .478, .031 less [.029, .034]; nothing adjusted .656. Halved (gentler) 29 against 24 of 146.

Checks: penalties by the left-out formula; exchanged people -.002; stage 460's readings back exactly; saved codes within 4.8e-06; second program within 5.2e-13. All tables in `back/`.

Limits: volumes only; GIF probably worked on the T1; four pairs from two splits; says nothing about an autoencoder with small matches. Rehearsal: whole made-up worlds "other", "same" and "lead" were not run, only their wording tested.
