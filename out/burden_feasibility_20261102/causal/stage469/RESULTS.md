# Stage 469, result (30 Dec 2026, scoring ended 13:32 GMT)

**WITH EQUALLY HARD SMALL MATCHES IN BOTH, CONTRASTIVE'S CODE READS MORE IN OTHER STUDIES TOO: YES.** 2 mm, 1,354 AMIGO people, 146 volumes, both scans, three seeds. All checks pass, the second program agrees.

| network | R2, both scans | T1 alone | FLAIR alone | bias left, gentler | usual |
|---|---|---|---|---|---|
| contrastive, one match + small matches (o, 420) | .421 | .394 | .329 | .331 | .419 |
| small matches only (k, 462) | .418 | .390 | .321 | .330 | .424 |
| autoencoder, easier small matches (e, 420) | .397 | .370 | .306 | .340 | .437 |
| autoencoder, equally hard small matches (j, 462) | .377 | .349 | .290 | .363 | .443 |

Nothing adjusted: bias .656.

1. **Main, o - j: LEAD**, +.0444 [.0413, .0474], seeds +.0437 +.0460 +.0434.
2. **Second, o - k: SMALL LEAD**, +.0033 [.0017, .0051], seeds +.0028 +.0036 +.0036. The whole-brain T1-FLAIR match adds something real but very small to small matches.

**To be said with question 1:** the autoencoder reads less with the harder small matches than with the easier ones, j - e = -.021 [-.025, -.017]. So the equal task gives contrastive the weaker opponent. Against the autoencoder's better version the lead is o - e = +.024 [.021, .027] (stage 460's question 2), also in all seeds. The careful sentence uses that number: "contrastive leads by .024 over the better of two autoencoders, and by .044 when both have the same small-matches task."

Described, no rule
- Small matches alone also lead both autoencoders: +.041 [.038, .044] over j, +.021 [.017, .024] over e (the second worked out afterwards from `back/draws.npz`). So the lead is contrastive learning's over rebuilding; pairing T1 with FLAIR is a small part of it.
- o - j in every study: SABRE +.046, EPAD +.036, PREVENT-AD +.055, POPPY +.052; fitted on the other three studies +.042, +.029, +.053, +.045. All intervals above 0.
- One scan alone: T1 +.045 [.041, .050], FLAIR +.040 [.037, .043].
- By structure, o - j: largest third ventricle +.077, temporal horns +.057; none in the lateral ventricles (-.001 [-.009, .005]).
- Bias, o leaves less than j: gentler .031 [.029, .034], usual .024 [.023, .026]. Less than e: gentler .008 [.006, .011], usual .018 [.017, .020]. Against k: gentler .002 more [.000, .003], usual .005 less [.004, .006]. Halved (gentler) 45 of 146 for o, k and e, 34 for j.

My forecast was a lead of about +.024; the harder task hurt the autoencoder here more than on ADNI (stage 462: .298).

Limits: volumes only; mostly healthier people; GIF probably worked on the T1; three seeds from one ADNI split; people read in several stages; 2 mm only. At 1 mm stage 460 found both level (.402 against .404), with other small matches.
