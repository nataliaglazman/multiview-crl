# Stage 460, results (30 Dec 2026)

Contrastive against autoencoder with both scans, 1,354 people of four other studies (SABRE, EPAD, PREVENT-AD, POPPY), 146 GIF volumes, R2 inside the studies, three copies each. Export 122 s of one card, scoring 26 minutes without one. All gates pass, exact left-out formula throughout, the second program agrees (for the bias only its differences and intervals).

| question | contrastive | autoencoder | difference [95%] | verdict |
|---|---|---|---|---|
| 1. 1 mm, small matches in both (421, 427) | .402 | .404 | -.0025 [-.0070, .0017] | LEVEL |
| 2. 2 mm, own-scan small matches in both (420) | .421 | .397 | +.0238 [.0205, .0271] | LEAD |
| 3. 2 mm, both tuned (404, 353) | .373 | .319 | +.0547 [.0495, .0600] | LEAD |

"In every setting, also in other studies": NO.

Described only:
- Others: 1 mm one match .346, plain autoencoder .324; 2 mm small T1-FLAIR matches .391, one match .350, plain autoencoder .319.
- Tuning gave the autoencoder nothing here (.319, as the plain one), so question 2 is the harder comparison. Its two tasks are not identical: contrastive's answers come from a second look at the scan.
- Question 1: T1 alone -.010 [-.015, -.005], FLAIR alone +.026 [.021, .029]; cortex +.007, inside the brain -.012. Questions 2 and 3 lead from each scan alone and inside each study.
- Small matches add .080 (1 mm) and .078 (2 mm) to the autoencoder, .071 (own scan) and .042 (T1-FLAIR) to contrastive at 2 mm.
- Bias left (nothing adjusted .656), contrastive / autoencoder, and how much less contrastive leaves. Gentler: 1. .346 / .345, -.002 [-.005, .002]; 2. .331 / .340, .008 [.006, .011]; 3. .370 / .397, .027 [.023, .031]. Usual: 1. .429 / .429, .000 [-.003, .002]; 2. .419 / .438, .018 [.017, .020]; 3. .445 / .478, .034 [.031, .036].
- The 1 mm pair also differs in the kind of small matches, so resolution alone cannot be named as the reason for LEVEL.

Tables: `back/measures.csv` (146 volumes by 11 networks), `back/rule.txt`, `back/bias.txt`, `back/result.json`. The first start was stopped by a wrong label of ours (NOTES.md, Correction; first freeze in `first/`).
