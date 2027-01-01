# Stage 444: the biomarker graphs of the 16-region models (29 Dec 2026)

Rules `RULES.md`, frozen 17:54:56 GMT before any result; one processor job `burden-s444`, 17:55:41 to 17:56:34. No training. **Described only, no winner.** Departures: none.
Numbers: `back/result.json` (links between the seven measures too), short form `figures444.json`. People no network saw, with FreeSurfer and the marker: p-tau217 and Abeta42/40 156, NfL 130, tau PET 137.
**Checks pass:** stage 433's shares and readings again with difference 0; stage 352's region autoencoder again (readings within 1e-13, graph score 0); shuffled markers linked in .7% on average, at most .07 for one measure.

Share of 400 draws in which the marker is linked to the hippocampus, both scans, unadjusted (age and sex out):

| marker | region contrastive, mean of 3 | its three copies (42, 1, 2) | region autoencoder (42) | measured values |
|---|---|---|---|---|
| p-tau217 | .39 (.30) | .62, .21, .34 | .63 (.28) | .91 (.79) |
| NfL | .99 (.90) | .99, .98, .99 | .94 (.66) | 1.00 (.93) |
| tau PET, entorhinal | .12 (.15) | .24, .11, .03 | .61 (.65) | 1.00 (1.00) |
| tau PET, meta-temporal | .03 (.03) | .03, .04, .02 | .41 (.47) | 1.00 (.99) |
| Abeta42/40 | 0 | 0, 0, 0 | 0 | .01 |

With one scan (T1's and FLAIR's graphs averaged) the autoencoder's tau PET links are nearly gone (.09, .04) and NfL is .90 against .60. So the order of the two depends on the marker and on the scans. The measured p-tau217 - thalamus link (.98) is found by neither (.03, .01).
One autoencoder copy; the three contrastive copies differ by up to .4. Whole-brain codes beside them are at step 20,000, not at stage 339's stops.
