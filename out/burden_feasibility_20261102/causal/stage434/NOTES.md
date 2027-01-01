# Stage 434: the whole code as one node of a causal graph (29 Dec 2026)

Rules: `RULES.md`, frozen 14:20:34 GMT, before any link between real values was opened. One processor job, `burden-s434`, 14:20 to 14:32. No training. No departures from the rules and no amendment.
Numbers: `back/result.txt`, `back/result.json`; for figures `figures434.json`; people `back/counts.json`, `back/people.json`. Files with one row a person stay on the cluster in `adni/stage434/local`.

**In one line:** the block test is fair, and the additions make the code a better thing to adjust for; but in 177 unseen people no network's real graph differs from another's by the rule, and the main difference of the check between the two usual networks turns on how many components are kept.

## Gates: all pass
Test fair (false links .049 to .050; two variables beside their own cause .05); stage 325's graph comes out again (216 p values, difference 0); shuffled brain linked in .047 to .055; second program: same people, p values within 1e-6, 42 of 42 PC graphs, shuffles within .02 of the F table, gaps of the check within .003; no subject ID.

## The check with known answers (177 of 219 unseen people, 30 components picked by the pilot)
Two made-up variables share one brain measure and nothing else. How often do they stay falsely linked beside the code (cause of .3, mean of seven measures)?

| adjusted for | 30 components | 60 components |
|---|---|---|
| nothing | .97 | .97 |
| shuffled code | .93 | .85 |
| untrained | .72 | .60 |
| contrastive | .74 | .46 |
| autoencoder | .60 | .48 |
| contrastive / autoencoder + fine detail | .59 / .57 | .42 / .42 |
| contrastive / autoencoder + small matches | .53 / .54 | .41 / .42 |
| FreeSurfer's measures | .31 | .17 |
| the cause itself | .05 | .05 |

Gaps, 30 components (less is better): q - c -.147 [-.198, -.096], a - c -.211 [-.268, -.155], b - e -.058 [-.093, -.023], c - e +.137 [.080, .195]: REAL. a - b -.016 [-.047, .014]: NO DIFFERENCE THAT COUNTS. q - r +.028 [-.005, .060], r - e -.037 [-.079, .005]: CAN'T TELL.
**With 60 components** c - e is -.024 [-.079, .031] (can't tell) and a - c -.047, q - c -.037 (can't tell); r - e -.062 and b - e -.057 are real. Why: in the usual contrastive code the ventricle sits behind the first 30 components (share of it left beside the code: .61 with 30, .20 with 60; autoencoder .22 and .15). That is how the code is laid out, not what it lacks. So "the autoencoder is better to adjust for than the usual contrastive network" holds only for a short block.
Even the best code leaves about half the false links: entorhinal thickness .83, frontal area .78, hippocampus .63, ventricle .17 (contrastive + small matches). **A pair of markers that stays linked beside the code may still owe that to the brain.**
A link of .3 is found in .61 of draws (contrastive .40, + small matches .69), of .2 in .24 to .46: missing links say little.

## The real graphs
**(a) Direct links to the brain, 177 unseen people, after correction:** NfL in the three networks with small matches (a 5e-05, b 5e-04, w .001), in no other. p-tau217 and Abeta42/40 in none. In autoencoder and autoencoder + fine detail NfL is direct only before correction. Untrained networks, image patterns: none.
Not firm: with markers within one year (157 people) NfL is direct in none after correction; with 60 components in none; with site and scan settings only in a.
Cognition is linked to the brain in all seven (largest p .02 to 3e-06, not corrected).
*613 people, most of them trained on (second reading):* NfL and p-tau217 direct in e, a, b, w (NfL in r too); with site and settings none after correction.
**(b) Marker pairs given the brain:** Abeta42/40 - p-tau217 and p-tau217 - NfL STAY LINKED in all seven, 177 people; Abeta42/40 - NfL not shown. With PET (136 people) only p-tau217 - tau PET stays after correction.
**(c) Networks against each other, 177 people:** all seven pairs CAN'T TELL (a - c +.017 [-.074, .108], q - r -.006, a - b +.017, c - e -.005); a gap of .09 to .16 would have been needed. "NfL is found in a and not in c" is not a difference shown: a - c for NfL alone +.16, 99% [-.03, .35].
*613 people:* a - c +.040 [.014, .066] and c - e -.036 [-.064, -.008] REAL, but gone (+.015, -.016, can't tell) with site and settings, and with 60 components. a - b +.008, q - r -.010, can't tell.
FreeSurfer's block in the same 132 people: no direct marker link; cognition linked.

## What to keep in mind
- Shares of repeats come from 80% of the same people: steady is not true.
- The pilot picked the longest block it was offered (30) and its score was still rising. The 2K setting shows what that costs and gives.
- The seven measures of the check are those of stage 331's graph test, where the additions were known to help. Over all 253 measures the gaps are smaller (a - c -.062 real, q - c -.037 and b - e -.016 not by the .05 line).
- Markers up to two years from the scan. No arrows, no causal claim.

Expected and got: test fair, yes; additions better, yes; no direct link after correction in 177 people, wrong for NfL; no real difference between networks, yes.
