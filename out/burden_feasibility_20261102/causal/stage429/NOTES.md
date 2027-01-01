# Stage 429: does the part of the contrastive code that the autoencoder's can't say show a contrastive lead, when both have the fine-detail task?

Natalia, 29 Dec 2026 10:31 GMT: "Can we also look at the extra parts of the contrastive model vs the autoencoder with fine detail? I am not sure of the story yet because I really want to show the contrastive lead".
No training. One processor job on saved codes (burden-s429, 11:05 to 11:25 GMT, 29 Dec 2026). Rules: `RULES.md` (word for word), how they are carried out: `SETUP.md`, both frozen 10:35 GMT before the program was written; changes before any real number: `AMENDMENT.md`. Every number: `back/result.txt`.

## Verdict

**ABOUT THE SAME** (253 measures, both scans): X +.013 [.010, .016], under the .015 asked for. All three copies +.012 to +.013. Y -.004 [-.007, -.002]; X less Y +.017 [.011, .022].
Second readings, which can't change it: one scan **CONTRASTIVE'S EXTRA PART LEADS** (X +.017 [.015, .020], Y -.007 [-.010, -.005], X less Y +.025 [.020, .030]); faintest third and clinical labels ABOUT THE SAME, both scans and one scan.

Gates: stage 418's means repeat (largest distance 2e-16); made-up codes pass; no subject ID in the outputs.

## The tests (C+ / A+: contrastive / autoencoder with the task; R2 on new people, lines fitted on new people only)

1. **Size.** C+ said by another C+ less by A+: T1 .830 - .783 = +.047 [.046, .049], FLAIR .836 - .782 = +.054 [.053, .056]. Mirror: T1 .793 - .761 = +.032 [.031, .034], FLAIR .788 - .753 = +.034 [.033, .036]. The usual networks: +.23 to +.24 both ways. So the task makes the two codes far more alike.
2. **Anatomy or one scan.** Extra part, copy to copy, same scan: C+ .389 [.381, .393], A+ .402 [.394, .406]. Across T1 and FLAIR: C+ .005 [-.002, .005], A+ .017 [.010, .017]. Shuffled people -.010. The extra parts repeat between copies but almost only on the same scan.
3. **Does the lead need it.** Both scans: C+ whole .205, S .190, U -.016 [-.025, -.017], gain +.016 [.008, .024]; A+ whole .188, S .190, U -.017 [-.025, -.018], gain -.002 [-.007, .003]. The lead goes when C+ is cut to what A+ can say, but the extra part alone reads nothing. Gain over another copy of the same kind (described): +.006 for both.
4. **Side by side** R2, both scans: two C+ .208, mixed .203, two A+ .190. One scan: .190, .183, .165.

Single clinical labels (5% over 155), side by side: both scans C+ 23, mirror 0; one scan C+ 56, mirror 0. Sizes .005 to .032; largest CSF p-tau, everyday function (FAQ). By the gain of test 3: C+ 0, mirror 1 (both scans); 0 and 0 (one scan).

## What it does and does not say

- With the task the contrastive code still reads a little better, in the same direction in every copy. The main mark was missed by .002.
- The order (two C+, mixed, two A+) with Y below 0 says that swapping an autoencoder for a contrastive code helps and the reverse hurts. It does not show separate anatomy in the extra part: alone that part reads nothing and it hardly repeats across the two scans.
- X can be above 0 simply because C+ is the better code to read. X less Y is two C+ less two A+, by arithmetic.
- With 272 people the lines are fitted on about 218, so all levels are under stage 418's (.320 / .310).
- The intervals cover people, not the luck of lines and copies: in even made-up worlds 3 of 12 missed 0 (AMENDMENT.md). The one-scan lead sits only .002 above its mark.
- Intervals of levels near 0 sit a little low (drawing people again lowers R2), so U's own value lies outside its interval. Differences are not touched much.
- Added before the results, described only: the curved reader gives the same verdicts for C+ and A+ (both scans X +.014 [.010, .017]; T1 +.019, FLAIR +.015).
- The usual networks (described): both scans X +.017 [.012, .021], Y +.012 [.007, .018], X less Y +.005 [-.005, .013]: ABOUT THE SAME; one scan the leading words (X +.024, Y +.007, X less Y +.017 [.007, .025]).

Prediction (main reading about the same, larger but small X with one scan, extra parts repeat mainly on the same scan): all three as expected.

Not done: HANDOFF.md is not changed (its next free number still says 429, and it has no verdict row), because the brief said to change no existing file beyond the claim.
