# Stage 418, part U2: what the spot-reading codes cost in an effect study, in people nobody has read for this

Written on 29 Dec 2026, about 14:30 GMT, before any number of it was made. Asked for by the project's coordinator (notes of 14:15 and 14:17 GMT; the second one changed only what is described). Simulated people only, processor only apart from a short export of codes. Counted with part U, no training.

Known when this was written: part U (RULES_U.md, U_table.txt) in the 1,000 usual test people. There the look-alike codes had less missing-spot bias and less total bias than the random partner, 31a's codes less missing-spot bias but more total bias than the match alone, and the 512 loudest patterns the most total bias. The coordinator also tried the reason in u8 on made-up codes.

PEOPLE: the 1,000 simulated people drawn for the confirmations of attempts 30 and 31a. Same networks (512 numbers, last step), one scan at a time, the paper's studies (all eight causes, 200 new studies, each with and without the spot as a cause). Two adjustments: part U's (penalty chosen inside each study), and the paper's gentler one (Appendix F of the paper: the outcome's settings for both treatment and outcome, a tenth of the penalty).

RULES (usual adjustment unless said; both scans, every seed; intervals over studies):
- u5: with look-alikes the missing-spot bias is at least 30% lower AND the total bias lower than with the random partner, 3 of 3, intervals above 0.
- u6: total bias with the look-alike codes at least .03 lower than with the 512 loudest patterns, 3 of 3, with the usual AND the gentler adjustment, intervals above 0.
- u7: total bias with 31a's codes higher than with the match alone on the brains as drawn, 3 of 3 (seed 8 against the mean of seeds 6 and 7), intervals above 0.
- u8 (the coordinator's guess at the reason: the task's codes hold more things, and with a noisy treatment and outcome the penalty smooths more of the causes away): with the gentler adjustment the task's codes leave at most .005 more total bias than the match alone (mean of both scans), 3 of 3.

DESCRIBED: the total bias when each code is cut to its 64, 128 and 256 main directions (learned without labels in the training people), usual adjustment ("If my guess about the cost is right, cutting should help the task's codes more than the match alone, unless the causes sit in the small directions"); how many directions hold 95% of each code's spread; the typical error of one study's estimate; the contrastive codes with 128 numbers, the tuned straight-line match with 128 and 512 numbers, and the autoencoders of attempt 34 (seed 6, all kinds there are); true factors; nothing adjusted.

What I (the one who runs it) fixed where the words left room, before any number:
1. The 512 loudest patterns are taken twice, from the scans as drawn (as in part U) and from the turned-up scans that the look-alike networks saw. u6 must hold against both. Patterns, and the straight-line match, come from the 2,000 training people alone.
2. The gentler adjustment here: part U's folds and features (the numbers and 128 kernel features), one ridge penalty chosen for the study's outcome on the fitted people by leave-one-out from the same seven steps (1 to 10,000), a tenth of it for the treatment and the outcome, and the slope of what is left of the outcome on what is left of the treatment, as in the paper, minus 1. No clipping, no split by arm. It therefore differs from the usual one in more than the penalty: compare codes within an adjustment, not one adjustment with the other.
3. The new studies are numbers 200 to 399 (part U used 0 to 199). Intervals: 10,000 redraws of the 200 studies, the same redraws and studies for every code.
4. "Lower" and "higher" are judged on the mean over studies and need the interval of the difference above 0, for every seed and each scan by itself, except u8 (mean of both scans, no interval).
5. If a code in the new people cannot be tied to its network (its codes of the usual test people differ from the saved ones by .01 SD or more), nothing is read.
6. Contrastive 128 has seeds 6, 7 and 8. The autoencoder with 128 numbers has seed 6 (look-alikes).
