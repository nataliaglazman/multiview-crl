### Stage 359: does TwoNN read more dimensions at 1 mm than at 2 mm? (no training; rules written 26 Dec 2026 21:42 GMT, before any code or result of this stage)

- **Question.** After stage 357's 2 mm result Natalia asked on 26 Dec: "is this for 2mm or 1mm?" Do codes trained on 1 mm scans use more dimensions than codes trained on 2 mm scans?
- **What it cannot say.** The number of ADNI's shared latents. With 393 people a reading of 24 fits 20 to 50 latents or more in simulated codes (check of 26 Dec, no stage).
- **Known before these rules.** Everything in stage 357, so all 2 mm readings. The bias and the contrastive lead are the same at 1 mm and 2 mm (stages 339 and 344). TwoNN was never read on a 1 mm code.
- **Codes.** 1 mm: the contrastive codes at their stopping points that stage 328 read (its R1 with 512 units, R256, R128 and R64), seeds 42, 1, 2, so 12 codes. 2 mm: stage 357's C512, C256, C128 and C64, 12 codes.
- **People.** The same 393 held-out people as in stage 357, matched by ID, the same three near-twins left out. If any of them has no 1 mm code, stop and report.
- **Reading.** t_m, t_1 and t_2 as in stage 357, each view standardised on the kept training people of its own code.
- **Rule D (the main one, t_m).** D is the mean of the twelve 1 mm readings minus the mean of the twelve 2 mm readings. **More at 1 mm:** D is 2 or more, and the 1 mm median is higher at all four widths. **Fewer at 1 mm:** D is −2 or less, and the 1 mm median is lower at all four widths. **Same:** D lies between −2 and 2. **Unclear:** anything else. Runs of one width vary with an SD of about 2, so D has a standard error of about .8.
- **Rule G (growth with width at 1 mm, t_m).** G is the mean of the six codes with 256 and 512 units minus the mean of the six codes with 64 and 128 units. **Does not grow after 64 units:** G lies between −3 and 3. **Keeps growing:** G is 3 or more. **Falls:** G is −3 or less. The standard error of G is about 1.2. At 2 mm G is −.2 (known), so this gives stage 357 no new verdict.
- **Gate.** Stage 357's twelve 2 mm readings, computed again in this job, equal its saved ones within 1e-6. If it fails, nothing is read.
- **Described, no rule.** Every code's t_m, t_1, t_2, disagreement ratio and participation ratios. The 1 mm autoencoders that stage 328 read (at their best step, and trained as long as the contrastive code), t_1 and t_2. Whether the same three near-twin pairs are close in the 1 mm codes too.
- **What it means for the paper.** TwoNN stays out of the paper either way, by stage 357's rule. "More at 1 mm" would mean that finer detail adds something the two scans share, although it does not lower the bias. "Same" would mean that this reading sees nothing extra at 1 mm.
- **Expectation (before results, low confidence).** D is between 0 and 3, so "same" or "unclear". Rule G reads "does not grow after 64 units".
- **Runs as.** One CPU job `burden-s359` (8 cores, 32G; not h1–h3), aggregates only. It needs Natalia's OK.

## Below the rules (nothing above has changed; sha256 of the text above 2f2cf0278a55090e9574413672ece8c08c79ce2c81134d4aa52593bc2a677ec0, kept as `rules_as_written.md`)

- **Correction, 26 Dec 2026 22:01 GMT, before any result.** The rules say "TwoNN was never read on a 1 mm code". That is wrong. Stage 157 read it, described only, on the older recipe's 20-unit codes (seeds 42, 1, 2; 1,412 people, 1,016 of them training people, near-twins in): 1 mm 12.66 / 11.99 / 13.02, 2 mm 11.59 / 11.38 / 11.50. So a small lead of 1 mm at 20 units was known before these rules. No rule or cut depends on the sentence. What stays true: it was never read on the 1 mm codes this stage reads (64 to 512 units, the new network).
