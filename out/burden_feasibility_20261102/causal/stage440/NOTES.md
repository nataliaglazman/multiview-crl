# Stage 440: does memorising make contrastive's lead over the tuned autoencoder small? (2 mm, saved codes, no training)

**STATUS, 29 Dec 2026: DONE, read 16:55 GMT. All gates pass. VERDICT: CANNOT TELL.**
Rules: `RULES.md` (frozen 16:39:35 GMT) and `RULES_ADD.md` (same minute, before any code). Numbers: `out/rule.txt`. One processor-only job, `burden-s440`, 16:49 to 16:55, approved by Natalia 16:38 GMT ("Run the test first").

- **Part 1, does it memorise? Contrastive yes, strongly.** Own-part drop: tuned contrastive (T) .375, .434, .403; today's (S) .307, .299, .360; tuned autoencoder (AE) .002, .007, .003. AE learns its training people by heart in its redrawing, which this measure can't see (RULES_ADD, 1).
- **Part 2, what does it cost?** Extra cost of teaching the reader on trained-on people, T minus AE:
  - both scans **+.0071 [-.0047, +.0181]: CANNOT TELL** (the verdict); one scan +.0002 [-.0108, +.0100]: IT DOES NOT, BY THIS ROUTE (second, no verdict).
  - T's own cost is not above 0: -.009 [-.027, +.008] both scans, -.013 [-.030, +.004] one scan. The +.007 comes from AE reading better when taught on trained-on people (-.016 [-.033, +.001]), not from T reading worse.
  - Lead T - AE, both scans: +.014 [-.004, +.030] taught on about 218 new people, +.007 [-.005, +.016] on as many trained-on people, +.037 [+.023, +.050] on all 710.
  - Described only: S - AE, both scans, +.0131 [+.0019, +.0251]; one scan +.0052 [-.0049, +.0149]. One of four comparisons, and the rules gave it no word.
- **Part 3, more people: NO CLEAR HELP, both.** Median drop at 2 mm .180 without and .224 with AMIGO people; at 1 mm .294 and .290. **Not new:** stage 290 measured the same drops on the same files on 21 Dec, and the rules missed it (RULES_ADD, 2).
  New is the reading (all 710, described): 1 mm +.027 [+.019, +.038] both scans, +.018 [+.010, +.027] one scan; 2 mm +.015 [-.000, +.031] and -.003 [-.017, +.010]. The AMIGO networks also trained longer, so this is not from people alone.

**Against the expectation:** T's drop is above the guessed .15 to .35; AE's is as guessed. "Cannot tell" had 40%. "More people cure or help" had 65% and was wrong, but the answer was already on file.

**Departures from the rules:** none in the scoring. RULES_ADD.md holds the assistant's added sentence, the stage 290 discovery, and a word for made-up data only (never used on real codes). The trial used two draws of trained-on people, the job ten.

**The second program's distance, 1.1e-16, looked too good.** Checked after the job on made-up data: the programs differ in 97% of single predictions (up to 2e-14), and this averages out to about 1e-17 in R2 when measures are noisy; a wrong reader would be .07 away. Stage 391 had the same distance.

**Limits.** Only one way of harm is tested: a reader taught on odd codes. Whether the network learned less anatomy because it memorised needs training. The 272 people were used by many stages. About 218 teachers read less than 710.
