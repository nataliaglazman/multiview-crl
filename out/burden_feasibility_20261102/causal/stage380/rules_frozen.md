## Rules, frozen before any result of this stage

**Why.** The paper says that adjusting for a learned code instead of the brain measure that causes the bias leaves about 60% of the bias. A reader will ask: why not adjust for the other
FreeSurfer measures, which come from the same scan? And does our code add anything to them?

**Kept from stage 371, unchanged.** The 982 ADNI people (710 trained the networks, 272 did not), the five folds, scoring on the 272, 100 simulated studies per measure (the measure drives
treatment and outcome, the true effect is 1), the reader (ridge, then a Gaussian kernel on what is left, settings by leave-one-out), both ways of adjusting. **The gentler one counts**
(treatment and outcome read with the outcome's settings, penalties a tenth); the usual one is shown beside it. Averages are the mean of the four family means. Intervals: 1,000 draws of the
272 people, and of the three training runs where there are three (the middle run). One-run codes and lists: people only.

**Measures.** 245 of the 253. Left out are eight sums of other measures (seven grey, white and whole-brain totals, and the area of the left white surface), because the parts and their sum give
a missing measure away. Left: 41 volumes inside the brain, 68 areas, 68 volumes and 68 thicknesses of the cortex. All 245 are in `lists380.json`.

**The list.** For each measure, the reader gets the other measures.
- **Way A, the main one:** without the measure itself and the same region's other two kinds on the same side (area, volume, thickness).
- **Way B, beside it, with its own word:** also without the same region on the other side. The five parts of the corpus callosum count as one region.

**The codes.** "Our code" is the one that leaves the least bias in the paper: 16 regions, 1 mm, both scans side by side, three training runs (F16). "512 patterns" are the scan's 512 main
patterns, 2 mm, in their natural sizes (stage 323). "Contrastive, 2 mm" is Se of stage 371.

**List and code together.** Both blocks are scaled to one size per column on the fitting people. The code gets a share of 0, .1, .3, .6 or .9 of the total size. Each target takes the share
with the smallest leave-one-out error of the ridge step; 0 is the list alone. Everything after that is the old reader.

**Questions.** Line for bias .02, and stage 371's words: REAL DIFFERENCE (gap at least .02, interval on one side of 0), NO DIFFERENCE THAT COUNTS (whole interval closer to 0 than .02),
CLEAR BUT SMALL (interval on one side of 0, gap under .02, but the interval reaches past it), otherwise CANNOT TELL.
1. Does the list alone leave less bias than our code alone? (A, B)
2. Does the list with our code leave less bias than the list alone? (A, B)
3. Over all 253 measures, does the contrastive code at 2 mm leave less bias than the 512 patterns? (one scan; both scans)

**Checks. If one fails, no comparison is read.**
1. The code files are the named ones, the same people in the same order.
2. The bias with nothing adjusted equals stage 371's within 1e-9 in every part.
3. Our code repeats stage 371 on fourteen measures within 1e-5.
4. The 512 patterns repeat stage 323 on the 84 measures within 1e-6.
5. The new reader without a code equals the old reader within 1e-9 for all 245, A and B.
6. No measure is read from its list with R2 above .995 (that would be a sum I missed).
7. The list with other people's code (seed 42, shuffled within the training people and within the 272; five shuffles, way A): the mean gain is under .01, and at most one shuffle has a gain of
   .02 or more with its interval above 0.
8. A second program, written separately, finds the same lists, the same six main gaps and words from the parts (within 1e-9), and fits 35 measures again, A and B, the list alone and with each
   of the three codes (each within .0005).
9. No output holds a subject ID.

**Only described, no words:** the list with 512 patterns; the list with the measure itself still in it (the best this reader can do); each family, the 84 and the others; lesion load and
hippocampus volume alone; how well the measures are read; how well the bias rule (bias left = bias with nothing adjusted x unread share) fits the list; how much one study's estimate varies;
the shares chosen; A against B.

**What the paper will say.** Numbers and both ways are given whatever they are.
- Question 1, list better: "Adjusting for the other FreeSurfer measures leaves less bias than our best code. Where such measures exist, a code does not replace them." The abstract or the
  introduction gets a clause saying so. No difference that counts: "Our best code leaves as much bias as the other FreeSurfer measures." Code better: "Our best code leaves less."
- Question 2, real gain: "Our code is worth having beside the other measures." Clear but small: "Adding our code lowers the bias a little, by less than the .02 that counts." No difference
  that counts: "Adding our code changes little."
- Question 3: the word as it is, next to the line about the 64 patterns. If the patterns are level or better, the paper says so in the main text.
- If A and B get different words, both are said. "Cannot tell" is said as "we cannot tell".

**Limits to say.** The list comes from the same scan and the same program as the missing measure, so it shares its errors, which helps the list. One confounder at a time. The same 272 people as
before. The best code was chosen on these people, which helps the code. The reader is not fitted again for each draw.

**My guesses, before any result.** Question 1: the list leaves less, A 90%, B 75%. Question 2, A: real gain 25%, clear but small 45%, no difference that counts 25%, cannot tell 5%; B: real gain
40%. Question 3: contrastive really better 35% with one scan, 20% with both; patterns really better 3%.

**One CPU job on the cluster, nothing trained.** Nothing is run a second time with other rules. Group results only leave the cluster.

RULES END
