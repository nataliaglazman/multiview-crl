# Stage 458: contrastive's lead with region networks under two harder checks

Rules written 29 Dec 2026, before any number of this stage was seen. Freeze: `frozen_at.txt`.
**Asked:** Natalia, on a card, 29 Dec 2026, 21:28:29 GMT: "Put contrastive's lead with regions through two harder checks?" - "Yes, both checks" ("the scanner taken out, and a test that uses every number of the code instead of a few patterns"). Design by the project's assistant, changes below. Saved codes, one processor job, no training, nothing committed or deleted. If it fails, no other job is sent.

**Known before (stage 456).** 177 unseen people, 3% false links, each model's own number of patterns, one scan: region networks contrastive 46%, autoencoder 32% of made-up links found (+14 [14, 15], one autoencoder copy); six whole-brain pairs 15% against 32% (-17 [-21, -13]). Site and scan settings had not been taken out. Real links with them taken out: the region autoencoder's got stronger.

Networks, people (177 of 219 main; 100 and 613 described), scans, strength .16, one-place causes, halves that take turns: as in stage 456.

## The two checks

**1. Scanner out.** Site, scanner protocols, study phase and field strength (classes with at least 8 people, stage 446's list). Their effect on every number of the code is worked out in training people and taken out of everybody; the patterns are worked out after that. In the tested people the same columns are adjusted for once more, in code and marker. A cause is what is left of a measure after age, its square, sex and the scanner.
**2. Best test.** Besides the F test of the first 1 to 60 patterns: all 512 patterns at once, each pattern's square weighted by s / (s + r), s its spread, r = .01, .1, 1, 10, 100 times the mean spread, or without end (the usual kernel score test). Each model takes its best test for T1, for FLAIR and for both scans (averaged, or side by side) on one half of the causes, and is judged on the other; and the other way round.
**Line for 3% false links:** drawn from markers without a link, 8,000 for each set of people. For made-up markers with normal noise this is exact and gives the same as dealing the leftovers out anew (second look).
All four ways are given: scanner in or out, few patterns or best test. **Scanner out with the best test is what counts.**

**More whole-brain causes:** total grey, grey and white, cortical white matter, total cortical volume (one half); both lateral ventricles, mean thickness, total cortical area, lesion load (the other half); and 8 random weighted sums of all 253 measures, four in each half. One-place and whole-brain causes count alike.

**Changed from the assistant's design:** the two whole-code tests are one family with the ridge as its setting; the scanner is also taken out before the patterns are made; markers that only the scanner moves are tested for every model; with 613 people fewer rounds and no tuned networks, for time.

## Words (177 people, one scan = mean of T1 alone and FLAIR alone), printed for each lead apart

- **Contrastive's lead with regions:** HOLDS = at least 10 points, 95% interval above 0. SMALLER, BUT THERE = interval above 0, under 10 points. Else DOESN'T HOLD. The interval counts the luck of the single autoencoder copy as large as the spread between the six whole-brain autoencoder copies (or between contrastive's copies, if larger).
- **The autoencoder's lead with whole-brain codes:** the same words the other way round, and at least five of six pairs.
- The same again for both scans. Intervals: people, rounds, copies, for this list of causes.

## Described only

Every test for every model and copy; 100 and 613 people; the tuned networks; how often a marker that only the scanner moves is called linked, scanner in and out.
**A link we know is there:** brain - age and brain - sex, scanner out, in 40, 60, 80, 100, 140, 177 of all unseen people, 200 draws, tests as chosen on made-up markers with 177.
**Real graphs** with one brain node (own number of patterns; PC, 3%): every link, 100 repeats, 177 and 613 people, scanner in and out; and whether the whole code (best test) goes with each other node. No winner from real links; a missing link is never "no effect".

## Gates

1. Second look: the scanner taken out by group regressions, kernels from an inverted matrix, lines drawn apart: no test differs outside the luck of the lines; people dealt out anew give the same line within 3%; stage 456's patterns come out again.
2. False links, and links with another person's code, between 2 and 4% (613 people: 1.5 to 4.5%, fewer rounds).
3. No subject ID in anything that leaves the cluster.
If 1 or 2 fails nothing is read (613 on its own). `test_hard458.py`, made-up: files in another order; the cohort in another order; an answer spread thinly over 300 small patterns is found by the whole-code tests and less by few patterns; an answer in loud patterns is found by few patterns; a scanner in code and marker without a link is found with the scanner in, and in at most 3% (within luck) with the scanner out.

## Expected

The assistant: the regions' lead shrinks to 5 to 10 points; the autoencoder's lead in whole-brain codes shrinks clearly with whole-code tests.
Mine: regions with both checks +9 points (between 4 and 14): HOLDS 40%, SMALLER 45%, DOESN'T HOLD 15% (the added luck of one copy, about 3 points, matters). Whole-brain codes: -8 points, SMALLER 45%, HOLDS 35%. Taking the scanner out moves the leads by less than 4 points; the test moves them more. Whole-code tests help contrastive's whole-brain codes most.
