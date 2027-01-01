# Stage 494: why does alignment cost graph score?

Written 31 Dec 2026, before any number of this stage. Time and checksums: `frozen_at.txt`, `frozen.sha256`.
**Asked:** Natalia, 31 Dec 2026: "Can we explain the alignment vs graph accuracy trade off". Lab PC, networks already on it, no training, no cluster, nothing copied. Codes in this PC's memory only, deleted after the reading.

## The explanation that is tested

The reading of a brain measure has two parts: its **general pattern** (what the other six measures of the graph can tell about it: head size, overall shrinkage) and its **own part** (the rest).
1. T1 and FLAIR match less on the own parts, so alignment turns them down more.
2. The graph finds a link of a measure through its own part, so it loses there.

## Known before

LD, projected (stage 489), three copies: F1 .669 before the alignment, .640 after one trip, .582 after two (-.087 [-.130, -.044]). One trip takes 11% of the own parts' R2 and 6% of the whole measures'. Usual network .584, new network's code .657, its answers .639 (stage 491). Over 13 versions of these networks F1 goes with own parts read (r .98) and with whole measures read (r .97), not with agreement (r -.45): so which part it hangs on is open.

## Tests, three copies each, the 272 people no network saw

**1. Do T1 and FLAIR match less on own parts?** LD projected, before the alignment. Each of the seven measures is read from T1's code alone and from FLAIR's alone; correlation between the two readings, for the general pattern and for the own part, mean of the seven. **MATCH LESS:** own parts at least .10 lower, 95% interval below 0, in every copy. **NOT LESS:** the interval stays above -.10. Else **CAN'T TELL**.

**2. What costs the graph?** (main) The readings before the alignment and after two trips are cut into the two parts and put together in all four ways; stage 331's test gives each its F1. Loss = F1 before - after. Own parts' share: the loss when only the own parts are exchanged, mean over both general patterns. General pattern's share: the mirror image. The two add up to the loss.
**OWN PARTS:** their share is above 0 and above the general pattern's (both 95% intervals). **GENERAL PATTERN:** the mirror image. **BOTH:** each above 0, neither clearly larger. Else **CAN'T TELL**.

**3. What does the new network gain over the usual one?** The same words for its code against the usual network's (gain .073).

**In one line.** 1 MATCH LESS and 2 OWN PARTS: "explained: T1 and FLAIR match less on what a region has of its own, alignment turns that down, and the graph lives on it". 2 OWN PARTS alone: "the graph loses with the regions' own parts; why alignment takes them is open". 2 GENERAL PATTERN or BOTH: "the explanation is wrong or only half of it". Else: "not explained".

**Described, no words:** one trip and the new network's answers against its code, cut the same way, without intervals; how much of each part's R2 every version keeps; own parts read from T1 alone and FLAIR alone; graphs with the general pattern only and with other people's own parts.

## Gates; if one fails, nothing is read until it is explained

1. The six versions as they are give the known F1, own parts and whole measures (stages 489 and 491) within .002, every copy.
2. A second program (own projection, trips, own parts; second reader and PC) gives the F1 of all eight mixtures of tests 2 and 3 for copy 42 within .002, and the match of test 1 for copy 42 within .005; own formulas give the same words.
3. No subject ID and no list as long as a group of people in anything kept.

## Expected (mine)

1: MATCH LESS (85%). 2: OWN PARTS (65%), BOTH (20%). 3: OWN PARTS (60%).

## What it can't show

PC asks whether a reading tells something that the other readings don't, so own parts matter by its design; the test says how much, and whether the general pattern matters too. Own part means "beyond these six measures", not "only this region". Two trips are more than the draft uses (one); one trip's loss is too small to cut in two (-.029 [-.065, .007]).
