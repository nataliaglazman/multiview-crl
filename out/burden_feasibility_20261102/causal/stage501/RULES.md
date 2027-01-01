# Stage 501 — Is the new network steadier than the formula it is asked with?

Written on 31 Dec 2026, before any number of the formula on a repeat scan existed. The day and hour of the freeze are in `frozen_at.txt`.

**Asked for by Natalia, 31 Dec 2026, 19:15 GMT.** "Yes run all three plus the 1mm networks", on a question whose third part was "the formula against the new network on the repeat scans on this PC, which means copying the formula's file (only weights and group averages) from the cluster". No training, lab PC, processors only.

## Why

The new network (481, copies in 487) is trained to say 292 numbers that a fixed formula works out from the same scan. So far the formula does as well without any network: T1 and FLAIR agree as well (.645, network .641), the 253 FreeSurfer measures are read as well (.308, network .306), also in four other studies (492), and the graphs are as good (496). One place is left where the network could be worth its training: **two scans of one person should give the same numbers, whatever the scanner and however still the person lies.**

Agreement and reading are the same for both. So if the network is steadier, that can't come from holding less, as far as these measures can see it.

## What is compared

| | what | copies |
|---|---|---|
| **N** | the new network's 292 answers (stage 486's way) | three (seeds 42, 1, 2) |
| its code | the 512 numbers before the answers, described | three |
| U | the usual network (333), described | one, as in 486 |
| **E** | the formula's 292 numbers (`adni/stage481/asked_B.npz`: weights and group averages, no row a person) | one set |

**The formula, exactly.** A 2 mm scan, 0 outside the file's brain. Twelve random 3×3×3 filters, four at each spacing: neighbouring voxels; every second voxel, after a blur of .7 voxels; every third, after a blur of 1.4. The sign of what comes out is dropped. These twelve maps and the brightness itself are averaged nearby inside the brain (Gaussian, 2.5 voxels) and read at every second voxel. Each raw number: less the training people's average, over their spread, cut at five spreads, less the file's middle. Then the file's fixed sums give 292 numbers a scan type. They keep their own sizes and get the study's fixed turn (seed 398), as in stage 492 part B; N's answers get the same turn.

**Scans:** those of stages 484 and 486, the same files for all. 20 volunteers on six scanners each, nine of them with six visits on one scanner (ON-Harmony, T1 and FLAIR). 147 volunteers lying still and moving strongly, 141 of them also moving slightly (MR-ART, T1 only). For the distance between two people: the 272 ADNI people whom no network was trained on.

**How far two scans of one person lie apart** (stage 484's measure): half the mean squared distance, each number over its variance in the 272, averaged over the numbers, over all pairs of a volunteer's scans, and over T1 and FLAIR. 0: the same numbers. 1: as far apart as two different people. Two other scalings check it: sizes kept (summed squared distance over twice the summed variance), and over the distance between different volunteers on the same scanner. N is the mean of its three copies, volunteer by volunteer. Intervals: stage 484's 5,000 draws of volunteers, the same volunteers for both.

## The question

**Does the network move less than the formula (1) for another scanner and (2) for strong movement?** The difference is N minus E.

**The line:** .010 for another scanner, .014 for strong movement. That is a tenth of what the network itself moves (.096 and .135, stage 486).
- It is more than the network differs from itself: two copies are up to .003 apart for another scanner and up to .008 for strong movement, and four of the six intervals lie off 0 (`gates.json`). By stage 486's words alone, one copy of the same network would be "steadier" than another. With this stage's words all three pairs of copies come out AS STEADY, and the network against its code and against the usual network LOWER.
- It is far below what this study has called steadier: N against the usual network −.058 and −.103, N against its own code −.037 and −.044.
- It can be reached: the intervals of those comparisons reach .002 to .005 to each side for the network against itself and against its code.

In figures: the three copies move .097 and .132 on average. LOWER needs a formula that moves .107 and .146 or more, HIGHER one at .087 and .118 or less.

| word | when |
|---|---|
| **LOWER** (the network moves less) | the difference is at least the line, the whole interval is below 0, and both other scalings and each of the three copies point the same way |
| **HIGHER** | the same the other way round |
| **AS STEADY** | the whole interval lies within the line on both sides of 0, and so does each copy; in both other scalings the difference is at most a tenth of what the network itself moves there |
| **UNRESOLVED** | anything else |

New against stage 486's words: a difference below the line is never LOWER or HIGHER, however certain it is. Stage 486's own word is printed beside each.

| another scanner, strong movement | outcome | what it means for the paper |
|---|---|---|
| both LOWER | **THE NETWORK IS STEADIER** | the first thing that the training adds to the formula |
| both AS STEADY | **THE FORMULA IS AS STEADY** | nothing measured so far needs the network; the formula is the simpler method |
| both HIGHER | **THE FORMULA IS STEADIER** | the same, and the training costs something |
| one LOWER or one HIGHER, the other AS STEADY or UNRESOLVED | **... IN PART** | said for that change only |
| one LOWER, one HIGHER | **MIXED** | both are said |
| anything else | **CAN'T TELL** | no claim either way |

## Described only, no claim

- Another visit on the same scanner (9 volunteers, line .004) and slight movement (141, line .008), with the same words; the extra that comes with another scanner in the same nine.
- A small change of contrast in the 272 (stage 484's): how far it moves the numbers and how well it can be told from them.
- **Which numbers move most:** before the fixed turn, where number 1 is the strongest shared pattern, in four groups (1 to 10, 11 to 50, 51 to 150, 151 to 292): how far they move, their share of all movement and of the variance between people, and whether the same numbers move in both.
- What the answers miss of the formula's numbers, in the 272 and in the volunteers' scans. How many raw numbers the formula cuts at five spreads.
- N's code and the usual network against the formula.

## Gates (if one fails, nothing is read until it is explained)

1. The usual network, the new one and its answers give stage 486's table and differences within .0001. **Passed: 3e-7.**
2. In the 272, from the scans on this PC, the copied formula gives agreement .645 and reading .308, and the three copies give stage 487's values, all within .002. **Passed: within .0002.** The files are the cluster's by checksum.
3. The answers miss as much of the formula's numbers made here as the training said (T1 .127, FLAIR .110), within .03. So the two are in the same order, turn and size. **Passed: .136 and .126.**
4. Nothing of the formula on a repeat scan, or on a scan of changed contrast, before the freeze: both programs refuse it. The run gives the networks' numbers of `gates.json` again.
5. A second program, which shares no code with the first or with stages 476, 484 and 486, makes all numbers again from the scans: every distance and interval within .0005, the groups of numbers within .003, every word the same.

## Plain explanations, named before the results

If the network moves less:
1. **It was trained on moved scans.** Each scan was shifted by up to 3 mm and turned by up to 3 degrees, T1 and FLAIR differently, and the two still had to match. The formula reads fixed places and never saw a moved scan. Two scans of one person never lie exactly alike, so a gain can be about where the head lies and not about the scanner. (Against it: the numbers that the network was asked for followed every move.)
2. **It leaves out an eighth of what it is asked** (gate 3). If that part is mostly what changes from scan to scan, the network is steadier because it says less, even though agreement and reading don't show it.
3. The network is three copies, the formula one draw of twelve filters. Another draw could move more or less.

If they move alike, or the formula less:

4. The network is asked for exactly these numbers, so moving alike is the plain expectation.
5. The formula averages nearby and cuts at five spreads. If many raw numbers of the volunteers' scans are cut, it can't follow the change.

Either way:

6. Few people: 20 volunteers for the scanners, nine for repeat visits, one study each. Another scanner also means another day. Movement is T1 only and was made on purpose.
7. The distance between two people is taken in ADNI, who are older than most volunteers. It is the same for both; the third scaling checks it.

## Expected

Written by session c307db05 on 31 Dec 2026, before any number of the formula on a repeat scan. The network's own numbers were known (.096 and .135).

- **The formula moves a little more than the network:** about .110 for another scanner and .150 for strong movement. What the network leaves out (an eighth) should change more from scan to scan than what it says.
- **Another scanner:** LOWER 50%, AS STEADY 20%, UNRESOLVED 22%, HIGHER 8%.
- **Strong movement:** LOWER 45%, AS STEADY 12%, UNRESOLVED 28%, HIGHER 15%. Movement adds edges all over the scan, which the formula counts and the network never saw.
- **Outcome:** THE NETWORK IS STEADIER 35%, STEADIER IN PART 25%, CAN'T TELL 17%, THE FORMULA IS AS STEADY 10%, THE FORMULA IS STEADIER (also in part) 11%, MIXED 2%.

## Not tested here

Another draw of the filters, the formula averaged over small moves, 1 mm, other repeat studies, whether readings (and not only the numbers) are steadier, and any training.
