# Stage 492: what do the 16 region networks add to the new network, and does it stay when T1 and FLAIR have to agree as well?

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`. No training.

**Asked for by Natalia, 31 Dec 2026.** "Can we evaluate the role of the 16parcel models in relation to our new network? I still want to integrate it".

**Approved by Natalia, 31 Dec 2026, 14:48 GMT:** "And do both", on the question whether to (1) compare the parcels with the 2 mm new network, with no training, inside the idle job `burden-s355-recount2`, on the 272 ADNI people and the 1,354 people from the four other studies, and (2) train one 1 mm copy of the new network in one new cluster job, at most 9 hours on one graphics card. **This stage is (1) only;** (2) is stage 493.

## The codes (all saved; seeds 42, 1, 2; trained on ADNI's 1,121 training people)

| | network | scans | numbers a scan | largest move in training |
|---|---|---|---|---|
| **N** | the new network (stages 481, 487), its answers, made as in stages 486 and 487, own sizes kept | 2 mm | 292 | 3 mm |
| **Q** | 16 region networks (stage 305) | 2 mm | 16 x 32 | 6 mm |
| **P** | 16 region networks (stage 330) | 1 mm | 16 x 32 | 3 mm |
| W | one whole-brain network with 256 small matches (stage 421) | 1 mm | 512 | 3 mm |
| U | the usual network (stage 333) | 2 mm | 512 | 3 mm |
| S | as Q, with moves of 3 mm (stage 330; seed 42 only) | 2 mm | 16 x 32 | 3 mm |

P and Q: every region at its own stopping step (lowest loss in people left out), as in stages 421 and 425; the others at step 20,000.

**Q is the like-for-like partner of N: the same 2 mm scans. P has finer scans, so a gain of P that Q does not show can come from the finer scans** (or from the smaller moves, see S).

## Known before writing

272 new ADNI people, seeds 42, 1, 2. Agreement: how well one scan type's code is told from the other's (R2, all numbers alike). Reading: R2 of 253 measures, four kinds alike, both scans.

| | agreement | reading |
|---|---|---|
| U, usual | (.599, .611, .606) | (.268, .265, .265) |
| **N, new network, its answers** | (.641, .639, .643) | (.307, .306, .304) |
| P, regions at 1 mm (421) | ? | (.318, .316, .311) |
| W, small matches at 1 mm (421) | ? | (.332, .328, .330) |
| Q, regions at 2 mm | ? | only on 192 measures (330): .329, P .342, S .334 |

- **Agreement of the regions was never measured this way.** Nearest: stage 305, a code's 20 strongest directions guessed from the other scan: 16 regions joined .796, whole brain .779, a single region .600 (.476 to .715). Stage 421, 64 strongest directions told from two neutral networks' features of the other scan, as a share of what the same features of the same scan tell: 1 mm regions .875 and .848, the usual 1 mm network .878 and .854, small matches .748 and .697. Stage 453: a region's T1 code finds its own person's FLAIR code among 32 in .978 of cases.
- **A reader that learned on one scan type and is used on the other** (T1 to FLAIR, FLAIR to T1; stage 487): N .270 and .295, U .242 and .258. For P, Q and W it was never measured.
- **The numbers that N is asked for, by formula, without a network (E):** agreement .645, reading .308 (stage 481), so N does no better than the formula on these 272 people (stage 493). In other studies E was never read.
- **Finer scans bring N's recipe little:** the numbers asked for read +.009 [.005, .012] more from 1 mm scans than from 2 mm scans, at the same agreement (stage 493, part 1).
- P minus Q on 192 measures: +.013 [.005, .023], of which the closer look at 1 mm +.010 [.002, .017], the smaller moves +.006 [-.002, .014], the fine detail in the scans itself nothing (stage 330).
- P joined with W, reading: +.020 [.014, .026] over W alone (453); +.013 [.006, .018] over two copies of W (454); in the 1,354 people of four other studies +.030 [.026, .034] over two copies of W and +.025 [.023, .028] over two copies of P (466). Agreement was not looked at.
- Those 1,354 people, 146 volumes: U .350, LD .407 (479); P .411, W .402 (425, with an earlier way of choosing the penalty). **N was never read there.**

## How two codes are joined

The two blocks side by side, scan type by scan type. Each block is centred and divided by the root of its total variance over the 1,121 training people, so both weigh the same. Before that every number of P, Q, W, U and S is brought to spread 1, as when these codes are read alone; N's answers keep their own sizes. Then one fixed turn of all numbers (stage 409's), because the scoring brings every number to one spread and would undo the equal weights. Nothing is tuned.

**Fair control:** two copies of the same network, joined the same way (N+N'), because any second code adds something. N' and P' are the next seed: 42 with 1, 1 with 2, 2 with 42.

## Scoring

Stages 481's and 487's programs: the same 272 people, folds, 1,000 draws, reader, 253 measures, agreement and step. Comparisons are made inside a seed and averaged over the three; people and copies are both drawn again. A join is read with its own number of columns; a code alone as before.

**"At the same agreement"**, in every copy and every draw of people: the goal is the higher of the two joins' own agreements. The join that agrees less gets as much of stage 474's step (0, .1, .25, .5, 1, 2 or 4 trips, straight lines in between) as first brings it to the goal; the other one stays as it is. So if N+P already agrees more than N+N', it is N+N' that gets the step. **OUT OF REACH** if four trips are not enough with everybody counted once, or in more than 1 draw in 100.

**"The other scan type's reader":** the reader learns on one scan type's codes and is then used on the other's, for people left out of its learning; mean of both directions. It can do so because every network here was trained to let number j mean the same for T1 and FLAIR. Detail that only one scan type shows can't help it.

**The words,** for the first minus the second:
- **ADDS:** at least .015 more, interval above 0, more in all three copies.
- **NOTHING TO ADD:** less than .015 more, and the interval's top below .015 too.
- **CAN'T TELL:** anything else.

**Questions 2 and 4 have two halves, both at the same agreement, on the same codes:** (i) the usual reader, with the words above; (ii) the other scan type's reader. (ii) is **SEEN** if it is at least .0075 (half the line), its interval above 0 and all three copies more; **NOT SEEN** if it is less than .0075 and the interval's top is below .015; else CAN'T TELL. **ADDS needs (i) ADDS and (ii) SEEN.** If (ii) is NOT SEEN the word is NOTHING TO ADD, whatever (i) says. If (ii) can't tell, ADDS becomes CAN'T TELL.

**Why (ii) is there** (added after the first rehearsal, before any real number): in a made-up world where all that the regions add is specific to one scan type, N+P still read .206 more than N+N' at the same agreement. The step makes such detail quieter, but the reader hears it all the same. So "more at the same agreement" doesn't show that the added detail is shared. (ii) does: there it was .08 lower. Real codes behave the same way (stage 487, as they are): LD, with its hand-made fine detail, reads .015 more than N with both scans, but .010 less by (ii), and its two scan types agree .346 against .641. **Why half the line:** (ii) also loses by detail that only one scan type shows; where half of the added detail was shared, it saw +.08 of +.20. Above 0 alone would be too little: where the regions added nothing but a less noisy code, (ii) was still +.007 [.006, .008].

## Questions, part A (272 ADNI people)

**1. The regions by themselves** (no word): agreement, reading and the other scan type's reader for P and Q, beside N and U.

**2. Main: what do the regions add when the scans have to agree as well?** Both halves.
- **2a. Like for like, 2 mm: N+Q minus N+N'.**
- **2b. The main number, 1 mm: N+P minus N+N'.**
- 2c. N+P minus N+Q: only this can show that the finer regions add more than the coarser ones. "2b adds and 2a doesn't" alone does not show it.

**3. The same without the step:** N+P minus N+N' and N+Q minus N+N' as they are (usual reader), with the agreement and the other scan type's reader beside it.

**4. The other way round:** N+P minus P+P', both halves. Does the new network add something to the regions?

**What follows** (the first line that fits):

| if | then |
|---|---|
| 2b ADDS | **PARCELS ADD SHARED DETAIL, TRAIN ONE NETWORK WITH IT** |
| 2b NOTHING TO ADD, 3 (P) ADDS, 2a not ADDS | **PARCELS ADD, BUT NOT WHERE THE SCANS AGREE** |
| 2b and 3 (P) NOTHING TO ADD, 2a not ADDS | **NOTHING TO ADD** |
| anything else, also if only the 2 mm regions add | **CAN'T TELL** |

**None of these words starts a training.** Natalia sees the result first and decides.

Only in the first case, where it comes from: 2a ADDS: **THE REGIONS ADD AT 2 MM TOO**. 2a NOTHING TO ADD and 2c ADDS: **NOT SEEN AT 2 MM: IT CAN BE THE FINER SCANS** (then a 1 mm copy of the new network would be the fairer partner for P; there is none so far). Else **REGIONS OR FINER SCANS: CAN'T TELL**.

## Questions, part B (1,354 people of SABRE, EPAD, PREVENT-AD and POPPY; 146 volumes)

A job of its own; part A does not wait for it. N's codes for these people are made on processors from the saved weights and the 2 mm scans that stage 479 used. The answers and joins use the means, spreads and weights of ADNI's training people. Reader: stages 463's and 479's (each study's mean taken out, five folds, 1,000 draws of people inside their study and of the copies).

**5. Does the new network hold there? N minus U.** Stage 479's words. **HOLDS:** at least .015, interval above 0, all three copies ahead. **HOLDS, BUT SMALL:** the same below .015. **DOES NOT HOLD:** the interval's top is below .015. Else **CAN'T TELL**.

**6. Do the 1 mm regions add there? N+P minus N+N', as they are.** The words of part A. (No codes of the 2 mm regions exist for these people.)

The paper may say "in four other studies" of the new network only if 5 HOLDS, and of the regions' addition only if both 3 (P) and 6 say ADDS.

## Described

Part A: W in place of P; S in place of Q (seed 42, people only); U+P against N+P; own parts; the faintest third; the kinds of measures; 12 medial temporal measures; hippocampus; T1 alone and FLAIR alone (as they are); 64 strongest directions; agreement and reading along the whole step.
Part B: **E, the numbers that N is asked for, made by formula from the same 2 mm scans: its agreement and reading beside N and U, and N minus E with its interval** (no word, no effect on what follows; added by the coordinator before freezing, because of stage 493); agreement inside the studies; T1 alone, FLAIR alone; each study; the two kinds of volumes and the main structures; N+P against P+P'; P against N.

## Gates (if one fails, nothing is read until it is explained)

1. Programs and input files are the ones whose checksums are frozen.
2. Every file holds the same 1,552 people in the same order, by id, and other numbers for T1 than for FLAIR; no network twice in a join. The people whom N finds alike are alike in every other code, more than in 100 random orders (this finds rows exchanged under the right names).
3. What was scored before comes back in every draw, within .0001: N and U as in stages 486 and 487 (also with the other scan type's reader), P and W as in stage 421. The answers made here are the saved ones (within a millionth of a number's spread). **Q was never read on these 253 measures, so only gates 1 and 2 cover it.**
4. A second program, which makes the answers and joins by itself, agrees within .002 in every value and interval and in every word.
5. Part B: stage 463's checks of the export. Among them: ADNI's 156 test people get their saved codes back within .001 of a number's spread. This limit is the one used on graphics cards and is fixed for processors beforehand; the difference between processor and card is far below it (`NOTES.md`). Nobody from ADNI is among the 1,354; scans are scaled as ADNI's. Then: each code's numbers are in ADNI's order (they go together among the new people as among ADNI's; stage 425 also checked the regions' order number by number); U gives stage 460's readings again within .001; people exchanged inside their study read between -.05 and .01.
6. E: 20 of ADNI's training people, made here the same way, get the numbers that stage 481 saved (every number at r .99 or more, after the fixed turn). If this fails, E is left out and the rest goes on.

## Plain explanations, named before the results

1. **Another recipe, not regions.** N and N' learned the same task and err alike; P learned another one. If W in place of P adds as much, it is not the regions.
2. **More numbers.** N+P has 804 a scan, N+N' 584. That can help without more anatomy.
3. **Finer scans or smaller moves,** if P adds and Q does not.
4. The step chooses its penalties on new people's pairs (without labels). That favours whichever join gets it, most likely the one with regions.
5. What T1 and FLAIR share can also be the scanner or the head's position. Agreement is about the scan type only.
6. The 272 people have judged many stages, and N's recipe was chosen on them. Part B's people chose nothing, but have been read in several stages.
7. The three pairs are not independent: each copy of N is in several joins. All three must agree for ADDS.
8. The other scan type's reader is strict: detail that only one scan type shows also disturbs it. A code that brings both sorts can lose there although some of its detail is shared. NOT SEEN means "no gain for a reader that has to work on both scan types", not "nothing shared".
9. A gain here comes from networks trained apart. It does not show that one network can hold it (`integrate.md`).

**Expected (the coordinator's, written before freezing, no number of this stage seen):**
1. P agrees about as the usual network does (.58 to .66), Q the same; Q reads .30 to .31.
2b. ADDS 60% ((i) about +.025, 80%; (ii) SEEN 70%), CAN'T TELL 25%, NOTHING TO ADD 15%. 2a. ADDS 45%, smaller than 2b (80%). 2c. NOTHING TO ADD 60%, ADDS 10%.
3. N+P as they are ADDS 80%, with agreement within .02 of N+N' (70%).
4. ADDS 45%. W in place of P adds at least as much as P (65%): then it is not the regions as such.
5. HOLDS 85%, N between .38 and .40. 6. ADDS 80%.
E in other studies: reads within .01 of N (60%); N agrees better than E there (60%).

**Not tested here:** one network that learns both; whether what the regions add in the four other studies is shared; the new network at 1 mm (stage 493); the same agreement in the four other studies; bias, graphs, rescans and the implanted factor for the joins; another draw of the random filters.
