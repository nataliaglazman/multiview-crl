# Stage 499: do the 16 region networks still add to the new network in four other studies, when T1 and FLAIR have to agree as well?

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`. No training and no export: the codes, joins and people are those of stage 492.

**Approved by Natalia, 31 Dec 2026, 19:15 GMT:** "Yes run all three plus the 1mm networks", on the question whether to run (1) the new network joined with the parcels in the four other studies at the same agreement, (2) the region-by-region task by formula, both inside the idle job `burden-s355-recount2`, and (3) the formula against the new network on repeat scans on the lab PC. **This stage is (1) only.**

**Why.** On 272 ADNI people the regions add detail that both scan types show: at the same agreement +.019 [.011, .027] with the usual reader and +.025 [.017, .033] with the other scan type's reader (stage 492, question 2b). In the four other studies the join was read only as it is: +.052, but its T1 and FLAIR agreed .091 less.

## The codes (seeds 42, 1, 2; trained on ADNI's 1,121 training people)

| | | numbers a scan |
|---|---|---|
| **N** | the new network (stages 481, 487), its answers, 2 mm scans | 292 |
| **P** | 16 region networks (stage 330), 1 mm scans | 512 |
| **N+P** | both side by side at equal weight, then one fixed turn (stage 492) | 804 |
| **N+N'** | two copies of N joined the same way: the fair control, because any second code adds something | 584 |
| U | the usual network (stage 333), 2 mm scans | 512 |
| E | the numbers that N is asked for, by formula, no network; one set | 292 |

## Known before writing

The 1,354 people (SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 65), 146 volumes, codes as they are (stage 492, part B). Agreement: how well one scan type's code is told from the other's, inside the studies. Reading: R2 of the volumes, both kinds alike, both scans.

| | agreement | reading |
|---|---|---|
| U, usual network | .646 | .350 |
| **N**, new network | .673 | .377 |
| **N+N'**, two copies | .676 | .381 |
| P, regions | .504 | .411 |
| **N+P** | .585 | .433 |
| E, by formula | .675 | .380 |

So it is N+P that needs the step, by .09. On ADNI N+P went from .483 to .644 with about two thirds of a trip, and read .326 of its .333 after it. The other scan type's reader was never used in these four studies.

## The step

Stage 492's own, made without labels: straight lines from T1's numbers to FLAIR's and back. One trip is there and back. What the other scan type can't tell becomes quieter; what both show stays. Strengths: 0, .1, .25, .5, 1, 2, 4 trips.

- **It is learned on ADNI only.** The lines come from the T1 and FLAIR codes of the 1,121 training people. How strongly each line is held back is what guesses best the 431 ADNI people that no network was trained on (the 272 of stage 492 and 159 others). No volume, no age, no diagnosis.
- **It is then one fixed matrix** for each scan type and copy, and is used unchanged on the 1,354 people. Nothing about them goes into it. Each study's mean is taken out afterwards, as in part B.
- Against stage 492: there the lines came from the 710 training people with measures, and how far they are held back from four fifths of the 272 at a time. That was chosen on the same sort of people as were judged, which favours the join that gets the step. That is no longer so here.

## The other scan type's reader: what was wrong, and what changes against stage 492

It learns on one scan type's codes and is used on the other's, for people left out of its learning. It is half (ii) of the main question, because only detail that both scan types show can help it.

**What was wrong. It was found in made-up data only, while this stage was prepared.** Like the usual reader, it chose its settings (how strongly it is held back) by how well it reads left-out people from the SAME scan type. After a step that is the wrong test. The step makes many directions very quiet, and not quite the same ones in T1 and in FLAIR. A reader that turns quiet directions up does well inside one scan type, and then hears the loud things that lie there in the other. In made-up data at the study's size, where all that the regions add is shared, it said +.10 for the codes as they are and -1.65 after the step. The rules would have said NOTHING TO ADD. Stage 492's own numbers show the same for N+N' at 2 and 4 trips (-.04 and -1.98). None of its words used them.

**What changes is one thing: every volume's settings are now chosen for the job this reader has.** Each fitting person is left out once and read from the OTHER scan type's code; the settings that do this best are taken. The reader itself (a straight line, then a curve on what is left), the list of settings, the people left out, the lines and the words are stage 492's. The rule is the same for every code. **Half (i), the usual reader, is not changed:** it reads each scan type in its own numbers, so the fault doesn't touch it.

**How it was chosen.** The coordinator fixed the order before the comparison: (a) this change; (b) half (ii) on the codes as they are, without a step; (c) FLAIR's code written in T1's numbers. The first that gives the right word in the made-up worlds is taken. (a) does. N+P minus N+N' at the same agreement, made-up codes at the study's size that agree about as the real ones do, one copy; each cell: the usual reader; the other scan type's reader with the new settings; the same with stage 492's settings:

| scanners of the four studies | all that the regions add is shared | one scan type alone shows it | the regions add nothing |
|---|---|---|---|
| as on ADNI | +.019; **+.040**; -1.65 | +.004; **-.005**; -.007 | -.008; **-.006**; -.006 |
| T1 and FLAIR share more | +.031; **+.061**; -1.10 | -.003; **-.006**; -.006 | -.009; **-.007**; -.008 |
| each one's own part looks different | +.095; **+.075**; +.065 | +.011; **-.006**; -.010 | -.008; **-.007**; -.007 |
| more of its own in each | +.027; **+.024**; -.124 | +.008; **-.007**; -.007 | -.013; **-.008**; -.005 |
| they share other details | +.010; **+.012**; +.004 | +.008; **-.007**; -.014 | -.009; **-.006**; -.007 |
| they share much less | +.005; **+.003**; +.001 | +.008; **-.001**; -.009 | -.003; **-.003**; -.003 |

- **The changed reader reaches its line (.0075) where the added detail is shared, and never where it is not.** The last row is the exception, but there T1 and FLAIR share too little for the usual reader too, and the known numbers rule that world out (agreement .23; the real one is .676).
- **The usual reader needs no change:** it never breaks, and never gains where nothing is added. It is mostly above 0 where one scan type alone shows the detail; that was known, and is why there is a half (ii). In the fifth row it stays under its line (.015): little is added there to begin with (+.030 as they are; the real codes +.052). So a small shared gain can end as CAN'T TELL or NOTHING TO ADD.
- Where half of the added detail is shared, the changed reader often misses it (-.000 to +.024). So NOT SEEN doesn't mean that nothing is shared.
- A second set of made-up codes, in which the step costs far more reading than on ADNI, gave the same: shared +.029 to +.140 (last row +.003), else -.014 to -.057. **(b) fails there:** on the codes as they are, with more of its own in each scan type, stage 492's settings said -.006 where all is shared and +.087 where nothing is added.
- **A set that is not in the table** (added by the coordinator when reviewing, before the freeze; `made_up/fix3.log`, "mild"). It was made first and dropped, because there the regions add only about +.02 as they are and the step costs most of it (on ADNI it costs .007 of .026). In it the changed reader reached its line in one of the six kinds of scanners where all is shared (-.016 to +.021), and never where it is not (all below 0). The first small rehearsal was such a world too: +.003 and +.005 at the same agreement, NOTHING TO ADD, although shared detail had been planted. **So NOTHING TO ADD can hide a small shared gain; it never shows that nothing is shared.**
- **Which step.** One learned from the 431 people alone gave the same words (first row: +.034 and +.033). Stage 492's own is taken because it changes less.

**No number of the four studies was used for this,** only the group numbers under "Known before writing", to make the made-up codes like the real ones.

## Questions

**1. Main. N+P minus N+N' at the same agreement,** as in stage 492's question 2. In every copy and every draw of people the goal is the higher of the two joins' own agreements in the four studies; the join that agrees less gets as much of ADNI's step as first brings it there (straight lines between the strengths), the other stays as it is. Two halves, on the same codes:

- (i) **The usual reader.** ADDS: at least .015 more, interval above 0, more in all three copies. NOTHING TO ADD: less than .015 more and the interval's top below .015. Else CAN'T TELL. OUT OF REACH if four trips are not enough with everybody counted once, or in more than 1 draw in 100.
- (ii) **The other scan type's reader,** changed as above; mean of both directions. SEEN: at least .0075 more, interval above 0, more in all three copies. NOT SEEN: less than .0075 and the interval's top below .015. Else CAN'T TELL.

**ADDS needs (i) ADDS and (ii) SEEN.** If (ii) is NOT SEEN the word is NOTHING TO ADD; if (ii) can't tell, ADDS becomes CAN'T TELL. (i) alone can't show that detail is shared: the step makes one scan type's own detail quieter, and the usual reader hears it all the same (stage 492's rules).

**2. N+P minus N alone,** the same two halves and words.

**3. The finished system: N+P with one fixed strength, chosen on ADNI alone.** The 431 people in five parts: how far the step is held back and the line between the scan types from four, agreement judged on the fifth. The strength is the first at which N+P (mean of the copies) agrees as well as N+N' does as it is; one number for all copies, two decimals; four trips if that is not enough. It is then used unchanged in the four studies.

- **Does it keep the agreement of N+N' there?** **KEEPS THE AGREEMENT:** the interval's lower end is above -.015. **LOSES AGREEMENT:** the interval's top is below -.015. Else **CAN'T TELL**.
- **Why .015:** two copies of the new network agree .030 better there than the usual network (.676 against .646). That lead is what the new network is for. A system that loses less than half of it still agrees clearly better than the usual network. (Stage 487's line, .03, would allow the whole lead to go.)
- In made-up data the fixed strength kept the agreement with all six kinds of scanners (from .003 below N+N' to .14 above).
- **Its reading against N+N'** gets the two halves and words of question 1. Beside it, without words: N, N+N', P, U, E and N+P as it is.

**What follows** (the first line that fits):

| if | then |
|---|---|
| 1 ADDS, and the finished system KEEPS THE AGREEMENT and ADDS | **THE PARCELS ADD SHARED DETAIL IN FOUR OTHER STUDIES TOO, AND ONE FIXED STEP IS ENOUGH** |
| 1 ADDS | **THE PARCELS ADD SHARED DETAIL IN FOUR OTHER STUDIES TOO** |
| 1 NOTHING TO ADD | **NOT SHOWN IN FOUR OTHER STUDIES**: the paper says that the join reads more there as it is, and that its scans agree less |
| anything else | **CAN'T TELL** |

None of these words starts a training.

## Described (no word, no effect on what follows)

The two kinds of volumes and the main structures; each study by itself; T1 to FLAIR and FLAIR to T1; agreement and both readings along the whole step; the strength's curve on ADNI's 431; N+P as it is against N+N' and N, now with the other scan type's reader too.

## Gates (if one fails, nothing is read until it is explained)

1. Programs and the 60 input files are the ones whose checksums are frozen; stage 492's programs are unchanged.
2. **First, on ADNI's 272 people, before anything of the four studies is opened:** N+P minus N+N' at the same agreement, with stage 492's folds and step. The changed reader has to say SEEN again (stage 492: +.025 [.017, .033]), and every code's agreement has to be stage 492's within .0001. If not, the job stops and prints only that.
3. Part B's agreement and reading come back within .0001 for all 16 codes, in every draw, every group of volumes and every study; the same people, folds, draws and volumes.
4. After the fixed step, N+P of people exchanged inside their study reads between -.05 and .01 with both readers.
5. A second program, which makes answers, joins, steps and readers again from the networks' own files, agrees within .002 in every value and interval that has a word (gate 2's too), within .01 trips on the strength, and in every word. P, U and E have no word and are read by the first program only; their agreement and usual reading are part B's (gate 3).
6. Left-out errors are finite, their denominators above 0, and the study means that are left below 1e-9.

## Plain explanations, named before the results

1. **ADNI's step may not fit other scanners.** Then N+P needs far more than ADNI's two thirds of a trip, or doesn't get there. In made-up data with five kinds of other scanners it always got there, with .1 to .8 trips.
2. **The step has a price.** It also makes shared but faint detail quieter. NOTHING TO ADD at the same agreement can mean that the added detail is not worth that price, not that nothing is shared.
3. **More numbers.** N+P has 804 a scan, N+N' 584, N 292.
4. **Another recipe, or finer scans, not regions.** On ADNI a whole-brain 1 mm network added as much for the usual reader (stage 492, W). W is not read here.
5. The other scan type's reader is strict: detail that only one scan type shows disturbs it. NOT SEEN means "no gain for a reader that has to work on both scan types".
6. What T1 and FLAIR share can also be the scanner or the head's position; only the studies' means are out. Agreement is about the scan type.
7. These 1,354 people have been read in several stages, and part B already showed that N+P reads more there as it is. They chose nothing, neither a network nor this step.
8. 275 of the 431 people chose where each region network stopped training (stage 305); 156 chose nothing.
9. Half (ii) is no longer quite stage 492's. Gate 2 gives ADNI's number with the changed reader; the two may be compared, the old one and this stage's may not.

**Expected (the coordinator's, written before freezing, no number of this stage seen):**

- Gate 2, the changed reader on ADNI: SEEN 92% (about +.025).
- Trips needed in the four studies: .3 to .6, a little less than on ADNI, because the gap in agreement is smaller (.09 against .16).
- **1.** At the same agreement the usual reader +.040: ADDS 92%. The other scan type's reader +.030: SEEN 86%. Both together ADDS 83%, CAN'T TELL 11%, NOTHING TO ADD 4%, OUT OF REACH 2%.
- **2.** Over N alone about .004 more: ADDS 84%.
- **3.** About .65 trips chosen on ADNI. Agreement in the four studies .70, above N+N': KEEPS 87%. Reading +.035: ADDS 80%.
- **What follows:** AND ONE FIXED STEP IS ENOUGH 72%, the parcels add shared detail there too 11%, CAN'T TELL 13%, NOT SHOWN 4%.
- What would surprise me most: a gain for the usual reader that the other scan type's reader doesn't see. Then the regions' gain in the four studies would lie in what one scan type shows alone.


**Not tested here:** the new network at 1 mm; one network that learns both; W in place of P; bias, graphs, rescans or the implanted factor for the finished system; a step learned from more people or from other studies.
