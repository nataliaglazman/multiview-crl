# Stage 504: do the 16 region networks still add when the whole-brain network sees the same 1 mm scans?

Written 1 Jan 2027, before any number of this stage was made. The time of freezing is in `frozen_at.txt`. **No training.** One export without a graphics card: the codes of the three finished 1 mm networks for the people of four other studies.

**Approved by Natalia, 1 Jan 2027, about 06:38 GMT:** "Sure", to "Do you want me to join the three 1 mm copies with the 16 parcels and compare them, on ADNI and the four other studies, inside your idle cluster job `burden-s355-recount2`?" (said before it: no training, no graphics card). Shortly after: "I feel like 1mm should be better than it is". Question 4 and the split by kind of measure are there for that.

**Why.** The regions add detail to the 2 mm network that T1 and FLAIR both show (stage 492: ADNI; stage 499: four other studies). But the regions saw 1 mm scans and that network 2 mm scans. So it stayed open whether a whole-brain network on the same 1 mm scans makes them unnecessary.

## The codes (seeds 42, 1, 2; all trained on ADNI's 1,121 training people)

| | | scans | numbers a scan |
|---|---|---|---|
| **M** | the new network at 1 mm (stage 493, part 2), its answers | 1 mm | 356 |
| N | the new network at 2 mm (stages 481, 487), its answers | 2 mm | 292 |
| **P** | 16 region networks (stage 330) | 1 mm | 512 |
| **C** | the usual network, whole brain (stage 276): the same loss, scans and random moves as P | 1 mm | 512 |
| **W** | the usual match plus 256 small matches, whole brain (stage 421): the contrastive whole-brain 1 mm network that reads most | 1 mm | 512 |
| B | the regions trained on 1 mm scans blurred to 2 mm detail (stage 330); seed 42 and ADNI only | blurred | 512 |

**M+P, M+M', M+C, M+W:** two codes side by side at equal weight, then one fixed turn (stage 492). M+M' is M with its next seed: the fair control, because any second code adds something.

## Known before writing (agreement, reading)

| | ADNI, 272 people, 253 measures | four studies, 1,354 people, 146 volumes |
|---|---|---|
| M | .641, .316 | not known |
| N | .641, .306 | .673, .377 |
| N+N' | .644, .307 | .676, .381 |
| P | .378, .315 | .504, .411 |
| N+P | .483, .333 | .585, .433 |
| C | .639, .269 | not known, .346 |
| W | .474, .330 | not known, .402 |
| finished system, N+P after one fixed step of .65 trips | not read | .697, .417 |

- N+P minus N+N' at the same agreement: ADNI +.019 [.011, .027], the other scan type's reader +.024 [.016, .032]; four studies +.041 [.037, .044] and +.053 [.050, .056].
- W in place of P beside N, on ADNI: +.027 [.021, .034], the other scan type's reader +.016 (stage 492, described).
- M minus N at the same agreement on ADNI: +.011 [.006, .015], NOT MORE (stage 493).
- The regions on blurred scans read as much as on sharp ones: .344 and .345 (stage 330, one copy, by themselves). So sharp detail as such is already an unlikely reason for what the regions add.

## How codes are compared

As in stages 492 and 499, with their programs unchanged.

- **At the same agreement.** In every copy and every draw of people the goal is the higher of the two codes' own agreements. The one that agrees less gets as much of the step as first brings it there; the other stays as it is. The step (straight lines from T1's numbers to FLAIR's and back, no labels) has strengths 0, .1, .25, .5, 1, 2, 4 trips. For the four studies it is learned on ADNI alone, for ADNI's 272 people inside stage 492's folds.
- **(i) The usual reader.** ADDS: at least .015 more, interval above 0, more in all three copies. NOTHING TO ADD: less than .015 more and the interval's top below .015. Else CAN'T TELL. OUT OF REACH if four trips are not enough.
- **(ii) The other scan type's reader,** as changed in stage 499: it learns on one scan type and is used on the other, so only detail that both show helps it. SEEN: at least .0075 more, interval above 0, more in all three copies. NOT SEEN: less than .0075 and the interval's top below .015. Else CAN'T TELL.
- **ADDS needs (i) ADDS and (ii) SEEN.** If (ii) is NOT SEEN the word is NOTHING TO ADD; if (ii) can't tell, ADDS becomes CAN'T TELL.

## Questions

**1. Main. Do the regions still add beside the 1 mm network? M+P minus M+M' at the same agreement,** in the four studies and on ADNI's 272 people. The four studies come first: five times as many people, and none of them chose a network or a step that is used here.

**2. Is it the regions, or does any other 1 mm network do it? At the same agreement,** in the four studies (ADNI beside it, with the same words, but they decide nothing):

- **2a. M+P minus M+C.** Same scans, moves and loss; whole brain in place of region by region.
- **2b. M+P minus M+W.** W looks closely too, by many small matches, but with one network for the whole brain.

**3. Is the finished system better with the 1 mm network?** M+P with one fixed strength, chosen as in stage 499 on ADNI's 431 people alone (the first at which M+P agrees as well as M+M' does as it is; two decimals; the same for all copies), minus stage 499's finished system (N+P, .65 trips), as they are, in the four studies.

- Agreement: KEEPS THE AGREEMENT if the interval's lower end is above -.015, LOSES AGREEMENT if its top is below -.015, else CAN'T TELL.
- Reading: halves (i) and (ii) and their words.

**4. Is 1 mm better than 2 mm in the four other studies? M minus N at the same agreement,** the usual reader, stage 493's words: READS MORE (at least .015, interval above 0, every copy), NOT MORE (less than .015 and the interval's top below .03), else CAN'T TELL.

## What follows

| question 1, four studies | question 1, ADNI | |
|---|---|---|
| ADDS | ADDS | **THE REGIONS STILL ADD BESIDE THE 1 MM NETWORK** |
| ADDS | anything else | **THE REGIONS STILL ADD BESIDE THE 1 MM NETWORK, IN FOUR OTHER STUDIES** |
| NOTHING TO ADD | not ADDS | **NO GAIN FROM THE REGIONS BESIDE THE 1 MM NETWORK** |
| anything else | | **CAN'T TELL** |

Only if question 1 is ADDS in the four studies, from question 2 there (the first line that fits):

| 2a | 2b | |
|---|---|---|
| ADDS | ADDS | **IT IS THE REGIONS:** neither whole-brain 1 mm network does as much |
| NOTHING TO ADD | | **ANY OTHER 1 MM NETWORK ADDS AS MUCH** |
| ADDS | NOTHING TO ADD | **SMALL MATCHES ADD AS MUCH AS REGIONS:** looking closely counts, not the separate networks |
| anything else | | **REGIONS OR ANOTHER NETWORK: CAN'T TELL** |

Question 3: **THE FINISHED SYSTEM IS BETTER AT 1 MM** if it KEEPS THE AGREEMENT and ADDS. Else **THE 2 MM NETWORK STAYS IN THE FINISHED SYSTEM** (the smaller and cheaper one: training took 1.3 hours against 7.1), also when it can't be told.

None of these words starts a training.

## Described (no word, no effect on what follows)

- M minus N by kind of measure on ADNI (thickness, area, volumes, lesion load), as they are, because there they agree equally well (.641); by structure in the four studies.
- How much smaller the regions' gain is beside M than beside N.
- B in place of P, beside M and beside N: does the regions' gain need the sharp detail? One copy, ADNI.
- M+C and M+W minus M+M': what any second 1 mm network adds. M+P minus N+P at the same agreement.
- Agreement and both readings along the step; groups of measures; each study by itself.

## Gates (if one fails, nothing is read until it is explained)

1. Programs, and all input files but the scans, are the ones whose checksums are frozen; the programs of stages 492 and 499 are unchanged.
2. The export: each network was trained on ADNI's own 1 mm scans only, with the right seed and step; ADNI's test people get their saved codes back within .001 of a number's spread; nobody of the four studies is in the ADNI set; rows of the 1 mm and 2 mm scans belong together; codes finite.
3. M's answers are the ones that stage 493 scored, within a millionth of a number's spread. The new people's numbers stand in ADNI's order, and every file's rows are the same people.
4. What was scored before comes back within .0001 in every draw: M and C on ADNI (stage 493), C and W in the four studies (stage 460), N there (stage 499).
5. Exchanged people (M+P after the fixed step) read between -.05 and .01 with both readers.
6. A second program, which makes answers, joins, steps and readers again from the networks' own files, agrees within .002 in every value and interval that has a word, within .01 trips on the strength, and in every word.

## Plain explanations, named before the results

1. **The regions may use finer detail than M does.** M sees the 1 mm scans, but its training moves T1 and FLAIR separately by up to 3 mm and ends in the same small map as at 2 mm. So ADDS in question 1 doesn't show that fine detail plays no part. B says more about that (one copy).
2. **Sixteen networks against one.** P has 16 networks of its own, each stopped at its own best step; C, W and M are one network each at step 20,000; besides that, C was trained as P was (same scans, loss, moves and way of drawing batches). "It is the regions" can't be told from "more networks".
3. **More numbers.** M+P, M+C and M+W have 868 a scan, M+M' 712.
4. **The step has a price.** It also makes shared but faint detail quieter, and it is the join that agrees less that pays. NOTHING TO ADD can hide a small shared gain.
5. ADNI's 272 people are few. There N+P gained .019; if M takes over a third of that, the word can't be ADDS.
6. The same people have been read in many stages. They chose no network and no step here.
7. **The network may hold what its answers don't pass on.** M and N are scored by their answers, not by their code of 512 numbers. In a made-up world where M's network held all of the regions' detail (.252 of it found in its 512 numbers, .251 in the regions'), its 356 answers passed on only a part, and the regions still gained +.034. So ADDS says that the joined code serves a reader better, not that M's network lacks the detail.

## Expected (written before freezing, no number of this stage seen)

- M in the four studies: agreement .675, reading .386. **4:** +.008, NOT MORE 88%.
- **1,** four studies: usual reader +.036, the other +.045: ADDS 86%. ADNI: +.013: CAN'T TELL 55%, ADDS 30%, NOTHING TO ADD 15%.
- **2a,** four studies: +.033, ADDS 82%. **2b:** +.008, NOTHING TO ADD 45%, CAN'T TELL 30%, ADDS 25%.
- **3:** about .6 trips; agreement level, reading +.006: THE 2 MM NETWORK STAYS 92%.
- M minus N by kind on ADNI: most in thickness (+.02), least in area.
- B beside N adds as much as P (within .005).
- What would surprise me most: NOTHING TO ADD in question 1. Then one 1 mm network could replace both the 2 mm network and the 16 regions.

**Not tested here:** a sharper task at 1 mm; training moves below 3 mm; one network that learns both; thickness in the four studies (their measures are volumes); bias, graphs or repeat scans.
