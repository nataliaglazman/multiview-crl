# Stage 494, notes: why does alignment cost graph score?

**Asked:** Natalia, 31 Dec 2026: "Can we explain the alignment vs graph accuracy trade off". Lab PC, networks already on it; no training, no cluster, nothing copied, no commit.
**Where:** this folder (worktree `stage482-biomarker-graphs`, not committed).

**Status: READ, 31 Dec 2026, 15:21 GMT. By the rules: NOT EXPLAINED, missed by .002. What is clear: T1 and FLAIR match less on what a region has of its own, and putting that part back restores the whole score. Three copies, all gates pass.**

## Results (`back/answer.txt`, `back/extra.json`; picture `back/pictures/swap494.png`)

A reading of a brain measure = its **general pattern** (what the other six measures can tell) + its **own part**. Square brackets: 95% interval, people and copies.

| question | word | numbers |
|---|---|---|
| 1. do T1 and FLAIR match less on own parts? (LD projected, before the alignment) | **MATCH LESS** | .760 against .899 for the general pattern: -.138 [-.164, -.114]; copies -.142, -.139, -.134 |
| 2. what costs the graph? (two trips: .669 to .582, loss +.087 [.044, .130]) | **CAN'T TELL** | own parts' share +.065 [.027, .104] (75%), general pattern's +.022 [-.000, .044]; difference +.043 [**-.002**, .088] |
| 3. what does the new network's code gain over the usual one? (+.073 [.013, .134]) | **CAN'T TELL** | own parts' share +.066 [.015, .117] (90%), general pattern's +.008 [-.027, .042]; difference +.058 [**-.003**, .119] |

**In one line, by the rules:** "not explained". The rule asked for own parts' share to be clearly larger than the general pattern's. In both questions own parts' share is clearly above 0 and the general pattern's is not, but the difference of the two just touches 0.

**The plain comparisons** (F1; intervals added after reading, `extra494.py`, no words):

| general pattern from | own parts from | F1 | |
|---|---|---|---|
| before | before | .669 | as it was |
| after two trips | after two trips | .582 | the loss |
| after two trips | **before** | **.666** | back: +.084 [.040, .129]; still missing +.003 [-.023, .028] |
| before | after two trips | .623 | half back: +.041 [.010, .073]; still missing +.046 [.005, .086] |
| usual network | usual network | .584 | |
| usual network | **new network** | **.671** | +.087 [.026, .147]; level with the new network itself (.657) |
| new network | usual network | .613 | +.029 [-.020, .077] |
| before | none | .062 | without own parts the graph finds almost nothing |

**Described:**
- Both scan types read the own parts equally well: R2 .303 from T1 alone, .297 from FLAIR alone (new network .308, .293; usual .260, .248). So the own parts are not T1's. They match less because each scan reads them with its own errors. My guess that FLAIR shows them less clearly was wrong.
- Two trips keep 92% of the general pattern's R2 and 81% of the own parts'; one trip 96% and 89%.
- One trip (the draft's; loss .029, not established): own parts' share 89% of it.
- **It does not explain the new network's own step** from its code to its aligned answers (.657 to .639): there the own parts' share is .001, the general pattern's .017. That loss is itself not established (stage 491: -.018 [-.043, .007]).
- By measure, own parts match least in entorhinal thickness (.68), frontal area (.68), grey matter and lesion load (.75); not less in the ventricle (.91, general .90).

**What was expected:** right: 1 (85%). Wrong: 2 OWN PARTS (65%) and 3 OWN PARTS (60%), both missed by .002 to .003.

## What it means for the paper

- There is a plain reason for the cost of alignment: it turns down what T1 and FLAIR agree on less, and that is what a region has of its own. Both scans show this detail, so the alignment gives up real shared content. That is the paper's title once more, after the training instead of in it.
- What the new recipe brings back for graphs is the same thing: the usual network needs only its region detail to reach its score.
- Say "putting the regions' own parts back restores the score", which was measured. Don't say "the loss is mostly the own parts'": the rule for that was missed.
- Wording: `proposed-text-494.md`.

**Limits:** PC asks whether a reading tells something that the other readings don't, so own parts matter by its design; the swap shows how much. Own means beyond the six other measures of this graph. Two trips are more than the draft uses. The same 272 people have judged many stages.

**Added 31 Dec 2026 from stage 493 (other session):** the numbers that the new network is asked for can be made by a formula (fixed filters, weights learned from the T1-FLAIR pairs) without a network, and they do as well as its answers: agreement .645 against .641, reading .308 against .307, own parts .139 against .136. Its code holds a little more (reading .319, own parts .151) and agrees less (.514). **No graph has been made from the formula's numbers.** Until then, don't write that the network itself is what brings the links back.

## Gates (all pass)
1. The six versions as they are give the known F1, own parts and whole measures of stages 489 and 491 exactly. 2. Second program, copy 42: the eight mixtures' F1 the same, the match within 3e-10, every word the same. 3. No subject ID, no list as long as a group of people in the kept files.

## The run
- Six tests pass; two of them build worlds where only the own parts, or only the general pattern, get worse: the cut says 100% and 0%.
- Frozen 14:57:40 GMT, before any code was made for this stage. The rehearsal on made-up people ran after that (14:59 to 15:07) because the other session was waiting for the graphics card; it changed nothing. Codes 14:57 to 14:59, readings to 15:08, graphs to 15:17, second program to 15:21. Six processes at nice 10 beside stage 492 of the other session.
- `extra494.py` and the picture came after the answer. Codes and readings deleted after that (`/dev/shm/stage494_private`).

## Files
`RULES.md`; `swap494.py` (readings, mixtures, words); `recount494.py` (second program); `test494.py`; `pc494.sh`; `known.py`, `known.json` (gate 1); `extra494.py`, `draw494.py` (after the answer); `proposed-text-494.md`; `back/` (group numbers, logs, picture).

**Added 31 Dec 2026 from stage 495:** graphs from the formula score .62 (at about the code's agreement) and .59 (turned down as the network was asked to), against .66 and .64 for the network. The rules say "can't tell" whether the better graph takes the network; at exactly equal agreement the lead is +.016 [-.016, +.048] and +.029 [-.008, +.066]. **Settled by stage 496 (18:57 GMT): the exact formula, not this stand-in, does as well as the network,** -.006 [-.035, +.023] and +.008 [-.019, +.036].
