# Stage 488, notes

**Asked:** Natalia, 31 Dec 2026: "sure", on the question "Do you want me to run the same graph test on the new network's answers and its code, by copying the same per-person ADNI files plus those two sets of codes from the cluster into this PC's memory, and deleting them when it's done?"
Covers this one run. More copies, a second copying of the files, any training or a commit would need a new question.

**Where:** this folder (worktree `stage482-biomarker-graphs`, not committed). The test ran on the lab PC in memory (`/dev/shm/stage488_private`). Rehearsal on made-up people: `/data/natalia/stage488_trial`.

**Status: READ, 31 Dec 2026, 11:40 GMT. Better graphs, but the alignment costs part of the gain. All gates pass. One trained copy.**

## Results (`back/answer.txt`; pictures in `back/pictures/`)

One trained copy each of the new network and of the agnostic one; three of the others. Square brackets: 95% interval.

| | new network, its answers | new network, its code | agnostic, no alignment | contrastive | autoencoder | measured values |
|---|---|---|---|---|---|---|
| T1-FLAIR agreement (stages 481, 486) | .641 | .512 | .231 | .599 | | |
| **graph F1, both scans** | **.638** | **.662** | .690 | .584 | .526 | .934 |
| graph F1, one scan | .624 | .643 | .665 | .587 | .408 | |
| five markers read, mean R2 | .200 | .205 | .196 | .172 | .184 | |
| linked beyond age and sex | p-tau217, entorhinal tau | none | entorhinal tau | none | none | |
| false links left, 30 / 60 components | .59 / .43 | .59 / .39 | .59 / .44 | .74 / .46 | .60 / .48 | .31 / .17 |

- **1. The answers against contrastive: BETTER GRAPH, but only just,** +.054 [+.001, +.106]. From one scan: NO CLEAR DIFFERENCE, +.037 [-.006, +.080]. With the spread of contrastive's three copies counted too, the interval holds 0: [-.012, +.119]. **Against the autoencoder: BETTER GRAPH,** +.112 [+.044, +.180].
- **1, second reading. The code: BETTER GRAPH than both,** +.077 [+.024, +.130] and +.135 [+.067, +.204]; the same words from one scan.
- **2. What the alignment costs. The answers against the agnostic network: LOSES SOME,** -.052 [-.100, -.005]. The answers against the code: CAN'T TELL, -.024 [-.060, +.013]. The code against the agnostic network: CAN'T TELL, -.029 [-.071, +.013]. Of the agnostic network's gain over contrastive the answers keep .50 and the code .73.
- **Markers, B1:** the code reads the five markers better than contrastive: REAL DIFFERENCE, +.033 [+.004, +.063], star for p-tau217 (.254 against .189). Beyond age and sex that is not shown (+.027 [-.005, +.059]). All other pairs CAN'T TELL.
- **B2:** the answers are LINKED to p-tau217 (p .034; .031 with site and settings out) and to entorhinal tau (.032; .28 with them out); the code to none. These link tests do not go through the step that rounding decides (stage 482, `AMENDMENT_2.md`).
- **C1:** the code leaves fewer false links than contrastive: REAL DIFFERENCE, -.148 and -.062. The answers: HANGS ON THE NUMBER OF COMPONENTS (-.155, -.027). Against the autoencoder: the code HANGS ON IT, the answers CAN'T TELL.
- **C2:** Abeta42/40 with p-tau217 and p-tau217 with NfL STAY LINKED for every code. No marker keeps a direct link to the brain after correction. Networks: CAN'T TELL.
- **D (described only):** share of 400 subsets with a link to the hippocampus:

| | p-tau217 | NfL | tau, entorhinal | tau, meta-temporal |
|---|---|---|---|---|
| measured values | .91 | 1.00 | 1.00 | 1.00 |
| agnostic, no alignment | .86 | 1.00 | .99 | .99 |
| new network, its code | .27 | .97 | .86 | .79 |
| new network, its answers | .04 | .81 | .34 | .08 |

**Where the loss sits (described).** Mostly at the hippocampus. Its true links are found in .40 of the cases by the agnostic network, .30 by the code, .21 by the answers (contrastive .26). It is not read worse: R2 .498, .506, .513. So the answers know its size and can't tell it from the other measures. That fits stage 486: they hold less of what a region has by itself (own parts .136; code .152; agnostic .158). Why is not tested.

**What was expected:** wrong: F1 about .67 and .69 (it was .64 and .66), KEEPS THE GAIN against the agnostic network. Right: BETTER GRAPH twice, B1 for the answers, C1 against contrastive, C2. One marker or none for B2: it was two.

**What it means for the paper:** alignment has a price. In this family of networks agreement goes .23, .51, .64 and the graph score .69, .66, .64: what the two scans share is not all that the graph needs. That is the paper's title. The answers agree as well as contrastive and give a graph that is only just better; the code gives a clearly better graph and agrees less. **For the graph part the code is the safer choice so far.** Before this test I had called the answers the strongest candidate for the paper; that holds for agreement and reading, not for the graphs.

**Limits:** one trained copy; contrastive's three copies differ among themselves by .057, as much as the cost found here (.052), and the interval of that cost counts people only, so training luck is not ruled out; the order of the three networks is described, not tested; the same 272 people as before. Two more copies are planned in stage 487 (other session); at 11:43 GMT neither had started to train (the cluster marks both jobs as failed).

## After the run

- Run 11:21:34 to 11:39:24. The answers made a second time are the saved ones within 5e-14. Stage 482's 8,392 numbers of the agnostic network came out again within 2e-15. Part D counted again: no difference.
- **Copies deleted by 11:40, checked.** Kept: 50 files, no subject ID, no list as long as a group of people.
- Added after the answer was read: the pictures' layout and the paragraph "Where the loss sits", from the kept group numbers.

## Files

| file | what |
|---|---|
| `RULES.md` | the question, the words and the gates |
| `graph488.py`, `brain488.py` | stages 433's and 434's programs, unchanged, with the new network's answers (s), its code (n) and stage 482's agnostic network (g) added |
| `recount488.py`, `recount434.py` | second programs: the answers made again, all parts counted again, g against stage 482 |
| `answer488.py` | puts the rules' words on the results |
| `job488.sh`, `pc488.sh` | the job; checks, copies, runs, keeps the group results, deletes the copies |
| `files.txt`, `on_cluster.txt` | what was copied; what was checked on the cluster |
| `known482/` | stage 482's group results, for gate 3 |
| `test488.py`, `trial488.sh` | 7 tests, the rehearsal |
| `draw488.py`, `titles.json` | three pictures from the group results |

## Before the run

- 7 of 7 tests pass. The rehearsal on made-up people, from copying to deleting with only the listed files, passes every gate (2 min 26 s) and leaves nothing behind.
- Frozen at 11:21:00 GMT (`frozen_at.txt`), before any person's file was copied and any real number of s or n was made.
- 1,202 files, 1,009 MB, each the same as on the cluster by checksum.
- Real run started 11:21:34, at low priority with 12 processes, because the other session used the PC too.

**Added 31 Dec 2026, 13:00, from stage 489:** the drop of the hippocampus' links did not come back when the draft's own method was aligned (three copies: +.008 [-.078, +.095]). Here it rests on one trained copy of one network. Don't write it as a general effect of alignment.
