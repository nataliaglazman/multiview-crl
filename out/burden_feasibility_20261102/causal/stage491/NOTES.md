# Stage 491, notes

**Asked:** Natalia, 31 Dec 2026: "Can we run causal discovery on this new network". Before that I had said that its two further copies hold (stage 487) and asked about copying their two network files (no patient data) from the cluster to this PC.
**Covered:** the two files, and the test with known links on this PC. **Not covered:** the real markers; they need the per-person ADNI files here a second time (asked separately), any training, any cluster job, any commit.
**Where:** this folder (worktree `stage482-biomarker-graphs`, not committed). Weights: `/data/natalia/stage491/aligned_1.pt`, `aligned_2.pt` (same checksums as on the cluster).

**Status: READ, 31 Dec 2026, 14:47 GMT. Better graphs than the usual network from the new network's code; from its aligned answers not shown. Three copies, all gates pass.**

## Results (`back/answer.txt`; picture `back/pictures/graphs491.png`)

Three trained copies each. Square brackets: 95% interval, people and copies.

| | graph F1, both scans (copies) | F1, one scan | T1-FLAIR agreement | 253 measures read |
|---|---|---|---|---|
| **new network, its code** | **.657** (.662, .656, .654) | .646 | .514 | .319 |
| **new network, its answers** | **.639** (.637, .639, .642) | .621 | .641 | .306 |
| usual contrastive | .584 (.594, .608, .551) | .587 | .605 | .266 |
| autoencoder | .526 (.542, .505, .531) | .408 | .392 | .247 |
| LD, as it is | .682 (.684, .688, .675) | | .346 | .320 |
| LD, projected and aligned (draft's final) | .640 (.626, .650, .645) | .599 | .659 | .295 |
| agnostic, no alignment, 1 copy | .690 | | .231 | .322 |
| measured brain values | .934 | | | |

| question | word | numbers |
|---|---|---|
| 1. code against the usual network | **BETTER GRAPH, IN THE NEW COPIES TOO** | +.073 [+.013, +.134]; copies +.067, +.049, +.103 |
| 1. answers against the usual network | **NO CLEAR DIFFERENCE**, IN THE NEW COPIES TOO | +.055 [-.010, +.120]; copies +.043, +.032, +.091 |
| 2. against the autoencoder | **BETTER GRAPH**, both | code +.131 [+.065, +.198]; answers +.113 [+.045, +.182] |
| 3. answers against the draft's final version | CAN'T TELL | -.001 [-.051, +.049] |
| 3. code against LD as it is | CAN'T TELL | -.025 [-.060, +.010] |
| 4. answers against the code | NO LOSS THAT COUNTS | -.018 [-.043, +.007] |

**In one line, by the rules:** better graphs from its code, not shown for its answers.

- Every copy of the code and of the answers (lowest .637) is above every copy of the usual network (highest .608). What leaves the answers open is the 272 people and the spread of the usual network's copies (.057), not the training of the new network: its copies lie within .008 of each other.
- The gain is modest: the code goes a fifth (21%) of the way from the usual network to the measured values, the answers 16%, LD 28%.
- From one scan alone the code does nearly as well as from both (.646, .657); against the usual network +.059 [+.022, +.096], no word. The autoencoder falls from .526 to .408.
- Beside, no word: the answers are below LD as it is, -.043 [-.083, -.003].

**What was expected:** right: answers NO CLEAR DIFFERENCE (55%), code BETTER GRAPH (70%), both better than the autoencoder (95%), 3 for the code, 4. Wrong: 3 for the answers, NO LOSS THAT COUNTS (65%); it is CAN'T TELL, by .001 (interval from -.051).

## Why (added after reading, described only: `extra491.py`, `why491.py`)

- **Where the gain sits:** links of the frontal area (.61 against .45 found), entorhinal thickness (.31, .14), grey matter (.57, .46) and thalamus (.49, .38). Ventricle and lesion load were already found by the usual network (.87 to .89).
- **Not at the hippocampus:** .29 (code) and .23 (answers) against .26 in the usual network and .39 in LD, before and after its alignment. Answers against LD's final version -.167 [-.304, -.029], in all three copies (-.161, -.161, -.178). One of 56 comparisons of this kind, so a hint; but stage 488 had seen it in the first copy before.
- **The reason:** its size is read equally well (R2 .51 against .49 to .52), but the reading has little of its own. Given the other six readings, it follows the hippocampus with a partial correlation of .29 (answers) and .31 (code), against .35 and .37 in LD. It is blended with the entorhinal cortex next to it: the two readings correlate .84 in the answers, .77 in LD; the measures themselves .52.
- **A rule for all networks:** over the six networks with three copies, that partial correlation goes with the share of links found (r .95 grey matter, .66 ventricle, .93 lesion load, .95 hippocampus, .99 entorhinal, 1.00 thalamus, .99 frontal). PC asks the same question of the readings, so this is the mechanism, not independent evidence.

## What it means for the paper

- The new network can carry the draft's graph sentence, **from its code** (+.073 [.013, .134]). From its aligned answers the draft may say .64 and that the difference is not established, the same as for LD after projection and alignment (stage 489).
- So the cost of agreement shows here too: agreement .35, .51, .64 goes with F1 .68, .66, .64. Described; no test of the order.
- It fits the title: what the code leaves out is missing from later analyses, and bringing part of it back brings part of the links back.
- Shared against specific: a graph needs what each region has **of its own**. A code can know the size of a region and still not be able to tell it from its neighbour.
- Wording: `proposed-text-491.md`.

**Not shown:** made-up studies on real people's measures, not real causes. The same 272 people have judged many stages. Nothing about disease markers with three copies (first copy: stage 488).

**Added 31 Dec 2026 from stage 493 (other session):** the numbers that the new network is asked for can be made by a formula (fixed filters, weights learned from the T1-FLAIR pairs) without a network, and they do as well as its answers: agreement .645 against .641, reading .308 against .307, own parts .139 against .136. Its code holds a little more (reading .319, own parts .151) and agrees less (.514). **No graph has been made from the formula's numbers.** Until then, don't write that the network itself is what brings the links back.

## Gates (all pass)
1. Known scores come back within .0005 (largest: the answers of copy 42); agreement and reading of s, n, c, q within .005 of stage 487. 2. Measured values .9340; shuffled people .005. 3. Second program: answers within 3e-14, F1 the same, every word the same. 4. No subject ID, no list as long as a group of people in the 20 kept files.

## The run
- Rehearsal on made-up people 14:32 to 14:36 (gate 1 fails there, as it must; both programs agree). Frozen 14:36:27 GMT, before any code of a real person was made. Codes 14:36:29 to 14:37:30 (graphics card), graphs to 14:45:29, second program to 14:46:55.
- `extra491.py`, `why491.py` and the picture's labels came after the answer. Codes deleted after that (`/dev/shm/stage491_private`), checked. The two weight files stay on /data (they hold nothing of any person).

## Files

| file | what |
|---|---|
| `RULES.md` | the question, the words, the gates |
| `new491.py` | codes of all networks; graphs, by stage 489's program as it is, with the new network added |
| `recount491.py` | second program: answers made again by torch's own layer, second reader and PC, own intervals and words |
| `answer491.py` | gates, words, tables |
| `known.py`, `known.json` | saved group numbers of stages 433, 487, 488 and 489 for gate 1 |
| `test491.py`, `trial491.py` | 5 tests; rehearsal on made-up people |
| `pc491.sh` | codes, run, keep, wipe |
| `extra491.py`, `why491.py`, `draw491.py` | after the answer: where the gain sits, why, the picture |
| `proposed-text-491.md` | wording for the draft |

**Added 31 Dec 2026 from stage 495:** graphs from the formula score .62 (at about the code's agreement) and .59 (turned down as the network was asked to), against .66 and .64 for the network. The rules say "can't tell" whether the better graph takes the network; at exactly equal agreement the lead is +.016 [-.016, +.048] and +.029 [-.008, +.066]. **Settled by stage 496 (18:57 GMT): the exact formula, not this stand-in, does as well as the network,** -.006 [-.035, +.023] and +.008 [-.019, +.036].
