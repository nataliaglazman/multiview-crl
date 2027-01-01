# Stage 321: does pairing two visits make the contrastive code drop what changes and keep what lasts?

Claimed 22 Dec 2026 at 15:34 GMT; rules written 22 Dec at 15:47 GMT, before any code that renders or trains. Desktop session
db64ae0e, started by session c01440f5 (stage 319's), whose task this is. Nothing is copied to a cluster or submitted until the
user says so.

## The question

- A contrastive code keeps what its two paired scans share. T1 and FLAIR of one visit share everything about the anatomy that
  day. T1 of one visit and FLAIR of another visit share only what did not change in between.
- So: **trained on pairs from two visits, does the code drop the factors that change and keep the ones that last, while training
  on same-visit pairs keeps both? And how large must a change be before it is dropped?**
- Stage 319 asks the real-scan half (is the code steadier between visits?) but cannot ask this: in ADNI people change far less
  than they differ. Here the size of the change is set by hand.

## Design

**Scans.** The main simulated bank (`bank_causal_nofield_fixedpos`), unchanged, is everyone's first visit. Each of its 2,000
training people gets a second visit: new scanner contrast and new noise, as for any other visit, and

- **two factors change:** lr (left–right asymmetry) and sulcal width. They are the only two factors that cause no other factor, so
  changing them leaves the rest alone, and each visit taken by itself still follows the main bank's rules;
- **five factors last:** brain, ventricle, burden, thickness and temporal are exactly the same at both visits.

**Size of the change.** What changes is the factor's own part (what its causes do not explain; for lr that is all of it):
second visit = r × first + √(1 − r²) × a new draw. r is the correlation between visits. Both factors change by the same r. The new
draw, contrast and noise are the same at every size, so only the size differs.

| r | typical change, in units of the spread between people |
|---|---|
| .9 | .45 |
| .6 | .89 |
| .3 | 1.18 |
| 0 (a new value) | 1.41 |
| *ADNI over 2 to 8 years, for comparison: .92 to .97* | *.40 to .25* |

The task suggested .95, .8, .5 and 0. The made-up runs below lose almost nothing at .95 and .8, so two of four sizes would have
been spent where nothing happens. These four are evenly spaced over the range where something does.

**Two arms, one difference.**

| arm | a training pair |
|---|---|
| **S** (same visit) | T1 and FLAIR of the same visit |
| **F** (far visits) | T1 of one visit, FLAIR of the other |

- For every person in a batch one visit is drawn for the T1; S takes the FLAIR of that visit, F of the other. Same people, same
  scans, same draws; a person is at most once in a batch.
- F is trained at all four sizes. S is trained once, on the scans of size 0: its pairs never cross visits, so the size cannot
  matter to them (the made-up runs agree).
- Recipe: the paper's 10-unit one, unchanged (InfoNCE at temperature .1, batches of a person and its 31 nearest in the current
  code, rebuilt every 500 steps, the prediction term, the residual channel, 20,000 steps, no early stop). The nearest people are
  found with first visits in both arms.
- **5 cells (S; F at .9, .6, .3, 0) × 5 seeds (66 to 70) = 25 runs.** Seeds 66 to 70 are also the first five of the paper's ten
  codes (stage 97), trained on the first visits alone.

**Reading.** The paper's reader (stage 96's kernel readout through stage 278's `tally.py`) on the main bank's 1,000 test people:
R² of each factor's own part, the lower of T1 and FLAIR. A code *holds* a factor at .40 or more, as everywhere in the study.

## Rules

**One word per factor and size,** from F's five seeds against S's five:

| word | condition |
|---|---|
| **kept** | F holds the factor in at least 4 of 5 seeds, and F's mean is no more than .10 below S's |
| **dropped** | F holds the factor in at most 1 of 5 seeds |
| **fading** | anything else |

**Rule 1, does it drop what changes and keep what lasts?** Read at r = 0, where nothing of a changed factor lasts.

| verdict | condition |
|---|---|
| **drops what changes, keeps what lasts** | lr and sulcal both dropped, all five others kept |
| **drops what changes, at a cost** | both dropped, but one or more of the others not kept (named) |
| **partly** | only one of the two dropped (named; the five others' words are given) |
| **no** | neither dropped |

**Rule 2, how large must the change be?** For lr and for sulcal: the largest r at which the factor is dropped, and the smallest r
at which it is still kept. This needs the words to run kept, fading, dropped as r falls (steps may be missing). If they do not,
no size is quoted and the words are listed.

A lasting factor that is not kept at some size is named beside the answer of either rule.

## Gates (a failure stops the stage)

1. **The scans.** The first visits of all 2,000 training people, rendered again, match the bank to within two float16 steps. The
   five lasting factors are identical at the two visits. The correlation between visits is within .05 of its target for both
   factors at every size. At most 5% of people needed another new draw because the lesion had no room (the redraw is the same at
   all four sizes).
2. **The pairs.** Before training, the wrapper compares the scans it serves with the bank's files for the visits each arm should
   pair, and refuses an arm, size or run name that do not agree. Every batch holds 32 different people.
3. **The runs.** All 25 finish 20,000 steps, with a seed's five runs on one GPU type.
4. **The reader** gives stage 97's stored values again for its seeds 66 to 70.
5. **S works:** it holds all seven factors in at least 4 of 5 seeds. If not, F cannot be read.

## Plain explanations, named before any result

- **Weaker training, not a choice.** Pairs that share less teach less, so F could be worse at everything. The five lasting factors
  are the guard: this explanation predicts that they fall too.
- **Room.** Ten units hold little more than seven factors, so a weak shared signal is the first to go. In the made-up runs 16 units
  keep more of a changed factor (below). The size found here belongs to this 10-unit recipe; it is not a law.
- **More scans.** Both arms see two scans of each person where the paper's codes saw one. S has the same scans as F at size 0, so
  this cannot make a difference between the arms there.
- **Hidden, not dropped.** The reader is non-linear, but a faint or badly bent trace could still be missed. "Dropped" means dropped
  for this reader. An untrained network reads lr at .01 and sulcal at .01 to .02 (stage 162): that is what "nothing left" looks like,
  and what S reads above it is learned.
- **Noise between seeds** is dealt with by five seeds and the chances below.

## What was checked first

**Made-up data with the real bank's factors** (`prior/toy321.py`; the recipe's loss, batches and prediction term, but small networks
on 48 mixed measurements instead of scans; outputs in `prior/toy321.txt`). Own-part R², two made-up worlds, five seeds each:

| | S | F at .9 | F at .6 | F at .3 | F at 0 |
|---|---|---|---|---|---|
| lr | .92 / .92 | .90 / .90 | .79 / .78 | .51 / .40 | .10 / .14 |
| sulcal | .74 / .73 | .70 / .72 | .61 / .62 | .14 / .22 | .08 / .01 |
| the five lasting factors, largest loss against S | | .02 | .03 | .03 | .02 |

- S reads the same whether its scans come from size .9 or size 0.
- The better a factor is read to begin with, the longer it lasts: sulcal goes before lr.
- A finer grid of sizes shows a smooth fade, not a jump. Without the prediction term the fade is the same.
- With 16 units instead of 10 (two seeds), F at 0 still reads lr at .43 and sulcal at .25: a wider code drops less.

**How often the words are wrong** (`prior/chance321.py`, which draws five seeds with the seed-to-seed spread of the paper's ten codes:
an SD of .04 for lr and .02 for sulcal width):

- nothing lost: "kept" in 98 to 100% of studies, and all five lasting factors kept in 100%;
- true reading as in the made-up runs at size 0 (lr .16, sulcal .08): "dropped" in 99.9 to 100%;
- a true loss of exactly .10 is a coin flip between kept and fading, by construction; a loss of .15 passes as kept in 0 to 15%.

## Expected (written before any run)

| | .9 | .6 | .3 | 0 |
|---|---|---|---|---|
| lr | kept | fading | fading | dropped |
| sulcal | kept | fading, near the line | dropped | dropped |
| the five lasting factors | kept | kept | kept | kept |

So rule 1: drops what changes, keeps what lasts. Rule 2: the change must be nearly a redraw (about r .3 or lower) before the factor
is gone, and at the size of real changes in ADNI nothing would be lost. That fits stage 319's expectation of little or no difference.

## What this stage cannot tell

- Whether real brain changes are dropped: that depends on their size, their mix with the scanner, and the code's width.
- What happens when the changing factor causes others (burden or ventricle, say). Then several factors change at once.

## Steps

1. `visit321.py`: second visits for the training people at the four sizes (gate 1). `/data`, about 17 GB.
2. `pair321.py`: the two arms around stage 301's resumable trainer, unchanged (gate 2), with tests.
3. `score321.py`: reading, words, rules, gates 3 to 5, with tests on planted results.
4. Job, submit and wait scripts; a dry run; the estimate of compute.
5. **Ask the user before anything is copied or submitted.**

## Added on 22 Dec at 16:01 GMT, before any training and before gate 1 was read

- **No validation people get a second visit.** The recipe never looks at them: it trains for 20,000 steps and is scored on the test
  people, who keep their one visit.
- **Gate 1 also checks that the scans show the new values,** not only the table of factors: a straight-line read, fitted on 1,500
  people's first visits, must read the other 500 people's second visits' own values within .10 of how well it reads their first
  visits'. Described beside it: how far the lesion's place moves between visits. It is always put at the white-matter voxel
  nearest one fixed point where it fits, and the changed factors can move that voxel. Its size cannot change.
- **The sharpest test of the pairing** (`same321.sh`): if everyone's second visit is a copy of the first, both arms must train to the
  plain recipe's weights, bit for bit.
- **Gate 3 counts every A100 as one GPU type,** whatever its memory. The job refuses any other card.

## Gate 1, read on 22 Dec at 16:20 GMT: it passes, and one thing to watch

Second visits for all 2,000 training people at the four sizes are in `/data/natalia/synthetic_banks/stage321/` (17 GB). Full output:
`scans.txt` there and `prepare321.log` here.

- All 2,000 first visits, rendered again, match the bank. 1.9% of people needed another new draw (limit 5%).
- The five lasting factors are the same at both visits; the lesion's volume too.

| size | correlation, lr / sulcal | a straight-line read of the scans, lr / sulcal (first visits: .92 / .83) |
|---|---|---|
| .9 | .898 / .900 | .92 / .80 |
| .6 | .602 / .592 | .92 / .81 |
| .3 | .312 / .282 | .93 / .81 |
| 0 | .021 / −.025 | .93 / .82 |

**The lesion's place changes a little too.** The changed factors move the nearest white-matter voxel that fits the lesion. It stays where
it was in 57 to 74% of people. Where it moves, it is mostly to the next voxel (median 1.4 voxels, for lesions 3 to 6 voxels wide), but in
some people it jumps:

| size | moved by more than 2 voxels | by more than 5 |
|---|---|---|
| .9 | 6% | 3% |
| .6 | 10% | 7% |
| .3 | 12% | 9% |
| 0 | 15% | 11% |
| *two different people* | *36%* | *19%* |

So one more plain explanation, written down before any training: **if burden is the one lasting factor that is not kept, suspect the
lesion's place first.** The lesion is the same size at both visits but not always in the same spot, and a code may read its size through
its spot. The other four lasting factors have no such problem.

## Tested, dry run clean, waiting for the user (22 Dec, 16:28 GMT)

Every test and its time is in `checks.txt`; the dry run against the cluster is in `dryrun321.txt`. It read and compared files there and
changed nothing. The main results:

- **The pairing is the only difference.** With a copy of the first scans as the second visit, both arms train to the plain recipe's
  weights, bit for bit.
- **The pairs are the right ones.** Gate 2 passes on the real scans in all five cells, and refuses another size's folder.
- **A stopped run continues exactly.** A run killed at a save and continued by the job script ends with equal weights.
- **The scorer reads right.** With stage 97's codes standing in for every cell it repeats their stored values, calls every factor
  kept and answers rule 1 with "no".
- **All 25 runs carry the paper's options,** compared with the paper's own saved runs.
- **Submission, watcher and fetch** ran in full against a stand-in cluster on the PC.

**What it costs** (nothing has been spent yet):

| step | time |
|---|---|
| copy the second visits to the cluster (17 GB, synthetic) | 5 to 11 minutes |
| five A100 jobs, one seed each, five runs side by side | 2.5 to 4.2 hours a job once started, about 16 GPU-hours in all |
| scoring on the PC, started by the watcher | about 40 minutes |

- The job time is that of 11 like jobs of stage 295 on the same nodes. The wait for a GPU comes on top and cannot be foretold: those
  jobs waited up to 13 hours. A job that the scheduler moves loses at most 1,000 steps (about ten minutes).
- Without the cluster: the PC's 3090, five runs at a time, after stage 302's runs. Slower (roughly 15 hours or more), nothing copied.

**To start it, after the user's yes:** `bash out/burden_feasibility_20261102/causal/stage321/submit321.sh`

## Submitted on 22 Dec at 16:38 GMT

The user, asked at 16:29 whether to copy the scans and submit the five jobs: "Submit the jobs". Output of the whole step: `submit321.log`.

- **Copied:** 24 files of second visits, `pair321.py` and `job_train.sh`, to the Run:ai checkout's `stage321/`; every checksum equal.
- **Jobs:** `burden-s321-s66` to `burden-s321-s70`, one A100 each, five runs a job.
- **Watcher:** `wait321.sh` on the PC (PID 1404689, `wait.log`, every ten minutes). When all 25 runs are done it fetches them and starts
  `score321.sh`, which writes `read.txt`. If a job says it failed, the watcher stops and scores nothing.
- Trust the runs' own logs, not Run:ai's list, which has shown running jobs as failed.

## Read on 23 Dec at 06:32 GMT

The jobs ran from 00:53 to 06:04 GMT on 23 Dec, each run once, none stopped or moved. Scored at 06:16. Gates 3 to 5 pass: 25 finished runs on
A100s, stage 97's codes read as stored, and S holds all seven factors in 5 of 5 seeds. Pages: `read.txt`, `scores.json`.

**Own-part R², lower of T1 and FLAIR, mean of five seeds (seeds that hold it).** S is the same-visit arm; F's columns are the correlation
between visits.

| | S | F at .9 | F at .6 | F at .3 | F at 0 |
|---|---|---|---|---|---|
| **lr** (changes) | .92 (5) | .89 (5) kept | .76 (5) fading | .08 (0) dropped | −.01 (0) dropped |
| **sulcal** (changes) | .82 (5) | .63 (4) fading | .04 (0) dropped | −.04 (0) dropped | −.03 (0) dropped |
| **burden** (lasts) | .65 (5) | .67 (5) kept | .32 (2) fading | .22 (2) fading | .11 (1) dropped |
| brain (lasts) | .99 (5) | .99 (5) kept | .98 (5) kept | .98 (5) kept | .98 (5) kept |
| ventricle (lasts) | .85 (5) | .86 (5) kept | .88 (5) kept | .89 (5) kept | .87 (5) kept |
| thickness (lasts) | .88 (5) | .86 (5) kept | .85 (5) kept | .88 (5) kept | .86 (5) kept |
| temporal (lasts) | .94 (5) | .93 (5) kept | .92 (5) kept | .92 (5) kept | .92 (5) kept |

- **Rule 1: drops what changes, at a cost (burden dropped).** With a full redraw both changed factors are gone in all five seeds, and
  four of the five lasting factors read as with same-visit pairs. Burden, the fifth, is held in 1 of 5.
- **Rule 2: how large must the change be?** lr: still kept at .9, gone at .3 (a typical change of 1.2 times the spread between people).
  sulcal: already fading at .9, gone at .6 (.9 times the spread).
- **Not as expected.** Expected: everything that lasts is kept, sulcal kept at .9 and near the line at .6, lr still half there at .3.
  Found: burden goes, and both changed factors go sooner than in the made-up data.
- **ADNI's changes (.92 to .97) are smaller than the smallest here.** At .9 lr loses .03 and sulcal .19, most of that in one seed (.25;
  the other four .72 to .75). So a code trained on ADNI's far pairs should drop little, which fits stage 319: no steadier than the
  same-visit code.

### Why burden goes (looked at after the result; no rule covers it)

`why321.py`, output `why321.txt`: saved codes and logs, no training.

**It looks unlearned, not dropped: training finds burden late, and the runs end first.** The trainer logs a burden read every 2,000 steps. It
sits near .58, which burden's causes give by themselves, then jumps to about .9 once the code finds burden itself. Step of that jump
(it passes .70, read off between two logged values), seeds 66 to 70:

| | 66 | 67 | 68 | 69 | 70 |
|---|---|---|---|---|---|
| S | 9,400 | 9,100 | 9,500 | 9,300 | 7,400 |
| F at .9 | 10,100 | 12,700 | 12,400 | 11,500 | 11,600 |
| F at .6 | 19,300 | not by 20,000 | not by 20,000 | 15,500 | 16,900 |
| F at .3 | 18,500 | not by 20,000 | not by 20,000 | 16,600 | not by 20,000 |
| F at 0 | not by 20,000 | not by 20,000 | not by 20,000 | 13,100 | not by 20,000 |

- Two runs (seed 66 at .6 and .3) were still climbing when training stopped, which fits their low reads (.38 and .43).
- Seed 69 at size 0 reads burden as well as its same-visit twin (.66 against .69). So far-visit pairs can teach it.

**The plain explanations named before the runs:**

- *The lesion's place:* at most a small part. The same-visit codes read burden at the second visit almost as well as at the first (T1 / FLAIR
  .66 / .69 against .68 / .69). Only the 11% of people whose lesion jumped by more than 5 voxels read worse (.63 / .67 against .75 / .74).
- *Hidden, not dropped:* no. Boosted trees find nothing either: burden, lr and sulcal are all below 0 at size 0, but for burden in seed 69.
- *Room:* no. Two factors fewer leave more room, and burden still goes.
- *Weaker training:* this is what fits. It shows on the faintest lasting factor, the one learned last, and not on the other four.

**What this does not settle.**

- Whether the other runs would find burden if trained longer. A run on the plateau gives no sign beforehand.
- The sizes under rule 2 belong to 20,000 steps too: sulcal at .6 may also be late rather than gone. At a correlation of 0 that cannot be, since
  nothing of either changed factor is shared.
- The training loss on identical pairs says little: at size 0 the one code with burden has the lowest, but that seed is the lowest among
  neighbours at every size, also at .9 where all five hold burden.

### Next, only if the user wants it

One small test: the five runs of F at size 0 again, for 40,000 steps, on the PC's 3090 (free this morning; nothing
copied; 5.9 hours at .53 s a step, timed on 23 Dec with all five side by side). If the cost is only time, burden is held in at least 4 of 5 seeds and lr and sulcal stay at 0. The user said yes: see below.

## Longer runs: is burden only late? Rules written 23 Dec at 08:55 GMT, before any code or run

The user, asked whether to train the five far-visit runs for 40,000 steps on this PC: "Run it".

**What runs.** Arm F at a correlation of 0, seeds 66 to 70, for 40,000 steps instead of 20,000, all five side by side on the PC's 3090. The
recipe, scans and draws are the same. The runs start from step 0: the A100 runs' training states were deleted when they ended, and a state
continues only on its own GPU type. Nothing in the trainer depends on the number of steps, so the first half is the 20,000-step run again, but
for another GPU's rounding. One option is added, which only saves a copy of the network every 2,000 steps.

**Reading.** The paper's reader, as before, on each run's network at step 20,000 and at step 40,000. A run *holds* burden at .40 or more.

| verdict | condition, read in this order |
|---|---|
| **cannot be read** | at least 4 of the 5 runs already hold burden at step 20,000 (then this GPU leaves nothing to wait for) |
| **late, not dropped** | at least 4 of 5 hold it at step 40,000 |
| **partly late** | fewer than 4 hold it, but at least one run found it after step 20,000 |
| **not by 40,000** | no run found it after step 20,000 |

- **lr and sulcal must stay dropped** (held in at most 1 of 5). Nothing of them is shared between these visits. If one comes back, the runs
  learn something other than what the visits share, and the verdict on burden is void.
- The other four lasting factors are named if they are held in fewer than 4 of 5.
- The runs are not stopped early, whatever the logs show.

**Why "partly late" was added.** The question to the user named only the line at 4 of 5. The chances (`prior/chance40.txt`) show that this line
alone would mislead. If burden is only late, 40,000 steps give:

| how the delays are spread (fitted to the five runs seen) | late | partly late | not by 40,000 | cannot be read |
|---|---|---|---|---|
| around a typical step (about 26,000) | 87% | 11% | 0% | 2% |
| the same small chance at every step after 10,000 | 18% | 64% | 17% | 1% |

So "partly late" speaks for time, not against it, and even "not by 40,000" leaves some room for slow learning.

**Gates.** (L1) All five runs finish 40,000 steps on the 3090 with the 20,000-step runs' options, but for the number of steps and the saved
copies. (L2) The reader gives the stored values again for the five 20,000-step codes.

**Plain explanations, named before the result.**

- *The GPU, not the time.* Which seeds find a factor changes with the GPU type (`HANDOFF.md`). So a run is compared with itself at step 20,000,
  not with the A100 runs.
- *Memorised people.* Each training person has two fixed visits, so longer training could learn who belongs to whom. The reader is fitted and
  tested on 1,000 other people, so this could only lower its reads, and lr and sulcal are the guard.

**Expected:** late, not dropped (about 2 in 3); partly late (about 3 in 10); lr and sulcal at 0; the other four unchanged.

**What this cannot tell.** Same-visit pairs are not trained longer, so nothing is learned about what they would gain. The sizes in rule 2 (.6 and
.3) are not run again and stay tied to 20,000 steps.

### Started on 23 Dec at 09:27 GMT, three runs at a time

- `long321.sh` (PID in `long.pid`, output `long.log`) trains seeds 66, 67 and 68, then 69 and 70, and then runs `long321.py`, which writes
  `long.txt` and `long.json`. A run that stops continues from its last save.
- **Not five at a time, as first planned.** All five were started at 09:16. At 09:23 the PC, which has no swap, ran out of memory: another
  session's program had grown to 6.5 GB beside these runs' 7.7 GB and the remote-desktop server's 20.5 GB. The system stopped seed 69. All five
  were then stopped by hand at about step 350 and started again from step 0. Now a run starts only with 6 GB free, and these runs are marked as the
  first to be stopped if memory runs out again.
- **Where things are:** networks, with a copy every 2,000 steps, in `/data/natalia/synthetic_banks/stage321/runs_long/` (the home disk is
  nearly full), linked from `runs/` when a run is done; logs in `logs/` (`…_c10_40k_3090_s66` to `s70`).
- **Tested first:** the rule on 15 planted reads and the gate on 8 planted runs; the whole chain on five runs of 40 steps, written to a scratch
  folder only. There the reader gave the stored 20,000-step values again (difference 0), and gate L1 refused the runs for their other save
  intervals, as it should.
- **The scans are read from a checked copy on the system's fast disk** while the runs last. `/data` is one spinning disk, and the 40-step test spent
  most of its time waiting for it. The copy is deleted when training ends.
- **The same computation as before, but for the GPU.** Step 0 equals the A100 runs' to the last printed digit. From step 50 the losses differ from
  theirs (seed 69: 12.58 against 11.79), while three starts on this GPU, one of them with the original command, print the same losses. So the
  gap comes from the GPU type, and this is why each run is compared with itself.

### Stopped and continued on 23 Dec at 16:59 GMT, with two memory settings

- **Why:** by the afternoon the three runs had slowed from .43 to 1.6 s a step. The PC was short of memory, and every step asked for about 100 MB
  of fresh memory and gave it back; half of the processor time went there. Stage 326's session found this, and two settings that let a run keep
  that memory: `MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000`. `long321.sh` now sets them for the trainers only, not for the reading.
- **Tried first on a copy** of seed 66, from its save at step 21,000: side by side it took .72 s a step and the real run 2.52, with the same losses.
- **The runs were stopped at step 21,100 and go on from their saves at step 21,000.** Both starts printed steps 21,050 and 21,100, and all three
  seeds print the same losses in both. They now take .68 s a step beside stage 326's five runs, and each keeps a constant 1.8 GB.
- **Nothing in the rules changes.** The networks of step 20,000 were saved before this. Seeds 69 and 70 will have the settings from step 0.

### Read on 24 Dec at 03:47 GMT: burden is late, not dropped

Both gates pass. No run crashed. Values are `long.txt`'s: own-part R², lower of T1 and FLAIR, mean of five runs (runs that hold it, of 5).

| | same visit, 20,000 steps (A100) | far visits, step 20,000 (3090) | far visits, step 40,000 (3090) |
|---|---|---|---|
| brain (lasts) | .99 (5) | .98 (5) | .97 (5) |
| ventricle (lasts) | .85 (5) | .87 (5) | .92 (5) |
| thickness (lasts) | .88 (5) | .85 (5) | .90 (5) |
| temporal (lasts) | .94 (5) | .91 (5) | .93 (5) |
| **burden** (lasts) | .65 (5) | .18 (2) | **.58 (4)** |
| lr (changes) | .92 (5) | −.01 (0) | −.04 (0) |
| sulcal (changes) | .82 (5) | −.02 (0) | −.05 (0) |

| burden, by seed | 66 | 67 | 68 | 69 | 70 |
|---|---|---|---|---|---|
| far visits, step 20,000 | −.03 | .00 | .00 | .50 | .43 |
| far visits, step 40,000 | −.03 | .73 | .72 | .73 | .76 |
| step at which it is found, far visits | not by 40,000 | 22,600 | 24,600 | 17,400 | 18,500 |
| the same, same-visit pairs (A100) | 9,400 | 9,100 | 9,500 | 9,300 | 7,400 |

- **Verdict by the rule: late, not dropped.** Burden is held in 4 of 5 runs at step 40,000 and in 2 of 5 at step 20,000. This was expected.
- **What changes stays out.** lr and sulcal are held in no run at either step, so longer training does not bring them back.
- **So the answer to this stage's question:** far-visit training drops what changes and keeps what lasts, but it needs longer. It finds burden
  about two to three times later than same-visit training does. "At a cost" in the 23 Dec reading holds for 20,000 steps only.

**What this does not settle.**

- Seed 66 has not found burden, and nothing shows whether it would later. Four of 5 is also the smallest count that gives this verdict.
- Same-visit pairs were not trained for 40,000 steps, so the two are not compared at equal length.
- Only the full redraw was trained longer. At correlations of .6 and .3 burden was held in 2 of 5 at step 20,000; more steps should help there
  too, but that is untested.
- Why far-visit pairs find burden later was not tested.

**Seen afterwards, no rule: the log's straight-line read can fall while nothing is lost.** In seed 68 it fell for every factor at the last
evaluation (burden .89 to .64, brain .87 to .68, ventricle .89 to .61). The paper's reader still finds all of them in that same network (.72, .95
and .92), so its code has bent. Do not read a late fall in the log as a loss.

**Left on disk:** the four sizes of second visits (16 GB, `prepare321.sh` makes them again) and the five networks with their copies (0.4 GB), all
in `/data/natalia/synthetic_banks/stage321/`. The fast copy of the scans is deleted.
