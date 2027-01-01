# Stage 319: does pairing T1 and FLAIR across a person's visits change what the contrastive code keeps?

Claimed 22 Dec 2026 at 15:00 GMT; rules written 22 Dec at 15:08 GMT, before any training code or run of this stage. Desktop
session c01440f5. The user, asked "Set up the longitudinal training before the 22 January paper deadline?": "Set it up now".
Submitted 22 Dec at 16:58 GMT, after the user's "Submit when ready" (asked: "Submit the longitudinal training to Run:ai once its
scan bank passes its check?"). No run had started when both changes below were made.
**Read 23 Dec, 00:51 GMT: no difference. Pairing across visits does not make the code steadier (last section).**

## The idea

- Section 5 of `LONGITUDINAL_PROPOSAL.md`. A contrastive code keeps what the two paired scans share. T1 and FLAIR of one visit
  share the person (what stays the same for years) and that visit (atrophy so far, the scanner, that day's scan). T1 of one visit
  and FLAIR of another visit years later share only what lasted.
- So a code trained on pairs from two visits should hold the person and drop the visit.
- **This stage's question: does pairing across visits make the code steadier between a person's visits, without losing anatomy?**

## Two arms, one difference

| arm | a training pair |
|---|---|
| **S** (same visit) | T1 and FLAIR of the same visit |
| **F** (far visits) | T1 of one visit, FLAIR of the other |

- Same people, same scans, same seeds, same draws. For every person in a batch, one visit is drawn for the T1; S takes the FLAIR
  from that visit, F from the other. So both arms use every scan equally often, and both orders of F occur.
- A person is at most once in a batch. Otherwise a person's own other visit would be pushed away as if it were someone else.
- The recipe is stage 272's R_stop, unchanged: E's network on the scan alone, 512 units, InfoNCE at temperature .1, batches of a
  person and its 31 nearest people in the current code, rebuilt every 500 steps; 20,000 steps (10,000 since 16:00, below). Seeds
  42, 1 and 2. Six runs.
- The nearest people are found with each person's first visit in both arms, so the lists mean the same thing.
- Stopping point, as in stages 267 and 272: the evaluation with the lowest held-out loss, the earlier on a tie; here every 1,000
  steps (every 250 since 16:00, below). Each arm's held-out loss uses its own kind of pair, on the 70 validation people, both orders.
- Trained from scratch: a start from R_stop would already have seen same-visit pairs.

## Data

- Scans of 11 Dec (`/data/natalia/longitudinal`): every visit, the first included, through one repeatable CPU path.
- **432 people** have a usable first visit and another visit at least 2 years away (the furthest is taken; it is the later one for
  262). Prepared at 2 mm with `adni_bank.py`'s steps and `bank_n4_96`'s settings by `visits319.py`.
- By the bank's own split: **298 train** (median gap 2.8 years, quartiles 2.2 to 3.8, at most 7.9), **70 validation**, 40 test, and
  24 people outside the bank.
- **Scored: 134 people neither arm trained on** (70 validation, 40 test, 24 outside). The validation people only choose the stop.
- **After the change of 15:35 below: 384 of the 432 people. 264 train** (median gap 2.8 years, quartiles 2.2 to 3.7, at most 7.3),
  **63 validation, 39 test and 18 outside the bank, so 120 are scored** (89 kept their scanner model, 30 changed it).
- FreeSurfer at both visits: 398 of the 432. Scanner model known at both visits: 431; the same model at both: 322.

## What is measured

1. **Steadiness.** How alike a person's code is at the two visits: the correlation across the 134 people between their two visits,
   for each of the code's 20 leading patterns, averaged over the patterns and both scan types. The patterns come from the bank's
   other training-split people, whom neither arm trained on.
2. **Anatomy M.** How well the code reads FreeSurfer on held-out people: stage 187's readout through stage 251's scorer, unchanged.
3. **Change, described only.** A FreeSurfer readout fitted on one visit, applied to both visits of the scored people: does the
   predicted change follow the true change (ventricles, hippocampus, brain volume, cortical thickness, white-matter lesions)?

## Rules

**Rule A decides.** D = steadiness of F minus S, averaged over the three seeds; 95% interval from resampling the 134 people.

| verdict | condition |
|---|---|
| **steadier** | D is .03 or more, the interval is above 0, and each seed's difference is above 0 |
| **no difference** | the interval lies inside −.03 to +.03 |
| **less steady** | D is −.03 or less, the interval is below 0, and each seed's difference is below 0 |
| **unresolved** | anything else |

**Rule B guards.** If F's whole-table M is .03 or more below S's with the interval below 0, rule A's verdict gets "at the cost of
anatomy". Otherwise "without losing anatomy".

What each verdict would mean:

- **Steadier:** T1 and FLAIR of one visit share something that does not last, and same-visit training keeps it. Pairing visits
  removes it.
- **No difference:** at ADNI's size, over 2 to 8 years, what the two scans of a visit share is almost all still there at the other
  visit. Same-visit training loses nothing by it, and the usual recipe stands.

## Gates (a failure stops the stage)

1. `visits319.py check` passes on the finished bank: every scan there and finite, a person's visits alike, T1 and FLAIR brains
   overlapping.
2. Before training, the wrapper compares its scans with the bank's files for the visits each arm should pair, and refuses a person
   who is in both training and validation. Every batch must hold 32 different people.
3. The first visits prepared again give nearly the bank's codes: per pattern, a correlation of .90 or more on average for every run
   (stage 310's gate). The readouts are fitted on the bank's scans, so without this they could not be applied.

## Plain explanations, named before any result

- **Head position** (added 15:35, before any run). Each scan was registered on its own, so T1 and FLAIR of one visit can share
  that visit's tilt or shift. S could learn it; F cannot. Small ones are no use to either arm, because the recipe already shifts
  and turns every training scan on its own (up to 3 voxels, 6 mm, and 3 degrees). The large ones are left out (below). Steadiness is
  also given for the half of the scored people whose visits line up better (described); a gain only in the other half is position.
- **The scanner.** 109 people changed scanner model. If F gains only among them, the gain is the scanner's, not biology's.
  Steadiness is given separately for people who kept and who changed scanner (described; about 33 of the 134 changed).
- **Few people.** 298 train here, against 1,121 for R_stop. Both arms memorise more. The comparison is between equals; neither
  arm's level compares with R_stop's.
- **The stop.** Each arm stops by its own loss. The steps are reported; a run whose best evaluation is its last is named.
- **A code that says less is steadier.** M is the guard, and the code's effective rank is reported.

## What was checked first

**How much really changes** (FreeSurfer, 367 to 397 people a measure, later minus earlier visit, in units of the spread between people):

| | correlation between visits | typical change (rms) |
|---|---|---|
| brain volume | .97 | .27 |
| ventricles | .95 | .31 |
| hippocampus | .92 | .42 |
| white-matter lesions | .93 | .38 |
| head size (should not change) | .83 | .58, so mostly measurement error |

People differ from each other far more than they change.

**Made-up data at this size** (`prior/toy319.py`: 432 people, 16 fixed and 8 slowly changing features, small networks trained by the
same loss; `prior/toy319.txt`), F minus S:

| what changes between visits | steadiness | true change followed (slope) |
|---|---|---|
| little, as in ADNI (r .95), weak visit effect | −.005 | −.02 |
| little, stronger visit effect shared by T1 and FLAIR (.6) | +.03 | −.01 |
| little, strong visit effect (1.0) | +.06 | .00 |
| a lot (r .80), weak visit effect | −.01 | −.09 |
| no difference at all (two seeds of S) | .00 | −.01, spread .02 |

- So with ADNI's real changes, F should lose almost none of the change signal, and this many people cannot settle a loss that small.
  That is why change is described and not ruled on.
- Steadiness does move, if and only if the two scans of a visit share a sizeable effect of that visit.

**What 134 people can settle** (`prior/power319.py`, `prior/power319.txt`): a true gain of .05 is called steadier in 100% of made-up
data sets, .03 in half, and none is called steadier when there is none. No difference is called right in 93 to 100%.

## Expected (written before any run)

- Rule A: no difference, or a gain below .03. Three in four people kept their scanner, and three years change brains little.
- Rule B: no loss of anatomy.
- Change: F minus S between −.03 and +.01, within noise.

## What this stage cannot tell

Whether pairing across visits splits what lasts from what changes. ADNI's changes are too small for that. The place to see it is the
simulated scans, where the size of a change is set by hand (stage 162's renderer makes the second visit). Not part of this stage.

## Changed before any run, 22 Dec 15:35 GMT

- **What the bank's check found** on the first 109 finished people: in 17 of them, in T1 or in FLAIR, the two visits match no
  better than two different people's scans (correlation at 4 mm as low as .28; the middle person .89).
- **It is position, not the wrong person.** One visit is tilted or shifted. A rigid fit of the second visit onto the first (60
  people) moves the brain by 1 to 1.5 mm in the middle person and by up to 12 mm and 15 degrees at worst, and after it every
  person's visits match (lowest .84 in T1, .73 in FLAIR, middle .93). The rule that accepted the scans compares only T1 with FLAIR
  of the same visit, so it cannot see this.
- **The finished bank:** 48 of the 432 people are left out this way (11%).
- **The new rule:** a person is in this stage only if, in T1 and in FLAIR, the two visits correlate better at 4 mm than 99% of the
  pairs of two different people. The cut comes from the scans alone. It applies to training, validation and scoring, alike in both
  arms. `visits319.py check` writes the list (`keep.npy`) and fails if more than 20% are left out.
- For everyone else the visits line up well: brain outlines of the two visits' T1s overlap at .98 (Dice, middle person), T1 and
  FLAIR of one visit at .97.
- The check's first version compared each person with one other person and wanted 99% to match themselves better; this replaces it.
  Its limit on T1 and FLAIR overlap at 2 mm is now .85, because the same masks already passed .90 at 1 mm.

**Second change, 16:00 GMT, also before any run: 10,000 steps, evaluated every 250.**

- A trial at full size on this PC (both arms, real scans of 103 people, a made-up split of the people finished so far; training only,
  deleted afterwards; `prior/trial319.txt`) had its lowest held-out loss at 700 steps in S and 800 in F. It rose from there to
  step 3,000, the end.
- R_stop's 1,121 people stop at 8,000 to 16,000. Between the two, about 250 people should stop near 2,000. An evaluation every
  1,000 steps would miss that, and most of 20,000 steps would be overfitting.
- The learning rate is constant and nothing else in the trainer depends on the total, so a shorter run is the start of a longer one.
- The trial's losses are the only thing read from it. No steadiness or anatomy was measured.

**If rule A says "steadier", one check decides how to word it** (written 16:00, before any run): the same codes are taken again with
each scored person's second visit first moved rigidly onto the first. If the gain then falls inside ±.03, it is written as
"position, which the preparation of the scans left in", not as something about the person. Saved weights only, no training.

**With about 113 scored people instead of 134** (`prior/power319_113.txt`): a true gain of .05 is called steadier in 99 to 100% of
made-up data sets, .03 in half (52%), and none when there is none. No difference is called right in 90 to 100%.

## Steps

1. PC: build and check the bank (`visits319.py`, about 50 minutes on 8 cores, 3 GB).
2. PC: the wrapper `pair319.py`, the scorer `score319.py`, their tests on made-up scans and codes, a dry run of the submission.
3. **Ask the user.** Then copy the bank to the cluster's `adni/stage319/` (per-subject data stays on the PC and the cluster) and
   submit three V100 jobs, one seed each with both arms side by side; estimated one to two hours each.
4. One CPU job scores all six runs. Only totals come back.

## Set up, 22 Dec 15:26 GMT, tests renewed 16:00

- **Code:** `visits319.py` (the bank), `pair319.py` (feeds the pairs to stage 301's trainer and stage 228's export, both
  unchanged), `curve319.py` (the stop), `score319.py` (the measures and rules), `job_train.sh`, `job_score.sh`, `submit319.sh`,
  `wait319.sh`. The trainer reads `bank_n4_96` only for the split and the scan size.
- **Tests** (`check319.sh`, recorded in `checks.txt`; the submission sends only files a line there names):
  - The wrapper pairs the right visits in both arms, draws the same visits in both, keeps every reading fixed, serves the same
    scans on the CPU and the GPU, and refuses a swapped arm, a repeated person or an unfinished bank.
  - The whole job on made-up scans (on the CPU), killed after its first save and started again, ends with exactly the weights of
    an undisturbed run, in both arms. On a V100 a repeat is close, not exact (below).
  - The scorer finds a planted gain, reads equal arms as no difference, follows a change only when the code does, and stops when
    gate 3 fails.
  - Stage 251's anatomy reader, really running (`test_reader319.py`, added 16:00): on made-up people with real FreeSurfer rows it finds
    a planted loss of anatomy with the right sign.
  - The trial at full size above: about .3 s a step with both arms side by side on the PC's GPU, about 4 GB of its memory.
- **Dry run:** all checks pass on the cluster's side.
- **Bank:** finished 16:56 in `/data/natalia/longitudinal/bank2v_n4_96` (`build.log`); its check passes (gate 1). All 1,728 scans are
  there; T1 and FLAIR of a visit overlap at .90 or more (middle .965). It holds the first and the furthest visit of the 432 people;
  stage 310 needs each person's nearest visit, so it would have to build its own with the same code.

## Submitted, 22 Dec 16:58 GMT

- The bank and the five scripts were copied and compared by checksum (`submit.log`). Jobs `burden-s319-s42`, `-s1` and `-s2`: one V100
  each, both arms side by side, A100 nodes and h1 to h3 excluded.
- At 17:00 all three wait for a GPU: every V100 is in use.
- 22:51: seed 1 has a GPU, and both arms start as written: 264 training and 63 validation people, 48 left out, the pair check
  (gate 2) passes, the scan alone goes in, .30 s a step.
- 22:54: Run:ai gives that GPU to another user's job, at about step 550 and before the first save (step 1,000). At 22:55 the job has
  a GPU again and trains from step 0; the unfinished runs are in `adni/preempted/`. Seeds 42 and 2 still wait.
- 23:00: both arms of seed 1 have their first save, so a later stop costs about five minutes at most.
- **A new start on a V100 is almost the same run, not a copy.** The stopped attempt and the new one agree in every printed score
  through step 500, but their weights differ by .06% of their size at steps 250 and 500 (arms S and F differ by 10% at step 500).
  Nothing in the rules needs an exact repeat.
- `wait319.sh` runs on the PC (`wait.pid`, `wait.log`). When all six runs are done it submits the CPU scoring job, copies the totals
  back and writes `rules.txt`.
- 23:46 and 23:49: seeds 42 and 2 get a GPU. All six runs are done by 00:43 on 23 Dec, scored by 00:51. Seed 1's was the only stop. (Run:ai
  lists the scoring job as failed; its pod succeeded and its log ends in SCORING DONE.)

## Reading, 23 Dec 00:55 GMT

**No difference, without losing anatomy** (`rules.txt`, `score.json`): 120 people neither arm trained on, three seeds an arm. All gates
pass (gate 3: .988 to .991).

| | S, same visit | F, far visits | F minus S |
|---|---|---|---|
| **steadiness (rule A)** | .931 | .933 | **+.003 [−.001, +.006]**; seeds 42, 1, 2: +.005, −.002, +.004 |
| **anatomy M, whole table, held out (rule B)** | .280 | .258 | **−.022 [−.028, −.017]** |
| anatomy M, own parts, held out | .220 | .204 | −.016 [−.025, −.009] |
| finds the person among the 120 | 99.7% | 100% | |
| stopping step, seeds 42, 1, 2 | 5,750, 5,250, 4,000 | 3,750, 3,250, 4,000 | the last evaluation is at 10,000 |
| effective rank at the stop (T1) | 22.9 to 24.5 | 21.7 to 21.8 | |

- **It is not only a ceiling.** The detection limits were worked out for a steadiness of .70 to .85, and S is already at .931, so at most .069
  was there to win. F wins 4% of that (interval −1% to 9%).
- **The loss of anatomy is real, though under the rule's .03 line.** F reads 8% less than S, and the interval excludes zero. "Without losing
  anatomy" is the rule's wording; anywhere else say "reads anatomy slightly less well".
- **No group hides a gain** (described; S / F): scanner kept .943 / .945, changed .900 / .906; visits that line up better .950 / .952, worse
  .911 / .915. The position check was only for "steadier", so it is not needed.
- **What it means:** over 2 to 8 years, what the two scans of one visit share is nearly all still there at the other visit. Same-visit
  training loses nothing by it, and the usual recipe stands.

**Change, described only (no intervals, not ruled on).** How well the code follows the true change between a person's visits:

| | people | S: R² (slope) | F: R² (slope) |
|---|---|---|---|
| brain volume | 105 | .59 (.78) | .44 (.63) |
| ventricles | 106 | .80 (.86) | .67 (.73) |
| hippocampus | 95 | .45 (.53) | .35 (.45) |
| cortical thickness | 83 | .16 (.21) | .10 (.16) |
| white-matter lesions | 105 | .24 (.45) | .19 (.38) |

- F is lower on all five. The slopes fall by .06 to .15, where −.03 to +.01 was expected.
- The direction is the idea's own prediction: far pairs do not share what changed, so F should lose it. The size is not: the made-up data
  gave −.02 at ADNI's amount of change.
- **Followed up by stage 327 (23 Dec): the fall is real, and about a third of the loss is particular to what changes.**
- **Not a finding yet** (as of stage 319). There are no intervals, the five measures are related, and the people are the same. F also reads still anatomy less
  well and stops earlier, so a general loss of detail could explain it. What would tell: does F lose more on what changes than on what
  lasts, beyond what a less trained S loses?

**Against what was expected:** rule A as expected. Rule B: no loss was expected, a small one was found. Change: nothing measurable was
expected, and all five measures fell.

**Left on the cluster** for a follow-up: a checkpoint every 250 steps for each run (14 GB), the codes and the two-visit bank (3 GB).
