# Stage 316: do E's parcel networks agree between seeds as C's do, once they train for longer?

Rules written 22 Dec 2026 13:34, before any code or result. The user: "Set it up" (to "Train a few of E's parcels for longer to test
this?"), after asking why E's parcels agree less between seeds.

## Why

Stage 300's notes, last section: E's single-parcel networks look unfinished at 20,000 steps. Their final loss is 4.4 (pure
guessing gives 6.93) and still falling; C's ends at 1.3 after 40,000 steps. But that compares set-ups which differ in the network,
the steps, and training alone or together, and among E's own runs a lower loss does not go with higher agreement. This stage changes
one thing: how long E's networks train.

## Runs

- **Stage 300's command, unchanged but for the number of steps: 80,000 instead of 20,000.** The learning rate is constant and the
  step count only sets when training stops, so every run passes through stage 300's 20,000-step point. The comparison is within runs.
- **Why 80,000:** C reached E's 20,000-step loss after about 9,250 steps (median of the 15 parcels without g09; 9,200, 9,250, 12,200
  and 9,650 in the four trained here). At that pace E reaches C's 40,000-step loss after 66,000 to 87,000 steps.
- **Parcels**, chosen from stage 300's results: g01 and g05 (the two largest gaps to C), g10 (the lesion's parcel), g11 (E's lowest
  final loss, and still a gap). g02 and g12 have no gap to close.
- **Seeds** 166, 167 and 168: 12 runs, one per Run:ai job, on stage 300's GPU type (Tesla V100-SXM2-32GB). About 6 hours each
  (.25–.30 s a step).
- **Trainer:** stage 301's copy (74919e5963e4). It trains as stage 267's does, and saves its whole state every 1,000 steps, so a job
  that Run:ai moves carries on. The network is kept every 2,000 steps.
- **Codes** of the 1,000 test subjects and of the first 1,000 training subjects, at every 10,000 steps.

## Measure and rule

- **a**: stage 184's seed agreement, as in stage 300 (`seeds300.py`'s functions): per parcel the median over the 6 ordered pairs of
  seeds, T1 and FLAIR averaged.
- Per parcel, **the share of the gap closed** = (E's a at 80,000 − E's a at 20,000) / (C's a at 40,000 − E's a at 20,000), all on
  seeds 166–168. The start, from stage 300: E .810, .850, .890, .872 and C .984, .983, .966, .975 (g01, g05, g10, g11).
- **The rule reads the median share over the four parcels:**
  - **.75 or more:** unfinished training explains most of it.
  - **.25 to .75:** it explains part of it.
  - **below .25:** it does not explain it.
- **Unless E is still unfinished at 80,000.** A parcel is finished when its loss (last 500 steps, median over seeds) is no more than .5
  above C's final loss there, or fell by less than .1 over the last 10,000 steps. If two or more parcels are unfinished, a share
  below .75 reads **not settled**.
- **Noise, checked before writing this:** with E's codes of stage 300, another three of its five seeds give a median share between −.28
  and +.21 (5–95%: −.19 to +.15) where nothing changed; with C's codes, a fully closed gap reads .97 to 1.04. These runs keep
  the same seeds, so their noise is smaller.

## Gates

- **S, the same runs carried on:** the new codes at 20,000 steps against stage 300's stored blocks (same parcel and seed). Equal
  (largest gap 1e-3 SD): the same runs. If not, each parcel's a at 20,000 must be within .05 of stage 300's on these seeds in at
  least three of the four parcels; otherwise nothing is read until the reason is found.
- **W:** each job refuses another trainer, another bank manifest or another GPU type.
- **All 12 runs** are done before the rule is read.

## Described, no rule

- a, the same seed's other view (w), and the shares explained by the seven factors and by scan style, at every 10,000 steps, against the
  loss; C's at 20,000 and 40,000 steps on the same parcels and seeds.
- **Memorising:** the matching loss on 1,000 training and 1,000 test subjects, computed the same way from the stored codes
  (each subject with its 31 nearest neighbours, no jitter). If the test loss rises while the training loss falls, the step with the
  lowest test loss is named.
- What each block reads of the seven factors (stage 300's per-parcel reader) at 20,000 and 80,000 steps; burden in g10 above all.

## Expected

Most of it: a share of about .8, a .95–.97, final losses 1.0–1.8, scan style under .03, burden in g10 within .05 of its 20,000-step
value, and little memorising.

## What it would change

- **Most or part:** E's seed agreement, and stage 300's E-against-C comparison of it, hold only for 20,000 steps. A regional code
  from E should train for longer.
- **Not:** the next suspect is E's network itself (no normalisation, one weight per position). That test is not planned here.
- Nothing is retrained for the other 12 parcels, and stage 305's ADNI runs (their own stopping rule) are not touched.

## Files and tests (22 Dec 13:49, before any submission)

- `job316.sh` (abb857a8b5b5): one parcel and seed on Run:ai. A moved job carries on from its last save. A trainer that ends in an error is
  started again from that save; the third error ends the job with a FAILED mark, so it cannot repeat for ever.
- `codes316.py` (734b811d5cbd): the codes at the kept checkpoints, loaded as stage 277's bundler loads a finished run.
- `score316.py` (e2b360e61b64): the rule, gate S and the descriptions.
- `wait316.sh` (0b51aba2b084): copies the codes, logs and reports back when all 12 runs are done, and scores once.
- `submit316.sh`: checks, then 12 jobs. Run only after the user's OK. `DRY=1` only checks.

**Tested on the PC:**
- The job (`test_job316.sh`, 120-step runs on the RTX 3090 in a stand-in cluster folder): a run from start to end, its codes equal to stage 277's
  bundler's; a finished run left alone; a run killed after step 50 and carried on from step 40; three errors, then it stops; another
  GPU type refused. All pass.
- The scorer (`test_score316.py`): the rule's lines, "finished", gate S, and the matching loss against the trainer's own function. The first
  version of that loss left out that the trainer standardizes each unit over the batch; found by this test and corrected.
- Two rehearsals with known answers: C's codes as E's 80,000-step codes read a share of 1.00 ("explains most of it"), E's unchanged
  codes 0.00 ("does not explain it"). a equals stage 300's stored values for every pair of seeds (largest difference 7e-15).
- The watcher, against a stand-in cluster: it stops without scoring when a run has failed, and copies, compares and scores (4 minutes) when
  all 12 are done. Its first version never saw an answer while no run had been restarted (`grep -c` ends with an
  error when it counts none); corrected.

## Submitted (22 Dec 13:57)

The user: "Submit the 12 jobs". `submit316.sh` passed every check again and submitted `burden-s316-{g01,g05,g10,g11}-s{166,167,168}` (output in
`logs/submit.log`). `wait316.sh` started from memory (`wait.pid`, `logs/wait.log`).

**Start (14:01).** One of the 12 jobs is training (g01, seed 166, since 13:58, on a V100). The other 11 wait: all 24 V100s are in use.

**Not exact copies of stage 300's runs.** This first run's log equals stage 300's for the same parcel and seed up to step 500 (every
printed loss). At step 501, when the neighbour batches are rebuilt, it first differs, in the third decimal (lesion_position .786 against
.785, burden .865 against .864). So E's training is not repeatable to the last bit on these V100s, as stage 301 found on the RTX
3090. Gate S will therefore most likely be read by its second line (a at 20,000 steps within .05 of stage 300's in at least three
of four parcels). The rule is not affected: it compares each run at 20,000 and at 80,000 steps with itself.

## Read (scored 23 Dec 02:05, read 11:48)

All 12 runs ended by 01:59; none was stopped or moved. `run/score.txt`, `run/score.json`.

**Rule: unfinished training explains part of it. The median share of the gap closed is .52.**

| parcel | a, E at 20,000 | a, E at 80,000 | a, C at 40,000 | share | E's loss at 80,000 | C's final loss | E finished |
|---|---|---|---|---|---|---|---|
| g01 | .839 | .882 | .984 | .30 | 1.88 | 1.25 | no |
| g05 | .839 | .922 | .983 | .58 | 1.79 | 1.22 | yes |
| g10 | .895 | .936 | .966 | .58 | 1.13 | 1.32 | yes |
| g11 | .887 | .927 | .975 | .46 | 1.18 | .89 | yes |

- **Gate S passes by its second line**, as foreseen at the start: these are not stage 300's runs carried on (largest gap 6.2 SD), but a at
  20,000 steps is within .03 of stage 300's in all four parcels. With stage 300's own runs as the start the share is .54.
- **Only one parcel (g01) is unfinished;** the "not settled" clause needs two.
- **More steps would probably not close the rest.** From 50,000 steps on a stays level (.924, .921, .926, .925) while the loss still falls
  (1.97 to 1.49).
- **What is left is seen by one scan only, and is not scan style.** s = w = .74 (C .95 and .96); style's share fell from .10 to .01. What it
  is was not measured.

**Described (no rule): the blocks also get fuller.** Own parts, weaker view, median of three seeds; E at 20,000 / E at 80,000 / C at 40,000:

| parcel | brain | thickness | sulcal | burden | temporal |
|---|---|---|---|---|---|
| g01 | .55 / .64 / .65 | .49 / .66 / .65 | .53 / .57 / .56 | | |
| g05 | .51 / .66 / .66 | .33 / .66 / .65 | .57 / .61 / .60 | | |
| g10 | .42 / .70 / .63 | .27 / .67 / .64 | .50 / .60 / .56 | .43 / .45 / .10 | |
| g11 | .52 / .62 / .60 | .58 / .79 / .73 | .76 / .81 / .73 | | .83 / .86 / .82 |

- At 80,000 steps E's blocks are level with C's or above in every factor a parcel shows (lowest difference −.01).
- A second reader (`check316.py`, own code and folds, `run/check.txt`) agrees within .02 and shows when it happens: most of the gain is there at 30,000
  steps, all of it by 50,000 (g10 thickness .25, .59, .67, .68 at 20,000, 30,000, 50,000 and 80,000).
- **So E's low thickness and brain reads in single parcels (stages 293 and 300) were short training, not the network.**
- **Memorising:** the matching loss on test subjects falls from 3.12 to 1.61, level from about 50,000 steps; on training subjects it goes on
  to 1.10. A gap opens, but new subjects do not get worse.

**Expected against found:** share about .8 (.52) and a .95–.97 (.925) were too high. Loss 1.0–1.8 (1.49), style under .03 (.01) and burden in g10
within .05 (+.02) held. Little memorising: partly.

**What it changes**
- E's region networks with look-alike batches should not be stopped at 20,000 steps; 50,000 is enough for what they read.
- Stage 300's comparison with the whole-brain codes (sulcal −.07 and −.09) is for 20,000 steps. A code of all 16 parcels trained longer has
  not been made.
- Why the other half of the gap stays is open: E's network itself, or that each parcel trains alone (C's 16 train together).
- **Stage 326's session was told** (23 Dec 11:51; the user: "Warn it"): its 80 look-alike region runs are planned at 20,000 steps, and its loss gate
  (at most .60 of the step-50 loss) lets unfinished runs through: these were at .33–.46 at 20,000 steps and .14–.25 at 50,000. Any change to that stage
  is for its session and the user.
