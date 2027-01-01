# Stage 341: do faint shared factors get missed outside our brain scans, and does an autoencoder miss them too?

Rules written 26 Dec 2026, 00:15 GMT, before any network of this stage was trained. Project thread "Plan smaller non-brain image experiment" (a Claude cloud
session working over ssh). This is step 1 of the smaller version of experiment 4 of the paper draft. The plan the user read: https://claude.ai/artifact/GbrYkbnp7FwuoaUZjjg3jh .
The user, 26 Dec 00:09 GMT, on the question "Approve the experiment 4 plan, and let this thread run step 1?": "Yes, build it and run step 1" (new folder on this PC, the pilot, then the
main runs on its card; no commits or pushes; step 2 needs a new yes).

**It uses stage 332's scenes, trainer, reader and terms without changing them** (`causal/stage332/`, desktop session 01d4ef5f, whose notes give the reasons for the scenes). It takes the place of stage 332's test.
New here: an autoencoder, fewer runs, and the comparison of the two losses.

## Questions

1. Does contrastive training miss a faint but visible factor in drawn landscapes?
2. Does an autoencoder miss it too, or is this specific to contrastive training?
3. Does the missed factor add the bias that the cost rule gives?

## Runs (174, all 50,000 steps, random batches)

| | pilot | test |
|---|---|---|
| contrastive (`train332.py`, unchanged) | full strength, seeds 101-103 | 7 sets, seeds 1-10 |
| autoencoder (`train341.py`) | full strength, seeds 101-103 | 7 sets, seeds 1-10 |
| label-trained twin (`train332.py`) | 7 sets, seed 101 | 7 sets, seeds 1-3 |

The 7 sets: full strength; the disc at x 0.1, 0.05 and 0.02; the stripes at the same three.

**The autoencoder.** One per look. The encoder is the contrastive one: the same layers, starting weights (for the same seed), 11 units, scenes, batches, learning rate, gradient clip and steps. The decoder
mirrors it. It learns to rebuild its own look (mean squared error). The picture to rebuild is centred on the average picture of the set and divided by one number, its overall SD, both from 2,000 other scenes, so
that the start is not spent on learning the average. Eleven units leave room for the eight factors and for each picture's own contrast and brightness.

## Pilot

- All eight factors are held in 3 of 3 contrastive runs, and the twin reads each dimmed factor at .60 or more in both looks at every strength. Otherwise the scenes are changed, that is written here, and the pilot is repeated.
- **The autoencoder decides nothing in the pilot.** Its reads are written down. The scenes and its settings are not changed to help or to hurt it. Only a broken run (loss not falling, not finite) is mended.
- No contrastive network and no autoencoder sees a dimmed picture in the pilot.
- The pilot gives the real run time. If step 1 would take more than 24 hours, the user is asked first.

## Rules

**Reading.** Stage 332's reader. *Own part*, *held* (R2 of at least .40 in both looks on the 1,000 held-out scenes) as there. For each loss and set, the length (20,000 or 50,000 steps) at which more codes hold the
factor counts; a tie goes to 50,000. The same for both losses.

**Rule 1. One loss, one factor, one set (ten codes).**
- **Held:** at least 8 hold it. **In part:** 3 to 7. **Missed:** at most 2, and not climbing.
- **Still climbing:** fewer than 8 hold it, and the median read (the lower look) at 50,000 steps is at least .05 above the one at 40,000. Then the ten runs go on to 100,000 steps, once, and are read again, with
  100,000 as a third length and climbing counted from 80,000. If it still climbs, that is its word.
- **No word:** the median of the three twins is below .60 in either look.
- "Missed" means not learned by then. It does not mean never.

**Rule 2. Contrastive training, each factor.** *Missed outside our simulator:* held at full strength and missed at some lower strength. *Not shown:* anything else.

**Rule 3. The two losses,** at the highest strength at which contrastive training misses the factor (only if rule 2 says missed):

| autoencoder there | autoencoder at full strength | word |
|---|---|---|
| held | held | missing it is specific to contrastive training, on these scenes |
| missed | held | both kinds of training miss it |
| missed | not held | the autoencoder does not learn this factor at this width; faintness is not shown to be the cause |
| anything else | any | not settled |

**Rule 4. The cost** (stage 332's rule 3, stage 303's method). For each factor that rule 2 calls missed. *Missing* codes: the ten contrastive runs at that strength. *Holding* codes: the same seeds at full strength.
Each look alone. The step: the one of 10,000, 20,000, 30,000, 40,000 and 50,000 at which the holding codes leave the least mean absolute bias (both looks) when the factor drives neither treatment nor outcome.
- **It costs:** D (missing minus holding, on minus off) is .02 or more with its 95% interval above 0, and the difference with the factor on has its interval above 0.
- **By the amount the rule says:** the bias that goes away when the true factor is supplied, minus price x unread share, has its whole interval inside +-.02.
- **The factor explains it:** with its true value supplied, D's interval lies inside +-.02.
- All three, in both looks: **the cost rule holds here too.** Otherwise each part gets its own word.
- The same numbers for the autoencoder are described, without a word.

## Gates (if one fails, what it covers is not read)

- **Scenes:** stage 332's held-out checksums. **Files:** `scenes332.py`, `train332.py` and `read332.py` are those of 24 Dec (sha256 in `run341.py`).
- **The card:** scenes without noise, first steps and reads agree with the processor's (`check341.py`, before the pilot).
- **Full strength:** contrastive training holds each of the eight factors in at least 8 of 10 runs.
- **Training worked:** all steps; the mean loss over the last 500 steps is at most .60 of the mean over the first 50, in every run.
- **Untrained networks** (step 0) read below .40 for the disc and the stripes at every dimmed strength.
- **The estimate:** with all eight true factors the bias is within +-.03. Leaving the factor out adds .02 or more (interval above 0) when it drives treatment and outcome, and stays inside +-.02 when it does not.

## Described, no word

The other seven factors in every set; reads at every kept step; the autoencoder's rebuild error; the cost for the autoencoder.

## Not covered

One drawing program, one small network, one code width, batches of 32. Late or lost, regions, wider autoencoders and batches of similar scenes are step 2, which waits for the user.
The paper draft's suggested text mentions a 2D pilot of 25 Dec in which whole-scene codes lost a faint disc. This thread has not seen its files or whether it used these scenes. Nothing in these rules was chosen from it.

## Expectation (low confidence)

Contrastive training misses both factors at x 0.02 and holds them at x 0.1. The autoencoder misses them earlier than contrastive training does, because a faint factor adds almost nothing to its error.

---
*Everything above is as written before any network was trained, sha256 `4f63cb1f…`. Below: what happened.*

## Before the pilot, 26 Dec

- **Tests** (`test341.py`): six, all pass. The autoencoders trained side by side equal each one alone, and start from the contrastive runs' encoder.
- **The card** (`check341.py`, `out/check.txt`): all ok. **One bar was changed before the pilot:** the first version compared raw codes and failed for the contrastive and label-trained
  networks. Their losses ignore the shift and size of a unit, so rounding alone moves the last layer's bias. The check now compares standardized codes (they differ by 4e-4 after moving by 5.7). The reads agreed to 3e-13 either way.
- **The bias test** (`cost341.py try`): made-up codes that lack the disc cost +.057 / +.059, by the rule. Made-up codes that hold it cost nothing.
- **The chain** (`chain341.sh`): pilot, its rule, then the test only if the pilot passes, the autoencoder's loss fell to .60 or less, and the test should take under 24 hours; then rules 1 to 3 and rule 4.

## Pilot, 26 Dec, 00:19 to 00:45 GMT: passes (`out/pilot.txt`)

- **Contrastive, full strength:** all eight factors held in 3 of 3 runs (.78 to .91). **Twin:** finds the disc and the stripes at every strength (lowest .62: the disc at x 0.02, ink).
- **Autoencoder, full strength (decides nothing):** six clear factors held in 3 of 3, the disc in 2 of 3, **the stripes in 0 of 3** (.00), although its loss fell to .05 of its start. So rule 3 may well say of the
  stripes that this autoencoder does not learn them at this width. As the rules say, nothing is changed because of this.
- The test started by itself: at most about 3.4 hours of training.

## Result of step 1, 26 Dec, finished 04:17 GMT (`out/rules.txt`, `out/cost.txt`, `out/recheck.txt`)

All gates pass. Three settings were still climbing at 50,000 steps and went on to 100,000, as rule 1 says: contrastive with the disc and with the stripes at x 0.05, and the autoencoder at full strength.

| how many of 10 codes hold it | full | x 0.1 | x 0.05 | x 0.02 |
|---|---|---|---|---|
| disc, contrastive | 10 | 10 | 10 (at 100,000; 4 at 50,000) | **0** |
| disc, autoencoder | 7 (at 100,000) | **0** | **0** | 0 |
| stripes, contrastive | 10 | 10 | 10 (at 100,000; 6 at 50,000) | **0** |
| stripes, autoencoder | 7 (at 100,000; 1 at 50,000, still climbing) | **0** | **0** | 0 |
| twins, median R2, disc / stripes | .84 / .85 | .82 / .84 | .78 / .82 | .63 / .72 |

- **Rule 2: both factors are missed outside our simulator,** at x 0.02, within 50,000 steps. Labels find them there.
- **Rule 3, both factors: the autoencoder does not learn the factor at this width; faintness is not shown to be the cause.** It misses the bar at full strength by one run (7 of 10, bar 8). So the rules do not let us
  say "both kinds of training miss faint factors".
- **Rule 4, both factors, both looks: the cost rule holds here too.** Losing the disc adds +.054 [.048, .060] / +.052 [.046, .058], the stripes +.054 [.049, .060] / +.053 [.048, .059] (painted / ink). What goes away with the true
  value differs from the rule by -.002 / -.004 and -.007 / -.007. With the true value given, D is at most +.001.
- The six clear factors are held in 10 of 10 runs in every set, by both losses.

**Seen, no rule for it**
- **The autoencoder misses a factor that contrastive training holds.** At x 0.1 and x 0.05: 10 of 10 against 0 of 10, for the disc and for the stripes. (The autoencoder was read at 50,000 steps there, and was not climbing.)
- **"Missed" at x 0.02 may well be "late".** Contrastive runs learn the disc after about 10,000 to 20,000 steps at x 0.1 and after about 50,000 to 80,000 at x 0.05. If time goes with one over strength squared
  (stage 326), x 0.02 needs roughly 300,000 steps or more. So the 300,000 steps planned for "late or lost" are too few to tell. The label-trained network of stage 332's trial runs needed under 1,500 at x 0.05.

**Checks.** Another reader (stage 96's, scikit-learn) on the 140 last codes gives the same count in 13 of 14 settings; the autoencoder's disc at full strength is 6 instead of 7, which changes no word.

**Against the expectation.** Right: contrastive misses both at x 0.02 and holds them at x 0.1, and the autoencoder misses them earlier. Not foreseen: the autoencoder falls short even at full strength.
