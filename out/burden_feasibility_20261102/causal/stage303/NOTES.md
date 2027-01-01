# Stage 303: does a lost, linked factor cost what the cost rule says?

Rules written 22 December 2026 at 01:38 GMT, before any code or result of this stage. Desktop session 43e31927. The
user: "yes, write the rules for both causal tests". **Nothing runs until the user has checked these rules.** No
training, no new scans, no real data. This is experiment 2 of the MVP paper draft.

## Question

Stage 279 redrew the simulated scans with sulcal width 20 times fainter (dataset S1). All 20 codes trained on S1 lost
sulcal width. Do those codes bias a treatment-effect estimate by the amount the cost rule predicts?

- **Cost rule:** extra bias = price × unread share.
- **Unread share (U):** the part of a factor that cannot be predicted from the code. It is 1 − R² for the whole factor,
  read with stage 96's kernel reader. 0 means fully known, 1 means not known at all.
- **Price (κ):** the bias added per unit of unread share. It comes from the true factors alone: the bias added by
  leaving sulcal width out, divided by the share of sulcal width that the six other true factors do not predict.
- **What is new:** sulcal width is linked to other factors, so they can partly stand in for it. Stage 298's spot was
  linked to nothing.

## What is already known (22 December, before these rules)

| | 8 units, T1 / FLAIR | 10 units, T1 / FLAIR |
|---|---|---|
| S1 codes: sulcal width's own part, R² | −.09 / −.08 | −.10 / −.10 |
| Main-dataset codes: the same | .72 / .76 | .79 / .83 |
| S1 codes: unread share of whole sulcal width | .72 / .72 | .73 / .73 |
| Main-dataset codes: the same | .20 / .17 | .15 / .12 |

- True factors only: leaving sulcal width out adds about .068 of bias. The six others leave .655 of it unpredicted. So
  the price is about .104.
- Stage 95: complete main-dataset codes leave a bias of .067 / .057, incomplete ones .115 / .113.
- **The rule already fits stage 298's codes, checked after its results were known.** Across 80 readings (40 codes, two
  scans), the bias that disappears when the true spot is supplied follows the spot's unread share (r = .99, about .10
  per unit). The misses average .003 (`prior/`). This stage is the first test with the rule fixed beforehand.
- No effect has been estimated with an S1 code.

## Design

Stage 298's, with sulcal width in place of the spot.

- **Codes (45):** S1 at 8 and 10 units, seeds 6–15 (20 codes). Main dataset at 8 units, seeds 6–15 (10 codes), and at 10
  units, seeds 36–40 and 66–75 (15 codes, all complete). Every code is used, whatever it kept.
- **People:** the same 1,000 simulated test subjects in both datasets.
- **Tasks:** 100 simulated treatment studies (seeds 0–99), true effect 1, made as stage 298 made them. Each comes in
  two versions. **On:** sulcal width drives both treatment and outcome. **Off:** it drives neither, and nothing else
  changes.
- **Estimator:** stage 298's, unchanged (`estimate_ate`, learner `rbf`, clip .025, seed 0, the same five folds).
- **Adjustment:** the code plus the three non-image covariates, with and without the true sulcal width beside it.
- **Controls:** nothing; the covariates alone; covariates plus the six other true factors; covariates plus all seven.
- About 36,800 fits. Stage 298 ran 32,000 in 18 minutes on 7 low-priority CPU workers.

**What is computed.** Bias is the mean estimate minus 1.

- `G` = bias of the S1 codes − bias of the main-dataset codes, at the same width. `D` = G (on) − G (off).
- `C` = the bias that disappears when the true sulcal width is supplied to an S1 code, on − off.
- Intervals are 95%, from 10,000 draws over training seeds and tasks together (`default_rng(303)`). At 8 units the two
  datasets share seeds and are drawn as pairs. At 10 units they are drawn separately. κ and U are recomputed in each
  draw. The people stay fixed.

## Rules

- **R1, the loss costs.** D is .02 or more with its interval above 0, and G (on) has its interval above 0. This must
  hold at both widths in both scans.
- **R2, by the amount the rule says.** Over the 20 S1 codes, the whole interval of C − κU lies inside ±.02, in both
  scans. If the interval lies wholly above .02, "costs more than the rule". Wholly below −.02, "costs less". Otherwise
  "unresolved".
- **R3, the missing factor explains it.** With the true sulcal width supplied, D's interval lies inside ±.02 at both
  widths in both scans.

| Result | Verdict | What the paper may say |
|---|---|---|
| R1, R2 and R3 pass | **The cost rule holds** | For trained codes, a lost confounder costs in proportion to what the code cannot predict of it, linked or not. |
| R1 and R3 pass, R2 does not | **It costs, but not by the rule** | The loss biases the estimate. The rule is kept for true factors only, and the direction of the miss is given. |
| R1 does not pass | **No clear cost** | The rule is dropped for trained codes. |
| Anything else | **Unresolved** | Each rule's own word, no headline. |

## Predictions, fixed now

- C is about .075 in both scans. If links gave no discount it would be about .104, which R2 would catch.
- D is about .054 / .057 at 8 units and .060 / .063 at 10.
- With the true sulcal width supplied, D is about 0.
- I expect all three rules to pass (confidence: R1 and R3 high, R2 fairly high).

## Gates (any failure stops the stage before the codes are read for bias)

1. All 45 files are present, hold the same 1,000 people in the same order, and list sulcal width as factor 7 of 7.
2. Sulcal width's own part reads below .40 in all 20 S1 codes and matches stage 279's scores within .001.
3. On and off differ only in sulcal width's coefficient, and the true effect is exactly 1.
4. With the true factors, leaving sulcal width out adds .02 or more when on (interval above 0) and stays inside ±.02
   when off. With all seven, the bias is within ±.03.

## Limits

One simulator, one lost factor per code, and every factor has the same direct effect on treatment and outcome. The
result is about these 1,000 simulated people.

## Files

Writes `causal/stage303/` only. `prior/` holds the two checks quoted above and their output. Reads the 45 code files and
stages 96, 279 and 298 without changing them.

`prior/draft/` holds two quick calculations quoted in the paper draft (1 mm scans, false links). This stage does not use
them.

---

*Everything above this line is as saved on 22 December 2026 at 01:38 GMT (kept byte for byte in `rules_v0.md`, sha256 `15040200…`).
Everything below was added on 23 December.*

## Go-ahead, 23 December 2026

- The user was shown this line: "Experiment 2: bias when sulcal width is lost completely (our rule says +.06). 20 minutes; rules await
  your check". They were then told it was "waiting for you to check its rules". They answered: "can you plan experiments 1-5 and run
  them? preferably in separate sessions". This is run 3 of that list.
- The list was given at 12:45 GMT. The answer reached this stage at 13:06 GMT through desktop session 43e31927, which started the
  session that runs it.
- It does not cover commits, pushes, deleting anything or any cluster job.

## Filled in on 23 December at 13:11 GMT, before any code of this stage ran and before any result

The rules leave these open. Nothing above is changed.

- **Price (κ), its top line:** the bias added by leaving sulcal width out, *on − off*, because `C` is also on − off. The check in `prior/`
  (`calib298_intervals.py`) did the same. The price from the on studies alone is shown beside it.
- **Price, its bottom line:** what the six other true factors do not predict (.655), read as in `prior/unread.py`.
- **Unread share (U):** read as in `prior/unread.py`, all seven factors at once, because the rules quote its table. Reading sulcal
  width alone is shown beside it.
- **Draws:** each draw takes 10 of the seeds 6–15, then 15 of the main dataset's 10-unit seeds, then 100 of the studies. The first list
  serves the S1 codes at both widths and the main 8-unit codes, as stage 298 reused its lists. The 20 S1 codes count equally.
- **Main dataset at 8 units:** stage 279's arm M. Its ten codes equal the original ones (stage 76 B) in every number (checked today).
- **"Inside ±.02"** is strict, as in stage 298.
- **Where it runs:** the Mac, if it repeats 200 saved stage 298 estimates within .0001 each. If not, the lab PC at low priority.
- **Shown beside the rules, no word:** `D` against what the cost rule gives for it, κ × (U of the S1 codes − U of the main codes). Each
  code's own `C` against κU.

## Gates, 23 December, 13:15 to 13:18 GMT: all four pass

- **The Mac repeats stage 298:** 200 saved estimates, largest difference 4e-10 (`out/repeat.txt`). So everything ran on the Mac, on 7
  low-priority workers.
- **Tests on made-up people** (`test303.py`): seven, all pass on the Mac and on the lab PC. The studies and the estimate equal stage 298's
  own code. Made-up codes that lost a linked factor cost .0685, and the rule gave .0681.

1. **Files.** 45 codes, the same 1,000 people in the same order, sulcal width is factor 7 of 7.
2. **Lost in S1.** Sulcal width's own part reads −.05 at most in the 20 S1 codes (bar: below .40). It matches stage 279 within 4e-12.
3. **On and off.** In all 100 studies only sulcal width's weight changes (to 0), and the true effect is 1 for every person.
4. **The studies can show it.** With the true factors, leaving sulcal width out adds +.076 [.067, .086] when on and −.000 [−.003, +.002]
   when off. With all seven, the bias is −.006 / −.008 (on / off).

The unread shares repeat the table above to every digit it gives.

## Result, 23 December, 13:22 GMT

**Verdict: the cost rule holds.** R1, R2 and R3 pass (`out/rules.txt`).

| Mean bias, T1 / FLAIR | 8 units, lost it (10 codes) | 8 units, kept it (10) | 10 units, lost it (10) | 10 units, kept it (15) |
|---|---|---|---|---|
| Sulcal width drives treatment and outcome | .132 / .133 | .078 / .076 | .132 / .132 | .068 / .066 |
| It drives neither | .050 / .050 | .050 / .051 | .050 / .050 | .044 / .045 |
| It drives both, and its true value is supplied | .052 / .052 | .048 / .047 | .052 / .052 | .046 / .046 |

- **R1, the loss costs: passes.** `D` is +.054 [.045, .063] / +.058 [.048, .067] at 8 units and +.059 [.052, .067] / +.062 [.054, .070]
  at 10. `G` (on) has its interval above 0 in all four.
- **R2, by the amount the rule says: passes.** Supplying the true sulcal width takes `C` = .080 [.072, .090] / .080 [.071, .089] of bias
  away. The rule says .084 / .084 (price .116 × unread share .72). The difference is −.004 [−.009, +.001] in both scans.
- **R3, the missing factor explains it: passes.** With the true value supplied, `D` is between −.001 and +.000. Every interval lies inside
  ±.003.
- **The links matter.** If the other factors could not stand in for sulcal width, losing it would cost the full price, .116. It costs
  .080, because the codes still predict 28% of it from the others.

### Against the predictions

| T1 / FLAIR | Predicted | Found |
|---|---|---|
| `C` | about .075 | .080 / .080 |
| `D`, 8 units | .054 / .057 | .054 / .058 |
| `D`, 10 units | .060 / .063 | .059 / .062 |
| `D`, true value supplied, 8 and 10 units | about 0 | −.001 / −.000 and −.001 / +.000 |
| Rules | all pass | all pass |

**Two misses.**
- **The price is .116 [.102, .131], not about .104.** Leaving sulcal width out adds .076 in these studies, not the .068 quoted above. I
  could not find how the .068 was made: stage 95's folds give .078 on the same studies, and stage 298's eight-factor studies give .056.
  The rules say to measure the price here, so the reading uses .116. With the quoted price R2 passes too (+.005 [−.004, +.015] / +.005
  [−.004, +.014]).
- **The rule gives a little too much for the gap between the two kinds of code** (described, no rule). It gives .061 / .064 and .067 /
  .071 for `D`. What was found is .007 to .009 smaller, about a tenth, and all four intervals of the difference lie below 0. Codes that
  lost the factor cost .003 to .005 less than the rule says. Codes that kept it cost .002 to .004 more. So the rule gives the size, not
  the exact value.
- These two cancel, which is partly why `D` landed so close to the prediction.

### Checks

- **Second script** (`recheck303.py`, `out/recheck.txt`): 1,500 of the 36,000 estimates made again in plain NumPy, with its own simulation
  and solver. Mean difference −1e-6, largest .0013. The largest come from the usual solver stopping early: run to the end, it agrees
  within 3e-7.
- The same script recomputes every number of R1, R2 and R3 from the saved table with other random draws: the same means, intervals within
  .001, the same words.
- **The choices the rules left open do not matter.** Price from the on studies alone: C − κU is −.003 / −.003. Sulcal width read alone:
  −.002 / −.002. Both pass.
- Over all 90 readings (45 codes, two scans), each code's own `C` follows price × unread share with r = .998. The largest miss is .011.

## Limits found on the way

- **The price needs the true factors.** A real study does not have them. So the rule explains a bias. It does not correct one.
- **Four of the ten 8-unit main codes miss something else**, mostly lesion burden (seeds 7, 8, 9 and 14, stage 279). So they carry more
  bias for another reason (.079 to .135). `D` and `C` subtract that. The 10-unit codes are the cleaner pair for a figure: all 15 main ones are complete, and no
  dot overlaps (lost .111 to .157, kept .049 to .092).
- The S1 codes and the main codes were trained on different scans. R3 says nothing else in them matters for this comparison.
- One way of adjusting, with a fixed penalty. Stage 329 looks at a gentler one.

## What the paper may say

From the table: for trained codes, a lost confounder costs in proportion to what the code cannot predict of it, linked or not. Add: within
.02, and here about a tenth less than the rule gives for the gap.

Places to change in the draft (not edited here): the two "[Pending, experiment 2]" notes (abstract and Section 4.4), "the one test planned
in advance" in 4.4 (now two), the numbers for 4.4 in "Details and checks", and the experiment table (2 is done, so 3, 4 and 22 remain).

## Files added on 23 December

- `cost303.py` (repeat, gates, codes, read), `test303.py`, `recheck303.py`, `rules_v0.md` (the rules as first saved).
- `out/result.json`: everything the rules read, and under `codes` one row per code and scan (90) with `bias_on`, `bias_off`,
  `bias_on_given`, `bias_off_given`, `sulcal_own_part` and `sulcal_unread`. A panel with one dot per run can be drawn from it.
- `out/codes.csv` (36,000 estimates), `out/controls.csv` (800), `out/unread.json`, `out/gates.txt`, `out/rules.txt`, `out/recheck.txt`.
- To repeat (about 6 minutes on the Mac): `python cost303.py repeat 5`, `gates 7`, `codes 7`, `read`, then `python recheck303.py`.
  `codes` will not overwrite a table that is there.
