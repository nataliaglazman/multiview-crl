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
