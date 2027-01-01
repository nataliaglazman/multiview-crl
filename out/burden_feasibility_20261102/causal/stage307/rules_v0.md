# Stage 307: what does a shortcut cost?

Rules written 22 December 2026 at 09:51 GMT, before any code or result of this stage. Desktop session b0feb7a8, a fork of session
43e31927. The user: "yes, write the rules and run it on the existing codes". No training, no new scans, no real data. Runs on the Mac.

## Question

A contrastive code is trained to match a person's T1 scan to the same person's FLAIR. An easy feature that both scans show can do much
of that matching. Does such a feature push other factors out of the code? What does that cost a treatment-effect estimate? Does the
cost rule give the size?

**Words used here.**
- *Shortcut:* an easy feature that solves the training task, so the network learns the other features less well. Here it is the place
  of the lesion. The place is a real feature that both scans share. It is not a false one.
- *Random-place codes:* the 19 codes trained on `bank_causal_nofield`, where each person's lesion sits at a random place. 12, 13, 14 or
  16 units a scan (stages 79 and 85).
- *Fixed-place codes:* the 15 codes trained on `bank_causal_nofield_fixedpos`, where every lesion sits at the same place. 10 units a scan
  (stages 85 and 97). The people and their seven factors are identical in the two datasets.
- *Own part:* what a factor carries beyond its causes in the graph. Read with stage 96's kernel reader, as R² on held-out people.
- *Study:* one simulated treatment study on the same 1,000 test people. The true effect is 1. *Bias* is the mean estimate minus 1.
- *Unread share:* 1 − R² for what drives treatment and outcome in a study, read from the code by the same reader.
- *Price:* the bias when nothing from the scans is adjusted for.
- *Cost rule:* bias left = price × unread share.

## What is already known (before these rules)

- None of the 19 random-place codes is complete (every own part at .40 or more). All 15 fixed-place codes are (stage 116).
- In the ten random-place codes of 13 units, the weakest own parts are lesion burden (.30 to .39) and sulcal width (.23 to .44), read
  with straight lines from one scan. The other nine hold the lesion's place at R² .82 to .94.
- **One earlier run of each kind** (10 units, ordinary batches), own parts from T1, fixed → random place: ventricle .49 → .29, burden
  .46 → .33, thickness .59 → .20, sulcal .50 → .07, temporal .75 → .78, left–right .76 → .79. The random-place run matched 98% of
  people's scans, the fixed-place run 71%. Bias with one scan: .22 / .23 against .16 / .14.
- **All 34 codes used batches of similar people**, a harder task that was brought in to stop easy matching. So their losses may be
  smaller than in that single run.
- Ten of the fixed-place codes, both scans, all seven factors: bias .064. Nothing from the scans: .599.
- No effect was ever estimated with one of the 19 random-place codes.

## Design

- **What drives treatment and outcome:** the six factors other than lesion burden. Burden is left out because a lesion that moves is
  harder to measure for any model, so losing it would not show crowding. The other six are equally visible in the two datasets.
- **Studies:** 100 (`simulate_tabular`, seeds 0–99, effect 1, confounding 1, overlap .1). The same ones for every code.
- **Adjustment:** both scans' codes side by side, plus the three non-image covariates.
- **Estimator:** the benchmark's (`estimate_ate`, learner `rbf`, clip .025, seed 0, five folds). Unchanged.
- **Intervals:** 95%, 10,000 draws over the codes within each group and over the studies together (`default_rng(307)`). The people stay
  fixed.

**What is computed.** `G` = bias of the random-place codes − bias of the fixed-place codes. `P` = price × (mean unread share of the
random-place codes − that of the fixed-place codes), with price and shares recomputed in every draw.

## Rules

- **R1, which factors go.** A factor is *held less* if its own part, read from both scans, is at least .10 lower on average in the
  random-place codes, with the interval above 0. Two or more of the six: **several**. One: **one**. None: **none**.
- **R2, it costs.** G is .02 or more, with its interval above 0.
- **R3, the cost rule gives the size.** The whole interval of G − P lies inside ±.02. Wholly above .02: "costs more than the rule".
  Wholly below −.02: "costs less". Otherwise "unresolved".
- **R4, the lost factors explain it.** With the true values of the factors that R1 names supplied to both groups, G's interval lies
  inside ±.02. Not read if R1 says none.

| Result | Verdict | What the paper may say |
|---|---|---|
| R1 several; R2, R3, R4 pass | **The shortcut costs, and the rule prices it** | An easy feature that both scans share makes a contrastive code hold several other factors less well. That biases a treatment-effect estimate by about what the unread share predicts. |
| R1 one; R2, R3, R4 pass | The same, for one factor | As above, naming the factor. |
| R2 does not pass | **No clear cost** | The codes are less complete, but this did not clearly bias the estimate. |
| R2 passes, R3 does not | **It costs, but not by the rule** | The direction of the miss is given. |
| R2 passes, R4 does not | **Something else also costs** | The held-less factors do not account for the whole bias. |

**Fixed addition.** If R3 says "costs more", the main studies are repeated once with penalties tuned by cross-validation (stage 304's
quick check U2). Described only.

## Expected, fixed now

- G about +.04, between .02 and .07.
- Sulcal width is held less (near certain). Then thickness (a little over even), ventricle size (about even), temporal (one in four).
  Left–right and brain size are not. So "several" is a bit more likely than "one".
- R2 passes (fairly high). R3 passes (moderate). R4 passes (fairly high).

## Gates (any failure stops the stage before the random-place codes are read for bias)

1. The 34 files hold the same 1,000 people, factors, own parts and graph (checked: no array differs), all at step 20,000.
2. The estimates that stage 304 saved for the ten fixed-place codes of seeds 66–75 (seven factors, seeds 0–9, both scans) repeat within
   1e-5.
3. The kernel reader repeats stage 116's saved weakest own part of all 34 codes within .001.
4. With the true factors the mean bias is within ±.03. With nothing from the scans it is at least .30.
5. **Made-up codes.** Codes built from the true factors, where one group holds sulcal width and thickness less well: every rule passes.
   Two groups built alike: R1 says none and R2 does not pass. The unread share is wrong by a set amount worth .04 of bias: R3 does not
   pass.

## Described, no rule

All seven factors as drivers. One factor at a time, beside what the rule predicts for it. One scan alone. How many people each code
matches across scans. The eleven fixed-place codes of 12 and 16 units, to see that width is not the reason.

## Side check: is it a benefit that either scan will do?

The user, 22 December: "are there any other benefits from having the whole-brain contrastive code?". Yao et al.'s theorem says a
perfectly trained contrastive code is the same function of the shared factors from either scan. An autoencoder's code need not be. On
ADNI (stage 138) a readout fitted on T1 codes works on FLAIR codes with .99 to 1.07 of its accuracy. Is that worth anything to an
effect estimate?

- **Mixed study:** every person has one scan only, T1 or FLAIR. *At random:* half and half. *Linked:* treated people have FLAIR with
  probability .8, untreated people with .2, as when two hospitals scan and treat differently.
- **Codes:** ten contrastive and ten autoencoder codes of 10 units (seeds 66–75, fixed place). Principal components with 64 and 128
  units, which catch up with the contrastive code on average when everyone has both scans (stage 306).
- **Three ways to use a mixed set of codes:** *as one*, everyone's code in the same columns, as it comes. *Mapped*, FLAIR codes moved
  into the T1 code's space (and the reverse) by a linear map fitted on 800 other people who have both scans. *Apart*, separate columns
  for T1 and FLAIR, zeros for the missing scan and a column that says which. The contrastive code is only used as one. Each other code
  gets whichever way leaves the least bias, chosen afterwards, which favours it.
- **Studies:** all seven factors, seeds 0–99, 1,000 people.
- **Mixing loss:** bias in the mixed study − the mean of the biases when everyone has T1 and when everyone has FLAIR.
- **M1, either scan will do:** the contrastive code's mixing loss has its whole interval inside ±.02, in both kinds of study.
- **M2, the others pay for mixing:** another code's mixing loss minus the contrastive code's is .02 or more, with its interval above 0:
  *pays*. Whole interval inside ±.02: *mixes as well*. Otherwise *not settled*. Read for each code and each kind of study.
- **Expected:** M1 passes (fairly high). The others pay when the scan is linked to treatment (moderate) and are not settled at random.
- **Described:** how well the scan can be told from the code (AUC, .5 = not at all).

## Limits

- One simulator, one easy feature, one training recipe. Nothing here is about ADNI.
- The two groups also differ in width and in training seeds. The width check covers the first.
- The place of the lesion is a real shared feature. A false one (a marker, a protocol) may act differently.
- The people are fixed, so the intervals are about these 1,000 simulated people.

## Files

Writes `causal/stage307/` only. Reads the codes and stages 96, 99, 116, 138, 304 and 306 without changing them.
