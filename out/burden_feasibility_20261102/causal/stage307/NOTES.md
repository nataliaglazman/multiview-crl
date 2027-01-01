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

## Results (22 December, read 10:03 GMT)

**Verdict: the shortcut costs, and the rule prices it.** All five gates and all four rules pass (`rules.txt`, `gates.txt`, `made_up.txt`).

| Both scans, six factors drive treatment and outcome | Fixed place (15 codes) | Random place (19 codes) | Difference |
|---|---|---|---|
| People matched across scans | 69% | 97% | |
| Own part: sulcal width | .86 | .41 | −.44 [−.49, −.40] |
| Own part: thickness | .87 | .64 | −.23 [−.25, −.21] |
| Own part: ventricle size | .90 | .71 | −.19 [−.21, −.16] |
| Own part: temporal lobe | .93 | .85 | −.09 [−.09, −.08] |
| Own part: left–right | .94 | .89 | −.05 [−.06, −.03] |
| Own part: brain size | .98 | .97 | −.02 [−.02, −.02] |
| Bias left (nothing from the scans: .621) | .053 | .114 | **+.061 [+.050, +.073]** |
| What the cost rule predicts for the difference | | | +.068 [+.059, +.077] |
| Bias left, the three held-less factors given | .023 | .031 | +.008 [+.000, +.015] |

- **R1: several.** Sulcal width, thickness and ventricle size are held less.
- **R2 passes.** The bias doubles.
- **R3 passes.** Observed minus predicted −.007 [−.015, +.001].
- **R4 passes.** Supplying the three factors takes the difference away.

**Against the expectation.** G was expected at about +.04 (.02 to .07) and came out at +.061. "Several" was expected to be a little more
likely than "one". Ventricle size went as well as thickness.

**A correction.** The single earlier runs, with ordinary batches, had lost nearly all of sulcal width (.50 → .07) and most of thickness
(.59 → .20). With batches of similar people the losses are smaller: about half of sulcal width and a quarter of thickness. No factor is
lost completely.

**Described, no rule.**
- **All seven factors as drivers:** .123 against .058. One scan, 20 studies: T1 .164 / .079, FLAIR .163 / .077.
- **Sulcal width as the only driver** (20 studies): bias .31 against .06, where nothing adjusted gives .62. The rule predicts a difference
  of .23, and .25 was found. The other single drivers add between −.00 and +.06. The rule is within .03 for each of the seven.
- **Over the 34 codes** the bias follows the unread share at r = .98.
- **The rule gives the difference, not the exact level.** Price × unread share is .100 and .032 against .114 and .053 found. Each code
  leaves about .02 more than the rule says.
- **Width is not the reason.** Eleven fixed-place codes of 12 and 16 units leave .064. Among the random-place codes, 12 units leave .131,
  13 and 14 leave .112 and 16 leave .109.
- **Complete codes** (every own part at .40 or more), both scans: 15 of 15 fixed place, 11 of 11 wider, 1 of 19 random place.

**Looked at afterwards, no rule: the autoencoder on the same studies.** Ten autoencoder codes (10 units, trained on the fixed-place scans)
leave .087 (codes .083 to .094). The 19 random-place contrastive codes leave .096 to .132. So with the shortcut every contrastive code is
worse than every autoencoder code. Without it they are better (.053). With all seven factors: .123 with the shortcut, .058 without, and
.113 for the autoencoder (stage 306's figure for the same studies). The autoencoder never saw the random-place scans, so this is not a
like-for-like test.

**What this does not show.** That an autoencoder avoids the problem (none was trained on the random-place scans). That regions fix it
(every region run so far used the fixed-place scans). That such a feature explains what ADNI codes miss.

### Side check: either scan

**M1 does not pass, so M2 is "not settled" everywhere.** Average bias over 100 studies, all seven factors (`side/either.txt`):

| Code | Everyone has T1 / FLAIR | Mixed at random | Mixed, linked to treatment | Best way to use it |
|---|---|---|---|---|
| Contrastive, 10 units, as it comes | .074 / .073 | .094, loss +.020 [+.015, +.026] | .087, loss +.013 [−.009, +.035] | as one |
| Autoencoder, 10 units | .160 / .164 | .166, loss +.004 [−.002, +.011] | .175, loss +.013 [−.007, +.033] | apart |
| Principal components, 64 units | .101 / .084 | .102, loss +.009 [−.018, +.037] | .066, loss −.026 [−.089, +.034] | apart |
| Principal components, 128 units | .068 / .077 | .075, loss +.002 [−.055, +.061] | .028, loss −.045 [−.125, +.032] | apart |

- **The contrastive code is not quite the same from either scan.** The scan can be told from the code (AUC .90).
- **Looked at afterwards, no rule (`side/after307.py`).** The reason is a small shift: a person's two codes agree unit by unit (r .96 to 1.00
  in most units), but their averages differ by up to half a unit's spread. With each scan's units set to the same mean and spread, the
  mixing loss is +.003 in both kinds of study ([+.001, +.006] and [−.000, +.006]) and the bias .077 and .076.
- **One study's error, also described only.** Contrastive after that step: .119 in both kinds of study. The smallest of any way: autoencoder .201 / .213,
  principal components .163 / .185 with 64 units and .195 / .197 with 128. The others need a map from people with both scans, or separate
  columns. Put in the same columns as they come they leave .20 to .30 of bias.
- **What may be said:** after a simple re-scaling, the contrastive code works in a study where people have different scans. This was
  found after its rule had failed, so it needs a fresh test before the paper uses it.

## Limits

- One simulator, one easy feature, one training recipe. Nothing here is about ADNI.
- The two groups also differ in width and in training seeds. The width check covers the first.
- The place of the lesion is a real shared feature. A false one (a marker, a protocol) may act differently.
- The people are fixed, so the intervals are about these 1,000 simulated people.

## Files

`shortcut307.py` (scorer), `rules.txt`, `gates.txt`, `made_up.txt`, `read.json`, `effects_*.json`, `verdict.json`, `rules_v0.md` (the rules as
first saved, 09:51), `side/`. Writes `causal/stage307/` only. Reads the codes and stages 96, 99, 116, 138, 304 and 306 without changing them.
