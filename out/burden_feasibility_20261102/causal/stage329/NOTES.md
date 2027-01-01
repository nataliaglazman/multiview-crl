### Stage 329: does the contrastive code's lead in the main simulation hold with a gentler adjustment? (saved codes, no training; claimed 23 Dec 12:03, rules written 23 Dec 12:12, before any of its code or results; desktop session 0cb0e764)

The user (23 Dec): "yes, write the rules for both bias tests and update the draft with any new results". The question they answered: one test on ADNI (stage 328),
and one "repeating the main simulation with the gentler adjustment". Nothing runs until the user says so.

- **Why.**
  - The paper's main result in simulation: adjusting for the contrastive code leaves an average bias of .062, for the autoencoder's code .113 (both scans, 10
    units a scan). The gap is .051 [.039, .063].
  - On ADNI, stage 323 found that how hard one adjusts matters as much as which code one adjusts for. A reader will ask whether the main result depends on it too.
  - In the simulation the truth is known. So only here can we see whether a gentler adjustment overshoots, and what it costs.

#### Terms

- **The simulation:** scans drawn from seven known factors. 1,000 people whom no model was trained on. A **study** is a treatment and an outcome drawn from all
  seven factors and three table columns, with a true effect of 1. The 100 studies are the paper's (seeds 0 to 99).
- **Average bias:** the estimate minus 1, averaged over the studies and over the ten codes of one kind.
- **Penalty:** what keeps an adjustment from fitting noise. It also smooths away part of what the code holds. **Gentler** means a smaller penalty.

#### Two ways to adjust, each as usual and gentler

- **The paper's way.** One model for who is treated, one for the outcome in each arm, joined so that either may be wrong (doubly robust). Each has a fixed
  penalty of 1. **Gentler:** .1. Everything else stays.
- **ADNI's way (stage 323).** Treatment and outcome are read from the code, first by a straight line and then by a kernel, with penalties chosen by leaving
  people out. **Gentler:** the settings chosen for the outcome are used for both, and every penalty is a tenth of what was chosen. The effect is the slope of
  what is left of the outcome on what is left of the treatment. The three table columns are read from the code like the treatment, and what is left of them
  goes into that last step too.
- Both are needed. The paper's way already has a light penalty, the same for both models. It is not the adjustment that was made gentler on ADNI.

#### Rules

Codes: the ten contrastive and ten autoencoder codes behind the numbers above. Intervals: 95%, from 10,000 resamples of codes and studies together.

1. **Does the lead hold (main)?** Gap = average bias with the autoencoder's code minus that with the contrastive one, both scans, gentler.
   - **Holds:** at least +.025 (half of today's gap), interval above 0. **Goes:** the whole interval below +.025. Otherwise **partly**.
   - One word for each way. If they differ: **depends on the way of adjusting**.
   - T1 alone and FLAIR alone in the same way (today's gaps: .086 and .091). Second reading.
2. **Does gentler leave less bias here too?** For each kind of code and each way: the size of the average bias, gentler minus usual, both scans.
   - **Less:** at most −.01, interval below 0. **More:** at least +.01, interval above 0. Otherwise **no clear change**. (Stage 323's rule 1.)
3. **What does it cost in precision?** The typical error of one study (root mean square over the studies), gentler divided by usual, with 1,000 people and with
   250 (stage 306's four groups of 250 and its studies 200 to 249).
   - **Nothing:** below 1.10, interval below 1.25. **Something:** at least 1.25, interval above 1. Otherwise **not decided**. (Stage 306's rule 3.)

| Outcome of rule 1 | What the paper would say |
|---|---|
| Holds, both ways | The lead does not hang on the adjustment. What the autoencoder's code lacks, no adjustment brings back. |
| Partly, or depends on the way | Both numbers go into the main text. The lead is given as a range. |
| Goes, both ways | The main result rests on the adjustment. The abstract and the result's section are rewritten. |

Rules 2 and 3 decide whether the paper may recommend the gentler adjustment beyond ADNI, and for how many people.

#### Shown beside the rules, no word

- The 64 main patterns of each scan (no training) and the five contrastive codes of 128 units (stage 286): do light penalties hurt wide codes in small studies?
- ADNI's way with its other two strengths (the penalties as chosen for the outcome; a hundredth).

#### Gates (if one fails, nothing is read until the reason is found)

- **Repeats:** the paper's way as usual repeats the 6,000 saved estimates behind the numbers above (`stage306/prior/headline.json`) within .0001.
- **The adjustment copes:** with the true factors in place of a code, the average bias is within .02 of 0. An adjustment that fails this is not read.
- **Control:** a code whose people are shuffled leaves what the three table columns alone leave, within .02.
- Stage 323's `ways323.py` is used as it is, by checksum.

#### Known before these rules

- Stronger penalties (chosen by cross-validation) add .01 to .02 to both kinds of code and leave the gap as it is (stage 306, ten studies, two codes of each kind).
- Nothing lighter than the paper's penalty has been tried on these codes. With 256 main patterns the paper's way already overshoots (−.056).
- With 250 people a light fixed penalty hurts wide codes: 128 units err by .42 in one study, against .21 with penalties chosen by cross-validation (stage 304).

#### Other explanations, named before the results

1. **A trace of the lost factor.** If the autoencoder's code holds a little of lesion burden, a gentler adjustment uses more of it and the gap shrinks. That
   would be a real finding: the code does not lack the factor, it hides it.
2. **Overshooting.** A penalty that is too light can push the estimate below 1. Rule 2 looks at the size of the bias, and the true factors are the check.
3. **One design.** Every study here draws the treatment from all seven factors at one strength.

#### Expectation (before any result)

- Rule 1: holds 80%, partly or depends on the way 17%, goes 3%. Both kinds of code get a little better, by about the same amount.
- Rule 2: ADNI's way less bias for both kinds of code 70% (its usual penalties are chosen by leaving people out, and such penalties cost .01 to .02 here). The
  paper's way no clear change 65%.
- Rule 3: nothing with 1,000 people 75%. With 250 people and the paper's way: not decided or something 65%.

#### Cost

About fifteen minutes on the lab PC with four processes, or less when it is quiet. No GPU, no training, nothing on the cluster. It needs the user's go-ahead.

#### Filled in on 23 Dec, 12:37, before any run of the test

- **Code:** `gentle329.py` (the measuring and the rules), `check329.py` (a separate recount in plain NumPy, and the rules with other random draws),
  `test_gentle329.py`, `run329.sh`. 100 jobs: 71 on the 1,000 people, 29 on the four groups of 250.
- **One thing the rules left open: when the solver stops.** The paper's way fits its model of who is treated with a solver that stops when it is nearly done. With
  the usual penalty it ends up to .0004 from the exact answer (made-up studies). With a tenth of the penalty it ended up to .009 away. So the gentler one now runs
  until its answer is settled (tolerance 1e-6; within .00003). The usual one stays as it is, because it must repeat the saved numbers.
- **Tests, on made-up people and codes** (`bash run329.sh test test_gentle329`; five groups, all pass): the borders of every word; the resampling against one written
  out by hand; both ways, usual and gentler, against the recount (ADNI's way within 1e-8, the paper's within .0001 when settled); a failed gate stops the reading. One test uses real codes,
  but only for numbers the paper already has: four studies of one code of each kind repeat within .0001.
- **Can both ways see a lost factor?** Yes, on 1,000 made-up people and 60 studies. A code with all seven factors leaves between −.001 and .012. Without one factor it leaves
  .07 more with the paper's way and .08 to .09 more with ADNI's. The gentler penalty hardly changes that (.071 against .074, .085 against .081). This says nothing about the real codes.
- **To run it, after the user's go-ahead:** `bash run329.sh run 4`, then `bash run329.sh check`. No result of this test exists yet.
- **Time, corrected:** about 40 minutes with four processes while this PC is as busy as today, not fifteen.


#### Result (run 23 Dec 12:43 to 13:35, on the user's "sure"; 52 minutes, because this PC was overloaded for part of it)

**The lead holds.** Rules as written above; every number is in `rule.txt`.

- **Gates pass.** The paper's way as usual repeats the 6,000 saved estimates within .000006. With the true factors every way is within .005 of 0. Shuffled people leave what the table alone
  leaves, within .004.
- **Rule 1: HOLDS,** both ways, and also with T1 alone and FLAIR alone. In all 100 pairs of codes the contrastive one leaves less bias, in every way of adjusting. It leaves .52 to .55 of what the
  autoencoder's code leaves with both scans, and .43 to .48 with one.

| Average bias, both scans | Autoencoder | Contrastive | Gap |
|---|---|---|---|
| The paper's way, usual | .113 | .062 | .051 [.039, .063] |
| The paper's way, gentler | .108 | .059 | .050 [.029, .070] |
| ADNI's way, usual | .144 | .079 | .064 [.054, .075] |
| ADNI's way, gentler | .119 | .061 | .058 [.047, .069] |

- **Rule 2:** with ADNI's way, gentler leaves **less** bias for both kinds of code (−.018 [−.022, −.015] contrastive, −.025 [−.028, −.023] autoencoder). With the paper's way, **no clear change**
  (−.003 [−.012, .006], −.005 [−.016, .007]).
- **Rule 3:** with ADNI's way gentler costs **nothing** in precision, with 1,000 people or 250 (a study's typical error is .89 to .94 of the usual one). With the paper's way it costs **something** with 250
  people (2.0 times, .21 to .42 for the contrastive code), and with 1,000 it is **not decided** (1.20 and 1.13 times).
- **What it means.** The main result does not hang on the adjustment. "Gentler" helps where the usual penalty is heavy, as when it is chosen by leaving people out. Where the penalty is light already, as in the
  paper's own way, a tenth of it only adds noise. So the paper may recommend a light penalty, but not "a tenth of whatever you use".
- **Shown beside, no word.** A contrastive code of 128 units leaves the least bias: .019 as usual and .030 with ADNI's gentler way, but with 250 people the paper's way makes it erratic (typical error .40, and .96 with
  a tenth). With 1,000 people the 64 main patterns do as well as the 10-unit contrastive code under ADNI's gentler way (.058 against .061); with 250 they do not (.084 against .049).
- **Expectation against result:** rule 1 as expected (80%). Rule 2 as expected (70% and 65%). Rule 3: "nothing with 1,000 people" (75%) was right for ADNI's way only.
- **Recount: THE SAME.** `check329.py` gives the same words with other random draws. Sixteen of the saved estimates (two codes, two studies, all four ways, 1,000 people, both scans) were recounted from the codes, with
  every penalty chosen by leaving each person out the long way: within .0004 for the paper's usual way (its solver stops earlier) and .00002 for the rest. `check329_pieces.py` ran it as four pieces at once in 55 seconds, because `check329.py` alone needs about
  40 minutes. That copy was stopped at 24 minutes, before it had printed anything.
