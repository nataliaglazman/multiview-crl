### Stage 346: is contrastive better when few people are labelled? (project thread "Design tests of contrastive model's strengths"; rules approved 26 Dec 2026)

The user approved the draft rules ("Approve and run it", 26 Dec 12:01 GMT), then, after the practice run and before any real score, new wording for question 3 ("Use the new wording and run", 16:57 GMT).
Full text, private: https://claude.ai/artifact/EG9RQRRZ1KrCZ4BH3v87BV. No training; one CPU job on saved codes.

#### Known before these rules

- With all 710 labelled people contrastive reads better: .298 against .248 (stage 338's new runs). No score of these models with fewer than 710 had been seen.
- No earlier stage was found that varies the number of labelled people. Stage 323's small study measured bias.

#### The test

- **Models:** 1 mm, 512 units, contrastive and its autoencoder at the partner's step. New runs: stage 338's seeds 3, 4, 5. Old runs: stage 336's seeds 42, 1, 2.
- **Labelled people:** 25, 50, 100, 200, 400 or 710; sizes below 710 averaged over 50 random picks, the same for every model.
- **Reader:** stage 336's, everything (scaling and penalties too) from the picked people alone. Scored on the 272 new people, 192 measures, T1 from T1 and FLAIR from FLAIR, averaged.
- **A difference counts** only if, in the new runs and again in the old runs, it reaches its bar, its 95% interval is above zero (1,000 resamples of the new people, middle run) and all nine pairs of runs agree.

| Question | Counts if |
|---|---|
| 1. Better with few labelled people? | Contrastive leads by at least .02 at both 50 and 100 |
| 2. Needs fewer labelled people? | With 400 or fewer it beats the autoencoder with 710 (any lead above zero) |
| 3. Advantage larger with few people? | Its lead is at least .02 larger at both 50 and 100 than at 710 |

| Result | Wording |
|---|---|
| 1 fails | No claim about few labelled people |
| 1 holds, 3 fails | Contrastive reads better with few labelled people, as it does with many |
| 1 and 3 hold | Contrastive's advantage is larger when few people are labelled |
| 2 holds as well | Contrastive with N labelled people does better than the autoencoder with 710 |

- **Checks first:** scores with 710 repeat within .002; shuffled labels read at .02 or less. A size (50 or 100) where either model scores below .02 is left out; if neither is left, no claim.
- **Described:** an untrained network; the autoencoder at its own stopping step; T1 and FLAIR apart.

#### Practice run (26 Dec, in the chat's own container, made-up data; sim_few.py, sim_q1.py and every try are with the chat's project files)

- **Question 1:** found 35 of 40 with 20 picks a size (29 of 40 with 4 picks, short of the bar of 32); false 0 of 40, counted with 4 picks. **Question 2:** found 39 of 40, false 0 of 40.
- **Question 3 as first written failed:** it compared the share of its own full score that each model keeps (bar .05), and called a model that was simply better everywhere "larger with few people" in 14 of 40.
  The new wording (lead in points) found 40 of 40 and was false in 0 of 40. It is harder to pass: at 50 and at 100 the lead must reach about .07. few.py still works out the first wording as "first 3 larger"; it is not used.

#### Limits

- Few labels, not few scans: both models were trained on the scans of all 1,121 training people. The labelled people are among those, without their labels.
- The 272 scored people are the same as in every ADNI test.

#### Result (job `burden-s346`, 26 Dec 16:58 to 17:07 GMT; `rules.txt`)

- **Verdict by the rules: no claim about few labelled people.** Checks pass: scores with 710 people repeat exactly; shuffled labels read below zero.
- Size 50 is left out (contrastive reads .018 there in the new runs, floor .02). At 100 the two are level: lead -.003 [-.012, +.005] in the new runs, -.002 [-.013, +.007] in the old ones.
- Question 2 fails: contrastive with 400 people only equals the autoencoder with 710 (+.000 in both sets). Question 3 fails: the lead at 100 is .055 and .051 smaller than at 710.
- **Described: the lead grows with the number of labelled people**, in both sets alike. New runs, 25 / 50 / 100 / 200 / 400 / 710: -.029 / -.026 / -.003 / +.016 / +.033 / +.050.
  At 25 and 50 the autoencoder is ahead (intervals below zero, all nine pairs of runs), but both read almost nothing there (R2 at most .044).
- The autoencoder at its own stopping step is not ahead at 25 or 100 and is about level at 50. Contrastive is ahead of the untrained network from 50 people on.
- Not tested: why. Limits as above: few labels, not few scans; the same 272 people.
