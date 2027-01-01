### Stage 338: how many scan pairs does the autoencoder need? (claimed 25 Dec 2026, project thread "Design tests of contrastive model's strengths")

The user approved these rules on 25 Dec 2026 ("Approve; check cost and prepare"), then chose "Yes, one CPU job on old runs first". The full text is a private document:
https://claude.ai/artifact/Qr58grZHXxy6TYiooUkg4s. **No training run may start without the user's own separate yes.**

#### Known before these rules (stage 336)

- The idea came from seeing stage 336's result, so scoring the old runs again confirms nothing. The test needs new training runs.
- Stage 336 missed its bar: with a mapping from 710 people the autoencoder lost only .010 more than contrastive [.004, .016] (bar .02).
- Part of the gap is built in: contrastive training rewards matching codes. It also used 1,121 pairs in training; "no extra pairs" means none afterwards.
- Share kept in stage 336 with 0 / 25 / 50 / 100 / 200 / 710 pairs: contrastive .97 / .26 / .52 / .77 / .94 / .99; autoencoder below zero / .40 / .60 / .70 / .82 / .95.

#### The test

- **Models:** three new runs each of the 1 mm, 512-unit contrastive network and its autoencoder (read at its partner's step), seeds not used before.
- **People:** reader fitted on the 710 training people with FreeSurfer measures, scored on the 272 new ones, 192 measures.
- **Contrastive:** no mapping. **Autoencoder:** a mapping learned from 0, 25, 50, 100, 200, 400, 710 or 1,121 training pairs; sizes between 0 and 1,121 averaged over 20 random draws.
- **Share kept:** the swapped score divided by the same run's own same-scan score. **Share gap:** contrastive's share with no pairs minus the autoencoder's at a size.
- **A share gap counts** if it is at least .10, its 95% interval is above zero (1,000 resamples of the new people, middle run) and all nine pairs of runs agree.
- **Caught up:** the smallest size from which the share gap no longer counts, there or at any larger size.
- **First condition:** contrastive keeps at least 90% with no pairs in all three runs; otherwise the claim fails.

| Caught up at | What we say |
|---|---|
| Never | Contrastive carries over in a way that a linear mapping cannot give the autoencoder |
| 200 to 1,121 pairs | Contrastive saves collecting that many extra pairs, or the mapping step |
| 25 to 100 pairs | Contrastive saves little; a small paired set does the same job |
| 0 pairs | No advantage |

- **Checks first:** stage 336's no-mapping scores repeat within .002; a mapping from shuffled pairs does clearly worse than one from true pairs (at least .10 of share, fixed in `score338.py`); the practice run
  finds a planted share gap of .15 in at least 80% of tries and a false one in at most 5%.
- **Described:** an untrained network (needs an export, with the new runs), each direction, plain R2, the old runs, everything fitted only on new people.

#### Details fixed while writing the code (25 Dec, before the practice run was read and before any real score)

- At each size the autoencoder gets the best of: no mapping; ridge between units; ridge between the 8, 16, 32 or 64 main patterns; each ridge also with the codes' spread restored.
- Means, spreads and main patterns come from all 1,121 training people (no pairs needed). Only the mapping is learned from the pairs.
- The choice: a simple linear reader's answers from the left-out mapped codes, against the measures of those pairs alone. Two earlier ways of choosing did badly on made-up data.

#### Practice run: PASSES (25 Dec, 09:27, in the chat's own container; made-up data, 4 draws a size)

- Planted gap (.158 on average) found in 40 of 40 tries; false gaps in 0 of 120. The made-up autoencoder most like ours caught up at 100 pairs in 39 of 60 tries, at 200 in 21.

#### Cost of the six runs (looked up 25 Dec)

- V100 32 GB. Contrastive about 6.2 hours a run (stage 276's logs), autoencoder about 11.2 (stage 313's): about 52 GPU hours. No 1 mm run has used seeds 3, 4 or 5.

#### This job: the old runs (R1, P1t, P1), described only

- It shows how far the better mapping takes the autoencoder. Fixed before it ran: if the autoencoder has caught up at 100 pairs or fewer, the advice is not to train the six runs.
- A clash: this stage's `pairs.py` and scorer were first saved in `causal/stage337/` by mistake for about a minute (another thread had claimed 337 seconds before) and moved here.
- **Trial of the whole job** on made-up codes (`trial338.sh`, 25 Dec 11:23): runs to the end, and stage 336's no-mapping scores repeat exactly.

#### The old runs (25 Dec, job `burden-s338`; `score.json`, `old_runs.txt`). Described, not a test

- **Checks pass:** stage 336's no-mapping scores repeat exactly; mappings from shuffled pairs keep nothing (-.05 to -.08).
- **Contrastive, no pairs:** keeps .976 [.965, .986]. Given pairs, it always chose no mapping.
- **Autoencoder at its partner's step** (0 / 25 / 50 / 100 / 200 / 400 / 710 / 1,121 pairs): -.20 / .34 / .48 / .67 / .77 / .87 / .92 / .95.
- **Caught up at 710 pairs** by the rules, at its own best step too. At 400 the gap is .103 against the bar of .10, so 400 or 710 is close to a coin toss.
- **With all 1,121 training pairs, the ones contrastive itself trained on, the gap is .024 [-.020, .085].** So the claim can only be about saving a later step, not about a better code.
- The stop rule fixed beforehand (100 pairs or fewer) is not met. The six training runs wait for the user's yes.

#### The six new runs (written 25 Dec 12:45, before they were submitted)

- The user chose "Yes, train the six runs" (25 Dec, 12:39). Seeds 3, 4 and 5; `job_train338.sh`, with the old runs' trainers, flags and cards (V100 32 GB); only the seed differs.
- Contrastive is read at its own stopping step (stage 267's rule, as R1). The autoencoder is read at its partner's step (the rules); its own stopping step is described beside.
- The rules, `pairs.py` and the reading of the result are fixed as they stand. A run that fails is run again with the same seed, not replaced by another.
- **Submitted 12:41:** the six runs, `burden-s338-{r,p}-s{3,4,5}`. All started at once on V100 32 GB cards, about 1.3 s a step for contrastive.
- **The scoring job `burden-s338-test`** (`job_test338.sh`, `test338.py`) was written and tried on made-up codes while they trained, before any of their scores (`trial_test338.sh` runs to the end). It is
  submitted now and waits on the cluster for the six runs, so nothing depends on a login or a laptop. `pairs.py` is unchanged. Read it with `collect_test338.sh`.
- The untrained network's export (`untrained338.py`) could not be tried on the PC; if it fails, only that described line is lost.
- **12:45:** the scoring job stopped at once (exit 2, nothing read): its count of finished runs failed when there were none. Fixed, the waiting loop tried alone, submitted again as `burden-s338-test2`.

#### Result: the six new runs (scored 26 Dec 00:30, read 09:33; `test/score.json`, `rules.txt`)

- All six runs finished without a restart. Checks pass: stage 336's scores repeat exactly; mappings from shuffled pairs keep nothing (-.05, -.07).
- **Verdict by the rules: caught up at 710 pairs. Contrastive saves collecting 710 extra pairs, or the mapping step.** The first condition holds: contrastive keeps .982, .966 and .968 with no pairs.
- Autoencoder's share with 0 / 25 / 50 / 100 / 200 / 400 / 710 / 1,121 pairs: -.29 / .33 / .50 / .66 / .77 / .85 / .91 / .94. Share gap at 400: +.114 [+.067, +.178], counts; at 710: +.061 [+.019, +.125], does not.
  So the catch-up lies between 400 and 710; only those sizes were tested.
- **With the 1,121 pairs contrastive trained on, no gap is shown:** +.026 [-.014, +.083]. The claim is about a saved step, not a better code.
- **Described:** same-scan R2 .298 against .248. The autoencoder at its own stopping step also catches up at 710. An untrained network keeps about half (.51; runs .25 to .77) of a much lower score (.141),
  so part of the carrying over comes from the network itself, not from training.
- **Not to be used:** the lines fitted only on new people. With all their pairs the mapping comes out worse than with 100 (autoencoder, T1: .040 against .135). The likely cause is that there the reader was fitted on the very
  people whose measures choose the mapping, and it chooses badly; not checked.
- **Limits:** the same 272 new people as in every ADNI test. New runs show that it survives retraining, not that it holds for other people.
