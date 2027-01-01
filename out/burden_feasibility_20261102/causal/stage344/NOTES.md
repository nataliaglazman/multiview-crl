# Stage 344: is the contrastive lead special to 1 mm scans? A fair 2 mm pair

**Status:** rules written 26 Dec 2026, before any of this stage's training. The user approved the three GPU runs and the scoring job on 26 Dec
2026, 10:29 GMT (card "Run the next three steps: 1 mm graph picture, spot check, fair 2 mm pair?", answer "Yes, all three"). No commits, no
pushes. More seeds need a new yes. The same rules in plain words: https://claude.ai/artifact/WK9U9fg8FNqMJGPPDM11yL , section "Test 3".

## Question

The user, 25 Dec: make sure we see a real difference with the 1 mm images "for everything; recovery of factors, and causal estimates". 26 Dec:
does longer training close the autoencoder's gap at 2 mm?

What was missing: a 2 mm autoencoder that differs from a good 2 mm contrastive model in the loss only. Stage 251's pair was trained equally
long (autoencoder .276, contrastive .251 in reading, 192 measures), but its contrastive model was past its best step (2,000 to 6,000) and had
an extra input that costs it about .05. Stage 314's best 2 mm models (contrastive .311, autoencoder .283) were not trained equally long.

## Codes, three runs each (seeds 42, 1, 2), 512 units

| | 2 mm scans | 1 mm scans |
|---|---|---|
| contrastive | S, stage 333 | R1, stages 276 and 290 |
| autoencoder | **Q, new** | P1, stage 313 |

All four: the same people, random shifts of up to 3 mm, turns of up to 3 degrees, look-alike batches (31 neighbours, codes read again every 500
steps), scans only, 20,000 steps. The 1 mm networks have one more layer, because their scans have twice the voxels along each side. Q is S's job
with one change, `--recon-only`: each scan's code must rebuild that scan; the contrastive loss is written to the log and trains nothing.

Each model is read at three steps:

- the **end** (step 20,000): all four have trained equally long. Codes Se, Qe, R1e, P1e;
- the contrastive model's **best step** at that scan size: S at 14,000 / 12,000 / 6,000 and R1 at 16,000 / 10,000 / 12,000, with the autoencoder
  at the same step ("trained as long"). Codes S, Qt, R1, P1t;
- the autoencoder's **own** best step (lowest held-out rebuilding loss). Codes Q, P1. Shown, no rule.

P1 at step 20,000 has only a checkpoint. This stage exports its code with stage 276's program.

## Known before these rules

R1, P1 and P1t in reading, bias and graph (stages 328 and 339). S and R1 in reading (stages 333 and 334: R1 minus S +.011 [.005, .015] at the best
step, +.008 [.003, .012] at the end, 192 measures). Not known: anything of Q; bias and graph of S at any step; bias and graph of R1 and P1 at the end.

## Tests

- **Reading and bias**: stage 328's test (`ways323.estimate`), 84 measures, one scan (mean of T1 and FLAIR) and both scans side by side. Bias
  uses the gentler adjustment; the usual one is shown beside it.
- **Causal graph**: stage 331's test (`graph331.part_cmd`), seven measures, 400 simulated studies, F1 over the brain links.

Three questions, each for reading, bias and graph, with one scan and with both scans:

1. Is contrastive ahead of the autoencoder at 2 mm? (Se minus Qe; the 1 mm lead, R1e minus P1e, is printed next to it.)
2. Is its lead larger at 1 mm? ((R1e minus P1e) minus (Se minus Qe).)
3. What do 1 mm scans add to each model? (R1e minus Se; P1e minus Qe.)

All gaps are signed so that above 0 is better.

## Words

- **Real difference**: the gap is at least .01 (reading), .02 (bias) or .05 (graph), and its 95% interval lies on one side of 0.
- **No difference that counts**: the whole interval lies within that size of 0.
- **Cannot tell**: anything else.

**The answer is the row at the end of training.** The same rows at the contrastive model's best step are printed beside it. If the two disagree, the
report says so.

There are 30 rows, so one or two can look real by chance. The report gives all of them, and no claim rests on one row alone.

## Intervals

- **Reading and bias**: the middle of the three runs. 1,000 draws; each takes one new sample of people, the same for every model, and three runs drawn
  again, the same seeds in every model. The 2.5th and 97.5th percentiles.
- **Graph**: the mean of the three runs. Standard error from people (twice the SD over stage 331's 400 subsets of 80% of the people) and from
  runs (SD of the three paired gaps / sqrt 3), added as squares. Student's t, with the degrees of freedom set by Satterthwaite's formula,
  because three runs measure their own spread poorly.

## Gates: if one fails, nothing is read

1. Every old code file has its named checksum; every code has the named step, 512 units, and the same people in the same order.
2. Each new run's set-up is S's but for `--recon-only`, and it starts as the same network (held-out matching loss at step 0 within .002).
3. Each new run learned: its training loss at step 20,000 is at most half the first logged one, and its held-out rebuilding loss falls to .364 or less
   (stage 313's bar).
4. Four parts of stages 328 and 331 are run again and repeat the saved numbers within 1e-6. "Nothing adjusted" is the same for every code.
5. With people shuffled, Qe leaves the bias of nothing adjusted within .02, and its graph score is at most .10.
6. A second program (`recount344.py`) counts every gap again from the part files.

## Expected, written before the runs

- Contrastive ahead at 2 mm at the end, called real: one scan: reading 90%, bias 75%, graph 75%. Both scans: reading 60%, bias 5%, graph 10%.
- Its lead larger at 1 mm, called real: at most 15% in any row.
- 1 mm adds to contrastive, called real: reading 45% (the gap was .008 to .011, right at the line), bias 3%, graph 3%.

So the likely answer: the contrastive lead is not special to 1 mm, and 1 mm scans add a little reading and nothing that shows in the causal numbers.

## Limits

- Three runs a model. The graph may well end in "cannot tell".
- The 1 mm and 2 mm networks differ by one layer, so question 3 is about "1 mm scans with a network that fits them".
- The end of training is past the contrastive model's best step. That can cost it, which is why the best-step rows are printed too.
- FreeSurfer's measures describe whole structures. This says nothing about small spots (stage 343).

## If rows end in "cannot tell"

Seeds 3, 4 and 5 exist at 1 mm for both losses (stage 338). At 2 mm they would need three contrastive and three autoencoder runs (about 6 GPU hours) and
a new yes from the user.

## Submitted (added 26 December 2026)

- mock344.sh passed at 11:15 GMT (its first version failed because the made-up people shared no anatomy; log kept as mock344_first.log). Scoring trial: trial344.log, TRIAL DONE; the recount agrees on 80 of 80 gaps.
- Training submitted once, 26 December, 12:03 GMT: burden-s344-s42, -s1, -s2. The scoring watcher score344.sh runs on the PC (wait.log, wait.pid) and submits one CPU job, burden-s344-score, when all three are done.
- Saved parts the scoring reads: 63 files, checksum 419e186e7261. job_score344.sh: bfc6481458f1.

## Result (26 December 2026; out/rule.txt, out/result.json, out/logs/recount.log)

All gates pass. The second program gets the same 80 gaps and words; no close calls. At the end of training (the answer), one scan / both scans:

| | reading | bias (gentler) | causal graph |
|---|---|---|---|
| contrastive's lead at 2 mm | +.075 real / +.031 real | +.035 real / +.012 cannot tell | +.179 real / +.058 cannot tell |
| contrastive's lead at 1 mm | +.076 real / +.031 real | +.034 real / +.007 cannot tell | +.178 real / +.087 real |
| how much larger the lead is at 1 mm | +.001 / .000, cannot tell | -.001 no difference that counts / -.004 cannot tell | -.002 / +.029, cannot tell |
| what 1 mm adds to contrastive | +.011 / +.010, cannot tell | +.005 / +.005, no difference that counts | +.028 / +.038, cannot tell |
| what 1 mm adds to the autoencoder | +.010 / +.010, cannot tell | +.006 / +.009, no difference that counts | +.029 / +.009, cannot tell |

1. Training the autoencoder as long does not close the gap at 2 mm. With one scan the contrastive model leads in reading, bias and graph, at the end and at its best step.
2. The lead is not shown to be larger at 1 mm. With one scan the leads at 2 mm and 1 mm differ by at most .002. So the contrastive lead is not special to 1 mm scans.
3. At the end of training, 1 mm scans leave no less bias that counts (at contrastive's best step the autoencoder's word is cannot tell: +.010 with one scan and with both). Small gains in reading (about .01) and in the graph can't be ruled out with three runs.
4. With both scans the lead is smaller, and two words depend on the step read: reading at 2 mm and the graph at 1 mm are real at the end, cannot tell at contrastive's best step.
