# Stage 350: are regions needed, or just more networks?

Claimed 26 Dec 2026, 17:59 GMT. The rules below were written before this stage's code, runs or scores. Project thread "Plan them and run them"; the paper's experiment 24.

**The user's words.** Offered on 26 Dec: "Sixteen small whole-brain networks (experiment 24). Do regions help, or just having more networks? It's 13 runs." The answer, 17:54 GMT: "Ok plan them and run them".
That covers 13 training runs on Run:ai, a short start-up check and the CPU scoring. More runs, other seeds, 1 mm, commits and pushes are not covered.

<!-- RULES START -->
## Rules (26 Dec 2026)

### Question

Stage 305: sixteen networks, one for each region of the 2 mm brain scan (ER, 16 x 32 = 512 numbers a scan), read more held-out anatomy than one whole-brain network of 512 numbers (R_stop): .329 against .285 over
192 measures, .283 against .233 on 37 own parts (what is particular to a measure). Is that because of the regions, or because there are sixteen networks? Stage 317 could not say over all measures:
it had only three small whole-brain networks and had to continue them to sixteen by a line (.319) or a levelling curve (.276).

### What is trained

- **Thirteen runs, seeds 3 to 15.** Stage 288's command for its 32-unit whole-brain network, with another seed: 2 mm scans, the scan alone, InfoNCE, look-alike batches (31 neighbours, rebuilt every 500 steps),
  shifts of up to 3 voxels (6 mm), turns of up to 3 degrees, 20,000 steps, saved every 2,000. Same size as one region network.
- The seed sets the start, the order of batches and the random moves. The people are fixed by the scan files (1,121 training, 275 validation, 156 test).
- With stage 288's seeds 42, 1 and 2 they make sixteen. **W16** is their codes side by side, 512 numbers a scan, each at its own stopping point (lowest held-out loss, the earlier on a tie), put together exactly as ER is.
- **Start-up check,** in every job before it trains: seed 42's first 500 steps again. Its ten printed losses must be within .005 or 2% (whichever is more) of those in stage 288's log, and its held-out loss before training
  within .002 (stage 333's tolerances). If not, the job stops without training.
- **A run that fails is run again with the same seed.** No seed is swapped or left out. If any of the sixteen is missing, there is no verdict.

### Main question: reading

Stage 305's measure and reader through stage 317's code, unchanged: 253 FreeSurfer measures of 982 people; each scan's code is read on its own and the two scans' R² are averaged; scored on the 272 people no network
trained on; the mean over the measures the image can read (192 over all, 37 own parts); 95% interval from the same 1,000 resamples of people. ER has three copies: the middle one is taken measure by measure, as in stages 305 and 317.

**Gap = ER minus W16.** The words are stage 317's, for each table on its own; the 192 measures give the main verdict.

| gap | word | what the paper may say |
|---|---|---|
| at least .03, interval above 0 | **more networks are not enough** | the regions themselves help |
| at most .01, upper end below .03 | **more networks are enough** | the gain comes from having many networks |
| anything else | **unclear** | both stay possible |

### Beside it: bias and graph (cannot change the main verdict)

ER, W16 and R_stop, with the lines those tests already have. Each pair: ER against W16, W16 against R_stop, ER against R_stop.

- **Bias left** after adjusting for a code: 84 measures, stage 323's gentler adjustment, one scan and both scans. Stage 339's words: **real difference** if the gap is at least .02 with its interval on one side of 0;
  **no difference that counts** if the whole interval lies within .02 of 0; otherwise **cannot tell**.
- **Causal graph,** both scans: stage 331's seven measures, 400 studies and score. **Real difference** if the gap is at least .05, its interval lies on one side of 0 and all pairs of runs agree; otherwise **no clear difference**.
  W16 is one set, so against it there are three pairs, not nine. One scan is shown without a word.

### Described only, no rule

- The score with 1, 2, 4, 8, 15 and 16 networks joined. For 1: each network. For 2, 4 and 8: 16 different random sets, drawn once with seed 350. For 15: each network left out in turn. Set beside stage 317's line (.319 / .241) and curve (.276 / .203).
- ER's copies one by one, and their plain average, against W16. If the average gives another word than the rule, both are reported.
- The stopping points; how many networks were still improving at step 20,000.

### Gates: if one fails, nothing is read

- **Reading:** ER .328524 / .283182 and R_stop .284570 / .233423 (all / own) within .002, and one to three small networks joined as in stage 317's report (three: .264 / .191) within .002; 192 and 37 measures.
- **Bias and graph:** ER's and R_stop's numbers, made again, equal the saved ones of stages 323 and 331 within 1e-6 (ER: bias .306 and .288, graph .62).
- **Control:** W16 with its people shuffled leaves the bias as it is with nothing adjusted (within .02) and scores at most .10 in the graph.
- **Runs:** all sixteen have 11 evaluations; their saved commands are the same but for the seed; the exports hold the same people in the same order, at the stopping step.
- **Scorer first:** before any new network is scored, the whole scorer must pass these gates on a stand-in W16 made of stage 288's three networks at several steps. That stand-in says nothing about the question.

### Limits, named beforehand

- One set of sixteen against three copies of ER. The interval covers the choice of people, not a second set of sixteen.
- The sixteen have sixteen different starts; within a copy of ER all regions share one start. That favours W16.
- ER's sixteen regions each see a different part of the brain. This test cannot separate "a smaller part" from "a different part each".
- 2 mm only. It does not settle stage 339's bias result at 1 mm.
- The same 272 people have judged many stages.

### Expectation (before any run; low confidence)

W16 reads about .29 to .30 over all measures and .21 to .23 on own parts: "not enough" on own parts (85%); over all measures "not enough" (60%), "unclear" (35%), "enough" (5%). Bias and graph: W16 close to R_stop.
<!-- RULES END -->

## Built, checked and submitted (26 Dec, written 18:44; no new network has been scored)

- **Trainer:** `net350.py` runs the trainer copy of stage 288's three networks (stage267/warm.py, cee2a4d38d02) with stage 305's loader, which keeps the scans on the GPU (.12 s a step; stage 288's own runs show .82). Against stage 301's copy the only difference is the save-and-continue option.
  The seed sets the start, the batch order and the shifts and turns of the scans; the split into training and new people is fixed by the bank's files. Local test: `mock350.sh`.
- **Submitted 18:09:** `burden-s350-a` (seeds 3 to 9) and `burden-s350-b` (10 to 15), one V100 each, the seeds one after another; logs `adni/logs/stage350_{a,b}.log`, outputs `adni/stage350/`. A stopped run starts again with the same seed.
- **Start-up check passes in both jobs:** seed 42 for 500 steps gives stage 288's ten printed losses, digit for digit, and its first validation value.
- **Scorer check passes** (`burden-s350-check`, 18:12 to 18:43; `check/stage350_mock.log`), on a stand-in W16 of stage 288's three networks at several steps: ER .329 / .283, R_stop .285 / .233, three joined .264 / .191, bias .306 / .288, graph .62;
  bias and graph parts equal the saved ones within 8e-13; shuffled people leave the bias (.636 against .630) and give no graph (.010). The stand-in's own numbers say nothing about the question.
- **Next, by itself:** `wait350.sh` (started from memory, `wait.log`) submits `burden-s350-score` (CPU) once all thirteen runs are done and copies the group results to `back.*/`. It refuses with fewer than thirteen.
- **Departures from the brief:** one run at a time on each GPU, not four (the scans sit on the GPU, so sharing brings no speed); ER's middle copy per measure, as in stages 305 and 317, with the plain average beside it.

## Results (read 27 Dec 2026, 00:17 GMT; files in `back.CNgT/`)

All thirteen runs finished without a stop or rerun (22:22 and 23:03); the CPU scoring ran 23:05 to 23:35. Every gate passes. Rules unchanged (sha256 c9d37ced...). Recounted from the saved reads and draws with separate code (`check/recount350.py`): the reading gaps, intervals and words are the same.

**By the rules, more networks are not enough, on both tables. Over all measures it passes narrowly: .0309 against a line of .03.**

| reading, held-out R² | ER (middle / average) | W16 | R_stop | ER minus W16 | W16 minus R_stop | word |
|---|---|---|---|---|---|---|
| 192 measures (main) | .329 / .329 | .298 | .285 | +.031 [+.014, +.048] | +.013 [+.007, +.020] | more networks are not enough |
| 37 own parts | .283 / .284 | .240 | .233 | +.043 [+.026, +.063] | +.006 [-.007, +.020] | more networks are not enough |

- ER's plain average and each of its copies alone give the same word on both tables (all measures: .0301, .0305, .0323; .0310 for the average).
- W16 has 30% [14%, 52%] of ER's lead over R_stop on all measures, 13% [-13%, 39%] on own parts (computed after the result).
- **How firm (computed after the result, no rule):** the lead itself is clear (interval above 0), its size against the line is not. 40% of the resamples of people put the gap below .03. The spread of the leave-one-out sets suggests another set of sixteen would move it by about .005 (one standard error),
  so it would miss the line about 4 times in 10 and read "unclear". On own parts that chance is about 1%.

| 84 measures, gentler adjustment | ER | W16 | R_stop | ER against W16 | W16 against R_stop | ER against R_stop |
|---|---|---|---|---|---|---|
| bias left, one scan | .306 | .336 | .354 | .030 [.020, .037] real difference | .018 [.013, .025] cannot tell | .049 [.037, .059] real difference |
| bias left, both scans | .288 | .325 | .350 | .037 [.027, .045] real difference | .025 [.018, .034] real difference | .063 [.048, .075] real difference |
| graph score, both scans | .616 | .566 | .562 | +.051 [-.007, +.108] no clear difference | +.003 [-.038, +.044] no clear difference | +.054 [+.002, +.106] real difference |

Described only:
- Networks joined, 1 / 2 / 4 / 8 / 15 / 16: all measures .226 / .251 / .268 / .283 / .297 / .298; own parts .165 / .185 / .203 / .222 / .238 / .240. Stage 317's line said .319 / .241, its curve .276 / .203. Each doubling still adds about .015 (own .02) at sixteen.
- One network left out: .294 to .299 (own .236 to .240); the gap to ER runs from .0299 to .0342, one of the sixteen sets just below the line.
- By group, ER leads W16 clearly in deep grey (+.074 [+.047, +.103]) and the ventricles (+.019 [+.006, +.034]), not in the medial temporal lobe (+.016 [-.009, +.041]).
- Stops (thousands of steps): 42, 1: 8; 2: 18; 3: 20; 4, 5: 12; 6: 6; 7, 8, 9, 10: 10; 11: 8; 12: 14; 13: 16; 14, 15: 12. Only seed 3 had its lowest held-out loss at step 20,000.

Expected: W16 .29 to .30 and .21 to .23, "not enough" on both, bias close to R_stop. Reading was as expected (own parts a little higher); on bias W16 is better than R_stop with both scans, which was not expected.

**What the paper may say:** regions read more than the same number of whole-brain networks with the same total size; having many networks explains about 30% of the lead over all measures (interval 14% to 52%), not all of it. **Not:** which part of the regional design does it (a smaller part, or a different part each), nor anything about 1 mm.
No rule was departed from. The departures from the brief are listed above under "Built, checked and submitted".
