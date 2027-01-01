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
