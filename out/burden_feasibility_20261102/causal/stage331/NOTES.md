# Stage 331: on real scans, which learned code gives the better causal graph?

Written 23 December 2026, 13:27 GMT, before any graph was drawn on ADNI and before any code of this stage ran on real data. The user, 23 December: "can
you plan experiments 1-5 and run them?" This is number 1 of that list: rules, then one CPU job. Nothing is trained.

## Question

Give a causal graph method the brain measures as a code reads them, plus a table of made-up variables whose causes we know.
Which code lets the method find the right links?

1. The contrastive code or the autoencoder code?
2. The 16 regional codes or the contrastive whole-brain code?

In simulation the contrastive code gives the better graph (.90 against .78; the true factors .90). On real scans nobody has
compared them.

## Design

- **People:** stage 281's 982 with FreeSurfer measures. 710 were trained on. Every graph is drawn in the 272 held out.
- **Codes:** the contrastive code (stage 281's R_stop), the autoencoder (ae512) and stage 305's 16 regional codes, 512 units a
  scan, seeds 42, 1 and 2. T1 and FLAIR side by side for the verdicts.
- **Brain measures (the nodes),** one of each kind, fixed now:

| kind | measure |
|---|---|
| brain size | total grey matter (ST154SV) |
| ventricles | left lateral ventricle (ST37SV) |
| lesion load | white-matter lesion volume (ST128SV) |
| hippocampus | left hippocampus (ST29SV) |
| cortical thickness | left entorhinal (ST24TA) |
| deep grey | left thalamus (ST61SV) |
| cortical area | left superior frontal (ST56SA) |

  How they were picked: the left side throughout; the largest structure of its kind (thalamus, superior frontal area); for
  thickness the usual Alzheimer's region. How well the codes read them played no part. Said openly: stage 304's reads of the best-read
  measures had been seen before (among them ventricle, lesion load, hippocampus and thalamus). The check with 200 other picks, below, is there for that reason.
- **Reader:** stage 304's, unchanged: each measure is read from the code in five folds over the 982, so nobody is predicted by
  a reader that saw them. Measures are prepared as there (head size removed) and scaled to mean 0, SD 1.
- **Known answers:** `simulate_tabular`, the function behind the simulation's graphs, applied to the **measured** values. Each
  study adds three table variables, a treatment and an outcome. One brain measure and one table variable drive the treatment. Another brain
  measure, two table variables and the treatment drive the outcome. 400 studies (seeds 0 to 399), the same for every code.
- **Graph:** stable PC with Fisher's z at .05, as in the simulation. Nodes: the seven measures **as the code reads them**, and
  the five made-up variables.
- **Score:** F1 over the **brain-to-table links** (35 possible, 2 true): 1 = both links found and no false one. Averaged over the
  studies, then over the three seeds. Links between two brain measures are not scored, because their truth is unknown.
- **Interval:** 400 random subsets of 218 of the 272 people (80%, nobody twice), the same for every code. Score ± 1.96 × 2 × the
  SD over subsets; 2 is the usual factor when a fifth is left out (as in stage 320).
- **Beside the codes:** the measured values themselves (the best possible) and a useless code (the autoencoder with its people
  shuffled).

## Sizing on made-up people (Mac, 23 December, before these rules)

982 made-up people with seven correlated measures, 272 held out, and codes that read the measures about as well as real ones do.

| | score, brain-to-table links | score, all known links |
|---|---|---|
| measured values | .93 | .95 |
| a good code | .49 | .86 |
| a slightly worse code | .44 | .85 |
| useless code | .01 | **.78** |

What it changed in the plan I was given:

1. **Only brain-to-table links count.** Five of the seven known links join two table variables. They are the same for every code, so a
   useless code already gets .78, and no two codes could ever differ by .05. The score over all known links is reported beside it.
2. **400 studies, not 100.** With 100, the draw of the studies alone moves the gap by about .02.
3. **Subsets, not resampling with repeats.** Repeating people gives four times as many false links (.72 a graph against .17, with the measured
   values) and lowers every score. Subsets of 80% do not (.18), and their interval has the right width: SD .020 against a real spread of .020.
   Half-size subsets gave an interval that was too narrow.

With the rule below, on 160 new made-up worlds: two equally good codes were called different in 1. A true gap of .05 was called in 85,
one of .11 in 158. The interval held the true gap in 93 to 95%. (Counted in both directions at 13:47 GMT, before the job; an earlier line here
had counted one direction only.)

## Rules, both scans side by side

Two comparisons, each with its own word.

- **A:** contrastive minus autoencoder.
- **B:** regions minus contrastive.

**"Better graph"**: the gap is at least .05, its whole interval lies above 0, and all nine pairs of seeds agree.
**"Worse graph"** is the mirror image. Otherwise **"no clear difference"**.

## Gates: if one fails, nothing is read

1. **Scorer.** On the simulation's saved codes it repeats the graph scores behind the talk figures (`talk_figures_20261223/data/calc_graph.json`), and the
   fast version gives causal-learn's links exactly, one by one.
2. **Reads.** 982 people, 272 held out, and for all seven measures the contrastive and the autoencoder reads repeat stage 304's
   saved ones within .002.
3. **Readable.** The measured values score at least .80.
4. **Floor.** The useless code scores at most .10.
5. **Second script.** The scores of the verdict's codes, computed again one graph at a time with causal-learn, are the same.

## Described, no verdict

**One scan** (T1 and FLAIR scored apart, then averaged), with the same words as above but marked "one scan"; plain principal components, as many numbers as the codes have, whole and by
region; the scan's 64 main patterns; the score over all known links; which measures' links are found; false links; how well each
measure is read. And **200 other picks** of seven measures, one of each kind at random (either side, any cortical region, any deep
grey structure), 100 studies each: does the gap depend on the seven I picked?

## Expectation, written 23 December 2026, 13:29 GMT, before any graph on ADNI

First I looked up how well the codes read the seven measures (saved in stages 304 and 305), then gave 30 sets of made-up people codes that read exactly that well.

| R² of the read | grey matter | ventricle | lesion load | hippocampus | entorhinal | thalamus | frontal area |
|---|---|---|---|---|---|---|---|
| contrastive, both scans | .54 | .87 | .65 | .44 | .26 | .43 | .27 |
| autoencoder, both scans | .52 | .87 | .59 | .37 | .19 | .39 | .34 |
| contrastive, one scan | .59 | .86 | .54 | .44 | .28 | .42 | .30 |
| autoencoder, one scan | .47 | .85 | .38 | .34 | .17 | .38 | .27 |
| regions, one scan | .57 | .83 | .65 | .48 | .20 | .49 | .39 |

- **Rule A: no clear difference** (fairly sure, about 4 in 5). Expected scores about .56 and .53, a gap of about +.03.
- **Rule B: no clear difference** (fairly sure). Regions about .58, a gap of about +.02. Their both-scan reads of five of the seven are not
  saved, so I moved the one-scan differences over.
- **One scan:** the contrastive code clearly ahead, about .58 against .44.
- Measured values about .93, useless code about .01.
- What could make the real scores lower: the codes read hippocampus, entorhinal thickness and thalamus mostly through what these share
  with the rest of the brain (own part read: .02 to .11). Made-up codes hold more of each measure's own part.

## Checks before the job, 23 December 2026, 13:44 GMT

- **Gate 1 passes** (`sim331.txt`): 21 saved simulation codes, 1,050 graphs, every score repeated exactly; the fast version and
  causal-learn differ in no link. Counting only the brain-to-table links, the simulation gives **.88 for the contrastive code, .68 for the
  autoencoder and .90 for the true factors**. That is the pair to set beside this stage's scores, not .90 against .78, which count every link.
- **Overlap between the seven measures.** With 272 made-up people the measured values score .93 when the closest pair has r = .55, .87 at .71
  and .79 at .80. So gate 3 can only fail if the seven turn out to be near-duplicates.
- **Tests** (`test331.py`): six, all pass. **Rehearsal** (`rehearse_s331.sh`): the real job on made-up people, whole; a changed file is
  refused; a restart keeps finished parts and gives the same report; a subject ID in a log is refused. The submit script and the watcher were tried with stand-ins
  (`mock_submit.sh`). All on the files named in `checks.txt`.
- The rules above have not changed since 13:29 GMT.

Files: `pc331.py` (studies, graphs, score), `graph331.py` (the job's parts, the join, the report), `check331.py` (second script), `sim331.py` (gate 1),
`world331.py` (made-up ADNI), `after331.py` (after the result: how firm each word is), `sizing/` (the made-up people behind the rules and the expectation). The job is `burden-s331`: CPU only, one job.

---

## The job

`burden-s331`, CPU only, the one job the user approved. Submitted 13:46 GMT, done 14:03, 23 December 2026. At 13:55 the cluster moved it to another machine: the finished
parts were kept, the rest ran there. Only group numbers came back to the PC (`out/`). Run:ai lists the job as "Failed", with a connection fault as the reason. The label is wrong: the
pod "Succeeded" at 14:03:31 and the job's log ends in GRAPH TEST DONE.

## Gates: all five pass

| gate | needed | found |
|---|---|---|
| 1. scorer repeats the simulation's saved graph scores | exact | exact, 1,050 graphs |
| 2. people; reads repeat stage 304's saved ones | 982 and 272; within .002 | 982 and 272; within .0000001 (the regional reads repeat stage 323's too) |
| 3. measured values | at least .80 | **.934** [.912, .956] |
| 4. useless code | at most .10 | **.007** [−.005, .020] |
| 5. second script, causal-learn, one graph at a time | the same | 5,200 graphs, no link differs |

`check331.py words` on the PC works out the gaps, intervals and words again from the saved scores: the same.

## Result, both scans side by side

| | score [95%] | three seeds | links found, of 2 | false links a graph |
|---|---|---|---|---|
| measured values | **.93** [.91, .96] | | 1.88 | .14 |
| 16 regions | **.62** [.55, .68] | .61 .61 .63 | 1.05 | .12 |
| contrastive | **.56** [.50, .63] | .57 .56 .56 | .96 | .15 |
| autoencoder | **.55** [.48, .61] | .53 .54 .57 | .92 | .11 |
| plain components, four kinds | .51 to .53 | | .83 to .90 | .07 to .15 |
| 64 patterns | .51 [.44, .57] | | .84 | .13 |
| useless code | .01 [−.01, .02] | .01 .00 .01 | .01 | .14 |

- **Rule A, contrastive minus autoencoder: NO CLEAR DIFFERENCE.** +.013 [−.037, +.062]; seed pairs −.017 to +.032.
- **Rule B, regions minus contrastive: BETTER GRAPH, but only just.** +.054 [+.002, +.106]; seed pairs +.042 to +.073. The line was .05.

**One scan (described, no verdict):** contrastive .55 [.50, .61], autoencoder .43 [.37, .49], regions .59 [.53, .64]. Contrastive minus autoencoder +.124 [+.086, +.163], all nine
pairs: "better graph (one scan)". Regions minus contrastive +.035 [−.013, +.083]: "no clear difference (one scan)".

## Reading

1. **With both scans neither model gives a clearly better graph.** The simulation's result does not repeat here: on the same score the contrastive code is far ahead there (.88 against .68).
2. **With one scan the contrastive code is ahead**, by .12, and in all of the 200 other picks of seven measures. The largest part is lesion load: its link is found in .78
   of the studies against .43. A second scan helps the autoencoder (.43 to .55) and hardly the contrastive code (.55 to .56). Stage 304's bias test showed the same pattern (one scan .29
   against .40 of bias, both scans no clear difference).
3. **Regions give a slightly better graph. Say "slightly".** The word sits on the line. Worked out after the result (`after331.py`, described only): with other draws of
   the 400 subsets the interval would stay above 0 in 83% of cases; with other draws of the 400 studies the gap would reach .05 in 63%. The direction is steady: regions
   are ahead in all nine seed pairs, in all 400 subsets, and in 97% of the 200 other picks (.063 on average).
4. **The regions' lead comes from two measures:** frontal area (link found in .63 of the studies against .36) and thalamus (.46 against .31). They are behind on
   entorhinal thickness (.09 against .21) and level on the other four.
5. **Codes miss links; they do not add false ones.** Every code finds about one link of two, and draws about as few false links as the measured values do (.07 to .15 a
   graph against .14). Links go missing mostly for faint measures: the ventricle's is found in .87 of the studies (R² .86), entorhinal thickness's in .21 (R² .26; contrastive code).

**Against my expectation.** Right: rule A (I expected +.03), the one-scan lead, the measured values (.93) and the useless code (.01). **Wrong: rule B.** I expected
no clear difference, with a gap of +.02.

## Limits

- Treatment, outcome and the three table variables are simulated. The test asks whether a code can stand in for a brain measure in a graph. It says nothing about real causes on ADNI.
- "Known" means known from FreeSurfer's number, which is itself a measurement and not the true anatomy.
- Links between two brain measures are not scored. Their truth is unknown.
- The intervals cover the choice of people. The choice of the 400 studies adds about ±.02 to a gap. The seven measures were my pick; the 200 other picks give the same picture for both rules.
- Rule A does not show that the two models are equal: a contrastive lead of up to .06 still fits.
- **Do not set these scores beside the talk figures' .90 and .78.** Those count every link, five of seven of which need no brain code. On all known links a useless code already gets .78 here.
  On this stage's score the simulation gives .88 (contrastive), .68 (autoencoder) and .90 (true factors): `sim331.json`.

## The picture of single graphs, 24 December 2026

The user's OK (24 December 2026: "yes, submit the job to draw the adni graphs") covers one more CPU job, `burden-s331-links`. It draws this stage's graphs again for the
measured values, the autoencoder, the contrastive code and the 16 regions, and keeps every link (`links331.py`). It stops unless every study's score equals the saved
one. No new verdict comes from it.

Written before any link was seen. The study drawn is the one whose scores are nearest the averages, both scans: each code has two scores a study (brain-to-table links;
all known links), averaged over its seeds; their distances from that code's averages over the 400 studies are summed over the four codes (the first study in a tie).
For each code the run drawn is the one whose two scores in that study are nearest those averages (the first run in a tie). The simulated study in `out/graph_sim.png` was
chosen the same way. Links between two brain measures are not called right or wrong, because their truth is not known on ADNI.

Checks before the job: rehearsal on made-up people (`rehearse_links331.sh`: a changed file refused, the whole job, a restart, a score that does not repeat refused, the
check on the PC's side) and a trial of the submit script and watcher (`mock_links331.sh`).

**Done, 24 December, 01:12 to 01:13 GMT.** 11,200 graphs; every score repeats the saved one (within 3.3e-13), checked again after the copy back, and the true links made
afresh are the same. (Run:ai lists the job as "Failed" although its pod succeeded, as it did for the first job.) `out/links.npz`: `truth` (study, parent, child) and one
array for each scan and code (run, study, 12, 12); links only.

The study drawn is number 280: the ventricles drive the treatment, frontal area drives the outcome. All three codes find the first link and miss the second, in each of
their three runs. The false link between covariates 2 and 3 is chance in this study: the measured values draw it too, and it turns up in about 1.5% of studies.

**Changed after seeing the picture.** The rule above draws one run of each code. One run in three of every code adds a false link from lesion load to the treatment, and
the rule happened to pick such a run for the autoencoder only, which looked like a difference between the models. Both pictures now draw a link if at least half of the
code's runs find it. In the simulated picture this takes one false link out of the contrastive panel and changes nothing else.

## For the figures

`out/result.json`: `codes[how][code]` with `score` [value, low, high] and `seeds`; `how` is `both`, `one` (one scan), `T1` or `FLAIR`; `code` is `A` (autoencoder), `R` (contrastive), `E` (16 regions) or `true` (measured values).

- **7B:** autoencoder and contrastive, one scan (.43, .55) and both scans (.55, .56), with a line at .93 for the measured values.
- **8:** whole brain .56, 16 regions .62, both scans.
- **The graphs themselves:** `out/graphs331.png` (`fig331.py`), both scans: how often each code finds the true link of each measure. False links are not drawn.
- `out/graph_sim.png` (23 Dec, 19:15 GMT; the user wanted a graph, not averages): one simulated study as names and arrows, the true graph beside the autoencoder's and the contrastive's. Simulated scans, not ADNI. Study 35 of 0-49: its scores are nearest the averages. A line is a link that at least half of the ten runs find. Made by `sim_graphs.py` (gate 1's graphs, links kept) and `fig_sim.py`.
- `out/graph_adni.png`: the same for one study on ADNI, both scans: true graph, autoencoder, contrastive, 16 regions. A line is a link that at least two of the three runs find. Made by `fig_adni.py` from `out/links.npz`. Links between brain measures are left out (truth unknown).
