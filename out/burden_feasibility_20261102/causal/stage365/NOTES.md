# Stage 365: five measures together: does the bias rule hold (one CPU job, no training)

Claimed 27 Dec 2026 08:23 GMT by a Claude session on this PC for a project thread. The user, 27 Dec 2026 08:21 GMT: "Sure", to "can I run the short five-measure bias check? It needs no training" (as the project's
assistant passed it on). One CPU job, no training, no GPU. Saved codes; only group results come back.

## Rules

Put here 27 Dec 2026 08:23 GMT, word for word, before any code of this stage and before any number was computed. sha256 of the text (`rules.txt`, the lines between the fences): `5ad871e6051d010dfff166f3fe76b6f471faf3c35edea3d7c77df6d7a31b4569`

```text
--- RULES (written 27 Dec 2026, 06:20 GMT, https://claude.ai/artifact/7fjAG1a1nhWGSS3hn4HNst) ---
Question. Our bias rule says: bias left = bias with nothing adjusted x the share of the confounding that the code can't read. With one brain measure at a time this holds on ADNI (average miss .02 to .03). Does it also hold when five measures act together?
Studies: stage 323's `several` study: 84 sets of five brain measures (each measure once, plus four picked at random) drive a made-up treatment (through u) and outcome (through v). Same seeds.
Codes: contrastive whole brain (R), contrastive on 16 regions (E), the autoencoder from before tuning (A), three training runs each, both scans, the usual adjustment (way "as now"), the 272 people that no network was trained on.
Found: `several bias` (way "as now") in adni/stage323d/parts/both_{R,E,A}_*of6.npz. Price: `several price` in the same files = the bias with nothing adjusted.
Predicted: price x unread share. Read u and v from each code with ways323.fold_fits (own settings), the same five folds, the same 272 people and the same 1,000 resamples. Unread share = sum(u_left * v_left) / (sum(u*v) - sum(u)*sum(v)/n), with u_left = u minus its prediction, v_left = v minus its prediction, weighted by the resample.
Miss: the mean over the 84 sets of |found - predicted| within a training run, then the median of the three runs. Interval: 2.5 to 97.5 percentiles over the resamples, as in stage 304.
Guess: price x (mean found / mean price), in the same run and resample.
Line 1, small miss: the whole interval of the miss is at or below .04.
Line 2, better than a simple guess: the guess's miss minus the rule's miss (median of the three runs) has its whole interval above 0.
It holds: all three codes pass both lines. Only on average: all three pass line 1, but not all pass line 2. It fails: for any code, the whole interval of the miss is above .04. Unclear: anything else.
Already seen: the averages (simple rule with u only 58.5 / 65.1 / 64.9% predicted, 61.8 / 64.9 / 66.5% found; regions, contrastive, autoencoder). Nobody has looked at the 84 sets one by one.
Checks first: the unread share of u and the price match the saved ones to within .001. The rule says at most 5% is left with the true five measures, and 95 to 105% with the people shuffled. If a check fails, the result doesn't count.
Shown beside, no verdict: one scan at a time, plain main patterns, the simpler form of the rule (u only), and the gentler adjustment ("a tenth"), where the rule is known to say too much.
--- END OF RULES ---
```

## How the scripts read the rules (written 27 Dec 08:37, before anything was computed from real scans)

The rules above are unchanged. Where they leave room:

- **Line 2, order of steps:** the guess's miss minus the rule's miss within each run, then the median of the three runs. The other order (medians first) is printed beside it.
- **The controls:** what the rule says is left = mean of price x unread share over the 84 sets, over the mean price; usual adjustment, both scans, everyone counted once. "People shuffled" is stage 323's own
  control (code X: the autoencoder's first run). T1 and FLAIR alone are printed beside it and do not stop the reading.
- **Unread share of u and price** are compared for every code, scan, run and resample, the two controls included; one distance above .001 stops everything.
- **"A tenth", shown beside:** three forms of the rule. u and v as usually read; u alone as usually read (the form known to say too much); u and v read as the gentler adjustment reads them (both with v's
  settings and a tenth of the penalties).
- **The reading script runs inside the job**, as in stage 323. The arrays hold 1,001 weighted sums over the same 272 people, enough to solve back for one value a person (without a name), so they stay on
  the cluster. Only `result.json`, `result.txt` and the logs come back.

## Checks before anything is submitted

- **Tests** (`test365.py`, 5): the share is the rules' formula, person by person; with u = v it is stage 304's share; the sets and studies are stage 323's; miss, guess, the four words and each check do what the
  rules say.
- **Rehearsal** (`mock_s365.sh`, the real job script on made-up people): stage 323's saved unread share of u and price repeat to rounding (1e-12); a failed part, a second start, a subject ID in a log and a
  changed stage 323 file are handled.
- **Can the lines be passed?** (`worlds365.py`, `worlds.txt`; four made-up data sets at the real size: 982 people, 84 sets, 50 studies, three copies.) Yes: miss .013 to .015, intervals up to .020; the guess's
  miss is .037 to .047 larger. Even a perfectly right rule misses by about .011, from the chance in the 50 drawn studies. The measures there differ a lot in how well they can be read, which helps line 2.
- **Known from before:** with one measure, the regional code's miss in stage 318 was .032 [.025, .040], upper end .0404. So line 1 is tight for that code: it would just have failed there.
- **Resampling lifts the miss** (an average of absolute values), so the interval can start at or above the point value. That makes line 1 strict.

**Files:** `five365.py` (the job's program), `read365.py` (checks, rules), `job_s365.sh`, `submit_s365.sh` (needs `go.txt`), `wait_s365.sh`, `mock_s365.sh`, `test365.py`, `worlds365.py`, `parts323d.sha256`.
**Cost:** one CPU job, 30 parts, about 3 to 8 minutes once it has a node.

**Submitted 27 Dec 08:40 GMT** (`burden-s365`; the user: "Sure", 08:21 GMT; the project's assistant's go after reading the scripts, 08:40).

## Result

Written 27 Dec 2026 08:45 GMT. Job `burden-s365`, 27 Dec, 08:40:50 to 08:43:23 GMT, one start, 30 parts; `out/result.txt` and `out/result.json`.

**Verdict, as the script prints it: IT HOLDS.** The reading went as written: scripts and rules unchanged, one run, one reading.

**Checks, all pass:** price and unread share of u repeat stage 323's saved numbers within 1e-12; with the true five measures the rule says 0.0% is left; with the people shuffled 101.2% (T1 101.1, FLAIR 101.0).

| both scans, usual adjustment | miss (line 1: whole interval at or below .04) | the guess's miss minus the rule's (line 2: whole interval above 0) |
|---|---|---|
| contrastive, 16 regions | .0273 [.0243, .0355], passes | +.045 [+.033, +.054], passes |
| contrastive, whole brain | .0173 [.0193, .0287], passes | +.055 [+.041, +.062], passes |
| autoencoder | .0191 [.0189, .0289], passes | +.051 [+.038, +.057], passes |

The other order for line 2 (medians first) gives the same words. The resampling lifts the whole-brain code's interval above its point value, as noted before the run.

**Shown beside it, no verdict:**
- **The usual adjustment leaves a little more than the rule says:** on average +.024 [+.014, +.030] by region, +.009 [-.001, +.017] whole brain, +.012 [+.004, +.018] autoencoder.
- **Both u and v are needed for single sets:** with u alone the averages are as good, but the miss is .032 to .038 and the correlation of predicted and found shares over the sets .86 to .87 (with both .97 to .98).
- **Gentler adjustment:** the rule says too much, as known: by .049, .028 and .037 (regions, whole brain, autoencoder). Reading u and v the gentle way makes it worse (.116, .059, .061), so that is no repair.
- **Plain components in equal sizes, whole brain, are the exception:** miss .046 [.038, .055] and no better than the simple guess (+.000 [-.006, +.008]).

**Limits.** Drawn treatments and outcomes on real brain measures, not real ones; the same 272 people for what is predicted and what is found; the sums act in a straight line.
