# Stage 362: do published brain-scan causal graphs hold on ADNI?

Rules written on 26 December 2026, before anything of this kind was run on ADNI. No training: saved codes, one CPU job on the cluster, only group results come back.

- **The rules page, with sources:** https://claude.ai/artifact/BWmir7VHtCafAUN4jnsUsE (Natalia saw it before saying yes). This file repeats what decides and fixes details the page left open.
- **The user's words:** 26 Dec 22:43 GMT, "what about also stating that we have assumed a causal graph to be correct in e.g. ben glocker's paper but we haven't actually tested this empirically?"; 22:53 GMT, "Yes, run both checks" on the card "Run the two graph checks on ADNI as one CPU job?"

## The graphs (arrows read from the papers' figures)
- **Pawlowski, Castro and Glocker 2020** (arXiv 2006.06485, Fig. 5a; UK Biobank): age and sex to brain volume; age and brain volume to ventricle volume; the two volumes to the scan.
- **Ribeiro et al. 2023**, same group (2306.15764, Fig. 4a): the same, plus sex and scan type to the scan.
- **Counterfactual benchmark 2024** (2403.20287, Fig. 3d; ADNI): as 2020, plus APOE to brain volume and slice number to the scan.
- Two more graphs used on ADNI add grey matter (2303.14349) or head size and grey matter (2410.17691). The last learned its graph from ADNI and tested the arrows it found (20 of 25 held up).

## Check 1: does age reach the scan by another route?
Claim: once the volumes and sex are known, the scan says nothing more about age.
- **Known, main version:** brain volume, ventricle volume, sex. **Stricter version:** head size and grey matter too. Each version gets its own verdict. Scan protocol (the T1's series name), ADNI phase and field strength are known in both.
- **Code:** contrastive, 2 mm, T1, 512 units, three runs averaged (stage 333).
- **Test:** age from smooth curves and products of what is known, then what a ridge reading of the code adds, in people left out of the fit (5 folds, twice). Compared with 999 made-up sets of ages drawn as if the graph were right.
- **The graph leaves out a route:** at least 5 more points of the variation in age, p < .01, and more than volume errors could give. **No sign:** the 95% interval stays below 5 points. **Unclear:** anything else.

## Check 2: does sex reach the ventricles by another route?
Claim: once age and brain volume are known, men and women have the same ventricle volume on average.
- Log ventricle volume on smooth curves of age and brain volume (as measured, not adjusted for head size), the scan labels, and sex.
- **The graph leaves out a route:** the gap is at least .10 SD, its 95% interval excludes 0, and it is larger than volume errors could give. **No sign:** the interval lies within .20 SD either way. **Unclear:** anything else. If the first two both hold, the first counts.
- Beside it: head size known too.

## People
Cognitively normal people with a same-visit pair and the four volumes (about 770) decide. Everyone (about 1,399) and the normal people in no training (about 222) are beside.

## Volume errors
Made-up people for whom the graph is true but the test sees volumes in which 5% of the variation is error. In check 1 the code of these people also holds the true volumes in full, which is the hardest case for the graph. "More than volume errors could give" means above 95% of them (200 datasets in check 1, 2,000 in check 2).

## Details fixed here, still before any result
1. **False alarms** are counted at the 5% level in made-up datasets whose ages (or ventricles) follow another kind of curve than the test assumes: 400 in check 1, 4,000 in check 2. Above 7%: no verdict.
2. **"Find a planted route in 80%":** in check 1, a route through the hippocampus's own part worth 5 points, found with p < .01. In check 2, a gap of .20 SD (the "no sign" bound), because a gap of .10 can't be found that often with 770 people. If this fails, "no sign" is not allowed.
3. The 5 points are what the code READS, which is less than what the route is worth. So "leaves out a route" is harder to reach than a 5-point route.
4. Beside, no verdict: FLAIR, the autoencoder (stage 344), FreeSurfer's hippocampus and thickness in place of the code, the code with those two also known, sex in place of age, sites known too, ventricles not logged.

## What it can't say
A failure means the graph is incomplete for ADNI, not which arrow is missing, nor that it is wrong for UK Biobank. A pass doesn't prove it. FreeSurfer's brain volume (grey plus cortical white matter) isn't exactly FSL's. ADNI chose people partly by diagnosis.

## What I expect
Check 1: a missing route in both versions, because ageing also thins the cortex and shrinks the hippocampus. Hippocampus and thickness alone should show it too. Check 2: less certain.

## Trial on made-up people (before submission)
Quick runs, 30 datasets of each kind. Where the graph is true, no missing route is claimed; where it isn't, both checks find it. One of four cells had 3 false alarms in 30 at 5%; the job counts 400.

## Files
`graph362.py` (the program), `job362.sh`, `submit362.sh`, `wait362.sh`.

## Results (26 Dec 2026, job 23:07 to 23:16 GMT; `out/rule.txt`, `out/result.json`)
1,291 people had all four volumes: 716 normal (208 in no training), 458 MCI, 117 AD. False alarms were 5.0 to 7.0%, so every verdict stands.

**Check 1: THE GRAPH LEAVES OUT A ROUTE, in both versions.** In normal people the volumes, sex and scan labels explain 31.9% of the variation in age, and the code adds 26.0 points [20.5, 31.6], p = .001. Volume errors could give .9.
- Head size and grey matter known too: +22.8 [17.5, 28.4]. This version covers all five published graphs, the one learned from ADNI included.
- Everyone: +24.8 and +24.0. Normal people in no training: +15.2 [7.4, 23.1] (208 people, so the reading is learned from fewer).
- FLAIR +25.9; the autoencoder +22.0 (T1) and +24.3 (FLAIR). So it isn't particular to contrastive training; the difference between the two was not tested. Sites known too: +25.7.
- **I expected hippocampus and mean thickness to show it; they hardly do:** +2.1 [-0.0, 4.3], p = .001. With both known, the code still adds 15.7 [-1.1, 26.2] in normal people and 20.7 [16.3, 24.8] in everyone. What carries the rest is not known (not tested: lesions, regional measures, tissue contrast).
- Sex in place of age: +23.0 (the 2020 graph has no such arrow; the 2023 one has it).
- The planted hippocampal route was found in only 5% (normal) to 49% (everyone), so "no sign" would not have been allowed. It doesn't touch a verdict against the graph.

**Check 2: THE GRAPH LEAVES OUT A ROUTE.** With age and brain volume known, men's ventricles are .44 SD larger [.28, .60] in normal people (volume errors could give .17) and .48 [.37, .59] in everyone.
- Head size known too: .13 [-.01, .26] (unclear) and .09 [-.00, .18] (no sign). So head size is the likely missing piece.

**Not shown:** which arrow is missing in check 1, that the graphs are wrong for UK Biobank, or that any published counterfactual is wrong by a given amount. Some of the age signal could be image contrast, not anatomy; the graphs have no arrow for that either.
