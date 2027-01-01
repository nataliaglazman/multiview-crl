# Stage 360: two groups of people differ in one thing. Can our saved ADNI codes say what it is?

Rules written on 26 December 2026, before anything of this kind was run on ADNI. No training: saved codes, one CPU job on the cluster, only group results come back.

- **The user's words:** 26 Dec 22:20 GMT, "ok", to "The next step would be the same test on our saved ADNI codes, with no training. Shall I run it?" I answered: "I'll take that as a yes to the ADNI test."
- **Why:** the user doubts that the paper's story is strong enough. New story on the table: two scans per person can show what differs between two groups of people, without choosing in advance what to look for. It works on simulated scans (below). This stage asks whether it works on real ones.
- **Closest paper:** arXiv 2510.14073 (ICLR 2026). It looks at one unit at a time and assumes that each change has its own unit. We use the whole code at once and don't need that.

## The idea in one paragraph
Make up two groups from real people, so that the groups differ in one brain measure and the truth is known. Give the method the two groups' codes only. Does it notice a difference? Does it name the right measure? Then do the same with groups that nature or illness made (APOE4, amyloid, dementia, age), where we know roughly what to expect.

## People and measures
- The 982 people with a code and FreeSurfer's whole table (253 measures, adjusted for head size; stage 187's people). A made-up trial takes 400 of them. The other 582 are only used to learn what each measure looks like in a code.
- **Twelve things that can differ**, each a FreeSurfer measure or the mean of a few (the exact list is `THINGS` in `adni360.py`): brain volume, ventricles, hippocampus, amygdala, entorhinal thickness, deep grey matter, temporal, frontal, parietal and occipital thickness, white matter lesions, left minus right ventricle.
- What differs between the groups is a thing's **own part**: what a straight line on the other eleven doesn't predict. The groups are about .83 SD apart in it.

## The method (`core360.py`, the same for every code)
1. **Do the groups' codes differ?** The difference between the two group means, weighed by how much people vary in each direction. How much smoothing is picked by the trial itself, and the same pick is made in 199 shuffles of the groups, so the false-alarm rate stays 5%.
2. **What differs?** Each measure has a look in the code: how the code changes with it, the other eleven held, learned in the people outside the trial. The name is the measure whose look fits the difference best.
3. **Is it something that isn't on the list?** The same test after taking out all listed measures.

## Codes
All at the end of training (20,000 steps), three runs each, T1 alone, FLAIR alone, and both scans side by side. A code's units are put on one scale and turned to their 128 main components, without the groups.
- **C2 and A2 (the main pair):** contrastive and autoencoder at 2 mm, alike in everything but the loss (stages 333 and 344).
- **C1 and A1:** the same pair at 1 mm (stages 276 and 344). **R1:** the 16 region codes together (stage 330), and one region at a time for WHERE.
- **P:** 64 plain main patterns of each scan, keeping their own spread (their better setting on simulated scans).
- **One unit at a time (arXiv 2510.14073, its first pick):** on C2's 512 units, and on its 64 main components. The better of the two on T1 is used.
- **L:** the twelve measures themselves in place of a code (the most one can hope for). The scans cube by cube (8 mm), as a stand-in for a voxel-wise test.

## Question 1 (decides). How often is the difference found AND named right, on average over the twelve things? (T1 alone, 400 people a trial, 400 trials a thing)
- **Worth building the paper on:** contrastive (C2) is at least .10 ahead of the autoencoder, of the plain patterns AND of one unit at a time, every 95% interval above 0, and right in at least half of the trials.
- **Not worth it:** contrastive is level with or behind any of the three, or right in under a third of the trials.
- **In between:** a section of the paper, not its main story.
- With both scans side by side: if the lead over the autoencoder isn't shown (interval not above 0), the story must say that it is for one scan.
- Intervals: people from 20 subsets of 80% (twice the spread), runs by their own spread, as in stage 344. The trials are the same for every code.

## Question 2. The thing that differs is NOT on the list
How often is a difference beyond the other eleven measures found? **Yes** if contrastive (C2, T1) finds one in at least half of the trials, with at most 8% false alarms when the thing IS on the list. Testing the other eleven measures instead should show next to nothing, because an own part is what they don't predict.

## Question 3 (described, no verdict). Groups that nature or illness made
APOE4 carriers (given age and sex), amyloid (given age, sex, APOE4), dementia against normal cognition (given age and sex), older against younger (given sex), and ADNI4's scanning protocol against the earlier ones (given age, sex, APOE4; a difference here is a warning, not a finding). For each: is there a difference, what is it called, which regions, is anything left beyond the list and beyond FreeSurfer's whole table, and how many people are needed beside FreeSurfer's table, the hippocampus alone and the cubes.

## Shown beside, no verdict
FLAIR, both scans, 1 mm, the region codes; 200 and 600 people a trial; trials of 200 drawn only from people no network was trained on, beside 200 from the training people; looks learned in 50, 100 or 200 people instead of all 582; how much of each own part a code holds; which region is the clearest.

## Checks. If one fails, no verdict is given
1. Nothing differs (random groups, 2,000 trials): every whole code finds a "difference" in 3 to 7%, one unit at a time and the cubes in at most 7%.
2. Every code file is the named one (checksums), with the same people in the same order; 982 people and 253 measures.
3. The twelve measures themselves name the difference in at least 90% of trials.
4. Before this: the method on simulated scans, where the truth is known (next section).

## What is known already
- **Simulated scans (1,000 people, seven factors, 200 a trial, T1; `out/sim/`).** Found and named right on average / for lesions, the hardest: contrastive 10 units .95 / .85, 128 units .94 / .85, main encoder .92 / .89, autoencoder 64 units .72 / .00, 64 plain patterns .46 / .01, one unit at a time on contrastive .55 / .04 (10 units) and .68 / .18 (128), true factors .98 / .99. With own parts taken as here (a straight line on the others): contrastive .97, autoencoder .69, one unit at a time .57 to .77.
- The thing NOT on the list, simulated: contrastive finds a difference beyond the list in .99, autoencoder .78; false alarms .05.
- The method's two choices (how the smoothing is picked, and naming by the best-fitting look instead of the largest weight) were made on the simulated scans on 26 December, before any ADNI trial. They raise every code's score a little (contrastive .91 to .95, autoencoder .71 to .72).
- **ADNI, known before:** a code reads about .2 to .3 of a typical measure's own part (stages 330 and 344), and the contrastive code's lead over the autoencoder is modest, largest for lesions. With both scans the autoencoder nearly catches up (stage 337). None of these used groups of people.

## What I expect
Contrastive names the difference in about half of the trials, the autoencoder in .05 to .10 fewer, one unit at a time and the plain patterns in about a third. So "in between" is the likeliest verdict. Lesions should show the largest gap to the autoencoder. APOE4 and amyloid: hippocampus, amygdala or entorhinal cortex, if anything is found. Nothing beyond FreeSurfer's whole table (stage 356 found none).

## Files
`core360.py` (the method), `sim360.py` (on simulated scans), `adni360.py` (on ADNI), `job360.sh`, `submit360.sh`, `wait360.sh`; `test360.py` and `trial360.sh` (the whole program on made-up people, `mock.txt`).

## Run
- Submitted 26 December 2026, 22:46 GMT (`burden-s360-groups`), after the rules above were fixed and the trial on made-up people had passed (`mock.txt`). Checksums of the rules at that time: NOTES.md e097247477dd, core360.py 4b25e950a982, adni360.py 9a82afd7277b.

## Results (read 26 December 2026, 23:30 GMT; the job ran 22:47 to 23:20, 763 parts)
- **Checks pass.** Nothing differs (2,000 trials): whole codes .044 to .058, unit search and cubes at most .054; the twelve measures themselves 1.000. A second count (`recount360.py`, written before the result was in, no shared code) gives the same numbers.
- **Question 1 (T1, 400 people): IN BETWEEN, a section, not the main story.** Found and named right: contrastive .392 [.356, .428], autoencoder .323, plain patterns .192, one unit at a time .173. Contrastive is ahead by .069 [.043, .094], .200 [.178, .221] and .219 [.188, .250]. FLAIR: ahead of the autoencoder by .087 [.060, .114]; both scans: by .046 [.022, .069], so the lead holds.
- Where the lead comes from (contrastive / autoencoder): lesions .56 / .10, left minus right ventricle .99 / .68, deep grey matter .40 / .13. Ahead in 5 of 12 measures; behind in occipital thickness (.22 / .32) and brain volume (.56 / .64). 1 mm is no better (.388 / .328). The 16 region codes together are the best code (.438; lesions .91).
- **Hippocampus and entorhinal thickness: no code names them (.01 to .04).**
- **Question 2: NO** (.470, the bar was .50; autoencoder .421; false alarms .048). Testing the other eleven measures instead: .031.
- **Question 3, 400 people drawn.** APOE4: hippocampus volume alone .99, the twelve measures 1.00, FreeSurfer's table .95, every code .04 to .25. Amyloid: .99, .93, .91, every code .01 to .22. With all 792 people the region codes do find the APOE4 difference (p .010 to .027) and call it a smaller hippocampus in every run and scan; the whole-brain contrastive codes give p .012 to .127. Dementia and age: every code finds them from 200 people. Beyond FreeSurfer's table: nothing steady for APOE4, amyloid or dementia; age yes (p .001 to .009 for contrastive); ADNI4's protocol yes (p .001), a warning.
- **Noticed afterwards, no rule:** how much of a measure's own part a code holds says how often a difference in it is found (72 pairs of code and measure, T1: r .94, ranks .96). The usual reading of the whole measure says it less well (r .73, ranks .52). The hippocampus is the clearest case: read at .52 as a whole, its own part at .01.
- **Against the expectation:** "in between" was right, and so were lesions as the largest gap and the autoencoder's distance (.07). Contrastive reached .39, not about half; unit search and plain patterns .17 to .19, not a third.
