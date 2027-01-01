# Stage 434: the whole code as one node of a causal graph with blood markers, PET and cognition

Rules written 29 Dec 2026, before any link of this stage between real values was opened; the time of the freeze is in `frozen_at.txt`.
**Approved:** Natalia, 29 Dec 2026, 14:02:27 GMT: "yes", to my offer to repeat stage 325's graph with the newer codes, the whole code as one block. Not covered: training, graphics cards, commits, deleting anything.

## Known before

- **Stage 325** (older T1 codes of 16 regions, 510 people, 359 of them trained on): tau PET and NfL linked directly to the brain (NfL not within one year), amyloid PET explained by tau PET, GFAP by p-tau217, p-tau217 undecided, Abeta42/40 not linked. FreeSurfer's volumes also showed tau PET's link; untrained networks and plain components did not.
- **Stages 115b and 263** (570 and 303 people): no marker clearly linked better than in untrained networks; in 263 only cognition.
- **Stage 433** (these codes, one marker at a time, unseen people, beyond age, sex, site and settings): only the networks with small matches were linked to p-tau217, NfL and entorhinal tau PET. No clear gap between contrastive and autoencoder with the same addition.
- The seven brain measures of the check below are read better from codes with an addition (stage 433's graph test). So I expect the additions to do better in the check too.
- **Not known:** any graph with these codes as a node; how well they work as something to adjust for.

## People (counted before the rules; `back/counts.json`)

Both scans, age, sex, APOE4, cognition and every marker of the graph within two years of the scan:

| graph | markers | seen by no network | everybody |
|---|---|---|---|
| **blood** | Abeta42/40, p-tau217, NfL | **177** | 613 |
| all | the same, amyloid PET, tau PET | 136 | 458 |

**Main set: blood, 177 unseen people.** Chosen from counts and power alone: a link to the brain that holds .10 of a marker is found in .69 of such studies against .52 with 136 people (20 components, F table). The "all" graph is a second reading. Everybody, with "trained on" always adjusted for, is a second reading too: networks partly learn their training people by heart, so it says less about new people. GFAP is left out: it comes from the same blood sample as NfL, and stage 325 found it explained by p-tau217.

## The graph

- **Nodes:** age (with its square), sex, APOE4, the markers, cognition (stage 322's score of ten tests), the brain. Markers and cognition as normal scores.
- **The brain:** all 512 numbers of T1 and of FLAIR side by side, each scaled, cut to **K principal components**. No label is used. They are fitted without the scored people: on the 1,121 training people for unseen people, on everybody outside the set for "everybody".
- **K** is the same for every code. A pilot on made-up variables in *training people* picks it from 5, 10, 20, 30: how often a link of .2 is found, plus how many more false links the codes take away than a shuffled block, averaged over the two usual networks; the smallest K within .01 of the best. Only that average is printed.
- **One test everywhere:** the F test from Wilks' lambda (Rao). Number against number it is the partial correlation test; number against brain the F test of K components; "beside the brain" means the K components are regressed out. In every case here it is exact when leftovers are normal. A test on more columns needs a stronger link.
- **PC,** the stable version, p below .05, sets of any size. Age, sex and APOE4 can't be effects; links among them are not asked about. Cognition is a result and is never adjusted for. **No arrows** are drawn but those that this order fixes, and no causal claim is made from a direction.
- **Check setting:** 2K components. Also p below .01.

Codes, 2 mm, step 20,000, seeds 42, 1, 2: contrastive (c), autoencoder (e), each with fine detail (q, r), each with small matches of its own scan (a, b), contrastive with small matches of the other scan (w, beside). Beside them untrained networks (u), 512 plain image patterns a scan (p), and, for the people who have them, FreeSurfer's 253 measures cut to K components, compared with the codes in the same people.

## First: where the answer is known

Real codes and real FreeSurfer measures of unseen people, made-up variables; 400 draws of 177 people. The seven measures of stage 331: grey matter, ventricle, lesion load, hippocampus, entorhinal thickness, thalamus, frontal area. Age and sex always adjusted for.

1. **Link found:** a variable that holds 0, .05, .1, .2, .3 or .5 of one measure, against the brain.
2. **False link:** the same at 0.
3. **Common cause:** two variables that each hold .3 (and .5) of one measure and share nothing else. They look linked. How often does the link stay beside the code? Beside it: nothing adjusted for, a shuffled block (it hides links only by costing power), FreeSurfer's block, the measure itself.
4. A whole made-up graph: hippocampus -> A -> B, ventricle -> C, entorhinal thickness and A -> cognition. PC's share for each pair.

**Main comparison (common cause of .3, mean of the seven measures, 177 people):** false links left, seven pairs: q - r, a - b, q - c, a - c, r - e, b - e, c - e. Less is better.
**REAL DIFFERENCE:** at least .05, and the 95% interval on one side of 0. **NO DIFFERENCE THAT COUNTS:** the whole interval within .05. Else **CAN'T TELL.** The interval holds the luck of the people (draws of 177 from the pool, scaled up), of the made-up noise and of the seeds (three, so rough). The other pictures (136 people, 2K, cause of .5, all 253 measures) are second readings.

**The test is broken** if false links at 0 lie outside .03 to .07 for any network or the shuffled block, or if two variables stay linked beside their own cause outside .03 to .07. **It is too weak to lean on** if a link of .3 is found in fewer than half of the draws. Then the real graphs are shown, but nothing is concluded from links that are missing.

## Then: the real graphs

The middle one of the three seeds counts for p values. Age and sex are in every set.

**(a) Which markers keep a direct link to the brain?** Largest p over all sets of the other nodes. Holm's correction over markers x 7 networks. **DIRECT:** below .05 after correction. *Direct, but not after correction.* *Linked, not shown beside the others:* only p with age and sex alone passes, corrected. *Not found.*

**(b) Which marker pairs stay linked given the brain?** Largest p over all sets with and without the brain, corrected over pairs x 7 networks. **STAYS LINKED**, *stays, but not after correction*, *not shown*.

**(c) Do the networks differ?** The same seven pairs. The share of a marker that the brain explains beyond age, sex, APOE4 and the other markers, freed of what chance gives, mean of the markers. **REAL DIFFERENCE:** at least .02 and the 95% interval on one side of 0; NO DIFFERENCE THAT COUNTS and CAN'T TELL as above. The interval comes from 400 draws of 80% of the people, the same for every network, scaled to the full number, and from the seeds. A single marker gets a star at 99%. The same with age and sex only, and for how much of the marker pairs' ties the brain takes away: second readings.

**Shares for the pictures:** how often PC links each pair in those 400 draws, mean of the seeds. They show how steady a link is; they are not chances of being true, and a gap between two shares gets no word.

**Again with:** markers within one year only; site and scan settings always adjusted for (classes under 8 people joined; plain least squares, no penalty is chosen, so the trap of leave-one-out after taking group means out can't arise). If a link goes, that may be lost power. **"Not found" is never "no link".**

## Gates

1. The test is not broken (above).
2. Stage 325's own graph comes out again from its codes and programs: p values within .2%.
3. Brain with its people shuffled: linked to a marker below .05 in at most .07 of 200 shuffles, mean of the networks, in every main graph.
4. `again434.py`, written without this program's functions: the same people, p values and shares within 1e-6, the same PC graphs, p from shuffles within .05 of the F table's, and the gaps of the main comparison within .02 with fresh noise.
5. No subject ID in anything that leaves the cluster.

If 1, 2 or 4 fails, the real graphs are not read.

## Plain explanations, named before

1. **177 people are few** for one node with K columns. Missing links are the expected result.
2. **A block takes away false links partly by costing power.** That is why the shuffled block stands beside it.
3. **Better reading of brain size** is enough to win the check; it says nothing about disease.
4. Markers were measured up to two years from the scan, at sites with their own patients.
5. The unseen people have judged many stages, and both additions were kept because they read well in them.

## Expected

Test fair (90%); a link of .3 found more than half the time (65%). Codes with an addition leave fewer false links than the usual ones (75%), by at least .05 (45%); q - r and a - b within .05 (85%). FreeSurfer's block best. Real graphs in 177 people: no direct link after correction (75%), p-tau217 and Abeta42/40 linked with or without the brain (80%), no real difference between networks (90%). In 613 people NfL directly linked (60%), cognition linked (75%).
