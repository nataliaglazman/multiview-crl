# Stage 456: with few people, is contrastive's lead in finding links with the brain real, or only the setting?

Rules written 29 Dec 2026, before any number of this stage was seen. Freeze: `frozen_at.txt`.
**Asked:** Natalia, on a card, 29 Dec 2026, 20:56:47 GMT: "Check whether contrastive's lead with 177 people is real or just my setting?" - "Yes, check it". The project's assistant wrote the design; changes below. Saved codes, one processor job, no training, no graphics card, no commit, nothing deleted. If it fails, no other job is sent.

**Known before.** Stage 452, 177 people: with a shared node of 2 patterns and 16 own parts, made-up markers without a link fall from 91 to 69% for contrastive's region codes, from 96 to 93% for the autoencoder's (one copy). The 2 patterns were chosen on the mean of both. Stage 434: whole 2 mm codes, wrong links left with 30 / 60 patterns: contrastive 74 / 46%, autoencoder 60 / 48%.

## Networks

- **A, region networks:** 16 parcels' codes joined; contrastive 3 copies, autoencoder 1, untrained 3.
- **B, whole-brain networks,** 1 mm, final codes of 512 numbers: six pairs (stage 406) and their untrained starts.
- **C, described:** both tuned, 2 mm, three copies each (stage 437) and their untrained starts.

## The brain node and the test

The node is the first k main patterns of all 512 numbers of a scan, each number scaled, from the 1,121 training people. k = 1, 2, 3, 5, 10, 20, 30, 60. One F test asks whether a marker goes with the k numbers, beside age, its square and sex. Level 3%.
**Both scans:** the k paired patterns averaged, or both scans' k patterns side by side (2k numbers).

**Made-up markers:** one cause holds .16 (main) or .30 of the marker, the rest is noise. Causes: all measures with a known place (stage 361's list) and four whole-brain ones (total grey matter, grey and white matter, both lateral ventricles, mean thickness). 40 markers without a cause. The same people and noise for every network.
**People:** 177 drawn from the 219 no network saw who have FreeSurfer (main); 100 of them, and 613 of everybody (most were trained on), described.

## Each model at its own setting

Chosen for each model, number of people and scan apart, on 200 other draws of people: the k with the most links found, one-place and whole-brain causes counted alike, at the weaker strength (.16); within .01 the fewest patterns. For both scans the better way to join them is chosen too. The causes are cut in halves (regions with both sides and all kinds of measure together; all ventricles in one half): chosen on one half, judged on the other, and the other way round. 400 rounds.
**Changed from the assistant's design:** (1) no choice of level: with one test the level is the rate of false links for every model and every k, so 3% is exactly equal for all; (2) both halves take turns; (3) k = 60 added, so that a model that needs many patterns isn't cut off; (4) the way to join the scans is chosen for each model, not set; (5) the interval for A also counts the luck of the single autoencoder copy, taken as large as contrastive's; (6) the lead must point the same way for one-place and for whole-brain causes; (7) stage 452's own graph again with own settings, described.

## Words (177 people, .16, one scan = mean of T1 alone and FLAIR alone)

An arm **holds** if contrastive finds at least 10 points more links than the autoencoder, the 95% interval lies above 0, the difference is above 0 for both kinds of cause, and in B in at least five of six pairs.
- A and B hold: **CONTRASTIVE FINDS MORE** with few people. Only A: **ONLY IN THE REGION NETWORKS** (one autoencoder copy). Only B: only in the whole-brain networks. The same the other way round for the autoencoder. Else **NOT SHOWN**.
- The same words again for both scans.
Intervals: people (scaled for drawing 177 of 219), rounds and copies, for this list of causes; other causes could differ. If contrastive isn't ahead of the untrained networks, its links aren't called learned.

## Described only

Links found against k for every model, scan and number of people; strength .30; 100 and 613 people; C.
**Stage 452's own graph** (one shared node, 16 own parts), 177 people, region networks: shared patterns 2, 5 or 10 and level 5, 3, 2 or 1% chosen for each model apart, with at most 3% false links; the share of markers with any brain link.
**Real links** of the brain node with age, sex, APOE4, the markers and cognition (PC, 3%, own k chosen on all causes), T1, FLAIR and both apart; 177 and 613 people, and 177 with site and settings; 100 repeats with 80%. No winner from real links; a missing link is never "no effect".

## Gates

1. Second look: the nodes from the covariance and from stage 452's saved shared patterns (same spaces within 1e-6); the test by ordinary regressions (no test differs).
2. False links, and links with another person's code, between 2 and 4% for every network, k and scan (the latter on average over k).
3. No subject ID in anything that leaves the cluster.
If 1 or 2 fails nothing is read. `test_fair456.py` (made-up people): people in another order in each file give the same numbers, a missing person stops the program; the cohort in another order with a shorter FreeSurfer list gives the same people the same causes and nodes; a code that keeps the causes in late patterns is found with its own k and not with 2; mixed-up people leave chance only; the words.

## Expected

The assistant: a general lead in B would be a surprise.
Mine: B not shown (85%), difference between -5 and +7 points. A: with its own k, probably 10 to 20 patterns, the autoencoder catches up most of the way; A holds 30%. In all: NOT SHOWN 65%, only in the region networks 25%, contrastive finds more 7%. Contrastive needs fewer patterns in A (75%).
