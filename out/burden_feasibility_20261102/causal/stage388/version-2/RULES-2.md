# Rules, second version: does the whole-brain code lack things that both scans show? (ADNI, without FreeSurfer)

Written 28 December 2026, before any real code was read for this question. Natalia chose "Run it under stricter rules" the same day (09:57 GMT). The first version (`../RULES.md`) failed its own safety test on made-up codes, so its answer stays "cannot tell". The paper says so.

**There is no third version.** If a check below fails, the answer is "cannot tell", and only the drawn spots carry the claim.

## Why a new measure and not only new limits

- The first version compared a gap with limits that I had set exactly at the edge of my own made-up results, with no room.
- It also ignored that our networks memorise their training people. In made-up codes that do, almost no direction agrees between new people's T1 and FLAIR codes as well as it asked for (.90), so there would have been too few things to compare.

## Idea

A region network turns the T1 scan of one region into 32 numbers. If another network can predict these numbers from the same person's FLAIR scan, then both scans show what is behind them, whatever ADNI's true factors are. We ask how much of this a second set of region networks predicts, and how much the whole-brain network predicts. We look only at what a region shows by itself, because the big shapes (brain size, ventricles) show in every region and every code holds them.

## Codes (all saved, contrastive, 1 mm)

- **Regions:** the paper's sixteen region networks, 32 units each, three runs.
- **Whole brain:** the network with 512 units at step 20,000, three runs. It is the code that halves the bias for 21 of 245 measures.
- **People:** the 1,121 training people and the 431 that no network was trained on ("new people"). All scores are for the new people.

## What is measured (program: `check2.py`)

1. **Own part.** From each region's 32 units, take away what a ridge on the other fifteen regions' units predicts (same run, same scan). Every person is predicted from other people.
2. **Predict it from the other scan.** The own part of the T1 codes is predicted from FLAIR codes, and the other way round. The reader is the one of Appendix A.3, taught on everyone but the people it is scored on. The score is one R2 over all 512 units, averaged over the two directions.
3. **From three codes of the other scan:** (a) a second run of the region networks, (b) the same numbers scrambled by a random curved map into 512 new ones, which hold the same things in a mixed form, (c) the whole-brain code.
4. **Share** = R2 from the whole-brain code divided by R2 from the second region run.

Runs are paired 1-2, 2-3, 3-1. Intervals: 1,000 resamples of the new people, readers not refitted.

## Rule

- **"The whole-brain code lacks things that both scans show"** if, in all three runs, the share is at most .50, its 95% interval ends below .70, and the whole-brain code predicts less than the scrambled second run (the interval of the difference lies above 0). The last condition is there because a code could hold everything in a form that is only harder to read.
- **"No sign of it"** if the share is at least .75 in the middle run.
- **Anything between:** "small or unclear", said in one sentence.

## Checks that must pass first

1. **No false alarms.** 20 fresh made-up worlds (seeds 1000 to 1019, not used before) in which the whole-brain code holds every factor. The share must be above .55 in all of them, and the rule must not fire once.
2. **It finds real gaps.** In the same 20 worlds with three quarters of the local factors missing from the whole-brain code, the rule must fire in at least 18.
3. On real codes, the second region run predicts the own part with an R2 of at least .05 in every run, so that there is something to compare.
4. With people shuffled, both scores are below .01.

The made-up worlds copy what we know about our codes: their number of units and people, how well a person's T1 and FLAIR codes match in training people (.97 to .98 per unit) and in new people (.80 for regions, .84 for the whole brain), and that most of the match in training people is memorised. They vary the number of factors (60 to 200), how bent each code is, how alike two runs are, and the noise.

## Described only, no rule

The share for everything and not only the own part. The same shares for the tuned autoencoder's whole-brain code, if it is saved for the same people. The scrambled second run against the second run.

A low share would say that the whole-brain code gives a reader less of what both scans show. It would not say what these things are. Some may come from the scanner or from how a scan was lined up, and not from anatomy.

## Cost

The made-up worlds run outside the cluster. The real codes take about 20 CPU minutes, nothing is trained, and only averages and intervals leave the machine.
