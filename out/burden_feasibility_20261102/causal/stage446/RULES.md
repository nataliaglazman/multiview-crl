# Stage 446: PC with the 16 parcels' own codes as nodes; and links that both scans show

Rules written 29 Dec 2026, before any link of this stage between real values was opened. Freeze: `frozen_at.txt`. Arm 1 (simulated brains) has its own rules, `RULES_sim.md`.
**Asked:** Natalia, 29 Dec 2026, 18:42 GMT: "why aren't we running PC causal discovery on these instead? also we should use just the parcels instead of readouts". The project's assistant wrote the brief (18:46 to 19:02 GMT). Saved codes, one processor job. No training, no graphics card, no commit, nothing deleted.

## The question

Codes read the brain with errors. When errors of several parcels come from the same scan, the parcels go wrong together and look linked. Natalia expected more of this from the autoencoder. T1 and FLAIR of the same person are two readings, so a test can count only what both show.

## Known before

- **Stage 325:** the same graph with older contrastive codes: almost all parcels linked to each other, markers linked to each other and to almost no parcel; one parcel at a time, some linked to tau PET and NfL.
- **Stages 361, 363:** p-tau217 goes with both temporal lobes by the group rule; the scanner is not ruled out. **386:** on T1 the autoencoder's parcels name the right region more often than the contrastive ones, on FLAIR the other way round.
- **Stage 434:** adjusting for a whole code leaves half or more of false links. Weak power at 177 people. **444:** graphs of readings, one marker at a time.
- **The assistant's made-up numbers:** the across-scan test keeps its 5% level and is weak; joined blocks give the most false links; the test can't bring back what a code misses; a pattern without agreement between the scans ruins it.

## Codes, people, nodes

- Region contrastive F16 (seeds 42, 1, 2) and region autoencoder Ap (seed 42; one copy), 1 mm, 16 parcels, 32 numbers a parcel and scan. Untrained parcels (seed 42) beside them, no word.
- **People:** 177 that no network saw, with Abeta42/40, p-tau217, NfL and cognition within two years of the scan (the only set for comparing the two models); described only: all 613, "trained on" always adjusted for; all 458 who also have amyloid and tau PET. The style test: all 311 unseen people.
- **Nodes:** 16 parcels, age, sex, APOE4, the markers, cognition. Age, sex and APOE4 can't be effects, links among them are not asked about. Cognition can't be a cause and is never adjusted for. Age's square is always adjusted for. Again with site and scan settings always adjusted for.
- **Versions of a parcel:** T1 alone and FLAIR alone (their mean is "one scan"); the average of the paired patterns; **across scans** (`across446.py`; not for sets that hold training people, whose errors both scans share); both scans joined in one block (described only).
- **Patterns:** paired, T1 with FLAIR, no label, three ways: main patterns of each scan (training people); best-agreeing pairs (training people); ten main patterns from the training people, then the best-agreeing pairs in the 311 unseen people. A pattern is kept if its scans agree by .4 or more in unseen people in all four trained networks, so every network keeps the same number in a parcel; a parcel without any keeps one. Parcels with fewer than 3 are counted.
- **3 or 5 patterns, the way of cutting, and at most 2 or 3 other nodes beside a link:** chosen in the job by made-up markers only (`choose` in the program states the rule), before any real link is worked out.

## PC

Stable PC, .05. Plain versions: F test from Wilks' lambda. Across scans: chi-square test, twice the smaller p of the two ways. Shares: 400 repeats with 80% of the people (100 for joined and untrained). A share says how steady a link is, not how likely it is to be true. Arrows: PC's colliders and Meek's rules. **Arrows are shown in the main picture only if at least .80 of those drawn at made-up markers (causes of .16) are right**, for that version and set; else links only.
Beside it stage 361's group rule for each marker, because parcels that show the same thing explain each other away.

## Known answers first (real codes and FreeSurfer measures, made-up markers)

- **Arm 2, two markers that share one brain measure** (.3 of each; also .5) and nothing else, beside the whole code (10 and 30 patterns) or the 16 parcels. 400 rounds of 177 of the unseen people with FreeSurfer, stage 434's seven measures. Also two markers with a real link of .04, .08, .16 and no shared cause.
  - **R2** (main: 16 parcels): the wrong link left is at least 10 points lower across scans than with the average of both scans, at the same share of true links (.08) found, and the 95% interval lies below 0: PASS. Else FAIL. CAN'T TELL if the average never finds as many. The two whole-code blocks are second readings.
  - **R3:** the change for the autoencoder minus the change for contrastive. Either direction. One autoencoder copy: training luck is not in the interval.
- **Arm 3, markers of one measure or lobe** (.04, .08, .16 of the marker) or of nothing: linked to a right parcel, only to others, to none. PC and the group rule.
- **Arm 4, how much of a measure one scan's reading holds**, how much its noise hides, how much is missing: r(T1 reading, measure) x r(FLAIR reading, measure) / r(T1 reading, FLAIR reading), ratio of sums. Ridge readers fitted on training people, scored on unseen ones. It takes the errors of the two scans to be separate. Described only. Also ventricle with thalamus, both from one scan or one from each.

## Style test (arm 5)

311 unseen people, four main patterns a parcel and scan, age, sex, site and scan settings adjusted for (also without site and settings). For each of the 120 pairs of parcels: strength (mean squared canonical correlation, freed of chance) within a scan (T1-T1, FLAIR-FLAIR) and across (T1-FLAIR both ways), each as a geometric mean. If nothing but shared anatomy links two parcels, both are equal even when one scan is read better.
- **One-scan part** = 1 - (mean across) / (mean within). Main: beside age, sex, site and settings only; second: beside both scans of the 14 other parcels too.
- **A difference that counts:** contrastive minus autoencoder at least .05 and the 95% interval (400 draws of 80% of the people) on one side of 0. NO DIFFERENCE THAT COUNTS: the interval within .05. Else CAN'T TELL. Seed 42 against 42 is the main one; the other copies and their mean beside it.
- Pairs linked within one scan and across, beside every set of up to 3 other parcels (both their scans), p values joined the same way.
- "One-scan part" can be style, noise, biology that only one scan shows, or image noise that neighbouring crops share. The test can't tell them apart.

## The real graphs (arm 6)

Unseen people, one scan and across scans, all four codes. **A link that one scan shows and across scans doesn't is called "removed" only if made-up links of that size are found across scans in at least 80%; else "can't tell".** A missing link is never "no effect". For the usual chain (APOE4 - amyloid - tau - NfL, brain - cognition, age) the links kept in at least half of the repeats, dropped and added are listed. No winner between the models is declared from the real graphs.

## Gates

1. Stage 434's graph and stage 361's groups come out again.
2. `second446.py`: plain graphs by regressions with causal-learn's own search; the across-scan test by two-stage least squares; the style strengths one pair at a time: within 1e-6, the same links.
3. No link where there is none: made-up markers without a cause, two unrelated markers, one parcel's people shuffled (mean of the four networks, each version and set), all parcels shuffled: at most .07.
4. Style test on made-up scans: one-scan part within .03 of 0 when nothing but anatomy is shared, at least .05 when each scan has its own error.
5. No subject ID in anything that leaves the cluster.
If 1, 2 or 3 fails the real graphs are not read; if 2 or 4 fails the style test is not read.

## Expected (the assistant's predictions, and mine where marked)

The correction helps the autoencoder more, because contrastive training already makes T1 and FLAIR agree. R2 fails for contrastive, because what is missing dominates (mine: fails for both, 80%). The autoencoder has more one-scan links between parcels (mine: 70%). Mine: in the real graphs of 177 people almost no parcel keeps a link to a marker (85%); nearly all missing links end as "can't tell" (90%).
