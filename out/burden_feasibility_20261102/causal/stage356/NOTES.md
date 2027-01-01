# Test 1 of the paper plan: do the 1 mm region codes say anything about cognition or disease markers that FreeSurfer's measures do not?

No training: saved codes, two CPU jobs on the cluster (the checks on made-up scores, then the real scores if the checks pass).

- **Rules:** `RULES.md`, copied from the rules page (https://claude.ai/artifact/Ju1wqUQGFowAobszi6Pkvx). They were written on 26 December 2026, before the script. The bar of check 3 was changed the same day, before any real data; `RULES.md` says why.
- **Script:** `README.md` says what each file does. `trial.txt` has everything the script gave on made-up people.
- **The user's words:** 26 Dec 09:52 GMT, "sure", to changing check 3. 26 Dec 11:31 GMT, "Yes and I approve the scoring step now", to "Should I claim stage 344, copy the script to your lab PC and the cluster, and run the checks there as one CPU job?"
- **Expected** (from the rules): question 1 a yes about one time in three. If there is a yes, the lower left region (g09) carries it. No extra for any marker.

## Counted before any score was read (26 Dec 2026 19:57)

- people with a code: 1552
- age, sex, APOE4 and both scans on one visit: 1129
- of these, all ten scores: 1000
- people of stage 320: 701
- amyloid: 914
- ab42_40: 831
- ptau217: 831
- tau: 607
- nfl: 607
- gfap: 607
- FreeSurfer measures: 253
- the whole FreeSurfer table: 982
- of these, age, sex and APOE4: 792
- of these, lesion volume: everyone in the test: 743
- scan-quality numbers filled with the median: 0
- question 1: cognition: 656
- of these, no network was trained on them: 187
- question 4: amyloid: 608
- question 4: ab42_40: 485
- question 4: ptau217: 485
- question 4: tau: 464
- question 4: nfl: 407
- question 4: gfap: 407
- short-list measures missing from the table: []

Checks 2 and 3 used the 656 people of question 1. With nothing planted: 10 yeses in 200 (at most 16). Planted extras found in 200: 3%: 148, 5%: 196, 7%: 200, 10%: 200. The smallest size found at least 160 times: 5%. The checks PASSED.

Next: the scoring step is submitted.

## Results (26 Dec 2026, 19:58 GMT; two CPU jobs, 19:50 to 19:58; `out/verdicts.txt`, `out/score.json`)

**Question 1: NO EXTRA FOUND** (corrected p = .094, bar .05), in 656 people, 187 of them never seen by a network. By the rules the paper claims only better reading and less bias. It also says how small an extra the test could see: 5% in one region (found in 196 of 200 made-up studies on the real codes; 3% was found in 148).

- **Check 4 passes:** with only age, sex, APOE4 and education known, the region codes add to cognition (p < .001).
- **Questions 2 and 3 are not read,** because question 1 is a no.
- **Question 4:** no extra for any of the six markers (corrected p from .33 to .77, 407 to 608 people).
- **Reported without a verdict:** all sixteen regions together explain about 5.6% of the differences in scores beyond the known measures (a rough figure, standard error 3.3, so a 95% range from 0 to about 12%; p = .056 before the correction for also trying single regions). Training runs alone: p = .06, .10 and .17. Without step 1: p = .19. The 187 people no network was trained on: p = .51.
- **Expected:** a yes about one time in three, and no extra for any marker. So this was the likelier outcome.
- **What it does not show:** that the codes hold nothing beyond FreeSurfer. An extra well under 5%, or one spread over many regions, could be missed (on made-up codes, 5% spread over six regions was found in 56% of studies).

The number asked for was 344. Another thread had taken it by the time this chat could reach the PC.
