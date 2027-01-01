# Hippocampus check: do the codes miss the APOE4 and amyloid differences because they don't hold them?

Rules written on 27 December 2026, before anything of this kind was computed. No training: saved codes, one short CPU job on the cluster, only group results come back.

- **The user's words:** 27 December 2026, 09:07 GMT, picked "Run the check" ("I write the rules first, then run one short CPU job on saved codes. No training and no GPU.") on the question "Run a short check of the hippocampus result, with rules written first?"
- **Private until the paper is submitted:** no commit, no push.

## Why
Step 5 of the paper says: a code can read hippocampus volume (R2 about .5) by guessing it from the rest of the brain, but hold little of its own part, and so miss differences between groups of people. We noticed this after stage 360, which was planned for another question. Two links in that chain were never looked at:
1. Do the groups really differ in the part of the hippocampus that the rest of the brain doesn't show? If the difference sat in the shared part, the codes should have found it, and the explanation would be wrong.
2. Does the code's OWN READING of hippocampus volume show the difference? Stage 360 compared whole codes, 128 numbers at once. A difference can be held there and still be buried under everything else. A single reading can't be buried.

## People, groups, measures
All as in stage 360 (`adni360.py`: `THINGS`, `things`, `GROUPS`, `group_of`; the same 982 people and the same code files with their checksums).
- Two comparisons decide: APOE4 carriers against others (given age and sex), and people with against without amyloid (given age, sex and APOE4).
- **V**, the volume: stage 360's "hippocampus" (left and right, adjusted for head size, on one scale).
- **V is split into three parts that add up to it:** *rest*, what a straight line on nine other measures predicts (all but amygdala and entorhinal thickness); *neighbours*, what the straight line gains when amygdala and entorhinal thickness join; *own*, what is left (stage 360's own part). The lines are fitted on all 982 people.
- **Difference:** the group's coefficient in a straight line on group and the things it is adjusted for. It splits exactly into the three parts.
- **Size of a difference, d:** the difference divided by the spread that is left within the groups, signed so that V's is above 0.
- **The code's reading of V:** learned and read in different people (5 folds, ten different splits, averaged; every choice made inside the learning people). Two readers: stage 360's straight line on 128 main components, and the paper's usual curved reader on all units (stages 330 and 333). The one that reads V better in people left out is used, whatever it says about the groups. The other is shown.
- **The noisy copy:** V plus random noise, with the same squared correlation with V as the code's reading has. It is what the reading would be if the code held the volume evenly, only blurred.
- **Found:** in 400 people drawn at a time, a 5% test finds the difference, in the right direction (stage 360's test, on one number). 1,000 draws, the same for everything compared.
- **Intervals:** 95%, from drawing the people again 2,000 times.

## Codes
Two decide: **whole-brain contrastive, 2 mm, read from T1** (stage 360's main code), and **sixteen contrastive regions, 1 mm, both scans** (the best code in the paper). Three runs each; numbers are the mean of the runs.
Beside them, no verdict: the other scans, contrastive at 1 mm, both autoencoders of stage 360, the tuned autoencoder of stage 353 if its saved codes have the same people, and the 64 plain main patterns.

## Question 1. Where does the difference sit?
Share of V's difference that lies in each part.
- **Special to the hippocampus:** *own* carries at least half, and its interval stays above a quarter, in both comparisons.
- **Special to the hippocampus and its neighbours:** the line above fails, but *own* and *neighbours* together pass it.
- **Not special:** *own* and *neighbours* together carry less than a quarter in both comparisons.
- **Mixed:** anything else.

## Question 2. Does the code's own reading of the volume show it? (one verdict per code)
- **Not held:** found in under half of the draws, and d is clearly below the noisy copy's (interval of the gap above 0), in both comparisons.
- **Held but buried:** found at most .10 less often than with the noisy copy, in both comparisons.
- **Partly:** anything else.

## What the paper will say
| Question 1 | Question 2 | Section 4.5 |
|---|---|---|
| Special (either kind) | Not held | The explanation stands, now with rules written first. The limit "noticed afterwards" goes. If it is the hippocampus with its neighbours, the text says so, and gives what the codes hold of that part. |
| Special (either kind) | Held but buried | The explanation is wrong and is replaced: the codes hold the difference, but comparing whole codes hides it, so read the measure out first. |
| Special (either kind) | Partly | Both are part of the reason, with the numbers. |
| Not special | any | The explanation is dropped. The paper keeps what the codes read, hold and miss, without saying why. |
| Mixed | any | The shares are reported. No explanation is claimed. |

If the two codes get different verdicts, the text says which is which.

## Shown beside, no verdict
- How much of *own*, and of *own* and *neighbours* together, each code holds.
- The same for all twelve measures and for dementia and age: where a code holds a measure's own part (ventricles, lesions), its reading should show a difference about as well as the noisy copy.
- Whole codes in the same draws (stage 360's test), next to the readings.
- A reading learned on *own* itself instead of on V.
- Only the people that no network was trained on.

## Checks. If one fails, no verdict is given
1. The code files, people and measures are stage 360's (checksums, 982 people, 253 measures).
2. V itself finds both differences in at least 97% of draws (stage 360: 99%).
3. Groups shuffled among people (2,000 times): every reading that decides finds a "difference" in 3 to 7%.
4. The noisy copies find both differences in at least 70% of draws. Otherwise 400 people are too few for a fair test.
5. The three parts add up to V's difference.
6. Before the job: on made-up people the program gives the known answer in three cases. A code that holds the volume evenly: "held but buried". A code that holds only the shared part, with the difference in the own part: "special" and "not held". A difference only in the shared part: "not special".
7. A second count with separately written code agrees: shares and d within .01, found within .03.

## What is known already
- V finds both differences in 99% of draws, FreeSurfer's whole table in 95% and 91%, the best of all codes in 25% and 22% (stage 360).
- Of the own part, the codes hold .00 to .04 by a straight line (stage 360) and .06 to .14 by the curved reader (stages 330 and 333, other people and another definition of the own part).
- With all 792 people, the region codes do find the APOE4 difference and call it a smaller hippocampus. So their reading may show some of it.
- Nobody has looked at the parts of V between these groups, or at a code's reading of V between them.

## What I expect
More than half of both differences special, at least together with the neighbours. The whole-brain code's reading finds them in 20 to 45% of draws, the regions' in 30 to 60%, the noisy copies in 75 to 90%. So "not held" for the whole brain, and "not held" or "partly" for the regions.

## Limits
- The people are stage 360's. The questions are new, the people are not.
- Many of them were also used to train the networks.
- V comes from FreeSurfer, so its errors are in the own part too.
