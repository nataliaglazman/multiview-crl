# Stage 479: does the whole repair (fine detail, then the appearance taken out) hold in four other studies?

Written 30 Dec 2026, before any code or number of this stage. The time and checksum are in `written_at.txt`. Natalia, 30 Dec 2026, 18:01 GMT: "Write the rules". **Only the rules are approved. No job is sent before Natalia says yes.** No training; saved 2 mm networks.

## Why

The draft's method is fine detail (LD) followed by nuisance projection (NP). Its third contribution says that the repair is "replicated on new splits of ADNI and in four external cohorts". So far only parts of it were: LD without NP on the new splits, and small matches (RC) without NP in the other studies (Table 4). The full method has not been tested outside ADNI's usual split.

## Known before (all of it)

R2 of 146 GIF volumes in 1,354 AMIGO people (SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 65), both scans, 2 mm, three copies (stages 460, 463, 469):

| network | R2 | minus the usual network |
|---|---|---|
| usual contrastive | .350 | |
| + small matches, own scan | .421 | +.071 [.066, .077] |
| + small matches, other scan | .391 | +.042 [.036, .047] |
| autoencoder | .319 | |
| autoencoder + small matches, easier / equally hard | .397 / .377 | |

- On ADNI (272 people, 253 measures): usual .266, LD .320, LD after NP .319; autoencoder + LD .310. After NP the brightness change reads .07 (usual as it is .60), the position .00 (.26).
- **No reading of LD, of NP or of autoencoder + LD exists for these people.** Nothing about them was chosen from AMIGO.
- These people have been read in several stages, so their readings by the other networks are no surprise.
- A reader fitted on three of the studies and used on the fourth breaks on SABRE for every code (stage 425). So the reader is fitted inside these studies, and the paper must say so.

## Networks and steps

All trained on ADNI's 1,121 training people, seeds 42, 1, 2, step 20,000:
- **LD** (stage 418), **usual** (333), **autoencoder + LD** (418, three copies). Beside them, described: small matches with the other and with the own scan (415, 420).
- **NP exactly as in the paper:** directions learned from 500 of ADNI's training people with stage 418's random numbers, never from AMIGO people, then applied to the AMIGO codes as they are. No threshold is changed.
- Scans: as they are; each with a random brightness curve of its own; each with a random move of its own (up to 3 mm, 3 degrees; stage 420's recipe, new fixed random numbers).

Reader: stage 463's program: five folds, both kinds of volume alike, each study's mean taken out, 1,000 draws of people inside their study and of the three copies, 95% intervals. Both scans side by side is the main reading. Brightness and position are read from a scan's own code with the same folds and draws.

## Questions

**1. Main: LD after NP, minus the usual network as it is (R2 of the volumes).**
- **HOLDS:** at least .015, interval above 0, all three copies ahead. **HOLDS, BUT SMALL:** the same below .015. **DOES NOT HOLD:** the interval's top is below .015. Else **CAN'T TELL**.

**2. Does NP cost anything here?** LD after NP, minus LD.
- **NOTHING LOST:** falls by less than .010 and the interval lies above -.015. **COSTS READING:** falls by at least .010, interval below 0. Else **CAN'T TELL**.

**3. Is the made-up change out?** LD after NP, against the usual network as it is.
- **OUT:** brightness reads at least .05 lower, interval below 0, all three copies, and position no higher (mean). **NOT OUT:** brightness less than .05 lower, whole interval above -.05. Else **CAN'T TELL**.

**THE REPAIR HOLDS IN OTHER STUDIES** needs HOLDS, NOTHING LOST and OUT. Any other result is told question by question.

**4. Second: LD after NP, contrastive minus autoencoder.** Stage 469's words: LEAD (at least .015, interval above 0, three of three), SMALL LEAD (the same below .015), LEVEL (interval includes 0 and lies within .015), the autoencoder ahead (mirror image), CAN'T TELL.

"In each study" may be written only if the interval of question 1 lies above 0 in all four studies. Sizes are given unrounded in the results.

## Checks; if one stops the job there is no answer

1. Export: stage 463's checks (right network, set, seed and step; nobody from ADNI among the people; ADNI's test people get their saved codes again within .001; scans scaled as ADNI's and of the right people; all finite).
2. **NP is the paper's:** applied to ADNI's people it gives the cleaned codes that stage 418 saved, within .001 of a unit's spread, for LD and the usual network. For autoencoder + LD only seed 42 was saved; seeds 1 and 2 are made the same way.
3. Scoring: stage 460's readings of the usual and the small-match networks come back within .001 before any new code is read; exchanged people read between -.05 and .01.
4. A second program agrees within .0005 of a reading and in every word, in the same job.

## Plain explanations, named before the results

1. GIF most likely measured the volumes on the T1 scan, so LD's T1 detail may help for that reason. T1 and FLAIR alone are shown.
2. A lead over the usual network says that asking for local detail helps, not that contrastive learning does. Question 4 looks at that.
3. NP is taught the changes it is tested with. Scanners differ between these studies in other ways; whether a study can be told from the code is described. **Never write that appearance or style is removed.**
4. Three copies from one ADNI split: the intervals over copies are too narrow, so all three must agree.

## Described

T1 alone, FLAIR alone; each study; what is left of the volumes' bias by both adjustments; the main structures by name; the usual network and small matches after NP; the 146 volumes read from moved scans and from scans with changed brightness; how well the study is told from the code before and after NP.

## Expected (mine)

Question 1 HOLDS, about +.055 (92%). Question 2 NOTHING LOST (90%). Question 3 OUT (85%); a little more brightness may be left than on ADNI. Question 4 SMALL LEAD or LEAD (65%).

## What the paper will say

- **The repair holds:** a row in Table 4 ("LD, NP | External, 1,354, 2 mm | 0.350 | x | d [interval]") and in Section 6.2: "The projection, learned on ADNI, also applies to the external cohorts: LD with NP reaches a mean R² of x, against 0.35 for InfoNCE, and a change of the brightness curve is decodable with b instead of c." With "in each cohort separately" only if the rule above allows it.
- **Holds, but NP costs reading or the change is not out:** the same row for LD, then: "The projection does not transfer fully to the external cohorts (…)." Also in the Limitations.
- **Does not hold:** "In the external cohorts LD does not improve on InfoNCE (d [interval]), whereas RC does." The gain of LD is then claimed for ADNI only, and RC becomes the main task of Section 6.
- **Until this stage is read,** the third contribution should say which part was replicated where: "LD on new splits of ADNI, RC in four external cohorts".
- **Question 4** goes to Section 6.3, which waits for stage 470.

## Cost and limits

One export on one V100, at most 60 minutes over all its starts; one scoring job without a card. Each may be sent again after a crash, not after a stop by a check. Codes stay on the cluster (`adni/stage479/`); only group numbers come back.
Volumes only, no thickness or area; mostly healthier people; 2 mm only.
