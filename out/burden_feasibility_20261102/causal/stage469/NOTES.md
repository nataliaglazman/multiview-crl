# Stage 469: with equally hard small matches in both, does contrastive's 2 mm lead hold in four other studies?

Rules written 30 Dec 2026, before any AMIGO code of stage 462's networks existed. Natalia's yes is in `approved.txt`. No training. One export job on one graphics card (at most 3,600 s over all starts) and one scoring job without a card. Each may be sent again after a crash, not after a stop by a check.

## Why
Stage 460 read contrastive .421 against the autoencoder's .397 in these people, both with small matches inside each scan. But the tasks were unequal: contrastive's answers came from a second, separately moved look at the scan, the autoencoder's from the same look as its code, which is easier. Stage 462 trained an autoencoder with the harder task and its pull set to contrastive's, and networks with small matches only. On ADNI (272 people) contrastive led that autoencoder, .321 against .298, and small matches alone read as much as contrastive (.320).

## Networks (2 mm, 512 numbers a scan, step 20,000, seeds 42, 1, 2; all trained on ADNI's usual split)
- **o**: contrastive, whole-brain T1-FLAIR match + small matches (stage 420). Codes and readings saved by stage 460.
- **j**: autoencoder with equally hard small matches (stage 462). New here.
- **k**: small matches only (stage 462). New here.
- **e**: the older autoencoder with easier small matches (stage 420). Saved by stage 460; for comparison only.

## Reading
Stage 463's programs, unchanged, with another list (`netlist.py`): 1,354 people (SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 65), 146 GIF volumes, five folds, both kinds of volume alike, each study's mean taken out, 1,000 draws of people inside their study and of the three seeds, 95% intervals. Both scans side by side is the main reading. If the left-out formula fails a check for any set, everything is read with penalties chosen on people kept apart.

## Questions
1. **Main: o minus j.** LEAD: mean at least .015, interval above 0, all three seeds ahead. Then, and only then: "with equally hard small matches in both, contrastive's code reads more in other studies too". SMALL LEAD: the same but below .015. LEVEL: the interval includes 0 and lies within .015 of zero. THE AUTOENCODER IS AHEAD (LEAD or SMALL LEAD): the other way round. CAN'T TELL: anything else.
2. **Second: o minus k**, the same words. It says whether the whole-brain T1-FLAIR match adds anything to small matches. Whatever comes out is told beside the main answer. Unless it is LEAD or SMALL LEAD, a lead in question 1 is a lead of contrastive learning over rebuilding, not of pairing T1 with FLAIR.

The words of k minus j are printed for description only. Sizes unrounded.

## Described only
Each scan alone; each study; a reader fitted on three studies and used on the fourth; bias left by both adjustments; the main structures by name; `measures.csv`.

## Expected
Question 1 LEAD, about +.024 (85%). Question 2 LEVEL (55%) or CAN'T TELL; SMALL LEAD or LEAD 25%.

## Checks; if one stops the job there is no answer
- Export, E1 to E5 as in stage 460: right network, set, seed, step and kind of small matches; nobody from ADNI among the people; ADNI's test people get their saved codes again within .001 of a unit's spread; scans scaled as ADNI's and of the right people; all finite.
- Scoring, C0 to C3: people matched by row, study and the list's checksum; stage 460's readings of o and e come back within .001 before any new code is read; every code met the same people, folds, draws and made-up studies; all finite.
- Exchanged people (seed 42 of o, j and k) read between -.05 and .01, otherwise CAN'T TELL.
- A second program agrees within .0005 of a reading, 1e-9 of an interval, and in the words; it is run on the cluster in the same job.

## Known before
Stage 460's o .421 and e .397 in these people. Stage 462's readings on ADNI. No AMIGO code of j or k exists, and nothing about them was chosen from AMIGO.

## Limits, to be said with the result
- Volumes only, no thickness or area; mostly healthier people; GIF most likely worked on the T1 scan.
- Three seeds from one ADNI split; intervals over three seeds are too narrow, so all three must agree.
- These people have now been read in several stages.
- 2 mm only. At 1 mm stage 460 found both level (.402 against .404), with the older, unequal small matches.

## Privacy
Files with a row a person stay in `adni/stage469/` on the cluster. Only group results come back; the jobs refuse an output that names a person.
