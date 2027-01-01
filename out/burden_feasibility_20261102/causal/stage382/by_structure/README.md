# Bias left, structure by structure (a side look, 27 and 28 Dec 2026)

From stage 371's saved scores, looked at afterwards: **no rules were written first, and the groups were chosen after looking.** Nothing here is a verdict.

- `look.py`, `groups.py`, `groups.csv`: made on 27 Dec from copies of stage 371's part files. They read the parts from the folder they are run in.
- `check_groups.py`, `check_groups.csv`, `check_groups.log`: a second program (28 Dec) that shares no code with the first two. It adds the 205 cortex measures as one group (plain mean) and a fifth comparison: plain contrastive (three seeds) against the autoencoder on the scans with drawn spots (stage 364's codes, scored in stage 382).

Both scans side by side, gentler adjustment, 272 people. Three runs a model, the middle one; 1,000 draws of people and runs. The 16-region comparison has one run of each model, so its interval covers people only.
"Less bias" is how much less contrastive leaves than the autoencoder, in percent.
