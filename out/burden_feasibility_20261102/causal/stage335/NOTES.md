# Stage 335: is the faint spot learned when nothing else is left to learn?

Desktop session ba02715e (stages 295, 296, 302 and 326). **Rules written 24 Dec 2026 08:39 GMT, before any scan of this stage was made or any run started.** The user has not said yes yet.

## In plain words

Contrastive training seems to learn the features that T1 and FLAIR share one after another, the strong ones first. A faint one may then never get its turn.
Stage 326 points that way: the same tiny spot is learned in a region without other fine features (g09, 4 of 5 codes) and not in one with them (g01, 0 of 5), nor in
the whole brain (0 of 10 so far). But the two regions differ in other ways too, and the idea came after the result.

So here the people, the spot and the training stay the same. **Only the other features are hidden.** If the spot is now learned where it was missed, the other features kept it out.

## Words

- **Spot, own part, held, look-alike batches, seed:** as in stage 326's notes. A code holds the spot when its own part reads .40 or more, from T1 and from FLAIR.
- **Hidden:** drawn at one level in every person's scans: the average, and for the ventricles one SD below it. The stored true values do not change.
- **The bare scans:** stage 326's scans at 40%, with six features hidden (ventricles, burden, thickness, temporal lobe, left–right, sulcal width; levels in `levels335.py`). Only brain size and the spot still differ between people.

## The runs (10)

| arm | what the network sees | units | seeds | the same runs with every feature visible (stage 326, 50,000 steps) |
|---|---|---|---|---|
| W | the whole brain, bare scans | 11 | 6–10 | 0 of 5 hold the spot (−.01 to .00) |
| R | region g01, bare scans | 8 | 6–10 | 0 of 5 hold the spot (−.01) |

E's network, look-alike batches (31 neighbours), 50,000 steps, stage 301's trainer. Every argument is that of stage 326's runs but for the scans.

## The rules (read at 50,000 steps by stage 326's reader)

1. **An arm learns the spot** if 4 or 5 of its 5 codes hold it. **It does not** if 0 or 1 hold it and it is not still climbing (stage 326's measure: the median rises by less than .05 from step 40,000 to 50,000).
   Anything else is not decided: five more seeds (11–15), then 8 or more of 10, or 2 or fewer and not climbing. In between: "learned in some seeds", and no sentence of rule 2 is read.
   As functions, with a test: `rules335.py`.
2. **The words:**
   - both arms learn it: "Stronger features keep a faint one out. That is why the whole-brain code loses it."
   - R learns it and W does not: "Stronger features keep it out in the region. In the whole brain it is also too small a part of the scan. A region helps in both ways."
   - W learns it and R does not: "Stronger features keep it out of the whole-brain code. Region g01 has another reason, not known."
   - neither: the idea is wrong and is dropped.
3. **Gates.** Scans: the same people and true values as stage 326's, bit for bit; with nothing hidden the builder gives stage 326's scans; a reader trained with the labels finds the spot at .60 or more in the whole scan
   and in g01, and the own part of each hidden feature at .10 or less. Runs: the right trainer and arguments, 50,000 steps, brain size held in at least 4 of 5 codes of an arm, untrained codes below .40 for the spot.
   The loss is reported and is no gate: with two features left, people are harder to tell apart, so it may stay high.

## What I expect

- R learns the spot: about 2 in 3. It should come by step 20,000 to 40,000 (g09 took 40,000 with half of g01's share of the spot).
- W learns it: about 1 in 3. In the whole brain the spot is about five times a smaller part of the variation than in g09.

## What was checked before any scan is built (no training)

- With nothing hidden the builder gives stage 326's scans bit for bit. With six features hidden the true values are unchanged and the spot looks the same (12 people; the mean of the box around it follows today's scans at r = .98 in T1 and 1.00 in FLAIR).
- **A fault found and mended before any build (08:56).** With every hidden feature at its average, the smallest brains (below −1.8 SD, about 4 in 100 people) have no room for the lesion beside the ventricles, and the generator
  replaced those people by others. With the ventricles one SD smaller in everyone, every brain size from the smallest (−4.02 SD) to the largest fits. Each person is also tried with the full anatomy first, so that the same people are refused as in stage 326.
- **All 3,400 people are stage 326's, with the spot at the same place and clear of the lesion** (`room335.py`, `checks/room_*.txt`, 09:03). The builder's test passes (`checks/test335.txt`).
- The reader gives the known answer on stage 326's own runs (both arms 0 of 5), and its 30 reads of region g01 are this morning's to the last digit.
- The gate on the scans fails on stage 326's own scans, as it must, and names the six features that still show (09:04). Its label reader gives stage 326's table there, to every printed digit. The run script's commands are stage 326's but for the scans and the names.

## What it cannot show

- One faint feature, one network, look-alike batches only. Random batches never gave the spot in g01 or g09 (stage 326), and the idea does not explain why.
- Which of three ways stronger features keep the spot out: they take the training time (longer training would help), they already tell people apart so that the spot adds nothing (look-alike batches should help),
  or they fill the code (more units would help). The test only says whether they do. Stage 326's ten whole-brain runs with 128 units, done tonight, answer the last of these for the whole brain.

## What is already published (abstracts read 24 Dec, 08:58; not the full papers)

- A few easy shared features can suppress, even fully prevent, the learning of others in contrastive training: Chen, Luo and Li, "Intriguing Properties of Contrastive Losses", NeurIPS 2021 (arXiv 2011.02803).
- InfoNCE alone does not prevent it, and harder negatives trade some features for others: Robinson and others, "Can contrastive learning avoid shortcut solutions?", NeurIPS 2021 (arXiv 2106.11230).
- A theory of it as a bias toward simple solutions, with wider codes and better augmentation as cures: Xue and others, "Which Features are Learnt by Contrastive Learning?", ICML 2023 (arXiv 2305.16536).
- Codes are learned one dimension at a time: Simon and others, "On the Stepwise Nature of Self-Supervised Learning", ICML 2023 (arXiv 2303.15438).

So "stronger features keep faint ones out" is known. New here would be: real pairs of scan types with known causes, regions as the cure and when they work, and what a lost feature does to an effect estimate. `paper/` cites none of the four yet.

## How it runs

`start335.sh` does everything in order: scans, region g01, the gate, the wait for stage 326's runs, the ten runs (`long335.sh`), the read (`read335.py`). It refuses to start unless the user's words stand in `word.txt`.

## Cost

This PC, no cluster: scans 15 minutes and 7 GB, then ten runs of 50,000 steps, five at a time, about 7 hours. They can start when stage 326's whole-brain runs end (24 Dec, about 20:30) and end at about 04:00 on 25 Dec.
