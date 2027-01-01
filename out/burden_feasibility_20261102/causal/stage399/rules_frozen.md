# Stage 399: peel again and again, on the simulated brains

Written before any training of this stage. Simulated brains only, on the lab PC; nothing goes to the cluster. Follows stage 394: a second network trained on what the first code leaves did not hold the small spot (0 of 5), because it relearned the known factors in curved form.

## Question

If the peeling goes on (a third, fourth, fifth network, each on what all codes before it leave), does the chain in the end hold the spot that the whole-brain contrastive network misses?

## What is run

- Five chains, the five pairs of stage 394: first network Wr seed a (a = 6 to 10), second network stage 394's (seed a + 5).
- Rounds 3, 4 and 5. Each round trains one new network a chain, seeds 16 to 20, then 21 to 25, then 26 to 30, with Wr's command word for word but for bank, seed and name: 11 numbers, random batches, 20,000 steps, stage 267's warm.py cee2a4d38d02.
- What a round trains on: the ORIGINAL scans, less the training people's mean, less their projection on the span of the pattern images of ALL numbers of the chain so far. Each code is computed from the input it was trained on. Images: one straight-line fit on the 2,000 training people, all numbers at unit spread, ridge .001 as in stage 394. One size factor a scan type; voxels that are zero in everybody stay zero; the same step for training, validation and test people.
- Control, "plain": Wr network a with as many other Wr networks as the chain has further codes (2, 3, 4). Fixed order: seeds a + 5, a + 6, a + 7, a + 8, going round within 6 to 15. The first is stage 394's own copy.

## The answer

Stage 302's reader and bar: a code holds a factor if the kernel reader reads its own part at .40 or more in both scan types, in the 1,000 test people. Read from all codes of a chain side by side, each code divided by its size.

- 4 or 5 of 5 chains hold the spot: **finds the missed factor**. 2 or 3: **sometimes**. 0 or 1: **does not**.
- With 2 or more, "because of the peeling" is said only if the plain networks hold it in at least three chains fewer.
- There is a look after each round, so **up to three looks**. The stage ends at the first look with 4 or 5 chains, otherwise after round 5, and the last look made is the answer. Three chances make a lucky pass likelier than one; the report says at which look it came.
- It also ends, and says so, if in a round fewer than 3 of 5 new runs bring their loss to half of its value at step 50, or a check fails.

Second question, the treatment task of stages 302 and 394 (100 tasks a chain, the spot a confounder): is the bias smaller with all codes of the chain than with as many plain networks? "Repairs the estimate" needs a lead of .02 or more with an interval above 0 in both scan types. The word is given at the last look; at looks before it the numbers are only described.

## Checks, or nothing is read

1. The ten Wr codes read as stage 302 read them (within 1e-6).
2. The new networks' arguments are Wr's but for bank, seed and output folder.
3. The new networks at their untrained start do not hold the spot (0 of 5).
4. In every bank: no earlier number predicts the training people's leftovers in a straight line; a second way of computing them (least squares, scan afresh) agrees; the trainer sees the leftovers.

## Only described

Each new code alone (spot and the seven known factors); how much of each new code the chain's earlier codes, and the seven known factors, predict by a curve, beside the same for the plain networks; how much of the spot each round's leftovers keep, and its size beside the rest of its cube; the seven known factors from all codes beside the plain networks.

## Known before

- On ADNI one round of peeling came out worse than a plain second copy (stage 392, 28 Dec 15:13 GMT: -.018 [-.028, -.010]). So a pass here says how contrastive learning behaves; it is no better model for real scans.
- In a small made-up world the same steps read the missed factor at .00, .25, .39 and .41 to .43 after 1, 2, 3 and 4 rounds, against .10 to .13 for plain copies and .60 to .69 for the scans. So a pass by a hair, or a miss by a hair, is what to expect.
- There, peeling read the known factors worse than plain networks (.85 against .94).
- There, an autoencoder gained about as much from it. **A pass is no edge for contrastive learning over an autoencoder.**
- Stage 302's reader still reads a spot held by one code when up to 4 plain codes stand beside it (four region codes, T1: .58 to .64, .68 to .69, .63 to .70, .58 to .69).
- Nothing here tells how the steps would do on ADNI, where nobody knows which factor is missed.
- The rehearsal with region codes that hold the spot in the new network's place (2 chains, 10 tasks) read it from the chain at .63 and .67 and gave the treatment task's word; networks of 10 steps read it at -.17 and -.16.

Guess: finds it 45%, sometimes 25%, does not 30%.

## Order

`run399.sh` waits until stage 398's chain has ended and the card has been empty for 5 minutes (30 if that chain stopped before its end), before each round's leftovers and again before its training. A run that breaks off is started once more by the script, from the start.
