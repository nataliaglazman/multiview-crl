# Stage 404: a tuning round for the contrastive model (2 mm, whole brain)

Natalia, 28 Dec 2026, 15:37 GMT: "can we do all 3" (thread "Find contrastive's advantage in the codebase"). This is the second: "A tuning round for contrastive like the autoencoder's (batch size, temperature, learning rate), about
12 GPU hours at 2 mm." Covered: 4 tuning runs, at most 3 final runs (V100, at most 16 GPU hours), their exports, the CPU jobs that choose and score. Not covered: more set-ups or seeds, commits, pushes. A job that fails is not sent again
without a new yes.

<!-- RULES START -->
## Rules (28 Dec 2026, written before this stage's code, runs or scores)

### Why

Stage 353 tuned the autoencoder (batches, learning rate, length) and said in its limits: "The contrastive model stays at 20,000 steps and gets no tuning here." Its temperature (.1), batch (32) and learning rate (1e-4) come from the
simulated recipe; the trainer refuses to change the first two for this network. This stage gives contrastive the same kind of round.

### Round 1: tuning, four runs

Stage 333's S command (E's network on the whole 2 mm scan alone, 512 numbers, look-alike batches read again every 500 steps, shifts up to 1.5 voxels, turns up to 3 degrees, 20,000 steps), seed 42, on **stage 353's tuning scans**
(`adni/stage353/s353_tune`: 941 training people; 180 of the 710 people with usable FreeSurfer measures left out, drawn by stage 353). Except as stated:

| set-up | batch | look-alike neighbours | temperature | learning rate |
|---|---|---|---|---|
| A (today's) | 32 | 31 | .1 | 1e-4 |
| B | 32 | 31 | .1 | 3e-4 |
| C | 32 | 31 | .05 | 1e-4 |
| D | 64 | 63 | .1 | 1e-4 |

- **The trainer** is a copy of stage 353's with two changes, off by default: `--batch-size`, and `--tau` allowed for this network (the trainer's own option: the loss is multiplied by the new temperature over the recipe's, so its
  gradient keeps the recipe's scale). With both off the copy must train exactly as stage 353's copy (same weights to the last bit on made-up scans, processor, deterministic). Set-up A runs through the copy with both off.
- **The choice:** stage 353's rule and reader (`tune353.py`: stage 344's reader, the 84 measures, five folds over the 710, scored only on the 180, code at step 20,000): the set-up with the highest mean of the one-scan score (T1 and
  FLAIR averaged) and the both-scans score. Within .002 of the highest, the earlier letter is taken.
- Nothing in round 1 reads the 272 test people.
- **If A is chosen, no final run is trained** and the answer is "tuning gives contrastive nothing here".

### Round 2: the final model, three runs

The chosen set-up on all 1,121 training people, seeds 42, 1 and 2, 20,000 steps, code at step 20,000. Called **T**.

### Scoring, on the 272

Stage 384's reader, unchanged, 253 FreeSurfer measures. Main number: R² with both scans side by side, mean over the 253 with the families counted alike; one scan beside it. Three copies each: the middle copy, with people and copies
drawn again (stage 344's `drawn`).

- Saved codes: **S** (stage 333's contrastive at step 20,000, as stage 353's Se), **AE** (stage 353's tuned autoencoder at step 40,000).
- **Question 1: does tuning help contrastive?** T − S. Line .02 (stage 353's): "TUNING HELPS" at .02 or more with the 95% interval above 0; "no gain worth having" if the whole interval is under .02; else "can't tell".
- **Question 2 (given with its interval, no word): the lead over the tuned autoencoder,** T − AE and S − AE, with both scans and with one.
- Described only: bias left (stage 384's `bias_part`) for T, S and AE; the plain mean, the 84, each family; matching of new people, held-out loss and directions in use at step 20,000 for each set-up.

### Gates: if one fails, nothing after it is run or read

- **G1.** The copy check above passes before any job is sent.
- **G2.** Each run ends with DONE, holds 11 evaluations, differs from stage 333's S run of its seed only in its set-up (and, in round 1, the scans), and its training loss at least halves from step 50 to the end. A final run starts as S
  of its seed does (see the note).
- **G3.** A round 1 code holds none of the 180 among its training people.
- **G4.** No output that leaves the cluster holds a subject ID.
- Note to G2: "starts as S does" means that the matching of new people before training (top-1 among all 275 held-out people, which does not depend on temperature or batch size) is S's within .01; for set-ups A and B also the held-out loss at step 0 within .002.

### Limits, named beforehand

- One seed per set-up in the tuning: a difference between set-ups can be chance, as in stage 353, where the chosen set-up's gain did not carry over.
- Four set-ups, one change each. No combination, no longer training, no batch above 64, no random batches.
- Set-up D sees twice as many scans a step and costs about twice the time.
- The results of S and of the autoencoders on the 272 were known when these set-ups were picked. On made-up numbers (28 Dec) batch size and temperature did not change what was read.
- The same 272 people have judged many stages.

### Expectation (before any run; low confidence)

A chosen: 35%. Question 1 "TUNING HELPS": 10%; "no gain worth having": 55%.
<!-- RULES END -->
