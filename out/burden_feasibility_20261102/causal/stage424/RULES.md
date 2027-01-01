# Stage 424: a batch-size round at 2 mm (whole brain), for both models. Rules, written before any code or run.

Natalia, 29 Dec 2026, 06:21 GMT: "Continue trying to find the contrastive edge". When these rules were written nothing was approved: a card with this round was put to them at about 06:50 GMT. Nothing is sent before their answer; the answer is recorded in NOTES.md. Batch 256 (set-up F) is run only if their answer includes it.

## What was known before (stage 404, saved files)
Whole brain, 2 mm, 253 measures, 272 people, three copies each. T = contrastive tuned (batch 64), S = today's contrastive (batch 32), AE = stage 353's tuned autoencoder (random batches, learning rate 3e-4, batch 32, 40,000 steps).
- Reading, both scans: T .283, S .265, AE .235. T - S +.019 [.009, .026] ("can't tell" at a line of .02). T - AE +.048 [.026, .067].
- Bias left, both scans: T .409, S .428, AE .427 by the gentler adjustment; .480, .481, .500 by the usual one. T leaves less than AE by .018 [.006, .032] and .020 [.012, .028].
- T against AE was looked at after the fact, and the autoencoder was never tried at a bigger batch. This stage closes both gaps and asks whether more batch widens the lead.
- On made-up numbers bigger batches did not help (code review, 28 Dec). My guess before any run: batch 128 beats batch 64 in the tuning, 1 in 2; the lead over the best autoencoder reaches .06, 1 in 3.

## Round 1: tuning (stage 353's tuning scans: 941 training people, 180 left out; seed 42; 20,000 steps)
- **E:** stage 404's set-up D with batch 128 and 127 look-alike neighbours.
- **F (only if approved):** the same with batch 256 and 255 neighbours. If it does not fit the card, the job says so, F is dropped, and that is not a failed job.
- **H:** the autoencoder, stage 353's winning set-up C (random batches, learning rate 3e-4), with batch 64.
Scored on the 180 left-out people by stage 353's rule, unchanged, as stage 404 used it. Contrastive: the choice is among D (stage 404's saved tuning run), E and F. Autoencoder: among stage 353's saved tuning runs and H. A saved set-up keeps its place unless a new one beats it by the rule.

## Round 2: final runs (all 1,121 training people; seeds 42, 1, 2), only for a new set-up that was chosen
- Contrastive, if E or F is chosen: three runs of it, 20,000 steps: **T2**.
- Autoencoder, if H is chosen: three runs of it, 40,000 steps as stage 353's final runs: **AE2**.

## Reading
Stage 384's reader, unchanged, as stage 404 used it: 253 measures, 272 people, families alike, both scans (one scan beside), the middle of three copies with people and copies drawn again. Bias left by the gentler and by the usual adjustment, as stage 404's reading job computed it.
C* = T2 if it was trained, else T. A* = AE2 if it was trained, else AE.
1. **Does a bigger batch help contrastive further?** T2 - T. "YES" if at least .010 with its 95% interval above 0; "no gain worth having" if the interval's upper end is below .010; else "can't tell". If neither E nor F was chosen: "no: not chosen in the tuning".
2. **Does a bigger batch help the autoencoder?** AE2 - AE, same words. If H was not chosen: "no: not chosen in the tuning".
3. **THE EDGE, tuned against tuned: C* against A*, both scans.** "EDGE HOLDS" if C* reads at least .03 more with the interval above 0 AND leaves less bias by both adjustments, both intervals above 0. "no edge" if the reading interval includes 0, or the bias left is not less by either adjustment. Otherwise "edge in part", with what holds.
4. **Is the lead wider than before this stage?** W = (C* - A*) - (T - AE) in reading. "WIDER" if W is at least .010 with its interval above 0; "narrower" if W is at most -.010 with its interval below 0; else "the same".
If no new set-up is chosen, question 3 repeats a comparison that was already seen in stage 404; the report must say so, and that the autoencoder's bigger batch was tried and lost in the tuning.
Beside, described only: one scan; by family of measures; hippocampus, ventricles, lesion load; bias with one scan; new people matched, loss on new people and directions in use by set-up.

## Gates
- **G1.** The trainer is stage 404's warm.py, unchanged (checksum). Before any job is sent, a check on made-up data shows that the autoencoder's flags with the batch option left out train exactly as stage 353's trainer, and that batch 64 changes the weights and writes its line in the log.
- **G2.** Each run ends with DONE and holds all its evaluations; its settings equal those of its reference run (E, F, T2: stage 404's D of the same round and seed; H, AE2: stage 353's set-up C of the same round and seed) except batch size, neighbours and the output folder. Training loss at least halves from step 50 to the end.
- **G3.** A round 1 code holds none of the 180 among its training people.
- **G4.** No output that leaves the cluster holds a subject ID.
- **G5.** The reading job gives stage 404's saved numbers for T, S and AE again.

## Limits, named beforehand
- One seed in the tuning; learning rate and temperature are not tuned again at the new batch sizes; the autoencoder with look-alike batches at 64 is not tried.
- Whole brain at 2 mm only: nothing here speaks for 1 mm or the 16 regions.
- The same 272 people have judged many tests: a win needs a check on new people before it goes into the paper.
- With small matches or the fine-detail task in both models the lead is smaller (stages 418, 420); this stage does not test those.
- A job that fails is not sent again without a new yes. At most 3 tuning runs and 6 final runs; at most 40 GPU hours (29 without F).
