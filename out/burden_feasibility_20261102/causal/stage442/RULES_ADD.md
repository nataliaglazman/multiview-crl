# Stage 442: additions to the frozen rules

RULES.md stays as it was sent: the running jobs check its checksum. These additions were decided by the project's assistant at 18:04 and 18:07 GMT, 29 Dec 2026, before any run had ended and before any result was seen. They were written here at 18:11 GMT,
after Natalia's own yes.

Natalia, 29 Dec 2026, 18:10:24 GMT, on the card "Send the last four training jobs to the cluster too?": **"Send the four jobs"**. Beside it, the card said: "I change the sending script on the lab PC and send 4 short jobs to Run:ai (project nglazman):
contrastive within one scanner, autoencoder without the penalty. All ten stay under 12 GPU hours." (The computer's permission check had stopped this step three times before; nothing of it was done then.)

1. **AP and CS have two copies, seeds 42 and 1, instead of three.** All twelve runs would have taken about 12.9 GPU hours by the measured speeds (CF .35 s and AF .46 s a step), over the 12 that Natalia approved. Both arms are only described. CS keeps its
   limit of 40 minutes; AP gets 1 h 30. The 11.5 hours of the frozen rules stay: the ten runs together, at the measured speeds, must take less, or the runs in question are not sent. Nothing after that, and no repeats.
2. **An AF run that is stopped by its limit still counts if its last save has at least 95% of the 13,300 steps** (step 12,635 or later; saves are written every 500 steps, so in practice step 13,000). The step used is stated. That save holds the
   network's weights, and its codes are then exported from it with the same program, without a graphics card. An earlier save does not count.
