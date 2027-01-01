# Attempt 34, rule 18 (the coordinator's words, relay of 15:50:10 GMT, 29 Dec 2026, copied word for word)
RULE 18 (changes rule 13 only in how the run is finished; the spot plays no part in it).
- Both runs go on from their last good saved step (512 numbers: 22,000; 128 numbers: 16,000), same data, loss and batches, learning rate 3e-4, with the optimiser's saved state if there is one, otherwise a fresh one with a short warm-up.
- They end when the rebuilding error on held-out people has fallen by less than 2% over the last 10,000 steps and is not above its best so far by more than 2%. At most 60,000 steps in all.
- If the error jumps again (more than 5% above its best): back to the last good step with half the learning rate, twice at most. Every jump is reported.
- What counts for the autoencoder: its best reading of the spot over ALL good saved steps, before and after the jump. Broken steps are left out and named.
- Rule 11 stays: error beside as many plain patterns (.0061 and .0092), "not trained out" if above.
- If the total would pass 37.5 GPU hours, the 128-number run and copy 8 with 128 numbers go first, because the claim hangs on 128 numbers; the 512 run is cut.
---
Settled before starting (no reading of the spot from these two runs had been seen by me either):
- No optimiser state was saved: a fresh AdamW, learning rate rising evenly over the first 500 steps.
- The saved network, summary layer and rebuilding part are put back; the error at step 0 of the new run must be the saved one within 1%, or it stops.
- Errors are looked at every 2,000 steps. "Fallen over the last 10,000 steps" counts the good steps before the jump too. A step more than 5% above the best so far is a jump; it and later steps of that piece are broken and left out.
- The new pieces draw the same order of batches as the first steps of the run did (same seed); batches are random people.
