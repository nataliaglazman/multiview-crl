--- RULES (written 29 Dec 2026, 07:36 GMT, before any training) ---
Attempt 30: harder batches on the paper's simulated brains.
Why. Stage 413's networks find the dimmed spot early and lose it while the match gets easy. They trained on batches of 32 RANDOM people; ADNI's networks train on people who look alike. On made-up brains (set 1, one run each, 12,000 steps) look-alike batches make lesions 6 times dearer to miss, the code's directions run out at an agreement of .41 instead of .65, and the code holds more: lesions .23 against .07, faint sizes .64 against .58. In stage 413 the directions run out at .79 to .84, and the spot's own agreement is .79 [.77, .81].
Design. Stage 413's networks with 512 numbers: same trainer, pictures, people, 20,000 steps, seed 6. Only the batches change: 32 look-alikes, picked exactly as for the usual 2 mm ADNI network of stage 418. Two networks: A turned up, B as drawn.
Read at stage 413's saved steps with its reader on the same 1,000 new people: own part of the spot from T1 and from FLAIR, the other factors, the held-out match; at steps 2,000 and 20,000 also the agreement at which the code's directions run out, and the price of the spot.
1. HOLDS = own part of the spot at step 20,000 at least .40 from BOTH scans, in 3 of 3 seeds. An arm stops after seed 6 if it is below .40 from either scan.
2. Harder batches KEEP MORE of it = the weaker scan at step 20,000 at least .10 above stage 413's network with the same seed and pictures (A: .12, B: .00), in 3 of 3 seeds; one seed is described only.
3. Prediction: in both arms the directions run out at an agreement at least .10 lower than in stage 413's network with the same seed and pictures.
4. Other factors: say which fall by more than .05 against that network.
5. Counts as attempt 30 whatever comes out. No ADNI training follows from it without Natalia's yes.
--- END ---

Change of order, written 29 Dec 2026, 07:56 GMT, before either network was started (the coordinator's relay of 07:53 GMT, on my note of 07:52 GMT). The rules above are unchanged.
Arm A (turned up) runs first and alone. Arm B (as drawn) is held: it starts only if A's weaker scan reads the spot's own part at step 20,000 at least .10 above stage 413's turned-up network with seed 6 (.12), that is at .22 or more.
Reason: stage 326 trained ten networks on the as-drawn scans, 128 numbers and 50,000 steps, five with look-alikes and five with random people, and none holds the spot (own part 0 from both scans; the five with look-alikes already read -.01 to .00 at step 20,000). Its look-alikes came from neighbourhoods of 31 people (--code-neighbours 31), exactly as here; arm B differs from them only in having 512 numbers.
