# Attempt 34, rule 19 (the coordinator's words, relay of 16:36:37 GMT, 29 Dec 2026, copied word for word)
RULE 19: AN AUTOENCODER THAT DRAWS THE OTHER SCAN, 128 numbers, seed 6. T1's code must draw the person's FLAIR scan, FLAIR's code the T1 scan. Same encoder, decoder, people and turned-up scans; the stronger recipe (learning rate 1e-3, the lower rate from the step where the long run changed; unmoved scans, random people); ended by rule 18, at most 40,000 steps. Read at all good steps; its best step (weaker scan) counts.
- Contrastive's weaker scan at least .15 above it, 3 of 3, intervals above 0: "only contrastive keeps the spot in both scans, also against an autoencoder that must draw the other scan".
- It reads at least .40 from both scans: "a network that must draw the other scan keeps it as well: the pairing does it, not the match".
- Otherwise the numbers, no sentence.
My prediction: .45 from T1 and .45 from FLAIR.
Check first with 300 steps that each code really gets the other scan as its target (for example: the error against the own scan stays high). Beside its error print what as many plain patterns of one scan say about the other scan by a straight line (128 patterns, ridge, fitted on training people).
Start it now beside seed 7 if the card has room, otherwise when seed 7 ends; not after 18:30 GMT, and only if the comparison stays inside 8 hours and the total inside 37.5. After it nothing new is trained for this problem today.
---
Written before the run, 29 Dec 2026, 16:50 GMT. No reading of the spot from such a network existed then.
- The first check failed: after 300 steps each code's drawing had to be 1.5 times closer to the other scan than to its own (the factor was the runner's own choice, not the coordinator's); it was 1.2 times (T1's code: .0421 against .0507) and 1.1 times (FLAIR's: .0455 against .0495).
- Replaced with the coordinator's consent (relay of 16:45:59 GMT): the drawings are still close to an average brain after 300 steps, so the factor says how far training has come. The logged error of the 300-step network on 1,000 people is .04347; by hand from the saved network it is .04347 against the other scan and .0498 against its own.
- Added at the start of the run: the first batch's training loss by hand against the other scan and against its own; the trainer's number must equal the first to rounding (single precision, 2e-5 of it), or the run stops.
- Own against other is repeated at step 2,000, described.
- At most 40,000 steps in all, end by rule 18, start only with 16 GB of memory free and before 18:30 GMT.
