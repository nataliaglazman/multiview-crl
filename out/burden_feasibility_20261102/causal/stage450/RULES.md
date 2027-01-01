# Stage 450: a throwaway matching network behind the 512 numbers (2 mm, whole brain, tuned contrastive)

Natalia, 29 Dec 2026, 19:11 GMT: "Test a separate contrastive projection head. Let the encoder produce its 512-dimensional representation, then pass it through a small additional network used exclusively for matching individuals. Evaluate the
representation before that additional network. The hypothesis is that some identity-specific fitting can happen in the disposable head, leaving the representation more useful." At 19:33 GMT: "yes" to getting it ready. That covers rules, code and
rehearsal. **Nothing is sent to the cluster before Natalia's yes on a card.** The card asks for: three training runs, one short job on changed scans, one job without a graphics card; at most 5.1 GPU hours. Not covered then: more seeds or
set-ups, a second try of a failed job, commits, pushes.

<!-- RULES START -->
## Rules (29 Dec 2026, written before this stage's code, runs or scores)

### The model, H

Stage 404's set-up D exactly (T: 512 numbers, batch 64 with 63 look-alike neighbours, temperature .1, learning rate 1e-4, 20,000 steps, shifts up to 1.5 voxels, turns up to 3 degrees), seeds 42, 1 and 2, all 1,121 training people. One change:

- between the 512 numbers and the matching loss sits one small network shared by T1 and FLAIR: each scan type's 512 numbers put on a common scale (running mean and spread over training batches), a layer of 512 units (GELU), a layer down to
  **128** numbers. Ordinary random start, no shortcut past it. The matching loss acts on the 128 only. The network is thrown away; everything below reads the 512 before it.
- This is the usual form of such a head (SimCLR's). The trainer's older `--projector` starts as "do nothing" and keeps all 512 numbers, so it could hardly throw anything away; it is not used.
- Look-alike batches are still picked by the 512 numbers. The head's settings are one guess and are not tuned.

Compared with saved codes: **T** (stage 404), **AE** (stage 353's tuned autoencoder, step 40,000), **S** (stage 333) as a check. Nothing else is trained. **The autoencoder gets no extra network because it has one already:** its decoder is a
network used only for its own task and thrown away, and its codes are read before it.

### Questions and words

All on the 272 new people unless said, middle of three copies, 95% interval from people and copies drawn again (stage 344's `drawn`).

1. **Does it read better?** H - T, R2 over the 253 measures, families alike, both scans (stage 384's reader). "THE HEAD HELPS": at least .02 with the interval above 0. "NO GAIN WORTH HAVING": the whole interval under .02. Else "CAN'T TELL".
2. **Does it memorise less?** Stage 440's own-part drop, median of three copies, H against T (.403). "MUCH LESS": at most half of T's. "LESS": lower by at least .08. Else "NOT CLEARLY LESS".
3. **Does style creep in?** Two checks, H against T; "STYLE CREEPS IN" if either is met, "NO SIGN OF MORE STYLE" if neither is met and both intervals exclude the line, else "CAN'T TELL".
   - a. **Agreement.** How well one scan's 512 numbers are predicted from the other scan's, by a straight-line reader taught and scored on the 431 people no network trained on (five folds; mean R2 over the 512 numbers, each scaled alike, both
     directions averaged). Met if H's is lower by at least .05 with the interval above 0. This is the property the theory needs. New people only, because networks that know people by heart mislead such a check.
   - b. **A changed scan.** Each scan's brightness is changed by its own random curve (stage 420's program and random numbers). How well the change is read from the code, R2. Met if H's is higher by at least .05 with the interval above 0.

Given with intervals, no word: H - AE and T - AE in reading; one scan; bias left by both adjustments, H against T and AE; own parts of all 253 and of the faintest third (64 measures); how far the changed scans move the codes, also for the small
moves of the head; each family; matching of new people and directions in use.

### What would change the paper

- **HELPS, no sign of more style, and no more bias left than T by either adjustment** (neither difference in the wrong direction with its interval off 0): worth a confirmation on stage 438's two splits. Only if that holds too would H replace T.
- **HELPS, but STYLE CREEPS IN or CAN'T TELL about style:** H is not used as our code, because the theory speaks about what the two scans agree on, and only the head's output is made to agree. At most a sentence in the appendix.
- **Anything else:** nothing changes, and the idea is dropped. Memorising less without reading better changes nothing by itself.

### Gates: if one fails, nothing after it is run or read

- G1. With the new option left out, the trainer copy trains exactly as stage 404's (last bit, made-up scans); with it, the encoder starts from the same weights as T's.
- G2. Each run ends with DONE, holds 11 evaluations, differs from T's run of its seed only by the head, starts as T does (new people matched before training within .01), and its trained loss at least halves from step 50 to the end.
- G3. The people of every code are stage 384's; nobody is both taught and scored.
- G4. Codes made again from unchanged scans equal the saved ones within .001 of a number's spread.
- G5. The saved numbers come out again: T - AE reading .0484 and T - S .0186 (within .0005), T's drops .375, .434, .403 (within .002), T's faintest third .091 (within .002).
- G6. No output that leaves the cluster holds a subject ID.

### Limits, named beforehand

- T's settings were tuned without a head; a head might want others. One head only.
- The same 272 people have judged many stages, T's among them.
- A lower drop could also come from codes that agree less, not from less memorising; so question 2 is read beside 3a and the plain drop.
- Check 3b tests one made-up kind of style (brightness), not scanners.
- An extra head didn't help on simulated brains (stages 71 and 83; the older form) or on made-up numbers.

### Expectation (before any code or run; low confidence)

Question 1: HELPS 12%, NO GAIN 45%, CAN'T TELL 43%. Question 2: LESS or MUCH LESS 40%. Question 3: STYLE CREEPS IN 55%.
<!-- RULES END -->
