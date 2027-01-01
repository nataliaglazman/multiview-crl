# Stage 418, attempt G1: many small matches, with changed scans, with or without moves. The first attempt that uses graphics cards. Written before any of it was run.

Asked for by the project's coordinator (relays of 28 Dec 2026, 21:38 to 22:23 GMT; the last one names the five networks, their order and the two ruled questions), within Natalia's 30 GPU hours for the faint factors (typed in this session, 28 Dec, about 20:42 GMT). Known when this was written: stage 415's three networks read the 253 measures at .311 (both scans; seed 42: .311) and leave .469 of the bias (usual adjustment); attempts A, C, D1, D2 and E on the drawn spots, all sizes; attempt B2 (three levels turned up .416, equal spread turned up .374, three levels .160 in the untrained code); the real-measure check of the patterns (equal spread lowers the bias by .015, below its line). Stage 201 (older network, usual match only): mixing people cut learning by heart and read anatomy no better. On the coordinator's made-up pictures (one seed) deep networks kept faint spots only with the three-level input and without moves. Not known: D1, D2 and E1 on the real measures.

1. **Networks.** Stage 415's trainer (local415.py 97ef4359c192 byte for byte; warm.py f08825ef319e with one condition taken out, so that --imix is allowed with this network), its network, loss, 256 small matches at weight 4, 20,000 steps, people, learning rate and 512 numbers a scan. Seed 42, sent in this order:

| arm | scans | moves in training | people mixed |
|---|---|---|---|
| c | three levels, turned up | none | no |
| b | as they are | none | no |
| a | three levels, turned up | T1 and FLAIR apart: shifts up to 1.5 voxels (3 mm) along each axis, turns up to 3 degrees about each | no |
| d | three levels, not turned up | none | no |
| e | three levels, turned up | none | yes |

Stage 415's own seed 42 (as they are, moved apart, not mixed) completes a 2 x 2 with a, b and c. Arm s (c with the same move for both scans) is kept for later, only if no moves wins, after the coordinator's word.

**On hold since the coordinator's relay of 22:31 GMT, before anything was sent: c, b, d and e.** On its made-up pictures with structures whose sizes vary, networks without moves read the sizes far worse (.19 for .59). Only arm a goes now. Alone it answers one question, by rule 4's last part: does it read .015 or more above stage 415's seed 42, with the interval above 0? INPUT and MOVES are answered only if b and c are trained too. What comes instead of them gets rules of its own before it is sent.

2. **Changed scans.** Three levels of detail, turned up together: attempt B2's winner, as its rules say. Drawn from the same 2 mm scans as stage 415's, bank_n4_96, clean, no drawn spots. These are NOT the aligned scans (T1 and FLAIR lie apart by a median of 1.4 mm). Means, spreads and patterns from the 1,121 training people only; turning up loses a new person's own detail outside the training people's patterns; drawn spots don't feel that, real structures may, so arm d keeps the three levels as they are. Made once, kept as 16-bit numbers; changed first, moved afterwards. With three channels the first layer takes three and its weights are drawn new (generator 41800 + seed), the same for T1 and FLAIR; every other start weight is stage 415's.

3. **People mixed** (arm e; i-Mix, the trainer's --imix, and mixed418.py for the small matches). Each step one scan type, T1 on odd steps and FLAIR on even, is a blend, L of person i and 1 - L of another person of the batch, one L a step, even over 0 to 1; the other scan type stays. All matches, the usual one and the 256 small ones, go between the blend and the other scan, both ways, the right answer being person i with weight L and the other person with 1 - L. At L = 1 the trainer gives the same weights as without mixing (test418.py: gap 0 after 20 steps).

4. **Two ruled questions.** R2 of the 253 measures, both scans side by side, last step, the 272 people no network saw, the four families counting alike (stage 415's reader).
   - **INPUT:** the mean of a and c minus the mean of stage 415's seed 42 and b.
   - **MOVES:** the mean of b and c minus the mean of stage 415's seed 42 and a. Above 0: no moves is better.
   **HELPS if .015 or more and the interval over people (1,000 resamples) lies above 0.** DOES NOT HELP if below .015. CAN'T TELL if .015 or more but the interval holds 0. One seed a cell: copies of one network differ by about .003 to .008 (standard deviation), which the interval doesn't hold; it makes the difference of two means uncertain by about as much.
   Then the best of the five networks, if it reads .015 or more above stage 415's seed 42 with the interval above 0, gets seeds 1 and 2: **main check, three seeds against stage 415's three, pairs by seed, same words,** 1,000 resamples of people and seeds. Seed 42 chose it, so seeds 1 and 2 alone are given beside it. If it wins there, it still has to hold in people that none of these tests has seen before it is called a gain. If no network gets there, it stops, and the coordinator is told.

5. **Second questions,** for INPUT and MOVES, same words: (a) each measure's own variation, families alike (RULES_D2.md's), line .015; (b) the bias left, usual adjustment, .02 less, interval above 0. **Described:** whether INPUT and MOVES work together (c minus a minus b plus stage 415's); d against c; e against c; T1 and FLAIR alone; the faint third; the own sizes of ten structures; the gentler adjustment; learning by heart, that is the share of right small matches in training people and in new people; and at steps 2,000, 4,000, 8,000 and 20,000, for these networks and for stage 415's, whole measures and own variation; the changed scans' own patterns and the untrained network on them.

6. **Stopping.** A run ends if a loss is not finite, or if at step 2,000 the right partner among 32 validation people is found less than half the time; then the coordinator is told. A run that breaks off for another reason goes on from its last save.

7. **Gates.** Each run's settings are stage 415's but for its name and the moves and mixing its name states; 11 evaluations; all finite; the people of the changed scans are the bank's, in its order. Stage 415's own repeat of 500 old steps is left out: with other scans the losses must differ. In the reading, stage 415's codes must give its numbers again within .0001.

8. **Cost.** Each card is stopped for good at 80 minutes over all its starts, 110 with mixing. Five networks: about 4.4, at most 7.2 GPU hours. Seeds 1 and 2: about 1.6 to 2.4 more. The jobs wait until no graphics-card job of the project's other threads is waiting.

9. **What cannot be concluded.** Better reading can come from the input alone, without training; the patterns' own reading and an untrained network on the same scans are set beside it. Without moves two things go at once: the mismatch between the scans and the blur of moving. No weight, width, length or temperature is tuned. These are the study's test people, read before by stage 415 and others; a gain here is to be confirmed on other people.
