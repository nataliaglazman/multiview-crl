# Stage 471: how much of the scan's own look do the codes keep, and can it be taken out of the small-match codes?

READ 30 Dec 2026 (`RULES.md`, `RULES_OUT.md`, both frozen before their results; `frozen_at.txt`). Lab PC, saved 2 mm networks, no training, no cluster job. All gates pass; stage 420's eight numbers come back to four decimals.

## First part (`results/answer.txt`)
- **Question 1, does the whole-brain match make the code drop the look? ABOUT THE SAME.** Brightness change read: with it .731, small matches alone .735, -.004 [-.018, .007]. Position .010 against .017, about the same.
- **Question 2, contrastive against the autoencoder with the same small matches: KEEPS MORE.** .731 against .655, +.076 [.054, .099], three of three. Position about the same.
- Usual contrastive .605, autoencoder .364, untrained .195.
- Real scans, false shift F: with the big match less than without, movement .320 against .340, scanner .290 against .319. Usual contrastive .216 and .225.

## Second part (`results/out.txt`)
- Both `big` and `small`: **LOOK IS OUT: YES; NOTHING LOST: YES.** Brightness .731 to .013 and .735 to .033; the 253 measures .321 to .316 (-.005 [-.007, -.002]) and .320 to .316 (-.005 [-.008, -.002]). The loss is small but not zero.
- **It does not help on real scans:** F for scanners +.004 [-.000, .008], for movement -.002 [-.005, .001] (`big`). It takes out the change it is taught, not a scanner's look.
- Described: FLAIR's code found from T1's by a ridge map among 272 people: usual 100%, big + small 100%, small alone 96%, autoencoder with small 97%, untrained 59%; R2 of the map .68, .54, .46, .46, .13. So the big match does make the two scans' codes agree more.

## Changes on the way
- First codes failed gate 2 for the autoencoders (.012; the card's short rounding). Made again without it before any reading was seen; then within 4e-05.
- `answer` first stopped because the 12 own parts are not on this PC; the weights were cut to the 253 measures.
- Second part: 783 training people here, not 1,121. Bias left and own parts not tested.

ADNI codes were deleted after reading.

## Third part: is brightness the right stand-in for scan information? (`RULES_PROXY.md`, `results/proxy.txt`; recounted with other code, `recount471.py`, `results/proxy_recount.txt`)
Asked by Natalia, 30 Dec, 14:28 GMT. Description only. **No: it shows whether one change can be FOUND in the code, not how much of the code is about the scan. With better stand-ins, the whole-brain match does take scan information out, but only a part of it.** The first headline posted ("does not make the code forget how the scan was taken") was too broad and has been corrected.

Brightness is a small part of what a scan adds: it moves `big`'s code by .018 of the SQUARED distance between two people, another scanner by .275 (same yardstick; in plain distance .13 and .52). The made-up change is 0.2 to 1.2 times as large as real differences between people. Even its trace is 29% smaller with the match (.0179 against .0253).

| | plain | one | small | big | auto | untrained |
|---|---|---|---|---|---|---|
| shown by one scan only, share of the code (64 directions, inside the 272) | .571 | .430 | .568 | .493 | .561 | .269 |
| same volunteer, other scanner: squared distance in the code (20 people, T1 and FLAIR) | .282 | .152 | .335 | .275 | .332 | .453 |
| same volunteer, moving: squared distance (147, T1) | .272 | .230 | .559 | .436 | .526 | .428 |
| scanner maker told, T1 / FLAIR code (chance .33) | .81 / .83 | .87 / .89 | .92 / .98 | .95 / .98 | .87 / .95 | .58 / .57 |
| real brightness shape beyond the measures and the other scan (R2) | .283 | .316 | .490 | .476 | .454 | .109 |

- **With against without the match (`big` - `small`):** share -.076 [-.084, -.068]; scanners -.060 [-.071, -.050]; movement -.123 [-.144, -.103]; three of three each, and in every way of counting (four planned, one in the recount; whole distances too).
- **Usual contrastive against the ordinary autoencoder (`one` - `plain`):** -.142 [-.154, -.128]; -.130 [-.158, -.104]; -.042 [-.058, -.027]; also every time.
- **Against the autoencoder with the same small matches (`big` - `auto`):** share -.068 [-.076, -.060], every time. Do NOT quote the rescans for this pair: scanners .275 against .332 with each number scaled alike, but .268 against .275 on whole distances, and movement .429 against .407.
- **Expected and wrong:** the scanner maker is told as well or better with the match (T1 +.034 [.005, .071], FLAIR -.001) and better from `one` than from `plain` (+.062, +.056). All 982 people have both scans from one scanner model, so the match has no reason to drop it (my reading, not tested).
- Real brightness shape: like the made-up change, about as easy to find with the match (-.014 [-.024, -.004]).
- Simple version for the paper: how well one scan's code predicts the other's (own pair, 64 directions): one .55, plain .30, big .44, small .34, auto .32, untrained .13.
- **Limits:** 20 volunteers for the scanners; movement is T1 only; the levels of the first row depend on how many directions are counted (`one` .25 to .43), the order does not. What one scan shows alone can be real disease (white matter damage on FLAIR), so a smaller share is not only good. The untrained row's share is low because its code can hardly be predicted at all.

ADNI codes and scanner names were deleted after reading, so `proxy471.py answer` can no longer make the size check.

**Corrected 30 Dec, about 14:48 GMT, while writing the definitions for the paper (`stage471-definitions.md`):**
- The rescans are squared distances. The first posted table called them distances. Fixed there, and Natalia told.
- **The first row (shown by one scan only) is not clean.** Stage 420 (`AFTER.md`) had already found that this kind of check also rises when a network learns its training people by heart. I missed that when I made it the main test. `one` against `plain` held on training people in stage 420 too (.01 against .29); `big` against `small` is not checked there. So the rescans carry the claim (change smaller with the match in 20 of 20 and 147 of 147 volunteers), the first row supports it.
- `one` and `plain` are the untuned networks. In stage 439 `one` and the TUNED autoencoder are level in the shift of the brain readings (movement .216 and .215, scanners .225 and .222, in measure units). Do not write that contrastive codes depend less on the scan than autoencoders in general.
