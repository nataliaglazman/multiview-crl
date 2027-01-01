# Stage 498, notes: the merged graph for the public model's heads and the exact formula

**Status: READ, 31 Dec 2026, 19:11 GMT. With lesions from FLAIR and the other six measures from FreeSurfer (T1) the picture is the same as with FreeSurfer's lesion measure. At 2 mm the formula without a network draws as good a graph as the new network, and both beat the usual contrastive network. On the public model the recipe's head shows no clear difference from the plain one. All gates pass, the second program agrees.**

**Asked:** Natalia, 31 Dec 2026, about 18:30 GMT: "Sure also run that merged graph with lesions from flair and freesurfer from t1"; about 19:00 GMT "Yes" to running it inside `burden-s355-recount2`. Ran there 19:02:39 to 19:10:46, processors only, nothing trained, nothing with rows of people copied. For our own networks at 2 mm the same graph is stage 497.
**Rules:** `RULES.md`, frozen 18:37:40, before any number of stage 496 was seen.

## Results (`back/answer.txt`; 256 people nobody trained on, 400 made-up studies with known links; measured values .918)

| graph score (F1), both scans | merged graph | with FreeSurfer's lesion measure | all eight measures |
|---|---|---|---|
| **2 mm:** new network, its code | **.671** | .668 | .596 |
| exact formula at the same agreement | **.671** | .673 | .597 |
| new network, its answers | .637 | .636 | .580 |
| exact formula, as the network was asked | .640 | .634 | .585 |
| usual contrastive network | **.574** | .572 | .511 |
| **public model, 1 mm:** its own features, no head | **.686** | .670 | .603 |
| plain contrastive head | **.634** | .622 | .563 |
| head with the recipe, its code | .642 | .631 | .577 |
| head with the recipe, its answers | .630 | .622 | .560 |
| **1 mm:** our usual network | .611 | .604 | .532 |
| formula | .641 | .633 | .568 |

1. **(main) Public model, recipe against plain head: NO CLEAR DIFFERENCE,** code +.008 [-.025, +.040], answers -.004 [-.040, +.032].
2. **2 mm, network against formula: FORMULA DOES AS WELL,** code +.001 [-.031, +.032], answers -.002 [-.031, +.026].

No words:
- Formula minus the usual network at 2 mm: +.097 [+.038, +.155] at the code's agreement, +.066 [+.009, +.123] as the network was asked. New network minus usual: +.097 [+.044, +.150], as in stage 497.
- The plain head's graph is below that of the public model's own features: -.052 [-.098, -.006]. The recipe's head doesn't bring that back. What goes are links of the frontal area (.73 to .61) and entorhinal thickness (.33 to .23); with the recipe's code .62 and .21.
- The public model's codes read the lesion volume from FLAIR best (R2 about .71; our networks .56 to .65).

**Reading it together with stage 496:** the recipe brings back what the two scans clearly share (reading of the 253 measures), but on the public model not the graph. That fits the trade-off of stages 494 and 495: graphs need what each region has of its own, on which T1 and FLAIR agree less. It isn't proof.

## Checks

- The same people and values as in stage 497 (920, 664, 256; correlation .857). n, s and c give stage 497's scores within .0017, though their codes were made on the cluster here and on the lab PC there. Codes given to other people: .007.
- Second program: lesion volumes 4.5e-12, F1 of 17 versions exactly the same, the same words.
- Rehearsal on made-up people (22 seconds) and 4 tests pass (`test498.py`).

## Limits

One measure from FLAIR (its method also uses the T1 scan); 256 people; small heads on frozen features.
