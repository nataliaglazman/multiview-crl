# Stage 489: proposed text for the draft (Natalia decides; the draft is not changed)

## Short version, Section 7, "Why omissions matter"

Now:
> With InfoNCE, the true edges are recovered with an F1 of 0.58, and with LD of 0.68 (difference 0.098 [0.042, 0.154]). The measured values reach 0.93.

Proposed:
> With InfoNCE, the true edges are recovered with an F1 of 0.58, and with LD, before projection and alignment, of 0.68 (difference 0.098 [0.042, 0.154]). The measured values reach 0.93. The projection leaves this almost unchanged (0.67). For the final representation of Table 1, projected and aligned, the F1 is 0.64, and an advantage over InfoNCE is no longer established (0.056 [−0.008, 0.120]). Aligned twice, it falls to 0.58. A graph rests on what is specific to each measure, and the alignment takes a larger share of that (11% of the mean R²) than of the measures as a whole (6%). Analyses that need such detail should therefore use the representation before the alignment.

## Table 1, one more column (optional)

*Use: true edges (F1) ↑*

| Representation | F1 |
|---|---|
| InfoNCE | 0.58 |
| InfoNCE + LD | 0.68 |
| InfoNCE + LD, projected | 0.67 |
| **InfoNCE + LD, projected, aligned** | **0.64** |
| InfoNCE, projected, aligned | 0.54 |
| Untrained, projected, aligned | not run |
| Autoencoder | 0.53 (stage 433; check that it is the same network as in this table) |
| Autoencoder + LD | 0.69 (stage 433; same check) |

## Longer draft, under its Table 6

"No projection" can become: "without projection and alignment; with both, the F1 of InfoNCE + LD is 0.64".

## Do not write

- that the final representation gives better graphs than InfoNCE (not established: 0.056 [−0.008, 0.120]);
- that one alignment lowers the F1 (−0.029 [−0.065, 0.007]) as if it were established; the fall is clear for two (−0.087 [−0.130, −0.044]);
- that agreement is the reason for the loss: the step only turns directions down;
- anything about the hippocampus from stage 488 as a general effect of alignment.
