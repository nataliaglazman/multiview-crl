# Proposed text, stage 503 (nothing in the draft was changed)

**Short draft, Section 5.2, end of the second paragraph.** Now: "Asking about the other view avoids the price in principle, because only shared variation can answer. On vectors this works. On ADNI, it generalises less well from 1,121 training participants (mean R² of 0.29, one run)."

Instead: "Asking about the other view avoids the price in principle, because only shared variation can answer. On vectors this works. On ADNI it does not (one run): the mean R² is 0.29, but the two representations of a participant hardly agree (0.19), and at the agreement of InfoNCE the gain is gone (0.27). In new participants, a representation predicts less than a fifth of the variance of the other scan's local detail, but at least half of its own scan's. Training on blends of two participants, meant to prevent memorisation, does not help (0.29, agreement 0.20; one run). A question has to be answerable from the view that is asked."

**Long appendix, "What else we tried", one row:**

| The other scan's detail, asked about two people's scans blended | Whole brain, 2 mm, one run | .293, .286 | −.006 [−.013, .000] | no gain |

**Checked against:** `back/answer.txt`. Attempt 24: reading .2928, agreement .1875, at agreement .599 .2662, told in new people .17 and .12. This network: .2864, .2047, .2601, .21 and .19. LD's printed error in new people: .4726 and .4969.
