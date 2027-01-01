# Stage 418: can the faint factors be recovered without labels?

Started 28 December 2026. Natalia: "there has to be a way to recover the faint factors", "i want you to work until you find a fix for this problem". The yes, word for word, and the running
list of attempts with graphics-card hours: `ATTEMPTS.md`. When each set of rules was written and frozen: `frozen_at.txt`. Nothing is committed.

Two tests are used. **Drawn spots:** 32 faint spots added to real ADNI scans, so the true amount in each person is known (R² from T1 and from FLAIR; "holds" = at least .40 in both).
**Real measures:** the 253 FreeSurfer measures in the 272 people no network was trained on (R² with both scans side by side, and the share of confounding bias that is left).

## Without training a network

| attempt | rules | what | drawn spots | real measures |
|---|---|---|---|---|
| A, C | `RULES.md`, `RULES_B.md` | every spot of the scan at equal spread, then the 512 loudest patterns, or numbers that predict the other scan | held in part; the fresh draw did not confirm it | .015 less bias than plain patterns, .014 more than contrastive |
| D1, D2 | `RULES_E.md` | the same on three levels of detail | hold, confirmed on a fresh draw (.47 / .84; .52 / .83) | not a fix: beside the contrastive code no gain that counts |
| E1 | `RULES_G.md` | one straight-line layer with the contrastive loss, on three levels | holds, confirmed (.41 / .79); 10 mm spots held, 5 mm not found | nothing beside contrastive |
| scattered draw | `RULES_SCATTER.md` | spots at a random place in every person, as real lesions are | **the draw cannot tell**: with labels only .21 from FLAIR and nothing from T1 (.50 needed) | |

**What this says so far.** Turning the faint levels up makes spots readable only when they lie at the same place in everybody. When they move, three levels read .01. Counting fine detail
nearby ("local detail") is then the only kind of number that reads part of them: .16 from FLAIR, where labels reach .21.
