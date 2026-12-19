# Stage 246: does training on 2.5× as many people help? (result, 18 Dec)

Stage 220's 20-unit TailCode recipe (2 mm, InfoNCE, code batches), three seeds, trained on ADNI's 1,121 training people
plus 1,565 AMIGO people (SABRE, EPAD, PREVENT-AD, POPPY, extra ADNI): 2,686 in all. Compared with CV, the same recipe
on ADNI's 1,121 alone. Scored on ADNI's 431 new subjects (agreement) and 272 held-out subjects (FreeSurfer anatomy).
Rules: `NOTES.md`. Full scorer output: `rules.txt` (final), `early/rules.txt` (step 20,000), `interim40k/`.

## Verdicts (read at step 20,000; the end-of-training export matched, largest difference 1.5e-5)

| Rule | Verdict | B − CV [95% interval] | B | CV |
|---|---|---|---|---|
| A: seeds agree more on new subjects | **more** | +0.079 [+0.071, +0.090] (margin .069) | 0.740 | 0.661 |
| R: share each seed holds alone | described | +0.030 [+0.015, +0.041] | 0.791 | 0.760 |
| M: anatomy, whole table | **level** | −0.003 [−0.012, +0.006] | 0.179 | 0.183 |
| M: anatomy, own parts | **less** | −0.023 [−0.039, −0.008] | 0.071 | 0.093 |
| J: joining B's 3 seeds adds | **adds** (both) | whole +0.027, own +0.020 | | |

## Over training (described)

| | step 20,000 | step 40,000 | step 50,000 | CV (20,000) |
|---|---|---|---|---|
| passes per person (about) | 229 | 458 | 572 | 571 |
| agreement a_new | 0.740 | 0.744 | 0.739 | 0.661 |
| shared content s | 0.668 | 0.678 | 0.672 | 0.561 |
| anatomy, whole table | 0.179 | 0.187 | 0.189 | 0.183 |
| anatomy, own parts | 0.071 | 0.081 | 0.078 | 0.093 |
| own parts vs CV | −0.023 [−0.039, −0.008] | −0.012 [−0.027, +0.001] | −0.016 [−0.029, −0.000] | |

## Memorisation (stage 188's measure, step 20,000; own part's T1↔FLAIR agreement)

| | training people | new people | drop | memorised share |
|---|---|---|---|---|
| B | .37–.39 | .18–.24 | .15–.18 | .39–.50 |
| CV | .58–.62 | .15–.20 | .42–.44 | .68–.75 |

Not measured at steps 40,000 or 50,000.

## Other described readings

- Cohort readability from the codes (5 sources, chance .20): B .55, CV .53. Training on the other studies did not
  make the code more study-specific.
- Joined B seeds read the whole anatomy table at 0.206; the raw image reads 0.197.

## In one line

More people make the seeds agree much more and memorise much less, but they do not read more FreeSurfer anatomy; the
own parts read less, and matching CV's passes per person closes only about a third to a half of that gap.
