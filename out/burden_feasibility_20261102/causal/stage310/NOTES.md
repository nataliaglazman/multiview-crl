# Stage 310: does what only one ADNI model holds come back at the next visit, and whose code is steadier?

Rules written 22 December 2026 at 11:44 GMT, before any code or result of this stage. Desktop session b0feb7a8, a fork of session
43e31927. Asked "Want me to write the rules for these two checks, the loss-only comparison and the follow-up-visit test? This only writes
the rules and runs nothing.", the user: "yes for both". Nothing is built, copied or submitted until the user says so.

## Question

1. **Is the extra about the person?** On ADNI each model holds something the other lacks, and no label names it (stage 287). If it is about
   the person, it comes back when the same person is scanned again. If it is about the scan session, it does not.
2. **Whose code is steadier?** The theory says a contrastive code drops what only one scan has. Much visit-to-visit noise is like that. So
   the contrastive code should change less between two visits than the autoencoder's. That would be a benefit that needs no label.

**Words used here.** *R_stop, ae512, E512, P512, run, new people, leading patterns, same cut:* as in stage 309.
- *Extra:* what is left of a code's 20 leading patterns after taking out what the other model's two codes predict (the same cut).
- *Share that comes back:* predict one run's extra from another run's extra. How far the prediction from one visit matches the extra at the
  other visit, divided by how far it matches at its own visit. 1 = all of the repeatable extra comes back. 0 = none of it.
- *Steadiness:* the correlation between a person's two visits, averaged over the 20 leading patterns, both scan types and three runs.

## Data (prepared on 11 December, never used)

- `/data/natalia/longitudinal` on the lab PC. Both visits went through one repeatable path, each scan on its own.
- **165 new people** have a usable second visit. Each gives one pair, the visit nearest in time: 92 about a year apart, 67 with the same
  diagnosis 2 to 7 years apart, 6 whose diagnosis got worse. Median 1.3 years apart. About a third of the second visits came before the
  scan the models know, so every number is read in both time orders.
- They come from 51 sites, and 150 of them share a site with another of the 165. Up to 160 have brain measures from the first visit.
- The other 266 new people have no second visit. They set the run-to-run maps. The trained-on people set everything else.
  **Nothing is fitted on the 165 people or on any second visit.**

## Already known

- The extra repeats across runs on the same scan at .204 (contrastive) and .341 (autoencoder) with stage 291's cut. With the same cut: not known.
- Scanner and protocol explain at most .012 of any direction that stage 287 mapped in the contrastive extra.
- No code of a second visit exists. No steadiness of any model has been computed.
- **165 people are enough** (made-up data, `prior/`). The share is read without bias, 95% interval about ±.03. A true share of .60 always
  reads "comes back", .40 never does, .50 does half the time. A steadiness difference of .05 is found every time, .03 half the time, and
  no difference is never called one.

## Rules

**Rule 1, the extra (each model's own).** Read three times, with the same words:
(a) as it is, (b) after taking out scanner, protocol and site, (c) after also taking out all 253 brain measures, lesion load, age and sex.

| Share that comes back | Reading |
|---|---|
| .50 or more, interval above .25 | **comes back** |
| below .25, interval below .50 | **does not come back** |
| anything else | partly |

- Rule 1 is not read if the extra does not repeat across runs on the same scan (below .05). Stage 309 settles that first.
- If one person's first visit "predicts" the second visit of *another* person from the same site at .10 or more, the reading becomes "may be the scanner".

**Rule 2, steadiness (R_stop minus ae512).** "The contrastive code is steadier": .03 or more, interval above 0. "The autoencoder's code is
steadier": −.03 or less, interval below 0. Anything else: "no clear difference". It is **because of the loss** only if E512 minus P512 also
goes that way by .03 or more, with its interval clear of 0. Otherwise the training recipe may explain it: R_stop saw moved scans, ae512 did not.

## Checks before anything is read

1. The saved models give back the saved codes from the old scans (within .001).
2. The first visit, prepared again, gives nearly the same code as the old scan: correlation .90 or more for every model. If not, stop. The
   two ways of preparing scans would differ too much.
3. The same people appear in both visits, and none of them was trained on.
4. No subject ID and no per-person number leaves the cluster.

## Described, no verdict

- A ladder for each model: the same scan prepared again, about one year apart, two or more years apart, the other scan type, another person.
- Can the code find a person's other visit among all 165?
- Test people alone, because validation people chose when R_stop stopped.

## What each result would mean for the paper

| Result | Reading |
|---|---|
| Rule 1: comes back in (a), (b) and (c) | Each model reliably holds something lasting about a person that the other lacks and that none of our measures name. It supports "some factors get lost" on real scans. |
| Comes back in (a) but not in (b) | It may be the scanner. No claim. |
| Comes back in (a) and (b) but not in (c) | It is known anatomy. Name it, and drop "unlabelled". |
| Does not come back | It belongs to the scan session. Drop the point. |
| Rule 2: contrastive steadier, because of the loss | A benefit on real scans that the theory predicts and that needs no label. |
| Rule 2: contrastive steadier, not because of the loss | The recipe helps. No credit to the loss. |
| Rule 2: anything else | No claim. |

Coming back shows that the extra is not noise. It does not show new biology: head shape and other harmless traits also come back.

## Expected (before any result)

- Rule 1: comes back in (a), about 75% for either model, with a share of .6 to .9. Also in (b), about 70%. Also in (c), about 55%.
- Rule 2: contrastive steadier, about 50%. Because of the loss, about 30%.

## Runs as (each step needs the user's yes)

1. On the lab PC, CPU only, under an hour: prepare 660 scans (165 people, two visits, T1 and FLAIR) at 2 mm with `adni_bank.py`'s own steps,
   and E512's and P512's second input channel with `residual_bank.py --frozen-from`. About 2.3 GB on `/data`.
2. Copy those 2.3 GB to the project's folder on the cluster.
3. One GPU job, minutes: the 12 saved models read the scans. All 12 exist (checked). Nothing is trained.
4. One CPU job, minutes: the scores. Only group results come back.

Stage 309 goes first. It needs no new data, and it says whether there is a repeatable extra to follow.
