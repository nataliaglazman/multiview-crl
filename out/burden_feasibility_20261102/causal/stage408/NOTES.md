# Stage 408: bias left with the region networks' 8 mm averages

Rules, details and what must be said with the result: `rules_frozen.md` (frozen 2026-12-28 17:49:09 GMT, hashes in `frozen_at.txt`). Natalia's yes: `yes.txt`.

- `bias408.py` + `job_bias408.sh` (one CPU job), `recount408.py` (second program), `go408.sh` (watcher), `trial408.sh` (rehearsal on made-up people).
- Tests before the freeze: whole job on made-up people; second program agrees and refuses a number moved by 1e-6; a bias .0006 off over all people, a changed stage 406 piece, changed products, swapped people and changed rules stop it; a bias .0006 off in one resample only doesn't. Two earlier rehearsals hung in forked workers, which only the rehearsal used; now it uses the job's own.

## Result (28 Dec 2026, 18:14 GMT; one CPU job, 24 minutes): question 1 LESS BIAS, only just; question 2 LESS BIAS, regions and whole brain

`back/bias.txt`, `back/bias.json`, `back/bias_draws.npz`; counted again (`back/recount.txt`, 4e-16). B1 and B2 exact.

| bias left (.633 with nothing adjusted) | gentler (decides) | usual |
|---|---|---|
| SimCLR uncut | .327 | .409 |
| regions, contrastive, 8 mm | **.355** | .435 |
| whole brain, contrastive, 8 mm | .373 | .453 |
| regions, contrastive, codes | .377 | .458 |
| regions, autoencoder, 8 mm (one copy) | .387 | .465 |
| regions, autoencoder, codes (one copy) | .390 | .459 |
| regions, untrained, 8 mm | .422 | .478 |
| whole brain, untrained starts, 8 mm | .429 | .484 |

- **Question 1:** .023 [.015, .031] less than in the codes, line .02, 3 of 3 copies; usual .023 [.017, .030]. Thickness carries half (.046); without thickness .015 [.007, .024], under the line; hippocampus volume and ventricles gain nothing (gentler).
- **Question 2:** regions .067 [.059, .076] less than untrained; whole brain .057 [.048, .066] less than own starts, 6 of 6. Every group above 0.
- Described: regions .018 [.012, .024] less than whole brain at 8 mm. SimCLR .028 [.016, .038] less than the regions at 8 mm, mostly thickness (.085); without it .009 [-.006, .019]; on ventricles the regions leave .027 less. Autoencoder regions gain nothing clear at 8 mm (.003).
- Limits: as listed in `rules_frozen.md`. The question 1 pass is close to its line and has three copies.

## After the result: numbers for the paper (exploratory, saved results only)

`paper/count_local.py`: stage 395's count gives region codes 52 and SimCLR uncut 97 again; whole-brain codes at their own stopping steps 19 (seeds 42, 1, 2); the paper's 21 is step 20,000. No counts for the 8 mm layers: their per-measure bias is only on the cluster.

**Wording to avoid (also in stages 400 and 406):** "710 to 272 people". The reader works in five folds over all 982; each of the 272 is predicted from about 786 others, some of them also new people.

**Counts at 8 mm** (exploratory; `paper/count_8mm.py`, stage 395's code; rows copied from the cluster hold one number per measure and run). Bias at least halved, of 245: regions contrastive 66 (69, 64, 65), whole brain contrastive 49 (38 to 57), regions autoencoder 41, whole brain autoencoder 25 (21 to 31), whole-brain codes 19 (15 to 20), untrained regions 15, untrained whole brain 14; region codes 52 and SimCLR 97 come back.

**Trained codes minus untrained 8 mm averages:** whole brain, bias +.001 [-.007, .009], reading +.001 [-.011, .015] (32 times fewer numbers in the codes); regions, bias -.045 [-.054, -.036], reading +.040 [.020, .062].
