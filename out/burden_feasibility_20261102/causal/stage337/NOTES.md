### Stage 337: with both scans, does the autoencoder catch up because the second scan is new to it, or because any second code helps? (saved 1 mm codes, no training; claimed 25 Dec 2026, project thread "Explain autoencoder's both-scan catch-up")

The user (24 Dec): "can we try to figure out why the autoencoder does almost as well as the contrastive model for the both scan measures? is it the width we selected? or something else?" Offered a check that compares T1 plus FLAIR
with two T1 codes from separate training runs, for both models, using this PC and one scoring job on the cluster, they answered "ok" (24 Dec, 08:59). Rules written before any code or result of this stage.

#### Known before these rules (stage 328)

- Bias left, mean of 84 measures, gentler adjustment, one scan then both: contrastive .337 to .325, autoencoder trained as long .375 to .342 (512 units). The second scan removes about .01 for the contrastive
  code and .03 to .04 for the autoencoder at every width from 64 to 512 units. So width does not explain the catch-up.
- Two explanations are left. **New content:** the autoencoder's second scan holds something its first does not. **Any second code:** one autoencoder code is a noisy reading, and a second reading of any kind helps.

#### What is compared

- **Models:** the contrastive code and the autoencoder read at its partner's step (main) or its own best step (beside), three runs each, at 512 (main), 256, 128 and 64 units. The test is stage 328's: same people (272 new ones), 84 measures,
  drawn studies, folds, resamples and gentler adjustment.
- **Run pairs:** 42 with 1, 1 with 2, 2 with 42. Every run is used equally often. Every pair of codes below comes from two different runs and is read side by side, so both arms have the same number of columns.
  - **Two scans:** T1 from one run with FLAIR from the other, both ways round, averaged.
  - **Same scan twice:** T1 from both runs, and FLAIR from both runs, averaged.
  - **One scan:** stage 328's T1 and FLAIR results, averaged.
- **Copy gain** = one scan minus same scan twice. **New-scan gain** = same scan twice minus two scans. They add up to the whole gain from a second scan. Positive means less bias. Each is the mean over the three run pairs, with a 95% interval
  from the 1,000 resamples of the people.

#### Rules (line .01; the gains to be explained are .01 to .04)

For any quantity: **yes** if it is at least .01, its interval is above 0 and every run pair is above 0. **No** if its interval lies wholly below .01. Otherwise **unclear**.

1. **The autoencoder (512 units, partner's step).** New-scan gain yes and copy gain no: the second scan brings new content. Copy gain yes and new-scan gain no: any second code would do. Both yes: both. Otherwise not settled.
2. **The catch-up (512 units, partner's step), the main question.** Autoencoder's gain minus the contrastive code's, for each of the two gains (all nine combinations of run pairs must be above 0 for a yes).
   - Only the new-scan gain is larger: **the catch-up comes from the second scan itself.** Only the copy gain is larger: **it comes from having any second code.** Both: **both.** Otherwise **not settled.**
- The other widths and the autoencoder's own step are read in the same way and shown beside. Rule 2 is called steady only if all four widths give the same words.

#### Gates (if one fails, nothing is read)

- Code files are the named ones by checksum. The bias with nothing adjusted repeats stage 328 within 1e-9.
- This stage's own code for joining two codes, given T1 and FLAIR of the same run, repeats stage 328's side-by-side result within 1e-9 (14 measures).
- No subject ID in anything copied back.

#### Other explanations, named before the results

1. **A second run is not only less noise.** Two runs may learn different content from the same scan. A copy gain means "another network's reading of the same scan helps", not that the content is the same.
2. **A new scan is also a new measurement.** Noise or movement in one scan is shared by both of its codes, but not by the other scan. So a new-scan gain can be new anatomy or a fresh measurement of the same anatomy.
3. **Room for improvement.** The autoencoder starts with more bias from one scan, so it has more to gain from anything. The copy gain covers part of this.
4. **The way of reading.** Side by side for both models here; stage 328's main table averages the contrastive code's two scans. A code of the contrastive model averaged over runs would mean nothing, as units do not match between runs.
5. **The same 272 people** as in every ADNI test so far; drawn treatments and outcomes.

#### Expectation (before any result)

The autoencoder: new-scan gain yes 65%, copy gain yes 60%. The catch-up: from the second scan itself 45%, both 15%, any second code 10%, not settled 30%.

#### Built (25 Dec 2026, before any run of the test)

- `second337.py` (the test, 289 parts), `job_s337.sh` (stage 328's job, adapted), `submit_s337.sh`, `wait_s337.sh`. `bash run_tests.sh`, on made-up people only: 4 tests pass. A planted "new content" world reads "from the second scan
  itself" and a planted "noisy codes" world reads "from having any second code"; a changed file stops the reading.
- One gate added before any result: stage 328's own summary is repeated from its parts within 1e-9.

#### Result (job `burden-s337`, 25 Dec 2026; every number is in `out/rule.txt`)

**The autoencoder catches up because of the second scan itself, not because it gets a second code. This holds at all four widths.**

- **Gates pass:** all three repeats are exact. Not recounted by a separate script.

| Bias left, mean of 84 measures, side by side | One scan | Same scan twice (two runs) | Two scans (two runs) |
|---|---|---|---|
| Contrastive, 512 / 256 / 128 / 64 units | .340 / .344 / .349 / .371 | .330 / .330 / .337 / .351 | .328 / .329 / .335 / .351 |
| Autoencoder, partner's step | .373 / .376 / .388 / .407 | .366 / .366 / .376 / .392 | .340 / .342 / .351 / .370 |

- **Rule 1: the second scan brings new content** to the autoencoder. 512 units: new-scan gain +.026 [.020, .031]; copy gain +.007 [.006, .009], under the line.
- **Rule 2: the catch-up comes from the second scan itself, STEADY.** The autoencoder's new-scan gain is larger by .024 [.017, .031] at 512 units (.022 to .024 over the widths); its copy gain is not (-.002 [-.004, -.001]).
  The same words against the autoencoder's own best step.
- **For the contrastive code a new scan adds nothing beyond a second run:** +.002, +.001, +.002, +.000 over the widths, every interval below .01.
- **Beside, no rule:** the same picture for R2 and for lesion load. For lesion load a second contrastive run helps a good deal (.292 to .242 at 512 units).
- **Expectation against result:** the likeliest answer to rule 2 (45%) was right. For rule 1 the new-scan gain was right (65%); the copy gain (60% yes) was wrong at 512 units.
- **What it does not show.** Whether the second scan gives the autoencoder new anatomy or a fresh measurement of the same anatomy (explanation 2). Why the contrastive code already has it: agreement between the scans is what its loss asks for,
  but this test does not isolate that. Nothing wider than 512 units.
