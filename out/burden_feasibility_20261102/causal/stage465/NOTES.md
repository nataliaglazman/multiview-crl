# Stage 465: what the tuned networks see inside, in the four AMIGO studies

Rules by the paper's thread (30 Dec 2026, 07:00 GMT, one change 07:07), passed on by the project's assistant. They were written before any inner layer of a 2 mm network had been exported or read on these people. Their words stand in quotes; what was made exact stands below them. Natalia's approval ("Yes, run it", 30 Dec 07:05:50 GMT, given in the paper's thread) belongs in `approved.txt`; whoever holds it as Natalia's own message writes that file and starts the two jobs. Without the file `go465.sh` refuses.

## Rules

> Networks (all saved): 2 mm, 512 numbers, copies 42, 1 and 2 each: tuned contrastive (404 D, step 20,000), tuned autoencoder (353, step 40,000), usual contrastive (333), usual autoencoder (344), and the same three starts without training.

> What is read: the layer with cells of 8 mm, averaged over the 256 boxes (8,192 numbers a scan), as on ADNI. Both scans side by side is the main reading. People, volumes, folds, draws and the corrected reader as in stage 460 (study averages out as the very last step).

> 1. Do the tuned networks see the same? Contrastive minus autoencoder, inside. LEAD: at least .015, 95% interval above 0, all three copies ahead. SMALL LEAD: the same, but less than .015. LEVEL: the interval includes 0 and lies within .015 of zero. THE AUTOENCODER IS AHEAD: the first two the other way round. CAN'T TELL: anything else.

> 2. Whose code says more of what its network sees? For each network: inside minus code. The autoencoder's gap minus contrastive's: 'the contrastive code says more of it' from .015, with the interval above 0 and all three copies.

> Their guess: 1: +.01 (LEVEL 30%, SMALL LEAD 35%, LEAD 30%, the autoencoder ahead 5%). 2 holds (80%), by about .04.

> Described, no rule: the usual pair inside (ADNI: .309 and .246) and the untrained networks; T1 alone, FLAIR alone; each study; by kind of volume; bias left, both adjustments, for the inside of all and for the codes of 333 and 344.

> Checks: stage 460's; its codes read the same again (.373, .319 within .001); the 1 mm inside readings of the earlier job come back within .001 if the same program is used (.429, .378, .332); exchanged people read between -.05 and .01, and the job prints how often the smallest penalty is chosen; a second program agrees within .0005. If a check fails, the job stops and nothing is changed without Natalia's yes.

> One try; only a crash may be repeated.

The assistant's additions: "Use stage 437's export of the 8 mm layer at 2 mm (the box averages on ADNI's people must come back as saved in stages 437 and 418) and stage 431's corrected reading of the inside (third version: long sets scaled as there, wide grid for codes and inside alike), so that inside and code meet one reader. The gap in question 2 is taken inside each draw, for the same people and copies." "measures.csv with a row for each volume: inside and code of all five kinds of network."

## Made exact here

- **Letters:** t tuned contrastive, u tuned autoencoder, p usual contrastive, q usual autoencoder (stage 460's letters), z the untrained starts. ADNI's saved box averages: `adni/stage437/` (n, t, s, q, u there), whose files for all but the tuned contrastive network are stage 432's.
- **Reader:** `stage431/third/score431.py`, its functions as they are, for inside and code. Penalties of the straight line: half-decade steps from 1e-7 to 1e5 for both. Everything the questions use is read with this one reader; stage 460 read codes with the narrower grid (from 1e-3).
- **Codes:** the saved AMIGO codes of stage 460 for t, u, p, q; for z the new export.
- **"Its codes read the same again":** t and u by stage 460's own program and grid, each copy within .001 of its saved mean (check C1). The codes read with the wide grid are printed beside; no line is set for that distance.
- **"The 1 mm inside readings":** the nine saved 1 mm layers of stage 431 (c, a, untrained) read by the same functions as the new layers, each copy within .001 (check C2). C1 and C2 come before any new layer is read.
- **Exchanged people:** the inside of t42, u42 and z42 and the code of t42, people exchanged inside each study.
- **If the left-out formula fails a check** for any set (smallest denominator not above 0, study means left, the two ways to choose the penalty more than .015 apart, exchanged people outside their lines), all answers are read with penalties chosen on people kept apart, as fixed in stage 431 and used in stage 460, and the first line says so. If exchanged people then still read outside -.05 to .01, both answers are CAN'T TELL.
- **Question 2:** "HOLDS" with the mean at least .015, the interval above 0 and all three copies above 0; otherwise "NOT SHOWN". It is a sentence about these two tuned pairs of networks, also if question 1 finds a difference.
- Sizes unrounded; an end exactly on a line counts as within. Interval: 1,000 draws of people inside their study and of the three copies.
- **Bias:** stage 425's test with this reader, for the inside of all fifteen networks and the codes of p and q; the codes of t and u from stage 460 (counted again only if penalties are chosen on people kept apart).

## Checks of the export, each stops the job

E1 the networks are the right ones (run, step, seed, loss, ADNI set, no extra scans) and the box averages are right on made-up maps. E2 people as in stage 460. E3, before an AMIGO scan is opened: ADNI's 272 test people get back their saved box averages and codes, all fifteen networks, both scans, within .001 of a number's spread. E4 the scans' scale and order as in stage 460; the AMIGO codes of t, u, p, q are stage 460's within .001 of a unit's spread. E5 all finite, the two scans differ.

## Known before

- Stage 431, 1 mm, these people: inside .429 contrastive, .378 autoencoder, .332 untrained; codes .346, .324, .139.
- Stage 437, ADNI, 2 mm: inside .310 tuned contrastive, .303 tuned autoencoder, +.006 [.000, .012]; codes .283 and .238. Stage 438, two other splits: inside .310 and .301.
- Stage 460, these people: codes .373 (t) and .319 (u), .319 for the usual autoencoder.

## Limits

Volumes of one program (GIF), no thickness; the 8 mm layer was picked on ADNI's 272 people; an inside set has 16 times as many numbers as a code, which is why question 2 compares two gaps and not one gap with zero; three copies; different lengths of training for the tuned pair; the same people as in stages 425, 431 and 460.

## Jobs

One export (at most 3,600 s of one card over all starts), one scoring job without a card; each again only after a crash. Finished pieces are kept. Files with one row a person stay on the cluster.

---

**30 Dec 2026, 08:07 GMT: HELD, to save Claude usage (project's assistant's note of 08:04 GMT after Natalia's "yes" of 08:02). Nothing was sent; not frozen.** The rules are the text above this line, as written at 07:09:42 GMT (sha256 5cbf39c6c9c5 without this addition; `rules.sha256` and both job scripts name that text, so move this note to a file of its own before a start). Finished: all programs, both job scripts, `go465.sh`, `freeze465.sh`; `test_export465.py` and `test_score465.py` pass; the rehearsal of both job scripts on 450 made-up people passes (export, restart, scoring, bias, second program agrees; a reading .001 off is found). Missing: the last spoilt runs of `rehearse465.sh` (known readings off, left-out formula fails, layer of other people, changed rules), a dry run, the freeze, and `approved.txt` with Natalia's own words.
