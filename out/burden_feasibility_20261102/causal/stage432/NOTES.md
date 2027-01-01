# Stage 432: is it the matching, or only the pairs?

**Approved:** Natalia, 29 Dec 2026 11:11:00 GMT, chose "Start both, up to 5 GPU hours" on the card "Start the two checks now, with up to 5 GPU hours instead of 4?" (words in `approved.txt`). This is check 2; check 1 is stage 431. Covered here: three training jobs and one scoring job without a graphics card. Both checks together have at most 5 GPU hours, repeats included. The rules are the project coordinator's (11:06 GMT), made exact here before any training.

## Question

Inside the network, contrastive learning holds more of the brain measures than an autoencoder. But the contrastive network sees pairs, T1 and FLAIR of one person, and the autoencoder never does. Does the lead need the matching of codes, or is it enough that each scan has to tell something about the other?

## Known before these rules (not blind)

ADNI, 272 people, averages of the layer with 8 mm cells: contrastive .309 and autoencoder .246 at 2 mm (three pairs, stage 418), .321 and .270 at 1 mm (six pairs), untrained .261 at 1 mm. Codes at 2 mm .266 and .247. The 8 mm layer was picked on these same 272 people.

## Training: stage 344's 2 mm autoencoder with one change

Seeds 42, 1, 2. T1's code must draw the FLAIR scan of the same person, FLAIR's code the T1 scan (`--recon-other`, `make_warm432.py`). All else is stage 344's: people, look-alike batches, shifts up to 3 mm and turns up to 3 degrees of what the network sees, decoder, 20,000 steps, 512 numbers, starting weights. The networks are kept every 2,000 steps, so also after 10,000.

**The target, decided before the training:**
- It is the other scan as it lies in the set, **not moved**. That is how stage 344 treats its own target: the network sees a moved copy and must draw the unmoved scan. The coordinator's note asked for a target moved like the input; that would have been a second change against stage 344. Told to it at 11:12 GMT.
- Brightness and weights as stage 344 treats that scan as a target: mean 0 and spread 1 inside the brain, squared error, weight 1.1 inside that scan's brain and .1 outside.
- T1 and FLAIR of one person lie up to about 1.5 mm apart in this set. The drawing cannot know this, so its error has a floor that stage 344's hasn't.

## Reading

As stage 418's reading of the inner layer (stage 406's reader): 253 FreeSurfer measures, four kinds counting alike, 982 people in five folds, scored on the 272 people that no network trained on, T1 and FLAIR side by side. **Inside the network:** the layer with 8 mm cells averaged over the 256 fixed boxes; at 2 mm it has 32 channels, so 8,192 numbers a scan. 1,000 draws of people and copies.

d = contrastive (stage 333) minus the paired autoencoder, both inside the network at step 20,000:
- **"IT IS THE MATCHING"**: d at least .03, the whole 95% interval above 0, ahead in all three pairs.
- **"IT IS THE PAIRS"**: the whole interval of d is below .015.
- Otherwise **"PARTLY"**.
- If the paired autoencoder's inside reading still rises by .01 or more from step 10,000 to 20,000, the first is said only with the words "after equally long training".

Prediction (the coordinator's): contrastive stays at least .04 ahead; the paired autoencoder reads within .02 of the plain one.

**Described:** the untrained start beside all of them; codes; each scan alone; own parts; bias left (both adjustments); the plain autoencoder (344) and the tuned one (353, step 40,000) at the same layer; how often a penalty sits at an end of its grid, and the reading with stage 406's wider grid.

## Checks; a failed one stops the job

In each training job: **T** the settings are stage 344's but for `--recon-other`, 11 evaluations, all finite, the same matching loss before training. "Trains normally" = the drawing loss falls to three quarters or less of its first value, in training and on validation people. If not, the coordinator is told at once.
In the scoring: **R1** people and order as in stage 384; the saved networks give their saved codes within .01 of a number's spread; the untrained starts give the matching numbers that both older trainers logged at step 0. **R2** the codes of stages 333 and 344 are read again as in stage 415 (1e-4), and their 8 mm layers as in stage 418 (.002 in the mean). **B1** their codes' bias comes out as in stage 415 (5e-4). All finite. `recount432.py` counts the rules again with a reader of its own.

## Limits

- One design of autoencoder with a small decoder. This shows what these two losses leave in these layers, not that no drawing network could do it.
- The drawing of the other scan has a floor of error from the shift between the scans; a matching of codes ignores such a shift.
- The matching sees 32 people at a time and look-alike batches, which do nothing for an autoencoder.
- Three copies; an interval over three copies is too narrow, so the pairs are asked too.
- "Partly" also covers "can't tell".

Files with one row a person stay on the cluster; group results in `back/`, among them one CSV with a row for each measure.
