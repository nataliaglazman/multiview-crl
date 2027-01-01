# Stage 417: do contrastive codes hold the small ventricles' own size in new people, and an autoencoder's not?

Approved by Natalia, 28 Dec 2026, 20:00 GMT. Card: "Test contrastive's lead in the small ventricles on 1,354 new people?" Answer: "Yes, test it on new people". The option said: "One cluster job on SABRE, EPAD, PREVENT-AD and POPPY scans with the networks you already have. No training, rules first, group results only."

Frozen 28 Dec 2026, 20:16 GMT, before any number of this stage. The script was tried on made-up heads only.

## Why

In stage 410 (ADNI, 272 people) the contrastive codes still told the size of the third and the fourth ventricle after everything the rest of the scan gives away had been taken out, and the autoencoder's hardly did (R2 .31 and .45 against -.04 and .13). That was noticed by chance, among ten structures, on people we have used many times. So it is asked again in people none of these networks saw.

## What goes in

- **Networks** (whole brain, 2 mm, 512 numbers a scan, saved weights, seeds 42, 1 and 2): contrastive (stage 333), the autoencoder with the same settings (stage 344), the tuned autoencoder (stage 353, step 40,000). Described only: untrained networks, and the 512 loudest patterns of the ADNI training scans.
- **People:** those of SABRE, EPAD, PREVENT-AD and POPPY in stage 246's bank who passed stage 276's checks and have one GIF volume file of the same session (1,354 counted beforehand). Left out and counted: no file, a size of 0, or a size or head size more than five spreads from the middle of the person's study.
- **Sizes:** GIF's volumes (volumeProb). Third ventricle = "3rd Ventricle" plus "3rd Ventricle (Posterior part)". Head size = everything GIF names, except its four classes outside the brain.

## Question 1, the main one: the own size

Own size = log of the size, minus what a straight line on the other eleven structures, head size and study explains, minus what a straight line on the rest of the two scans gives away (everything further than about 5 mm from where the structure lies in people). As in stage 410, with study in place of field strength and version, and GIF in place of FreeSurfer. The usual straight-line reader (ridge) reads it from the code. Everything is fitted on other people (five folds). R2; the three seeds are averaged.

**Main question:** T1 and FLAIR codes read apart and averaged, contrastive against the autoencoder with the same settings.

- **HOLDS** if, for the third AND for the fourth ventricle: the contrastive codes read .10 or more from T1 and from FLAIR; their lead is .10 or more, with a 95% interval above 0 (2,000 draws of people, study by study); and the lead is above 0 in SABRE, in EPAD and in PREVENT-AD (POPPY has only 65 people).
- **PARTLY** if this is so for one of the two. **DOES NOT HOLD** otherwise.
- **CAN'T TELL** if a straight line on the voxels around one of the two ventricles can't read its own size at .20 or more. Then the sizes are at fault, not the codes.

The same rule is applied against the tuned autoencoder, and to both scans side by side (1,024 numbers for every model). **It is called a clear edge only if all four hold.**

## Question 2: is it the ventricle itself?

In every scan, the ventricle and about 5 mm around it are covered with the average picture of the ADNI training scans, so everybody has the same one there. The scans are coded again and the ventricle's whole size (log size minus head size and study) is read again, with a new reader. What is lost came from the ventricle itself; what is left came from elsewhere.

- **YES** if, for both ventricles, the contrastive reading falls by at least .05 more than the autoencoder's, with an interval above 0. **PARTLY** for one of the two, **NO** otherwise.
- **CAN'T TELL** if covering also changes the reading of the other nine structures by more than .03 on average.

## Described only

The other eight structures; the own size before the rest of the scan is taken out; the whole size; what is lost when each structure is covered (the hippocampus too); each seed; each study; untrained networks and loudest patterns.

## The job stops, with no result, if

- the codes of ADNI's test people differ from the saved ones by more than 5% of a spread;
- the new scans are not scaled like the ADNI bank's (mean 0 and spread 1 inside the brain);
- fewer than 1,000 people can be used, or fewer than 110 in SABRE, EPAD or PREVENT-AD.

A stop because of a mistake in the script may be mended and the same job sent again, as long as no reading has been seen. After a reading has been seen, nothing is changed; anything else tried is called an addition.

## What the made-up heads showed

710 heads bent from one public average head, in four made-up studies, coded by one small contrastive network and one small autoencoder. There the test came out AGAINST contrastive: own size of the fourth ventricle -.01 against .43, and covering it cost .09 against .34; neither network held the third. So the test doesn't favour contrastive by design, and the two questions agreed. Covering left the other nine structures alone (.003 or less). The voxels around the ventricles told their own size (.54 and .67).

## My guess before the run

The main question holds: 70%. A clear edge: 50%. Question 2, yes: 55%.

## Limits known beforehand

- GIF is not FreeSurfer: it draws the structures a little differently, and nobody checked its outlines by eye here.
- "Own size" is what a straight line can't get from elsewhere. Question 2 is there because of that.
- These people are older adults like ADNI's, but scanners and scan settings differ, so every network may read less than it did on ADNI.
- It is about two small, dark, well-outlined spaces. In stage 410 neither network held the own size of the hippocampus or the other grey structures.
