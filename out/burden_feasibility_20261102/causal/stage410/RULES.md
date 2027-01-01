# Stage 410: does the check that changes a scan hold for real brain measures?

Natalia, 28 Dec 2026, 17:53 GMT, card "Try the check on real brain measures in ADNI scans next?": "Yes, on real brain
measures". The option said: "About ten structures stretched slightly in scans no network saw (only for this check, never in
training), then compared with FreeSurfer. One cluster job, about an hour; group results only." So: one cluster job, no
training, no push, only group results leave the cluster.

Frozen 28 Dec 2026, 18:54 GMT, before any number of this stage. Nothing here was tried on ADNI first. The method was tried on
1,552 made-up heads.

## Question

A code may have missed something that nobody measured. The check: change that one thing in the scans, keep everything else,
and see how far the code moves, compared with how much codes differ between people. In the simulated scans this told what a
straight line finds in a code (stage 407). Does it also tell, for real scans, how well a code tells the size of a brain
structure, as FreeSurfer measures it?

## What goes in

- **Networks** (whole brain, 2 mm, 512 numbers a scan, saved weights): contrastive (stage 333) and autoencoder (stage 344), the
  same settings apart from the loss, seeds 42, 1 and 2. Beside them, described only: their three untrained starts, and a code
  without a network (the 512 loudest patterns of the training scans).
- **Ten structures:** lateral ventricles, temporal horns, third ventricle, fourth ventricle, thalamus, caudate, putamen,
  pallidum, hippocampus, amygdala. Left and right together. The brain stem and the cerebellum lie at the cut edge of the brain,
  where the made-up heads showed that the check fails; they are held still and not scored.
- **People changed:** those of the 431 whom no network saw who have a usable map of the structures (at most 270). A map is
  usable if it covers the scan's brain (Dice .80 or more) and each structure fills at least 5 voxels. Many of them are also
  scored. That is allowed because the forecast uses only their scans and where the structures lie, not their sizes.
- **People scored:** the 272 of the 431 with FreeSurfer measures. **People measured for anything else:** training people (710).

## The change

One structure at a time is made larger and smaller by half a spread of its own part. The change is the smoothest movement of
tissue that gives this structure the wanted size and leaves the size of the other eleven as they are; tissue nearby that is
not on the list gives way. The scan is then scaled again as in the bank (mean 0, spread 1 inside the brain). Both scans of a
person get the same movement. People whose movement would be more than 1.5 voxels are left out and counted.

## A structure's own part

Log of its size, minus what a straight line from the sizes of the other eleven, head size, field strength and FreeSurfer
version explains (fitted on the 710), minus what the rest of the two scans tells (everything further away than about 5 mm from
where the structure lies in people; ridge, fitted on other people). So it is the part of the size that nothing else in the
scan gives away. This is what changing only that structure stands for.

FreeSurfer's own noise in this part comes from people who are not scored and were scanned twice on one day (if fewer than 60,
two exams at most 200 days apart), with the same field strength and version.

## The forecast (made without any size of a scored person)

For each code and structure: from the average change of the code, the codes of the people the reader uses, the spread of the
own part in the 710 and FreeSurfer's noise, the R2 that the usual straight-line reader should reach with this many people. It
can't be above what FreeSurfer's noise allows. The formula is `forecast` in core410.py. The forecasts are saved with their
checksum and the time before the sizes of the scored people are used.

## The reading

The usual straight-line reader (ridge, five folds over the 982 measured people, penalty by leaving one person out), scored on
the 272: R2 of the own part. T1 and FLAIR codes apart. The three seeds are averaged, forecast and reading alike.

## The rule

40 points: ten structures, two scans, two trained models (contrastive, autoencoder).

- **CAN'T TELL** if fewer than two structures have a reading of .10 or more in any of the four.
- **HOLDS** if over the 40 points the correlation of forecast and reading is .70 or more, AND they are at most .10 apart on
  average, AND closer than if every structure were given the average reading, AND shuffling the structures' names gives such a
  correlation in fewer than 5% of 5,000 shuffles.
- **DOES NOT HOLD** otherwise.

Described only: intervals from drawing the 272 again 1,000 times; how many of the 40 points lie on the same side of .10; whether
"how strongly the picture changes" orders the structures as well as the check does; each model alone, the untrained starts and
the loudest patterns; the reading of the own part before the rest of the scan is taken out.

## The job stops, with no result, if

- a code differs from the saved one by more than 5% of a spread;
- the maps' sizes don't match FreeSurfer's in 120 training people (median correlation above .6; size
  ratio between .4 and 2.5 for at least 8 of the 10);
- fewer than 100 people can be changed.

A stop because of a mistake in the script may be mended and the same job sent again, as long as no reading has been seen. After a
reading has been seen, nothing is changed; anything else tried is called an addition.

## What the made-up heads showed

1,552 heads bent from one public average head, 1,121 for training and 431 new; 270 of the new ones changed. For a small
contrastive network trained on them: correlation .94 over the ten structures and two scans, .03 apart on average. For the 512
loudest patterns: .81 and .05. The forecast was too high for the lateral ventricles (.54 against .33 at worst). Before the
rest of the scan was taken out of the own part, the reading was up to .30 above the forecast, because other parts of the head
give some of the size away. That is why it is taken out here.

My guess before the run: holds 45%, doesn't hold 40%, can't tell 15%.

## Limits known beforehand

- A real structure is not larger by an even stretch. In the made-up heads the stretch matched the real difference to within
  about 20% for the ten structures.
- The maps come from a tool that measures sizes. They are used only to know where a structure is. The check is meant for things
  that can be drawn but not measured; this test is about whether its answer can be trusted.
- The forecast speaks for a straight-line reader and for the structure's own part, not for its whole size.
- The maps fit the T1 scan. In this bank the FLAIR scan can be off by a millimetre or two, so its changes are a little less exact.
