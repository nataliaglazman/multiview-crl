# Stage 418, second addition to the 253 real measures: what the scan itself gives with labels, and small matches and quiet tissue side by side (attempt I). Written before any of it was run and before the results of RULES_J.md were read.

Asked for by the project's coordinator (relay of 28 Dec 2026, 22:16 GMT). A processor job, nothing trained but the reader. Known when this was written: RULES_D2.md's results (contrastive leaves .482 of the bias, usual adjustment; as-they-are patterns .511; equal spread .495; two contrastive codes .479), stage 415's (.469). Not known: D1, D2 and E1 on the real measures.

**Everything as in RULES_D2.md and RULES_J.md:** the 982 people, 272 scored, the 253 measures, own variation, own sizes, reader, studies, bias code, folds, scans (`bank_n4_96`, not aligned, no drawn spots). Their sets are read from their folder, not made again.

**1. The scan itself, read with labels (described).** The same reader on every brain voxel, both scans, three ways: as they are; equal spread; three levels of detail (each at equal spread). Natural size: voxels are centred and not scaled again, so that loud ones stay loud. Beside them RULES_D2.md's scan with every voxel scaled alike. It says how much of the real structures 2 mm scans show to THIS reader with THIS many labelled people, not how much is in them.

**2. Attempt I: stage 415's codes (many small matches, three seeds) beside E1 or D2,** each against stage 415's codes beside another copy of themselves (seeds 42+1, 1+2, 2+42), 1,024 numbers a scan in each. E1's starts 1, 2, 3 go with seeds 42, 1, 2.
- **Main question:** bias left, both scans, usual adjustment, families alike, line .02, words as in RULES_D2.md: does the code beside E1 leave less than the code beside its copy? The same for D2. Two answers.
- **Second:** own variation, families alike, and own variation of the faint third, both scans, line .01: ADDS if .01 or more and the interval above 0; NO GAIN WORTH HAVING if the interval lies below .01; else CAN'T TELL.
- Described: the codes beside D1 and beside the patterns of the scans as they are; the codes alone.

**3. Which tissue gains (described).** Whole measures, own variation (both scans) and bias left for equal spread, D1, D2, E1, the fine level, and the three scans of point 1, by group: deep grey (17 volumes: thalamus, caudate, putamen, pallidum, accumbens, amygdala, hippocampus, ventral diencephalon, all subcortical grey), white matter (11: lesion load, cortical and cerebellar white matter, corpus callosum), ventricles and fluid (9), cortex area, cortex volume, cortex thickness. The coordinator's expectation, written before: gains in quiet tissue (white matter, deep grey), little in cortex.

**Checks. A failed one stops the job.** RULES_J.md's job ended well; stage 415's codes give stage 415's own readings (T1, FLAIR, both) within .0001 and its bias within .0005; the simulated studies are the same within 1e-9; all finite.

**What cannot be concluded.** E1 and D2 use the training people's T1 and FLAIR only, no labels; the recipe was picked on drawn round spots. The scans are not the aligned ones. A side-by-side gain says that the code lacks something the simple numbers have, not that one network would learn both.

---

**Amendment, 29 December 2026, 00:09 GMT (repair of a check; no result of either job was read; the coordinator's yes: relay of 00:08 GMT).** RULES_K.md's job stopped because stage 415's bias did not come out again (.152 apart) although its readings did (5e-15). The cause is in the number it was compared with: `read384.joined` takes a set whose block name begins with "m" for a set with one scan type, and stage 415's blocks are called me42, me1 and me2, so its bias was computed from T1 alone. Shown: the readings saved inside stage 415's bias files equal the T1-alone readings of the same networks within 4e-15.
The check now compares like with like: this stage's bias of stage 415's three networks from T1 alone must equal stage 415's within the same .0005. Wherever stage 415's codes are compared here, their bias is the one from both scans, computed in this job. No block of these two jobs has a name that begins with "m", the only special case in the shared code. Questions, sets, lines and words are the same.
