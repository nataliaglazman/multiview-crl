# Stage 418, attempt K: the same local detail from the 1 mm scans, beside the codes, on the 253 real measures. Written before any of it was run on ADNI and before RULES_LOCAL.md's results were read.

(RULES_K.md is an earlier job's name.) Asked for by the project's coordinator (relay of 29 Dec 2026, 00:22 GMT), within Natalia's words of 28 Dec, about 20:42 GMT (30 GPU hours and processor jobs for the faint factors). A processor job: no network is trained, no labels in the numbers. It is one more counted attempt.

**Why.** The cortex is about 2.5 mm thick. At 2 mm the two edges of the sheet blur together. Thickness and small areas are what the codes read worst (R2 .14 for the contrastive code and .18 for stage 415's, against .58 for ventricles and fluid). At 1 mm the two edges are apart.

**Start.** After RULES_LOCAL.md's result is read, whatever it says; but if local detail there reads clearly worse than plain patterns (question 2's interval below 0), it is held and the coordinator is told.

**The numbers ("fine 128").** From `bank_n4_192`, the 1 mm scans of the 1 mm whole-brain networks (stages 276 and 333), the same people in the same order. For each scan type, 0 outside the brain: for sigma .7, 1.4, 2.8 and 5.6 mm, the size of the gradient of the blurred scan and the size, without sign, of the blob filter. These eight maps and the scan itself are averaged nearby (Gaussian of 5 mm, inside the brain) and kept at every fourth voxel along each axis. Then as in RULES_LOCAL.md: each number at equal spread over the 1,121 training people, same floor, cut at 5; the nine maps side by side; the 128 loudest patterns, learned on the 1,121. "Plain 128": the 128 loudest patterns of all voxels of the same 1 mm scans as they are.

**Everything else as in RULES_LOCAL.md** (982 people for the reader, the 272 new ones scored; 253 measures, own variation, reader, studies, bias code, folds; both scans side by side), with its corrected check of stage 415's codes (readings only; the bias comes from both scans).

**Two questions: the paper's 1 mm whole-brain contrastive code (seed 42, step 20,000) beside fine 128 against the same code beside plain 128 of the 1 mm scans** (640 numbers a scan in both).
1. Bias left over the 253 measures, usual adjustment: line .02, words as in RULES_D2.md.
2. R2 of the 253 whole measures: HELPS if .015 or more and the interval above 0; NO GAIN WORTH HAVING if the interval lies below .015; else CAN'T TELL.

Two questions give two chances. One network: copies differ by about .003 to .008, which the interval does not hold. Seeds 1 and 2 are read too and described.

**Described.** Fine 32, 256 and 512 beside the code, each against as many plain patterns; fine numbers alone; beside stage 415's code; beside the usual 2 mm code, against RULES_LOCAL.md's 128 at 2 mm beside it (is 1 mm the reason?); beside the 16 regions' codes (stage 330, seed 42), beside the public network's features (SimCLR of stage 384) and beside all four together, each against plain 128 there (no bias for these); thickness, area and volume of the cortex, deep grey, white matter and fluid apart; the white-matter lesions (ST128SV) and UC Davis's lesion volume from FLAIR; own variation and its faint third; the gentler adjustment; how well the scanner can be told.

**Test before any scan was read** (`test_detail192.py`, made-up volumes): the same code with 2 mm settings gives RULES_LOCAL.md's maps; a thin folded sheet, 2 to 3 mm thick, its place, folds and brightness random, read at 1 mm and at 2 mm voxels. Its numbers are in frozen_at.txt.

**Checks. A failed one stops the job.** RULES_LOCAL.md's job ended well; the 1 mm scans are of the same people in the same order; stage 415's seed 42 gives its own readings within .0001; the simulated studies are the same within 1e-9; all finite.

**What cannot be concluded.** A HELPS says that simple numbers made by hand hold something that the 1 mm network's code lacks, not that a network learns it. Fine edges also follow a scanner's sharpness and noise, which is style. The two scan types are about 1.5 mm out of line; each scan's numbers are its own, so this matters little. FreeSurfer's thickness comes from the same T1 scan, so errors that both share count as reading.

---

**Addition, 29 December 2026, 01:10 GMT: by region (the coordinator's relay of 00:59 GMT). Written before this attempt was sent and before any of its numbers were read; still one counted attempt. RULES_LOCAL.md's result was read at 00:55 GMT and is the reason:** local detail raised the whole measures (R2 +.017 beside the contrastive code) but not the own variation of the faint third (.075 with and without a network). The loudest patterns of a whole brain are mostly patterns of the whole brain; what is special to a small structure sits in many small local ones, which looking region by region brings out.

**Fine detail by region.** The nine maps above are cut into the 16 regions of the paper's region networks (stage 330: `maps330.npz`, GEO16, each 2 mm voxel as its eight 1 mm voxels). In each region the 32 loudest patterns per scan type, learned on the 1,121 training people: 16 x 32 = 512 numbers a scan, as many as the region codes have. "Plain by region": the same from the 1 mm voxels of each region, each voxel at equal spread, same floor, cut at 5. The maps are made from the whole scan before the cut, so a number at a region's edge also sees about 5 mm across it; the region networks saw zeros there.

**Second main question, three lines: the 16 region codes (1 mm, seed 42) beside fine detail by region against the same codes beside plain by region** (1,024 numbers a scan in both).
1. Bias left, usual adjustment: .02 less, words as in RULES_D2.md.
2. R2 of the 253 whole measures: line .015, words as above.
3. R2 of the own variation of all 253 measures: line .015, the same words.
With the two questions above that makes five chances. What is met is reported as so many of five.

**Described too.** Fine detail by region alone, against the 16 region codes alone, against plain by region and against fine 512 of the whole brain; the region codes beside a second copy (seed 1); the same by region at 2 mm (RULES_LOCAL.md's seven maps: is it the regions or the finer scans?); beside the 1 mm whole-brain code, stage 415's, the public network's and everything together. And once more with scanner, field strength, site, protocol, the brain mask's sizes, age and sex taken out of measures and codes, learned on the people the reader is fitted on (stage 384's way and people), for the sets of both main questions, the codes alone and fine detail alone.
