# Stage 418, attempt J: how much fine detail is nearby ("local detail"), beside the codes. Written before any of it was run on ADNI and before the results of RULES_J.md and RULES_K.md were read.

(The file is called RULES_LOCAL.md because RULES_J.md is an earlier job's name.) Asked for by the project's coordinator (relays of 28 Dec 2026, 22:45, 22:48, 22:52 and 23:04 GMT; the third replaced three simple maps by the seven below, before anything was frozen or run). A processor job: no labels in the numbers, no network trained. The recipe was picked on the coordinator's made-up brains with shapes and folds (R2 of seven factors, sizes of faint structures, lesion load: contrastive code .581, .591, .114; with 128 of these numbers beside it .686, .669, .460; with 128 plain patterns .577; a network trained with labels .725, .713, .523). Nothing about it is known on ADNI.

**Why.** Something that lies in another place in every person leaves no voxel that varies together with its amount, so patterns of voxels cannot hold the amount. The size of the fine detail in a neighbourhood, whatever its sign and exact place, can. It is close to the first layer of a scattering transform (Bruna and Mallat 2013).

**The numbers ("local 128").** For each scan type, from the scans as the networks see them (one mean and one spread a scan; not equal spread), 0 outside the brain: for sigma .7, 1.4 and 2.8 voxels of 2 mm, the size of the gradient of the blurred scan and the size, without sign, of the blob filter (Laplacian of the Gaussian). These six maps and the scan itself are averaged nearby (Gaussian of 2.5 voxels, inside the brain only) and kept at every second voxel along each axis. Each number is put at equal spread over the 1,121 training people (same floor as in attempt D), cut at 5; the seven maps lie side by side; the 128 loudest patterns are learned on the 1,121. "Plain 128": the 128 loudest patterns of the scans as they are. All at their natural size, as in RULES_D2.md.

**Everything else as in RULES_D2.md, RULES_J.md and RULES_K.md:** the 982 people, 272 scored (all new to the numbers and the networks), the 253 measures, own variation, own sizes, reader, studies, bias code, folds, scans (`bank_n4_96`), both scans side by side, families alike, mean of the three seeds, intervals over people and seeds.

**Three questions: the contrastive code beside local 128 against the contrastive code beside plain 128** (640 numbers a scan in both).
1. Bias left over the 253 measures, usual adjustment: line .02, words as in RULES_D2.md.
2. R2 of the 253 whole measures: HELPS if .015 or more and the interval above 0; NO GAIN WORTH HAVING if the interval lies below .015; else CAN'T TELL.
3. Lesion load: the one such measure among the 253, ST128SV, FreeSurfer's white-matter hypointensities (from T1). The same words, line .05.

Three questions give three chances. If only one is met, it is reported as one of three.

**Described.**
- Lesions: the bias left for ST128SV; and, named beforehand because it is the better lesion measure, UC Davis's lesion volume from FLAIR (`wmh_ucd` of stage 187's `labels`: log volume, head size taken out), read in those who have it. It is not among the 253, so no bias is read for it.
- Local 512 alone against the contrastive code, the autoencoder and the 512 plain patterns; local 128 and 32 alone; 32 beside the code; beside stage 415's codes (many small matches); beside the autoencoder's codes, against 128 plain patterns beside them, to see whether local detail is an edge for one kind of network or helps both (relay of 23:04 GMT; on the made-up brains it helps both); against a second contrastive network; the contrastive code beside E1 and local 128 against beside E1.
- "Simple 128": the coordinator's first recipe (fine, middle and coarse detail of attempt D's blurs, the first two without sign and averaged nearby).
- "Own average": each of the six detail maps divided by that scan's own average of it inside the brain, because a scanner's noise and sharpness, which is style, also makes fine detail.
- Own variation, the faint third, tissue groups, the gentler adjustment, T1 and FLAIR alone.
- **How well can the scanner be told?** For local 128, own average, simple 128, D1 (512 and its first 128), plain 128 and the three contrastive codes, from T1, FLAIR and both: site, the T1 and the FLAIR protocol family, field strength and phase, as stage 106 defined them, in the 431 people new to the codes (classes with 15 or more of them). Balanced accuracy of a straight-line classifier, 5 folds, its penalty chosen inside each training part; columns at equal spread and each set at the same total size, so that 128 and 512 numbers are treated alike. Beside it: chance, and the highest of 20 shuffles of the labels.

**Checks. A failed one stops the job.** RULES_J.md's job ended well; the plain patterns come from the same numbers as set (a) (its products made again agree within 1e-6 of their size); stage 415's codes give its own readings within .0001 and its bias within .0005; the simulated studies are the same within 1e-9; all finite.

**What cannot be concluded.** A HELPS says that simple numbers made by hand hold something the network's code lacks; not that a network learns it. ST128SV is a T1 measure and partly follows ventricle size and age, so a gain on it need not be lesions alone. Gradients of a blurred scan also follow the edges of tissue, so a gain on sizes is expected from edges, not only from texture.

---

**Amendment, 29 December 2026, 00:09 GMT (repair of a check; no result of either job was read; the coordinator's yes: relay of 00:08 GMT).** RULES_K.md's job stopped because stage 415's bias did not come out again (.152 apart) although its readings did (5e-15). The cause is in the number it was compared with: `read384.joined` takes a set whose block name begins with "m" for a set with one scan type, and stage 415's blocks are called me42, me1 and me2, so its bias was computed from T1 alone. Shown: the readings saved inside stage 415's bias files equal the T1-alone readings of the same networks within 4e-15.
The check now compares like with like: this stage's bias of stage 415's three networks from T1 alone must equal stage 415's within the same .0005. Wherever stage 415's codes are compared here, their bias is the one from both scans, computed in this job. No block of these two jobs has a name that begins with "m", the only special case in the shared code. Questions, sets, lines and words are the same.
