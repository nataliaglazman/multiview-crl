# Stage 422: T1 and FLAIR lined up at 1 mm

Claimed 28 Dec 2026. **Part A, the scan set: rules written before any part of it was built** (only 8 people had been tried, to see whether the original placement of a FLAIR can be recovered). Part B, the training, has its own `RULES.md`; nothing is trained before it is answered.
**Asked:** Natalia, 28 Dec 2026 21:49:10 GMT, "Why are they out of line? Can we correct it?" and 21:50:10 GMT, "Can we also run the correction at the same time thoughv". The scope (one network of each kind, seed 42, at most 24 GPU hours) is the project assistant's reading.

## Why they are out of line (checked in the files)

- `mri_preproc/ADNI-preproc/scripts_preproc/registration2.py` and `helpers.py`: each scan alone, rigid `reg_aladin` to `icbm_avg_152_t1_tal_lin.nii`, then one linear resampling at 1 mm. FLAIR never saw its own T1.
- T1 and FLAIR wrote their transform to the same file, so the later one overwrote the earlier. By the file times, about 814 of 1,740 saved transforms are the FLAIR's.
- After that: BET, then SynthStrip for the mask. Values inside the mask are the resampled ones, unchanged.
- `bank_n4_192` (stage 157, `adni_bank.py --spacing 1 --res 192 --bias-correction n4`): N4 inside the mask, centre 192 box, z-scored over the brain, float16.
- Offsets (stage 224, 1,776 people): whole brain median 1.60 mm, 90th percentile 4.5, 38% at 2 mm or more; deep grey 1.38, 4.2, 31%.
- Every 1 mm network uses `bank_n4_192`; stages 333, 344 and 415 use `bank_n4_96`. Both unaligned.

## The correction: one resampling

New FLAIR(x) = original FLAIR(P(T(x))), linear, on the T1's grid, where T is stage 224's saved `flair_to_t1.tfm` (nothing is fitted again there) and P is the original placement of that FLAIR.

- **P:** the saved transform if it recreates the stored FLAIR; otherwise a rigid fit of the original FLAIR to the stored FLAIR (same scan, so the fit is close to exact).
- **Gate P, for each person:** inside the brain mask the original FLAIR, resampled with P, correlates with the stored one at .999 or more and differs nowhere by more than .10 of its spread.
- **Gate S, for each person** (fixed 28 Dec 22:11 GMT, before any such distance was seen; the assistant asked for it): the new FLAIR sits within .2 mm, mean over the brain, of stage 224's aligned one (rigid Gauss-Newton fit between the two).
- *A first version compared the two by correlation (.98). In a trial on 16 people all 16 passed gate P, but 12 fell below .98, because the twice-resampled FLAIR is blurrier. That measures blur and not place, so gate S replaces it. No scan set had been built.*
- *Gate P's line was .9999 at first. In a trial on 48 people 4 fell just short (.99983 to .99989) though their largest difference was .027 to .034 of the spread. The stored FLAIRs are whole numbers. Rounding alone gives just these values: half a unit is .034 of a spread of 15 units, and the correlation then is .9998. So the line became .999, before any scan set was built; gate S tests the place itself.*
- **Mask:** stage 224's aligned mask, unchanged.
- **The same tissue cut (added 29 Dec 00:33 GMT, `cut422.py`; see the record):** where the stored FLAIR is 0 inside its mask, the new one is 0 too (stage 224's move, nearest voxel). The first set lacked this.
- **Who fails P or S:** stage 224's aligned FLAIR (resampled twice) is used and counted. If more than 5% need it, stop and ask (the assistant's line, 28 Dec 22:07 GMT).
- **The 11 people of the bank that stage 224 held back** (9 training, 2 validation or test, none of the 272) keep their current FLAIR row, byte for byte. Nobody drops out; order unchanged.

## The set: `adni/bank_n4_192_aligned` (new folder; no other set is touched)

T1 arrays and people files are links to `bank_n4_192`, so they are the same bytes. FLAIR rows through `adni_bank.prepare` with the old settings. No normative residuals: the scan-only networks don't read them.

**Gates (one fails: no set).**
- G1: `prepare` on the original stored FLAIR gives the old row again, exactly, for 24 people.
- G2: 1,121 / 275 / 156 people, same order; T1 read back equal in every voxel; the 11 rows equal the old ones; everything finite.

**Checks, group level.**
- **Offset left,** stage 224's own fit (its `register`, points and brain sample) on the T1 and new FLAIR, all corrected people: median, 90th percentile, share at 2 mm or more. **Good** if the deep-grey median is under .1 mm and at most 1% are at 2 mm or more.
- **Failure of the alignment:** a person whose offset left is .3 mm or more over the brain (stage 224's line). Counted, kept, never dropped silently.
- **Sharpness of FLAIR:** the mean absolute difference between neighbouring voxels inside the brain (z-scored scans, brain eroded by 2 voxels); old, new, and stage 224's twice-resampled version. **Same sharpness** if the median ratio new/old lies in .97 to 1.03.
- **Agreement of T1 and FLAIR on 2 mm spots in new people,** stage 402's functions (`why/collect402.py`, imported unchanged) on both 1 mm sets, same people, and in thirds by the old offset. Written before looking: a good correction gives clearly higher agreement overall (at 2 mm it went from .141 to .440) and the gap between the best and worst thirds (.211 and .017 in the current set) mostly gone, under a third of what it was.

## Record

- 28 Dec 22:10 to 22:20 GMT, trials on 16 and 48 people (`place422_first.py` is the first version). Of the 48, 44 passed as first written; the new FLAIRs sit .017 mm (median) and .059 mm (largest) from stage 224's.
- 28 Dec 22:36 to 23:14 GMT, rehearsals for part B. Comparison on the cluster with saved codes standing in for new ones: stage 406's readings and bias come out again (4e-15). Training job on made-up scans, both kinds: the partner's first steps repeat; killed after a save and continued, the weights equal an unbroken run of the unchanged trainer; T1 codes don't depend on the set read, FLAIR codes do; too little time, a changed loss, a changed setting and a changed program are each refused. Two faults found and fixed first: a restart met the dying start's lock (it now waits), and code names with an underscore broke stage 406's reader.
- 28 Dec 23:40 to 29 Dec 00:33 GMT, **first set**, built by the rules as first written: 1,738 of 1,740 people placed in one step, 2 failed gate P (they use the December FLAIR); offset 1.54 mm before and .055 after over the brain, 1.33 and .049 in deep grey, nobody at 2 mm or more; G1 24 of 24, G2 passes. **But the sharpness ratio was 1.095, outside .97 to 1.03.**
- **Why, and the fix.** The raw FLAIRs are equally sharp (1.00 on 18 people). BET had set 7% (median) of the voxels inside the SynthStrip mask to 0 before that mask was drawn. The original FLAIR has real values there, so the new one was filled at the rim. With the zeros gone, the spread inside the mask is 9% smaller, and scaling by it raises every contrast by 9%. That is a second change beside the lining up. `cut422.py` sets the same tissue to 0 again. On 12 people: sharpness ratio .999, spread 1.003. Decided on scan measures only, before any training. The first set is kept as `bank_n4_192_aligned_filled`, its reports in `stage422_filled` (PC: `first_set/`). All gates and checks run again on the second set.
- 29 Dec 00:38 GMT, **whose zeros they are** (asked by the assistant; `zeros422.py`, `zeros422.txt`; 25 people, all among the 60 with the largest offsets). By the script they are the FLAIR's own: `skull_strip.sh` ran BET on each registered FLAIR alone. In the scans: FLAIR's value at the zeros is .265 of the brain's mean before and .263 after moving them with the scan, which is what `cut422.py` does; left at their old places it would be .579. Depth below the FLAIR mask's edge 1.91 mm before, 1.91 moved, 4.21 left in place. After the move they overlap the T1's zeros twice as well (.34 against .16).
- 29 Dec 01:38 GMT, **second set: every gate and check passes.** One step 1,539 people, December FLAIR 2 (1 training, 1 validation), unchanged 11; the 272 scored all in one step. G1 24 of 24, G2 passes. Offset over the brain, median 1.54 to .034 mm (90th percentile 3.94 to .068; 35% to 0% at 2 mm or more); deep grey 1.33 to .028; failures 0. Sharpness new/old .999 (.992 to 1.007); the December version .853. T1-FLAIR agreement on 2 mm spots, new people .091 to .352, training people .123 to .390; best minus worst third .194 to .046, under a third as asked.
- 29 Dec 01:40 GMT rules frozen; 01:40:49 usual contrastive and 01:40:55 autoencoder submitted; 01:51 and 01:49 gate P passes for both, every printed loss equal to the saved partner's; watcher `go_small422.sh` runs on the PC.
- 29 Dec: usual contrastive done 08:06 (23,145 s), autoencoder 13:00 (40,780 s), small matches 14:29 (22,936 s), cross-reading 14:30 (62 s), comparison 14:58. **86,923 s, 24.1 of 26 GPU hours.** Nothing was restarted. The chat was paused from about 11:19; the watcher on the PC was not. At 16:26, after `/home` had been full, all copies in `back/` have the cluster's checksums and the frozen files are intact.

## Result (29 Dec 14:58 GMT)

**CAN'T TELL.** All gates pass; stage 406's readings and bias come out again (4e-15, 2e-10); the second program agrees (2e-16).

| 253 measures, new people, both scans, seed 42 | lined up | current | difference | line |
|---|---|---|---|---|
| **mean of the three kinds (main)** | | | **-.0038 [-.0116, +.0034]** | .0122 |
| usual contrastive | .266 | .276 | -.0099 [-.0261, +.0039] | .024 |
| autoencoder | .252 | .254 | -.0024 [-.0084, +.0045] | .013 |
| 256 small matches | .333 | .332 | +.0010 [-.0055, +.0081] | .0243 |

Described only (small and large structures, bias, single scans; bias: above 0 = lined up leaves less):

| | mean of kinds | usual | autoencoder | small matches |
|---|---|---|---|---|
| T1 alone | -.004 [-.011, +.002] | -.005 [-.019, +.007] | -.005 [-.012, +.003] | -.002 [-.010, +.005] |
| FLAIR alone | -.001 [-.007, +.006] | -.007 [-.019, +.007] | +.002 [-.004, +.008] | +.004 [-.003, +.011] |
| small structures | +.001 [-.005, +.005] | -.004 [-.014, +.004] | -.001 [-.005, +.004] | +.0065 [+.0014, +.0120] |
| large structures | -.008 [-.019, +.003] | -.016 [-.039, +.005] | -.004 [-.013, +.006] | -.005 [-.014, +.005] |
| bias left, usual adjustment | | -.003 [-.008, .000] | -.001 [-.003, +.001] | +.001 [-.001, +.003] |

- Cross-reading: the old networks read lined-up scans as they read the current ones (+.001, .000, +.001). Training on lined-up scans, read lined up: -.011 [-.029, +.005], -.003 [-.009, +.005], .000 [-.006, +.007].
- The usual contrastive network's lower reading is inside what one new copy moves by luck (.012 between two runs). It is not a sign of harm.
- Small matches read small structures a little better, as forecast, and lesion load (+.033 [+.011, +.056]). The other two kinds don't, the autoencoder reads lesion load worse (-.049 [-.097, -.005]), one copy each, and these intervals leave training luck out. A lead at most.
- Stage 423 (2 mm, three copies): +.002 [-.003, +.007]. Neither spacing shows a gain.
- Limit: training moves T1 and FLAIR separately, 5.0 mm apart on average against 5.6. The same move for both is untested.
