# Stage 410: stretch a structure in real scans, watch the code (no training)

Asked for by Natalia, 28 Dec 2026 17:53:54 GMT: "Yes, on real brain measures", on the card "Try the check on real brain measures in ADNI scans next?" ("About ten structures stretched slightly in scans no network saw (only for this check, never in training), then compared with FreeSurfer. One cluster job, about an hour; group results only."). That covers one forward-only cluster job: no training, commit or push. Number claimed 28 Dec 2026 17:55 GMT. Rules: `RULES.md`. **Read 28 Dec 2026 19:42 GMT: DOES NOT HOLD** (r .699, .70 needed). That job was the one Natalia's yes covers.

## The read-only look (28 Dec 2026, 17:55 to 18:05 GMT; headers, column names and counts only)

- Networks: stage 333's contrastive and stage 344's autoencoder, 2 mm, 512 numbers, seeds 42, 1, 2, step 20,000 (`adni/runs/`); stage 353's tuned autoencoder beside them. Untrained starts: `causal/stage355/pilot355.py start`, not `load_ae_run(trained=False)`.
- People no network trained on: 431; 272 have the FreeSurfer measures (255 matched by the T1's image ID, 17 by date), 208 of those also have a label map in the bank's space (`ADNI_synthseg_segs_mni`, native-scan labels moved rigidly; visit not checked, overlap with the brain not checked here).
- Not in the maps: corpus callosum, white matter lesions. Group maps: `causal/stage156/crops.py`.
- Stretching: `causal/stage252/reach252.py` has a random smooth field; one aimed at a structure is new. A stretched scan must be scaled again (mean 0, SD 1 inside the brain).
- Waiting for the coordinator's rules. No job.

## Rehearsal folder (28 Dec 2026, 18:24 GMT)

`rehearsal` → `/data/natalia/stage410_trial/checkout`, 2.4 GB, made by `make_rehearsal410.sh` (`world410.py`, `nets410.py`) in 12 minutes on processors: 430 made-up people, 276 label maps, 263 with measures (113 new), nine networks with random weights and their exported codes, in the cluster's file layout. Codes exported by the real `export228.py`.

## The script was mended before any run on real data (28 Dec 2026, told to the coordinator 19:06 GMT)

`people.npz` holds scaled measures (log, head size taken out, mean 0, SD 1), not volumes. `adni410.py` as sent took their logs and would have stopped. The coordinator's extra look found it; I changed `Sizes` to read raw volumes from `freesurfer.csv`, and added a check that they reproduce `people.npz` in the training people (they do, to 1.4e-12 of a spread). `adni410_first.py` is the script as sent; `RULES.md` and `core410.py` are unchanged. Checksums: `FROZEN.txt`.

## The job

`burden-s410-check`, sent 19:05:20, waited for a card until 19:38:52, ended 19:40:54; the script took 93 s. The forecast was written and fingerprinted (41671532...) at 19:40:46, before the reading. Every gate passed (`back/check.log`). Single people's codes stay on the cluster in `adni/stage410/`.

## Result (`back/rule.txt`, `back/result.json`; recounted from the saved group numbers, `recount.txt`)

- **DOES NOT HOLD.** Over 40 points r .6988 [.562, .789], .70 needed. The other conditions pass: average gap .077 (.10 allowed, .127 for a flat guess), shuffle chance under .0001, 4 readable structures (2 needed).
- Contrastive r .65, gap .109; autoencoder r .88, gap .045.
- The forecast is too high for the lateral ventricles (contrastive T1 .84 against .49) and misses the third and fourth ventricles in the contrastive codes (T1 .03 against .39, .12 against .45).
- Six of the 11 points read at .10 or more were forecast below it; no false alarm.
- The six deep structures (thalamus, caudate, putamen, pallidum, hippocampus, amygdala): forecast .00, read at most .003, in every trained code.
- The forecast orders structures no better than how strongly the picture changes (.69 against .68).

Additions after the result, no verdict: without the lateral ventricles r .78, gap .061; fluid spaces alone r .62; against the own part before the other structures are taken out r .64, gap .159.

## Limits

- .699 is a miss by .001 with a wide interval: it is not evidence that the check is useless, and the line is not moved.
- Much of the agreement is 24 points where both are about zero.
- Why the third and fourth ventricles are missed was not tested. One possible reason: real people with a larger ventricle also differ around it, and the stretch changes the one structure only.
- One reader (straight lines), 272 people, ventricles are the only structures read.
