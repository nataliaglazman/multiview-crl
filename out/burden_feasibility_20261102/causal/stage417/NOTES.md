# Stage 417: contrastive against autoencoder on the small ventricles in new people (no training)

Asked for by Natalia, 28 Dec 2026 20:00:09 GMT: "Yes, test it on new people", on the card "Test contrastive's lead in the small ventricles on 1,354 new people?" ("One cluster job on SABRE, EPAD, PREVENT-AD and POPPY scans with the networks you already have. No training, rules first, group results only."). That covers one cluster job.

Prepared, no result: `plan417.json`, `exports417.json` (12 networks, order as the brief), `core410.py` (stage 410's, unchanged), `job417_template.sh`, `inputs417.txt` (checksums of the cluster's files), `make_job417.sh` (writes `job417.sh` once `RULES.md` and `new417.py` are here). No job sent.

## Before the job (28 Dec 2026, no reading seen)

- **`new417.py` was changed in one line, before the job and before any number except the count of people** (1,353: SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 64), because the real GIF files hold more sections than the made-up ones: it now reads only the `<labels>` part. The coordinator agreed (20:18 GMT). As first sent: `new417_first.py`. Checked by `test_xml417.py`.
- The count was made by `count417.py`, a standard-library copy of the script's `people` step, on the login node (no numpy there). Left out: 97 in EPAD without a file, 1 in POPPY far from the others.
- Rules frozen 20:16 GMT (`RULES.md`, bd9532dd...); checksums in `FROZEN.txt`.
- Rehearsal of the whole job on 320 made-up people (`mock417.py`, `rehearse417.sh`; made-up GIF files given all sections): clean, 57 s; a second start and a restart give the same `rule.txt`. Its verdict means nothing (random weights). Folder `/data/natalia/stage417_trial`.

## The job

`burden-s417-new`, sent 28 Dec 2026 20:35:12 GMT, started 20:35:25, ended 20:40:46; the script took 242 s on a V100. All gates passed (codes equal the saved ones exactly; scaling again changes a picture by at most .0008). It is the one job Natalia's yes covers. Per-person files: none written.

## Result (`back/rule.txt`, `back/result.json`; leads recounted from the seeds)

- **Main question: CAN'T TELL**, all four comparisons. The third ventricle's own size is read from the voxels around it at .185; the rule needs .20. By the rule the sizes are then at fault, not the codes. The line is not moved.
- **Everything else the main question asks for was met** (described, not a verdict): leads over the matched autoencoder, one scan, third .195 [.156, .233], fourth .220 [.177, .262]; tuned .188 and .212; both scans .227 and .197 (tuned .202, .172); above 0 in all three studies.
- **Question 2: YES**, against both autoencoders. Covering the ventricle costs the contrastive reading of its whole size .172 (third) and .355 (fourth), the matched autoencoder's .045 and .217: .127 [.108, .147] and .138 [.110, .166] more. The other nine move by .006 or less.
- EPAD is the weak spot: neither model reads the fourth ventricle's own size there (-.02 and -.12), and that lead's interval includes 0.
- No network reads the own size of the thalamus, putamen, pallidum, hippocampus or amygdala (.03 at most).

## Limits

GIF, not FreeSurfer; nobody looked at the outlines. The third ventricle's control missed by .015. Question 2 is about the whole size, not the own size. The autoencoders also lose a good part of the fourth ventricle's reading when it is covered: they hold some of it.

By the frozen rules: main question CAN'T TELL (own size of the third ventricle read from the voxels around it .185, .20 needed); second question YES. The line is not moved and nothing is run again. The leads in own size are description only.
