# Stage 395: how far does a large public network get on its own?
Rules: RULES.md (first form RULES_first.md). Written 2026-12-28 11:13:12 GMT.
- Check passes: our sixteen regions 52 of 245 again, within 2e-09 of stage 371's saved bias.
- Cut to 512 numbers (stage 384's saved bias): SimCLR 74, VoCo 62, MAE 74, S3D 63; our regions + SimCLR 97 (runs 94, 97, 97), + VoCo 79, + a second run 52. count_cut.json.
- Drops of the mean bias with the new SimCLR beside our regions (drops395.py; repeats stage 376's published drops to 4e-16 and stage 384's own both-scans answer), families alike, both / one scan: against ours alone .048 [.042, .055] / .041 [.036, .047]; against ours + second run .044 [.039, .050] / .033 [.029, .038]. By kind: drops.json.
- 2026-12-28 11:43:05 GMT: **done: "large public networks do not close the gap either".** One job, once, 11:01:34 to 11:42:17 GMT, 40.7 core minutes, all four finished. Uncut: SimCLR 97, S3D 87, MAE 82, VoCo 71 of 245; so 62 to 97 over the eight codes, best uncut SimCLR (below 123).
  Best code: mean bias left .332 of .633 (253 measures); by kind 28/41 inside, 17/68 area, 25/68 volume, 27/68 thickness; at most .10 left: 4 of 253 (2 of the 245).
  Union over the 224 the whole-brain code does not halve: 96 with every code (paper's set: 67); the public codes alone 92.
  The public networks have one run each, ours three (middle run). Rows: rows_cut.json, rows_uncut.json; counts: count_cut.json, count_uncut.json; again: finish395.sh.
