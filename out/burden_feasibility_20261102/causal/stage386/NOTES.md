# Stage 386: a smarter way to combine the 16 region codes. Does it give contrastive an edge over the 16 region autoencoders? (saved codes, no training)

The user, 28 Dec 2026 06:08 GMT: "What about an interesting way to combine the 16 parcels to find some edge over the 16 autoencoders?" The project's assistant wrote the brief and the rules.

**STATUS, 28 Dec 2026: DONE. Read 09:10 GMT, all gates pass, the second program agrees (6.9e-14). A smarter joining gives contrastive no edge: it helped the autoencoder more, and the gap shrank.**
Rules: `RULES.md`, frozen before any code (`frozen_at.txt`); sha256 4652983a7c06150e352cd07743d275386812eb197c9561a84579bf8add1e8753.

## Result (group level; `out/rule.txt` has every number)
R2 over 253 FreeSurfer measures, the four kinds of measure alike, scored on the 272 held-out people. Contrastive = mean of three copies, autoencoder = one copy.

**Choosing (inside the 710):** both models chose W1 side: one ridge penalty per region, T1 and FLAIR numbers side by side (.3044 and .3077).

| both scans | contrastive | autoencoder | gap | the rules' words |
|---|---|---|---|---|
| W0, today's joining | .314 (.317, .315, .310) | .298 | +.016 [+.006, +.027] | EDGE |
| W1, chosen | .322 (.324, .323, .318) | .313 | +.009 [-.001, +.021] | CANNOT TELL |
| change | +.008 [+.005, +.010] | +.014 [+.010, +.018] | **-.007 [-.010, -.003]** | **COMBINING NARROWED THE GAP** |

- The edge with today's joining is not new (stage 371 had it with the curved reader).
- One scan (described, no verdict): gap +.030 [+.022, +.040] with W0, +.030 [+.022, +.041] with W1, change -.000 [-.003, +.003].
- By kind, both scans, W0 to W1 gap (described): volumes inside the brain +.041 to +.028 [+.012, +.045]; area -.006 to -.013 [-.027, +.005]; cortical volume +.010 to +.000 [-.014, +.015]; thickness +.018 to +.021 [+.001, +.043].

**WHERE (naming the right region, 156 measures, 701 people), group rule plain, right / completely wrong:**

| scan | contrastive, seeds 42, 1, 2 | autoencoder | gap in right | gap in completely wrong |
|---|---|---|---|---|
| T1 (the verdict) | 105/31, 113/20, 116/23 | 124/16 | -12.7 [-23.3, -1.7] | +8.7 [-0.0, +17.0] |
| FLAIR (rules: no verdict) | 123/16, 114/25, 117/25 | 97/30 | +21.0 [+8.0, +34.0] | -8.0 [-16.3, +1.3] |

- **Verdict: NO EDGE THAT COUNTS.** On T1 the autoencoder names the right region more often.
- Beside it, T1: the sensitive version CANNOT TELL; stage 320's rule NO EDGE THAT COUNTS.
- FLAIR goes the other way, but the rules gave it no verdict before scoring, and the sensitive version shows no clear lead (+3.7 [-9.0, +16.7]). A lead to test, not a finding.

**Against what was expected:** "no clear change" was given 75%; the change was a narrowing.

## Departures and limits
- No departure after a real score was seen. The one change to the code, W4's fix below, came before; neither model chose W4.
- One autoencoder copy, so its own run-to-run luck is not in any interval.
- The 272 people have been used by many stages, and the 710 used for choosing are the people the networks were trained on.
- Twelve candidates were tried per model. The readers are not refitted in each draw. WHERE's intervals resample measures, not people.
- This is reading of measures, not bias in an effect estimate.

## Known before
Stage 371 already saved the gap with today's (curved) reader, both scans: three copies .318, .316, .311 against .299; seed 42 against 42 +.020 [+.010, +.032]. So the rules' word "edge" can come out without the new ways doing anything. **What answers the user is the change in the gap.**

## Checks, made-up people only
- `test386.txt`: each way wins in the world built for it: one region matters (W1 .758, W2 .773, W0 .714), only what both scans show matters (W3 .736, W0 .632), curved (W5 .028, W0 -.003: small). Nothing to read, or people shuffled: every way below 0.
- `test_recount386.py`: both programs give the same R2 for all six ways and both inputs within 2e-13 (W4 and W5 in `test_recount386.txt`; W0 to W3 in the run before it).
- `trial386.log`: the job script itself, start to end, on a made-up cluster folder: all gates pass, the recount agrees (4.7e-15). Its numbers mean nothing about ADNI. There the made-up "stage 371" averages come from the same reader, so the repeat is only truly tested on the cluster.

## Changed after the rules, before any score
- **W4 with fewer people than numbers** (454 against 512 in the choosing): the last directions have an arbitrary basis, and the two programs differed by up to .008 on a measure. Directions beyond what the people can show now get agreement 0, in both programs. Found on made-up people.
  This came after the rehearsal had started, so the rehearsal ran without it; the comparison of the two programs ran with it.

## The job (`job386.sh`, submitted once by `go386.sh APPROVED`)
The user chose "Run the CPU job", 28 Dec 08:43 GMT. `burden-s386`, 16 cores, no GPU, ran 08:45 to 09:10 GMT without a restart. It wrote the choice and its checksum before the 272 were scored; only group results came back (`out/`). The per-person codes stayed on the cluster.
