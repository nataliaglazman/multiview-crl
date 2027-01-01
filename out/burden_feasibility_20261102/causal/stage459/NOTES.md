# Stage 459: match different parts of the brain, straight-line version, no training

Rules: `RULES.md` (frozen 29 Dec 2026, 22:42:23 GMT; addition 22:46 GMT, before any result). Programs: `wbpairs.py`, `run_adni.py` (the project's assistant's, md5 in `frozen.md5`). Asked: Natalia, 29 Dec 2026, 22:11 GMT, "If it passes don't ask me run it". Processor of the lab PC only: no training, graphics card, cluster or commit. **Verdict: NO EDGE** (below).

## The pack

`/data/natalia/stage459_pack/` (T1, FLAIR, places, meta; no participant IDs, but one row a person: it stays on this PC). Kept until the assistant says otherwise; `/data/natalia/stage459_work/` holds the prepared 2 mm scans and lists with participant IDs and stays here too.

- **People: 1,541 of the bank's 1,552** (1,114 training, 176 of the 177 no network saw, 251 other). Left out: 6 without head size, 5 with more than a tenth of the mask missing in a scan. All four judged markers: 611. Counts: `pack.txt`.
- **Scans prepared again on this PC** from its own copy, with the study's `adni_bank.py` (N4, 2 mm). The people and their order equal the cluster bank's by checksum. The voxels were not compared with the cluster's.
- **Markers, cognition, visit:** the study's readers on the PC's tables (checksums equal where the study's scripts give one). The counts come out as stage 434's to 456's: 1,129, 613, 177.
- **Places: 39,994** at 3 mm (1,080 mL; inside both scans' masks in 95% of people). 60,000 to 95,000 had been expected.
- **Head size:** FreeSurfer's; for 59 people UC Davis's intracranial volume on FreeSurfer's scale (correlation of the logs .84). My choice.
- **Scanner group:** site + maker, model and field strength of the nearest visit in UC Davis's table; for 107 people site + scan protocol. 191 groups, median 4 people.
- **One check changed after it failed:** the mean T1 against its mirror image gave .934 at the grid's centre plane (.95 wanted). The heads' midline is 1 mm beside that plane; there it is .985 (other axes at most .476 with the same freedom). Only the check changed, not the scans. First output: `pack_first.txt`.
- Age against the brightness of the ventricle area: r = -.20, right sign, weak.

## Left out

Part "nets" (described only): the saved networks' codes are on the cluster, one row a person, and are not copied here without Natalia's own OK.

## Verdict (words of the frozen rules, given by the project's assistant; added 30 Dec 2026, 00:41 GMT)

- **AN EDGE ON ADNI: no.** Different parts .034 [.018, .047]; the best two-step autoencoder and the best factor analysis .040; differences -.006 [-.013, +.001] and -.005 [-.013, +.003].
- **BETTER THAN TODAY'S MATCH: yes, just.** +.011 [+.002, +.021]; the line was .010.
- **So: NO EDGE.** All gates pass.
- **MATCHING AGAINST COMPRESSION: no.** +.004 [-.002, +.009] over the usual autoencoder, +.004 [-.002, +.010] over the equally loud one. The assistant names this a rule added on 29 Dec, 23:43 GMT. That addition never reached this session and isn't in `RULES.md`; it came here after the results, so it is not a rule frozen in this folder.
- **Described only:** with few numbers different parts finds a made-up whole-brain effect first (even 0.5%: .84 with 4 numbers, every rival about 0; uneven 1%: .77 with 8 numbers, rivals .19 at most). With 16 or 32 numbers on the real markers most autoencoders read more. For real links with 177 people it finds 46%, the two plain autoencoders 64%, the two-step ones 45 to 65%.

## Gates, all pass

- Made-up even effect of 1%, 8 numbers: different parts .916 (at least .50), shuffled .001 (below .01).
- Shuffled markers, 8 numbers: -.003 to -.001 (between -.02 and .01).
- Age from 8 numbers: best .439 (at least .30).
- Links without a cause, 8 numbers: 2.7 to 3.1%, with covariates out 2.7 to 3.2% (2 to 4%).

## Results (one run each, 30 Dec 2026, 00:28 to 00:40 GMT; full logs in `out/`)

**Judged: R2 in new people, mean of NfL, p-tau217, Abeta42/40, cognition, 8 numbers; lead of different parts.**

| | R2 [range] | lead of different parts [range] |
|---|---|---|
| autoencoder, two steps, 8 per part | .040 [.022, .055] | -.006 [-.013, .001] |
| factor analysis, 8 per part | .040 [.022, .055] | -.005 [-.013, .003] |
| autoencoder, two steps, 16 | .037 [.021, .050] | -.003 [-.008, .003] |
| autoencoder, two steps, 32 | .035 [.018, .049] | -.001 [-.005, .004] |
| factor analysis, 16 | .035 [.018, .049] | -.001 [-.007, .007] |
| **different parts** | **.034 [.018, .047]** | |
| autoencoder, two steps, 64 | .032 [.016, .044] | +.002 [.000, .005] |
| autoencoder | .030 [.015, .043] | +.004 [-.002, .009] |
| autoencoder, equally loud parts | .030 [.015, .043] | +.004 [-.002, .010] |
| draw the other part | .026 [.011, .037] | +.008 [.000, .016] |
| today's match | .022 [.009, .033] | +.011 [.002, .021] |
| same part (described) | .013 [.003, .020] | +.021 [.010, .032] |

**Described only.**
- 32 numbers: both autoencoders, all two-step autoencoders and today's match read more than different parts (.051 to .060 against .043, ranges beside 0). All 128 patterns: .071.
- Abeta42/40 is read at about 0 by every method, so the mean of four rests on the other three.
- Made-up links, 177 people, each method at its best number (picked afterwards): different parts 53% (2 numbers), two-step autoencoder with 64 per part 50% (2 or 4), today's match 28% (16).
- Real links, the same way: two-step autoencoder with 8 per part 65%, both autoencoders 64%, different parts 46%.
- **The 177 of the links part are not the 177 no network saw:** they are 20 draws from the 432 people with all four markers and measures. The draws overlap.

## Mistake

While reading a build log I printed two excluded people's IDs into my own session output. They are in no note, report or project file.

## Added 30 Dec 2026, 06:27 GMT, after the verdict: why it is level with the autoencoder

Natalia asked, 30 Dec, 06:26 GMT, whether this can be improved. Looked at without reading any marker (seed 0, five folds): "different parts" picks 64 patterns per part, the most allowed, in every fold and at every size. Its code shares .99 of its spread with the two-step autoencoder of 64 per part at 4 numbers, .88 at 8, .80 at 16, .69 at 32 (new people). So it is nearly the same code. Idea, not run: 8 patterns per part, which was the best setting for the two-step autoencoder at 8 to 32 numbers. It comes from these results, so a gain on these people would be a lead only.

**Folders deleted 30 Dec 2026, 07:09 GMT**, with Natalia's yes on a card (07:08 GMT): `/data/natalia/stage459_pack/` and `/data/natalia/stage459_work/` (scan copies and ID lists); the lines above that call them kept are out of date. To make them again (about 2 hours): `adni_bank.py` with `--qc-only` into `qc`, then in full into `bank_n4_96` (data `ADNI_stripped_masks`, labels `nmpevqvae/labels_cleaned_3class.csv`, n4, 2 mm, 96; free its workers from the pinned processors), `adni_anchors.py table` into `anchors.csv`, then `people459.py` and `pack459.py`. The check scripts are in `checks/`; the build logs, without the lines that name a person, in `build_logs/`. The changed match was not run on ADNI: the assistant found no edge on open scans and closed the idea.
