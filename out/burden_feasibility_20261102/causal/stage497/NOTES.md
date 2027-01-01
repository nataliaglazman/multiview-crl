# Stage 497, notes: brain measures made from FLAIR in the causal graph

**Asked:** Natalia, 31 Dec 2026, 16:33 GMT: "Can we use any FLAIR derived features in the causal graph directly?"; 16:46 GMT: "What about freesurfer and flair?" "Together". Lab PC, networks and scans already on it; no training, no cluster, nothing copied, no commit.
**Where:** this folder (worktree `stage482-biomarker-graphs`, not committed). Rules: `RULES.md` (16:42:22), `RULES_together.md` (16:54:51), both frozen before any score.

**Status: READ, 31 Dec 2026, 17:05 GMT. Yes, it can be done, and the paper's comparison holds: the new network draws a better graph than the usual contrastive one with the lesion measure from FLAIR and with all measures together. All gates pass, both second programs agree.**

## Which measure from FLAIR

UC Davis's volume of white matter lesions, measured on the very FLAIR scan that we use (`new_data/UCD_WMH_07Dec2026.csv`). Lesions are what is unusually bright on FLAIR; the method also uses the T1 scan (to line up the two scans and mark the tissues), so it is made mainly, not only, from FLAIR. 920 of the 982 people have it (664 of 710 for the readers, 256 of 272 scored). It goes with FreeSurfer's T1 lesion measure: correlation .857.

## 1. The lesion node from FLAIR instead of T1 (`back/answer.txt`)

The other six nodes stay FreeSurfer's. 256 people nobody trained on, 2 mm, three copies, 400 made-up studies with known links.

| graph score (F1), both scans | lesions from T1 | lesions from FLAIR |
|---|---|---|
| measured values | .918 | .918 |
| new network, its code | .668 | **.671** |
| new network, its aligned version | .636 | .637 |
| usual contrastive network | .572 | .574 |
| autoencoder | .483 | .493 |

1. **(main) BETTER GRAPH:** new network minus usual, FLAIR lesion node: **+.097 [+.044, +.150]** (copies +.087, +.098, +.106). With the T1 lesion node in the same people +.096 [+.043, +.149]. From the FLAIR scan alone +.081 [+.033, +.130], from T1 alone +.073 [+.018, +.127].
2. **CAN'T TELL:** what T1 alone tells about the FLAIR lesion volume, new minus usual: +.052 [-.014, +.130].

No words:
- The aligned version is also ahead of the usual network: +.064 [+.008, +.119]. The usual network is ahead of the autoencoder: +.080 [+.026, +.135].
- The lesion node is not where the usual network fails: its link is found in .87 of the studies against .89 for the new network. The gain is in grey matter (.47 to .59), entorhinal thickness (.08 to .29) and frontal area (.46 to .72).
- FLAIR lesion volume read from the codes (R2, T1 / FLAIR): new .478 / .656, usual .425 / .625, autoencoder .181 / .388. As it should be, FLAIR tells more about it than T1.

## 2. FreeSurfer's measures and the FLAIR measure together: eight nodes (`back/together.txt`)

All seven FreeSurfer measures and UC Davis's lesion volume beside them.

| both scans | F1 | true links of a lesion measure: only the right one linked | only the other one | neither |
|---|---|---|---|---|
| measured values | .895 | .74 | .01 | .25 |
| new network, its code | **.596** | .43 | .04 | .53 |
| new network, its aligned version | .581 | .43 | .04 | .53 |
| usual contrastive network | .511 | .37 | .03 | .60 |
| autoencoder | .455 | .37 | .01 | .62 |

1. **(main) BETTER GRAPH:** new minus usual **+.085 [+.030, +.141]** (copies +.083, +.070, +.104); from FLAIR alone +.103 [+.052, +.155], from T1 alone +.065 [+.013, +.116].
2. **TOLD APART:** in the new network's code the right lesion measure is linked alone far more often than the wrong one: +.392 [+.277, +.506]; measured values +.722. (Expected was NOT TOLD APART.)

What it means: both kinds can stand in one graph, and the graph rarely picks the wrong lesion measure. But the two are nearly the same (.857), each explains the other away, and about half of their links are missed (.53 against .11 with one lesion measure alone). So every version scores lower than with one lesion measure (.60 against .67). **Better: the FLAIR measure instead of the T1 one, not beside it.**

No words: what the FLAIR measure says beyond the T1 one is read alike by all codes (R2 .22 to .25, both scans).

## Checks

- Gates 1 and 2 pass: earlier scores of copy 42 in all 982 people come back exactly; the two lesion measures go together (.857).
- Second programs agree: the same people and values (1e-14), F1 of the new and the usual network, three copies, exactly the same, the same words.
- Rehearsed with the lesion values given to other people: nothing is read then (R2 -.009), as it should be.

## Limits

- One measure from FLAIR. The other six are FreeSurfer's, from T1. The table names one scan a person, the T1; ADNI's public pages don't say whether UCSF's FreeSurfer 7 runs also used FLAIR for the outer edge of the cortex (the method paper is behind the login).
- 256 people instead of 272.

## What would make all nodes FLAIR's

Measuring every region again on the FLAIR scans. FreeSurfer 8 has tools for scans of any type (SynthSeg for volumes, recon-all-clinical for cortex thickness). Neither is on this PC: the installer in `/data/natalia` stopped after 0.1 of 9.5 GB. It would need a large download and some hours of computing; Natalia has not been asked for a yes yet, only told.

## Record

- The person files (`/dev/shm/stage497_private`, and the rehearsal's `/dev/shm/stage497_trial`): deleted, 17:03 and 17:05 GMT. `back/` holds group numbers only.
- Picture: `back/pictures/nodes497.png`.
