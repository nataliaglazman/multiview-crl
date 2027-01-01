# Stage 312: which model reads each brain feature better? The missing parts

Rules written 22 December 2026 at 11:54 GMT, before any code or result of this stage. Desktop session b0feb7a8, a fork of session 43e31927.
The user: "can we also do something similar for the more narrow models? like the models that are 256, 128 and 64 units wide". Asked "Want me
to run two short CPU jobs on the cluster: the loss-only check, and the missing parts of the breakdown (the 64-unit models and the 155
features)? Both only read saved codes, and I'd write the 64-unit lesion rule before looking", the user: "yes run both of those cpu jobs".
The loss-only check is stage 309.

## Question

Stage 309's notes hold a breakdown by type of feature: contrastive against autoencoder, at 512, 256 and 128 units. Two parts are missing.

1. **The 64-unit models.** Only averages were saved for them, no single features. Stage 304 saw the contrastive code lose lesion load as it
   gets narrower and asked for a written rule before anyone reads lesion load at 64 units. This is that rule.
2. **The labels that are not FreeSurfer's** (white-matter tracts, memory, diagnosis, blood and spinal-fluid markers, hippocampal subfields and
   others). They have been read with one scan only, at 512 units only. One of them, the UC Davis lesion volume, has already been read with
   both scans at 512, 256 and 128 units.

**Words used here.**
- *Contrastive code:* stage 272's R_stop at 512 units, stage 288's codes at the narrower widths, each stopped early by the same rule.
- *Autoencoder code:* stage 175's at 512 and 64 units, stage 288's at 256 and 128. The same network, trained to rebuild the scan.
- *Seeds:* every model was trained three times (seeds 42, 1, 2). A model's score is the middle one of its three.
- *New people:* people no network was trained on. FreeSurfer's measures exist for 272 of them.
- *One scan:* the feature is read from the T1 code and from the FLAIR code separately, and the two R² are averaged. *Both scans:* the two
  codes side by side. R² is the share of the differences between people that the reading explains.
- *Lesion load:* FreeSurfer's white-matter lesion volume. *Clear lead:* a difference of .05 or more in R² with its 95% interval clear of 0.

## Already known (before these rules)

Lesion load with both scans, new people (stage 304, contrastive / autoencoder): 512 units .645 / .585, 256 units .574 / .583, 128 units
.542 / .577. Against 512 units the contrastive code falls by .071 [.028, .112] and .103 [.036, .146]. Clear leads over all 253 FreeSurfer
measures, both scans, contrastive to autoencoder: 13 to 16, 15 to 15, 15 to 6. With one scan: 48 to 0, 68 to 0, 53 to 0. The other labels with
one scan at 512 units: 40 to 0. Averages over all measures at 64 units are known from stage 288. **No single feature at 64 units has been
opened.**

## Rules

| Rule | Read | Words |
|---|---|---|
| **1. Who reads lesion load better at 64 units?** | contrastive minus autoencoder, both scans, new people | +.05 or more with the 95% interval above 0: "the lead holds". −.05 or less with the interval below 0: "the lead reverses". Anything else: "no clear difference" (stage 304's words) |
| **2. Does the contrastive code keep losing lesions?** | contrastive at 64 units minus contrastive at 128 units, both scans, the same people | −.05 or less with the interval below 0: "keeps falling". Anything else: "no clear fall". The autoencoder is read the same way, as the comparison |

- Second measure for both rules: the UC Davis lesion volume. It is reported beside them and does not change the words.
- Everything else is described, with no verdict: clear leads counted by type of feature, at each width, with one scan and with both.
- About 400 features at four widths are compared, so a few clear leads will be chance. A lead counts as steady only if it is clear at every
  width.
- The people are the same at every width, so four widths are not four independent tests.

## Checks before anything is read

1. The 64-unit codes give stage 288's averages (its reader settings, one scan) within .002.
2. One-scan reads at 512 units give stage 281's saved values within .002, for a set of label groups that includes one adjusted for the PET tracer.
3. The UC Davis volume gives stage 304's saved values within .002, both scans, at 512, 256 and 128 units.
4. Every contrastive code is at its saved stopping step, every code holds the same 1,552 people in the same order, and no subject ID leaves
   the cluster.

## Expected (before any result)

- Rule 1: no clear difference (about 55%), the lead reverses (40%), the lead holds (5%). I expect about .50 against .55.
- Rule 2: keeps falling (about 45%). The autoencoder: no clear fall (75%).
- Types at 64 units with both scans: the contrastive code leads for ventricles, corpus callosum and hippocampus, the cortex is about even.
- The other labels with both scans at 512 units: the 40 to 0 shrinks to fewer than 15 clear leads for the contrastive code, and the
  autoencoder gets at most 5.

## Runs as

One CPU job on the cluster, about half an hour. It reads saved codes and trains nothing. The reader, the folds, the people and the resamples
are stage 281's and stage 304's, unchanged. Only group results come back. The 64-unit part is written first.

## What it cannot show

- The types were set by anatomy, but after the averages at the wider widths were known. The breakdown is a description, not a test.
- Good reading of a feature is not the same as a good adjustment for it in a treatment study.

## Addition, 22 December at 12:03 GMT: why do the scores change with width? (before any result of this stage)

The user, on the picture of the wider models: "from the plot it seems like any gain that the autoencoder has is lost at smaller units, and that
some features get worse while other get better at the contrastive model smaller units. can we try to explain this finidng".

**What the saved results say** (stage 304's reads, both scans, new people, each model's own score, 512 to 128 units, 95% interval over people):

| | Contrastive | Autoencoder |
|---|---|---|
| Lesions | **−.103 [−.146, −.036]** | −.008 [−.059, +.042] |
| Hippocampus, amygdala | **−.040 [−.060, −.007]** | −.014 [−.038, +.005] |
| Corpus callosum | +.011 [−.004, +.022] | **−.024 [−.045, −.005]** |
| Ventricles | +.000 [−.016, +.014] | **−.020 [−.038, −.006]** |
| Cortex volume | −.000 [−.007, +.007] | **−.016 [−.023, −.009]** |
| Cortex surface area | −.001 [−.008, +.008] | **−.018 [−.025, −.011]** |
| Cortex thickness | +.012 [+.002, +.021] | −.002 [−.011, +.005] |

So most of the contrastive code's growing leads come from the autoencoder getting worse, not from the contrastive code getting better.
Lesions are the exception: there the contrastive code itself loses. Its three runs all score lower at 128 units than any run at 512.

**The explanation to test: spare room.** The contrastive loss needs only enough patterns to match a person's two scans. Its trainer logs about
30 to 38 used directions at 512, 256, 128 and 64 units alike. So a narrower code costs it little, except for content that the loss hardly rewards and
that a wide code keeps in room it does not need. Lesions would be such content: bright on FLAIR, faint on T1. The autoencoder has to rebuild
the whole scan, so it fills the units it gets and drops small patterns, such as single cortex folds, when it gets fewer. Lesions cost it many
bright pixels, so it keeps them.

**Two checks, with what would prove it wrong.** Both use the saved codes of this stage and run in the same job.
- *Used directions:* the trainer's effective rank (the participation ratio: how many directions carry the code's variance), for every code on
  the new people. **Not a prediction:** after writing this addition I found that stage 288 had already measured a close relative of it. The
  contrastive code's ratio is 36 to 45 at 512 units, 32 to 36 at 256, 38 to 46 at 128 and 33 to 36 at 64. The autoencoder's falls with every
  halving: 39 to 43, 28 to 36, 22 to 25, 19 to 21. So this half of the explanation agrees with a result that was there before the question.
  It is repeated here only to have both models on the same people.
- *Leading patterns only:* keep each 512-unit code's leading 15, 30, 60 or 120 principal patterns (fitted on the trained-on people) and read
  again, both scans. Expected at 30: the contrastive code loses .05 or more of lesion load with the interval below 0, and less than .02 on
  average over the other types. The autoencoder loses more than the contrastive code on cortex volume and area. If the contrastive code's
  lesions survive in its leading 30, lesions do not sit in spare room and the explanation is wrong.
- Described: each model's own score by type at all four widths, with one scan and both.

These checks were chosen after seeing the wider widths, so they can support the explanation, not prove it. Lesion load is the only one of 253
measures that clearly falls in the contrastive code (.05 or more), so no general rule about which features go can be read from ADNI. Across the
253 measures, a feature that the two scans show unevenly does not fall more (rank correlation +.20, the wrong sign).

## Result, first part: 64 units (22 December, `burden-s312` started 12:06 GMT; read 12:10; its checks pass with no miss)

The second part (the 154 other labels with both scans) was still running when this was written.

| Rule | Read | Words |
|---|---|---|
| **1. Who reads lesion load better at 64 units?** | contrastive .537, autoencoder .434, **+.103 [+.013, +.175]** | **the lead holds** |
| Second measure, UC Davis volume | .371, .391, −.020 [−.087, +.047] | no clear difference |
| **2. Does the contrastive code keep losing lesions?** | 64 minus 128 units −.004 [−.081, +.045] | **no clear fall** (autoencoder −.143 [−.202, −.072]: keeps falling) |
| Second measure, UC Davis volume | contrastive −.059 [−.107, −.022], autoencoder −.075 [−.112, −.035] | both keep falling |

- **I was wrong on both.** I gave "the lead holds" 5% and expected the autoencoder to stay level.
- **Do not lean on one width.** The three training runs differ a lot: autoencoder .434, .548, .410 at 64 units and .577, .606, .424 at 128. The
  intervals are over people, not over training runs. The second lesion measure does not repeat rule 1.
- From 512 to 64 units both models lose lesion load: contrastive −.108 [−.171, −.040], autoencoder −.151 [−.218, −.074]. The contrastive code
  loses it by 256 units, the autoencoder only at 64.
- Clear leads over the 253 measures at 64 units: 20 to 2 with both scans, 54 to 0 with one. (13 to 16 and 48 to 0 at 512.)

**Why the scores change with width** (the addition above)

| | 512 | 256 | 128 | 64 |
|---|---|---|---|---|
| Used directions, contrastive (middle run) | 32 | 32 | 35 | 31 |
| Used directions, autoencoder | 36 | 27 | 22 | 17 |

| 512-unit codes cut to their leading patterns, both scans | 15 | 30 | 60 | 120 |
|---|---|---|---|---|
| Contrastive, lesion load (.645 in full) | .194 | .314 | .484 | .609 |
| Contrastive, average change of the nine other types | −.113 | −.043 | −.001 | +.001 |
| Autoencoder, lesion load (.585 in full) | .392 | .483 | .537 | .554 |
| Autoencoder, average change of the nine other types | −.092 | −.042 | −.013 | −.003 |

- **The explanation is supported, not proven.** The contrastive code's leading 60 patterns hold everything else in full, but lose .161
  [.102, .233] of lesion load. So its lesion content sits in faint patterns, which narrow codes have less room for.
- Part of the expectation failed: at 30 patterns the other types lose .04 on average, not under .02. They are whole at 60. At 30 the two models
  lose the same on cortex volume (−.037, −.038). At 60 the autoencoder loses more (−.014 against −.002).
- **Own scores, 512 to 64 units, both scans:** averaged over the nine other types (without the three tiny vessels and chiasm measures) the
  contrastive code changes by −.003 and the autoencoder by −.022. So the contrastive code's growing leads are the autoencoder falling. The one
  small real rise is cortex thickness, +.013 [+.003, +.026].

Pictures: `out/contrastive_vs_autoencoder.png`, `out/what_each_model_loses.png` (`plots312.py`).

## Result, second part: the 155 labels that are not FreeSurfer's (job done 12:27 GMT, read 12:30; all checks pass with no miss)

| Clear leads, contrastive to autoencoder | 512 | 256 | 128 | 64 |
|---|---|---|---|---|
| Both scans, of 155 labels | **7 to 6** | 8 to 2 | 7 to 1 | 10 to 2 |
| One scan | 40 to 0 (stage 281) | 40 to 0 | 37 to 0 | 30 to 0 |

- Expected at 512 with both scans: fewer than 15 for the contrastive code (right, 7) and at most 5 for the autoencoder (it has 6).
- At 512 with both scans, the contrastive leads are 5 measures of white-matter tracts, daily function (FAQ .27, .19) and Trails B (.19, .14). All 6 autoencoder
  leads are tract measures (such as the internal capsule).
- With both scans at 512, no hippocampal subfield, blood or PET marker, risk factor or prognosis label has a clear lead either way.
- So the finding is the one from FreeSurfer: a clear lead with one scan, and little between the models with both scans side by side. Stage 314 tests whether that is
  partly the way the two scans are joined.
