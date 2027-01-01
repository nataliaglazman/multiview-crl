# Stage 485 — Where do anatomy and scan effects overlap?

[Rules](RULES.md) fixed at 10:26 GMT on 31 Dec 2026, before reading any new result. Natalia asked to compare anatomy and scan-specific directions and to test alignment after removing scan effects. Stage 333 original contrastive and stage 476 F agnostic, 2 mm, step 20,000, seed 42. Everything runs on the lab PC with the two checkpoints and existing repeat scans from stage 484. The encoders are frozen. No person-level outputs are written.

The five tests passed before scoring. They cover a known anatomical signal lying inside or outside the removed directions, agreement, orthogonality, variance matching, the scan layout, participant exclusion and the distance formula. The first simulated scan test accidentally used the same array for scanner and movement. The rank check rejected the duplicate direction, as intended. The corrected test uses independent arrays and checks that duplicates still fail. No rules changed.

## Reproduction

In monai_env, set WEIGHTS to the stage 476 F model_20000.pt described in [stage 484](../stage484/NOTES.md). The main script verifies both hashes and reads the local stage 439 scans. The training split supplies coordinate scales, synthetic contrast directions and the five common anatomical patterns. The repeat volunteers supply scanner and motion directions. Stage 473's nonlinear anatomy reader is refitted on each projection. All four anatomical families count equally.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c frozen.sha256
python -m unittest -v test485
python score485.py "$WEIGHTS" --jobs 8
python report485.py
```

## Follow-up planned 1 Jan 2027, 09:26 GMT, after the main results

The original network gained .0080 in alignment and lost .0361 anatomical R². The agnostic network gained .0002 and lost .0190. Both removed spaces by themselves predict anatomy. Test whether redundancy allows some recovery without using the discarded coordinates of the person being scored. Use one shared ridge regression, learned from the two scan types of the 710 training people, to predict the 11 discarded coordinates from the 501 retained ones. Add those predictions back to the retained code, using the same transformation for both views. Use a fixed penalty of .1 per row, one tenth of average training coordinate variance. No tuning, no anatomy labels, no selection between runs. This is still a rank 501 map. It cancels any perturbation lying entirely in the original 11 directions. It may improve finite-sample readout by changing the weighting of remaining signals. Expect only partial recovery.

Use the original directions with five-way volunteer exclusion again for scanner and motion shifts. On ADNI measure the fraction of discarded energy predictable without crossing views or fitting on test people, direct agreement, image contrast shift and the same nonlinear anatomical reader. Compare to intact and to zeroing the 11 directions in the same run, with the same 2,000 paired draws. Cross-check geometry by directly projecting the code matrices and alignment with a second implementation. Require the original alignment, shifts and anatomy to match the saved run within .0001. This check is exploratory and cannot change the main verdict.

## Main result

**The directions overlap.** Removing the 11 directions improved repeatability across scanners and under strong movement in both networks. Only the original contrastive network showed a clear improvement in direct T1–FLAIR alignment. Both networks lost anatomical predictive performance. Neither met the joint criterion.

[Comparison figure](comparison.png) · [Scores and paired intervals](scores.csv) · [Direction overlap](overlap.csv) · [Original results](original.json) · [Agnostic results](agnostic.json)

The main test removed the same 11 directions from each of a network's two codes. Eight came from changing scanners, one from strong movement, and two from independently altering image contrast. A direction is a weighted sum of the 512 code coordinates. None of these directions used anatomy labels. Scanner and motion tests held out entire volunteers. The 272 people scored for agreement and anatomy were unseen by the encoders and the direction fit.

### Benefits and costs

Alignment is mean correlation of corresponding coordinates across people. R² measures the share of variation predicted on held-out people. Independent anatomy uses the part of each measure left after subtracting five common patterns. Faint anatomy uses 64 prespecified harder independent measures. Intervals are paired 95% ranges from 2,000 resamples of people with fitted models fixed.

| Metric | Original, before → after | Change [95% interval] | Agnostic, before → after | Change [95% interval] |
|---|---:|---:|---:|---:|
| Direct alignment | .8191 → .8271 | +.0080 [.0058, .0103] | .6236 → .6238 | +.0002 [−.0009, .0013] |
| Cross-code linear R² | .5987 → .6190 | +.0203 [.0165, .0240] | .2306 → .2303 | −.0003 [−.0017, .0010] |
| Anatomy R², 253 measures | .2679 → .2319 | −.0361 [−.0455, −.0284] | .3218 → .3028 | −.0190 [−.0248, −.0134] |
| Independent anatomy R² | .1173 → .1046 | −.0127 [−.0157, −.0098] | .1583 → .1526 | −.0057 [−.0078, −.0037] |
| Faint anatomy R² | .0821 → .0716 | −.0105 [−.0143, −.0067] | .1230 → .1190 | −.0040 [−.0061, −.0018] |

The losses in whole anatomy occurred for all four families and in each scan alone. Agnostic T1 / FLAIR went from .3117 / .2820 to .2906 / .2636. Original T1 / FLAIR went from .2691 / .2544 to .2444 / .2282. Among the agnostic families the largest drop was for cortical thickness, −.0241. The fixed practical margins were .005 for whole and independent anatomy, .010 for faint. The small agnostic loss on faint anatomy alone is within its margin.

| Change in acquisition | Original squared shift | Agnostic squared shift |
|---|---:|---:|
| Other scanner, 20 volunteers | .1513 → .0927 (−39%) | .1785 → .1365 (−24%) |
| Strong motion on T1, 147 volunteers | .2304 → .1146 (−50%) | .2459 → .1676 (−32%) |
| Repeat on the same scanner, 9 volunteers | .0387 → .0369 | .0734 → .0735 |
| Controlled change of image contrast, 272 people | .0055 → .0023 (−58%) | .0123 → .0062 (−50%) |

Each shift is a within-person squared distance divided by the average squared distance between people after the same transformation. Training scales are fixed across models' tests. Stage 484 instead scaled coordinates on the 272. Repeating that convention reproduced its reference shifts. Both main shift reductions beat the matched control and the intact code. Predicting the imposed log power from T1 / FLAIR fell from R² .729 / .513 to .001 / −.003 in the agnostic code, and from .495 / .065 to .010 / .004 in the original. Strong reduction of this measured effect did little to close the agnostic alignment gap.

### Evidence for overlap

- **Information in the 11 directions alone.** Anatomical R² was .0723 [.0482, .0893] for agnostic and .0528 [.0309, .0657] for original. The agnostic removed directions beat the random control matched on training variance by .0343 [.0181, .0516]. For original that contrast was unresolved at +.0013 [−.0143, .0170].
- **Cost compared with random removal.** Intact, random, matched, then learned anatomy R² was .3218, .3208, .3163, .3028 in agnostic and .2679, .2678, .2503, .2319 in original. Relative to matched removal, the extra loss on whole anatomy was .0135 [.0080, .0189] and .0185 [.0099, .0275] respectively. Differences on independent and faint measures relative to matched removal were uncertain. Matched controls remove the same pooled variance on the 710 training people. On the 272 evaluation people the matched and learned losses of code variance were 3.34% and 4.24% in agnostic, 14.41% and 14.19% in original.
- **Linear associations.** The 11 directions held an estimated 10.9% of reproducible association with anatomy in agnostic and 18.8% in original. The estimates use products of corresponding code–anatomy covariances across independent groups. They are descriptive and differ from fractions of information or R². In particular, the R² of the removed and retained directions need not add to intact R².

### Alternatives checked

The [figure](comparison.png) varies the count from 3 to 19. All tested joint counts reduced whole anatomy. For the agnostic code the direct alignment gain remained below .001 throughout that sweep. Using only the motion direction gave a 31.7% reduction in strong-motion squared shift, anatomical change −.0025 [−.0037, −.0013], alignment change −.0002 [−.0004, +.0000]. It is a plausible option specifically for motion if that small loss is acceptable. Motion alone does not solve alignment. Separate projections per scan worsened agnostic alignment to .6085. Using scanner directions from the T1–FLAIR difference raised it to .6251 and cost .0100 in whole anatomy. See the two CSV tables for all variants and controls. These secondary comparisons are descriptive.

The tests target acquisition effects represented in these studies and the chosen artificial contrast change. Unequal codes can still represent useful content. Other sources of disagreement may remain. Anatomical measurements are themselves derived from scans. A lower prediction score need not mean the change destroyed the same proportion of true anatomy. One seed per model, fixed checkpoints, no evidence here about all possible directions or nonlinear separations.

## Scan type follow-up specified 1 Jan 2027, 09:32 GMT

Changing scan type is a separate question from repeating a scan under different conditions. Stage 490 in the stage482-biomarker-graphs worktree already found that the portion where T1 and FLAIR agree weakly still carries some shared content, and measured the cost of removing it. This exploratory comparison adds both measures of alignment and tests whether partial downweighting can preserve anatomy. The previous anatomy results are known. This does not change the main analysis.

1. As a direct comparison with the 11 acquisition directions, remove the first 11 directions of the T1 minus FLAIR difference on the 710 training pairs, using the same orthogonal projection on both views. This targets large differences, which could include shared content.
2. Reuse stage 490's split. The step from stage 474 finds paired linear combinations of code coordinates on the 710. In each fold use the other folds of the 272 to pick regularisation and set the cut at the first correlation below .5 after smoothing over 15 neighbours. Each test person stays out of both decisions. Project back to the original coordinates of each scan. Remove 100%, 50% or 25% of the weakly agreeing component. The last two change weighting and can be reversed. Each test code uses that scan alone. No anatomical labels enter the split.
3. Report direct correlation of the pooled, held-out coordinates, bidirectional linear prediction R², and the original nonlinear anatomical R² for whole, independent and faint measures. Use the same paired intervals and preservation margins against intact. Show all results. Expect improved alignment at an anatomical cost for full removal, smaller changes with partial reduction. An increase in alignment alone cannot establish that the omitted part was unique to one scan type.

Verify the intact results within .0001, reconstruction and fold separation, and the agnostic mean number of kept pairs within two of 236 and loss in independent anatomy within .002 of .015 from stage 490. Results and checks stay in this directory. Only groups are saved.
