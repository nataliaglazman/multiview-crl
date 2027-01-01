# Stage 401 · Small features in paired simulated brains

[Rules](RULES.md) saved at 15:14:31 GMT on 28 December 2026, before training or reading. [Training code hashes](trained.sha256) saved before the run. No real scans, remote machines or changes to the study's production trainers.

## What ran

[brains401.py](brains401.py) crops the existing synthetic bank and adds the six signals with a one-voxel soft edge. Equal contrast means equal strength distributions before the soft edge and voxel sampling. A two-voxel signal can have a lower peak after sampling. The independent signals are the same in both scans up to sign. Positions vary by less than half a voxel per axis within each run.

[train401.py](train401.py) uses a compact version of the study's 3D encoder. Same code width, paired initial weights, batches, learning rate and number of updates across the three methods. Compute and training-only parameters differ. One trained network per scan type. The autoencoder uses its own scan as its target. The usual contrastive term matches the two codes. [detail401.py](detail401.py) adds local matching through those same codes. Broad anatomy is represented by four standardized principal component scores per scan type. The targets are patch means minus the mean of the surrounding 3×3×3 grid of patches including the centre, with the broad patterns regressed out. Sample with replacement from selected locations. The contrastive score for a candidate is the negative squared distance from a predicted scalar to that person's standardized local target. No signal label or known signal centre enters this task.

## Checks

Before full training, five tests on artificial inputs passed. They check the generator, paired starts and batches, opposite-view loss against direct indexing, neighbour selection, and nonzero gradients through both the first and final encoder layers. Four more tests check the scoring and decision on constructed examples. One example initially failed because its first scan would have averaged .667 against .700, below the required lead. The constructed value was corrected before scoring. The decision rule and scorer were unchanged.

At 15:20 GMT before reading any scores, added a descriptive check of whether the auxiliary targets contain the small signals. For each target, sum squared correlations with the two planted strengths at a given size on training subjects. Average using the sampling probabilities, equally over scales, views and runs. Also check how often a sampled target has squared correlation ≥ .25 with either signal of that size. Use the labels only for this diagnostic. Recompute targets on CPU. No change to the decision, training or choice of settings.

## Result · 28 Dec 2026, 15:23 GMT

**The added task passed both comparisons.** All 18 losses fell. The raw checks scored at least .988 in each size and scan. The highest mean with shuffled test labels was −.004. A separate scikit-learn implementation reproduced all 240 scores from the codes within 1e−12. See [results](result.txt), [each run](scores.csv), [training losses](losses.csv) and [recount](audit.txt).

The metric is test R², the fraction of variation explained on 1,000 held-out simulated subjects. Take the lower of T1 and FLAIR in each run, then the mean over the six runs.

| Signal diameter | Untrained | Autoencoder | Plain contrastive | With local matching |
|---|---:|---:|---:|---:|
| 2 voxels | .007 | −.007 | .072 | .577 |
| 4 voxels | .218 | .037 | .970 | .976 |
| 6 voxels | .414 | .668 | .978 | .974 |

![Scores across matched runs](size.png)

On two-voxel signals the new method beat each comparison in six of six, +.584 over the autoencoder and +.505 over plain contrastive. The descriptive 95% intervals from resampling paired runs are [.396, .773] and [.342, .692]. New scores for T1 / FLAIR averaged .645 / .621. The weaker scan varied from .198 to .914 across runs. The lead over the autoencoder was .278 greater at two voxels than at six. It peaked at four, where plain contrastive already did well.

The broad anatomy checks favour the autoencoder. Brain / ventricle R² was .931 / .941 for reconstruction, .646 / .572 for plain matching, .709 / .737 for local matching. The diagnostic found that 8.1% of sampled targets correlated strongly with at least one two-voxel strength, 22.1% with a four-voxel strength and 28.2% with a six-voxel strength. These are training associations. They do not isolate which part of the new task mattered.

The same 2,000 training and 1,000 test backgrounds recur. The planted signals are easy to see with known positions, present in both scans, and nearly fixed in location. The result concerns how much of that signal the code retained in this compact, aligned simulation. It leaves weaker signals, varying locations, full scans and real anatomy open.

## Repeat

From this directory with the project's monai_env environment and the original synthetic bank in place. The training script refuses to overwrite existing runs. Use a fresh output folder for a new repeat.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
sha256sum -c rules.sha256 trained.sha256 scored.sha256
python -m unittest test401 test_score401
python train401.py --device cuda --out repeat/runs
python score401.py --root repeat
python audit401.py --root repeat
(cd repeat && python ../plot401.py)
```

Local RTX 3090, PyTorch 2.6.0+cu124. Run files contain simulated codes, target labels, losses and pairing hashes. No trained weights are needed for scoring. CUDA runs may differ slightly across executions.
