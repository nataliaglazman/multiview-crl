# Stage 461 reproduction

Run from this folder using the repository's monai_env Python. The small networks run locally on the CPU. Regenerating the simulation replaces this stage's derived arrays, scores and plots. No command contacts the cluster.

```bash
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/stage461cache MPLCONFIGDIR=/tmp/stage461mpl
sha256sum -c rules.sha256
python anatomy.py
python followup.py
python breadth.py
python simulate.py 4
python score.py 8
python summarize.py
python geometry.py
python linear.py
python plots.py
python transfer_plot.py
python verify.py
```

- [A and B](RULES.md) were written before the analysis, with [settings](SETTINGS.md) before training. [ADNI follow-up](FOLLOWUP.md) was written after the decomposition. [Geometry](GEOMETRY.md) was added while training, before network scores. [Linear check](LINEAR.md) was added after early scores. These are separate exploratory checks. The original plan and failed primary comparison stand.
- [anatomy.py](anatomy.py) uses saved group draws from [420](../stage420/AFTER.md), [427](../stage427/RESULTS.md) and [447](../stage447/RESULTS.md). All six reported differences and intervals must reappear within .0002. The first column of each resampling array is the observed score. Within each report the other columns are paired across methods. We use the original seed resampling rules. [followup.py](followup.py) checks the published 253-measure tables at 1 and 2 mm, analyses bias and tests the difference between T1 and FLAIR gains. Its external comparison needs the completed, recounted group reports from [460](../stage460/NOTES.md) in that stage's back folder.
- In [anatomy.csv](anatomy.csv) C and A are the two plain models. Cross and within denote the contrastive model's local targets, localAE the reconstruction model with local targets. Plain, local and withinLead are the corresponding differences. Cgain and Again are gains over plain using the cross-scan contrastive model and local autoencoder. Change is Cgain minus Again. Whole is the family-weighted average over whole measures, all the family-weighted average over residuals, faint the mean over 64 residuals. Extra is the gain over the average of single-scan scores. The individual family rows contain whole measures.
- [simulate.py](simulate.py) reads only the saved synthetic bank bank_causal_nofield_fixedpos_s302a. Features are fitted on 2,000 training people. The 1,000 test images are transformed with those parameters. No target enters the optimisation. For each seed the program checks matching hashes of initial parameters, first and final batches and perturbed inputs. The history samples the gradient norm ratio and the cosine between gradients every 25 steps. Masks, perturbations and people are paired across runs. 416 of the 512 input features per scan varied on training people. The augmentation adds noise on all 512.
- [score.py](score.py) verifies test target order against the stored synthetic factors and uses [wide413.read](../stage413/wide413.py) on each result. The reader concatenates the two scans for the joint score and treats them as one block. It standardises, clips outliers, and uses five outer folds of kernel ridge regression with three inner folds for the tuning settings. The representation is fixed throughout. The tests evaluate the mean over eight equally weighted independent inputs. Three seeds cannot give a reliable sampling distribution over networks. [summarize.py](summarize.py) reports each paired difference. [geometry.py](geometry.py) computes the agreement of centred pairwise similarities after removing self-pairs. [linear.py](linear.py) fits each equal-width control on training people only.
- In [scores.csv](scores.csv), C means global contrastive, A reconstruction and L local alone. Cross uses the other scan type for the local answer, within uses an independently perturbed copy of the same type. Suffix 1 or 13 gives the target ratio of local to global gradient norms. The value 0 in the seed column denotes a control independent of neural initialisation. Read [means.csv](means.csv), [comparisons.csv](comparisons.csv) and [linear.csv](linear.csv) alongside the raw results.
