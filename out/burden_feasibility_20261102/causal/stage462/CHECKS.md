# How to verify stage 462

The training files and scoring files have separate checksums. No earlier stage was edited for these runs. The original encoders, bank and reader stay on the cluster. The output folders are separate from other runs. The trainer in stage 420 already had independent movements and a separate random stream for the second pass. The override in train462.py changes the objective inside OwnMatches.add. The global loss still appears in the local-only logs as a diagnostic.

Run the short checks here with the project's monai_env Python.

```bash
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c train.sha256
sha256sum -c score.sha256
PYTHONPATH=../stage420:../stage415 python test_loss.py
python test_decision.py
```

For an end-to-end training test, give fixture.sh a new absolute temporary path, then pass the same path to trial.sh. The test uses 32-voxel synthetic scans and ten checkpoints over 100 updates. Its first four checkpoints fall before the first log at step 50. Only for this fixture, the check uses the first available log for them and allows a larger log difference. It checks both objectives through export. The real checkpoint interval is 2,000 steps. The standard tolerance there is .3. The test checks the code path and starts, not convergence of gradient matching in 100 updates.

The score test trial_score.sh takes a separate fresh absolute output path and reads stage 447's existing synthetic fixture on this PC. Its 300 simulated people include 80 held out. It uses the same reader and adjustment code with a synthetic reference. Both controls deliberately get the same simulated codes. Its numerical outcomes are not ADNI results. To verify the independent calculation, run `python recount.py /path/to/trial/result`. Use `python recount.py back` once the aggregate study results have arrived.

## Training and scoring records

- train462.py records the two reference losses, then the root mean square gradients of the whole-brain loss at the code and the first convolution, then those of the weighted local loss in the same order. The schedule follows the code gradients.
- The autoencoder's weight is determined on its first batch. Until that update its weight field is unset in the step-zero report. The start check uses the unweighted local and held-out losses. Training requires positive finite weights and measured ratios.
- For reconstruction the intended ratio and the ratio obtained after each correction stay in the training log. The aggregate report also gives their ratio after the first 1,000 steps. The reported local accuracy is the fraction of correct matches among 32 people.
- The scoring job requires the reference scores to reproduce before any new codes enter the reader. The 76 comparisons consist of two controls, three choices of scans, six groups of measurements and two kinds of anatomical outcomes, plus two bias comparisons per control. The decision uses only the own parts with both scans and all four families weighted equally.
- The identity check keeps the original participant order on the cluster. The shuffled control uses a fixed common permutation of both scans for seed 42. A shuffled R² at or above .03 stops scoring for inspection. This check guards against a reader bug. It cannot trigger a higher-resolution run.
