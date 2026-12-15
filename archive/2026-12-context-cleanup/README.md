# Context cleanup, 15 Dec 2026

Moved here so that agents' searches stop returning them (`archive/` is listed in the root `.ignore`). Nothing was
deleted; every item keeps its contents and git history (`git log --follow`).

- `out/`: early pilot outputs (Sep to Nov 2026) that no script, config or doc in the repo referred to. Pilots that
  are referenced (`regional_pilot_20261028`, `xpred_pilot_20261028`, `vector_prediction_pilot_20261102`,
  `pointwise_pilot_20261102`, `residual_heads_auxiliary_pilot_20261103`, `patch_alignment_screen_20260927`,
  `burden_twin_20261102`) stay in `out/`. The three `*_provenance.json` files were untracked.
- `root/`: loose files from the repo root that nothing referred to: `merge.ipynb`, `run_dino_new.sh`,
  `dino_training.sh`, `lesion_contrast_nifti/`, the arXiv style template and its zip, and `noise_sigma` (an empty
  file, likely from a mistyped shell redirect).
