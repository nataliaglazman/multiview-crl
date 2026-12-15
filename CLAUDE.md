# multiview-crl

Multiview contrastive representation learning on paired T1/T2 brain MRI (ADNI). Learns content (shared anatomy) vs style (modality contrast) representations. PhD research code.

**Full details:** `METHODOLOGY_REPORT.md` (123KB). Read it only when you need specifics — changelog at the top captures recent design decisions.

## Current research (start here)

- Active work is the staged study in `out/burden_feasibility_20261102/`. Read its `HANDOFF.md` whole before working: goal, rules, findings, every recent stage's verdict, next steps. A stage's rules and readings are in `causal/stageN/NOTES.md`.
- Older stage verdicts are in `HANDOFF_verdicts.md`, stage-number claims in `STAGES_CLAIMED.md`, the dated log in `HANDOFF_log.md`, theory checks in `HANDOFF_checks.md`. Open them when a task needs them.
- Early stage folders are not dead: the paper rests on stages 84–97, and later stages read data from earlier ones by path. Never move or rename a `causal/stageN/` folder.
- `archive/` and `HANDOFF_archive_*.md` are hidden from searches by `.ignore`; open them by path only when tracing history.

## Layout

- `training/main_multimodal.py` — primary training entrypoint (VQ-VAE-2, InfoNCE/MoCo/BT/VICReg, Gumbel content mask, optional style quantization). ~2300 lines.
- `training/main_numerical.py` — small numerical theory-validation experiments (separate, simpler).
- `training/main_conv_synthetic.py` — encoder-only trainer (no decoder): conv or 3D ResNet-18 backbones, GAP/attention/moment global pooling or a dense (strided conv → flatten → MLP, `--conv-readout dense`) readout, InfoNCE/Barlow Twins, optional patch loss (per-position InfoNCE, size-aware with `--standardize-patch-code --patch-similarity dot` so flat regions drop out and rarely varying cells count; or `--patch-loss-type barlow_twins|vicreg`: negative-free, position-centred, statistics pooled over positions so regions alike in every subject carry ~no weight), lesion branch, fixed, learned (Gumbel) or learned-size content mask, optional in-loop label-free PC causal discovery on the content channels (`--causal-eval`, needs `--synthetic-causal`), optional one-cluster-per-batch sampling for MCL-style conditioned negatives (`--stratify-batches oracle|code`, `data/cluster_batches.py`), or overlapping anchor + nearest-neighbour batches that keep every subject eligible (`--stratify-sampler neighbourhood --stratify-neighbours N`); synthetic data, or ADNI with `--dataset-name`. Model: `models/multiview_encoder.py` (`MultiviewConvEncoder`, same 8-tuple forward as `VQVAE`).
- `training/ENCODER_POINTWISE.md` + `experiments/encoder/pointwise.yaml` — the fully local encoder: `--pointwise-loss-weight` (alignment + joint entropy on a `--content-bound sigmoid` code, pooled over (subject, position) rows, wrap-around kernel), `--interior-only`, `--global-loss-weight`, `--activation`. `models/conv_footprint.py` is its torch-free receptive-field arithmetic; `eval/encoder/encoder_receptive_field.py` measures hard and effective reach and the channel estimate.
- `training/ENCODER_VECTOR_PREDICTION.md` + `experiments/encoder/conv_mlp_burden_{nativegrid,vector_prediction,vector_quantiles}.yaml` — `--vector-prediction-weight`: each view's exported content vector, in a running population gauge, decodes the other view's foreground residual (`models/vector_prediction.py`; no spatial bypass), on a coarse grid or, with `--vector-prediction-target quantile`, as position-free quantiles of its interior cells. The YAMLs are a matched control and two arms. The doc's first section measures what each target pays for; the spatial one pays nothing for burden, so read it before quoting that arm. `eval/encoder/burden_recovery.py` scores burden from the vector, regional codes and map per view and lesion size (linear, kernel, position-free quantile probe, raw image as positive control), against each run's floor, and refuses unmatched pairs.
- `training/encoder_args.py` — that trainer's CLI without torch (`parse_args`, `cli_arguments`), so `scripts/launch.py` checks an encoder run with the trainer's own rules before submitting. Add encoder-only flags here.
- `models/patch_distribution.py` + `experiments/encoder/conv_mlp_burden_vector_patch_distribution.yaml` — experimental fourth vector-prediction arm (`--vector-prediction-target patch_distribution`): fixed 3D residual-patch projections at two pooled scales, 19 quantiles including endpoints, decoded only from exported content units. Training-only template/PCA/scaling, explicit anatomical masks, monotone reconstructed quantiles; see `training/ENCODER_VECTOR_PREDICTION.md`. Synthetic sensitivity and integration checks pass; trained lesion recovery remains unvalidated.
- `training/losses.py` — contrastive + recon losses (InfoNCE, MoCo, Barlow Twins, VICReg, patch-InfoNCE, LPIPS-based `BaselineLoss`, `cross_reconstruction_loss` for the style-swapped decode).
- `training/bt_objective.py` — builds the Barlow Twins plain/patch/GAP loss callables (arm weights, GAP overrides, per-arm correlation EMA) for training AND the gradient audit, so the two cannot drift. Change BT arm wiring here, not in `main_multimodal.py`.
- `models/vqvae.py` — hierarchical 3D VQ-VAE-2 (content/style split, Gumbel mask, style codebooks). Primary model.
- `models/encoders.py` — MLP helpers for numerical experiments.
- `models/discriminator.py` — optional 3D PatchGAN discriminator (behind `--use-gan`).
- `data/datasets.py` — `MyCustomDataset` (ADNI) + `SyntheticBrainDataset`, NIfTI loading, MONAI preprocessing, SHA-256 fingerprinted disk cache.
- `data/infinite_iterator.py` — wraps DataLoader for infinite iteration.
- `eval/` is split into subpackages by topic (`metrics`, `protocol`, `synthetic`, `causal`, `dino`, `gradients`, `lesion`, `ventricle`, `encoder`, `maps`, `diagnostics`, `adni`, `plots`, `notebooks`); see `eval/README.md` for the index and the list of removed scripts. Run CLIs as `python -m eval.<sub>.<module>`.
- `eval/metrics/evaluation.py` — `val_step`, `get_data`, `eval_step` (linear/kernel/MLP probes, R²/accuracy).
- `eval/metrics/cross_reconstruction.py`, `eval/metrics/dci.py` — disentanglement metrics.
- `eval/protocol/run_dci_compare.py` — full cross-model protocol (R²/MCC/DCI, nulls, `--floor`, CSV). The source of truth for the metric rules; other eval scripts import them from here rather than re-deriving.
- `eval/gradients/gradient_attribution.py` (CLI) + `eval/gradients/loss_gradient_audit.py` — per-term encoder gradients of the REAL training objective at a checkpoint: runs `train_step` with no optimizer and a `loss_observer`, parity-checks every batch, frozen EMA reference, each term's first-order effect on i.i.d. decoding of a factor (`--decode-factors`, default ventricle_size), optional finite steps on decoding/block-MCC vs matched random. See `eval/gradients/GRADIENT_ATTRIBUTION.md`.
- `eval/protocol/identifiability_report.py` — one-page readable R²/MCC/DCI report for a single run vs its untrained floor. Per-factor R² at each factor's assigned pooling, plus an R² ladder showing every factor at every rung (gap/stats/patch). `--per-encoder` repeats it for enc2 (own PCA, `z_style_v2` targets, own floor) plus an enc1-vs-enc2 table; the training-time `--iid-probe-every` does this automatically with `separate_encoders` (`iid_enc2_*` tags). Thin layer over the above; `--self-test` runs torch-free.
- `training/spatial_bottleneck_experiment.py` + `models/spatial_bottleneck.py` — frozen VQ content map → small vector `z` → map (label-free); `eval/protocol/spatial_bottleneck_eval.py` scores per-factor recovery from `z` against the full map, GAP, patch, same-size PCA and the untrained readout on the bottleneck's own regenerated subjects. See `training/SPATIAL_BOTTLENECK.md`.
- `eval/protocol/export_vq_bundle.py` — VQ features → the shared bundle `.npz` (the format `dinov3_embed_synthetic` writes), so VQ and DINO can be scored by one function.
- `eval/protocol/compare_bundles.py` — scores N bundles through one protocol into one table; verifies row identity, matches probe width, keeps each floor with its own bundle. `--with-graph` adds PC causal discovery per representation scored against the true SCM adjacency, with a ground-truth ceiling row; `--graph-repeats` puts a paired resampling error bar on it.
- `eval/plots/plot_compare_bundles.py` — PNG figures from `compare_bundles --out` JSON: per-factor recovery with each model's own floor, what training bought, PC recovery vs the true adjacency with resampling error bars, partial-vs-raw R². Never re-scores; each figure ships a `.csv` twin.
- `eval/plots/plot_pairing.py` — the two-arm pairing figures from the same `compare.json`: a dumbbell per factor (both arms, each with its own floor tick) and the difference alone anchored at zero, hatched where the arms' seed spreads cross. Warns when `gap` and `delta_floor` disagree on the winner. Never re-scores; CSV twins; `--self-test`.
- `eval/metrics/bundle_identity.py` — factor/generator digests that prove two bundles describe the same evaluation rows.
- `eval/dino/COMPARING_3DINO_VQVAE.md` — what the matched DINO/VQ comparison equalises and what it cannot. Read before quoting a cross-model number.
- `eval/plots/plot_identifiability.py` — PNG figures from `identifiability_report --out` JSON (one or two models). Never re-scores; each figure ships a `.csv` twin.
- `eval/causal/latent_causal_discovery.py` — PC on the content CHANNELS directly (`--reduce gap|pc1|std|max`), no supervised readout, so no label builds the graph. Labels only name nodes afterwards via one Hungarian match on `|corr|`, scored against a random-assignment null plus `--floor`/`--ceiling`. Loads VQ and encoder-only runs (`--pooling 1,1,1` = the encoder-only output vector). Torch-free `--self-test`.
- `eval/plots/plot_causal_recovery.py` — PNG figures from `run_causal_recovery`'s JSON: recovered/missed/spurious edge map, alpha sweep, per-factor partial-vs-raw R², CPDAG orientation. Never re-runs PC; each figure ships a `.csv` twin.
- `eval/plots/plot_causal_graph.py` — PNG of the ground-truth content SCM (node-link + adjacency matrix) straight from `build_content_scm`, no run or scoring involved. Each figure ships a `.csv` twin; `--self-test` runs torch-free.
- `training/finetune_dino.py` — fine-tune a DINO backbone on the paired synthetic views. `--objective {infonce,barlow,vicreg}` varies the loss; `--pairing {cross_modal,within_modality}` varies what the positive pair is (the real T1/FLAIR pair, or one modality augmented twice) — that is the axis that isolates the cross-modal pairing from training on the data at all. Cross-view retrieval diagnostics are logged for every arm and are never part of a negative-free loss.
- `eval/dino/dinov3_embed_synthetic.py` — run the synthetic views through a pretrained DINOv3 (HF `transformers`), slice 3D→2D, save embeddings + GT latents + SCM adjacency to `.npz`. `--random-init` gives the untrained floor.
- `eval/dino/dinov3_identifiability.py` — score those embeddings: per-factor R²/MCC vs permutation null, floor and voxel baselines, plus PC graph recovery via `run_causal_recovery.evaluate_arrays`. Torch-free; `--self-test`.
- `eval/notebooks/view_latents.ipynb`, `eval/notebooks/dino.ipynb` — analysis notebooks.
- `utils/config.py` — `parse_args`, `update_args`. CLI surface lives here. Datasets: ADNI, synthetic, custom only.
- `utils/checkpointing.py` — save/load/emergency checkpoints, auto-resume, architecture compat check.
- `utils/visualisation.py` — decoded-image TB logging.
- `utils/logging_setup.py` — logging config.
- `utils/utils.py` — MONAI transforms (`CreateBrainMaskd`, `ApplyBrainMaskd`), `load_data`, `TBSummaryTypes`.
- `utils/helper.py` — `HelperModule`, `get_parameter_count` (used by vqvae.py).
- `experiments/defaults.yaml` — base config (all shared flags). Experiment YAMLs override only what differs.
- `experiments/cluster/{runai,slurm}.yaml` — cluster-specific paths and job resource configs.
- `experiments/*.yaml` — per-experiment configs (main recipe: `synthetic_causal.yaml`; also `adni_real`, `synthetic_causal_frozen_encoder`, `synthetic_causal_groupnorm_control`). One-off variants go through `--set`, not new YAMLs.
- `experiments/encoder/*.yaml` — encoder-only experiments: `defaults.yaml` (model/objective) and `synthetic_defaults.yaml` (= `experiments/encoder_comparison.json`'s recipe, kept equal by a test) under `conv`, `conv_mlp`, `resnet*`, `conv_mlp_patch*`, `*_gumbel`, `conv_mlp_learned_size`, `adni*`. Tags like `conv_mlp_s{seed}` fill from the config; `_cluster:` blocks hold per-cluster settings. Run:ai scripts for them are generated into `experiments/generated/encoder/` (a test checks they are current; never edit them by hand).
- `scripts/launch.py` — reads experiment YAML, merges defaults+cluster+overrides, submits to RunAI/SLURM/local. Saves timestamped resolved config snapshot with git SHA to the run's output directory (`results/launches/<tag>/` for encoder runs). Each experiment directory's `defaults.yaml` picks the track: `experiments/` = VQ-VAE (`training.main_multimodal`), `experiments/encoder/` = encoder-only (`training.main_conv_synthetic`).
- `scripts/sweep_config.yaml` + `sweep_train.py` — W&B Bayesian sweep wrapper (handles bool flags + constraints).
- `scripts/compare_dino_objectives.sh` — end-to-end DINO objective ablation: verifies each fine-tune run's recorded objective, extracts bundles + floors, scores the content block and the full embedding separately, plots both.
- `scripts/launch_sweep.sh`, `sweep_runai.sh`, `analyze_sweep.py` — RunAI sweep launchers and analysis.
- `docker/` — CUDA 12.1 / Python 3.12 container, training scripts for RunAI cluster.
- `data/` (dir of code) vs `/data/natalia/ADNI_registered/` (actual dataset on cluster).

## Key facts

- 3D volumes, target shape `(91, 109, 91)` at 2mm isotropic.
- VQ-VAE-2 is the only encoder type in `main_multimodal`. 3 levels, content channels via learned/fixed Gumbel mask at level 0 (finest), separate style codebook per level (optional).
- `VQVAE.forward()` returns an 8-tuple; callers assume that signature.
- Persistent `.pt` cache with SHA-256 fingerprint over `(spacing, crop_margin, paths)`; NFS-safe atomic writes.
- W&B + TensorBoard logging. Contrastive diagnostics (top-1 acc, pos/neg sim) logged per level.
- Pre-commit: black/isort (flake8 disabled). `pyproject.toml` has isort config only.

## Conventions

- Imports are first-party package style (`import training.losses`, `import models.vqvae`), not relative.
- Arg parsing is centralized in `utils/config.py`; add new flags there. Encoder-only flags go in `training/encoder_args.py`; they need no launcher code (any option works with `--set`).
- When touching `VQVAE.forward` tuple, update: training loop, `visualisation.py`, eval notebook.
- Any new term added to `total_loss` in `train_step` must also go through `observe(prefix, loss, weight)` with the weight training applies; otherwise the gradient audit's parity check fails.
- Don't add docstrings/comments to code you aren't changing.

## Commands

- Launch experiment: `python scripts/launch.py experiments/<name>.yaml --cluster runai` (or `--cluster slurm`, `--cluster local`).
- Dry run (show resolved config + command): `python scripts/launch.py experiments/<name>.yaml --cluster runai --dry-run`.
- Override at launch: `python scripts/launch.py experiments/<name>.yaml --cluster runai --set lr=5e-4 train_steps=50000`.
- Encoder-only: `python scripts/launch.py experiments/encoder/conv_mlp.yaml --cluster slurm_bio --set seed=142 [--dry-run]`; locally `--cluster local --set device=mps`. Run:ai (no Python on the submit host): `bash experiments/generated/encoder/<name>.runai.sh`, or generate a variant with `--cluster runai --generate --set ...`.
- Direct train: `python -m training.main_multimodal --dataroot ... --dataset-name ADNI_stripped ...`
- Sweep: `wandb sweep scripts/sweep_config.yaml` then `./scripts/launch_sweep.sh`.
- Docker: `./docker/run_docker.sh`.
