# Code clean-up, 1 Jan 2027

22 modules that no other code, test, doc, config or study stage referred to, moved here with their paths kept.
Nothing was changed inside them. To bring one back: `git mv archive/2027-01-code-cleanup/PATH PATH`.

- `eval/adni/channel_probe.py`: Per-channel linear probes for disease and modality prediction.
- `eval/diagnostics/checkpoint_forensics.py`: Post-hoc training-dynamics forensics from checkpoints alone — no forward pass, no data, no GPU.
- `eval/diagnostics/factor_vs_nuisance_probe.py`: Does the representation encode the LABELLED factors, or the nuisance shared content?
- `eval/diagnostics/inspect_checkpoint_arch.py`: Derive the architecture a VQ-VAE checkpoint was trained with, straight from its keys.
- `eval/diagnostics/style_leak_by_position.py`: Does the CONTENT representation leak per-view STYLE, and at which coverage stratum?
- `eval/diagnostics/view_offset_probe.py`: Is the content block's view leak a per-view CONSTANT offset — the one thing BT cannot see?
- `eval/gradients/loss_breakdown.py`: Show what the optimiser ACTUALLY receives from every loss term, over training.
- `eval/lesion/lesion_alignment_report.py`: One readable page from a ``lesion_alignment`` output directory.
- `eval/lesion/lesion_channel_probe.py`: Which content channel carries the lesion, and does the probe agree?
- `eval/lesion/lesion_visibility.py`: Is the lesion visible in the IMAGE, and how does that depend on resolution?
- `eval/maps/plot_rf_vs_resolution.py`: Draw the measured receptive field of an EDGE feature position on real volumes.
- `eval/plots/plot_local_vs_global.py`: Figure: are content latents identified *locally* (spatially) or as a *global channel feature*?
- `eval/plots/visualize_gap_pool_masks.py`: Render learned ``--bt-gap-pool per_channel`` masks from a checkpoint.
- `eval/synthetic/export_synthetic_nifti.py`: Write a sample of synthetic training volumes to NIfTI for inspection.
- `eval/synthetic/preview_generator.py`: Render the synthetic generator to PNG so a config change can be SEEN, not just measured.
- `eval/ventricle/central_ventricle_probe.py`: Does the model localize ventricle_size at the ventricle's actual location (centre)?
- `eval/ventricle/flair_ventricle_signal.py`: Controlled FLAIR/T1 renderer audit, no checkpoint or training changes.
- `probe/site_sharing_sweep.py`: When during training did the decoder stop being locally invertible?
- `scripts/register_segs_to_mni.py`: Rigidly register MUSE segmentations into MNI space before SynthSeg synthesis.
- `scripts/smoke_patch_contrastive.py`: CPU smoke test for the patch-contrastive path (incl. --patch-foreground-mask).
- `scripts/test_synthseg_on_adni.py`: Visual test of the SynthSeg pipeline on real ADNI MUSE segmentations.
- `scripts/test_synthseg_pipeline.py`: Integration test for the SynthSeg generation pipeline.
