"""The real self-supervised objective, end to end, with no labels in training (except the --supervise diagnostic).

Stage 353's copy of stage 301's (74919e5963e4; rules in causal/stage353/NOTES.md), with one option, off by default:
  --lr  the learning rate, in place of the recipe's 1e-4. At 1e-4 it trains exactly as stage 301's does (check_copy353.py).

Stage 404's copy of stage 353's (87efbcb4e239; rules in causal/stage404/RULES.md), with two changes, off by default:
  --batch-size  the number of people a step, in place of the recipe's 32. Left out, or at 32, it trains exactly as stage 353's does
                (check_copy404.py). The held-out loss and "top-1@" are then taken at that size too.
  --tau         (the option above) is allowed with --backbone ae. Left out, or at 0.1, it trains exactly as stage 353's does.

Stage 442's copy of stage 404's (0b6b681387e7), with these options, all off by default; left out, it trains exactly as stage 404's (check442.py):
  --continue-from FILE  start from a saved network of the same kind: its encoders and running statistics and, with --recon-only, its decoders and
                its rebuilding weight. The file holds no optimiser, so the optimiser starts fresh at the learning rate (as the recipe always does: it
                has no warm-up). The draws of people, shifts and disturbances are new ones, not those of the network's first training.
  --scanner-batches TABLE  with --code-batches: every batch comes from one scanner group. An anchor person is drawn as before (so a group comes up
                as often as it has people), and the look-alikes are the nearest people within the anchor's group.
  --move        made-up head movement (move442.py), drawn for every scan by itself, before the shifts and turns.
  --look strong the scanner's look, stage 266's four kinds at its strong setting (disturb442.py), drawn for every scan by itself, after --move.
                With --recon-only the scan to rebuild is the one before the disturbances (and the shifts).
  --same-code W with --recon-only and a disturbance: W x (mean squared difference of the codes of two separately disturbed versions) / (variance of
                the codes in the batch), averaged over T1 and FLAIR as the rebuilding loss is, added to the loss. auto: W = SAME_SHARE x the saved
                network's rebuilding loss on undisturbed training people, summed over T1 and FLAIR.

Stage 202's copy of stage 201's copy of the cluster's warm.py (69506dc92387, stage 131's): --imix and --linear-head
(stage 201) and --tau-cycle (stage 202) added, all off by default; with them off it trains as the original does (rules in
causal/stage201/NOTES.md and causal/stage202/NOTES.md; check_copy.py compares them).

Stage 222's copy of stage 205's (74ad37258a12; rules in causal/stage222/NOTES.md), with two flags, both off by default:

  --recon-only  arm A: reconstruction is the only loss. Each view's exported code rebuilds its own clean scan through
                stage 144's decoder (stage 206's term, weight 1); the global InfoNCE is computed for the log only and
                trains nothing. Needs --predict-weight 0. Each evaluation also logs the held-out reconstruction loss.
  --backbone ae arm E: each view's backbone, TailCode and head are replaced by stage 157's train_ae.py encoder: four
                stride-2 convolutions (16, 32, 64, 64 channels, GELU), flatten and one linear map to the code's units,
                one network per view, both starting from the same weights (as train_ae.py and widen_input do). No
                gauge, no tails, no head: the linear map's outputs are the code. Needs --pool tail (for the code path),
                --predict-weight 0, --patch-weight 0, InfoNCE and none of the other options.

Stage 228's copy of stage 222's (1ce1815b5411; rules in causal/stage228/NOTES.md): --recon-only is also accepted with
--backbone ae (arm P: the autoencoder's encoder trained by reconstruction alone on C's pipeline). Nothing else changes;
without that combination it trains as stage 222's copy does.

Stage 267's copy of stage 228's (9a37181e57fe; rules in causal/stage267/NOTES.md), with three flags, all off by default;
with all three off it trains as stage 228's copy does (check_copy267.py compares them). Each needs --backbone ae.

  --vicreg      arm V: the training loss is VICReg (vicreg267.py: Bardes et al. 2022, coefficients 25 / 25 / 1) on the
                two views' codes as the encoder outputs them, in place of the InfoNCE. The InfoNCE is still computed on
                each training batch, without gradient, and logged; evaluations are unchanged.
  --shared-encoder  arm W: the FLAIR network is the T1 network (one module, so one set of weights; each step's gradient
                is the sum of both views'). Both start from the weights E512's two networks start from.
  --cut-residual  arm R: the input is the scan alone, and the network starts from E512's untrained two-channel weights
                with the residual channel's removed from the first convolution (its step-0 codes are E512's untrained
                codes with the residual set to zero). Needs no --residual.

Stage 301's copy of stage 267's (cee2a4d38d02; rules in causal/stage301/NOTES.md), with one option, off by default;
with it off it trains as stage 267's copy does.

  --resume-every N  every N steps write resume.pt in the run folder: the whole training state (networks and their
                train/eval flags, optimisers, whitening, every random-number stream, the batch sampler's place, the
                running loss sums and the evaluation history). A run folder that holds a resume.pt from the same
                arguments, trainer and GPU type is continued from it as the same computation as an unbroken run; one
                from another trainer or GPU type is refused (exit code 3). resume.pt is deleted after DONE. Not with
                --queue or --remainder-units.

The pilot control's recipe and objective (global + patch InfoNCE, neighbourhood batches, recipe lr and clip), with:

  --pool gap    the recipe's global code: GAP -> head. Through T.training_objective, unchanged. The matched control.
  --pool tail   the global code reads GAP plus normative tail means (TailCode). The patch term is unchanged.
  --pool regional_tail  TailCode with averages over a 2x2x2 grid and the same normative tail means.
  --pool gapnorm  GAP through TailCode's BatchNorm gauge and head, no tails: separates the tails from the gauge.
  --residual    each view's input gains a second channel, its normative residual (residual_bank.py, no labels).
  --queue N     the global InfoNCE also takes N earlier subjects as negatives, from a momentum encoder (MoCo-style),
                so the loss keeps paying after the batch of 32 is told apart. The patch term is unchanged.
  --gauge running  TailCode's gauge standardizes with running statistics in training as at test. The default BatchNorm
                uses each batch's own statistics in training and running ones at test, which differ when batches are
                neighbourhoods; the momentum encoder then also differs from the online one.
  --decorrelate W  adds W times a Barlow Twins term on the 14-unit code: each unit should correlate fully between the
                two views and not with the other units, so the loss keeps paying until every unit carries its own shared
                signal, where InfoNCE stops once the batch is told apart. Needs --pool tail or gapnorm.
  --group-dropout P  in a fraction P of steps the head sees TailCode's GAP features with the tails zeroed, in another P
                the tails with the GAP zeroed (after the gauge, both views alike), so the code has to tell subjects apart
                from either group alone. Needs --pool tail and no queue.
  --jitter V, --rotate D  each training image, every subject and view separately, is shifted up to V voxels and
                rotated up to D degrees about each axis, its residual channel with it, so the views cannot be matched
                voxel for voxel.
  --shared-jitter  with --jitter or --rotate, one transform per subject that moves both views alike: a training subject
                still never looks the same twice, but its two views stay matched voxel for voxel. Separates the two
                things independent jitter does.
  --patch-weight W  the patch InfoNCE's weight in place of the recipe's 1.0; at 0 the patch term is not computed. The
                patch term pairs the two views cell by cell on the 16^3 grid, so --jitter also misaligns it; this
                separates the two.
  --contrastive-loss-type barlow_twins  replace global InfoNCE with Barlow Twins on the exported code. Needs
                --patch-weight 0.
  --content-units N  the code is the first N outputs of TailCode's head in place of the recipe's 14, the head widened
                to N + 4 and the backbone and its init unchanged, so the code has room for more factors. Needs
                TailCode pooling and --patch-weight 0, since the backbone's own head is not widened.
  --remainder-units K  K more code units after the main ones (the recipe's 14, or --content-units), trained only by a
                second InfoNCE each step, on a batch of an anchor and its nearest training subjects on the main units'
                current code (no labels). They gain only by telling apart subjects the main units cannot, so they are
                paid for what the views share beyond the main code, which InfoNCE stops paying for once the batch is
                told apart (a conditional InfoNCE, as in Sordoni et al. 2021's decomposed estimator). The main units
                keep the uniform batches. --remainder-neighbours M (default 31, the tightest a batch of 32 allows) sizes
                the neighbourhoods, --remainder-every N (default 500) rebuilds them, --remainder-weight W (default 1)
                weighs the term. That batch has its own sampler and augmentation draws and leaves the running statistics
                alone, so the main batches, their augmentation and the statistics follow a run without the option.
                --remainder-space gap builds the neighbourhoods on both views' backbone GAP in place of the main
                units: everything the backbone holds is then matched, not only what the main units kept (stage 23's
                main units dropped brain size, so its remainder units learned that). Needs --pool tail or gapnorm,
                --patch-weight 0, --uniform and InfoNCE.
  --critic-weights main|remainder|both  one learnable weight per code unit inside the cosine of the main InfoNCE, of the
                remainder term or of both, shared by the two views and starting at 1, so step 0 is the recipe's loss.
                The equal-weight cosine makes a unit whose views agree poorly a cost; with weights it can count for
                less. The weights' overall size cancels in the cosine, so they only move importance between units.
                --critic-lr sets their learning rate (default 1e-3, their own AdamW group without weight decay). The
                weights are logged at each eval. Needs TailCode pooling and InfoNCE, and none of --queue,
                --hard-negatives, --half-views or --supervise; remainder and both need --remainder-units.
  --supervise volume  a diagnostic, never the method: in place of the global InfoNCE, each view's code units are read
                by their own linear map and regressed (MSE) on the rendered lesion volume, standardized on the training
                subjects, so the recipe's backbone, pool and head are trained with labels along the code's own path,
                with the same input, jitter and batches. precision_audit.py then gives the most precise volume reading
                this architecture reaches: the ceiling for any label-free objective. The InfoNCE is logged, not
                trained. Needs TailCode pooling, --patch-weight 0 and InfoNCE, and none of --queue, --hard-negatives,
                --decorrelate, --half-views or --remainder-units.
  --predict-weight W  adds W times a cross-view prediction term, stages 30 and 32's frozen-backbone term trained end to
                end: each view's code units, standardized over the batch as for the InfoNCE, predict through their own
                linear map the other view's backbone GAP. The targets come with no gradient from a momentum copy of the
                backbone on the unjittered images, whitened by running statistics (each feature standardized, then the
                inverse square root of the correlation matrix plus a ridge), so every shared direction counts alike.
                Unlike the InfoNCE, an error the code leaves keeps costing after the batch is told apart. The copy keeps
                the backbone from making its own targets easy to predict. --predict-momentum M (default 0.996) is the
                copy's momentum, --predict-ridge R (default 0.1) the whitening's ridge; the maps are used only in
                training. Each eval logs how many directions the targets spread over. Needs TailCode pooling and InfoNCE,
                and neither --queue nor --supervise.
  --predict-hidden H  each view's map becomes the linear map plus a one-hidden-layer MLP of width H (GELU) on the same
                code, its output layer starting at zero, so the first step equals the linear map's. A linear map from N
                units predicts at most N directions of the other view's GAP, which spreads the shared latents over more
                than that; through the MLP a code that holds the latents in any invertible form predicts all of them.
                Needs --predict-weight. Default 0: the linear map alone.
  --predict-target grid|quantile  what the momentum copy's backbone map is summarized into for prediction, in place of
                its GAP (the default, gap): grid, its averages over the eight octants (a coarse map, 8 x channels);
                quantile, each channel's PREDICT_QUANTILES over the interior cells (how much is abnormal and not where,
                5 x channels). Needs --predict-weight.
  --predict-batches uniform  draw a separate uniform subject batch for prediction, through the same backbone, pool
                and content units. Its online inputs get independent jitter; its targets use the unjittered images.
                The contrastive batches alone update the pool's running statistics. Both passes still use their own
                batch normalization, with one optimizer and teacher update per step. Default same: reuse the
                contrastive batch. Needs prediction, the batch gauge and no patch loss, half views, remainder units,
                group dropout or shared jitter.
  --harmonic-weight W  adds W times a non-linear redundancy penalty on the content units, aimed at harmonics: bent
                copies of factors the code already holds, which narrow codes keep in place of weak factors (HANDOFF
                items 26-27 and 46). Predictability minimisation (Schmidhuber 1992) restricted to what a linear map
                misses. Each view's code is whitened by its running mean and covariance, so no direction is linearly
                predictable from the others, and read in eight fixed orthonormal bases (the units and seven random
                rotations), so a bent copy cannot escape by rotating away from the units. In each basis a critic
                predicts every coordinate from the others through a linear map and through that map plus a one-
                hidden-layer MLP (--harmonic-hidden H, default 64), trained alongside on the detached code by its own
                optimizer (--harmonic-lr, default 1e-3). The penalty is how much the MLP beats the linear map, per
                coordinate, basis and view, floored at zero. It is computed on a separate uniform batch, as
                --predict-batches uniform draws one (the same batch when both are on): a neighbourhood batch hardly
                varies in the factors a harmonic bends. Needs TailCode pooling, the batch gauge, InfoNCE and no patch
                loss, queue, supervision, half views, remainder units, group dropout or shared jitter.
  --tau T       the global InfoNCE's temperature in place of the recipe's (0.1, reference/flags.txt), the term multiplied
                by T over the recipe's so its gradient keeps the recipe's scale against the other terms (SupCon's
                convention): the loss changes its shape, not its weight. Expanded in 1/T, the InfoNCE is alignment, a
                centring term and an isotropy term on the code's second moment. Full uniformity on the sphere, which
                pays a code to bend its strongest factor into a second direction (HANDOFF item 46), enters only at
                higher orders, so a higher T leaves mostly the terms a straight code meets. The logged global term is
                the InfoNCE at T, unscaled. Needs TailCode pooling, InfoNCE and --patch-weight 0, and none of --queue,
                --supervise, --hard-negatives, --entropy-units, --critic-weights, --half-views or --remainder-units.
  --tau-cycle P the global InfoNCE's temperature cycles on Kukleva et al.'s (ICLR 2023) cosine schedule: at step s it
                is TAU_MAX + (recipe's - TAU_MAX) (1 - cos(2 pi (s - 1) / P)) / 2, from 1.0 (TAU_MAX) at the first step
                down to the recipe's 0.1 half a period later and back, P steps per cycle (stage 202). As --tau, the term
                is multiplied by the step's temperature over the recipe's. Evaluations use the recipe's temperature.
                The step's temperature is logged as "tau". Same requirements as --tau, and not with --tau, --imix or
                --projector.
  --projector H the global InfoNCE reads the content units through one head shared by both views instead of directly:
                each view's code in its own running population gauge (mean and second moment over training batches,
                momentum .01), then a linear map that starts as the identity plus a one-hidden-layer MLP of width H
                (GELU) whose output layer starts at zero, at the code's width; the loss standardizes that output over
                the batch and takes cosines as it does the code's, so at the first step it equals the recipe's. The head
                can bend factors and weight units after the code, so the code need not spend units on curves for the
                InfoNCE (HANDOFF item 56); at the code's width, code and head are one matched-width encoder. Evals and
                exports read the code, never the head; each eval logs how linearly the code determines the head's
                output. The trained term is logged as "projected"; "global" is the recipe's InfoNCE on the code itself,
                not trained. Needs TailCode pooling, InfoNCE and --patch-weight 0, and none of --queue, --supervise,
                --hard-negatives, --entropy-units, --critic-weights, --half-views, --remainder-units, --tau or
                --harmonic-weight.
  --seed S     replicate seed, by the recipe's rule: model init S, batch order S + 10000, uniform batches S and
                augmentation S + 1. The default is the recipe's 42, so --seed 42 repeats the default run.
  --real        a bank with no latents (adni_bank.py: ADNI, --t1key t1). Training is unchanged; each eval reads only
                images, on the validation subjects (the test split stays unread) and as many training subjects:
                cross-view top-1 among all of them and in random sets of 32, the train - validation top-1 gap
                (memorisation), the held-out loss in batches of 32, each view's effective rank, the matching units'
                cross-view r, the backbone GAP's top-1, and eval.adni.encoder_modality_gap's modality probes. The step-0
                eval is the untrained floor. Needs --uniform or --code-batches, and not --supervise. With TailCode the
                evals add readouts that each change one way the evaluated code differs from the loss's (gauge
                statistics, jitter; gauge_readouts). --init-run RUN/model.pt with 0 steps evaluates a finished run.
  --keep-checkpoints  keep each eval's checkpoint as model_STEP.pt beside model.pt.
  --imix        i-Mix (Lee et al. 2021) on the global InfoNCE (stage 201). Each step, after the jitter, one view of the
                batch is mixed, T1 on odd steps and FLAIR on even ones: subject i's scan becomes lam times its own plus
                1 - lam times subject partner[i]'s, both channels, with one lam per step from Beta(1, 1) and partner a
                random permutation of the batch, from their own random stream (seed + 5), so batches and jitter draw
                as without the flag. The mixed scans go through their view's encoder and TailCode with the batch's own
                statistics, without updating its running ones. The trained global term is the InfoNCE between the
                mixed codes and the other view's clean codes, standardized and at the recipe's temperature as the
                recipe's, with soft targets: lam on the subject itself and 1 - lam on its partner, in both directions.
                At lam = 1 it is the recipe's loss. The clean pass keeps the prediction term and TailCode's statistics;
                its InfoNCE is logged as "global", not trained, and the trained term as "imix". Needs TailCode pooling,
                InfoNCE, --patch-weight 0 and --predict-batches same, and none of --queue, --supervise,
                --hard-negatives, --entropy-units, --critic-weights, --half-views, --remainder-units, --tau,
                --projector, --decorrelate, --group-dropout or --harmonic-weight.
  --linear-head  TailCode's head is one linear map from the pooled vector to its outputs, in place of the recipe's
                two-layer MLP (hidden 100, LeakyReLU) (stage 201). A linear head's state loads into a TailCode built
                with the MLP head (as code_audit.load_run builds it), which swaps in the linear map first. Needs
                TailCode pooling and no --init-run.
  INIT          cold, or start both backbones from a sup.py checkpoint.

Batches: by default an anchor and 31 of its 50 nearest training subjects on the six anatomy factors (the recipe's
oracle neighbourhoods, which use anatomy labels). --uniform draws 32 distinct subjects uniformly. --code-batches K
rebuilds the neighbourhoods every K steps on the current model's own code, both views, with no labels; each rebuild
logs how far its neighbourhoods match anatomy, lesion position and burden (labels there only score).

Each eval scores, on fresh test subjects, 5-fold ridge of volume and the anatomy latents from the 14-unit code, from
the backbone GAP, and for --pool tail from the pooled vector before the head. Labels only ever score.

    python warm.py BANK OUT INIT|cold STEPS EVERY [--pool gap|tail|regional_tail|gapnorm] [--gauge batch|running]
        [--residual]
        [--t1key t1_00] [--uniform | --code-batches K] [--queue N] [--decorrelate W] [--group-dropout P]
        [--jitter V] [--rotate D] [--shared-jitter] [--patch-weight W] [--content-units N] [--seed S]
        [--remainder-units K [--remainder-neighbours M] [--remainder-every N] [--remainder-weight W]
         [--remainder-space main|gap]] [--critic-weights main|remainder|both [--critic-lr LR]] [--supervise volume]
        [--predict-weight W [--predict-momentum M] [--predict-ridge R] [--predict-hidden H]
         [--predict-batches same|uniform]] [--harmonic-weight W [--harmonic-hidden H] [--harmonic-lr LR]]
        [--tau T | --tau-cycle P] [--projector H] [--imix] [--linear-head]
"""

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import batch_price
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

import data.cluster_batches as cb
import training.encoder_args as encoder_args
import training.main_conv_synthetic as T

# The copy lives in stage201/ (cluster) or causal/stage201/ (PC): the recipe's flags come from the nearest folder up that
# holds reference/flags.txt, the original's own folder.
HERE = next(p for p in Path(__file__).resolve().parents if (p / "reference" / "flags.txt").exists())
ANATOMY = [0, 1, 5, 6, 7, 8]
FACTORS = {0: "brain", 1: "ventricle", 5: "thickness", 6: "temporal", 7: "lr", 8: "sulcal"}
OFF_DIAGONAL = 1 / 13  # 1 / (units - 1): the off-diagonal sum weighs about as much as the diagonal


def resume_gpu(device):
    """Stage 301: the GPU type a resume must match (the CUDA device's name), or the device type off CUDA."""
    device = torch.device(device)
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type


def trainer_sha():
    """Stage 301: this file's sha256 (12 characters), so a resume continues only under the trainer that began it."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_args():
    flags = (HERE / "reference" / "flags.txt").read_text().split()
    args = encoder_args.parse_args(flags + ["--vector-prediction-weight", "0"])
    args.cache = False
    return args


def ridge(x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        pred = cross_val_predict(pipe, x, y, cv=KFold(5, shuffle=True, random_state=0))
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def interior_cells(root, occupancy=0.9):
    """Cells of the 16^3 map whose mean brain occupancy over training subjects reaches ``occupancy``."""
    sample = np.asarray(np.load(f"{root}/train_flair.npy", mmap_mode="r")[:300]) != 0
    cells = F.avg_pool3d(torch.from_numpy(sample.astype(np.float32))[:, None], 4)[:, 0].mean(0)
    return (cells >= occupancy).flatten().numpy()


class RunningGauge(nn.Module):
    """Per-feature standardization by a running mean and SD, updated only in training and applied the same way in
    training and at test. The spread is about the running mean, as in TailCode, so it is the population's spread even
    when a batch is a neighbourhood."""

    def __init__(self, width, momentum=0.01):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))
        self.register_buffer("started", torch.zeros((), dtype=torch.bool))
        self.momentum = momentum

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                if not self.started:
                    self.mean.copy_(x.mean(0))
                    self.var.copy_(x.var(0, unbiased=False))
                    self.started.fill_(True)
                else:
                    self.mean += self.momentum * (x.mean(0) - self.mean)
                    self.var += self.momentum * ((x - self.mean).square().mean(0) - self.var)
        return (x - self.mean) / (self.var + 1e-5).sqrt()


class ReconDecoder(nn.Module):
    """--recon-weight (stage 206): stage 144's 2 mm autoencoder's decoder, unchanged, fed one view's exported code: a
    linear map to 64 x (edge / 16)^3, then four stride-2 transposed convolutions with GELU, to one channel at the edge."""

    def __init__(self, units, edge):
        super().__init__()
        if edge % 16:
            raise ValueError(f"--recon-weight needs an edge divisible by 16, got {edge}")
        c = edge // 16
        self.net = nn.Sequential(
            nn.Linear(units, 64 * c**3), nn.GELU(), nn.Unflatten(1, (64, c, c, c)),
            nn.ConvTranspose3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, code):
        return self.net(code)


@torch.no_grad()
def heldout_recon(model, pool, recon, bank, units, device, batch=32):
    """--recon-only: stage 120's loss of each view's code rebuilding its clean scan, averaged over the views and over
    ``bank``'s subjects, everything in evaluation mode (the code as exported, with running statistics)."""
    states = [(m, m.training) for m in (model, pool, recon)]
    for m, _ in states:
        m.eval()
    total = 0.0
    try:
        for start in range(0, len(bank), batch):
            x = bank.images(np.arange(start, min(start + batch, len(bank))), device)
            b = len(x) // 2
            code = pool(model._encode(x, 2, None))[:, :units]
            total += sum(
                float(recon_loss(recon[v](code[v * b : (v + 1) * b]), x[v * b : (v + 1) * b, :1])) for v in range(2)
            ) / 2 * b
    finally:
        for m, flag in states:
            m.train(flag)
    return total / len(bank)


def recon_loss(rebuilt, x):
    """Stage 120's loss: squared error weighted 1.1 inside the brain and 0.1 outside, averaged within subject."""
    weight = (x != 0).to(x.dtype) + 0.1
    return (((rebuilt - x).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)).mean()


TAIL_CHANNELS = 64  # TailCode's default map channels; stage 205's export sets it for a scaled backbone


class FlatEncoder(nn.Module):
    """--backbone ae (stage 222 E): stage 157's train_ae.py encoder, its layers unchanged, on ``channels`` input
    channels: four stride-2 convolutions down to (edge / 16)^3 cells, flatten, one linear map to ``units``. The code is
    returned as a (B, units, 1, 1, 1) map so the trainer's map-based code path carries it unchanged."""

    def __init__(self, channels, edge, units):
        super().__init__()
        if edge % 16:
            raise ValueError(f"--backbone ae needs an edge divisible by 16, got {edge}")
        cells = edge // 16
        self.net = nn.Sequential(
            nn.Conv3d(channels, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(16, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(32, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * cells**3, units),
        )

    def forward(self, x):
        return self.net(x)[:, :, None, None, None]


class IdentityGauge(nn.Module):
    """--backbone ae: no gauge. The buffers only let the trainer's readouts and adni_width's export store and recompute
    statistics as they do for TailCode; nothing reads them, so every gauge readout is the code itself."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))

    def forward(self, x):
        return x


class FlatCode(nn.Module):
    """--backbone ae: TailCode's interface over FlatEncoder's (B, units, 1, 1, 1) maps. The pooled vector is the code;
    the head is the identity."""

    def __init__(self, units):
        super().__init__()
        self.units = self.main = units
        self.thresholds = ()
        self.drop = None
        self.register_buffer("keep", torch.ones(1, dtype=torch.bool))
        self.gauges = nn.ModuleList(IdentityGauge(units) for _ in range(2))
        self.head = nn.Identity()

    def pooled(self, h):
        return [self.pooled_view(part, view) for view, part in enumerate(h.chunk(2))]

    def ungauged(self, part, view, visible=None, update=True):
        if visible is not None:
            raise ValueError("--backbone ae does not pool part of a view")
        return part.flatten(1)

    def pooled_view(self, part, view, visible=None, update=True):
        return self.ungauged(part, view, visible, update)

    def forward(self, h):
        return torch.cat(self.pooled(h), 0)


def ae_arm(model, model_seed, channels, edge, units):
    """--backbone ae: put FlatEncoder in place of ``model``'s two backbones, both views from the same start (seeded by
    ``model_seed``, without moving the global random state), and return its FlatCode."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        model.encoder = FlatEncoder(channels, edge, units)
    model.encoder_v1 = copy.deepcopy(model.encoder)
    return FlatCode(units)


def cut_residual_channel(model):
    """--cut-residual (stage 267 R): both views' first convolution keeps only the scan channel's weights and its bias,
    so the network is the two-channel one with the residual input set to zero. The global random state is unmoved."""
    first = model.encoder.net[0]
    if first.in_channels != 2:
        raise ValueError(f"--cut-residual cuts a two-channel start, got {first.in_channels} channels")
    with torch.random.fork_rng(devices=[]):
        cut = nn.Conv3d(1, first.out_channels, first.kernel_size, first.stride, first.padding)
    with torch.no_grad():
        cut.weight.copy_(first.weight[:, :1])
        cut.bias.copy_(first.bias)
    model.encoder.net[0] = cut
    model.encoder_v1 = copy.deepcopy(model.encoder)


def load_ae_run(run, device, trained=True):
    """code_audit.load_run for a --backbone ae run: (report, model, pool, residual, step)."""
    report = json.loads((Path(run) / "report.json").read_text())
    a = report["args"]
    args = run_args()
    seed = args.model_seed if a.get("seed", "None") == "None" else int(a["seed"])
    torch.manual_seed(seed)
    model = T.build_encoder(args)
    residual = a.get("residual") == "True"
    edge = int(np.load(f"{a['bank']}/train_{a['t1key']}.npy", mmap_mode="r").shape[-1])
    pool = ae_arm(model, seed, 2 if residual else 1, edge, int(a["content_units"]))
    state = torch.load(Path(run) / "model.pt", map_location="cpu") if trained else {"step": 0}
    if trained:
        model.load_state_dict(state["model"])
        pool.load_state_dict(state["pool"])
    return report, model.to(device).eval(), pool.to(device).eval(), residual, int(state["step"])


class TailCode(nn.Module):
    """The global code from whole-map or regional averages plus normative tail means.

    Each channel at each interior cell is z-scored by running statistics of that position and view, which need no
    labels; the spread is about the running mean, because a neighbourhood batch shares its anatomy. Per channel the
    pool adds the mean over interior cells of ReLU(z - t) and ReLU(-z - t) at t = 2, 3, 4, log-compressed, so a cell
    in its normal range contributes exactly nothing and the loss's gradient reaches rare cells directly. Nothing here
    knows about lesions, and every factor goes through this one route.

    ``thresholds=()`` keeps only the GAP and the BatchNorm gauge: the control that separates the tails from the gauge.
    ``gauge="running"`` replaces the BatchNorm gauge with RunningGauge, so the head sees one normalization in training
    and at test. ``drop`` ("gap" or "tails"), set per step by the training loop, zeroes that group after the gauge, in
    training only.
    """

    THRESHOLDS = (2.0, 3.0, 4.0)
    REGIONAL_GRID = (2, 2, 2)

    def __init__(
        self,
        keep,
        channels=None,
        latent=18,
        momentum=0.01,
        thresholds=THRESHOLDS,
        gauge="batch",
        units=14,
        regional=False,
        linear_head=False,
        dropout=0.0,
    ):
        super().__init__()
        channels = TAIL_CHANNELS if channels is None else channels  # stage 205: the map's channels; 64 in the recipe
        if gauge not in ("batch", "running"):
            raise ValueError(f"gauge must be batch or running, got {gauge!r}")
        self.units = units  # the code is the head's first ``units`` outputs; the rest are unused style units
        self.register_buffer("keep", torch.from_numpy(keep))
        cells = int(keep.sum())
        self.register_buffer("mean", torch.zeros(2, channels, cells))
        self.register_buffer("var", torch.ones(2, channels, cells))
        self.register_buffer("started", torch.zeros(2, dtype=torch.bool))
        self.momentum = momentum
        self.thresholds = tuple(thresholds)
        self.regional = regional
        self.average_width = channels * (int(np.prod(self.REGIONAL_GRID)) if regional else 1)
        self.drop = None
        width = self.average_width + channels * 2 * len(self.thresholds)
        if gauge == "batch":
            self.gauges = nn.ModuleList(nn.BatchNorm1d(width, affine=False) for _ in range(2))
        else:
            self.gauges = nn.ModuleList(RunningGauge(width, momentum) for _ in range(2))
        if linear_head:  # --linear-head (stage 201)
            self.head = nn.Linear(width, latent)
        elif dropout:  # --head-dropout (stage 205 D): the Linear layers keep their state keys (head.0, head.2)
            self.head = nn.Sequential(nn.Linear(width, 100), nn.Sequential(nn.LeakyReLU(), nn.Dropout(dropout)),
                                      nn.Linear(100, latent))
        else:
            self.head = nn.Sequential(nn.Linear(width, 100), nn.LeakyReLU(), nn.Linear(100, latent))
        self.input_dropout = nn.Dropout(dropout) if dropout else None

    def load_state_dict(self, state_dict, *args, **kwargs):
        """A linear head's state (--linear-head) first swaps a linear map in for the MLP, so code that builds TailCode
        with the recipe's head (code_audit.load_run) loads either."""
        if "head.weight" in state_dict and not isinstance(self.head, nn.Linear):
            weight = state_dict["head.weight"]
            self.head = nn.Linear(weight.shape[1], weight.shape[0]).to(self.keep.device)
        return super().load_state_dict(state_dict, *args, **kwargs)

    def pooled(self, h):
        """Per view, the gauged pooled vector of (2B, C, D, H, W) view-major maps."""
        return [self.pooled_view(part, view) for view, part in enumerate(h.chunk(2))]

    def pooled_view(self, part, view, visible=None, update=True):
        """The gauged pooled vector of one view's (B, C, D, H, W) maps, with that view's statistics and gauge.

        ``visible`` (B, D, H, W) bool, for an image that shows part of the volume, pools over those cells only (the
        tails over those that are also interior). ``update=False`` leaves the view's running statistics alone and, in
        training, gauges with the batch's own statistics without storing them."""
        features = self.ungauged(part, view, visible, update)
        if self.training and not update:
            gauged = F.batch_norm(features, None, None, training=True, eps=self.gauges[view].eps)
        else:
            gauged = self.gauges[view](features)
        if self.training and getattr(self, "input_dropout", None) is not None:
            gauged = self.input_dropout(gauged)
        if self.training and self.drop:
            kept = torch.ones(gauged.shape[1], device=gauged.device)
            kept[: self.average_width] = float(self.drop != "gap")
            kept[self.average_width :] = float(self.drop != "tails")
            gauged = gauged * kept
        return gauged

    def ungauged(self, part, view, visible=None, update=True):
        """The pooled vector of one view's maps before the gauge: averages, then tails. Arguments as ``pooled_view``."""
        if visible is not None and self.regional:
            raise ValueError("Half-view pooling requires --pool tail or gapnorm")
        rows = part.flatten(2)[:, :, self.keep]
        if self.training and update:
            with torch.no_grad():
                if not self.started[view]:
                    self.mean[view] = rows.mean(0)
                    self.var[view] = rows.var(0, unbiased=False)
                    self.started[view] = True
                else:
                    self.mean[view] += self.momentum * (rows.mean(0) - self.mean[view])
                    self.var[view] += self.momentum * ((rows - self.mean[view]).square().mean(0) - self.var[view])
        z = (rows - self.mean[view]) / (self.var[view].sqrt() + 1e-6)
        if visible is None:
            average = (
                F.adaptive_avg_pool3d(part, self.REGIONAL_GRID).flatten(1) if self.regional else part.mean((2, 3, 4))
            )
            parts = [average]
            for t in self.thresholds:
                parts += [torch.log1p(100 * F.relu(z - t).mean(2)), torch.log1p(100 * F.relu(-z - t).mean(2))]
        else:
            seen = visible.flatten(1).to(part.dtype)[:, None]
            inside = seen[:, :, self.keep]
            parts = [(part.flatten(2) * seen).sum(2) / seen.sum(2).clamp_min(1)]
            for t in self.thresholds:
                for tail in (F.relu(z - t), F.relu(-z - t)):
                    parts.append(torch.log1p(100 * (tail * inside).sum(2) / inside.sum(2).clamp_min(1)))
        return torch.cat(parts, 1)

    def forward(self, h):
        return torch.cat([self.head(part) for part in self.pooled(h)], 0)


class CriticWeights(nn.Module):
    """--critic-weights: one positive weight per code unit, the softplus of a parameter that starts where it is 1."""

    def __init__(self, units):
        super().__init__()
        self.theta = nn.Parameter(torch.full((units,), float(np.log(np.expm1(1.0)))))

    def forward(self):
        return F.softplus(self.theta)


class CodeGauge:
    """Running per-view mean and SD of the online content code: the queue's stand-in for per-batch standardization,
    which cannot reach codes from earlier batches. Same spread-about-the-running-mean rule as TailCode."""

    def __init__(self, units, device, momentum=0.01):
        self.mean = torch.zeros(2, units, device=device)
        self.var = torch.ones(2, units, device=device)
        self.started = False
        self.momentum = momentum

    @torch.no_grad()
    def update(self, codes):
        if not self.started:
            self.mean.copy_(codes.mean(1))
            self.var.copy_(codes.var(1, unbiased=False))
            self.started = True
            return
        self.mean += self.momentum * (codes.mean(1) - self.mean)
        self.var += self.momentum * ((codes - self.mean[:, None]).square().mean(1) - self.var)

    def __call__(self, codes, view):
        return F.normalize((codes - self.mean[view]) / (self.var[view].sqrt() + 1e-6), dim=-1)


class NegativeQueue:
    """Earlier batches' momentum-encoder codes per view, with their bank indices, so no subject is its own negative."""

    def __init__(self, size, units, device):
        self.codes = torch.zeros(2, size, units, device=device)
        self.ids = torch.full((size,), -1, dtype=torch.long, device=device)
        self.pointer = 0

    @torch.no_grad()
    def push(self, keys, ids):
        rows = (self.pointer + torch.arange(keys.shape[1], device=keys.device)) % self.codes.shape[1]
        self.codes[:, rows] = keys
        self.ids[rows] = ids
        self.pointer = int((self.pointer + keys.shape[1]) % self.codes.shape[1])


def queue_infonce(queries, keys, queue, ids, gauge, tau):
    """Cross-view InfoNCE with many negatives, as MoCo: each online code against the other view's momentum key of the
    same subject; negatives are the batch's other keys and every queued key of a different subject. (2, B, units) in,
    mean of both directions out."""
    filled = queue.ids >= 0
    stored_ids = queue.ids[filled]
    total = 0.0
    for a, b in ((0, 1), (1, 0)):
        q = gauge(queries[a], a)
        batch = q @ gauge(keys[b], b).T / tau
        past = q @ gauge(queue.codes[b][filled], b).T / tau
        past = past.masked_fill(stored_ids[None, :] == ids[:, None], float("-inf"))
        logits = torch.cat([batch, past], 1)
        total = total + F.cross_entropy(logits, torch.arange(len(q), device=q.device))
    return total / 2


@torch.no_grad()
def momentum_update(online, target, momentum):
    for kept, live in zip(target.parameters(), online.parameters()):
        kept.mul_(momentum).add_(live.detach(), alpha=1 - momentum)
    for kept, live in zip(target.buffers(), online.buffers()):
        kept.copy_(live)


def global_code(model, pool, h, x):
    return model._global_code(h, x, 2) if pool is None else pool(h)


def cross_view_decorrelation(z1, z2):
    """Barlow Twins on (B, units) codes: each unit standardized over the batch per view and C their cross-view
    correlation matrix; (1 - C_ii)^2 summed over units, plus OFF_DIAGONAL times C_ij^2 summed over i != j."""
    z1, z2 = ((z - z.mean(0)) / (z.std(0, unbiased=False) + 1e-6) for z in (z1, z2))
    c = z1.T @ z2 / len(z1)
    diagonal = torch.diagonal(c)
    return (1 - diagonal).square().sum() + OFF_DIAGONAL * (c.square().sum() - diagonal.square().sum())


class HarmonicCritic(nn.Module):
    """--harmonic-weight's critic: each view's code whitened by running statistics and read in fixed orthonormal
    bases (the units themselves and BASES - 1 random rotations, so a bent copy cannot hide by rotating), then every
    coordinate predicted from the basis's other coordinates through a linear map and through that map plus a
    one-hidden-layer MLP whose output layer starts at zero, so the two begin equal."""

    def __init__(self, units, hidden, bases=8, momentum=0.01, ridge=1e-3, seed=0):
        super().__init__()
        self.momentum, self.ridge = momentum, ridge
        generator = torch.Generator().manual_seed(seed)
        rotations = [torch.eye(units)]
        for _ in range(bases - 1):
            q, r = torch.linalg.qr(torch.randn(units, units, generator=generator))
            rotations.append(q * torch.sign(torch.diagonal(r)))
        self.register_buffer("rotations", torch.stack(rotations))
        self.register_buffer("others", 1.0 - torch.eye(units))
        self.register_buffer("mean", torch.zeros(2, units))
        self.register_buffer("cov", torch.eye(units).repeat(2, 1, 1))
        self.register_buffer("started", torch.zeros((), dtype=torch.bool))
        self.linear = nn.Parameter(torch.zeros(bases, units, units))
        self.linear_bias = nn.Parameter(torch.zeros(bases, units))
        self.inner = nn.Parameter(torch.randn(bases, units, units, hidden, generator=generator) / units**0.5)
        self.inner_bias = nn.Parameter(torch.zeros(bases, units, hidden))
        self.outer = nn.Parameter(torch.zeros(bases, units, hidden))
        self.outer_bias = nn.Parameter(torch.zeros(bases, units))

    @torch.no_grad()
    def track(self, pair):
        """Each view's running mean and covariance, from a detached (2, B, units) code."""
        mean = pair.mean(1)
        centred = pair - mean[:, None]
        cov = centred.transpose(1, 2) @ centred / pair.shape[1]
        if not bool(self.started):
            self.mean.copy_(mean)
            self.cov.copy_(cov)
            self.started.fill_(True)
            return
        self.mean += self.momentum * (mean - self.mean)
        self.cov += self.momentum * (cov - self.cov)

    def whiten(self, pair):
        """(2, B, units) codes, ZCA-whitened by each view's running statistics (so units keep their order). The
        gradient reaches the code and not the statistics."""
        with torch.no_grad():
            cov = self.cov.double().cpu()
            units = cov.shape[-1]
            cov = cov + self.ridge * cov.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(units).double()
            values, vectors = torch.linalg.eigh(cov)
            root = vectors @ torch.diag_embed(values.clamp_min(1e-12).rsqrt()) @ vectors.transpose(1, 2)
            root = root.to(pair.device, pair.dtype)
        return (pair - self.mean[:, None]) @ root

    def forward(self, whitened, frozen=False):
        """A whitened (N, units) code's coordinates in each basis, and each coordinate's prediction from the basis's
        other coordinates: (target, linear, full), each (N, bases, units). ``frozen`` reads detached weights, so a
        penalty's gradient reaches the code and never the critic. Unfrozen, the full prediction builds on the detached
        linear one, so the linear map stays the best linear predictor."""
        weights = (self.linear, self.linear_bias, self.inner, self.inner_bias, self.outer, self.outer_bias)
        linear_w, linear_b, inner_w, inner_b, outer_w, outer_b = (w.detach() if frozen else w for w in weights)
        target = torch.einsum("nj,mjk->nmk", whitened, self.rotations)
        rest = target[:, :, None, :] * self.others  # [n, m, k]: basis m's coordinates with coordinate k removed
        linear = torch.einsum("nmkj,mkj->nmk", rest, linear_w) + linear_b
        hidden = F.gelu(torch.einsum("nmkj,mkjh->nmkh", rest, inner_w) + inner_b)
        bend = torch.einsum("nmkh,mkh->nmk", hidden, outer_w) + outer_b
        return target, linear, (linear if frozen else linear.detach()) + bend


def harmonic_term(pair, critic, optimizer):
    """--harmonic-weight's penalty on a (2, B, units) uniform-batch code, after one critic step on its detached copy.
    Per view, basis and coordinate, the critic's linear squared error minus its full one, floored at zero and
    averaged: a coordinate that the others determine only non-linearly is charged, and nothing a linear map explains
    is. Also returns the critic's linear and full R2 over all coordinates, for the log."""
    critic.track(pair.detach())
    whitened = critic.whiten(pair)
    target, linear, full = critic(whitened.detach().reshape(-1, whitened.shape[-1]))
    optimizer.zero_grad(set_to_none=True)
    (F.mse_loss(linear, target) + F.mse_loss(full, target)).backward()
    optimizer.step()
    excess, fit = [], []
    for view in whitened:
        target, linear, full = critic(view, frozen=True)
        linear_error, full_error = (target - linear).square().mean(0), (target - full).square().mean(0)
        excess.append(F.relu(linear_error - full_error))
        spread = target.detach().var(0, unbiased=False).mean()
        fit.append(torch.stack([1 - linear_error.detach().mean() / spread, 1 - full_error.detach().mean() / spread]))
    fit = torch.stack(fit).mean(0)
    return torch.stack(excess).mean(), {"harmonic_linear_r2": fit[0], "harmonic_full_r2": fit[1]}


class TargetWhitening:
    """--predict-weight's whitening of the target GAP, per view, from a running mean and the covariance about it
    (TailCode's spread-about-the-running-mean rule): each feature standardized, then the inverse square root of the
    correlation matrix plus ``ridge``. frozen_prediction.fit_whitening fits the same transform once on frozen features;
    here the backbone moves, so the statistics follow it. Kept on the CPU in double precision."""

    def __init__(self, sample, ridge, momentum=0.01):
        x = sample.detach().double().cpu()
        self.mean = x.mean(1, keepdim=True)
        self.cov = (x - self.mean).transpose(1, 2) @ (x - self.mean) / x.shape[1]
        self.ridge, self.momentum = ridge, momentum
        self.refresh()

    def refresh(self):
        self.scale = self.cov.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt().clamp_min(1e-6)[:, None]
        correlation = self.cov / (self.scale.transpose(1, 2) * self.scale)
        self.values, vectors = torch.linalg.eigh(correlation)
        root = (self.values.clamp_min(0) + self.ridge).rsqrt().unsqueeze(1)
        self.matrix = (vectors * root) @ vectors.transpose(1, 2)

    @torch.no_grad()
    def update(self, batch):
        x = batch.detach().double().cpu()
        self.mean += self.momentum * (x.mean(1, keepdim=True) - self.mean)
        centred = x - self.mean
        self.cov += self.momentum * (centred.transpose(1, 2) @ centred / x.shape[1] - self.cov)
        self.refresh()

    def __call__(self, batch):
        z = (batch.detach().double().cpu() - self.mean) / self.scale
        return (z @ self.matrix).to(device=batch.device, dtype=batch.dtype)

    def spread(self):
        """Per view, the participation ratio of the correlation eigenvalues: about how many directions the targets
        spread over (the feature count when they are uncorrelated, 1 when one direction carries them all)."""
        values = self.values.clamp_min(0)
        return [round(float(v), 2) for v in values.sum(1).square() / values.square().sum(1)]

    def state(self):
        return {"mean": self.mean.float(), "cov": self.cov.float(), "ridge": self.ridge, "momentum": self.momentum}


@torch.no_grad()
def target_gap(target_model, x):
    """Each view's backbone GAP from --predict-weight's momentum copy: (2, B, channels), no gradient."""
    return torch.stack(target_model._encode(x, 2, None).mean((2, 3, 4)).chunk(2))


PREDICT_QUANTILES = (0.5, 0.75, 0.9, 0.97, 0.99)


@torch.no_grad()
def prediction_target(target_model, x, kind="gap", keep=None):
    """Each view's --predict-target from the momentum copy's backbone map, (2, B, features), no gradient: gap, the
    map's average (channels); grid, its averages over the eight octants (8 x channels); quantile, each channel's
    PREDICT_QUANTILES over the cells ``keep`` selects (5 x channels), which say how much and not where."""
    if kind == "gap":
        return target_gap(target_model, x)
    h = target_model._encode(x, 2, None)
    if kind == "grid":
        out = F.adaptive_avg_pool3d(h, 2).flatten(1)
    elif kind == "quantile":
        levels = torch.tensor(PREDICT_QUANTILES, device=h.device, dtype=h.dtype)
        out = torch.quantile(h.flatten(2)[:, :, keep], levels, dim=2).permute(1, 2, 0).flatten(1)
    else:
        raise ValueError(f"unknown --predict-target {kind!r}")
    return torch.stack(out.chunk(2))


class HiddenDecoder(nn.Module):
    """--predict-hidden's map: the linear map plus a one-hidden-layer MLP on the same code, whose output layer starts at
    zero so the first step equals the linear map's."""

    def __init__(self, units, channels, hidden):
        super().__init__()
        self.linear = nn.Linear(units, channels)
        self.mlp = nn.Sequential(nn.Linear(units, hidden), nn.GELU(), nn.Linear(hidden, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, code):
        return self.linear(code) + self.mlp(code)


def prediction_decoders(units, channels, hidden=0):
    """--predict-weight's two maps (T1 code -> FLAIR target, FLAIR code -> T1 target), linear unless ``hidden``."""
    return nn.ModuleList(
        nn.Linear(units, channels) if not hidden else HiddenDecoder(units, channels, hidden) for _ in range(2)
    )


def cross_view_prediction(pair, targets, decoders):
    """--predict-weight's term on (2, B, units) codes and (2, B, channels) whitened targets: decoder 0 reads the T1 code
    to predict FLAIR's target, decoder 1 the reverse, each code standardized over the batch as the InfoNCE sees it; the
    mean squared error, averaged over both directions."""
    code = T.standardize_contrastive_code(pair)
    return sum(F.mse_loss(decoders[v](code[v]), targets[1 - v].detach()) for v in range(2)) / 2


class Projector(nn.Module):
    """--projector's head, shared by both views, on (2, B, units) codes: each view's code in its own running population
    gauge, then a linear map that starts as the identity plus a one-hidden-layer MLP whose output layer starts at zero,
    at the code's width. The gauge keeps each subject's absolute place (a batch gauge would not, under neighbourhood
    batches), so the head can bend what the code holds as the code's own curves do. In training mode the gauge takes
    the batch's mean and second moment first: the first batch sets them, later ones move them by ``momentum``."""

    def __init__(self, units, hidden, momentum=0.01):
        super().__init__()
        self.momentum = momentum
        self.linear = nn.Linear(units, units)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.mlp = nn.Sequential(nn.Linear(units, hidden), nn.GELU(), nn.Linear(hidden, units))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("mean", torch.zeros(2, units))
        self.register_buffer("square", torch.ones(2, units))
        self.register_buffer("seen", torch.zeros((), dtype=torch.bool))

    def gauged(self, pair):
        if self.training:
            with torch.no_grad():
                moments = pair.mean(1), pair.square().mean(1)
                if not bool(self.seen):
                    self.mean.copy_(moments[0])
                    self.square.copy_(moments[1])
                    self.seen.fill_(True)
                else:
                    self.mean.lerp_(moments[0], self.momentum)
                    self.square.lerp_(moments[1], self.momentum)
        sd = (self.square - self.mean.square()).clamp_min(0).sqrt()
        return (pair - self.mean[:, None]) / (sd[:, None] + 1e-6)

    def forward(self, pair):
        z = self.gauged(pair)
        return self.linear(z) + self.mlp(z)


def projector_linearity(projector, codes, device):
    """Per view, the mean over the head's output units of the 5-fold ridge R2 of --projector's output from the code: 1
    while the head stays linear, lower as it bends. The gauge is read, not updated."""
    flag = projector.training
    projector.eval()
    with torch.no_grad():
        pair = torch.stack([torch.as_tensor(c, dtype=torch.float32, device=device) for c in codes])
        out = projector(pair).cpu().numpy()
    projector.train(flag)
    return [round(float(np.mean([ridge(codes[v], out[v][:, j]) for j in range(out.shape[-1])])), 4) for v in range(2)]


def hard_negative_infonce(code, units, tau, concentration, sim, weight=None):
    """The recipe's global InfoNCE (each view standardized over the batch, cosine, cross-view negatives only, both
    directions summed) with each anchor's negatives weighted by exp(concentration * cosine), rescaled to mean 1, so the
    negatives most like the anchor carry most of the loss: Robinson et al. 2021's hard-negative InfoNCE without
    debiasing, their beta being concentration * tau. Concentration 0 is the recipe's loss. ``weight`` (units,), when
    given, scales each standardized unit by its square root before the cosine: --critic-weights' weighted critic."""
    b = code.shape[0] // 2
    hz = T.standardize_contrastive_code(torch.stack([code[:b, :units], code[b:, :units]]))
    if weight is not None:
        hz = hz * weight.sqrt()
    off = ~torch.eye(b, dtype=torch.bool, device=code.device)
    total = 0.0
    for i, j in ((0, 1), (1, 0)):
        cos = sim(hz[i].unsqueeze(-2), hz[j].unsqueeze(-3))
        pos, neg = cos.diag() / tau, cos[off].view(b, b - 1)
        weights = torch.softmax(concentration * neg, 1) * (b - 1)
        total = total + (torch.logsumexp(torch.cat([pos[:, None], neg / tau + weights.log()], 1), 1) - pos).mean()
    return total


def bridge_infonce(code, units, entropy_units, tau, sim):
    """--entropy-units, the bridge: the recipe's InfoNCE on the first ``entropy_units`` (its alignment and its entropy,
    on the same cosine) plus alignment alone on the units after them, (1 - their cosine) / tau per direction, both
    directions summed. Every term rewards the views' agreement and the loss is never negative. Alignment makes every
    unit content-only at any width; the entropy on a block as wide as the shared latents makes that block a bijection
    of them, so the whole code is an embedding. ``entropy_units == units`` gives the recipe's loss. (Stage 46's form
    put the whole code's cosine over a log-sum-exp of the block's that included the positive, which paid the block for
    disagreeing across views.)"""
    total = hard_negative_infonce(code, entropy_units, tau, 0.0, sim)
    if entropy_units < units:
        b = code.shape[0] // 2
        hz = T.standardize_contrastive_code(torch.stack([code[:b, entropy_units:units], code[b:, entropy_units:units]]))
        total = total + 2 * (1 - sim(hz[0], hz[1])).mean() / tau
    return total


TAU_MAX = 1.0  # --tau-cycle's upper temperature (Kukleva et al. 2023's tau+)


def cycled_tau(step, low, period, high=TAU_MAX):
    """--tau-cycle's temperature at training step ``step`` (1-based): Kukleva et al.'s cosine, (high - low) (1 +
    cos(2 pi t / period)) / 2 + low with t = step - 1, so it starts at ``high`` and reaches ``low`` half a period on."""
    return (high - low) * (1 + np.cos(2 * np.pi * (step - 1) / period)) / 2 + low


def imix_infonce(mixed, other, partner, lam, tau, sim):
    """--imix's global term on (B, units) codes (stage 201): ``mixed`` is one view's code of lam * x_i + (1 - lam) *
    x_partner[i], ``other`` the other view's clean code of subject i. Each is standardized over the batch and compared
    by cosine at ``tau``, as in the recipe's cross-view InfoNCE, with the mixed codes as rows. Row i puts lam on column i
    and 1 - lam on column partner[i]; column j, as an anchor, puts lam on row j and 1 - lam on the row whose partner is
    j. At lam = 1 it is the recipe's loss (T.contrastive_loss with --standardize-code and --cross-view-negs-only)."""
    z = T.standardize_contrastive_code(torch.stack([mixed, other]))
    s = sim(z[0].unsqueeze(-2), z[1].unsqueeze(-3)) / tau
    own = torch.arange(len(s), device=s.device)
    partner = torch.as_tensor(partner, device=s.device)
    back = torch.argsort(partner)
    hit = F.cross_entropy(s, own) + F.cross_entropy(s.T, own)
    return lam * hit + (1 - lam) * (F.cross_entropy(s, partner) + F.cross_entropy(s.T, back))


def jitter(x, shift, degrees, rng, shared=False):
    """Each row of (N, C, D, H, W) cubic volumes moved by its own random rigid transform, every channel alike: shifts
    up to ``shift`` voxels and rotations up to ``degrees`` about each axis, trilinear, zero outside. ``shared`` reads
    the rows as view-major pairs (row i and row i + N/2 are one subject) and gives each pair one transform."""
    n, size = len(x), x.shape[-1]
    draws = n // 2 if shared else n
    theta = np.zeros((draws, 3, 4))
    for i, (a, b, c) in enumerate(np.deg2rad(rng.uniform(-degrees, degrees, (draws, 3)))):
        rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        theta[i, :, :3] = rz @ ry @ rx
    theta[:, :, 3] = rng.uniform(-shift, shift, (draws, 3)) * 2 / size
    if shared:
        theta = np.concatenate([theta, theta])
    grid = F.affine_grid(torch.as_tensor(theta, dtype=x.dtype, device=x.device), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def draw_prediction_batch(bank, batch_size, device, subject_rng, jitter_rng, shift, degrees):
    """One uniform subject set in both views, clean for the teacher and independently jittered for the online code."""
    indices = subject_rng.choice(len(bank), batch_size, replace=False)
    clean = bank.images(indices, device)
    augmented = jitter(clean, shift, degrees, jitter_rng) if shift or degrees else clean
    return indices, clean, augmented


def prediction_code(model, pool, images, units):
    """The same exported units, with each view's batch gauge but without updating the pool's running statistics."""
    maps = model._encode(images, 2, None)
    return torch.stack(
        [pool.head(pool.pooled_view(part, view, update=False))[:, :units] for view, part in enumerate(maps.chunk(2))]
    )


def widen_input(model):
    """Two input channels, image then residual. The image weights are kept and both backbones stay identical."""
    first = model.encoder.layers[0][0]
    wide = nn.Conv3d(2, first.out_channels, first.kernel_size, first.stride, first.padding)
    with torch.no_grad():
        wide.weight[:, 0] = first.weight[:, 0]
        wide.bias.copy_(first.bias)
    model.encoder.layers[0][0] = wide
    model.encoder_v1.layers[0][0] = copy.deepcopy(wide)


def stacked_views(t1, flair, residuals, chosen, back):
    """(2B, channels, D, H, W) view-major images, with each view's residual as a second channel when it has one."""
    views = []
    for view, extra in zip((t1, flair), residuals):
        rows = [np.asarray(view[chosen], dtype=np.float32)[back]]
        if extra is not None:
            rows.append(np.asarray(extra[chosen], dtype=np.float32)[back])
        views.append(np.stack(rows, 1))
    return torch.from_numpy(np.concatenate(views))


SAME_SHARE = 0.7  # stage 442


def scanner_table(path, split, people):
    """Stage 442: each person's scanner group (0, 1, ...) in the order of the bank's rows, and the groups' names."""
    with np.load(path) as f:
        group, names = np.asarray(f[split]), [str(n) for n in f["names"]]
    if group.shape != (people,) or not np.issubdtype(group.dtype, np.integer) or group.min() < 0 or group.max() >= len(names):
        raise ValueError(f"{path}: not one group for each of the {people} people of {split}")
    return group, names


def group_neighbours(features, group, count):
    """Stage 442: cb.nearest_neighbours, with the same scale for everybody, but only among people of the same scanner group."""
    from sklearn.neighbors import NearestNeighbors

    features = cb.standardize(np.asarray(features, dtype=np.float64))
    out = np.empty((len(features), count), dtype=np.int64)
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        if len(rows) <= count:
            raise ValueError(f"scanner group {g} has {len(rows)} people, too few for {count} neighbours")
        near = NearestNeighbors(n_neighbors=count + 1).fit(features[rows]).kneighbors(features[rows], return_distance=False)
        out[rows] = np.stack([rows[r[r != i][:count]] for i, r in enumerate(near)])
    return out


class Bank:
    def __init__(self, root, split, t1key, n=None, residual=False, real=False):
        self.t1 = np.load(f"{root}/{split}_{t1key}.npy", mmap_mode="r")
        self.flair = np.load(f"{root}/{split}_flair.npy", mmap_mode="r")
        self.residuals = (None, None)
        if residual:
            self.residuals = tuple(np.load(f"{root}/{split}_{k}_res.npy", mmap_mode="r") for k in (t1key, "flair"))
        if real:  # no latents: subjects are counted from the images
            self.vox = self.zc = None
            self.n = len(self.t1) if n is None else min(n, len(self.t1))
            return
        if not Path(f"{root}/{split}_vox.npy").exists():
            raise SystemExit(f"{root} has no latents ({split}_vox.npy); pass --real for an adni_bank.py bank")
        self.vox = np.array(np.load(f"{root}/{split}_vox.npy"), dtype=np.float64)[:n]
        self.zc = np.array(np.load(f"{root}/{split}_zc.npy"), dtype=np.float64)[:n]
        self.n = len(self.vox)

    def __len__(self):
        return self.n

    def images(self, indices, device):
        order = np.argsort(indices)
        return stacked_views(self.t1, self.flair, self.residuals, np.asarray(indices)[order], np.argsort(order)).to(
            device
        )


def half_masks(root, axes, size, device):
    """(2 * len(axes), 1, D, H, W) masks, the two halves of the volume along each axis (x, y, z = array dims 0, 1, 2),
    split at the centre of the training subjects' mean brain mask on that axis."""
    occupancy = (np.asarray(np.load(f"{root}/train_flair.npy", mmap_mode="r")[:300]) != 0).mean(0)
    coords = torch.arange(size, dtype=torch.float32)
    masks = []
    for axis in axes:
        dim = "xyz".index(axis)
        centre = float((np.indices(occupancy.shape)[dim] * occupancy).sum() / occupancy.sum())
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = size
        lower = (coords < centre).view(shape).expand(1, 1, size, size, size).float()
        masks += [lower, 1 - lower]
    return torch.cat(masks).to(device)


@torch.no_grad()
def features(model, bank, device, batch=32, pool=None, move=None):
    """``move``, if given, transforms each batch of images first (the --real readouts' jitter)."""
    states = [(m, m.training) for m in (model, pool) if m is not None]
    for m, _ in states:
        m.eval()
    rows = {"code": [[], []], "gap": [[], []], "pooled": [[], []]}
    for start in range(0, len(bank), batch):
        x = bank.images(np.arange(start, min(start + batch, len(bank))), device)
        if move is not None:
            x = move(x)
        h = model._encode(x, 2, None)
        gap = h.mean((2, 3, 4)).cpu().numpy()
        if pool is None:
            code = model._global_code(h, x, 2)[:, :14].cpu().numpy()
        else:
            parts = pool.pooled(h)
            code = torch.cat([pool.head(p) for p in parts], 0)[:, : pool.units].cpu().numpy()
            for view in range(2):
                rows["pooled"][view].append(parts[view].cpu().numpy())
        for view in range(2):
            rows["code"][view].append(np.split(code, 2)[view])
            rows["gap"][view].append(np.split(gap, 2)[view])
    for m, flag in states:
        m.train(flag)
    return {k: [np.concatenate(v[i]) for i in range(2)] for k, v in rows.items() if v[0]}


def evaluate(model, bank, device, pool=None):
    feats = features(model, bank, device, pool=pool)
    row = {}
    for view, name in enumerate(("t1", "flair")):
        cell = {
            "code_volume_r2": ridge(feats["code"][view], bank.vox),
            "gap_volume_r2": ridge(feats["gap"][view], bank.vox),
            "code_latent_r2": ridge(feats["code"][view], bank.zc[:, 2]),
        }
        if "pooled" in feats:
            cell["pooled_volume_r2"] = ridge(feats["pooled"][view], bank.vox)
        for column, factor in FACTORS.items():
            cell[f"code_{factor}"] = ridge(feats["code"][view], bank.zc[:, column])
        row[name] = cell
    if "pooled" in feats:
        n = feats["code"][0].shape[1]
        row["cross_view_code_r"] = float(
            np.mean(np.abs(np.diag(np.corrcoef(feats["code"][0].T, feats["code"][1].T)[:n, n:])))
        )
    return row


REAL_SETS = 50  # --real: random batch-sized subject sets for top-1 at the training batch size


def cross_view_top1(z1, z2):
    """Cross-view top-1 among all rows by cosine, each view standardized over them as the loss standardizes a batch:
    T1 -> FLAIR, FLAIR -> T1 and their mean (chance 1 / rows)."""
    z1, z2 = ((z - z.mean(0)) / (z.std(0) + 1e-8) for z in (z1, z2))
    z1 = z1 / (np.linalg.norm(z1, axis=1, keepdims=True) + 1e-12)
    z2 = z2 / (np.linalg.norm(z2, axis=1, keepdims=True) + 1e-12)
    sim = z1 @ z2.T
    truth = np.arange(len(sim))
    forward, backward = float(np.mean(sim.argmax(1) == truth)), float(np.mean(sim.argmax(0) == truth))
    return {"t1_to_flair": forward, "flair_to_t1": backward, "mean": (forward + backward) / 2}


READOUT_SEED = 1  # --real readouts: every evaluation jitters the same way, so evaluations stay comparable
PROBES = ("normalized_linear", "normalized_rbf", "mean_centered_rbf")


def jittered(shift, degrees, shared):
    """Training's jitter as a function of each batch of images, drawn from a fresh READOUT_SEED stream."""
    rng = np.random.default_rng(READOUT_SEED)
    return lambda x: jitter(x, shift, degrees, rng, shared)


@torch.no_grad()
def batch_gauge_top1(model, pool, bank, sets, device, move=None):
    """Mean top-1 within each subject set, the codes gauged by that set's own statistics as the BatchNorm gauge
    standardizes a training batch. Neither the gauge's nor TailCode's running statistics change."""
    states, drop = [(m, m.training) for m in (model, pool)], pool.drop
    model.eval()
    pool.train()
    pool.drop = None
    try:
        top1 = []
        for rows in sets:
            x = bank.images(rows, device)
            maps = model._encode(x if move is None else move(x), 2, None)
            t1, flair = (
                pool.head(pool.pooled_view(part, view, update=False))[:, : pool.units].cpu().numpy()
                for view, part in enumerate(maps.chunk(2))
            )
            top1.append(cross_view_top1(t1, flair)["mean"])
    finally:
        for m, flag in states:
            m.train(flag)
        pool.drop = drop
    return float(np.mean(top1))


@torch.no_grad()
def recalibrated_pool(model, pool, bank, device, batch=32):
    """A copy of ``pool`` whose gauges standardize by the mean and variance of each view's pooled features over all of
    ``bank``'s clean images, the network frozen, in place of the running statistics training left."""
    states = [(m, m.training) for m in (model, pool)]
    model.eval()
    pool.eval()
    total, squares = [0.0, 0.0], [0.0, 0.0]
    try:
        for start in range(0, len(bank), batch):
            maps = model._encode(bank.images(np.arange(start, min(start + batch, len(bank))), device), 2, None)
            for view, part in enumerate(maps.chunk(2)):
                pooled = pool.ungauged(part, view, update=False).double()
                total[view] = total[view] + pooled.sum(0)
                squares[view] = squares[view] + pooled.square().sum(0)
    finally:
        for m, flag in states:
            m.train(flag)
    fresh = copy.deepcopy(pool).eval()
    for view, gauge in enumerate(fresh.gauges):
        mean = total[view] / len(bank)
        var = (squares[view] / len(bank) - mean.square()).clamp_min(0)
        kept_mean, kept_var = (
            (gauge.running_mean, gauge.running_var) if isinstance(gauge, nn.BatchNorm1d) else (gauge.mean, gauge.var)
        )
        kept_mean.copy_(mean.to(kept_mean.dtype))
        kept_var.copy_(var.to(kept_var.dtype))
    return fresh


def gauge_readouts(model, pool, held, device, sets, train, shift, degrees, shared):
    """--real: where the evaluated code parts from the code the loss sees. The evaluation gauges clean images with
    running statistics; training gauges jittered images, with each batch's own statistics (the BatchNorm gauge) or
    running ones (--gauge running, whose as-trained readout is therefore running_jittered). Each readout changes one
    of the two: batch statistics on clean and on jittered images (top-1 in the evaluation's sets; BatchNorm gauge
    only), running statistics on jittered images, and the gauge recomputed on the clean training images."""
    import eval.adni.encoder_modality_gap as modality_gap

    def scored(feats):
        t1, flair = feats["code"]
        probe, _ = modality_gap.diagnose(t1, flair, np.arange(len(t1)).astype(str))
        return {
            "top1": cross_view_top1(t1, flair),
            "top1_32": float(np.mean([cross_view_top1(t1[s], flair[s])["mean"] for s in sets])),
            "modality_probe": {k: probe["probes"][k]["accuracy"] for k in PROBES},
        }

    moving = bool(shift or degrees)
    out = {}
    if isinstance(pool.gauges[0], nn.BatchNorm1d):
        out["batch_clean"] = {"top1_32": batch_gauge_top1(model, pool, held, sets, device)}
        if moving:
            move = jittered(shift, degrees, shared)
            out["batch_jittered"] = {"top1_32": batch_gauge_top1(model, pool, held, sets, device, move)}
    if moving:
        out["running_jittered"] = scored(
            features(model, held, device, pool=pool, move=jittered(shift, degrees, shared))
        )
    out["recalibrated"] = scored(features(model, held, device, pool=recalibrated_pool(model, pool, train, device)))
    return out


@torch.no_grad()
def evaluate_real(model, held, seen, device, pool, args, readouts=None):
    """--real: label-free readouts of the exported code on held-out subjects ``held`` and as many training subjects
    ``seen``. The held-out loss is the training objective on consecutive batches of the held-out codes. ``readouts``
    (the training bank and jitter) adds gauge_readouts for TailCode pooling."""
    import eval.adni.encoder_modality_gap as modality_gap

    feats, train = features(model, held, device, pool=pool), features(model, seen, device, pool=pool)
    t1, flair = feats["code"]
    n, size = len(t1), min(args.batch_size, len(t1))
    top1, train_top1 = cross_view_top1(t1, flair), cross_view_top1(*train["code"])
    rng = np.random.default_rng(0)
    sets = [rng.choice(n, size, replace=False) for _ in range(REAL_SETS)]
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    held_loss = [
        float(
            T.contrastive_loss(
                torch.from_numpy(np.concatenate([t1[s : s + size], flair[s : s + size]])).to(device),
                model,
                args,
                sim,
                crit,
                None,
            )
        )
        for s in range(0, n - size + 1, size)
    ]
    width = t1.shape[1]
    probe, _ = modality_gap.diagnose(t1, flair, np.arange(n).astype(str))
    result = {
        "subjects": n,
        "top1": top1,
        "top1_32": float(np.mean([cross_view_top1(t1[s], flair[s])["mean"] for s in sets])),
        "train_top1": train_top1,
        "memorisation": train_top1["mean"] - top1["mean"],
        "heldout_loss": float(np.mean(held_loss)),
        "effective_rank": {
            name: float(T.effective_rank(torch.from_numpy(((z - z.mean(0)) / (z.std(0) + 1e-8)).astype(np.float32))))
            for name, z in (("t1", t1), ("flair", flair))
        },
        "cross_view_code_r": float(np.nanmean(np.abs(np.diag(np.corrcoef(t1.T, flair.T)[:width, width:])))),
        "gap_top1": cross_view_top1(*feats["gap"])["mean"],
        "modality_probe": {k: probe["probes"][k]["accuracy"] for k in PROBES},
    }
    if readouts is not None and pool is not None:
        result["readouts"] = gauge_readouts(model, pool, held, device, sets, **readouts)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank")
    p.add_argument("out", type=Path)
    p.add_argument("init")
    p.add_argument("steps", type=int)
    p.add_argument("every", type=int)
    p.add_argument("--pool", choices=("gap", "tail", "regional_tail", "gapnorm"), default="gap")
    p.add_argument(
        "--gauge",
        choices=("batch", "running"),
        default="batch",
        help="TailCode's gauge: BatchNorm (batch statistics in training, running at test) or running statistics in both",
    )
    p.add_argument("--residual", action="store_true", help="Add each view's normative residual as a second channel")
    p.add_argument("--decorrelate", type=float, default=0.0, help="Weight of a Barlow Twins term on the 14-unit code")
    p.add_argument(
        "--group-dropout",
        type=float,
        default=0.0,
        help="Fraction of steps in which the head sees only TailCode's GAP, and again only its tails",
    )
    p.add_argument("--jitter", type=float, default=0.0, help="Random shift of each training image, in voxels")
    p.add_argument("--rotate", type=float, default=0.0, help="Random rotation of each training image, degrees per axis")
    p.add_argument("--shared-jitter", action="store_true", help="One jitter transform per subject, both views alike")
    p.add_argument(
        "--patch-weight",
        type=float,
        default=None,
        help="Weight of the patch InfoNCE in place of the recipe's; 0 drops it",
    )
    p.add_argument("--contrastive-loss-type", choices=("infonce", "barlow_twins"), default="infonce")
    p.add_argument(
        "--content-units",
        type=int,
        default=None,
        help="Code width: the first N of TailCode's outputs, its head widened to match (default the recipe's 14)",
    )
    p.add_argument(
        "--remainder-units",
        type=int,
        default=None,
        help="Code units after the main ones, trained only to tell apart nearest neighbours on the main units' code",
    )
    p.add_argument(
        "--remainder-neighbours",
        type=int,
        default=None,
        help="Neighbourhood size on the main units for --remainder-units (default batch size - 1, the tightest)",
    )
    p.add_argument(
        "--remainder-every", type=int, default=None, help="Rebuild the remainder neighbourhoods every N steps (500)"
    )
    p.add_argument("--remainder-weight", type=float, default=None, help="Weight of the remainder InfoNCE (default 1)")
    p.add_argument(
        "--remainder-space",
        choices=("main", "gap"),
        default=None,
        help="What the remainder neighbourhoods are built on: the main units' code (default) or both views' GAP",
    )
    p.add_argument(
        "--critic-weights",
        choices=("main", "remainder", "both"),
        default=None,
        help="A learnable weight per code unit inside the cosine of the main InfoNCE, the remainder term or both",
    )
    p.add_argument("--critic-lr", type=float, default=None, help="Learning rate of --critic-weights (default 1e-3)")
    p.add_argument("--queue", type=int, default=0, help="Negatives from a momentum-encoder queue of this many subjects")
    p.add_argument("--queue-momentum", type=float, default=0.99)
    p.add_argument("--t1key", default="t1_00")
    p.add_argument("--uniform", action="store_true", help="32 distinct subjects drawn uniformly")
    p.add_argument(
        "--code-batches",
        type=int,
        default=0,
        help="Rebuild the neighbourhood batches every this many steps on the model's own code (no labels)",
    )
    p.add_argument(
        "--code-neighbours",
        type=int,
        default=None,
        help="Neighbourhood size for --code-batches in place of the recipe's 50; smaller makes a batch more alike",
    )
    p.add_argument(
        "--hard-negatives",
        type=float,
        default=0.0,
        help="Weight each negative by exp(this x cosine), mean 1 per anchor: hard-negative InfoNCE (0 = the recipe's)",
    )
    p.add_argument(
        "--half-views",
        default=None,
        help="Axes (any of x, y, z) for a third view: each subject's T1 restricted to a random half of the volume "
        "along a random one of them, aligned with FLAIR on the first --half-units code units",
    )
    p.add_argument(
        "--half-units",
        type=int,
        default=None,
        help="Code units FLAIR shares with the half view: they can hold only what every half shows, and the rest, "
        "aligned only between the whole T1 and FLAIR, hold what some half lacks",
    )
    p.add_argument("--frozen-backbone", action="store_true")
    p.add_argument(
        "--real",
        action="store_true",
        help="A bank with no latents (adni_bank.py); evals read only images, on validation subjects",
    )
    p.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Also keep each evaluation's checkpoint as model_STEP.pt (model.pt is always the latest)",
    )
    p.add_argument(
        "--resume-every",
        type=int,
        default=None,
        help="Stage 301. Every N steps write resume.pt (the whole training state) in the run folder; a folder that"
        " holds one from the same arguments, trainer and GPU type is continued from it",
    )
    p.add_argument("--device", default=pick_device())
    p.add_argument("--test-subjects", type=int, default=1000)
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Replicate seed for init, batch order and augmentation, by the recipe's rule (default its 42)",
    )
    p.add_argument(
        "--supervise",
        choices=("volume",),
        default=None,
        help="Diagnostic only: regress the code on the rendered lesion volume (labels) in place of InfoNCE",
    )
    p.add_argument(
        "--predict-weight",
        type=float,
        default=0.0,
        help="Weight of a term in which each view's code predicts the other view's whitened GAP from a momentum copy",
    )
    p.add_argument(
        "--predict-momentum", type=float, default=None, help="Momentum of --predict-weight's target copy (0.996)"
    )
    p.add_argument("--predict-ridge", type=float, default=None, help="Ridge of --predict-weight's whitening (0.1)")
    p.add_argument(
        "--predict-hidden", type=int, default=0, help="Hidden width of an MLP added to each prediction map (0: linear)"
    )
    p.add_argument(
        "--predict-target",
        choices=("gap", "grid", "quantile"),
        default="gap",
        help="What the other view's backbone map is summarized into for prediction: its GAP, its eight octant "
        "averages, or each channel's quantiles over the interior cells",
    )
    p.add_argument(
        "--predict-batches",
        choices=("same", "uniform"),
        default="same",
        help="Prediction subjects: reuse the contrastive batch or draw a separate uniform batch through the same code",
    )
    p.add_argument(
        "--harmonic-weight",
        type=float,
        default=0.0,
        help="Weight of the non-linear redundancy penalty on the content units, on a uniform batch (0: off)",
    )
    p.add_argument("--harmonic-hidden", type=int, default=64, help="Hidden width of the penalty critic's MLP")
    p.add_argument("--harmonic-lr", type=float, default=1e-3, help="Learning rate of the penalty critic")
    p.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Global InfoNCE temperature in place of the recipe's, the term scaled by tau over the recipe's (off)",
    )
    p.add_argument(
        "--imix",
        action="store_true",
        help="i-Mix on the global InfoNCE: one view mixed between two subjects each step, soft targets (stage 201)",
    )
    p.add_argument(
        "--linear-head",
        action="store_true",
        help="TailCode's head as one linear map in place of the two-layer MLP (stage 201)",
    )
    p.add_argument(
        "--tau-cycle",
        type=int,
        default=None,
        help="Period in steps of a cosine temperature schedule, 1.0 down to the recipe's and back (stage 202; off)",
    )
    p.add_argument(
        "--backbone-scale",
        type=float,
        default=None,
        help="Scale the conv backbone's hidden and residual channels (stage 205 N; off)",
    )
    p.add_argument("--lr", type=float, default=None, help="Learning rate in place of the recipe's (stage 353; off)")
    p.add_argument("--batch-size", type=int, default=None, help="People a step in place of the recipe's (stage 404; off)")
    p.add_argument("--continue-from", default=None, help="Saved network to train on from (stage 442; off)")
    p.add_argument("--scanner-batches", default=None, help="Table of scanner groups: one group a batch (stage 442; off)")
    p.add_argument("--move", action="store_true", help="Made-up head movement on the device (stage 442; off)")
    p.add_argument("--look", choices=("strong",), default=None, help="Changed look on the device (stage 442; off)")
    p.add_argument("--same-code", default="0", help="Weight of the two-versions penalty on the code, or auto (stage 442; off)")
    p.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="AdamW weight decay on every trained parameter in place of PyTorch's default 0.01 (stage 205 W; off)",
    )
    p.add_argument(
        "--head-dropout",
        type=float,
        default=None,
        help="Dropout on TailCode's gauged pooled vector and its head's hidden layer, training only (stage 205 D; off)",
    )
    p.add_argument(
        "--recon-weight",
        default=None,
        help="'auto' or a weight: each view's code rebuilds its clean scan through stage 144's decoder (stage 206; off)",
    )
    p.add_argument(
        "--recon-only",
        action="store_true",
        help="Reconstruction (stage 206's term, weight 1) is the only loss; the InfoNCE is logged only (stage 222 A)",
    )
    p.add_argument(
        "--backbone",
        choices=("recipe", "ae"),
        default="recipe",
        help="ae: each view's network is stage 157's autoencoder encoder, its linear map's outputs the code (stage 222 E)",
    )
    p.add_argument("--vicreg", action="store_true", help="VICReg in place of the InfoNCE, which is logged (stage 267 V)")
    p.add_argument("--shared-encoder", action="store_true", help="One network codes both views (stage 267 W)")
    p.add_argument(
        "--cut-residual",
        action="store_true",
        help="The scan alone, from E512's start with the residual channel's weights removed (stage 267 R)",
    )
    p.add_argument(
        "--projector",
        type=int,
        default=None,
        help="Hidden width of a head shared by both views between the content units and the global InfoNCE (off)",
    )
    p.add_argument(
        "--entropy-units",
        type=int,
        default=None,
        help="The bridge: InfoNCE's entropy on the code's first N units only, its alignment on all of them",
    )
    p.add_argument(
        "--init-run",
        type=Path,
        default=None,
        help="Start from compress_code.py's checkpoint: a trained run's network and TailCode, its head cut to"
        " --content-units (init must be cold)",
    )
    a = p.parse_args()
    if a.resume_every is not None and (a.resume_every < 1 or a.queue > 0 or a.remainder_units):
        raise ValueError("--resume-every needs N >= 1, and neither --queue nor --remainder-units (stage 301)")
    if a.recon_only:  # stage 222 A
        if a.recon_weight not in (None, "1"):
            raise ValueError("--recon-only sets the reconstruction weight to 1")
        if a.predict_weight or a.backbone not in ("recipe", "ae"):  # stage 228 P: --backbone ae allowed
            raise ValueError("--recon-only needs --predict-weight 0 and the recipe's backbone or --backbone ae")
        a.recon_weight = "1"
    if a.backbone == "ae" and (
        a.pool != "tail" or a.predict_weight or a.patch_weight != 0 or a.contrastive_loss_type != "infonce"
        or a.content_units is None or (a.recon_weight is not None and not a.recon_only) or a.gauge != "batch"
        or a.decorrelate
        or a.group_dropout or a.queue or a.supervise or a.hard_negatives or a.half_views is not None
        or a.remainder_units or a.critic_weights or a.entropy_units or a.projector or a.imix or a.linear_head
        or a.harmonic_weight or a.tau_cycle is not None or a.backbone_scale is not None  # stage 404: --tau allowed
        or a.head_dropout or a.init != "cold" or a.init_run is not None or a.frozen_backbone
    ):
        raise ValueError(
            "--backbone ae needs --pool tail, --content-units, --predict-weight 0, --patch-weight 0 and InfoNCE, and"
            " none of the other options but --recon-only"
        )
    if (a.vicreg or a.shared_encoder or a.cut_residual) and a.backbone != "ae":  # stage 267
        raise ValueError("--vicreg, --shared-encoder and --cut-residual need --backbone ae")
    if a.vicreg and a.recon_only:
        raise ValueError("--vicreg replaces the InfoNCE as the training loss; --recon-only trains reconstruction alone")
    if a.cut_residual and a.residual:
        raise ValueError("--cut-residual removes the residual channel, so it cannot go with --residual")
    if a.backbone_scale is not None and not 0 < a.backbone_scale <= 1:
        raise ValueError("--backbone-scale is in (0, 1]")
    if a.weight_decay is not None and a.weight_decay < 0:
        raise ValueError("--weight-decay cannot be negative")
    if a.head_dropout is not None and not 0 <= a.head_dropout < 1:
        raise ValueError("--head-dropout is in [0, 1)")
    if a.recon_weight is not None:
        if a.recon_weight != "auto" and not float(a.recon_weight) > 0:
            raise ValueError("--recon-weight is 'auto' or a positive weight")
        if (a.pool != "tail" or a.queue or a.imix or a.projector or a.entropy_units or a.hard_negatives or a.supervise
                or a.critic_weights or a.remainder_units or a.init_run is not None):
            raise ValueError("--recon-weight follows the recipe's TailCode InfoNCE (stage 206)")
    if a.init_run is not None and (a.init != "cold" or a.pool == "gap" or a.content_units is None or a.remainder_units):
        raise ValueError("--init-run needs init cold, TailCode pooling and --content-units, without --remainder-units")
    if a.uniform and a.code_batches:
        raise ValueError("--uniform and --code-batches are different batch rules")
    if a.real and (a.supervise or not (a.uniform or a.code_batches)):
        raise ValueError(
            "--real needs --uniform or --code-batches (the default batches match anatomy labels) and not --supervise"
        )
    if a.gauge != "batch" and a.pool == "gap":
        raise ValueError("--gauge applies to TailCode, so to --pool tail or gapnorm")
    if a.decorrelate and a.pool == "gap":
        raise ValueError("--decorrelate needs --pool tail or gapnorm")
    if a.group_dropout and (a.pool != "tail" or a.queue):
        raise ValueError("--group-dropout needs --pool tail and no --queue")
    if not 0 <= a.group_dropout <= 0.5:
        raise ValueError("--group-dropout is a fraction of steps per group, at most 0.5")
    if a.patch_weight is not None and a.patch_weight < 0:
        raise ValueError("--patch-weight cannot be negative")
    if a.contrastive_loss_type == "barlow_twins" and (
        a.patch_weight != 0 or a.queue or a.hard_negatives or a.half_views is not None or a.decorrelate
    ):
        raise ValueError(
            "Barlow Twins needs --patch-weight 0 and cannot be combined with "
            "--queue, --hard-negatives, --half-views or --decorrelate"
        )
    if a.shared_jitter and not (a.jitter or a.rotate):
        raise ValueError("--shared-jitter needs --jitter or --rotate")
    if a.content_units is not None and (a.pool == "gap" or a.patch_weight != 0):
        raise ValueError("--content-units needs tail, regional_tail or gapnorm pooling and --patch-weight 0")
    if a.content_units is not None and (a.content_units < 1 or a.decorrelate):
        raise ValueError("--content-units must be positive, and --decorrelate's weights assume the recipe's 14 units")
    if a.hard_negatives < 0 or (a.hard_negatives and (a.pool == "gap" or a.queue)):
        raise ValueError("--hard-negatives must be non-negative and needs --pool tail or gapnorm without --queue")
    if a.remainder_units is None and any(
        v is not None for v in (a.remainder_neighbours, a.remainder_every, a.remainder_weight, a.remainder_space)
    ):
        raise ValueError(
            "--remainder-neighbours, --remainder-every, --remainder-weight and --remainder-space need --remainder-units"
        )
    if a.remainder_units is not None and (
        a.remainder_units < 1
        or a.pool == "gap"
        or a.patch_weight != 0
        or not a.uniform
        or a.contrastive_loss_type != "infonce"
        or a.queue
        or a.hard_negatives
        or a.half_views is not None
        or a.decorrelate
        or a.group_dropout
    ):
        raise ValueError(
            "--remainder-units must be positive and needs --pool tail or gapnorm, --patch-weight 0, --uniform and "
            "InfoNCE, without --queue, --hard-negatives, --half-views, --decorrelate or --group-dropout"
        )
    if a.scanner_batches and not a.code_batches:  # stage 442
        raise ValueError("--scanner-batches needs --code-batches")
    same_weight = None if a.same_code == "auto" else float(a.same_code)
    if (same_weight is not None and not (np.isfinite(same_weight) and same_weight >= 0)) or (same_weight != 0 and not (a.recon_only and (a.move or a.look))):
        raise ValueError("--same-code must be nonnegative or auto, and needs --recon-only and --move or --look")
    if same_weight is None and not a.continue_from:
        raise ValueError("--same-code auto needs --continue-from")
    if a.continue_from and (a.backbone != "ae" or a.init != "cold" or a.seed is None):
        raise ValueError("--continue-from needs --backbone ae, init cold and --seed")
    if (a.move or a.look or a.continue_from) and (
        a.residual or a.queue or a.half_views is not None or a.remainder_units or a.predict_weight or a.harmonic_weight or a.imix or a.projector
    ):
        raise ValueError("--move, --look and --continue-from are for the plain scan-only networks")
    args = run_args()
    if a.lr is not None:  # stage 353
        if not (np.isfinite(a.lr) and a.lr > 0):
            raise ValueError("--lr must be finite and positive")
        args.lr = a.lr
        print("learning rate", args.lr, "(stage 353)", flush=True)
    if a.batch_size is not None:  # stage 404
        if a.batch_size < 2:
            raise ValueError("--batch-size must be at least 2")
        args.batch_size = a.batch_size
        print("batch size", args.batch_size, "(stage 404)", flush=True)
    if a.remainder_units is not None:
        a.remainder_neighbours = args.batch_size - 1 if a.remainder_neighbours is None else a.remainder_neighbours
        a.remainder_every = 500 if a.remainder_every is None else a.remainder_every
        a.remainder_weight = 1.0 if a.remainder_weight is None else a.remainder_weight
        a.remainder_space = a.remainder_space or "main"
        if a.remainder_neighbours < args.batch_size - 1 or a.remainder_every < 1 or a.remainder_weight <= 0:
            raise ValueError(
                f"--remainder-neighbours must be at least {args.batch_size - 1}, --remainder-every and "
                "--remainder-weight positive"
            )
    if a.code_neighbours is not None and (not a.code_batches or a.code_neighbours < args.batch_size - 1):
        raise ValueError(f"--code-neighbours sizes --code-batches' neighbourhoods, at least {args.batch_size - 1}")
    if (a.half_views is None) != (a.half_units is None):
        raise ValueError("--half-views and --half-units go together")
    width = args.content_channels if a.content_units is None else a.content_units
    if a.half_views is not None and (
        not a.half_views
        or set(a.half_views) - set("xyz")
        or len(set(a.half_views)) != len(a.half_views)
        or a.pool not in ("tail", "gapnorm")
        or a.gauge != "batch"
        or a.queue
        or not 1 <= a.half_units < width
    ):
        raise ValueError(
            "--half-views takes distinct axes among x, y, z and needs --pool tail or gapnorm with the BatchNorm gauge,"
            f" no --queue, and 1 <= --half-units < {width}"
        )
    if a.supervise and (
        a.pool == "gap"
        or a.patch_weight != 0
        or a.contrastive_loss_type != "infonce"
        or a.queue
        or a.hard_negatives
        or a.decorrelate
        or a.half_views is not None
        or a.remainder_units is not None
    ):
        raise ValueError(
            "--supervise needs TailCode pooling, --patch-weight 0 and InfoNCE, and none of --queue, --hard-negatives,"
            " --decorrelate, --half-views or --remainder-units"
        )
    if a.critic_weights is None and a.critic_lr is not None:
        raise ValueError("--critic-lr needs --critic-weights")
    if a.critic_weights is not None:
        a.critic_lr = 1e-3 if a.critic_lr is None else a.critic_lr
        if (
            a.pool == "gap"
            or a.contrastive_loss_type != "infonce"
            or a.queue
            or a.hard_negatives
            or a.half_views is not None
            or a.supervise
            or (a.critic_weights != "main" and a.remainder_units is None)
            or not a.critic_lr > 0
        ):
            raise ValueError(
                "--critic-weights needs TailCode pooling and InfoNCE, none of --queue, --hard-negatives, --half-views or"
                " --supervise, and a positive --critic-lr; remainder and both need --remainder-units"
            )
    if not (np.isfinite(a.predict_weight) and a.predict_weight >= 0):
        raise ValueError("--predict-weight must be finite and non-negative")
    if not a.predict_weight and (
        a.predict_momentum is not None or a.predict_ridge is not None or a.predict_hidden or a.predict_target != "gap"
    ):
        raise ValueError(
            "--predict-momentum, --predict-ridge, --predict-hidden and --predict-target need --predict-weight"
        )
    if a.predict_hidden < 0:
        raise ValueError("--predict-hidden is a hidden width, 0 for the linear map alone")
    if a.predict_weight:
        a.predict_momentum = 0.996 if a.predict_momentum is None else a.predict_momentum
        a.predict_ridge = 0.1 if a.predict_ridge is None else a.predict_ridge
        if (
            a.pool == "gap"
            or a.contrastive_loss_type != "infonce"
            or a.queue
            or a.supervise
            or not 0 <= a.predict_momentum < 1
            or not (np.isfinite(a.predict_ridge) and a.predict_ridge > 0)
        ):
            raise ValueError(
                "--predict-weight needs TailCode pooling and InfoNCE, neither --queue nor --supervise, a momentum in"
                " [0, 1) and a positive ridge"
            )
    if a.predict_batches == "uniform" and (
        not a.predict_weight
        or a.gauge != "batch"
        or a.patch_weight != 0
        or a.half_views is not None
        or a.remainder_units is not None
        or a.group_dropout
        or a.shared_jitter
    ):
        raise ValueError(
            "--predict-batches uniform needs a positive --predict-weight, --gauge batch and --patch-weight 0,"
            " without --half-views, --remainder-units, --group-dropout or --shared-jitter"
        )
    if a.harmonic_weight < 0 or a.harmonic_hidden < 1 or not a.harmonic_lr > 0:
        raise ValueError("--harmonic-weight must be nonnegative, and --harmonic-hidden and --harmonic-lr positive")
    if a.harmonic_weight and (
        a.pool == "gap"
        or a.gauge != "batch"
        or a.contrastive_loss_type != "infonce"
        or a.patch_weight != 0
        or a.queue
        or a.supervise
        or a.half_views is not None
        or a.remainder_units is not None
        or a.group_dropout
        or a.shared_jitter
    ):
        raise ValueError(
            "--harmonic-weight needs TailCode pooling, --gauge batch, InfoNCE and --patch-weight 0, without --queue,"
            " --supervise, --half-views, --remainder-units, --group-dropout or --shared-jitter"
        )
    if a.tau is not None and (
        not (np.isfinite(a.tau) and a.tau > 0)
        or a.pool == "gap"
        or a.contrastive_loss_type != "infonce"
        or a.patch_weight != 0
        or a.queue
        or a.supervise
        or a.hard_negatives
        or a.entropy_units is not None
        or a.critic_weights is not None
        or a.half_views is not None
        or a.remainder_units is not None
    ):
        raise ValueError(
            "--tau must be positive and needs TailCode pooling, InfoNCE and --patch-weight 0, without --queue,"
            " --supervise, --hard-negatives, --entropy-units, --critic-weights, --half-views or --remainder-units"
        )
    if a.projector is not None and (
        a.projector < 1
        or a.pool == "gap"
        or a.contrastive_loss_type != "infonce"
        or a.patch_weight != 0
        or a.queue
        or a.supervise
        or a.hard_negatives
        or a.entropy_units is not None
        or a.critic_weights is not None
        or a.half_views is not None
        or a.remainder_units is not None
        or a.tau is not None
        or a.harmonic_weight
    ):
        raise ValueError(
            "--projector must be positive and needs TailCode pooling, InfoNCE and --patch-weight 0, without --queue,"
            " --supervise, --hard-negatives, --entropy-units, --critic-weights, --half-views, --remainder-units, --tau"
            " or --harmonic-weight"
        )
    if a.imix and (
        a.pool == "gap"
        or a.contrastive_loss_type != "infonce"
        or a.patch_weight != 0
        or a.predict_batches != "same"
        or a.queue
        or a.supervise
        or a.hard_negatives
        or a.entropy_units is not None
        or a.critic_weights is not None
        or a.half_views is not None
        or a.remainder_units is not None
        or a.tau is not None
        or a.projector is not None
        or a.decorrelate
        or a.group_dropout
        or a.harmonic_weight
    ):
        raise ValueError(
            "--imix needs TailCode pooling, InfoNCE, --patch-weight 0 and --predict-batches same, without --queue,"
            " --supervise, --hard-negatives, --entropy-units, --critic-weights, --half-views, --remainder-units, --tau,"
            " --projector, --decorrelate, --group-dropout or --harmonic-weight"
        )
    if a.tau_cycle is not None and (
        a.tau_cycle < 2
        or a.tau is not None
        or a.imix
        or a.projector is not None
        or a.pool == "gap"
        or a.contrastive_loss_type != "infonce"
        or a.patch_weight != 0
        or a.queue
        or a.supervise
        or a.hard_negatives
        or a.entropy_units is not None
        or a.critic_weights is not None
        or a.half_views is not None
        or a.remainder_units is not None
    ):
        raise ValueError(
            "--tau-cycle needs a period of at least 2 steps, TailCode pooling, InfoNCE and --patch-weight 0, without"
            " --tau, --imix, --projector, --queue, --supervise, --hard-negatives, --entropy-units, --critic-weights,"
            " --half-views or --remainder-units"
        )
    if a.linear_head and (a.pool == "gap" or a.init_run is not None):
        raise ValueError("--linear-head needs TailCode pooling and no --init-run")
    if a.entropy_units is not None and (
        a.pool == "gap"
        or a.patch_weight != 0
        or a.contrastive_loss_type != "infonce"
        or not 1 <= a.entropy_units < width
        or a.queue
        or a.hard_negatives
        or a.critic_weights is not None
        or a.half_views is not None
        or a.remainder_units is not None
        or a.supervise
        or a.decorrelate
    ):
        raise ValueError(
            f"--entropy-units needs TailCode pooling, --patch-weight 0, InfoNCE and 1 <= N < the code's {width} units,"
            " and none of --queue, --hard-negatives, --critic-weights, --half-views, --remainder-units, --supervise"
            " or --decorrelate"
        )
    resume_file, resumed = None, None
    if a.resume_every:  # stage 301
        resume_file = a.out / "resume.pt"
        if resume_file.exists():
            resumed = torch.load(resume_file, map_location="cpu", weights_only=False)
            here, mine = resume_gpu(a.device), trainer_sha()
            if (resumed["gpu"], resumed["trainer"]) != (here, mine):
                print(
                    f"resume refused: {resume_file} was written by trainer {resumed['trainer']} on {resumed['gpu']};"
                    f" this is trainer {mine} on {here}",
                    flush=True,
                )
                return 3
    if resumed is None:
        a.out.mkdir(parents=True, exist_ok=False)
    if a.t1key == "t1_04":
        args.synthetic_lesion_t1_value = 0.4
    if a.seed is not None:
        args.seed, args.model_seed, args.loader_seed = a.seed, a.seed, a.seed + 10000
    if a.patch_weight is not None:
        args.patch_loss_weight = a.patch_weight
    args.contrastive_loss_type = a.contrastive_loss_type
    if a.contrastive_loss_type == "barlow_twins":
        args.standardize_code = False  # Barlow Twins standardizes the code internally.
    tau_scale = 1.0
    if a.tau is not None:  # SupCon's convention: the term keeps the recipe's gradient scale at any temperature
        tau_scale, args.tau = a.tau / args.tau, a.tau
        print("global InfoNCE temperature", args.tau, "scaled by", tau_scale, flush=True)
    base_tau = args.tau
    if a.tau_cycle is not None:
        print(f"temperature cycle: {TAU_MAX} down to {base_tau} and back every {a.tau_cycle} steps, the term scaled by"
              " the step's temperature over the recipe's; evaluations at the recipe's", flush=True)
    if a.projector:
        print("projector head between the content units and the global InfoNCE, hidden", a.projector, flush=True)
    if a.imix:
        if not (getattr(args, "standardize_code", False) and getattr(args, "cross_view_negs_only", False)):
            raise ValueError("--imix follows the recipe's standardized cross-view InfoNCE (reference/flags.txt)")
        print("i-Mix: one view mixed each step (T1 on odd steps, FLAIR on even), lam ~ Beta(1, 1), soft targets", flush=True)
    if a.linear_head:
        print("linear head: TailCode's head is one linear map in place of the two-layer MLP", flush=True)
    print(
        "seed", args.seed, "global loss", args.contrastive_loss_type, "patch weight", args.patch_loss_weight, flush=True
    )
    if a.code_neighbours or a.hard_negatives:
        print("code neighbours", a.code_neighbours, "hard negatives", a.hard_negatives, flush=True)
    if a.half_views:
        print("half views along", a.half_views, "units shared with FLAIR", a.half_units, flush=True)
    if a.backbone_scale is not None:  # stage 205 N
        args.hidden_channels = int(round(args.hidden_channels * a.backbone_scale))
        args.res_channels = int(round(args.res_channels * a.backbone_scale))
        print("backbone scaled by", a.backbone_scale, "hidden channels", args.hidden_channels, "residual channels",
              args.res_channels, flush=True)
    torch.manual_seed(args.model_seed)
    model = T.build_encoder(args)
    if (a.predict_batches == "uniform" or a.harmonic_weight) and any(
        isinstance(module, nn.modules.batchnorm._BatchNorm) and module.track_running_stats for module in model.modules()
    ):
        raise ValueError(
            "--predict-batches uniform and --harmonic-weight do not support backbone BatchNorm running statistics"
        )
    if a.residual:
        widen_input(model)
    if a.init != "cold":
        state = torch.load(a.init, map_location="cpu")["model"]
        keep = {
            k[len("encoder.") :]: v
            for k, v in state.items()
            if k.startswith("encoder.encoder.") or k.startswith("encoder.encoder_v1.")
        }
        result = model.load_state_dict(keep, strict=False)
        print("loaded", len(keep), "unexpected", result.unexpected_keys, flush=True)
    model = model.to(a.device)
    units = args.content_channels if a.content_units is None else a.content_units
    rest = a.remainder_units or 0
    pool = None
    if a.backbone == "ae":  # stage 222 E: the autoencoder's encoder per view; its linear map's outputs are the code
        edge = int(np.load(f"{a.bank}/train_{a.t1key}.npy", mmap_mode="r").shape[-1])
        pool = ae_arm(model, args.model_seed, 2 if a.residual or a.cut_residual else 1, edge, units).to(a.device)
        if a.cut_residual:  # stage 267 R
            cut_residual_channel(model)
            print("input: the scan alone; E512's untrained weights with the residual channel's removed", flush=True)
        if a.shared_encoder:  # stage 267 W
            model.encoder_v1 = model.encoder
            print("one encoder shared by both views", flush=True)
        if a.vicreg:  # stage 267 V
            import vicreg267

            print(vicreg267.line(), flush=True)
        model = model.to(a.device)
        print("backbone: stage 157's autoencoder encoder per view, edge", edge, "code units", units, flush=True)
    elif a.pool != "gap":
        thresholds = () if a.pool == "gapnorm" else TailCode.THRESHOLDS
        latent = units + rest + args.latent_dim - args.content_channels
        pool = TailCode(
            interior_cells(a.bank),
            channels=args.hidden_channels,
            dropout=a.head_dropout or 0.0,
            latent=latent,
            thresholds=thresholds,
            gauge=a.gauge,
            units=units + rest,
            regional=a.pool == "regional_tail",
            linear_head=a.linear_head,
        )
        pool.main = units  # the main loss's slice; remainder units follow it
        if a.init_run is not None:
            start = torch.load(a.init_run, map_location="cpu")
            model.load_state_dict(start["model"])
            pool.load_state_dict(start["pool"])
            print("started from", a.init_run, json.dumps(start.get("compression", {}).get("units")), flush=True)
        pool = pool.to(a.device)
        print("interior cells", int(pool.keep.sum()), "tail thresholds", pool.thresholds, "gauge", a.gauge, flush=True)
        print("code units", units, flush=True)
        if a.entropy_units:
            other = units - a.entropy_units
            print(
                f"bridge: InfoNCE on the first {a.entropy_units} units, alignment alone on the other {other}",
                flush=True,
            )
        if rest:
            print(
                "remainder units",
                rest,
                "neighbours",
                a.remainder_neighbours,
                "rebuilt every",
                a.remainder_every,
                "weight",
                a.remainder_weight,
                "built on",
                "the main units" if a.remainder_space == "main" else "both views' GAP",
                flush=True,
            )
    args.content_channels = units  # the loss's slice; --content-units widens TailCode's head, not the backbone's
    critic = nn.ModuleDict()
    for term, width in (("main", units), ("remainder", rest)):
        if a.critic_weights in (term, "both"):
            critic[term] = CriticWeights(width).to(a.device)
    if len(critic):
        print("critic weights on", ", ".join(critic), "learning rate", a.critic_lr, flush=True)
    if a.frozen_backbone:
        for name, parameter in model.named_parameters():
            if name.startswith("encoder."):
                parameter.requires_grad_(False)
    train = Bank(a.bank, "train", a.t1key, residual=a.residual, real=a.real)
    scanner_group = None  # stage 442
    if a.scanner_batches:
        scanner_group, scanner_names = scanner_table(a.scanner_batches, "train", len(train))
        print("one scanner group a batch:", ", ".join(f"{n} {c}" for n, c in zip(scanner_names, np.bincount(scanner_group, minlength=len(scanner_names)))), flush=True)
    disturber, disturb_rng = None, None
    readout, volume = None, None
    if a.supervise:
        with torch.random.fork_rng(devices=[]):  # the readout's init leaves every later draw as in a run without it
            readout = nn.ModuleList(nn.Linear(units, 1) for _ in range(2)).to(a.device)
        volume = (float(train.vox.mean()), float(train.vox.std()))
        print(
            "supervised on the rendered lesion volume (a diagnostic, with labels): mean",
            round(volume[0], 1),
            "SD",
            round(volume[1], 1),
            flush=True,
        )
    decoders, target_model, whitening = None, None, None
    if a.predict_weight:
        target_model = copy.deepcopy(model).eval().requires_grad_(False)
        first = np.arange(min(256, len(train)))
        sample = [
            prediction_target(
                target_model, train.images(first[s : s + args.batch_size], a.device), a.predict_target, pool.keep
            )
            for s in range(0, len(first), args.batch_size)
        ]
        whitening = TargetWhitening(torch.cat(sample, 1), a.predict_ridge)
        with torch.random.fork_rng(devices=[]):  # the maps' init leaves every later draw as in a run without them
            decoders = prediction_decoders(units, sample[0].shape[-1], a.predict_hidden).to(a.device)
        print(
            "cross-view prediction weight",
            a.predict_weight,
            "maps",
            f"linear + MLP {a.predict_hidden}" if a.predict_hidden else "linear",
            "target",
            a.predict_target,
            "momentum",
            a.predict_momentum,
            "whitening ridge",
            a.predict_ridge,
            "batches",
            a.predict_batches,
            "initial target spread",
            whitening.spread(),
            flush=True,
        )
    harmonic, harmonic_optimizer = None, None
    if a.harmonic_weight:
        with torch.random.fork_rng(devices=[]):  # the critic's init leaves every later draw as in a run without it
            harmonic = HarmonicCritic(units, a.harmonic_hidden).to(a.device)
        harmonic_optimizer = torch.optim.Adam(harmonic.parameters(), lr=a.harmonic_lr)
        print(
            "harmonic penalty weight",
            a.harmonic_weight,
            "critic hidden",
            a.harmonic_hidden,
            "learning rate",
            a.harmonic_lr,
            "on a separate uniform batch",
            flush=True,
        )
    projector = None
    if a.projector:
        with torch.random.fork_rng(devices=[]):  # the head's init leaves every later draw as in a run without it
            projector = Projector(units, a.projector).to(a.device)
        print(f"projector head {units} -> {a.projector} -> {units}, shared by both views, identity at the start", flush=True)
    halves = None if a.half_views is None else half_masks(a.bank, a.half_views, train.t1.shape[-1], a.device)
    test = Bank(a.bank, "val" if a.real else "test", a.t1key, a.test_subjects, a.residual, a.real)
    seen = Bank(a.bank, "train", a.t1key, len(test), a.residual, a.real) if a.real else None
    scored = {}  # --real: no labels, so the neighbourhood spreads go unlogged
    if not a.real:
        scored = {
            "anatomy": train.zc[:, ANATOMY],
            "lesion_position": batch_price.lesion_centroid(np.load(f"{a.bank}/train_cells.npy", mmap_mode="r")),
            "burden": train.vox[:, None],
        }
    batching = {"spread": None}

    def rebuild(neighbours, seed):
        """Batches from these neighbourhoods; the spread is each block's mean SD among a subject's neighbours over its
        population SD (1 = no matching), for the log only."""
        batching["sampler"] = cb.NeighbourhoodBatchSampler(neighbours, args.batch_size, seed, 0.0)
        batching["built"], batching["drawn"] = (neighbours, seed), 0  # stage 301: where a resume rebuilds it from
        batching["spread"] = {k: round(float((v[neighbours].std(1) / v.std(0)).mean()), 3) for k, v in scored.items()}

    if not a.uniform and not a.code_batches:
        rebuild(cb.nearest_neighbours(train.zc[:, ANATOMY], args.stratify_neighbours), args.loader_seed)
    if a.continue_from:  # stage 442: draws that the network's first training did not have
        args.seed, args.loader_seed = args.seed + 10**6, args.loader_seed + 10**6
    rng = np.random.default_rng(args.seed)
    aug = np.random.default_rng(None if args.seed is None else args.seed + 1)
    if a.move or a.look:  # stage 442
        import disturb442

        disturb_rng = np.random.default_rng(None if args.seed is None else args.seed + 6)
        disturber = disturb442.Disturber(disturb_rng, a.steps, a.move, disturb442.STRONG if a.look else None)
        print(disturber.line(), flush=True)
    remainder = {"sampler": None, "spread": None}
    aug_rest = np.random.default_rng(None if args.seed is None else args.seed + 2)
    mixer = np.random.default_rng(None if args.seed is None else args.seed + 5)  # --imix's lam and partners only
    predict_subjects, predict_aug = None, None
    if a.predict_batches == "uniform" or harmonic is not None:
        predict_subjects = np.random.default_rng(None if args.seed is None else args.seed + 3)
        predict_aug = np.random.default_rng(None if args.seed is None else args.seed + 4)

    def rebuild_remainder(step):
        """Neighbourhoods for the remainder units' batches, on both views' current main-unit code or backbone GAP."""
        feats = features(model, train, a.device, pool=pool)
        if a.remainder_space == "gap":
            space = np.concatenate(feats["gap"], 1)
        else:
            space = np.concatenate([c[:, :units] for c in feats["code"]], 1)
        neighbours = cb.nearest_neighbours(space, a.remainder_neighbours)
        remainder["sampler"] = cb.NeighbourhoodBatchSampler(neighbours, args.batch_size, args.loader_seed + step, 0.0)
        remainder["spread"] = {k: round(float((v[neighbours].std(1) / v.std(0)).mean()), 3) for k, v in scored.items()}

    def rest_batches():
        while True:
            current = remainder["sampler"]
            for batch in current:
                yield batch
                if remainder["sampler"] is not current:
                    break

    def batches():
        while True:
            if a.uniform:
                yield rng.choice(len(train), args.batch_size, replace=False)
                continue
            current = batching["sampler"]
            for batch in current:
                yield batch
                if batching["sampler"] is not current:
                    break

    source = batches()
    rest_source = rest_batches() if rest else None
    recon, recon_w = None, None
    if a.recon_weight is not None:  # stage 206
        with torch.random.fork_rng(devices=[]):  # the decoders' init leaves every later draw as in a run without them
            recon = nn.ModuleList(ReconDecoder(units, train.t1.shape[-1]) for _ in range(2)).to(a.device)
        recon_w = None if a.recon_weight == "auto" else float(a.recon_weight)
        print("reconstruction term: each view's code rebuilds its clean scan, weight",
              "set at step 1 to the global term's value" if recon_w is None else recon_w, flush=True)
        if a.recon_only:
            print("reconstruction only (stage 222 A; stage 228 P with --backbone ae): the global InfoNCE is logged and"
                  " trains nothing", flush=True)
    parameters = [q for q in model.parameters() if q.requires_grad]
    if recon is not None:
        parameters += list(recon.parameters())
    if pool is not None:
        parameters += list(pool.parameters())
    if readout is not None:
        parameters += list(readout.parameters())
    if decoders is not None:
        parameters += list(decoders.parameters())
    if projector is not None:
        parameters += list(projector.parameters())
    if len(critic):
        groups = [{"params": parameters}, {"params": list(critic.parameters()), "lr": a.critic_lr, "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
    else:
        if a.weight_decay is not None:  # stage 205 W
            optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=a.weight_decay)
            print("AdamW weight decay", a.weight_decay, flush=True)
        else:
            optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    queue = None
    if a.queue > 0:
        queue = NegativeQueue(a.queue, units, a.device)
        gauge = CodeGauge(units, a.device)
        momentum_model = copy.deepcopy(model).eval()
        momentum_pool = None if pool is None else copy.deepcopy(pool).eval()
        for frozen in (momentum_model, momentum_pool):
            if frozen is not None:
                frozen.requires_grad_(False)
    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}
    if a.predict_batches == "uniform":
        report["prediction_batch_note"] = (
            "Separate uniform subjects and independent jitter; same shared head and exported units. "
            "Contrastive batches alone update pool statistics; both codes remain batch-standardized. "
            "Gradients accumulate for one optimizer step; whitening and teacher each update once per step."
        )
        print(report["prediction_batch_note"], flush=True)
    if volume is not None:
        report["volume_mean_sd"] = list(volume)

    def record(step, terms):
        row = {"step": step, "loss": terms}
        if a.real:
            readouts = {"train": train, "shift": a.jitter, "degrees": a.rotate, "shared": a.shared_jitter}
            row["heldout"] = evaluate_real(model, test, seen, a.device, pool, args, readouts=readouts)
        else:
            row["test"] = evaluate(model, test, a.device, pool)
        if a.recon_only:  # stage 222 A: the held-out reconstruction loss of the exported code, clean images
            row["heldout_recon"] = heldout_recon(model, pool, recon, test, units, a.device)
        row["spread"] = batching["spread"]
        if rest:
            row["remainder_spread"] = remainder["spread"]
        if len(critic):
            row["critic_weights"] = {k: [round(float(w), 4) for w in v()] for k, v in critic.items()}
        if whitening is not None:
            row["target_spread"] = whitening.spread()
        if projector is not None:
            row["projector_linear_r2"] = projector_linearity(
                projector, features(model, test, a.device, pool=pool)["code"], a.device
            )
        report["history"].append(row)
        (a.out / "report.json").write_text(json.dumps(report, indent=1))
        if "heldout_recon" in row:
            print(f"step {step:5d} held-out reconstruction loss {row['heldout_recon']:.5f}", flush=True)
        if a.real:
            h = row["heldout"]
            print(
                f"step {step:5d} val top-1 {h['top1']['mean']:.3f} (train {h['train_top1']['mean']:.3f}) "
                f"top-1@{args.batch_size} {h['top1_32']:.3f} | GAP top-1 {h['gap_top1']:.3f} | held-out loss "
                f"{h['heldout_loss']:.3f} | rank T1 {h['effective_rank']['t1']:.1f} FLAIR "
                f"{h['effective_rank']['flair']:.1f} | unit r {h['cross_view_code_r']:.2f} | modality linear "
                f"{h['modality_probe']['normalized_linear']:.2f} rbf {h['modality_probe']['normalized_rbf']:.2f} "
                f"centred {h['modality_probe']['mean_centered_rbf']:.2f} | {terms}",
                flush=True,
            )
            if "readouts" in h:
                parts = []
                for name, r in h["readouts"].items():
                    among = f"top-1 {r['top1']['mean']:.3f} " if "top1" in r else ""
                    centred = (
                        f" centred {r['modality_probe']['mean_centered_rbf']:.2f}" if "modality_probe" in r else ""
                    )
                    parts.append(f"{name} {among}@{args.batch_size} {r['top1_32']:.3f}{centred}")
                print(f"step {step:5d} readouts: " + " | ".join(parts), flush=True)
        else:
            t = row["test"]
            print(
                f"step {step:5d} code volume R2 T1 {t['t1']['code_volume_r2']:+.3f} FLAIR {t['flair']['code_volume_r2']:+.3f} | "
                f"GAP {t['t1']['gap_volume_r2']:+.3f} {t['flair']['gap_volume_r2']:+.3f} | "
                f"T1 brain {t['t1']['code_brain']:.2f} vent {t['t1']['code_ventricle']:.2f} thick {t['t1']['code_thickness']:.2f} "
                f"temp {t['t1']['code_temporal']:.2f} | {terms}",
                flush=True,
            )
        if projector is not None:
            linear = row["projector_linear_r2"]
            print(f"step {step:5d} head output from the code, linear R2 T1 {linear[0]:.3f} FLAIR {linear[1]:.3f}", flush=True)
        if len(critic):
            print(
                f"step {step:5d} critic weights "
                + " ".join(f"{k} min {min(w):.2f} max {max(w):.2f}" for k, w in row["critic_weights"].items()),
                flush=True,
            )

    if a.continue_from:  # stage 442
        saved = torch.load(a.continue_from, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        pool.load_state_dict(saved["pool"])
        if (recon is not None) != ("recon" in saved):
            raise ValueError("--continue-from: a network of the other kind")
        if recon is not None:
            recon.load_state_dict(saved["recon"]["decoders"])
            recon_w = saved["recon"]["weight"]
        print("continued from a saved network of step", saved["step"], "with a fresh optimiser at learning rate", args.lr, "| rebuilding weight", recon_w, flush=True)
        del saved
        if same_weight is None:  # the share of the loss that the penalty has is then alike whatever the scale of the rebuilding loss
            start_loss = 2 * heldout_recon(model, pool, recon, Bank(a.bank, "train", a.t1key, 320, a.residual, a.real), units, a.device)
            same_weight = SAME_SHARE * start_loss
            print(f"two-versions penalty: weight {same_weight:.5f}, {SAME_SHARE:g} x the saved network's rebuilding loss on 320 undisturbed training people, T1 and FLAIR added ({start_loss:.5f})", flush=True)
    if resumed is None:
        record(0, {})
    model.train()
    if pool is not None:
        pool.train()
    start = time.time()
    keep = {}
    last = {}
    first_step = 1
    resume_parts = {  # stage 301: every network whose weights, buffers or train/eval flags the next step reads
        "model": model,
        "pool": pool,
        "readout": readout,
        "critic": critic if len(critic) else None,
        "decoders": decoders,
        "target_model": target_model,
        "harmonic": harmonic,
        "projector": projector,
        "recon": recon,
    }
    resume_parts = {k: v for k, v in resume_parts.items() if v is not None}
    resume_streams = {
        "rng": rng,
        "aug": aug,
        "aug_rest": aug_rest,
        "mixer": mixer,
        "predict_subjects": predict_subjects,
        "predict_aug": predict_aug,
        "disturb": disturb_rng,
    }
    resume_streams = {k: v for k, v in resume_streams.items() if v is not None}
    resume_optimizers = {"main": optimizer}
    if harmonic_optimizer is not None:
        resume_optimizers["harmonic"] = harmonic_optimizer
    resume_on_cuda = torch.device(a.device).type == "cuda"
    if resumed is not None:  # stage 301
        if resumed["args"] != report["args"]:
            resume_changed = sorted(
                k for k in set(resumed["args"]) | set(report["args"])
                if resumed["args"].get(k) != report["args"].get(k)
            )
            print(
                f"resume refused: {resume_file} was written with other arguments ({', '.join(resume_changed)})",
                flush=True,
            )
            return 3
        if set(resumed["modules"]) != set(resume_parts) or set(resumed["streams"]) != set(resume_streams):
            raise ValueError(f"{resume_file} holds other parts or streams than this run builds")
        for k, module in resume_parts.items():
            module.load_state_dict(resumed["modules"][k])
            resume_flags = resumed["modes"][k]
            resume_members = list(module.modules())
            if len(resume_flags) != len(resume_members):
                raise ValueError(f"{resume_file}: {k} has another structure")
            for member, flag in zip(resume_members, resume_flags):
                member.training = flag
        for k, resume_opt in resume_optimizers.items():
            resume_opt.load_state_dict(resumed["optimizers"][k])
        if whitening is not None:
            for k, v in resumed["whitening"].items():
                setattr(whitening, k, v)
        resume_drawn = 0
        if resumed["batching"] is not None:  # the sampler as built, then the batches it had already given
            resume_kept = resumed["batching"]
            rebuild(resume_kept["neighbours"].numpy(), resume_kept["seed"])
            source = batches()
            for _ in range(resume_kept["drawn"]):
                next(source)
            resume_drawn = batching["drawn"] = resume_kept["drawn"]
        for k, g in resume_streams.items():
            g.bit_generator.state = resumed["streams"][k]
        np.random.set_state(resumed["numpy_global"])
        random.setstate(resumed["python"])
        torch.set_rng_state(resumed["torch_cpu"])
        if resume_on_cuda:
            torch.cuda.set_rng_state_all(resumed["torch_cuda"])
        keep, last, recon_w = dict(resumed["keep"]), dict(resumed["last"]), resumed["recon_w"]
        start = time.time() - resumed["elapsed"]
        report["history"] = [row for row in resumed["history"] if row["step"] <= resumed["step"]]
        (a.out / "report.json").write_text(json.dumps(report, indent=1))
        first_step = resumed["step"] + 1
        print(
            f"resumed at step {resumed['step']} from {resume_file.name} (stage 301; trainer {resumed['trainer']},"
            f" {resumed['gpu']}); {resume_drawn} batches drawn again from the sampler built at its last rebuild",
            flush=True,
        )
        del resumed

    def save_resume(step):
        """Stage 301: everything the next step reads, written to a temporary file and then renamed over resume.pt."""
        state = {
            "step": step,
            "args": report["args"],
            "gpu": resume_gpu(a.device),
            "trainer": trainer_sha(),
            "modules": {k: v.state_dict() for k, v in resume_parts.items()},
            "modes": {k: [m.training for m in v.modules()] for k, v in resume_parts.items()},
            "optimizers": {k: v.state_dict() for k, v in resume_optimizers.items()},
            "whitening": None if whitening is None else {k: v for k, v in vars(whitening).items() if torch.is_tensor(v)},
            "streams": {k: g.bit_generator.state for k, g in resume_streams.items()},
            "numpy_global": np.random.get_state(),
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if resume_on_cuda else None,
            "batching": None
            if "built" not in batching
            else {
                "neighbours": torch.from_numpy(np.ascontiguousarray(batching["built"][0])),
                "seed": int(batching["built"][1]),
                "drawn": int(batching["drawn"]),
            },
            "keep": dict(keep),
            "last": dict(last),
            "recon_w": recon_w,
            "elapsed": time.time() - start,
            "history": report["history"],
        }
        part = resume_file.with_name(resume_file.name + ".part")
        torch.save(state, part)
        os.replace(part, resume_file)

    for step in range(first_step, a.steps + 1):
        if a.tau_cycle is not None:
            args.tau = float(cycled_tau(step, base_tau, a.tau_cycle))
            tau_scale = args.tau / base_tau
        if a.code_batches and (step - 1) % a.code_batches == 0:
            codes = features(model, train, a.device, pool=pool)["code"]
            size = args.stratify_neighbours if a.code_neighbours is None else a.code_neighbours
            if scanner_group is None:
                rebuild(cb.nearest_neighbours(np.concatenate(codes, 1), size), args.loader_seed + step)
            else:  # stage 442
                rebuild(group_neighbours(np.concatenate(codes, 1), scanner_group, size), args.loader_seed + step)
            print(f"step {step:5d} code neighbourhoods rebuilt, spread {batching['spread']}", flush=True)
        if rest and (step - 1) % a.remainder_every == 0:
            rebuild_remainder(step)
            print(f"step {step:5d} remainder neighbourhoods rebuilt, spread {remainder['spread']}", flush=True)
        indices = np.asarray(next(source))
        batching["drawn"] = batching.get("drawn", 0) + 1  # stage 301
        x = train.images(indices, a.device)
        whole_t1 = x[: len(indices)]
        clean = x
        if disturber is not None:  # stage 442
            x = disturber(x, step)
        if a.jitter or a.rotate:
            x = jitter(x, a.jitter, a.rotate, aug, a.shared_jitter)
        if a.group_dropout:
            u = aug.random()
            pool.drop = "tails" if u < a.group_dropout else "gap" if u < 2 * a.group_dropout else None
        if queue is not None:
            h = model._encode(x, 2, None)
            queries = torch.stack(global_code(model, pool, h, x)[:, :units].chunk(2))
            pair = queries
            with torch.no_grad():
                momentum_code = global_code(momentum_model, momentum_pool, momentum_model._encode(x, 2, None), x)
                keys = torch.stack(momentum_code[:, :units].chunk(2))
            gauge.update(queries.detach())
            ids = torch.as_tensor(indices, device=a.device)
            terms = {"global": queue_infonce(queries, keys, queue, ids, gauge, args.tau)}
        elif pool is None:
            _, loss, terms = T.training_objective(model, x, args, sim, crit, x[:, :1] != 0)
        else:
            h = model._encode(x, 2, None)
            code = pool(h)
            pair = torch.stack(code[:, :units].chunk(2))
            if a.supervise:
                guess = torch.cat([head(part) for head, part in zip(readout, code[:, :units].chunk(2))])[:, 0]
                target = (train.vox[indices] - volume[0]) / volume[1]
                target = torch.as_tensor(target, dtype=guess.dtype, device=guess.device).repeat(2)
                terms = {"supervised": F.mse_loss(guess, target)}
                with torch.no_grad():  # the recipe's loss on this code, logged for comparison and not trained
                    terms["global"] = T.contrastive_loss(code, model, args, sim, crit, None)
            elif a.hard_negatives:
                terms = {"hard": hard_negative_infonce(code, units, args.tau, a.hard_negatives, sim)}
                with torch.no_grad():  # the recipe's loss, for comparison with every other arm
                    terms["global"] = T.contrastive_loss(code, model, args, sim, crit, None)
            elif "main" in critic:
                terms = {"global": hard_negative_infonce(code, units, args.tau, 0.0, sim, critic["main"]())}
                with torch.no_grad():  # the equal-weight loss, for comparison with every other arm
                    terms["unweighted"] = T.contrastive_loss(code, model, args, sim, crit, None)
            elif a.entropy_units:
                terms = {"bridge": bridge_infonce(code, units, a.entropy_units, args.tau, sim)}
                with torch.no_grad():  # the recipe's loss on this code, for comparison with every other arm
                    terms["global"] = T.contrastive_loss(code, model, args, sim, crit, None)
            elif projector is not None:
                terms = {"projected": T.contrastive_loss(torch.cat(list(projector(pair))), model, args, sim, crit, None)}
                with torch.no_grad():  # the recipe's loss on the code itself, for comparison with every other arm
                    terms["global"] = T.contrastive_loss(code, model, args, sim, crit, None)
            elif a.imix:
                b = len(indices)
                view = 0 if step % 2 else 1  # T1 on odd steps, FLAIR on even ones
                lam = float(mixer.beta(1.0, 1.0))
                partner = mixer.permutation(b)
                part = x[view * b : (view + 1) * b]
                mixed = lam * part + (1 - lam) * part[torch.as_tensor(partner, device=part.device)]
                hm = model._encode(mixed, 1, view)
                code_m = pool.head(pool.pooled_view(hm, view, update=False))[:, :units]
                terms = {"imix": imix_infonce(code_m, pair[1 - view], partner, lam, args.tau, sim)}
                with torch.no_grad():  # the recipe's loss on the clean pass, for comparison with every other arm
                    terms["global"] = T.contrastive_loss(code, model, args, sim, crit, None)
            elif a.vicreg:  # stage 267 V: VICReg on the code as output trains; the recipe's InfoNCE is logged only
                trained, parts = vicreg267.vicreg(pair[0], pair[1])
                terms = {"vicreg": trained, **parts}
                with torch.no_grad():  # the recipe's loss on this code, for gate L and comparison with every other arm
                    terms["global"] = T.contrastive_loss(code, model, args, sim, crit, None)
            else:
                terms = {"global": T.contrastive_loss(code, model, args, sim, crit, None)}
            if halves is not None:
                b = len(indices)
                mask = halves[torch.as_tensor(aug.integers(0, len(halves), b), device=a.device)]
                x3 = torch.cat([whole_t1 * mask, mask], 1)  # the mask rides along so it moves with the image
                if a.jitter or a.rotate:
                    x3 = jitter(x3, a.jitter, a.rotate, aug)
                seen = F.avg_pool3d(x3[:, -1:], 4)[:, 0] > 0.5
                h3 = model._encode(x3[:, :-1], 1, 0)
                half = pool.head(pool.pooled_view(h3, 0, visible=seen, update=False))
                terms["half"] = hard_negative_infonce(torch.cat([code[b:], half]), a.half_units, args.tau, 0.0, sim)
            if rest:
                xr = train.images(np.asarray(next(rest_source)), a.device)
                if a.jitter or a.rotate:
                    xr = jitter(xr, a.jitter, a.rotate, aug_rest, a.shared_jitter)
                hr = model._encode(xr, 2, None)
                coder = torch.cat(
                    [pool.head(pool.pooled_view(part, view, update=False)) for view, part in enumerate(hr.chunk(2))]
                )
                weight = critic["remainder"]() if "remainder" in critic else None
                terms["remainder"] = hard_negative_infonce(coder[:, units:], rest, args.tau, 0.0, sim, weight)
        if queue is not None or pool is not None:
            if a.supervise:
                loss = terms["supervised"]
            else:
                loss = terms["hard"] if a.hard_negatives else terms["bridge"] if a.entropy_units else terms["global"]
                if a.vicreg:  # stage 267 V
                    loss = terms["vicreg"]
                if projector is not None:
                    loss = terms["projected"]
                if a.imix:
                    loss = terms["imix"]
                if tau_scale != 1.0:
                    loss = tau_scale * loss
            if halves is not None:
                loss = loss + terms["half"]
            if rest:
                loss = loss + a.remainder_weight * terms["remainder"]
            if args.patch_loss_weight > 0:
                pooled = model._patch_pool(h, args.train_patch_grid).transpose(1, 2)
                patches = model.patch_readout(pooled).transpose(1, 2)
                terms["patch"] = T.patch_contrastive_loss(patches, model, args, sim, crit, x[:, :1] != 0, None, None)
                loss = loss + args.patch_loss_weight * terms["patch"]
        if recon is not None:  # stage 206: each view's exported code rebuilds its own clean scan
            b = len(indices)
            terms["recon"] = terms_recon = sum(
                recon_loss(recon[v](code[v * b : (v + 1) * b, :units]), clean[v * b : (v + 1) * b, :1]) for v in range(2)
            ) / 2
            if recon_w is None:
                recon_w = float(loss.detach()) / max(float(terms["recon"].detach()), 1e-12)
                print("reconstruction weight set at step", step, "to", recon_w, flush=True)
            if a.recon_only:  # stage 222 A: the other terms are logged, not trained
                terms = {name: value.detach() for name, value in terms.items()}
                loss = recon_w * terms_recon
                if same_weight:  # stage 442
                    other = disturber(clean, step)
                    if a.jitter or a.rotate:
                        other = jitter(other, a.jitter, a.rotate, aug, a.shared_jitter)
                    second = pool(model._encode(other, 2, None))[:, :units]
                    same = sum(
                        (code[v * b : (v + 1) * b, :units] - second[v * b : (v + 1) * b]).square().mean()
                        / code[v * b : (v + 1) * b, :units].var(0, unbiased=False).mean().clamp_min(1e-12)
                        for v in range(2)
                    ) / 2
                    terms["same"] = same.detach()
                    loss = loss + same_weight * same
            else:
                loss = loss + recon_w * terms["recon"]
        if a.decorrelate:
            terms["decor"] = cross_view_decorrelation(*pair)
            loss = loss + a.decorrelate * terms["decor"]
        if a.predict_batches == "same" and decoders is not None:
            gap = prediction_target(target_model, clean, a.predict_target, pool.keep)
            whitening.update(gap)
            terms["predict"] = cross_view_prediction(pair, whitening(gap), decoders)
            loss = loss + a.predict_weight * terms["predict"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if a.predict_batches == "uniform" or harmonic is not None:
            terms = {name: value.detach() for name, value in terms.items()}
            del h, code, pair, loss, x, clean, whole_t1
            _, uniform_clean, uniform_images = draw_prediction_batch(
                train, args.batch_size, a.device, predict_subjects, predict_aug, a.jitter, a.rotate
            )
            uniform_pair = prediction_code(model, pool, uniform_images, units)
            extra = 0.0
            if a.predict_batches == "uniform":
                gap = prediction_target(target_model, uniform_clean, a.predict_target, pool.keep)
                whitening.update(gap)
                terms["predict"] = cross_view_prediction(uniform_pair, whitening(gap), decoders)
                extra = extra + a.predict_weight * terms["predict"]
                del gap
            if harmonic is not None:
                terms["harmonic"], fit = harmonic_term(uniform_pair, harmonic, harmonic_optimizer)
                terms.update(fit)
                extra = extra + a.harmonic_weight * terms["harmonic"]
            extra.backward()
            del uniform_pair, uniform_clean, uniform_images, extra
        torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)
        optimizer.step()
        if target_model is not None:
            momentum_update(model, target_model, a.predict_momentum)
        if queue is not None:
            momentum_update(model, momentum_model, a.queue_momentum)
            if pool is not None:
                momentum_update(pool, momentum_pool, a.queue_momentum)
            queue.push(keys, ids)
        if a.tau_cycle is not None:
            terms["tau"] = args.tau
            args.tau = base_tau  # evaluations and code-batch rebuilds read the recipe's temperature
        for name, value in terms.items():
            keep[name] = keep.get(name, 0.0) + float(value) / 50
        if step % 50 == 0:
            print(
                f"step {step:5d} " + " ".join(f"{k} {v:.3f}" for k, v in keep.items()) + " "
                f"{(time.time() - start) / step:.2f}s/step",
                flush=True,
            )
            last = dict(keep)
            keep = {}
        if step % a.every == 0 or step == a.steps:
            record(step, last)
            state = {"model": model.state_dict(), "step": step}
            if pool is not None:
                state["pool"] = pool.state_dict()
            if readout is not None:
                state["readout"] = readout.state_dict()
            if len(critic):
                state["critic"] = critic.state_dict()
            if decoders is not None:
                state["predict"] = {
                    "decoders": decoders.state_dict(),
                    "whitening": whitening.state(),
                    "hidden": a.predict_hidden,
                    "batches": a.predict_batches,
                }
            if harmonic is not None:
                state["harmonic"] = harmonic.state_dict()
            if projector is not None:
                state["projector"] = {"head": projector.state_dict(), "hidden": a.projector}
            if recon is not None:
                state["recon"] = {"decoders": recon.state_dict(), "weight": recon_w}
            torch.save(state, a.out / "model.pt")
            if a.keep_checkpoints:
                torch.save(state, a.out / f"model_{step:05d}.pt")
        if a.resume_every and step % a.resume_every == 0 and step < a.steps:
            save_resume(step)
    print("DONE", flush=True)
    if resume_file is not None:
        resume_file.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
