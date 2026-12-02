"""Render the vector-prediction pilot's exact recipe into memmaps, with lesion labels, at chosen T1 lesion values.

Same subjects in every array. fixed_reference comes from the training split and is reused for val and test, as
training.encoder_burden_control does. FLAIR does not depend on the T1 lesion value.

    python out/burden_feasibility_20261102/bank.py BANK_DIR [--t1-values 0.0 0.4] [--radius R] [--temporal-sigma S]
        [--nuisance] [--causal] [--field lesion|smooth|off] [--gain on|off]
--nuisance turns off --synthetic-clean-content, so the deformation and fissure fields add fine anatomy every subject has.
--field replaces the renderer's per-view multiplicative field (1 + 0.15 x noise drawn on a 16^3 grid, so it varies every
~4 voxels, about a lesion's size; real scanner bias fields vary over centimetres). off: none, as after perfect bias
correction; smooth: the same draw averaged onto a 4^3 grid at the same strength, varying over ~16 voxels. Either way the
renderer draws the same random numbers, so the anatomy, lesion, style and noise of every subject are unchanged.
--gain off renders every scan at gain 1 (z_style[0] read as 0), so tissue and lesion contrast no longer vary from scan
to scan, as after perfect intensity normalization. The bias, noise level, field and every random draw are unchanged.
--causal draws the content latents from an SCM over the factors the renderer uses (CAUSAL_EDGES; z_content[3:5] are
unused with the burden target, so they stay unconnected rather than act as hidden mediators) and writes
causal_adj.npy (9 x 9, parent by child).
--lesion-position fixed (a diagnostic) puts the lesion at the white-matter voxel nearest FIXED_CENTRE that can hold it,
instead of at its drawn position, so the lesion's position is no longer a latent of its own: it moves only with the
anatomy. The position is still drawn, so every other latent, the lesion's size and every image's style are unchanged.
--lesion-position sections (stage 87) keeps a coarse position: the lesion goes to the white-matter voxel nearest the one
of SECTION_CENTRES closest to the position the renderer drew for it, so the position is reduced to one of four
sections, again with no new random draw.
Writes {split}_{t1_00,t1_04,flair}.npy (float16), {split}_{zc,vox}.npy, {split}_cells.npy (16^3 mean load).
"""

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

import training.encoder_args as encoder_args
import training.main_conv_synthetic as T

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
RES = 64
WORKERS = int(os.environ.get("BANK_WORKERS", 8))
T1_KEYS = {0.0: "t1_00", 0.4: "t1_04"}
# --causal: brain -> ventricle -> burden -> temporal <- thickness <- brain, temporal -> sulcal, and lr on its own.
# Indices are z_content's; every edge runs from a lower to a higher index, the order the sampler draws in.
CAUSAL_FACTORS = {0: "brain", 1: "ventricle", 2: "burden", 5: "thickness", 6: "temporal", 7: "lr", 8: "sulcal"}
CAUSAL_EDGES = ((0, 1), (1, 2), (0, 5), (2, 6), (5, 6), (6, 8))
# --lesion-position fixed: the 64^3 voxel that leaves the lesion centre least spread under set_position's rule, chosen
# on 200 training subjects of the causal bank: total SD 2.7 voxels against 12.1 with drawn positions; 56% of subjects
# get exactly this voxel.
FIXED_CENTRE = (27, 22, 37)
# --lesion-position sections: k-means (k = 4, seed 0) of the drawn lesion positions of bank_causal_nofield's 2,000
# training subjects (each the load-weighted centre of its 16^3 train_cells, in 64^3 voxels), rounded; each centre's
# section held 23-27% of them.
SECTION_CENTRES = ((23, 27, 32), (24, 37, 31), (40, 32, 37), (40, 31, 27))


def causal_scm(seed):
    """build_content_scm's structure on CAUSAL_EDGES: each child is leaky_relu of a unit-norm random weighting of its
    parents, plus noise (eval.synthetic.synthetic_dataset.sample_content_from_scm)."""
    adj = np.zeros((9, 9), dtype=bool)
    for parent, child in CAUSAL_EDGES:
        adj[parent, child] = True
    gen = torch.Generator().manual_seed(seed)
    parents, weights = {}, {}
    for d in range(9):
        parents[d] = np.flatnonzero(adj[:, d]).tolist()
        w = torch.randn(len(parents[d]), generator=gen) if parents[d] else torch.tensor([])
        weights[d] = w / (w.norm() + 1e-8) if parents[d] else w
    return {"adj": adj, "parents": parents, "weights": weights, "n_dims": 9}


def set_field(renderer, field):
    """--field off|smooth on one renderer: its _seeded_noise draws only the multiplicative field."""
    if field == "lesion":
        return

    def noise(scale, gen, device):
        size = renderer.res // scale
        grid = torch.randn(1, 1, size, size, size, generator=gen, device=device)
        if field == "off":
            return torch.zeros((renderer.res,) * 3, device=device)
        grid = F.avg_pool3d(grid, 4) * 8.0
        return F.interpolate(grid, size=(renderer.res,) * 3, mode="trilinear", align_corners=False)[0, 0]

    renderer._seeded_noise = noise


def set_gain(renderer, gain):
    """--gain off on one renderer: render_modality reads each view's gain latent z_style[0] as 0, so the gain is 1."""
    if gain == "on":
        return
    real = renderer.render_modality

    def render_modality(tissue_map, lesion_load, z_style, *a, **k):
        z_style = z_style.clone()
        z_style[0] = 0.0
        return real(tissue_map, lesion_load, z_style, *a, **k)

    renderer.render_modality = render_modality


def fixed_quantiles(white, spacing, reach, target):
    """The placement quantiles at which the renderer's _burden_in_white_matter puts one lesion at the voxel nearest
    ``target`` (64^3 indices) whose full-size sphere fits inside the white matter ``white``, with the renderer's own
    admissible set and its x, y|x, z|x,y choice. None if no voxel fits (the renderer then raises its own error)."""
    positions = np.argwhere(white)
    if not len(positions):
        return None
    lower, upper = positions.min(0), positions.max(0) + 1
    box = white[tuple(slice(int(a), int(c)) for a, c in zip(lower, upper))]
    admissible = distance_transform_edt(np.pad(box, 1), sampling=spacing)[1:-1, 1:-1, 1:-1] > reach + 1e-7
    if not admissible.any():
        return None
    cells = np.argwhere(admissible)
    ix, iy, iz = cells[np.argmin(np.linalg.norm(cells + lower - np.asarray(target), axis=1))]

    def quantile(counts, i):
        cumulative = np.cumsum(counts, dtype=np.int64)
        return ((cumulative[i - 1] if i else 0) + 0.5) / cumulative[-1]

    return [
        [quantile(admissible.sum((1, 2)), ix), quantile(admissible[ix].sum(1), iy), quantile(admissible[ix, iy], iz)]
    ]


def drawn_voxel(white, spacing, reach, quantiles):
    """The voxel (64^3 indices) where the renderer's _burden_in_white_matter puts one lesion for its placement
    ``quantiles`` (x, y, z), by the renderer's own admissible set and x, y|x, z|x,y choice. None if no voxel fits."""
    positions = np.argwhere(white)
    if not len(positions):
        return None
    lower, upper = positions.min(0), positions.max(0) + 1
    box = white[tuple(slice(int(a), int(c)) for a, c in zip(lower, upper))]
    admissible = distance_transform_edt(np.pad(box, 1), sampling=spacing)[1:-1, 1:-1, 1:-1] > reach + 1e-7
    if not admissible.any():
        return None

    def choose(counts, quantile):
        cumulative = np.cumsum(counts, dtype=np.int64)
        return int(np.searchsorted(cumulative, quantile * cumulative[-1], side="right"))

    qx, qy, qz = (float(v) for v in np.asarray(quantiles, dtype=np.float64).reshape(3))
    ix = choose(admissible.sum((1, 2)), qx)
    iy = choose(admissible[ix].sum(1), qy)
    iz = choose(admissible[ix, iy], qz)
    return lower + np.array([ix, iy, iz])


def section_of(voxel):
    """The index of the SECTION_CENTRES entry nearest a 64^3 voxel."""
    return int(np.argmin(np.linalg.norm(np.asarray(SECTION_CENTRES) - np.asarray(voxel), axis=1)))


def set_position(renderer, position):
    """--lesion-position fixed or sections on one renderer: its one lesion goes to the admissible voxel nearest
    FIXED_CENTRE, or nearest the section centre closest to its drawn position, in place of the drawn placement
    quantiles. The sphere, its size and its containment stay the renderer's own."""
    if position == "random":
        return
    if renderer.lesion_count != 1:
        raise ValueError(f"--lesion-position {position} places one lesion")
    real = renderer._burden_in_white_matter
    spacing = 2.0 / (renderer.res - 1)
    reach = renderer.lesion_radius + spacing / 2

    def place(tissue_map, burden, quantiles):
        white = tissue_map.detach().cpu().numpy() == 2
        target = FIXED_CENTRE
        if position == "sections":
            drawn = drawn_voxel(white, spacing, reach, quantiles.detach().double().cpu().numpy()[0])
            target = None if drawn is None else SECTION_CENTRES[section_of(drawn)]
        q = None if target is None else fixed_quantiles(white, spacing, reach, target)
        return real(tissue_map, burden, quantiles if q is None else torch.tensor(q, dtype=torch.float64))

    renderer._burden_in_white_matter = place


def run_args(t1_value, radius=None, sigma=None, nuisance=False, causal=False):
    flags = (HERE / "reference" / "flags.txt").read_text().split()
    args = encoder_args.parse_args(flags)
    args.cache = False
    args.synthetic_lesion_t1_value = t1_value
    if radius is not None:
        args.synthetic_lesion_radius = radius
    if sigma is not None:
        args.synthetic_temporal_sigma = sigma
    if nuisance:
        args.synthetic_clean_content = False
    if causal:
        args.synthetic_causal = True
    return args


def arrays(root, split, n, t1_values, mode="r+"):
    shapes = {
        **{T1_KEYS[v]: ((n, RES, RES, RES), np.float16) for v in t1_values},
        "flair": ((n, RES, RES, RES), np.float16),
        "zc": ((n, 9), np.float32),
        "vox": ((n,), np.float32),
        "cells": ((n, 16, 16, 16), np.float32),
    }
    out = {}
    for key, (shape, dtype) in shapes.items():
        path = f"{root}/{split}_{key}.npy"
        if mode == "w+":
            np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape).flush()
        else:
            out[key] = np.load(path, mmap_mode=mode)
    return out


def chunk(job):
    root, split, start, stop, options = job
    torch.set_num_threads(1)
    n = options["sizes"][split]
    t1_values = options["t1_values"]
    out = arrays(root, split, n, t1_values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for first, t1_value in zip((True, False), t1_values):
            args = run_args(t1_value, options["radius"], options["sigma"], options["nuisance"], options["causal"])
            train = T.make_dataset(args, "train", options["sizes"]["train"])
            if options["causal"]:
                train._inner.scm = causal_scm(args.seed)
            set_field(train._inner.renderer, options["field"])
            set_gain(train._inner.renderer, options["gain"])
            set_position(train._inner.renderer, options.get("position", "random"))
            train[0]
            ds = T.make_dataset(args, split, n)
            if options["causal"]:
                ds._inner.scm = causal_scm(args.seed)
            set_field(ds._inner.renderer, options["field"])
            set_gain(ds._inner.renderer, options["gain"])
            set_position(ds._inner.renderer, options.get("position", "random"))
            ds[0]
            ds._fixed_mean, ds._fixed_scale = train._fixed_mean, train._fixed_scale
            inner = ds._inner
            real = inner.renderer.render_structure
            kept = {}

            def structure(*a, real=real, kept=kept, **k):
                tissue, load = real(*a, **k)
                kept["load"] = load
                return tissue, load

            inner.renderer.render_structure = structure
            for i in range(start, stop):
                item = ds[i]
                out[T1_KEYS[t1_value]][i] = item["image"][0][0].numpy().astype(np.float16)
                if first:
                    load = kept["load"].float()
                    out["flair"][i] = item["image"][1][0].numpy().astype(np.float16)
                    out["zc"][i] = np.asarray(item["gt_latents"]["z_content"], dtype=np.float32)[:9]
                    out["cells"][i] = F.avg_pool3d(load[None, None], 4)[0, 0].numpy()
                    out["vox"][i] = float(load.sum())
    for array in out.values():
        array.flush()
    return split, start, stop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--t1-values", type=float, nargs="+", default=[0.0, 0.4], choices=sorted(T1_KEYS))
    p.add_argument("--radius", type=float, default=None)
    p.add_argument("--temporal-sigma", type=float, default=None)
    p.add_argument("--nuisance", action="store_true")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--field", choices=("lesion", "smooth", "off"), default="lesion")
    p.add_argument("--gain", choices=("on", "off"), default="on")
    p.add_argument("--lesion-position", choices=("random", "fixed", "sections"), default="random")
    p.add_argument("--sizes", type=int, nargs=3, default=[2000, 400, 1000], metavar=("TRAIN", "VAL", "TEST"))
    a = p.parse_args()
    os.makedirs(a.root, exist_ok=True)
    options = {
        "sizes": dict(zip(SPLITS, a.sizes)),
        "t1_values": a.t1_values,
        "radius": a.radius,
        "sigma": a.temporal_sigma,
        "nuisance": a.nuisance,
        "causal": a.causal,
        "field": a.field,
        "gain": a.gain,
        "position": a.lesion_position,
    }
    if a.causal:
        np.save(f"{a.root}/causal_adj.npy", causal_scm(run_args(a.t1_values[0]).seed)["adj"])
    jobs = []
    for split, n in options["sizes"].items():
        arrays(a.root, split, n, a.t1_values, "w+")
        step = max(1, n // (WORKERS * 2))
        jobs += [(a.root, split, s, min(s + step, n), options) for s in range(0, n, step)]
    with ProcessPoolExecutor(WORKERS) as pool:
        for done in pool.map(chunk, jobs):
            print("done", done, flush=True)
    print("BANK DONE", flush=True)


if __name__ == "__main__":
    main()
