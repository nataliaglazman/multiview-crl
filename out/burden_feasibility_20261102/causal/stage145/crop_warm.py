"""Stage 145, step C (rules in HANDOFF section 6, written 7 Dec about 11:10, and their implementation notes, written
before any step C run): crop training. One code block per crop of stage 137 (revision 1), each trained only to match
its crop across the two views.

Each subject's T1 (t1_04) and FLAIR, each with its normative residual as a second channel (the recipe's --residual),
is cut to each crop in the bank's space: voxels outside the crop set to zero, the crop's mask riding along as a third
channel. Each view is then moved by the recipe's jitter (up to 2 voxels) and rotation (up to 3 degrees per axis), one
transform per subject and view, shared by its four crops, so the two views of a crop show the same tissue but cannot be
matched voxel for voxel. (Cutting after the jitter would show the two views different tissue in L, a shell thinner
than the jitter.) The recipe's backbone, one per view, reads each crop's bounding box, padded by MARGIN voxels for the
jitter and rounded outward to the backbone's stride. Each crop has its own TailCode, the recipe's pool (averages and
normative tail means, per-view running statistics and BatchNorm gauges, one head shared by the two views), pooling
over the cells that hold any of the crop's voxels: the visible path --half-views uses, with "any" in place of its
"half", since L fills no cell by half. Its first UNITS outputs are the crop's block.

The loss is the mean over the four crops of the recipe's InfoNCE between the T1 block and the FLAIR block (cosine on
batch-standardized units, tau .1, cross-view negatives). No term pairs different crops. Batches are the recipe's code
neighbourhoods: an anchor and 31 of its nearest training subjects on the current 32-unit code of both views, rebuilt
every 500 steps, with no labels. Seeds follow the recipe's rule: init S, batch order S + 10000, augmentation S + 1.
Optimizer, learning rate and clipping are the recipe's (reference/flags.txt). The recipe's code is warm.py at sha256
69506dc9... (commit 1bf7c96, the cluster's tracked copy that trained every A100 recipe run). This file imports it and
changes nothing in it.

    python crop_warm.py BANK OUT cold STEPS EVERY [--seed S] [--units 8] [--code-batches 500] [--code-neighbours 31]
        [--jitter 2] [--rotate 3] [--t1key t1_04] [--device D] [--test-subjects 1000]
    python crop_warm.py export RUN OUT.npz [--untrained] [--device D]
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WARM_SHA = "69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd"
CROPS = ("V", "L", "T", "C")
MASKS = HERE / "crop_masks.npz"
MARGIN = 8  # voxels: the jitter moves a crop's voxels by at most about 5.6 per axis, plus 1 of interpolation
STRIDE = 4  # the conv backbone's downscale factor (reference/flags.txt)
COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # the seven factors the renderer draws (bank.CAUSAL_FACTORS)
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def root():
    """The folder holding the recipe's reference/flags.txt: out/burden_feasibility_20261102 on either machine."""
    for folder in HERE.parents:
        if (folder / "reference" / "flags.txt").exists():
            return folder
    raise SystemExit(f"no reference/flags.txt above {HERE}")


def load_warm():
    """The recipe's warm.py (sha256 69506dc9...) as the module ``warm``: the cluster's tracked copy, or, on the PC,
    whose warm.py has moved on, the copy beside this file. Its reference/ is the one beside the tracked copy."""
    module = sys.modules.get("warm")
    if module is not None and getattr(module, "RECIPE_SHA", None) == WARM_SHA:
        return module
    base = root()
    for path in (base / "warm.py", HERE / "warm_1bf7c96.py"):
        if path.exists() and sha256(path) == WARM_SHA:
            spec = importlib.util.spec_from_file_location("warm", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["warm"] = module
            spec.loader.exec_module(module)
            module.HERE = base
            module.RECIPE_SHA = WARM_SHA
            module.RECIPE_PATH = str(path)
            return module
    raise SystemExit(f"no warm.py with the recipe's sha256 {WARM_SHA[:8]}... in {base} or {HERE}")


def crop_masks(path=MASKS):
    with np.load(path) as m:
        return {c: np.asarray(m[c], bool) for c in CROPS}


def boxes(masks, margin=MARGIN, stride=STRIDE):
    """Per crop, its bounding box padded by ``margin`` voxels and rounded outward to ``stride``: [(lo, hi)] per axis."""
    out = {}
    for c, m in masks.items():
        idx = np.argwhere(m)
        lo = np.maximum((idx.min(0) - margin) // stride * stride, 0)
        hi = np.minimum(-(-(idx.max(0) + 1 + margin) // stride) * stride, np.array(m.shape))
        out[c] = [(int(a), int(b)) for a, b in zip(lo, hi)]
    return out


def box_slices(box):
    return tuple(slice(a, b) for a, b in box)


def box_keep(interior, box, stride=STRIDE):
    """The recipe's interior cells (16^3, flattened) restricted to the box's cells, flattened in the box's order."""
    n = round(len(interior) ** (1 / 3))
    grid = np.asarray(interior, bool).reshape(n, n, n)
    return grid[tuple(slice(a // stride, b // stride) for a, b in box)].flatten()


def mask_tensors(masks, device):
    return [torch.from_numpy(masks[c].astype(np.float32))[None, None].to(device) for c in CROPS]


def visible(mask):
    """(N, d, h, w) cells of the stride grid that hold any voxel of the (N, 1, D, H, W) mask (above .5 after jitter)."""
    return F.max_pool3d((mask > 0.5).to(mask.dtype), STRIDE)[:, 0] > 0


def cut(x, masks_t, box, warm=None, shift=0.0, degrees=0.0, rng=None):
    """Per crop, the (N, channels, box) images with voxels outside the crop zeroed, and their (N, cells) visible cells.
    With ``shift`` or ``degrees``, the recipe's jitter moves each row's crops by one transform, after the cut."""
    n, channels = x.shape[:2]
    if not (shift or degrees):
        out = {}
        for c, m in zip(CROPS, masks_t):
            s = (slice(None), slice(None)) + box_slices(box[c])
            mb = m[s]
            seen = visible(mb)
            out[c] = ((x[s] * mb).contiguous(), seen.expand(n, *seen.shape[1:]))
        return out
    stack = torch.cat([torch.cat([x * m, m.expand(n, 1, *m.shape[2:])], 1) for m in masks_t], 1)
    stack = warm.jitter(stack, shift, degrees, rng)
    out = {}
    for i, c in enumerate(CROPS):
        part = stack[(slice(None), slice((channels + 1) * i, (channels + 1) * (i + 1))) + box_slices(box[c])]
        out[c] = (part[:, :channels].contiguous(), visible(part[:, channels:]))
    return out


def blocks(model, pools, crops):
    """Per crop, the (2B, latent) head output of view-major cut images: the recipe's backbone, then the crop's pool."""
    out = {}
    for c, (image, seen) in crops.items():
        h = model._encode(image, 2, None)
        parts = [pools[c].pooled_view(hv, v, visible=sv) for v, (hv, sv) in enumerate(zip(h.chunk(2), seen.chunk(2)))]
        out[c] = torch.cat([pools[c].head(p) for p in parts], 0)
    return out


def build(warm, seed, units, t1key, bank, device):
    """The recipe's settings, backbone and widened input at seed ``seed``'s init, and one TailCode per crop."""
    import training.main_conv_synthetic as T

    args = warm.run_args()
    if t1key == "t1_04":
        args.synthetic_lesion_t1_value = 0.4
    args.seed, args.model_seed, args.loader_seed = seed, seed, seed + 10000
    args.patch_loss_weight = 0.0
    args.contrastive_loss_type = "infonce"
    torch.manual_seed(args.model_seed)
    model = T.build_encoder(args)
    warm.widen_input(model)
    model = model.to(device)
    box = boxes(crop_masks())
    interior = warm.interior_cells(bank)
    latent = units + args.latent_dim - args.content_channels
    pools = torch.nn.ModuleDict(
        {c: warm.TailCode(box_keep(interior, box[c]), latent=latent, units=units) for c in CROPS}
    ).to(device)
    args.content_channels = units  # the loss's slice of each crop's head
    return args, model, pools, box


@torch.no_grad()
def codes(model, pools, bank, device, masks_t, box, units, batch=32):
    """Per view, the (n, len(CROPS) * units) code, the crops' blocks in CROPS order, in eval mode."""
    states = [(m, m.training) for m in (model, pools)]
    for m, _ in states:
        m.eval()
    rows = [[], []]
    for start in range(0, len(bank), batch):
        x = bank.images(np.arange(start, min(start + batch, len(bank))), device)
        out = blocks(model, pools, cut(x, masks_t, box))
        code = torch.cat([out[c][:, :units] for c in CROPS], 1).cpu().numpy()
        for v, part in enumerate(np.split(code, 2)):
            rows[v].append(part)
    for m, flag in states:
        m.train(flag)
    return [np.concatenate(r) for r in rows]


@torch.no_grad()
def calibrate(model, pools, bank, device, masks_t, box, subjects=960, size=32):
    """Fill untrained pools' per-cell statistics and gauges from training subjects, as cumulative averages, without
    touching a weight (causal_bundle.calibrate's rule, per crop)."""
    for pool in pools.values():
        for gauge in pool.gauges:
            gauge.reset_running_stats()
            gauge.momentum = None
        pool.train()
    for i, start in enumerate(range(0, min(subjects, len(bank)), size)):
        for pool in pools.values():
            pool.momentum = 1 / (i + 1)
        x = bank.images(np.arange(start, min(start + size, len(bank))), device)
        for c, (image, seen) in cut(x, masks_t, box).items():
            h = model._encode(image, 2, None)
            for v, (hv, sv) in enumerate(zip(h.chunk(2), seen.chunk(2))):
                pools[c].pooled_view(hv, v, visible=sv)
    pools.eval()


def evaluate(code, zc, units, ridge):
    """Per view, ridge R2 (5 folds) of each factor from each crop's block and from the whole code; the blocks' mean
    absolute cross-view unit correlation."""
    row = {}
    for v, view in enumerate(("t1", "flair")):
        cell = {}
        for i, c in enumerate(CROPS + ("all",)):
            z = code[v] if c == "all" else code[v][:, i * units : (i + 1) * units]
            cell[c] = {n: ridge(z, zc[:, j]) for n, j in zip(NAMES, COLUMNS)}
        row[view] = cell
    row["cross_view_r"] = {}
    for i, c in enumerate(CROPS):
        a, b = (code[v][:, i * units : (i + 1) * units] for v in range(2))
        row["cross_view_r"][c] = float(np.mean(np.abs(np.diag(np.corrcoef(a.T, b.T)[:units, units:]))))
    return row


def train(a):
    warm = load_warm()
    import batch_price

    import data.cluster_batches as cb
    import training.main_conv_synthetic as T

    if a.init != "cold":
        raise SystemExit("crop training starts cold")
    if a.code_neighbours < 31:
        raise SystemExit("--code-neighbours is at least the batch size minus one, 31")
    a.out.mkdir(parents=True, exist_ok=False)
    args, model, pools, box = build(warm, a.seed, a.units, a.t1key, a.bank, a.device)
    masks = crop_masks()
    masks_t = mask_tensors(masks, a.device)
    cells = {c: int(visible(m[(slice(None), slice(None)) + box_slices(box[c])]).sum()) for c, m in zip(CROPS, masks_t)}
    inside = {c: int(p.keep.sum()) for c, p in pools.items()}
    print("seed", args.seed, "units per crop", a.units, "code", a.units * len(CROPS), "per view", flush=True)
    print("recipe warm.py", warm.RECIPE_PATH, "sha256", WARM_SHA[:12], "masks sha256", sha256(MASKS)[:12], flush=True)
    for c in CROPS:
        print(f"crop {c}: voxels {int(masks[c].sum())} box {box[c]} visible cells {cells[c]} interior cells in box "
              f"{inside[c]}", flush=True)
    train_bank = warm.Bank(a.bank, "train", a.t1key, residual=True)
    test_bank = warm.Bank(a.bank, "test", a.t1key, a.test_subjects, True)
    scored = {
        "anatomy": train_bank.zc[:, warm.ANATOMY],
        "lesion_position": batch_price.lesion_centroid(np.load(f"{a.bank}/train_cells.npy", mmap_mode="r")),
        "burden": train_bank.vox[:, None],
    }
    batching = {}

    def rebuild(neighbours, seed):
        """Batches from these neighbourhoods; the spread (for the log only) as warm.py's."""
        batching["sampler"] = cb.NeighbourhoodBatchSampler(neighbours, args.batch_size, seed, 0.0)
        batching["spread"] = {k: round(float((v[neighbours].std(1) / v.std(0)).mean()), 3) for k, v in scored.items()}

    def batches():
        while True:
            current = batching["sampler"]
            for batch in current:
                yield batch
                if batching["sampler"] is not current:
                    break

    aug = np.random.default_rng(args.seed + 1)
    source = batches()
    parameters = list(model.parameters()) + list(pools.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    report = {
        "args": {k: str(v) for k, v in vars(a).items()},
        "stage": "145 C",
        "warm": warm.RECIPE_PATH,
        "warm_sha256": WARM_SHA,
        "masks_sha256": sha256(MASKS),
        "crops": list(CROPS),
        "boxes": box,
        "visible_cells": cells,
        "interior_cells_in_box": inside,
        "units": a.units,
        "history": [],
    }

    def record(step, terms):
        code = codes(model, pools, test_bank, a.device, masks_t, box, a.units)
        row = {"step": step, "loss": terms, "test": evaluate(code, test_bank.zc, a.units, warm.ridge)}
        row["spread"] = batching.get("spread")
        report["history"].append(row)
        (a.out / "report.json").write_text(json.dumps(report, indent=1))
        t = row["test"]
        parts = []
        for c in CROPS + ("all",):
            best = max(NAMES, key=lambda n: min(t["t1"][c][n], t["flair"][c][n]))
            parts.append(f"{c} {best} {t['t1'][c][best]:.2f}/{t['flair'][c][best]:.2f}")
        print(f"step {step:5d} best factor per block (T1/FLAIR R2): " + " | ".join(parts)
              + f" | cross-view r {' '.join(f'{v:.2f}' for v in t['cross_view_r'].values())} | {terms}", flush=True)

    record(0, {})
    model.train()
    pools.train()
    start = time.time()
    keep, last = {}, {}
    for step in range(1, a.steps + 1):
        if (step - 1) % a.code_batches == 0:
            code = codes(model, pools, train_bank, a.device, masks_t, box, a.units)
            rebuild(cb.nearest_neighbours(np.concatenate(code, 1), a.code_neighbours), args.loader_seed + step)
            print(f"step {step:5d} code neighbourhoods rebuilt, spread {batching['spread']}", flush=True)
        indices = np.asarray(next(source))
        x = train_bank.images(indices, a.device)
        out = blocks(model, pools, cut(x, masks_t, box, warm, a.jitter, a.rotate, aug))
        terms = {c: T.contrastive_loss(out[c], model, args, sim, crit, None) for c in CROPS}
        loss = sum(terms.values()) / len(CROPS)
        terms["mean"] = loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)
        optimizer.step()
        for name, value in terms.items():
            keep[name] = keep.get(name, 0.0) + float(value) / 50
        if step % 50 == 0:
            print(f"step {step:5d} " + " ".join(f"{k} {v:.3f}" for k, v in keep.items())
                  + f" {(time.time() - start) / step:.2f}s/step", flush=True)
            last, keep = dict(keep), {}
        if step % a.every == 0 or step == a.steps:
            record(step, last)
            torch.save({"model": model.state_dict(), "pools": pools.state_dict(), "step": step}, a.out / "model.pt")
    print("DONE", flush=True)


def export(run, out, untrained=False, device=None):
    """The run's code on the bank's test subjects as a bundle in causal_bundle.py's format, the block boundaries in its
    meta. ``untrained`` keeps the run's init and calibrates its pools on training subjects: the floor."""
    warm = load_warm()
    import causal_bundle

    device = device or warm.pick_device()
    report = json.loads((Path(run) / "report.json").read_text())
    a = report["args"]
    bank, t1key, units = a["bank"], a["t1key"], int(report["units"])
    args, model, pools, box = build(warm, int(a["seed"]), units, t1key, bank, device)
    if box != {c: [tuple(x) for x in report["boxes"][c]] for c in CROPS}:
        raise SystemExit("the crops' boxes differ from the run's")
    masks_t = mask_tensors(crop_masks(), device)
    step = 0
    if untrained:
        calibrate(model, pools, warm.Bank(bank, "train", t1key, residual=True), device, masks_t, box)
    else:
        state = torch.load(Path(run) / "model.pt", map_location=device)
        model.load_state_dict(state["model"])
        pools.load_state_dict(state["pools"])
        step = int(state["step"])
    test = warm.Bank(bank, "test", t1key, int(a.get("test_subjects", 1000)), True)
    code = codes(model, pools, test, device, masks_t, box, units)
    extra = {
        "source_run": str(run),
        "step": step,
        "untrained": untrained,
        "features": "crop_blocks",
        "crops": list(CROPS),
        "blocks": {c: [i * units, (i + 1) * units] for i, c in enumerate(CROPS)},
        "masks_sha256": report["masks_sha256"],
    }
    rows = causal_bundle.save(Path(out), test, bank, t1key, code, extra)
    print("BUNDLE", out, "rows", rows, "code", code[0].shape[1], "step", step, "untrained", untrained, flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "export":
        p = argparse.ArgumentParser(prog="crop_warm.py export")
        p.add_argument("run", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--untrained", action="store_true")
        p.add_argument("--device", default=None)
        e = p.parse_args(argv[1:])
        return export(e.run, e.out, e.untrained, e.device)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bank")
    p.add_argument("out", type=Path)
    p.add_argument("init")
    p.add_argument("steps", type=int)
    p.add_argument("every", type=int)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--units", type=int, default=8, help="Code units per crop")
    p.add_argument("--code-batches", type=int, default=500)
    p.add_argument("--code-neighbours", type=int, default=31)
    p.add_argument("--jitter", type=float, default=2.0)
    p.add_argument("--rotate", type=float, default=3.0)
    p.add_argument("--t1key", default="t1_04")
    p.add_argument("--device", default=None)
    p.add_argument("--test-subjects", type=int, default=1000)
    a = p.parse_args(argv)
    if a.device is None:
        a.device = load_warm().pick_device()
    return train(a)


if __name__ == "__main__":
    sys.exit(main())
