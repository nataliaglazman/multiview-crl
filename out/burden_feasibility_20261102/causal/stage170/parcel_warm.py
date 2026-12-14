"""Stage 170 (rules in HANDOFF section 6, written 9 Dec 22:43, before this code and before any result): stage 167's
parcel_warm.py (sha256 4dfb564afef3, the copy its runs trained with) and one addition, touching nothing unless asked:
  - ``--gates --gate-cost L``: each parcel learns its own width. A logit per parcel and head output (all 12: --units
    plus the head's 4 unused), shared by the two views, starting at +2 for the first --units and -2 for the rest.
    Each step draws one binary-concrete gate per parcel and unit (shared by the batch's rows, from its own generator,
    seed + 2), temperature falling geometrically from 1 to .05 over the run. The gate multiplies the block AFTER the
    per-view batch standardization the recipe's loss applies (standardizing would divide it back out) and before the
    cosine InfoNCE (tau, cross-view negatives, both directions: the recipe's infonce_loss). The loss adds L times the
    mean over parcels of the expected width (sum of sigmoid(logit)). Logits train at --gate-lr (1e-3), no weight
    decay, outside the network's gradient clip. A unit is in its parcel's block when sigmoid(logit) > .5; the block's
    width is 0-12, and code neighbourhoods, records and exports use those units (a width-0 block reads R2 0; its
    neighbourhoods use its largest-logit unit). Without --gates, training is stage 167's exactly (the parity check).

Stage 167's description follows, unchanged.

Stage 167 (rules in HANDOFF section 6, written 9 Dec about 10:40, before this code and before any result): stage
166's parcel_warm.py (the PC's copy, sha256 9cbf84c8a761, with its export --parcels fix) and two additions, neither
touching training unless asked for:
  - ``--parcel-batches`` (arm B): every --code-batches steps, each parcel's own code neighbourhoods (every training
    subject's --code-neighbours nearest on that parcel's block, both views, standardized: the recipe's
    nearest_neighbours on one block) and one NeighbourhoodBatchSampler per parcel; at every step each parcel's InfoNCE
    uses its own batch (an anchor and 31 of its neighbours), cut and jittered for that parcel alone. The loss is
    unchanged: the mean over parcels of InfoNCE. Without the flag, training is stage 166's exactly (the parity check).
    With it, the training images are held on the device (DeviceBank: Bank.images' values and layout exactly, tested),
    because reading 16 batches a step from the memory-mapped files made a step 4 times slower;
  - ``--keep-step N`` also saves the model at step N as model_N.pt; ``export --checkpoint model_N.pt`` reads it.

Stage 166's description follows, unchanged.

Stage 166 (rules in HANDOFF section 6, written 8 Dec 19:10, before this code and before any result): contrastive
training on label-free parcels. Stage 145's crop trainer (crop_warm.py, step C) with any list of parcel masks in place
of its four hand-drawn crops: one 8-unit block per parcel, each trained only to match its parcel across the two views.

Everything is stage 145's: the recipe's warm.py (sha256 69506dc9..., unchanged), its backbone per view and settings;
voxels outside the parcel zeroed with the mask as a channel; one jitter and rotation per subject and view, shared by
its parcels, applied after the cut; one TailCode per parcel over the cells its voxels touch, with a head shared by the
two views; the mean over parcels of InfoNCE between the T1 and FLAIR blocks, no cross-parcel term; code neighbourhood
batches rebuilt every 500 steps on the whole code; seeds init S, batch order S + 10000, augmentation S + 1.

What differs, none of it touching the loss:
  - the parcels come from an int map (``--parcels FILE --key KEY``, -1 outside), named g00, g01, ... in label order;
    ``--parcels stage145`` takes stage 145's four crops, the parity check's setting;
  - each box's margin covers the largest jitter on the bank's grid (margin_for; stage 145's 8 on 64^3 at 2 voxels and
    3 degrees, 10 on ADNI's 96^3 at 3 and 3);
  - ``--group G`` cuts and back-propagates G parcels at a time, every group with the same per-row transform (the
    augmentation generator is rewound to the step's start for each group), the loss's gradient summed: the same step
    in less memory. The default, every parcel at once, is stage 145's step exactly;
  - ``--real`` (ADNI, adni_bank.py banks): no latents, so training logs no neighbourhood spreads, and each record reads
    per block the cross-view unit correlation and cross-view top-1 on the bank's val subjects, no factor;
  - export writes each parcel's block (``blocks`` in the meta); a synthetic export can move every test subject by stage
    165's held-out shifts (``--shift-tag 2``: whole voxels, up to 2 per axis, the same in both views, np.roll's frame);
    a real export writes every bank subject's blocks, split by split, to one .npz that stays on the cluster.

    python parcel_warm.py BANK OUT cold STEPS EVERY --seed S --parcels FILE|stage145 [--key geometric] [--real]
        [--group G] [--units 8] [--code-batches 500] [--code-neighbours 31] [--jitter 2] [--rotate 3]
        [--t1key t1_04] [--device D] [--test-subjects 1000] [--parcel-batches] [--keep-step N]
        [--gates --gate-cost L [--gate-lr 1e-3]]
    python parcel_warm.py export RUN OUT.npz [--untrained] [--shift-tag T] [--device D] [--parcels FILE]
        [--checkpoint model_N.pt]
"""

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage145"))  # stage dirs are siblings on the PC (causal/) and the cluster ($R)
import crop_warm as C  # noqa: E402

STAGE145 = "stage145"
SHIFT_SEED, MAX_SHIFT = 165, 2  # stage 165's crop_readout.shifts: SEED and MAX_SHIFT
SPLITS = ("train", "val", "test")


def parcel_masks(path, key="geometric"):
    """(names, {name: bool mask}) from an int map (-1 outside), or stage 145's four crops for ``stage145``."""
    if str(path) == STAGE145:
        return list(C.CROPS), C.crop_masks()
    with np.load(path) as z:
        labels = np.asarray(z[key])
    names = [f"g{i:02d}" for i in range(int(labels.max()) + 1)]
    masks = {n: labels == i for i, n in enumerate(names)}
    empty = [n for n in names if not masks[n].any()]
    if empty:
        raise SystemExit(f"{path} {key}: empty parcels {empty}")
    return names, masks


def masks_sha256(path):
    return C.sha256(C.MASKS if str(path) == STAGE145 else path)


def rotation(a, b, c):
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def jitter_reach(size, shift, degrees, samples=7):
    """The largest per-axis move, in voxels, of any voxel of a size^3 volume under warm.jitter's transforms (rotations
    up to ``degrees`` about each axis through the centre, shifts up to ``shift``), over a grid of angles."""
    angles = np.deg2rad(np.linspace(-degrees, degrees, samples))
    worst = 0.0
    for a, b, c in itertools.product(angles, repeat=3):
        d = np.abs(rotation(a, b, c) - np.eye(3))
        worst = max(worst, d.sum(1).max(), d.sum(0).max())
    return worst * size / 2 + shift


def margin_for(size, shift, degrees):
    """Stage 145's margin (8), or more when the jitter can reach further on this grid; 1 voxel of interpolation."""
    return max(C.MARGIN, math.ceil(jitter_reach(size, shift, degrees) + 1))


def mask_tensors(names, masks, device):
    return [torch.from_numpy(masks[c].astype(np.float32))[None, None].to(device) for c in names]


def cut(x, names, masks_t, box, warm=None, shift=0.0, degrees=0.0, rng=None, group=None):
    """crop_warm.cut for these parcels: per parcel, the (N, channels, box) images with voxels outside it zeroed and its
    (N, cells) visible cells. With ``shift`` or ``degrees``, one transform per row moves all its parcels after the cut;
    ``group`` cuts that many parcels at a time, each group drawing the same transforms."""
    n, channels = x.shape[:2]
    out = {}
    if not (shift or degrees):
        for c, m in zip(names, masks_t):
            s = (slice(None), slice(None)) + C.box_slices(box[c])
            mb = m[s]
            seen = C.visible(mb)
            out[c] = ((x[s] * mb).contiguous(), seen.expand(n, *seen.shape[1:]))
        return out
    size = group or len(names)
    state = rng.bit_generator.state if rng is not None else None
    for g in range(0, len(names), size):
        if state is not None:
            rng.bit_generator.state = state
        part_names, part_masks = names[g : g + size], masks_t[g : g + size]
        stack = torch.cat([torch.cat([x * m, m.expand(n, 1, *m.shape[2:])], 1) for m in part_masks], 1)
        stack = warm.jitter(stack, shift, degrees, rng)
        for i, c in enumerate(part_names):
            part = stack[(slice(None), slice((channels + 1) * i, (channels + 1) * (i + 1))) + C.box_slices(box[c])]
            out[c] = (part[:, :channels].contiguous(), C.visible(part[:, channels:]))
        del stack
    return out


def roll_rows(x, shifts):
    """View-major (2B, ...) images with subject i's two views rolled by shifts[i] (whole voxels, np.roll's frame)."""
    b = len(x) // 2
    out = x.clone()
    for i, s in enumerate(np.asarray(shifts, int)):
        for row in (i, i + b):
            out[row] = torch.roll(x[row], tuple(int(v) for v in s), dims=(-3, -2, -1))
    return out


def held_out_shifts(n, tag):
    """stage 165's crop_readout.shifts(n, tag=tag)."""
    return np.random.default_rng([SHIFT_SEED, tag]).integers(-MAX_SHIFT, MAX_SHIFT + 1, size=(n, 3))


def build(warm, seed, units, t1key, bank, device, names, masks, margin):
    """crop_warm.build for these parcels and this margin."""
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
    box = C.boxes(masks, margin)
    interior = warm.interior_cells(bank)
    latent = units + args.latent_dim - args.content_channels
    pools = torch.nn.ModuleDict(
        {c: warm.TailCode(C.box_keep(interior, box[c]), latent=latent, units=units) for c in names}
    ).to(device)
    args.content_channels = units
    return args, model, pools, box


@torch.no_grad()
def codes(model, pools, bank, device, names, masks_t, box, units, batch=32, shifts=None):
    """Per view, the (n, len(names) * units) code, the parcels' blocks in order, in eval mode; ``shifts`` (n, 3) moves
    each subject first."""
    states = [(m, m.training) for m in (model, pools)]
    for m, _ in states:
        m.eval()
    rows = [[], []]
    for start in range(0, len(bank), batch):
        idx = np.arange(start, min(start + batch, len(bank)))
        x = bank.images(idx, device)
        if shifts is not None:
            x = roll_rows(x, shifts[idx])
        out = C.blocks(model, pools, cut(x, names, masks_t, box))
        code = torch.cat([out[c][:, :units] for c in names], 1).cpu().numpy()
        for v, part in enumerate(np.split(code, 2)):
            rows[v].append(part)
    for m, flag in states:
        m.train(flag)
    return [np.concatenate(r) for r in rows]


@torch.no_grad()
def calibrate(model, pools, bank, device, names, masks_t, box, subjects=960, size=32):
    """crop_warm.calibrate for these parcels: the untrained pools' statistics and gauges from training subjects."""
    for pool in pools.values():
        for gauge in pool.gauges:
            gauge.reset_running_stats()
            gauge.momentum = None
        pool.train()
    for i, start in enumerate(range(0, min(subjects, len(bank)), size)):
        for pool in pools.values():
            pool.momentum = 1 / (i + 1)
        x = bank.images(np.arange(start, min(start + size, len(bank))), device)
        for c, (image, seen) in cut(x, names, masks_t, box).items():
            h = model._encode(image, 2, None)
            for v, (hv, sv) in enumerate(zip(h.chunk(2), seen.chunk(2))):
                pools[c].pooled_view(hv, v, visible=sv)
    pools.eval()


def spans(names, units):
    """Each parcel's (lo, hi) columns in the code: ``units`` per parcel, or a layout dict as it is."""
    if isinstance(units, dict):
        return units
    return {c: (i * units, (i + 1) * units) for i, c in enumerate(names)}


def cross_view_r(code, names, units):
    out = {}
    for c, (lo, hi) in spans(names, units).items():
        a, b = (code[v][:, lo:hi] for v in range(2))
        w = hi - lo
        out[c] = float(np.mean(np.abs(np.diag(np.corrcoef(a.T, b.T)[:w, w:])))) if w else 0.0
    return out


def evaluate(code, zc, names, units, ridge):
    """crop_warm.evaluate for these parcels: per view, ridge R2 of each factor from each block and the whole code."""
    row = {}
    span = spans(names, units)
    for v, view in enumerate(("t1", "flair")):
        cell = {}
        for c in list(names) + ["all"]:
            z = code[v] if c == "all" else code[v][:, span[c][0] : span[c][1]]
            cell[c] = {n: (ridge(z, zc[:, j]) if z.shape[1] else 0.0) for n, j in zip(C.NAMES, C.COLUMNS)}
        row[view] = cell
    row["cross_view_r"] = cross_view_r(code, names, units)
    return row


def evaluate_real(code, names, units, warm):
    """--real: no factors. Per block, the cross-view unit correlation and cross-view top-1 among the val subjects."""
    top1 = {}
    for i, c in enumerate(names):
        top1[c] = warm.cross_view_top1(*(code[v][:, i * units : (i + 1) * units] for v in range(2)))["mean"]
    top1["all"] = warm.cross_view_top1(*code)["mean"]
    return {"cross_view_r": cross_view_r(code, names, units), "top1": top1}


def parcel_neighbours(code, names, units, count):
    """Per parcel, every training subject's ``count`` nearest neighbours on that parcel's block alone (both views'
    units, standardized): data.cluster_batches.nearest_neighbours on one block, as the recipe does on its whole code."""
    import data.cluster_batches as cb

    span = spans(names, units)
    return [cb.nearest_neighbours(np.concatenate([code[v][:, span[c][0] : span[c][1]] for v in range(2)], 1), count)
            for c in names]


def parcel_samplers(neighbours, batch_size, loader_seed, step):
    """One NeighbourhoodBatchSampler per parcel, seeded by (loader seed, rebuild step, parcel index): replayable, and
    distinct per parcel and per rebuild."""
    import data.cluster_batches as cb

    return [cb.NeighbourhoodBatchSampler(nb, batch_size, [int(loader_seed), int(step), i], 0.0)
            for i, nb in enumerate(neighbours)]


def spread(values, neighbours):
    """Stage 166's spread: a scored variable's SD within the neighbourhoods over its SD in the bank, averaged."""
    return round(float((values[neighbours].std(1) / values.std(0)).mean()), 3)


class DeviceBank:
    """A warm.Bank's images held on the device, read exactly as Bank.images reads them (the same float32 values in the
    same view-major layout), for --parcel-batches, which reads 16 batches a step: from the memory-mapped files that took
    2.4 s of the 3090's 2.97 s/step (9 Dec smoke). Filled once from Bank.images itself, chunk by chunk."""

    def __init__(self, bank, device, chunk=64):
        self.bank, n = bank, len(bank)
        first = bank.images(np.arange(min(chunk, n)), device)
        shape = (n,) + tuple(first.shape[1:])
        self.views = [torch.empty(shape, dtype=first.dtype, device=first.device) for _ in range(2)]
        for start in range(0, n, chunk):
            idx = np.arange(start, min(start + chunk, n))
            x = first if start == 0 else bank.images(idx, device)
            self.views[0][idx[0] : idx[-1] + 1] = x[: len(idx)]
            self.views[1][idx[0] : idx[-1] + 1] = x[len(idx) :]
            del x
        del first

    def __len__(self):
        return len(self.bank)

    def images(self, indices, device=None):
        idx = torch.as_tensor(np.asarray(indices), dtype=torch.long, device=self.views[0].device)
        return torch.cat([v.index_select(0, idx) for v in self.views])


class Gates(torch.nn.Module):
    """Stage 170: a logit per parcel and head output; binary-concrete draws; the block is sigmoid(logit) > .5."""

    def __init__(self, parcels, latent, units, start=2.0):
        super().__init__()
        logits = torch.full((parcels, latent), -start)
        logits[:, :units] = start
        self.logits = torch.nn.Parameter(logits)

    def noise(self, generator):
        """One step's logistic noise, drawn on the CPU from the gates' own generator."""
        u = torch.rand(self.logits.shape, generator=generator).clamp(1e-6, 1 - 1e-6)
        return (u.log() - (1 - u).log()).to(self.logits.device)

    def sample(self, noise, temperature):
        """Binary-concrete gates for this step's noise (recomputed per parcel group, so each backward has a graph)."""
        return torch.sigmoid((self.logits + noise) / temperature)

    def expected_width(self):
        """Per parcel, the sum of the gates' probabilities."""
        return torch.sigmoid(self.logits).sum(1)

    @torch.no_grad()
    def on(self):
        """Per parcel (in order), the units in its block."""
        return [torch.nonzero(row > 0).flatten().tolist() for row in self.logits.detach().cpu()]

    @torch.no_grad()
    def state(self):
        p = torch.sigmoid(self.logits.detach().cpu())
        return {"widths": [len(x) for x in self.on()], "expected": [round(float(x), 3) for x in p.sum(1)],
                "certainty": round(float(((p < 0.1) | (p > 0.9)).float().mean()), 3),
                "logits": [[round(float(x), 3) for x in row] for row in self.logits.detach().cpu()]}


def temperature(step, steps, start=1.0, end=0.05):
    """Geometric from ``start`` at step 1 to ``end`` at the last step."""
    return start * (end / start) ** ((step - 1) / max(steps - 1, 1))


def gated_loss(pooled, gate, args, sim, crit):
    """The recipe's InfoNCE (training.main_conv_synthetic.contrastive_loss with --standardize-code) on all of a
    parcel's head outputs, each standardized per view over the batch and THEN multiplied by its gate."""
    import training.losses as losses

    if not args.standardize_code or args.contrastive_loss_type != "infonce":
        raise SystemExit("--gates expects the recipe's standardized InfoNCE")
    b = pooled.shape[0] // 2
    hz = torch.stack([pooled[:b], pooled[b:]], dim=0)
    hz = (hz - hz.mean(1, keepdim=True)) / (hz.std(1, keepdim=True) + 1e-6)
    hz = hz * gate
    return losses.infonce_loss(hz, sim_metric=sim, criterion=crit, tau=args.tau,
                               estimated_content_indices=[list(range(hz.shape[-1]))], subsets=[(0, 1)],
                               cross_view_negs_only=args.cross_view_negs_only).squeeze()


def gated_layout(code, names, latent, on, at_least_one=None):
    """From the full (n, parcels * latent) code per view, each parcel's on-units: (code, layout). ``at_least_one``
    (per parcel, a unit) stands in for an empty block, for neighbourhoods."""
    cols, layout, lo = [], {}, 0
    for i, c in enumerate(names):
        units = on[i] or ([at_least_one[i]] if at_least_one is not None else [])
        cols += [i * latent + k for k in units]
        layout[c] = (lo, lo + len(units))
        lo += len(units)
    return [x[:, cols] for x in code], layout


def setup(a):
    """Parcels, margin and grid check shared by training and export."""
    names, masks = parcel_masks(a.parcels, a.key)
    grid = np.load(f"{a.bank}/train_flair.npy", mmap_mode="r").shape[1:]
    shapes = {masks[c].shape for c in names}
    if shapes != {tuple(grid)}:
        raise SystemExit(f"parcel grid {shapes} differs from the bank's {tuple(grid)}")
    if len(set(grid)) != 1:
        raise SystemExit(f"warm.jitter needs a cubic grid, not {tuple(grid)}")
    return names, masks, margin_for(grid[0], a.jitter, a.rotate)


def train(a):
    warm = C.load_warm()
    import data.cluster_batches as cb
    import training.main_conv_synthetic as T

    if a.init != "cold":
        raise SystemExit("parcel training starts cold")
    if a.code_neighbours < 31:
        raise SystemExit("--code-neighbours is at least the batch size minus one, 31")
    names, masks, margin = setup(a)
    a.out.mkdir(parents=True, exist_ok=False)
    args, model, pools, box = build(warm, a.seed, a.units, a.t1key, a.bank, a.device, names, masks, margin)
    latent = gates = gate_gen = None
    if a.gates:
        latent = next(iter(pools.values())).head[-1].out_features
        gates = Gates(len(names), latent, a.units).to(a.device)
        gate_gen = torch.Generator().manual_seed(a.seed + 2)
        print("gates: latent", latent, "start on", a.units, "cost", a.gate_cost, "lr", a.gate_lr, flush=True)
    masks_t = mask_tensors(names, masks, a.device)
    cells = {c: int(C.visible(m[(slice(None), slice(None)) + C.box_slices(box[c])]).sum()) for c, m in zip(names, masks_t)}
    inside = {c: int(p.keep.sum()) for c, p in pools.items()}
    groups = [names[g : g + (a.group or len(names))] for g in range(0, len(names), a.group or len(names))]
    print("seed", args.seed, "units per parcel", a.units, "code", a.units * len(names), "per view", "parcels",
          len(names), "groups", len(groups), "margin", margin, "real", a.real, flush=True)
    print("recipe warm.py", warm.RECIPE_PATH, "sha256", C.WARM_SHA[:12], "masks", a.parcels, a.key, "sha256",
          masks_sha256(a.parcels)[:12], flush=True)
    for c in names:
        print(f"parcel {c}: voxels {int(masks[c].sum())} box {box[c]} visible cells {cells[c]} interior cells in box "
              f"{inside[c]}", flush=True)
    train_bank = warm.Bank(a.bank, "train", a.t1key, residual=True, real=a.real)
    test_bank = warm.Bank(a.bank, "val" if a.real else "test", a.t1key, a.test_subjects, True, a.real)
    image_bank = train_bank
    if a.parcel_batches:  # the same images, read from the device: 16 batches a step from the files are too slow
        started = time.time()
        image_bank = DeviceBank(train_bank, a.device)
        print(f"training images held on {a.device}: {tuple(image_bank.views[0].shape)} per view, "
              f"{time.time() - started:.0f} s", flush=True)
    scored = None
    if not a.real:
        import batch_price

        scored = {
            "anatomy": train_bank.zc[:, warm.ANATOMY],
            "lesion_position": batch_price.lesion_centroid(np.load(f"{a.bank}/train_cells.npy", mmap_mode="r")),
            "burden": train_bank.vox[:, None],
        }
    batching = {}

    def rebuild(neighbours, seed):
        batching["sampler"] = cb.NeighbourhoodBatchSampler(neighbours, args.batch_size, seed, 0.0)
        if scored is not None:
            batching["spread"] = {k: round(float((v[neighbours].std(1) / v.std(0)).mean()), 3) for k, v in scored.items()}

    def batches():
        while True:
            current = batching["sampler"]
            for batch in current:
                yield batch
                if batching["sampler"] is not current:
                    break

    def rebuild_parcels(neighbours, step):
        batching["samplers"] = parcel_samplers(neighbours, args.batch_size, args.loader_seed, step)
        if scored is not None:
            per = {c: {k: spread(v, nb) for k, v in scored.items()} for c, nb in zip(names, neighbours)}
            batching["spread"] = {k: round(float(np.median([per[c][k] for c in names])), 3) for k in scored}
            batching["spread_parcels"] = per

    def parcel_source(i):
        while True:
            current = batching["samplers"][i]
            for batch in current:
                yield batch
                if batching["samplers"][i] is not current:
                    break

    aug = np.random.default_rng(args.seed + 1)
    source = batches()
    sources = [parcel_source(i) for i in range(len(names))]
    parameters = list(model.parameters()) + list(pools.parameters())
    if gates:
        optimizer = torch.optim.AdamW([{"params": parameters},
                                       {"params": [gates.logits], "lr": a.gate_lr, "weight_decay": 0.0}], lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    report = {
        "args": {k: str(v) for k, v in vars(a).items()},
        "stage": "170",
        "gates": bool(a.gates),
        "gate_cost": a.gate_cost,
        "gate_lr": a.gate_lr,
        "parcel_batches": bool(a.parcel_batches),
        "device_bank": bool(a.parcel_batches),
        "keep_step": a.keep_step,
        "warm": warm.RECIPE_PATH,
        "warm_sha256": C.WARM_SHA,
        "masks_sha256": masks_sha256(a.parcels),
        "parcels": names,
        "margin": margin,
        "groups": groups,
        "boxes": box,
        "visible_cells": cells,
        "interior_cells_in_box": inside,
        "units": a.units,
        "history": [],
    }

    def current(bank, neighbours=False):
        """The code as training reads it: stage 167's, or with --gates each parcel's on-units (and its layout)."""
        if not gates:
            return codes(model, pools, bank, a.device, names, masks_t, box, a.units), a.units
        full = codes(model, pools, bank, a.device, names, masks_t, box, latent)
        top = gates.logits.detach().argmax(1).tolist() if neighbours else None
        return gated_layout(full, names, latent, gates.on(), top)

    def record(step, terms):
        code, layout = current(test_bank)
        if a.real:
            test = evaluate_real(code, names, a.units, warm)
        else:
            test = evaluate(code, test_bank.zc, names, layout, warm.ridge)
        row = {"step": step, "loss": terms, "test": test, "spread": batching.get("spread")}
        if gates:
            row["gates"] = gates.state()
            print(f"step {step:5d} gate widths {row['gates']['widths']} certainty {row['gates']['certainty']}",
                  flush=True)
        report["history"].append(row)
        (a.out / "report.json").write_text(json.dumps(report, indent=1))
        if a.real:
            parts = [f"{c} r {test['cross_view_r'][c]:.2f} top1 {test['top1'][c]:.2f}" for c in names]
            parts.append(f"all top1 {test['top1']['all']:.2f}")
            print(f"step {step:5d} per block (cross-view r, top-1 on val): " + " | ".join(parts), flush=True)
        else:
            parts = []
            for c in list(names) + ["all"]:
                best = max(C.NAMES, key=lambda n: min(test["t1"][c][n], test["flair"][c][n]))
                parts.append(f"{c} {best} {test['t1'][c][best]:.2f}/{test['flair'][c][best]:.2f}")
            print(f"step {step:5d} best factor per block (T1/FLAIR R2): " + " | ".join(parts)
                  + f" | cross-view r {' '.join(f'{v:.2f}' for v in test['cross_view_r'].values())} | {terms}",
                  flush=True)

    def state(step):
        out = {"model": model.state_dict(), "pools": pools.state_dict(), "step": step}
        if gates:
            out["gates"] = gates.state_dict()
        return out

    record(0, {})
    model.train()
    pools.train()
    start = time.time()
    keep, last = {}, {}
    for step in range(1, a.steps + 1):
        if (step - 1) % a.code_batches == 0:
            code, layout = current(image_bank, neighbours=True)
            if a.parcel_batches:
                rebuild_parcels(parcel_neighbours(code, names, layout, a.code_neighbours), step)
                print(f"step {step:5d} parcel neighbourhoods rebuilt, spread (median over parcels) "
                      f"{batching.get('spread')}", flush=True)
            else:
                rebuild(cb.nearest_neighbours(np.concatenate(code, 1), a.code_neighbours), args.loader_seed + step)
                print(f"step {step:5d} code neighbourhoods rebuilt, spread {batching.get('spread')}", flush=True)
        if a.parcel_batches:
            crops = {}
            for i, (c, m) in enumerate(zip(names, masks_t)):
                x = image_bank.images(np.asarray(next(sources[i])), a.device)
                crops.update(cut(x, [c], [m], box, warm, a.jitter, a.rotate, aug))
                del x
        else:
            indices = np.asarray(next(source))
            x = train_bank.images(indices, a.device)
            crops = cut(x, names, masks_t, box, warm, a.jitter, a.rotate, aug, a.group)
        optimizer.zero_grad(set_to_none=True)
        terms = {}
        if gates:
            noise, temp = gates.noise(gate_gen), temperature(step, a.steps)
        for part in groups:
            out = C.blocks(model, pools, {c: crops[c] for c in part})
            if gates:
                g = gates.sample(noise, temp)
                part_terms = {c: gated_loss(out[c], g[names.index(c)], args, sim, crit) for c in part}
            else:
                part_terms = {c: T.contrastive_loss(out[c], model, args, sim, crit, None) for c in part}
            (sum(part_terms.values()) / len(names)).backward()
            terms.update({c: v.detach() for c, v in part_terms.items()})
        terms["mean"] = sum(terms[c] for c in names) / len(names)
        if gates:
            width = gates.expected_width().mean()
            (a.gate_cost * width).backward()
            terms["width"], terms["temperature"] = width.detach(), temp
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
            torch.save(state(step), a.out / "model.pt")
        if a.keep_step and step == a.keep_step:
            torch.save(state(step), a.out / f"model_{step}.pt")
    print("DONE", flush=True)


def export(run, out, untrained=False, device=None, shift_tag=None, parcels=None, checkpoint=None):
    """The run's blocks: synthetic, the test subjects as a causal_bundle.py bundle (optionally moved by stage 165's
    held-out shifts); real, every bank subject per split in one .npz. ``untrained`` keeps the init and calibrates the
    pools on training subjects: the floor. ``parcels`` reads the masks from another path (a run trained elsewhere);
    their sha must still equal the run's. ``checkpoint`` reads another of the run's saved models (model_N.pt)."""
    if untrained and checkpoint:
        raise SystemExit("--checkpoint is for trained exports")
    warm = C.load_warm()
    device = device or warm.pick_device()
    report = json.loads((Path(run) / "report.json").read_text())
    r = report["args"]
    a = argparse.Namespace(bank=r["bank"], parcels=str(parcels or r["parcels"]), key=r["key"], jitter=float(r["jitter"]),
                           rotate=float(r["rotate"]))
    real, t1key, units = r["real"] == "True", r["t1key"], int(report["units"])
    names, masks, margin = setup(a)
    if names != report["parcels"] or margin != report["margin"] or masks_sha256(a.parcels) != report["masks_sha256"]:
        raise SystemExit("the parcels differ from the run's")
    if real and shift_tag is not None:
        raise SystemExit("--shift-tag is for synthetic banks")
    args, model, pools, box = build(warm, int(r["seed"]), units, t1key, a.bank, device, names, masks, margin)
    if {c: [list(x) for x in box[c]] for c in names} != report["boxes"]:
        raise SystemExit("the parcels' boxes differ from the run's")
    masks_t = mask_tensors(names, masks, device)
    step = 0
    gates = None
    if report.get("gates"):
        latent = next(iter(pools.values())).head[-1].out_features
        gates = Gates(len(names), latent, units).to(device)
    if untrained:
        calibrate(model, pools, warm.Bank(a.bank, "train", t1key, residual=True, real=real), device, names, masks_t,
                  box)
    else:
        state = torch.load(Path(run) / (checkpoint or "model.pt"), map_location=device)
        model.load_state_dict(state["model"])
        pools.load_state_dict(state["pools"])
        if gates:
            gates.load_state_dict(state["gates"])
        step = int(state["step"])
    extra = {
        "source_run": str(run),
        "step": step,
        "untrained": untrained,
        "features": "parcel_blocks",
        "parcels": names,
        "parcel_source": [a.parcels, a.key],
        "blocks": {c: [i * units, (i + 1) * units] for i, c in enumerate(names)},
        "masks_sha256": report["masks_sha256"],
        "shift_tag": shift_tag,
        "checkpoint": checkpoint or "model.pt",
        "parcel_batches": report.get("parcel_batches", False),
        "gates": gates.state() if gates else None,
    }
    if real:
        arrays = {}
        for split in SPLITS:
            if not Path(f"{a.bank}/{split}_flair.npy").exists():
                continue
            bank = warm.Bank(a.bank, split, t1key, None, True, True)
            code = codes(model, pools, bank, device, names, masks_t, box, units)
            arrays[f"{split}_t1"], arrays[f"{split}_flair"] = (np.asarray(c, np.float32) for c in code)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays, meta=json.dumps(extra, indent=1))
        print("REAL BLOCKS", out, {k: v.shape for k, v in arrays.items()}, "step", step, "untrained", untrained,
              flush=True)
        return
    import causal_bundle

    test = warm.Bank(a.bank, "test", t1key, int(r.get("test_subjects", 1000)), True)
    shifts = None if shift_tag is None else held_out_shifts(len(test), shift_tag)
    if gates:
        full = codes(model, pools, test, device, names, masks_t, box, latent, shifts=shifts)
        code, layout = gated_layout(full, names, latent, gates.on())
        extra["blocks"] = {c: list(v) for c, v in layout.items()}
    else:
        code = codes(model, pools, test, device, names, masks_t, box, units, shifts=shifts)
    rows = causal_bundle.save(Path(out), test, a.bank, t1key, code, extra)
    print("BUNDLE", out, "rows", rows, "code", code[0].shape[1], "step", step, "untrained", untrained, "shift_tag",
          shift_tag, flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "export":
        p = argparse.ArgumentParser(prog="parcel_warm.py export")
        p.add_argument("run", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--untrained", action="store_true")
        p.add_argument("--shift-tag", type=int, default=None)
        p.add_argument("--device", default=None)
        p.add_argument("--parcels", default=None, help="The masks' file here, when the run recorded another path")
        p.add_argument("--checkpoint", default=None, help="Another of the run's saved models, e.g. model_20000.pt")
        e = p.parse_args(argv[1:])
        return export(e.run, e.out, e.untrained, e.device, e.shift_tag, e.parcels, e.checkpoint)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bank")
    p.add_argument("out", type=Path)
    p.add_argument("init")
    p.add_argument("steps", type=int)
    p.add_argument("every", type=int)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--parcels", required=True, help="An .npz int map (-1 outside), or stage145 for its four crops")
    p.add_argument("--key", default="geometric")
    p.add_argument("--real", action="store_true")
    p.add_argument("--group", type=int, default=None, help="Parcels cut and back-propagated together (default all)")
    p.add_argument("--units", type=int, default=8, help="Code units per parcel")
    p.add_argument("--code-batches", type=int, default=500)
    p.add_argument("--code-neighbours", type=int, default=31)
    p.add_argument("--jitter", type=float, default=2.0)
    p.add_argument("--rotate", type=float, default=3.0)
    p.add_argument("--t1key", default="t1_04")
    p.add_argument("--device", default=None)
    p.add_argument("--test-subjects", type=int, default=1000)
    p.add_argument("--parcel-batches", action="store_true",
                   help="Each parcel's InfoNCE on its own batch from its own block's code neighbourhoods (stage 167 B)")
    p.add_argument("--keep-step", type=int, default=None, help="Also save the model at this step as model_N.pt")
    p.add_argument("--gates", action="store_true", help="Stage 170: each parcel learns its width (see the docstring)")
    p.add_argument("--gate-cost", type=float, default=None, help="With --gates: the cost per unit of expected width")
    p.add_argument("--gate-lr", type=float, default=1e-3, help="With --gates: the logits' learning rate")
    a = p.parse_args(argv)
    if a.gates and (a.gate_cost is None or a.gate_cost < 0):
        raise SystemExit("--gates needs --gate-cost L >= 0 (stage 170 fixes L by its calibration)")
    if a.gate_cost is not None and not a.gates:
        raise SystemExit("--gate-cost is for --gates")
    if a.gates and a.real:
        raise SystemExit("--gates is for the synthetic bank (stage 170)")
    if a.parcel_batches and a.real:
        raise SystemExit("--parcel-batches is for the synthetic bank (stage 167)")
    if a.device is None:
        a.device = C.load_warm().pick_device()
    return train(a)


if __name__ == "__main__":
    sys.exit(main())
