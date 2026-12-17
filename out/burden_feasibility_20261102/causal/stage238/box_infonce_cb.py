"""Stage 238 (rules in causal/stage238/NOTES.md, written 16 Dec 14:57 before any code or result): stage 213's per-box
two-view InfoNCE code, trained with code batches.

A copy of causal/stage213/box_infonce.py with one change, --code-batches K (with --code-neighbours P): at steps 1, K + 1,
2K + 1, ... every training subject's code for every box is computed (both views, unshifted, evaluation mode); for each
box the two views' codes side by side give each subject's P nearest other training subjects (the recipe's
data/cluster_batches.nearest_neighbours: columns standardized, Euclidean, the subject excluded). Each step still draws
its boxes; each box's batch is then an anchor and P of its neighbours from that box's NeighbourhoodBatchSampler (the
recipe's: anchors in shuffled passes, balance 0; seeded by (seed, step of the rebuild, box)), so a box's negatives are
the people its code currently finds most alike. With --code-batches 0 (the default) it is stage 213's trainer exactly.
Every rebuild logs the neighbourhoods' spread (per box the mean SD of its standardized code among a subject's
neighbours over the SD across subjects; 1 = no matching), and the run's end logs how often each subject was drawn.

Stage 213's description, which still holds apart from the batches:

Each box's window (26^3 voxels at 2 mm, amendment A1; centred on the box; voxels outside the box set to 0, the box's
mask as a second channel) goes through one small 3D CNN per view (T1, FLAIR), shared by every box, then a head shared by the two views
that also takes a learned embedding of the box: 32 units per box. The loss is the recipe's InfoNCE (warm.py's
hard_negative_infonce at concentration 0: each view's code standardized over the batch, cosine, temperature 0.1, the
other view's other subjects as negatives, both directions summed), per box, the mean over the step's boxes. Each step
draws 16 boxes and 64 training subjects and shifts each view's window by up to 3 voxels per axis, independently per
view. Seeds: init S, batch order S + 10000, shifts S + 1 (the recipe's). Training runs in float16 autocast with cuDNN's
fastest algorithms (about 50 minutes per seed on an RTX 3090; not bit-for-bit repeatable); records and the export run
in float32 with TF32 off.

    python box_infonce.py train BANK PARCELS_NPZ RUN_DIR --seed S [--key GEO256] [--steps 20000] [--boxes 16]
        [--subjects 64] [--units 32] [--jitter 3] [--every 1000] [--window 26] [--chunks 2] [--device cuda]
    python box_infonce.py export RUN_DIR OUT.npz [--untrained] [--device cuda]

The training images are held on the device (float16). Every record (--every steps) reads the loss and the cross-view
top-1 over all boxes on 64 fixed val subjects and 64 fixed training subjects, unshifted (memorisation, described).
Export writes every bank subject's codes per split and view; it stays on the cluster.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TAU = 0.1  # the recipe's temperature
LR, CLIP = 1e-4, 2.0  # the recipe's
EMBED, HIDDEN = 32, 256
CHANNELS = (16, 32, 64, 64)
MONITOR = 64  # fixed subjects per record, val and training
SPLITS = ("train", "val", "test")
VIEWS = ("t1", "flair")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def box_centres(labels, k):
    """Each box's centre, rounded to a voxel: (k, 3) int64."""
    idx = np.argwhere(labels >= 0)
    lab = labels[labels >= 0]
    out = np.zeros((k, 3), np.int64)
    for b in range(k):
        out[b] = np.round(idx[lab == b].mean(0)).astype(np.int64)
    return out


def windows(vol, labels, centres, boxes, subjects, shifts, size):
    """The windows of `boxes` (K,) in `subjects` (B,), each moved by `shifts` (K, B, 3): (K * B, 2, size, size, size)
    float32, the values with every voxel outside the box set to 0, and the box's mask. `vol` is (N, X, Y, Z) on the
    device, `labels` (X, Y, Z) long (-1 outside every box), `centres` (k, 3) long. Voxels beyond the grid are outside
    the box."""
    n, gx, gy, gz = vol.shape
    o = torch.arange(size, device=vol.device) - size // 2
    c = centres[boxes][:, None, :] + shifts  # (K, B, 3)
    x = c[..., 0, None, None, None] + o[:, None, None]
    y = c[..., 1, None, None, None] + o[None, :, None]
    z = c[..., 2, None, None, None] + o[None, None, :]
    inside = (x >= 0) & (x < gx) & (y >= 0) & (y < gy) & (z >= 0) & (z < gz)
    lin = (x.clamp(0, gx - 1) * gy + y.clamp(0, gy - 1)) * gz + z.clamp(0, gz - 1)
    mask = (labels.reshape(-1)[lin] == boxes[:, None, None, None, None]) & inside
    # stage 238: `subjects` may also be (K, B), each box with its own subjects (code batches)
    rows = subjects[None, :, None, None, None] if subjects.dim() == 1 else subjects[:, :, None, None, None]
    val = vol.reshape(n, -1)[rows, lin].float() * mask
    k, b = len(boxes), subjects.shape[-1]
    return torch.stack([val, mask.float()], 2).reshape(k * b, 2, size, size, size)


class Trunk(nn.Module):
    def __init__(self, size):
        super().__init__()
        layers, cin = [], 2
        for i, c in enumerate(CHANNELS):
            layers += [nn.Conv3d(cin, c, 3, stride=1 if i == 0 else 2, padding=1), nn.GroupNorm(max(c // 8, 1), c),
                       nn.GELU()]
            cin = c
        self.net = nn.Sequential(*layers)
        side = size
        for _ in CHANNELS[1:]:
            side = (side + 2 - 3) // 2 + 1
        self.width = CHANNELS[-1] * side ** 3

    def forward(self, x):
        return self.net(x).flatten(1)


class BoxCode(nn.Module):
    """One trunk per view, shared by every box; a head shared by the views that also takes the box's embedding."""

    def __init__(self, boxes, units, size):
        super().__init__()
        self.trunks = nn.ModuleList([Trunk(size), Trunk(size)])
        self.embed = nn.Embedding(boxes, EMBED)
        self.head = nn.Sequential(nn.Linear(self.trunks[0].width + EMBED, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, units))

    def forward(self, x, view, box_ids):
        return self.head(torch.cat([self.trunks[view](x), self.embed(box_ids)], 1))


def infonce(z1, z2, tau=TAU):
    """warm.py's hard_negative_infonce at concentration 0, for each box at once: z1, z2 (K, B, units), the two views'
    codes of K boxes in the same B subjects. Each view standardized over the batch, cosine, the other view's other
    subjects as negatives, both directions summed; the mean over the boxes. Returns (loss, per-box loss (K,))."""
    hz = torch.stack([z1, z2])
    hz = (hz - hz.mean(2, keepdim=True)) / (hz.std(2, keepdim=True) + 1e-6)
    b = z1.shape[1]
    target = torch.arange(b, device=z1.device)
    per = 0.0
    for i, j in ((0, 1), (1, 0)):
        cos = F.cosine_similarity(hz[i].unsqueeze(-2), hz[j].unsqueeze(-3), dim=-1)  # (K, B, B)
        per = per + F.cross_entropy(cos.reshape(-1, b) / tau, target.repeat(len(z1)), reduction="none").view(
            len(z1), b).mean(1)
    return per.mean(), per


def step_backward(model, t1, fl, labels, centres, boxes, subjects, s1, s2, size, chunks, amp, scaler):
    """One step: the InfoNCE of `boxes` in `subjects` (views shifted by s1, s2), back-propagated in `chunks` parts with
    their gradients summed. Each box's InfoNCE involves only that box, and group norm keeps no batch statistics, so
    the parts give the whole step's gradient in less memory. Returns the step's loss (the mean over its boxes)."""
    loss = 0.0
    k, b = len(boxes), subjects.shape[-1]
    for part in torch.arange(k, device=boxes.device).chunk(chunks):
        bx = boxes[part]
        ids = bx.repeat_interleave(b)
        sub = subjects if subjects.dim() == 1 else subjects[part]
        with torch.autocast(device_type=boxes.device.type, dtype=torch.float16, enabled=amp):
            z1 = model(windows(t1, labels, centres, bx, sub, s1[part], size), 0, ids)
            z2 = model(windows(fl, labels, centres, bx, sub, s2[part], size), 1, ids)
        part_loss = infonce(z1.float().view(len(bx), b, -1), z2.float().view(len(bx), b, -1))[0] * len(bx) / k
        scaler.scale(part_loss).backward()
        loss = loss + part_loss.detach()
    return loss


def top1(z1, z2):
    """Cross-view top-1 per box: the share of subjects whose own other-view code is the nearest (cosine of codes
    standardized over the subjects), both directions averaged: (K,)."""
    hz = torch.stack([z1, z2])
    hz = (hz - hz.mean(2, keepdim=True)) / (hz.std(2, keepdim=True) + 1e-6)
    cos = F.cosine_similarity(hz[0].unsqueeze(-2), hz[1].unsqueeze(-3), dim=-1)
    own = torch.arange(z1.shape[1], device=z1.device)
    return ((cos.argmax(2) == own).float().mean(1) + (cos.argmax(1) == own).float().mean(1)) / 2


def load_split(bank, split, device):
    vols = [torch.from_numpy(np.array(np.load(Path(bank) / f"{split}_{v}.npy", mmap_mode="r"), dtype=np.float16)).to(
        device) for v in VIEWS]
    ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
    return vols, ids


@torch.no_grad()
def all_codes(model, vols, labels, centres, subjects, size, k, box_chunk=16, subject_chunk=64):
    """Every box's code in `subjects`, unshifted, per view: two (K, B, units) tensors."""
    out = [[], []]
    for v in (0, 1):
        rows = []
        for s0 in range(0, len(subjects), subject_chunk):
            subj = subjects[s0:s0 + subject_chunk]
            part = []
            for b0 in range(0, k, box_chunk):
                boxes = torch.arange(b0, min(b0 + box_chunk, k), device=vols[0].device)
                shifts = torch.zeros((len(boxes), len(subj), 3), dtype=torch.long, device=vols[0].device)
                x = windows(vols[v], labels, centres, boxes, subj, shifts, size)
                part.append(model(x, v, boxes.repeat_interleave(len(subj))).view(len(boxes), len(subj), -1))
            rows.append(torch.cat(part, 0))
        out[v] = torch.cat(rows, 1)
    return out[0], out[1]


def rebuild(model, vols, labels, centres, n, size, k, neighbours, batch, seed, step, amp):
    """Stage 238: every box's code batches from the current model. Returns per box (sampler, endless iterator) and the
    per-box spreads."""
    import data.cluster_batches as cb

    model.eval()
    with torch.autocast(device_type=vols[0].device.type, dtype=torch.float16, enabled=amp):
        z1, z2 = all_codes(model, vols, labels, centres, torch.arange(n, device=vols[0].device), size, k)
    model.train()
    feats = torch.cat([z1, z2], 2).float().cpu().numpy().astype(np.float64)  # (K, n, 2 * units)
    out, spreads = [], []
    for b in range(k):
        nb = cb.nearest_neighbours(feats[b], neighbours)
        sampler = cb.NeighbourhoodBatchSampler(nb, batch, int(np.random.SeedSequence([seed, step, b]).generate_state(1)[0]),
                                               0.0)
        out.append((sampler, endless(sampler)))
        f = cb.standardize(feats[b])
        sd = f.std(0)
        live = sd > 0
        spreads.append(float((f[nb][:, :, live].std(1) / sd[live]).mean()) if live.any() else 1.0)
    return out, spreads


def endless(sampler):
    while True:
        yield from sampler


def monitor(model, vols, labels, centres, subjects, size, k):
    model.eval()
    z1, z2 = all_codes(model, vols, labels, centres, subjects, size, k)
    model.train()
    with torch.no_grad():
        loss, _ = infonce(z1, z2)
        return float(loss), float(top1(z1, z2).mean())


def train(a):
    device = torch.device(a.device)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    amp = device.type == "cuda"
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    labels_np = np.load(a.parcels)[a.key].astype(np.int64)
    k = int(labels_np.max()) + 1
    centres_np = box_centres(labels_np, k)
    config = {"stage": 238, "bank": str(a.bank), "parcels": str(a.parcels), "parcels_sha256": sha256(a.parcels),
              "key": a.key, "boxes": k, "seed": a.seed, "steps": a.steps, "boxes_per_step": a.boxes,
              "subjects_per_step": a.subjects, "units": a.units, "jitter": a.jitter, "window": a.window,
              "tau": TAU, "lr": LR, "clip": CLIP, "channels": CHANNELS, "embed": EMBED, "hidden": HIDDEN,
              "precision": "float16 autocast" if amp else "float32", "chunks": a.chunks, "torch": torch.__version__,
              "code_batches": a.code_batches, "code_neighbours": a.code_neighbours if a.code_batches else None}
    (run / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    labels = torch.from_numpy(labels_np).to(device)
    centres = torch.from_numpy(centres_np).to(device)
    (t1, fl), ids = load_split(a.bank, "train", device)
    (vt1, vfl), vids = load_split(a.bank, "val", device)
    n = len(ids)
    print(f"train {n} subjects, val {len(vids)}; {k} boxes; window {a.window}^3; device {device}", flush=True)
    if a.code_batches and not a.subjects - 1 <= a.code_neighbours < n:
        raise SystemExit(f"--code-neighbours must be at least --subjects - 1 ({a.subjects - 1}) and below {n}")
    torch.manual_seed(a.seed)
    model = BoxCode(k, a.units, a.window).to(device)
    torch.save(model.state_dict(), run / "model_0.pt")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    order = np.random.default_rng(a.seed + 10000)
    aug = np.random.default_rng(a.seed + 1)
    watch_fit = torch.from_numpy(np.random.default_rng(a.seed).choice(n, min(MONITOR, n), replace=False)).to(device)
    watch_val = torch.from_numpy(np.arange(min(MONITOR, len(vids)))).to(device)
    log = open(run / "log.jsonl", "a")
    start, running = time.time(), []
    batches, draws = None, np.zeros(n, np.int64)
    for step in range(1, a.steps + 1):
        if a.code_batches and (step - 1) % a.code_batches == 0:
            if batches is not None:
                draws += sum(sm.draws for sm, _ in batches)
            t0 = time.time()
            batches, spreads = rebuild(model, (t1, fl), labels, centres, n, a.window, k, a.code_neighbours, a.subjects,
                                       a.seed, step, amp)
            rec = {"step": step, "rebuild": True, "spread_median": float(np.median(spreads)),
                   "spread_quartiles": [float(np.percentile(spreads, q)) for q in (25, 75)],
                   "spread_max": float(np.max(spreads)), "rebuild_seconds": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        boxes = torch.from_numpy(order.choice(k, a.boxes, replace=False)).to(device)
        if a.code_batches:
            subj = torch.from_numpy(np.stack([np.asarray(next(batches[b][1]), np.int64)
                                              for b in boxes.cpu().numpy()])).to(device)  # (K, B)
        else:
            subj = torch.from_numpy(order.choice(n, a.subjects, replace=False)).to(device)
        s1, s2 = (torch.from_numpy(aug.integers(-a.jitter, a.jitter + 1, (a.boxes, a.subjects, 3))).to(device)
                  for _ in range(2))
        opt.zero_grad(set_to_none=True)
        loss = step_backward(model, t1, fl, labels, centres, boxes, subj, s1, s2, a.window, a.chunks, amp, scaler)
        if not torch.isfinite(loss):
            raise SystemExit(f"stage 238 training: the loss is not finite at step {step}")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        running.append(float(loss))
        if step % a.every == 0 or step == a.steps:
            fit = monitor(model, (t1, fl), labels, centres, watch_fit, a.window, k)
            val = monitor(model, (vt1, vfl), labels, centres, watch_val, a.window, k)
            rec = {"step": step, "train_loss": float(np.mean(running)), "fit_loss": fit[0], "fit_top1": fit[1],
                   "val_loss": val[0], "val_top1": val[1], "seconds": round(time.time() - start, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            running = []
    if a.code_batches:
        import data.cluster_batches as cb

        draws += sum(sm.draws for sm, _ in batches)
        rec = {"step": a.steps, "draws": cb.draw_spread(draws)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    torch.save(model.state_dict(), run / "model.pt")
    (run / "DONE").write_text(f"{a.steps}\n")
    print(f"trained {a.steps} steps in {time.time() - start:.0f} s", flush=True)


def export(run, out, untrained=False, device=None):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    if not untrained and not (run / "DONE").exists():
        raise SystemExit(f"{run} has no finished training")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if sha256(cfg["parcels"]) != cfg["parcels_sha256"]:
        raise SystemExit("the parcels file changed since training")
    labels_np = np.load(cfg["parcels"])[cfg["key"]].astype(np.int64)
    k = cfg["boxes"]
    labels = torch.from_numpy(labels_np).to(device)
    centres = torch.from_numpy(box_centres(labels_np, k)).to(device)
    model = BoxCode(k, cfg["units"], cfg["window"]).to(device)
    model.load_state_dict(torch.load(run / ("model_0.pt" if untrained else "model.pt"), map_location=device))
    model.eval()
    arrays = {}
    for split in SPLITS:
        vols, ids = load_split(cfg["bank"], split, device)
        z1, z2 = all_codes(model, vols, labels, centres, torch.arange(len(ids), device=device), cfg["window"], k)
        arrays[f"{split}_t1"] = z1.permute(1, 0, 2).cpu().numpy().astype(np.float32)  # (subjects, boxes, units)
        arrays[f"{split}_flair"] = z2.permute(1, 0, 2).cpu().numpy().astype(np.float32)
        arrays[f"{split}_ids"] = ids
        del vols
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meta = {"run": str(run), "untrained": bool(untrained), "boxes": k, "units": cfg["units"], "seed": cfg["seed"]}
    np.savez(out, meta=json.dumps(meta), **arrays)
    print(f"exported {sum(len(arrays[f'{s}_ids']) for s in SPLITS)} subjects x {k} boxes x {cfg['units']} units to "
          f"{out}", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "export":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("run")
        p.add_argument("out")
        p.add_argument("--untrained", action="store_true")
        p.add_argument("--device", default=None)
        a = p.parse_args(argv)
        export(a.run, a.out, a.untrained, a.device)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("train",))
    p.add_argument("bank")
    p.add_argument("parcels")
    p.add_argument("run")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--key", default="GEO256")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--boxes", type=int, default=16)
    p.add_argument("--subjects", type=int, default=64)
    p.add_argument("--units", type=int, default=32)
    p.add_argument("--jitter", type=int, default=3)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--window", type=int, default=26)
    p.add_argument("--chunks", type=int, default=2, help="Parts each step's boxes go through in (same step)")
    p.add_argument("--code-batches", type=int, default=0, help="Rebuild each box's code batches every K steps (0: off)")
    p.add_argument("--code-neighbours", type=int, default=63, help="Neighbours per subject in a box's code")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
