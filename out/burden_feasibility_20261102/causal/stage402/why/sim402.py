"""Stage 401's simulation made harder one step at a time (rules in RULES.md). Simulated scans only.

  python sim402.py run OUT --variants base moves --seeds 4010 4011
  python sim402.py report OUT
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "stage401")]
import answers402 as A  # noqa: E402
import brains401 as B  # noqa: E402
import detail401 as D  # noqa: E402
import train401 as T  # noqa: E402

SIDE, MARGIN = 24, 8
WINDOW = SIDE + 2 * MARGIN
PASSES = dict(people=1121, steps=20000)
VARIANTS = dict(
    base={},
    moves=dict(moves=3.0),
    pair=dict(pair=True),
    people=dict(displaced=3),
    passes=dict(PASSES),
    crowded=dict(extra=40),
    all=dict(moves=3.0, pair=True, displaced=3, extra=40, **PASSES),
)
ARMS = ("plain", "detail")
SIZES = B.SIZES


def volumes():
    """Everyone's whole simulated scans on disk, per scan type a list of people [64, 64, 64], and the two broad measures."""
    images = [[x for split, n in B.SPLITS.items() for x in np.load(B.BANK / f"{split}_{k}.npy", mmap_mode="r").reshape(n, 64, 64, 64)]
              for k in ("t1_04", "flair")]
    return images, np.concatenate([np.load(B.BANK / f"{split}_zc.npy")[:, :2] for split in B.SPLITS])


def displacements(seed, n, spec):
    """Whole-voxel displacement of each person's two scans, [2, people, 3]."""
    rng = np.random.default_rng(500_000 + seed)
    both = rng.integers(-spec["displaced"], spec["displaced"] + 1, (n, 3)) if spec.get("displaced") else np.zeros((n, 3), int)
    flair = np.zeros((n, 3), int)
    if spec.get("pair"):
        size = np.minimum(1.6 * np.exp(rng.standard_normal(n) * math.log(4.5 / 1.6) / 1.2816), 8.0)
        way = rng.standard_normal((n, 3))
        flair = np.rint(way / np.linalg.norm(way, axis=1, keepdims=True) * size[:, None]).astype(int)
    return np.stack([both, both + flair])


def extra_sites(seed, count):
    rng, sites = np.random.default_rng(300_000 + seed), []
    scored = np.array(B.CENTRES, float)
    while len(sites) < count:
        c = rng.uniform(3, SIDE - 3, 3)
        if np.linalg.norm(scored - c, axis=1).min() >= 5 and all(np.linalg.norm(c - s) >= 3.5 for s in sites):
            sites.append(c)
    return np.array(sites)


def build(whole, seed, spec, device):
    """The two scans of everyone in a window with room for the moves; the strengths of the six scored signals."""
    n = len(whole[0])
    gen = torch.Generator().manual_seed(100_000 + seed)  # stage 401's draws
    strength = (torch.rand(n, 6, generator=gen) * 2 - 1) * (3**0.5)
    shift = (torch.rand(n, 6, 3, generator=gen) - 0.5) * 0.8
    diameters = np.roll(SIZES, seed - B.SEEDS.start).repeat(2)
    centres, sizes, strengths, shifts = [np.array(B.CENTRES, float)], [diameters], [strength], [shift]
    if spec.get("extra"):
        k, more = spec["extra"], torch.Generator().manual_seed(200_000 + seed)
        centres.append(extra_sites(seed, k))
        sizes.append(np.full(k, 2))
        strengths.append((torch.rand(n, k, generator=more) * 2 - 1) * (3**0.5))
        shifts.append((torch.rand(n, k, 3, generator=more) - 0.5) * 0.8)
    centres, sizes = torch.tensor(np.concatenate(centres), dtype=torch.float32), np.concatenate(sizes)
    all_strength, all_shift = torch.cat(strengths, 1).to(device), torch.cat(shifts, 1).to(device)
    d = displacements(seed, n, spec)
    start = 20 - MARGIN - d
    scans = torch.empty(2, n, WINDOW, WINDOW, WINDOW, device=device)
    for v in range(2):
        rows = np.stack([whole[v][i][tuple(slice(s, s + WINDOW) for s in start[v, i])] for i in range(n)]).astype("f")
        scans[v] = torch.from_numpy(rows).to(device)
    axis = torch.arange(WINDOW, device=device) + 0.5 - MARGIN
    for v, sign in ((0, 1.0), (1, -1.0)):
        move = torch.from_numpy(d[v]).to(device).float()
        for j in range(len(sizes)):
            at = centres[j].to(device) + move + all_shift[:, j]
            for rows in torch.arange(n, device=device).split(500):
                parts = [(axis[None] - at[rows, k, None]).square() for k in range(3)]
                dist = (parts[0][:, :, None, None] + parts[1][:, None, :, None] + parts[2][:, None, None, :]).sqrt_()
                signal = (0.5 + sizes[j] / 2 - dist).clamp_(0, 1) * (0.20 * all_strength[rows, j, None, None, None])
                scans[v, rows] += sign * signal
    return scans, strength.numpy(), diameters, d


def crop(scans):
    k = slice(MARGIN, MARGIN + SIDE)
    return scans[..., k, k, k]


def moved(scans, size, gen):
    """Each scan of a batch [2, b, W, W, W] moved on its own by up to ``size`` voxels and degrees, then cropped."""
    x = scans.flatten(0, 1)
    n = len(x)
    u = torch.rand(n, 6, device=x.device, generator=gen) * 2 - 1
    a, b, c = (u[:, :3] * math.radians(size)).unbind(1)
    one, nil = torch.ones_like(a), torch.zeros_like(a)
    rx = torch.stack([one, nil, nil, nil, a.cos(), -a.sin(), nil, a.sin(), a.cos()], 1).view(n, 3, 3)
    ry = torch.stack([b.cos(), nil, b.sin(), nil, one, nil, -b.sin(), nil, b.cos()], 1).view(n, 3, 3)
    rz = torch.stack([c.cos(), -c.sin(), nil, c.sin(), c.cos(), nil, nil, nil, one], 1).view(n, 3, 3)
    theta = torch.cat([rz @ ry @ rx * (SIDE / WINDOW), (u[:, 3:] * size * 2 / WINDOW)[:, :, None]], 2)
    grid = F.affine_grid(theta, [n, 1, SIDE, SIDE, SIDE], align_corners=False)
    out = F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.view(2, -1, 1, SIDE, SIDE, SIDE)


def train(arm, start, window, fitted, schedule, seed, spec):
    """train401.train with optional moves; the answers always come from the unmoved scans."""
    import copy

    device = window.device
    nets = copy.deepcopy(start).to(device)
    model, detail = nn.ModuleList([nets]), None
    if arm == "detail":
        detail = D.DetailLoss(T.WIDTH, fitted).to(device)
        spots = detail.sample(len(schedule), torch.Generator(device=device).manual_seed(seed + 20000))
        model.append(detail)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=device.type == "cuda")
    gen = torch.Generator(device=device).manual_seed(seed + 30000)
    still = None if spec.get("moves") else crop(window)[:, :, None].contiguous()
    kept = []
    for step, rows in enumerate(schedule.unbind()):
        x = moved(window[:, rows], spec["moves"], gen) if spec.get("moves") else still[:, rows]
        optimizer.zero_grad(set_to_none=True)
        z = [net(scan) for net, scan in zip(nets, x.unbind())]
        main = T.global_match(z)
        local = detail(z, rows, spots[step]) if detail is not None else main.new_zeros(())
        (main + 4 * local).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        kept.append(torch.stack((main.detach(), local.detach())))
    return nets, detail, torch.stack(kept).cpu().numpy()


def predict(x, y, n_train, n_val=400):
    """score401.predict with the number of training people as an argument."""

    def scaled(a):
        return (a - a[:n_train].mean(0)) / a[:n_train].std(0).clip(1e-8)

    val, test = slice(n_train, n_train + n_val), slice(n_train + n_val, None)
    x = scaled(x.astype(np.float64))
    mean = y[:n_train].mean(0)
    i, j = np.triu_indices(x.shape[1])
    best, out = np.full(y.shape[1], np.inf), np.full_like(y[test], np.nan, dtype=np.float64)
    for f in (x, np.column_stack([x, scaled(x[:, i] * x[:, j])])):
        a = f[:n_train]
        gram, rhs = a.T @ a / n_train, a.T @ (y[:n_train] - mean) / n_train
        for penalty in (0.0001, 0.001, 0.01, 0.1, 1.0):
            w = np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)
            mse = np.mean((f[val] @ w + mean - y[val]) ** 2, axis=0)
            keep = mse < best
            best[keep] = mse[keep]
            out[:, keep] = f[test] @ w[:, keep] + mean[keep]
    return 1 - ((y[test] - out) ** 2).sum(0) / ((y[test] - y[test].mean(0)) ** 2).sum(0)


def unit_r(codes):
    a = (codes - codes.mean(1, keepdims=True)) / (codes.std(1, keepdims=True) + 1e-8)
    return float(np.abs((a[0] * a[1]).mean(0)).mean())


def known_place(scans, strength, sizes, d):
    """Can the signals be seen at all? Correlation of each one's mean value at its true place with its strength."""
    out = []
    for j, (centre, size) in enumerate(zip(B.CENTRES, sizes)):
        for v in range(2):
            got = []
            for i in range(0, scans.shape[1], 4):
                c = np.array(centre) + MARGIN + d[v, i]
                r = max(size // 2, 1)
                box = [slice(max(int(q) - r, 0), int(q) + r) for q in c]
                got.append(float(scans[v, i][tuple(box)].mean()))
            out.append(np.corrcoef(got, strength[::4, j])[0, 1] ** 2)
    return float(np.mean(out))


def one(whole, anatomy, seed, name, device):
    spec, n_all = VARIANTS[name], B.SPLITS["train"]
    n, steps = spec.get("people", n_all), spec.get("steps", T.STEPS)
    window, strength, sizes, d = build(whole, seed, spec, device)
    keep = np.r_[np.arange(n), np.arange(n_all, len(whole[0]))]
    test = np.arange(n_all + B.SPLITS["val"], len(whole[0]))
    y = np.column_stack([strength, anatomy]).astype(np.float64)
    torch.manual_seed(seed)
    start = T.pair(T.encoder()).to(device)
    T.decoder()  # stage 401 built it before the local heads, so their starting weights depend on it
    schedule = T.batches(seed, n, steps).to(device)
    still = crop(window)
    pairs = [[still[v, idx] for v in range(2)] for idx in (np.arange(n), test)]
    bases = [A.Broad(x, device) for x in pairs[0]]
    found, (coarse, (coarse_new,)) = A.places(pairs[0], bases, (1, 2), 6, device, others=[pairs[1]])
    p, own, (new,) = A.active(found)
    s_new, _ = A.shared(new, p)
    s_train, r = A.shared(own, p)
    rng = np.random.default_rng(seed + 9)
    groups = dict(
        train=(own.flatten(2), coarse, [torch.from_numpy(rng.choice(n, 32, replace=False)) for _ in range(40)]),
        new=(new.flatten(2), coarse_new, [torch.from_numpy(rng.choice(len(test), 32, replace=False)) for _ in range(40)]),
    )
    row = dict(variant=name, seed=seed, people=n, steps=steps, visible=known_place(window[:, test], strength[test], sizes, d[:, test]),
               shared=dict(train=s_train.mean().item(), new=s_new.mean().item()),
               held=dict(zip(("new", "train"), A.held(own[1].flatten(1), new[1].flatten(1), T.WIDTH, p))), arms={})
    for g, (ans, co, sets) in groups.items():
        nothing = A.local_loss(lambda rows: torch.zeros(2, len(rows), ans.shape[2], device=device), ans, co, sets, p, device)
        best = A.local_loss(lambda rows: (ans[:, rows] * r.flatten()).to(device), ans, co, sets, p, device)
        row.setdefault("nothing", {})[g], row.setdefault("own_scan", {})[g] = nothing, best
    for arm in ARMS:
        now = time.monotonic()
        nets, detail, losses = train(arm, start, window[:, :n], (coarse, own, p), schedule, seed, spec)
        nets.eval()
        with torch.no_grad():
            codes = torch.stack([torch.cat([net(x[:, None]) for x in still[v].split(256)]) for v, net in enumerate(nets)])
        z = codes.cpu().numpy()
        scores = np.stack([predict(z[v][keep], y[keep], n) for v in range(2)])
        by = [[float(s[:6][sizes == q].mean()) for q in SIZES] + [float(s[6]), float(s[7])] for s in scores]
        info = dict(r2=by, first=losses[:100].mean(0).tolist(), last=losses[-100:].mean(0).tolist(),
                    unit_r=dict(train=unit_r(z[:, :n][:, :1000]), new=unit_r(z[:, test])), seconds=time.monotonic() - now)
        if detail is not None:
            info["local"] = {}
            for g, (ans, co, sets) in groups.items():
                idx = torch.as_tensor(np.arange(n) if g == "train" else test, device=device)

                @torch.no_grad()
                def pred(rows):
                    c = codes[:, idx[rows.to(device)]]
                    return torch.stack([h(D.standardize(c[v])) for v, h in enumerate(detail.heads)])

                info["local"][g] = A.local_loss(pred, ans, co, sets, p, device)
        row["arms"][arm] = info
    return row


def report(out):
    rows = [json.loads(f.read_text()) for f in sorted(Path(out).glob("*.json"))]
    base = None
    print(f"{'change':8} runs | two-voxel plain  local  lead | four  six (local-plain) | broad anatomy plain local diff (runs worse by .05) | answers shared new | gain on new / training people | code T1-FLAIR r new: plain local")
    for name in VARIANTS:
        got = [r for r in rows if r["variant"] == name]
        if not got:
            continue
        low = {a: np.array([np.min(r["arms"][a]["r2"], 0) for r in got]) for a in ARMS}
        lead = low["detail"] - low["plain"]
        broad = {a: low[a][:, 3:].mean(1) for a in ARMS}
        gain = [(r["nothing"]["new"] - r["arms"]["detail"]["local"]["new"]) / (r["nothing"]["train"] - r["arms"]["detail"]["local"]["train"]) for r in got]
        if name == "base":
            base = lead[:, 0].mean()
        part = "" if base is None else f"{lead[:, 0].mean() / base:.2f} of base"
        diff = broad["detail"] - broad["plain"]
        print(f"{name:8} {len(got)} | {low['plain'][:, 0].mean():.3f} {low['detail'][:, 0].mean():.3f} {lead[:, 0].mean():+.3f} {part} | "
              f"{lead[:, 1].mean():+.3f} {lead[:, 2].mean():+.3f} | {broad['plain'].mean():.3f} {broad['detail'].mean():.3f} {diff.mean():+.3f} ({(diff <= -.05).sum()}) | "
              f"{np.mean([r['shared']['new'] for r in got]):.3f} | {np.mean(gain):.2f} | "
              f"{np.mean([r['arms']['plain']['unit_r']['new'] for r in got]):.2f} {np.mean([r['arms']['detail']['unit_r']['new'] for r in got]):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("run", "report"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(B.SEEDS))
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    if a.what == "report":
        return report(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    whole, anatomy = volumes()
    for name in a.variants:
        for seed in a.seeds:
            path = a.out / f"{name}_{seed}.json"
            if path.exists():
                continue
            row = one(whole, anatomy, seed, name, device)
            path.write_text(json.dumps(row, allow_nan=False))
            print(time.strftime("%H:%M:%S"), name, seed, {k: [round(x, 3) for x in np.min(v["r2"], 0)] for k, v in row["arms"].items()},
                  "s", [round(v["seconds"]) for v in row["arms"].values()], flush=True)


if __name__ == "__main__":
    main()
