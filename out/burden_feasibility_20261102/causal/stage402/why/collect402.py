"""Stage 402 follow-up, ADNI side, first of two scripts (rules in RULES.md). Runs on the cluster beside the scans.

Saved networks only, nothing is trained. Writes OUT/gpu.json (group results) and OUT/features.npz (per person, for
read402.py; stays on the cluster).

  python collect402.py ADNI --seed 1 --out ADNI/stage402/why/s1 [--offsets CSV]
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import answers402 as A
import detail402
import warm
from data import cluster_batches as cb
from detail401 import DetailLoss, standardize

PLAIN = "adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}"
STEPS = (2000, 4000, 6000, 10000, 14000, 20000)
SPLITS = ("train", "val", "test")
GROUPS, SETS = 5, 40  # random groups of as many training people as there are new ones; look-alike batches per group
T0 = time.time()


def say(*x):
    print(f"[{time.time() - T0:6.0f} s]", *x, flush=True)


class People:
    """Some rows of one scan type's whole bank (people x D x H x W in memory), read as answers402 reads a tensor."""

    def __init__(self, bank, rows):
        self.bank, self.rows = bank, torch.as_tensor(np.asarray(rows), dtype=torch.long)
        self.shape = (len(self.rows), *bank.shape[1:])
        self.whole = len(self.rows) == int(self.rows[-1] - self.rows[0]) + 1 and bool((self.rows.diff() == 1).all())

    def __getitem__(self, key):
        part = self.bank[:, key[1]]
        if self.whole:
            return part[int(self.rows[0]) : int(self.rows[-1]) + 1]
        return part.index_select(0, self.rows)

    def split(self, k):
        for r in self.rows.split(k):
            yield self.bank.index_select(0, r)


def load(root):
    """Everyone's scans in memory, training people first, per scan type; the counts and the IDs."""
    banks, n = [], []
    for v in ("t1", "flair"):
        parts = [np.load(f"{root}/{s}_{v}.npy", mmap_mode="r") for s in SPLITS]
        n = [len(p) for p in parts]
        bank = torch.empty((sum(n), *parts[0].shape[1:]), dtype=torch.from_numpy(parts[0][:1].copy()).dtype)
        at = 0
        for p in parts:
            for i in range(0, len(p), 32):
                chunk = torch.from_numpy(np.array(p[i : i + 32]))
                bank[at : at + len(chunk)] = chunk
                at += len(chunk)
        banks.append(bank)
        say("in memory", Path(root).name, v, tuple(bank.shape), bank.dtype)
    ids = np.concatenate([np.load(f"{root}/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])
    return banks, n, ids


def wide_slab(volumes, begin, scale, block, device):
    """answers402.raw_slab with two patches of margin on each side instead of one: the same values, but patches as large
    as the slab have the three patches in depth that the pooling needs."""
    first = max(0, begin - 2 * scale)
    offset = (begin - first) // scale
    end = offset + block // scale
    x = volumes[:, first : begin + block + 2 * scale].contiguous().to(device).float()[:, None]
    full, p = (F.avg_pool3d(a, scale, scale) for a in ((x != 0).float().mean(0, keepdim=True), x))

    def around(a):
        return F.avg_pool3d(a, 3, 1, padding=1, count_include_pad=False)[:, :, offset:end]

    return (p[:, :, offset:end] - around(p)).flatten(1), around(full).flatten()


def fit_and_read(banks, fitting, groups, scales, block, device):
    """Places and answers fitted on ``fitting`` people and read in each group. (p, own, others, coarse, coarse_others)"""
    views = [People(b, fitting) for b in banks]
    others = [[People(b, g) for b in banks] for g in groups]
    bases = [A.Broad(v, device) for v in views]
    out, (coarse, coarse_others) = A.places(views, bases, scales, block, device, others)
    p, own, rest = A.active(out)
    return p, own, rest, coarse, coarse_others


def r_squared(answers, p):
    s, _ = A.shared(answers, p)
    return [float(x) for x in s] + [float(s.mean())]


def start_net(run, device):
    """A run's network before training, as the trainer builds it: drawn with two input channels, the second then cut
    (stage 277's load_start; load_ae_run's untrained network is another draw)."""
    a = json.loads((Path(run) / "report.json").read_text())["args"]
    assert a["cut_residual"] == "True" and a["fifth_conv"] == "True" and a["backbone"] == "ae"
    seed, args = int(a["seed"]), warm.run_args()
    torch.manual_seed(seed)
    model = warm.T.build_encoder(args)
    edge = int(np.load(f"{a['bank']}/train_{a['t1key']}.npy", mmap_mode="r").shape[-1])
    pool = warm.ae_arm(model, seed, 2, edge, int(a["content_units"]), True)
    warm.cut_residual_channel(model)
    return model.to(device).eval(), pool.to(device).eval()


def heldout_loss(z, model, args, device):
    """The usual loss on the validation people's codes, in the trainer's own batches (warm.evaluate_real)."""
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    return float(np.mean([
        float(warm.T.contrastive_loss(torch.cat([z[0, s : s + 32], z[1, s : s + 32]]).to(device), model, args, sim, crit, None))
        for s in range(0, z.shape[1] - 32 + 1, 32)]))


def load_nets(run, steps, device):
    nets = {0: start_net(run, device)}
    for s in steps:
        _, m, q, _, _ = warm.load_ae_run(run, "cpu", trained=False)
        state = torch.load(Path(run) / f"model_{s:05d}.pt", map_location="cpu", weights_only=False)
        assert int(state["step"]) == s
        m.load_state_dict(state["model"])
        q.load_state_dict(state["pool"])
        nets[s] = (m.to(device).eval(), q.to(device).eval())
    return nets


@torch.no_grad()
def encode(nets, last, banks, device, batch, move=None):
    """Every network's code [2, people, units], and for those in ``last`` the features entering the last layer."""
    n = len(banks[0])
    codes, deep = {k: [] for k in nets}, {k: [] for k in last}
    for i in range(0, n, batch):
        x = torch.cat([b[i : i + batch] for b in banks])[:, None].to(device).float()
        if move is not None:
            x = move(x)
        for k, (model, pool) in nets.items():
            halves = x.chunk(2)
            if k in deep:
                f = [enc.net[:-1](h) for enc, h in zip(encoders(model), halves)]
                deep[k].append(torch.stack(f).cpu())
                z = torch.cat([enc.net[-1](a) for enc, a in zip(encoders(model), f)])
            else:
                z = pool(model._encode(x, 2, None))
            codes[k].append(torch.stack(z.chunk(2)).cpu())
        if i % (20 * batch) == 0:
            say("encoded", i, "of", n)
    return {k: torch.cat(v, 1) for k, v in codes.items()}, {k: torch.cat(v, 1) for k, v in deep.items()}


def encoders(model):
    """The T1 and FLAIR networks, in the order model._encode uses them."""
    return model.encoder, model.encoder_v1


def check_order(model, pool, device, edge):
    """model._encode must give the first half to ``encoder`` and the second to ``encoder_v1``."""
    with torch.no_grad():
        x = torch.randn(2, 1, edge, edge, edge, device=device)
        a = pool(model._encode(x, 2, None))
        b = torch.cat([e(h).flatten(1) for e, h in zip(encoders(model), x.chunk(2))])
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), "the two networks are used in another order"


def look_alikes(codes, people, sets, rng):
    """Training's batches inside one group: an anchor and its 31 nearest, by both scans' codes. Rows of ``people``."""
    z = np.concatenate([codes[0][people].numpy(), codes[1][people].numpy()], 1)
    near = cb.nearest_neighbours(z, 31)
    anchors = rng.choice(len(people), sets, replace=False)
    return [torch.as_tensor(np.r_[a, near[a]]) for a in anchors]


def shrunk(pred, c):
    return lambda rows: pred(rows) * c


def local_checks(codes, heads, own, new, coarse, coarse_new, p, r, seed, device):
    """Check 4: what the trained heads gain over knowing nothing, in new people and in as many training people."""
    n, m = own.shape[1], new.shape[1]
    rng = np.random.default_rng(402_000 + seed)
    everyone = torch.cat([own.flatten(2), new.flatten(2)], 1)
    around = torch.cat([coarse, coarse_new])
    groups = {"new": [np.arange(n, n + m)], "train": [np.sort(rng.choice(n, m, replace=False)) for _ in range(GROUPS)]}
    out = {}
    for name, people_sets in groups.items():
        rows_out = []
        for people in people_sets:
            z, ans, near = codes[:, people].to(device), everyone[:, people], around[people]
            sets = look_alikes(codes, people, SETS, rng)

            @torch.no_grad()
            def trained(rows):
                rows = rows.to(device)
                return torch.stack([h(standardize(z[v, rows])) for v, h in enumerate(heads)])

            def nothing(rows):
                return torch.zeros(2, len(rows), ans.shape[2], device=device)

            def own_scan(rows):
                return (ans[:, rows] * r.flatten()).to(device)

            row = {k: A.local_loss(f, ans, near, sets, p, device) for k, f in (("nothing", nothing), ("trained", trained), ("own_scan", own_scan))}
            row["shrunk"] = {c: A.local_loss(shrunk(trained, c), ans, near, sets, p, device) for c in (0.1, 0.2, 0.35, 0.5, 0.7)}
            rows_out.append(row)
        out[name] = rows_out
    gain = {k: [x["nothing"] - x["trained"] for x in v] for k, v in out.items()}
    best = {k: [x["nothing"] - min(x["trained"], *x["shrunk"].values()) for x in v] for k, v in out.items()}
    out["gain"] = gain
    out["ratio"] = gain["new"][0] / float(np.mean(gain["train"]))
    out["gain_best_shrink"] = best
    return out


def ridge_folds(x, y, w, folds, device):
    """Weighted share of y's variation read from x by ridge in held-out folds (0: no better than the fitting people's
    mean); one penalty per fit, by leave-one-out. x people x units, y people x places, w the places' weights."""
    x, y, w = x.to(device).double(), y.to(device).float(), w.to(device).float()
    sse = sst = 0.0
    for held in folds:
        fit = np.setdiff1d(np.arange(len(x)), held)
        mu, sd = x[fit].mean(0), x[fit].std(0).clamp_min(1e-8)
        a, b = (x[fit] - mu) / sd, (x[held] - mu) / sd
        yf, m = y[fit], y[fit].mean(0)
        u, s, vh = torch.linalg.svd(a, full_matrices=False)
        uty = u.T.float() @ (yf - m)
        best = None
        for lam in np.logspace(-1, 6, 15):
            shrink = (s**2 / (s**2 + lam)).float()
            lever = 1 - 1 / len(fit) - (u.float() ** 2 @ shrink)
            err = ((yf - m) - u.float() @ (shrink[:, None] * uty)) / lever[:, None]
            loo = float((err.square().mean(0) * w).sum())
            if best is None or loo < best[0]:
                best = (loo, lam)
        lam = best[1]
        coef = vh.T.float() @ ((s / (s**2 + lam)).float()[:, None] * uty)
        guess = m + b.float() @ coef
        sse += float(((y[held] - guess).square().sum(0) * w).sum())
        sst += float(((y[held] - m).square().sum(0) * w).sum())
    return 1 - sse / sst


def code_shares(codes, own, new, p, seed, device):
    """The share of the answers (own scan's, other scan's) each code holds: ridge within new people, within as many
    training people, and fitted on all training people then read in new ones."""
    n, m = own.shape[1], new.shape[1]
    rng = np.random.default_rng(403_000 + seed)
    w = (p / len(p)).flatten()
    groups = {"new": np.arange(n, n + m), **{f"train{i}": np.sort(rng.choice(n, m, replace=False)) for i in range(2)}}
    folds = {g: np.array_split(rng.permutation(m), 5) for g in groups}
    everyone = torch.cat([own.flatten(2), new.flatten(2)], 1)
    out = {}
    for label, z in codes.items():
        res = {}
        for which, flip in (("own", 0), ("other", 1)):
            for g, people in groups.items():
                res[f"{which}_{g}"] = float(np.mean([ridge_folds(z[v][people], everyone[v ^ flip][people], w, folds[g], device) for v in range(2)]))
            res[f"{which}_train_to_new"] = float(np.mean([
                ridge_folds(z[v], everyone[v ^ flip], w, [np.arange(n, n + m)], device) for v in range(2)]))
        out[label] = res
        say("answers read from", label, {k: round(x, 3) for k, x in res.items()})
    return out


def code_to_code(codes, pairs, n, device):
    """How much of one code's units another predicts in new people (ridge fitted on training people)."""
    out, new = {}, np.arange(n, codes[pairs[0][0]].shape[1])
    for a, b in pairs:
        vals = []
        for v in range(2):
            y = codes[b][v]
            y = (y - y[:n].mean(0)) / y[:n].std(0).clamp_min(1e-8)
            vals.append(ridge_folds(codes[a][v], y, torch.full((y.shape[1],), 1 / y.shape[1]), [new], device))
        out[f"{a} -> {b}"] = float(np.mean(vals))
    return out


def spread_dims(z, n):
    """Participation ratio of each code's standardized units, training and new people."""
    out = {}
    for g, rows in (("train", slice(0, n)), ("new", slice(n, None))):
        r = []
        for v in range(2):
            a = z[v][rows].double()
            a = (a - a.mean(0)) / a.std(0).clamp_min(1e-8)
            e = torch.linalg.eigvalsh(a.T @ a / len(a)).clamp_min(0)
            r.append(float(e.sum() ** 2 / e.square().sum()))
        out[g] = float(np.mean(r))
    return out


def unit_r(z, rows):
    a = z[:, rows].double()
    a = (a - a.mean(1, keepdim=True)) / a.std(1, keepdim=True).clamp_min(1e-8)
    return float((a[0] * a[1]).mean(0).abs().mean())


def components(x, n, device, seed, w=None, keep=None):
    """Scores on the training people's principal components, turned at random so that no component stands out in a
    reader that scales each column. x people x features (first n fit). Returns people x components."""
    x = x.to(device).float()
    if w is not None:
        x = x * w.to(device).sqrt()
    x = x - x[:n].mean(0)
    gram = (x[:n] @ x[:n].T).double()
    vals, vecs = torch.linalg.eigh(gram)
    order = vals.argsort(descending=True)
    good = order[vals[order] > vals.max() * 1e-7][:keep]
    axes = (x[:n].T @ vecs[:, good].float()) / vals[good].sqrt().float()
    scores = (x @ axes).cpu()
    g = torch.Generator().manual_seed(404_000 + seed)
    q, _ = torch.linalg.qr(torch.randn(len(good), len(good), generator=g, dtype=torch.float64))
    return scores @ q.float()


def gradient_sizes(run, steps_state, fitted, banks, codes, args, seed, device, sets=12):
    """Check 7: the local task's pull on the network against the usual loss's, on training's own kind of batch."""
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    out = {}
    for step, (model, pool, detail) in steps_state.items():
        rng, aug = np.random.default_rng(405_000 + seed), np.random.default_rng(406_000 + seed)
        z = codes[step][:, : len(fitted[0])]
        near = cb.nearest_neighbours(np.concatenate(list(z.numpy()), 1), 31)
        spots = detail.sample(sets, torch.Generator(device=device).manual_seed(407_000 + seed), count=detail402.DRAWS)
        params = [q for q in model.parameters() if q.requires_grad]
        rows_out = []
        for i, a in enumerate(rng.choice(len(near), sets, replace=False)):
            rows = np.r_[a, near[a]]
            x = torch.cat([b[rows] for b in banks])[:, None].to(device).float()
            code = pool(model._encode(warm.jitter(x, 3.0, 3.0, aug, False), 2, None))
            usual = warm.T.contrastive_loss(code, model, args, sim, crit, None)
            local = detail402.WEIGHT * detail(torch.stack(code.chunk(2)), torch.as_tensor(rows, device=device), spots[i])
            ga = torch.autograd.grad(usual, params, retain_graph=True, allow_unused=True)
            gb = torch.autograd.grad(local, params, allow_unused=True)
            pairs = [(u.flatten(), v.flatten()) for u, v in zip(ga, gb) if u is not None]
            na, nb = (math.sqrt(sum(float(t[k].double().square().sum()) for t in pairs)) for k in range(2))
            dot = sum(float((u.double() * v.double()).sum()) for u, v in pairs)
            rows_out.append([float(usual.detach()), float(local.detach()) / detail402.WEIGHT, na, nb, dot / (na * nb)])
        q = np.array(rows_out)
        out[step] = dict(zip(("usual_loss", "local_loss", "usual_gradient", "local_gradient", "cosine"), q.mean(0).tolist()),
                         ratio=float(np.median(q[:, 3] / q[:, 2])), clip=float(args.grad_clip))
        say("gradients at step", step, out[step])
    return out


def aligned_at_2mm(adni, device):
    """Check 1b: the stored and the aligned 2 mm scans of the same people; 2 mm patches in 6 mm blocks as the 1 mm task,
    and (described) 2 and 4 mm patches in 12 mm blocks."""
    stored, n_old, ids_old = load(adni / "bank_n4_96")
    lined, n_new, ids_new = load(adni / "bank_n4_96_coreg")
    where = {s: i for i, s in enumerate(ids_old)}
    same = np.array([where[s] for s in ids_new])
    assert np.all(np.diff(same) > 0) and (same[: n_new[0]] < n_old[0]).all() and (same[n_new[0] :] >= n_old[0]).all()
    out = dict(people=[int(n_new[0]), int(sum(n_new[1:]))])
    out["t1_largest_difference"] = float((People(stored[0], same[:20])[:, slice(40, 46)].float() - People(lined[0], np.arange(20))[:, slice(40, 46)].float()).abs().max())
    for name, banks, rows in (("stored", stored, same), ("aligned", lined, np.arange(len(same)))):
        tr, new = rows[: n_new[0]], rows[n_new[0] :]
        for key, scales, block in (("2mm_in_6mm", (1,), 3), ("2_and_4mm_in_12mm", (1, 2), 6)):
            p, own, (got,), _, _ = fit_and_read(banks, tr, [new], scales, block, device)
            out[f"{name}_{key}"] = dict(new=r_squared(got, p), train=r_squared(own, p), places=int(p.shape[1]))
            say(name, key, out[f"{name}_{key}"])
    return out


def aligned_thirds(banks, ids, path, device):
    """Check 1a: places chosen on the middle third by offset, read in the best and the worst aligned thirds."""
    with open(path) as f:
        offset = {r["subject"]: float(r["offset_mm"]) for r in csv.DictReader(f)}
    mm = np.array([offset.get(s, np.nan) for s in ids])
    have = np.flatnonzero(np.isfinite(mm))
    order = have[np.argsort(mm[have], kind="stable")]
    best, middle, worst = (np.sort(x) for x in np.array_split(order, 3))
    p, own, (a, b), _, _ = fit_and_read(banks, middle, [best, worst], detail402.SCALES, detail402.BLOCK, device)
    return dict(people=[len(best), len(middle), len(worst)], missing=int(len(ids) - len(have)),
                median_mm=[float(np.median(mm[g])) for g in (best, middle, worst)],
                best=r_squared(a, p), worst=r_squared(b, p), middle_chosen_on=r_squared(own, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adni", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offsets", type=Path)
    ap.add_argument("--bank", default="bank_n4_192")
    ap.add_argument("--steps", type=int, nargs="+", default=list(STEPS))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-2mm", action="store_true")
    a = ap.parse_args()
    adni, seed, device = a.adni, a.seed, "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    final = a.steps[-1]
    say("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "", "threads", torch.get_num_threads())
    result = dict(seed=seed, steps=a.steps)

    def keep():
        (a.out / "gpu.partial").write_text(json.dumps(result, allow_nan=False, indent=1))

    if not a.skip_2mm:
        with torch.no_grad():
            result["at_2mm"] = aligned_at_2mm(adni, device)
        keep()
    banks, counts, ids = load(adni / a.bank)
    n, m = counts[0], sum(counts[1:])
    result["people"] = [n, m]

    with torch.no_grad():
        p, own, (new,), coarse, (coarse_new,) = fit_and_read(banks, np.arange(n), [np.arange(n, n + m)], detail402.SCALES, detail402.BLOCK, device)
        say("answers", tuple(own.shape), tuple(new.shape))
        run = adni / "stage402" / f"local402_s{seed}"
        fitted, _ = torch.load(run / "local.pt", map_location="cpu", weights_only=True)
        same_shape = fitted[1].shape == own.shape
        gate = dict(shape=same_shape)
        if same_shape:
            gap = (fitted[1] - own).abs()
            gate.update(largest=float(gap.max()), places_alike=float((gap.amax((0, 1)) <= 0.01).float().mean()),
                        weights=float((fitted[2] - p).abs().max()), coarse=float((fitted[0] - coarse).abs().max()))
            gate["passed"] = bool(gate["largest"] <= 0.01 or gate["places_alike"] >= 0.99)
        result["gate_answers"] = gate
        say("gate, answers", gate)
        _, r = A.shared(own, p)
        rng = np.random.default_rng(401_000 + seed)
        result["shared"] = dict(
            new=r_squared(new, p), train_chosen_on=r_squared(own, p),
            train_groups=[r_squared(own[:, np.sort(rng.choice(n, m, replace=False))], p)[-1] for _ in range(GROUPS)],
            places=int(p.shape[1]), used=(p > 0).sum(1).tolist())
        say("shared", result["shared"])
        held = {}
        for v, view in enumerate(("T1", "FLAIR")):
            for k in (100, 512):
                held[f"{view}_{k}"] = A.held(own[v].flatten(1).to(device), new[v].flatten(1).to(device), k, p.to(device))
        result["held"] = held
        say("held by the best directions (new people, training people)", held)
        coarser, narrow = {}, A.raw_slab
        A.raw_slab = wide_slab
        for key, scales, block in (("3_and_6mm", (3, 6), 6), ("12mm", (12,), 12)):  # described: larger patches
            q, o, (g,), _, _ = fit_and_read(banks, np.arange(n), [np.arange(n, n + m)], scales, block, device)
            coarser[key] = (q, torch.cat([o.flatten(2), g.flatten(2)], 1))
            result["shared_" + key] = dict(new=r_squared(g, q), train_chosen_on=r_squared(o, q), places=int(q.shape[1]))
            say("shared", key, result["shared_" + key])
        q, o, _, _, _ = fit_and_read(banks, np.arange(n), [np.arange(n, n + m)], detail402.SCALES, detail402.BLOCK, device)
        result["wide_slab_difference"] = float((o - own).abs().max()) if o.shape == own.shape else None
        A.raw_slab = narrow
        if a.offsets:
            result["thirds"] = aligned_thirds(banks, ids, a.offsets, device)
            say("thirds", result["thirds"])
    keep()

    args = warm.run_args()  # as warm.main sets them for these runs
    args.contrastive_loss_type, args.patch_loss_weight = "infonce", 0.0
    args.content_channels = int(np.load(adni / "stage402/exports" / f"local402_s{seed}.npz")["code_val"].shape[2])
    nets, last = {}, []
    for label, folder in (("local", run), ("plain", adni / "runs" / PLAIN.format(seed))):
        got = load_nets(folder, a.steps, device)
        check_order(*got[final], device, banks[0].shape[-1])
        if label == "local":
            nets["start"] = got[0]
        else:
            result["start_gap"] = float(max((x - y).abs().max() for x, y in zip(got[0][0].state_dict().values(), nets["start"][0].state_dict().values())))
        nets.update({f"{label}_{s}": got[s] for s in a.steps})
    last = ["start", f"local_{final}", f"plain_{final}"]
    codes, deep = encode(nets, last, banks, device, a.batch)
    gate = {}
    for label, file in (("local", adni / "stage402/exports" / f"local402_s{seed}.npz"), ("plain", adni / "stage276/exports" / (PLAIN.format(seed) + "_step20k.npz"))):
        with np.load(file) as d:
            saved = np.concatenate([d[f"code_{s}"] for s in SPLITS], 1)
        mine = codes[f"{label}_{final}"].numpy()
        gate[label] = float(np.linalg.norm(mine - saved) / np.linalg.norm(saved - saved.mean(1, keepdims=True)))
    result["gate_codes"] = dict(gate, passed=bool(max(gate.values()) < 0.001))
    off = {}
    for label, folder in (("local", run), ("plain", adni / "runs" / PLAIN.format(seed))):
        logged = {h["step"]: h["heldout"]["heldout_loss"] for h in json.loads((folder / "report.json").read_text())["history"]}
        for s in (0, *a.steps):
            name = f"{label}_{s}" if s else "start"
            off[f"{label}_{s}"] = [heldout_loss(codes[name][:, n : n + counts[1]], nets[name][0], args, device), logged[s]]
    gap = max(abs(x - y) for x, y in off.values())
    result["gate_heldout_loss"] = dict(ours_and_logged=off, largest=gap, passed=gap <= 0.005)
    say("gate, held-out loss against the training log", result["gate_heldout_loss"])
    say("gate, codes", result["gate_codes"])
    result["unit_r"] = {k: dict(train=unit_r(z, slice(0, n)), new=unit_r(z, slice(n, None))) for k, z in codes.items()}
    result["dims"] = {k: spread_dims(codes[k], n) for k in last}
    keep()

    state = torch.load(run / "resume.pt", map_location="cpu", weights_only=False)
    assert int(state["step"]) == final
    detail = DetailLoss(codes["start"].shape[2], fitted)
    detail.load_state_dict(state["detail402"])
    detail = detail.to(device)
    result["local_task"] = local_checks(codes[f"local_{final}"], detail.heads, own, new, coarse, coarse_new, p, r, seed, device)
    say("local task", {k: result["local_task"][k] for k in ("gain", "ratio", "gain_best_shrink")})
    move = np.random.default_rng(408_000 + seed)
    moved, _ = encode({"moved": nets[f"local_{final}"]}, [], banks, device, a.batch, lambda x: warm.jitter(x, 3.0, 3.0, move, False))
    got = local_checks(moved["moved"], detail.heads, own, new, coarse, coarse_new, p, r, seed, device)
    result["local_task_moved"] = {k: got[k] for k in ("gain", "ratio", "gain_best_shrink")}
    say("local task, moved scans", result["local_task_moved"])
    keep()

    with np.load(adni / "stage344/exports" / f"adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s{seed}_step20000.npz") as d:
        codes["auto"] = torch.from_numpy(np.concatenate([d[f"code_{s}"] for s in SPLITS], 1))
    other = {1: 2, 2: 1, 42: 1}[seed]
    with np.load(adni / "stage276/exports" / (PLAIN.format(other) + "_step20k.npz")) as d:
        codes["plain_other"] = torch.from_numpy(np.concatenate([d[f"code_{s}"] for s in SPLITS], 1))
    L, P = f"local_{final}", f"plain_{final}"
    with torch.no_grad():
        result["codes_hold"] = code_shares({k: codes[k] for k in (L, P, "plain_other", "auto", "start")}, own, new, p, seed, device)
        result["code_to_code"] = code_to_code(codes, [(L, P), (P, L), ("plain_other", P), (P, "plain_other"), ("auto", P), (P, "auto"), ("start", P), ("start", L)], n, device)
    say("code to code", result["code_to_code"])
    keep()

    with torch.random.fork_rng(devices=[]):  # the heads as training started them
        torch.default_generator.manual_seed(seed + 40200)
        first = DetailLoss(codes["start"].shape[2], fitted)
    result["gradients"] = gradient_sizes(run, {0: (*nets["start"], first.to(device)), final: (*nets[L], detail)}, fitted, banks,
                                         {0: codes["start"], final: codes[L]}, args, seed, device)
    keep()

    w = (p / len(p)).flatten()
    arrays = {f"code_{k}": z.numpy().astype("f") for k, z in codes.items()}
    with torch.no_grad():
        everyone = torch.cat([own.flatten(2), new.flatten(2)], 1)
        arrays["pc_answers"] = np.stack([components(everyone[v], n, device, seed, w).numpy() for v in range(2)])
        arrays["pc_answers512"] = np.stack([components(everyone[v], n, device, seed, w, 512).numpy() for v in range(2)])
        for key, (q, both) in coarser.items():
            arrays[f"pc_answers_{key}"] = np.stack([components(both[v], n, device, seed, (q / len(q)).flatten()).numpy() for v in range(2)])
        for k in last:
            arrays[f"pc_last_{k}"] = np.stack([components(deep[k][v], n, device, seed).numpy() for v in range(2)])
    np.savez(a.out / "features.tmp.npz", ids=ids, counts=np.array(counts), **arrays)
    (a.out / "features.tmp.npz").replace(a.out / "features.npz")
    result["columns"] = {k: list(x.shape) for k, x in arrays.items()}
    keep()
    (a.out / "gpu.partial").replace(a.out / "gpu.json")
    say("DONE", result["columns"])


if __name__ == "__main__":
    main()
