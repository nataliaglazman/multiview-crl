"""Stage 199 (rules in causal/stage199/NOTES.md, written 13 Dec 17:40 before any code or result): on ADNI, can stage
131's 2 mm encoder read the medial temporal and deep grey own parts when it is trained with them as labels (R199)?

Stage 131's recipe network, T1 view only: warm.py's backbone widened for the normative residual channel, TailCode
pooling, the head's first 20 outputs as the code, then a linear map to the MTL, DGM and VENT own parts. Trained with
MSE (the three groups weighted alike), the recipe's optimizer, clip, batch size and augmentation, five folds over stage
156's 1,019 subjects (its readout's folds); in each, the state with the lowest inner-validation loss predicts the held
fold. A diagnostic with labels, never the method.

Reused unchanged: the cluster's warm.py (run_args, widen_input, TailCode, interior_cells, jitter), stage 156's
region_adni (load_work, column_groups, unique_parts, bank_index) and stage 179's score179 (subjects_156).

    python supervise199.py OUT.json --work WORK --bank BANK --cached156 SCORE156.json --preds PREDS.npz
        [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank] [--steps 4000] [--every 250]
        [--gauge batch|running] [--readout pooled|dense]
    python supervise199.py rules OUT.json [--summary TXT]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

READ = ("MTL", "DGM", "VENT")
OWN = (("MT", "MTL"), ("DG", "DGM"))
CONTROL = ("V", "VENT")
GAIN, VENT_CHECK = 0.05, 0.13
UNITS, BATCH, SHIFT, DEGREES = 20, 32, 3.0, 3.0
STEPS, EVERY, INNER, INNER_SEED, MODEL_SEED = 4000, 250, 0.10, 199, 42
RESAMPLES, RESAMPLE_SEED = 1000, 199
MAP_CHANNELS, DENSE_HIDDEN, DENSE_DOWNSAMPLE, DENSE_GRID = 64, 100, 2, 6  # amendment A2: 24^3 map -> 6^3, flattened
STRETCH_197 = {"MTL": 0.167, "DGM": 0.391}  # stage 197's stretch maps (described)
CEILING_191 = {"MTL": 0.32, "DGM": 0.51}  # stage 191: group-median agreement of two segmenters (described)


def target_columns(groups):
    """The MTL, DGM and VENT columns, and each column's loss weight (each group's weights sum to 1 / 3)."""
    cols, weights, owner = [], [], []
    for g in READ:
        for j in groups[g]:
            cols.append(j)
            weights.append(1.0 / (len(groups[g]) * len(READ)))
            owner.append(g)
    return np.array(cols), np.array(weights), owner


def folds(n):
    from sklearn.model_selection import KFold

    return [held for _, held in KFold(5, shuffle=True, random_state=0).split(np.arange(n))]


def inner_split(rows, seed=INNER_SEED):
    rows = np.random.default_rng(seed).permutation(rows)
    k = max(1, int(round(INNER * len(rows))))
    return np.sort(rows[k:]), np.sort(rows[:k])


def column_r2(t, p):
    t, p = np.asarray(t, np.float64), np.asarray(p, np.float64)
    return 1.0 - ((t - p) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)


def group_reads(t, p, owner):
    """Per group, its columns' R² weighted by their variances (stage 156's read_crop)."""
    r2, var = column_r2(t, p), np.asarray(t, np.float64).var(0)
    owner = np.asarray(owner)
    return {g: float(np.sum(r2[owner == g] * var[owner == g]) / np.sum(var[owner == g])) for g in READ}


def intervals(t, p, owner, comps, seed=RESAMPLE_SEED, n=RESAMPLES):
    """95% intervals over subject resamples: each group's read, and each own pair's gain (component reads fixed)."""
    rng = np.random.default_rng(seed)
    draws = {g: [] for g in READ}
    for _ in range(n):
        rows = rng.integers(0, len(t), len(t))
        for g, v in group_reads(t[rows], p[rows], owner).items():
            draws[g].append(v)
    out = {}
    for g, v in draws.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[g] = {"read": [float(lo), float(hi)]}
        if g in comps:
            out[g]["gain"] = [float(lo - comps[g]), float(hi - comps[g])]
    return out


def summarize(reads, comps):
    """R199: each own pair's trained read against the T1 crop components' read."""
    pairs = {}
    for crop, g in OWN:
        gain = reads[g] - comps[g]
        pairs[f"{crop}-{g}"] = {"trained": reads[g], "components": comps[g], "gain": gain, "reads_more": gain >= GAIN}
    up = [k for k, p in pairs.items() if p["reads_more"]]
    if len(up) == len(OWN):
        verdict = "the network can read this anatomy"
    elif up:
        verdict = f"partly ({up[0]})"
    else:
        verdict = "it cannot"
    return {"pairs": pairs, "verdict": verdict}


def load_images(bank, subjects, where):
    """(n, 2, D, H, W) float16 in memory: each subject's T1 and its normative residual, read split by split."""
    by_split = {}
    for row, s in enumerate(subjects):
        split, i = where[s]
        by_split.setdefault(split, []).append((i, row))
    first = next(iter(by_split))
    shape = np.load(Path(bank) / f"{first}_t1.npy", mmap_mode="r").shape[1:]
    x = np.zeros((len(subjects), 2) + tuple(shape), np.float16)
    for split, pairs in by_split.items():
        pairs.sort()
        idx = np.array([i for i, _ in pairs])
        rows = np.array([r for _, r in pairs])
        for c, key in enumerate(("t1", "t1_res")):
            arr = np.load(Path(bank) / f"{split}_{key}.npy", mmap_mode="r")
            x[rows, c] = np.asarray(arr[idx], dtype=np.float16)
    return x


class Net:
    """Stage 131's recipe network for the T1 view: backbone (widened), TailCode (view 0), 20-unit code, linear map.
    readout="dense" (amendment A2): models.dense_readout's DenseReadout3d replaces TailCode and its head, same code width."""

    def __init__(self, bank, outputs, device, gauge="batch", readout="pooled"):
        import torch
        from torch import nn

        import training.main_conv_synthetic as T
        import warm as W

        args = W.run_args()
        args.seed, args.model_seed, args.loader_seed = MODEL_SEED, MODEL_SEED, MODEL_SEED + 10000
        args.patch_loss_weight = 0.0
        torch.manual_seed(MODEL_SEED)
        model = T.build_encoder(args)
        W.widen_input(model)
        latent = UNITS + args.latent_dim - args.content_channels
        self.backbone = model.encoder.to(device)
        if readout == "dense":
            from models.dense_readout import DenseReadout3d

            self.pool = None
            self.dense = DenseReadout3d(MAP_CHANNELS, DENSE_HIDDEN, UNITS, downsample=DENSE_DOWNSAMPLE,
                                        grid=DENSE_GRID).to(device)
        else:
            self.pool = W.TailCode(W.interior_cells(bank), latent=latent, units=UNITS, gauge=gauge).to(device)
            self.dense = None
        self.readout = nn.Linear(UNITS, outputs).to(device)
        self.lr, self.clip = args.lr, args.grad_clip
        self.modules = (self.backbone, self.pool or self.dense, self.readout)

    def parameters(self):
        return [p for m in self.modules for p in m.parameters()]

    def train(self, flag=True):
        for m in self.modules:
            m.train(flag)

    def state(self):
        return [copy.deepcopy(m.state_dict()) for m in self.modules]

    def load(self, state):
        for m, s in zip(self.modules, state):
            m.load_state_dict(s)

    def __call__(self, x):
        h = self.backbone(x)
        if self.dense is not None:
            return self.readout(self.dense(h))
        code = self.pool.head(self.pool.pooled_view(h, 0))[:, :UNITS]
        return self.readout(code)


def predict(net, x, rows, device, batch=BATCH):
    import torch

    net.train(False)
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            xb = torch.from_numpy(x[rows[start : start + batch]].astype(np.float32)).to(device)
            out.append(net(xb).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_fold(bank, x, t, weights, train_rows, inner_rows, device, steps, every, fold, gauge="batch",
               readout="pooled"):
    """One fold: the kept state's net, the training columns' mean and SD, and what training did."""
    import torch

    import warm as W

    mean, sd = t[train_rows].mean(0), t[train_rows].std(0)
    ts = (t - mean) / sd
    net = Net(bank, t.shape[1], device, gauge, readout)
    opt = torch.optim.AdamW(net.parameters(), lr=net.lr)
    w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    rng = np.random.default_rng(MODEL_SEED + fold)
    jit = np.random.default_rng(MODEL_SEED + 100 + fold)
    target = torch.as_tensor(ts, dtype=torch.float32)

    def inner_loss():
        p = predict(net, x, inner_rows, device)
        return float(((p - ts[inner_rows]) ** 2 * weights).sum(1).mean())

    best, kept, curve, start_loss = np.inf, None, [], None
    for step in range(1, steps + 1):
        net.train(True)
        rows = rng.choice(train_rows, BATCH, replace=False)
        xb = torch.from_numpy(x[rows].astype(np.float32)).to(device)
        xb = W.jitter(xb, SHIFT, DEGREES, jit)
        loss = (((net(xb) - target[rows].to(device)) ** 2) * w).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), net.clip)
        opt.step()
        if start_loss is None:
            start_loss = float(loss)
        if step % every == 0 or step == steps:
            v = inner_loss()
            curve.append([step, float(loss), v])
            if v < best:
                best, kept = v, (step, net.state())
            print(f"fold {fold} step {step}: batch loss {float(loss):.4f}, inner {v:.4f}", flush=True)
    net.load(kept[1])
    fit = predict(net, x, train_rows, device) * sd + mean
    info = {"kept_step": kept[0], "inner_loss": best, "first_batch_loss": start_loss, "curve": curve,
            "train_r2": None, "n_train": int(len(train_rows)), "n_inner": int(len(inner_rows))}
    return net, mean, sd, fit, info


def comps_156(path):
    regions = json.loads(Path(path).read_text())["sets"]["ANAT"]["step_a"]["regions"]
    return {g: float(regions[c]["T1"]["unique"][g]) for c, g in OWN + (CONTROL,)}


def score(out, a):
    import torch

    import region_adni as R

    report = {"stage": 199, "part": "adni"}

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 199 stops: {reason}")

    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        import score179 as S

        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    unique = R.unique_parts(z, groups, a.jobs)
    cols, weights, owner = target_columns(groups)
    t = unique[:, cols]
    comps = comps_156(a.cached156)
    x = load_images(a.bank, subjects, R.bank_index(a.bank))
    print(f"images: {x.shape} in memory", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report.update(device=device, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, gauge=a.gauge,
                  readout=a.readout)
    p = np.zeros_like(t)
    fold_of = np.zeros(len(t), int)
    info = []
    for k, held in enumerate(folds(len(t))):
        train_rows, inner_rows = inner_split(np.setdiff1d(np.arange(len(t)), held), INNER_SEED + k)
        net, mean, sd, fit, fi = train_fold(a.bank, x, t, weights, train_rows, inner_rows, device, a.steps, a.every, k,
                                            a.gauge, a.readout)
        p[held] = predict(net, x, held, device) * sd + mean
        fold_of[held] = k
        fi["train_r2"] = group_reads(t[train_rows], fit, owner)
        fi["held_r2"] = group_reads(t[held], p[held], owner)
        info.append(fi)
        print(f"fold {k}: kept step {fi['kept_step']}, held {fi['held_r2']}, train {fi['train_r2']}", flush=True)
    if a.preds:  # per-subject predictions: written on the cluster only
        np.savez(a.preds, predictions=p, targets=t, fold=fold_of, columns=cols)
    reads = group_reads(t, p, owner)
    names = [f"{g} {item[0]} {item[1]}" for g in READ for item in R.GROUPS[g]]
    report.update(subjects=int(len(t)), groups={g: [int(j) for j in groups[g]] for g in READ}, reads=reads,
                  columns={name: float(r) for name, r in zip(names, column_r2(t, p))}, components=comps,
                  intervals=intervals(t, p, owner, {g: comps[g] for _, g in OWN}), folds=info,
                  stretch_197=STRETCH_197, ceiling_191=CEILING_191, steps=a.steps, every=a.every)
    report["checks"] = {"vent": reads["VENT"]}
    if reads["VENT"] < VENT_CHECK:
        stop(f"the network does not train: VENT's own part reads {reads['VENT']:.3f} (needs {VENT_CHECK})")
    report["r199"] = summarize(reads, comps)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"R199: {report['r199']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = [f"== Stage 199, ADNI: stage 131's 2 mm encoder (T1, 20-unit code) trained with FreeSurfer's own parts as "
             f"labels; five folds over {rep.get('subjects', '?')} subjects; readout {rep.get('readout', 'pooled')}"
             f"{'' if rep.get('readout') == 'dense' else ', TailCode gauge ' + rep.get('gauge', 'batch')}; "
             f"a diagnostic, never the method"]
    if "reads" in rep:
        iv = rep["intervals"]
        for g in READ:
            ref = ""
            if g in rep["ceiling_191"]:
                ref = (f"; T1 components {rep['components'][g]:.2f}, stretch maps {rep['stretch_197'][g]:.2f}, two "
                       f"segmenters {rep['ceiling_191'][g]:.2f}")
            lines.append(f"-- {g}: trained {rep['reads'][g]:+.3f} [{iv[g]['read'][0]:+.3f}, {iv[g]['read'][1]:+.3f}]"
                         + ref)
        for k, f in enumerate(rep["folds"]):
            lines.append(f"   fold {k}: kept step {f['kept_step']} of {rep['steps']}; training subjects "
                         + ", ".join(f"{g} {f['train_r2'][g]:+.2f}" for g in READ) + "; held "
                         + ", ".join(f"{g} {f['held_r2'][g]:+.2f}" for g in READ))
    if "stopped" in rep:
        lines.append(f"rule R199: stopped: {rep['stopped']}")
    else:
        lines.append(f"-- check: VENT's own part reads {rep['checks']['vent']:.3f} (needs {VENT_CHECK:.2f})")
        for k, p in rep["r199"]["pairs"].items():
            g = k.split("-")[1]
            gi = rep["intervals"][g]["gain"]
            lines.append(f"rule R199 {k}: trained {p['trained']:+.3f}, T1 components {p['components']:+.3f}, gain "
                         f"{p['gain']:+.3f} [{gi[0]:+.3f}, {gi[1]:+.3f}] -> {'reads more' if p['reads_more'] else 'no'}")
        lines.append(f"rule R199: {rep['r199']['verdict']}")
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--cached156", required=True)
    p.add_argument("--preds")
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--every", type=int, default=EVERY)
    p.add_argument("--gauge", choices=("batch", "running"), default="batch",
                   help="TailCode's gauge (amendment A1: running, the same normalization in training and at test)")
    p.add_argument("--readout", choices=("pooled", "dense"), default="pooled",
                   help="pooled: stage 131's TailCode; dense (amendment A2): DenseReadout3d, no position averaged")
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
