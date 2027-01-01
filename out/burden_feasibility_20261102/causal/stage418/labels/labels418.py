"""Stage 418, yardstick 3 (rules: RULES_Y.md): the usual two encoders trained with the 253 measures as labels.
  python labels418.py train O --adni A [--steps 10000 --every 1250]     graphics card; goes on from its last save
  python labels418.py sets|reads|bias|result O --adni A [--jobs J]      processor; reads the codes"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

SPLITS, SEED, KEPT, BATCH, UNITS = ("train", "val", "test"), 42, int(os.environ.get("S418_KEPT", 140)), 32, 512
SHOW = ("lab", "c42", "t512N")


def people(A):
    """(rows of the bank, measures) of the measured training people: fitted on, kept out; and all measured."""
    with np.load(A / "stage384/local/people.npz") as d:
        rows, y, held, n = d["rows"], d["y"].astype(np.float64), d["held"].astype(bool), int(d["n_train"])
    at = np.flatnonzero(~held)
    if rows[at].max() >= n or rows[held].min() < n:
        raise SystemExit("the measured people are not where they should be")
    out = np.sort(np.random.default_rng(418).permutation(at)[:KEPT])
    return rows, y, held, np.setdiff1d(at, out), out


def train(a):

    import torch
    import warm
    from torch import nn

    O, A, dev = a.o, a.adni, warm.pick_device()
    bank, args = str(A / "bank_n4_96"), warm.run_args()
    rows, y, held, fit, out = people(A)
    with np.errstate(invalid="ignore"):
        mean, sd = np.nanmean(y[fit], 0), np.nanstd(y[fit], 0)
    z = torch.as_tensor((y - mean) / sd, dtype=torch.float32)
    there = torch.isfinite(z)
    z = torch.where(there, z, torch.zeros(()))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, edge = warm.T.build_encoder(args), int(np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[-1])
    pool = warm.ae_arm(model, SEED, 2, edge, UNITS)
    warm.cut_residual_channel(model)
    head = nn.Sequential(nn.BatchNorm1d(2 * UNITS, affine=False), nn.Linear(2 * UNITS, y.shape[1]))
    nn.init.zeros_(head[1].weight), nn.init.zeros_(head[1].bias)
    encoders = nn.ModuleList([model.encoder, model.encoder_v1])
    model, pool, head = model.to(dev), pool.to(dev), head.to(dev)
    weights = [*encoders.parameters(), *head.parameters()]
    optimizer, scans = torch.optim.AdamW(weights, lr=args.lr), {s: warm.Bank(bank, s, "t1", None, False, real=True) for s in SPLITS}
    rng = np.random.default_rng([418, SEED])
    held_scans = {v: torch.from_numpy(np.stack([np.asarray(x[r]) for r in rows[fit]])).to(dev) for v, x in enumerate((scans["train"].t1, scans["train"].flair))}
    order, history, step, t0 = [], [], 0, time.time()

    def codes(split_rows, split):
        """(2, people, units), unmoved scans."""
        encoders.eval()
        got = []
        with torch.no_grad():
            for i in range(0, len(split_rows), 32):
                x = scans[split].images(np.asarray(split_rows[i:i + 32]), dev).float()
                got.append(pool(model._encode(x, 2, None))[:, :UNITS].reshape(2, -1, UNITS).cpu())
        encoders.train()
        return torch.cat(got, 1)

    def says(code):
        head.eval()
        with torch.no_grad():
            p = head(torch.cat([code[0], code[1]], 1).to(dev)).cpu()
        head.train()
        return p

    def error(p, at):
        w = there[at].float()
        return float(((p - z[at]) ** 2 * w).sum() / w.sum())

    def look():
        row = {"step": step, "kept out": error(says(codes(rows[out], "train")), out), "fitted on": error(says(codes(rows[fit], "train")), fit)}
        history.append(row)
        torch.save({"step": step, "model": encoders.state_dict(), "head": head.state_dict()}, O / f"model_{step:05d}.pt")
        print(json.dumps(row), f"{(time.time() - t0) / max(step, 1):.2f} s/step", flush=True)

    save = O / "resume.pt"
    if save.exists():
        d = torch.load(save, map_location="cpu", weights_only=False)
        encoders.load_state_dict(d["model"]), head.load_state_dict(d["head"]), optimizer.load_state_dict(d["optimizer"])
        order, history, step, rng.bit_generator.state = d["order"], d["history"], d["step"], d["rng"]
        print("goes on from step", step, flush=True)
    else:
        print(json.dumps({"fitted on": len(fit), "kept out": len(out), "measures": y.shape[1], "missing": int((~there[fit]).sum()), "learning rate": args.lr, "clip": args.grad_clip}), flush=True)
        look()
    while step < a.steps:
        if len(order) < BATCH:
            order = rng.permutation(len(fit)).tolist()
        pick, order = order[:BATCH], order[BATCH:]
        index = torch.as_tensor(pick, device=dev)
        x = torch.cat([held_scans[0][index], held_scans[1][index]]).float()[:, None]
        x = warm.jitter(x, 1.5, 3.0, rng)
        code = pool(model._encode(x, 2, None))[:, :UNITS]
        p, at = head(torch.cat(code.chunk(2), 1)), fit[pick]
        w = there[at].float().to(dev)
        loss = ((p - z[at].to(dev)) ** 2 * w).sum() / w.sum()
        if not torch.isfinite(loss):
            raise SystemExit("the loss is not finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, args.grad_clip)
        optimizer.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step} loss {float(loss):.3f}", flush=True)
        if step % a.every == 0:
            look()
            new = save.with_suffix(".new")
            torch.save({"step": step, "model": encoders.state_dict(), "head": head.state_dict(), "optimizer": optimizer.state_dict(), "order": order, "history": history, "rng": rng.bit_generator.state}, new)
            os.replace(new, save)
    best = min(history, key=lambda r: r["kept out"])
    d = torch.load(O / f"model_{best['step']:05d}.pt", map_location="cpu")
    encoders.load_state_dict(d["model"]), head.load_state_dict(d["head"])
    everybody = {s: codes(np.arange(len(scans[s])), s) for s in SPLITS}
    ids = {s: np.load(f"{bank}/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS}
    all_ = torch.cat([everybody[s] for s in SPLITS], 1)
    np.savez(O / "codes.npz", **{f"code_{s}": v.numpy() for s, v in everybody.items()}, **{f"ids_{s}": v for s, v in ids.items()})
    np.savez(O / "says.npz", says=says(all_[:, rows]).numpy() * sd + mean, fit=fit, out=out)   # one row a person: stays on the cluster
    (O / "history.json").write_text(json.dumps({"history": history, "the step that counts": best["step"]}, indent=1))
    print("LABELS DONE, step", best["step"], flush=True)


def sets(a):
    import levels_real418 as J
    import read384 as Q

    O = a.o
    (O / "local").mkdir(exist_ok=True), (O / "reads").mkdir(exist_ok=True), (O / "bias").mkdir(exist_ok=True)
    for f in ("people.npz", "own.npz", "wmh.npy", "gram_c42.npz", "gram_t512N.npz", "gram_t128N.npz"):
        if not (O / "local" / f).exists():
            (O / "local" / f).symlink_to((a.adni / "stage418l/local" / f).resolve())
    code, who = Q.code_file(O / "codes.npz")
    if not np.array_equal(np.concatenate(who), np.load(a.adni / "stage384/ids.npy").astype(str)):
        raise SystemExit("a code of other people")
    J.save(O, "lab", list(code), Q.people_of(O, "all"))
    print("SETS", flush=True)


def fresh_one(O, name, how):
    """The shared reader fitted only on the people whom the network with labels has not seen, five folds of them, scored on the new: 1 - R2, (1,001, 253 + 253 + 10)."""
    import bias304 as F
    import read384 as Q
    import score260

    path = O / f"reads/fresh_{name}_{how}.npy"
    if path.exists():
        return
    p, grid = Q.people_of(O, "all"), score260.GRIDS["wide"]
    with np.load(O / "says.npz") as d, np.load(O / "local/own.npz") as e:
        use, y = np.sort(np.concatenate([d["out"], np.flatnonzero(p.held)])), np.hstack([p.y, e["own"], e["size"]])
    m = (y - y[use].mean(0)) / y[use].std(0)
    k, wide = Q.joined(O, [name], how, "all")
    k, wide, pred = k[0], wide[0], np.zeros(m.shape)   # the numbers' spreads from the first fold: the same for every set
    for part in np.array_split(np.random.default_rng(418).permutation(use), 5):
        fit = np.setdiff1d(use, part)
        centre = k - k[fit].mean(0)[None] - k[:, fit].mean(1)[:, None] + k[np.ix_(fit, fit)].mean()
        mean = m[fit].mean(0)
        pred[part] = mean + score260.kprime_columns(Q.kernel_of(centre, wide, fit, part, grid), m[fit] - mean, grid["ridge"])[0]
    np.save(path, F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held]))


def read_one(O, name, how, what):
    import local418 as D

    D.SETS |= {"lab": ["lab"], "lab+t128N": ["lab", "t128N"]}
    {"fresh": fresh_one, "read": D.read_one, "lesion": D.lesion_one}[what](O, name, how)


def bias_one(O, name):
    import local418 as D

    D.SETS |= {"lab": ["lab"], "lab+t128N": ["lab", "t128N"]}
    D.bias_one(O, name)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, n, h, w) for w, names in (("read", ("lab", "lab+t128N", "c42", "t512N")), ("lesion", ("lab", "lab+t128N", "c42", "t512N")), ("fresh", SHOW)) for n in names for h in ("T1", "FLAIR", "side"))
    print("READS", flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in ("lab", "lab+t128N", "c42", "t512N"))
    print("BIAS", flush=True)


def result(a):
    import all371 as X
    import bias304 as F
    import local418 as D
    import read384 as Q
    import read406 as V
    import real_k418 as R

    O, main, kinds = a.o, X.weights(X.COUNTS), R.tissue()
    p, faint = Q.people_of(O, "all"), np.isin(X.NAMES, json.loads((Path(__file__).resolve().parent / "groups419.json").read_text())["groups"]["faint"])
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, faint / faint.sum(), ten], "lesion load, T1": np.r_[lesion, zero, ten], **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}}
    with np.load(O / "says.npz") as d:
        m = (p.y - p.y.mean(0)) / p.y.std(0)
        said = 1 - F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], ((d["says"] - p.y.mean(0)) / p.y.std(0))[p.held])
    out = {"history": json.loads((O / "history.json").read_text()), "its own predictions": {c: V.ends(said @ w[:253]) for c, w in columns.items() if w[253:].sum() == 0}, "sets": {}, "against": {}}
    get = {(w, n, h): 1 - np.load(O / f"reads/{w}{n}_{h}.npy") for w, names in (("", ("lab", "lab+t128N", "c42", "t512N")), ("fresh_", SHOW)) for n in names for h in D.HOWS}
    left = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in ("lab", "lab+t128N", "c42", "t512N")}
    for (w, n, h), r in get.items():
        out["sets"].setdefault(f"{w}{n}", {}).update({f"{c}, {h}": float(r[0] @ v) for c, v in columns.items()})
    for n in left:
        out["sets"][n] |= {k: float(left[n][k][0] @ main) for k in ("usual", "bias")} | {f"lesion volume, FLAIR, {h}": float(1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[0, 0]) for h in D.HOWS}
    for w, n, y in (("", "lab", "c42"), ("", "lab", "t512N"), ("fresh_", "lab", "c42"), ("fresh_", "lab", "t512N"), ("fresh_", "t512N", "c42"), ("", "lab+t128N", "lab")):
        out["against"][f"{w}{n} against {y}"] = {c: V.ends((get[w, n, "side"] - get[w, y, "side"]) @ v) for c, v in columns.items()} | ({} if w else {"less bias by": V.ends((left[y]["usual"] - left[n]["usual"]) @ main)})
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = ["trained with labels; error by step (kept out / fitted on): " + "; ".join(f"{r['step']}: {r['kept out']:.3f}/{r['fitted on']:.3f}" for r in out["history"]["history"]), f"the step that counts: {out['history']['the step that counts']}",
             "its own predictions, both scans, new people: " + "; ".join(f"{c} {f3(v)}" for c, v in out["its own predictions"].items()), "", "lab: the codes trained with labels; fresh: reader fitted only on people this network has not seen. R2 from T1, FLAIR, both"]
    lines += [f"{n} | " + (f"bias {v['usual']:.3f}, gentler {v['bias']:.3f} | " if "usual" in v else "") + " | ".join(f"{c} " + ", ".join(f"{v[f'{c}, {h}']:.3f}" for h in D.HOWS) for c in columns) for n, v in out["sets"].items()]
    lines += [f"{k}: " + "; ".join(f"{c} {f3(x)}" for c, x in v.items()) for k, v in out["against"].items()]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("train", "sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--steps", type=int, default=10000)
    q.add_argument("--every", type=int, default=1250)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    import labels418   # so that workers load these functions by name

    if a.what != "train":
        import look418

        look418.free()
    getattr(labels418, a.what)(a)
