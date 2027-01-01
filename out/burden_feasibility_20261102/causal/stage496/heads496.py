"""Stage 496 (RULES.md), part 1: heads of 512 numbers on a large public model's saved features of the 1 mm scans, trained to match T1 and FLAIR, with and without the new recipe. Processors only; no label is used.
  python heads496.py make O --adni A [--jobs J]
O/local holds a row a person and stays on the cluster; heads.json holds numbers of groups only."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS, UNITS, TAU, TASK = (42, 1, 2), 512, .1, 4.0   # TAU: the study's temperature; TASK: the weight of the numbers to say, as in stages 418, 476 and 481
GRID = [(batch, lr, decay) for batch in (32, 256) for lr in (3e-4, 1e-3, 3e-3, 1e-2) for decay in (0.0, 1.0, 10.0)]   # tried once with copy 42 of the plain head; the lowest held-back loss is used for every head
STEPS, EVERY, PATIENCE, HELD, CLIP = 10000, 50, 1000, .1, 2.0   # stage 256's, looked at twice as often


def standard(z):
    return (z - z.mean(0)) / (z.std(0) + 1e-6)


def match(a, b):
    """The study's contrastive loss: every number at equal spread over the batch, cosine over the temperature, both directions added; and the share of right picks."""
    import torch
    from torch.nn import functional as F

    a, b = (F.normalize(standard(x), dim=1, eps=1e-8) for x in (a, b))
    s, who = a @ b.T / TAU, torch.arange(len(a))
    right = ((s.detach().argmax(1) == who).float().mean() + (s.detach().argmax(0) == who).float().mean()) / 2
    return F.cross_entropy(s, who) + F.cross_entropy(s.T, who), float(right)


def train(z, fit, held, seed, batch, lr, decay=0.0, asked=None, steps=STEPS, threads=2):
    """One head: a straight line from the features to 512 numbers for each scan type. asked: the numbers that both codes must also say, through one shared layer (the new recipe).
    decay: how fast the lines shrink while they are trained (times lr a step). Stops at the lowest loss of the held-back people. Returns the lines, the shared layer and a record."""
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    z = [torch.as_tensor(x, dtype=torch.float32) for x in z]
    asked = None if asked is None else [torch.as_tensor(x, dtype=torch.float32) for x in asked]
    parts = [torch.nn.Parameter(torch.randn(x.shape[1], UNITS) / x.shape[1] ** .5) for x in z]
    if asked is not None:
        parts += [torch.nn.Parameter(torch.zeros(UNITS, asked[0].shape[1])), torch.nn.Parameter(torch.zeros(asked[0].shape[1]))]
    opt, order = torch.optim.AdamW([{"params": parts[:2], "weight_decay": decay}, *([{"params": parts[2:], "weight_decay": 0.0}] if parts[2:] else [])], lr=lr), torch.Generator().manual_seed(seed + 10000)
    fit, held = torch.as_tensor(fit), torch.as_tensor(held)

    def loss_of(rows):
        code = [x[rows] @ w for x, w in zip(z, parts)]
        loss, right = match(*code)
        said = 0.0
        if asked is not None:
            said = sum(((standard(c) @ parts[2] + parts[3] - y[rows]) ** 2).mean() for c, y in zip(code, asked))
        return loss + TASK * said, float(loss), float(said), right

    best, kept, curve = None, None, []
    for step in range(1, steps + 1):
        loss, *_ = loss_of(fit[torch.randperm(len(fit), generator=order)[:batch]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parts, CLIP)
        opt.step()
        if step % EVERY == 0 or step == steps:
            with torch.no_grad():
                total, matched, said, right = loss_of(held)
            curve.append([step, round(float(loss), 4), round(float(total), 4)])
            if not np.isfinite(float(total)):
                raise SystemExit("the held-back loss is not finite")
            if best is None or float(total) < best["held-back loss"]:
                best, kept = {"held-back loss": float(total), "of it the match": matched, "said": said, "right picks": right, "step": step}, [w.detach().clone().numpy() for w in parts]
            if step - best["step"] >= PATIENCE:
                break
    return kept, best | {"seed": seed, "batch": batch, "lr": lr, "decay": decay, "stopped": step, "chance": 1 / len(held), "curve": curve[:: max(1, len(curve) // 20)]}


def codes_of(z, kept):
    return np.stack([x.astype(np.float32) @ w for x, w in zip(z, kept)])


def answers(code, n, kept):
    """What the shared layer says: the code at equal spread over the training people, as in training (stages 486 and 491)."""
    c = code.astype(np.float64)
    return [((x - x[:n].mean(0)) / (x[:n].std(0, ddof=1) + 1e-6)) @ kept[2] + kept[3] for x in c]


def features(A, n):
    """The model's features of everybody, (2, people, 256 boxes x 128): every channel of a box at equal spread over the training people (stage 256's way)."""
    with np.load(A / "stage384/features_S.npz") as d:
        x, ids = d["features"], d["ids"].astype(str)
    if not np.array_equal(ids, np.load(A / "stage384/ids.npy").astype(str)) or not np.isfinite(x).all():
        raise SystemExit("the features are of other people, in another order, or not finite")
    x = x.transpose(0, 2, 1, 3).reshape(2, len(ids), -1).astype(np.float32)
    mean, sd = x[:, :n].mean(1, dtype=np.float64, keepdims=True), x[:, :n].std(1, dtype=np.float64, keepdims=True)
    return ((x - mean) / (sd + 1e-6)).astype(np.float32)


def exact(A, p):
    """Question 5, all at 2 mm: the new network and the usual one (saved codes), and the formula with its exact weights: E as the network was asked to say it, N turned down until T1 and FLAIR agree as well as in the
    network's own code among the people who are scored. Returns codes and a note."""
    import layers409 as L
    import pull481 as U

    import score496 as S

    name, out = "adni_n4_96_codebatch_predict0{}_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", {}
    for v, mid, folder in (("n", "_aimalign481", {42: "stage481", 1: "stage487", 2: "stage487"}), ("c", "", dict.fromkeys(SEEDS, "stage333"))):
        for s in SEEDS:
            with np.load(A / folder[s] / "exports" / name.format(mid, s)) as d:
                out[v, s] = np.concatenate([d[f"code_{k}"] for k in ("train", "val", "test")], 1)
    with np.load(HERE / "say2mm.npz") as d:
        for s in SEEDS:
            out["s", s] = np.stack(L.turned(answers(out["n", s], L.N, [None, None, d[f"w{s}"], d[f"b{s}"]])))
    with np.load(A / "stage481/local/set_asked.npz") as d:
        out["E", 42] = np.stack([d["t1"], d["flair"]])
    with np.load(A / "stage476/local/set_F.npz") as d:
        told = U.unturned([d["t1"], d["flair"]])
    s, _ = U.strengths(told, L.N)
    aim = float(np.mean([S.agree(out["n", q], p)[0] for q in SEEDS]))
    level = {float(t): np.stack(L.turned(U.at(told, s, t))) for t in np.arange(0, 2.01, .05)}
    level = {t: (S.agree(x, p)[0], x) for t, x in level.items()}
    t = min(level, key=lambda q: abs(level[q][0] - aim))
    out["N", 42] = level[t][1]
    return out, {"agreement of the new network's code": aim, "t": t, "agreement": level[t][0], "agreement and numbers kept by t": {f"{q:.2f}": [float(a), x.shape[2]] for q, (a, x) in level.items()}}


def make(a):
    from joblib import Parallel, delayed

    import heads496 as me
    import layers409 as L
    import pairs476 as P
    import pull481 as U
    import read384 as Q

    O, A, n = a.o, a.adni, L.N
    (O / "local").mkdir(parents=True, exist_ok=True)
    if not (O / "local/people.npz").exists():
        (O / "local/people.npz").symlink_to((A / "stage384/local/people.npz").resolve())
    p = Q.people_of(O, "all")
    x = features(A, n)
    others = np.setdiff1d(np.arange(n, x.shape[1]), p.rows[p.held])   # neither trained on nor scored
    if p.rows[p.held].min() < n or p.rows[~p.held].max() >= n or len(others) < 20:
        raise SystemExit("people")
    both = [P.places(v, n) for v in x]
    unit = [float(np.sqrt(b["size"].mean())) for b in both]
    z = [b["z"] / u for b, u in zip(both, unit)]   # places on the training people's patterns: nothing is lost for a straight line fitted on them; mean square 1
    who = np.random.default_rng(496).permutation(n)
    held, fit = np.sort(who[:round(HELD * n)]), np.sort(who[round(HELD * n):])
    note = {"people": {"training": len(fit), "held back": len(held), "neither trained on nor scored": len(others), "scored": int(p.held.sum())}, "features a scan": x.shape[2], "patterns": [b["z"].shape[1] for b in both]}
    run = lambda todo: Parallel(n_jobs=a.jobs)(delayed(me.train)(*t, steps=a.steps) for t in todo)

    # the plain head: its settings by held-back loss, then three copies
    tried = run([(z, fit, held, 42, *g) for g in GRID])
    note["settings tried"] = [{k: r[k] for k in ("batch", "lr", "decay", "held-back loss", "right picks", "step")} for _, r in tried]
    first = min(range(len(GRID)), key=lambda i: tried[i][1]["held-back loss"])
    best = GRID[first]
    plain = [tried[first], *run([(z, fit, held, s, *best) for s in SEEDS[1:]])]
    codes = {("C", s): codes_of(z, k) for s, (k, _) in zip(SEEDS, plain)}

    # the numbers to say: stage 476's choice by the pairs, on the model's own features; turned down by stage 481's rule until they agree as well as the plain head's code
    got = P.choose(both, n)
    if got["edge"] == "high":
        raise SystemExit("the penalty is at its upper end")
    told, turn = P.ask(both, n, got)
    s, _ = U.strengths(told, n)
    wanted = float(np.mean([U.agree([c.astype(np.float64) for c in codes["C", q]], others)[0] for q in SEEDS]))
    t, rows = U.choose(told, s, others, wanted)
    if t is None:
        raise SystemExit("four trips are not enough")
    now = U.at(told, s, t)
    note["numbers to say"] = {"held back": got["alpha"], "shared in people left out": max(got["count"]), "before turning down": len(s), "t": t, "kept": now[0].shape[1], "plain head's agreement among the others": wanted,
                              "agreement among the others by t": {str(q): [float(v[0]), len(U.factors(s, q))] for q, v in rows.items()}}

    recipe = run([(z, fit, held, s, *best, now) for s in SEEDS])
    for s, (k, _) in zip(SEEDS, recipe):
        codes["R", s] = codes_of(z, k)
        codes["A", s] = np.stack(L.turned(answers(codes["R", s], n, k)))
    codes["F", 42] = np.stack(L.turned(now))
    note["heads"] = {"plain": [r for _, r in plain], "with the recipe": [r for _, r in recipe]}

    # what they are compared with
    codes["P", 42] = np.load(A / "stage384/local/S.npy")
    for s in SEEDS:
        with np.load(A / f"stage406/ce{s}.npz") as d:
            codes["u", s] = d["code"]
    for v, name in (("D", "D"), ("B", "A")):
        with np.load(A / f"stage493/local/set_{name}.npz") as d:
            codes[v, 42] = np.stack([d["t1"], d["flair"]])
    more, note["formula at 2 mm"] = me.exact(A, p)
    codes |= more
    for (v, s), c in codes.items():
        if c.shape[:2] != x.shape[:2] or not np.isfinite(c).all():
            raise SystemExit(f"{v} {s}: {c.shape}, or not finite")
        np.savez(O / f"local/code_{v}_{s}.npz", clean=c)
    note["numbers a scan"] = {f"{v} {s}": c.shape[2] for (v, s), c in codes.items()}
    # copy 42's lines from the features themselves, for the second program
    np.savez(O / "local/lines_42.npz", **{f"{name}_{v}": ((x[v, :n] - both[v]["middle"]).T @ (both[v]["turn"] @ k[v] / unit[v])).astype(np.float32) for name, k in (("C", plain[0][0]), ("R", recipe[0][0])) for v in range(2)}, say=recipe[0][0][2], start=recipe[0][0][3])
    (O / "heads.json").write_text(json.dumps(note, indent=1))
    print("HEADS DONE", {"batch, lr, decay": best, "t": t, "kept": now[0].shape[1]}, flush=True)


if __name__ == "__main__":
    import heads496 as me

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("make",))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=6)
    q.add_argument("--steps", type=int, default=STEPS)
    me.make(q.parse_args())
