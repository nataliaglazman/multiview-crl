"""bends/RULES_Y.md.   python share_bends.py OUT A JOBS      Group averages only; saved networks and codes only."""
import inspect
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS, SIX, TARGETS = (42, 1, 2), (42, 1, 2, 3, 4, 5), ("T1 to FLAIR", "FLAIR to T1", "DIFF")
ENDS = ("usual contrastive", "autoencoder", "untrained")


def halves(x, both, make):
    """thrown3_bends.halves with each half's people setting the scale of the two sides: (20, people, columns) of targets and of predictions."""
    y, p = (np.empty((20, len(x), make(both, slice(None)).shape[1])) for _ in range(2))
    for k in range(20):
        w = np.random.default_rng([418, k]).permutation(len(x))
        for i, j in ((w[:len(x) // 2], w[len(x) // 2:]), (w[len(x) // 2:], w[:len(x) // 2])):
            z = make(both, i)
            p[k][j], y[k][j] = B.line(x[i], z[i], x[j]), z[j]
    return y, p


def toward(v):
    return lambda both, i: both[v] / both[v][i].std(0)


def apart(both, i):
    return both[0] / both[0][i].std(0) - both[1] / both[1][i].std(0)


def one(t1, flair, both, w, group, moved=None):
    """{target: (R2 of each direction, the group's mean R2 in every draw of people)}"""
    from threadpoolctl import threadpool_limits
    x, out = [np.asarray(q, np.float64) for q in (t1, flair)], {}
    with threadpool_limits(limits=1):
        todo = [(TARGETS[0], x[0], both, toward(1)), (TARGETS[1], x[1], both, toward(0)), (TARGETS[2], np.concatenate(x, 1), both, apart)]
        if moved is not None:
            todo += [(f"moved, {TARGETS[v]}", x[v], [np.concatenate(list(m), 1) for m in moved], toward(1 - v)) for v in range(2)]
        for name, z, b, make in todo:
            y, p = halves(z, b, make)
            r = np.mean([B.r2(a, q) for a, q in zip(y, p)], 0)
            if name.startswith("moved"):
                out[name] = r.reshape(len(moved[0]), -1).mean(0), None
            else:
                out[name] = r, np.mean([B.r2(a[:, group], q[:, group], w).mean(1) for a, q in zip(y, p)], 0)
    return out


def measures(O, name, how):
    import local418 as D
    D.SETS[name] = [name]
    D.read_one(O, name, how)


def main(out, A, jobs):
    from types import SimpleNamespace

    import adni_bends as P
    import all371 as X
    import back_things as N
    import first_bends as F
    import layers409 as L
    import levels_real418 as J
    import local418 as D
    import look418 as K
    import read384 as Q
    import score418u as U
    import torch
    import warm
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    O, everyone = A / "stage418five", np.load(A / "stage384/ids.npy").astype(str)
    ids = tuple(everyone[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    p = Q.people_of(O, "all")
    file = lambda name, s: A / P.KIND[name][0] / "exports" / (P.HEAD.format(P.KIND[name][1], P.KIND[name][2], s) + f"_step{P.KIND[name][3]:05d}.npz")

    # the 2 mm networks: codes from the files, the 8 mm layer through the networks (parts R and X)
    labels = np.load(A / "stage212/parcels212.npz")["GEO256"]
    count, m, on, cell = labels.max() + 1, 24, labels >= 0, np.arange(96) // 4
    at = (cell[:, None, None] * m + cell[None, :, None]) * m + cell[None, None, :]
    share = np.bincount(labels[on].astype(np.int64) * m**3 + at[on], minlength=count * m**3).reshape(count, -1).astype(np.float64)
    share = torch.as_tensor(share / np.maximum(share.sum(1, keepdims=True), 1), dtype=torch.float32)
    nets, code, inside = {}, {}, {}
    for name in ("usual contrastive", "autoencoder", "contrastive + task", "autoencoder + task"):
        for s in SEEDS:
            state = torch.load(A / "runs" / file(name, s).stem.rsplit("_step", 1)[0] / f"model_{P.KIND[name][3]:05d}.pt", map_location="cpu")
            nets[name, s] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
            code[name, s] = Q.code_file(file(name, s), ids)[0]
    for s in SEEDS:
        model = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(model, s, 2, 96, 512)
        warm.cut_residual_channel(model)
        nets["untrained", s] = [U.network(q.net.state_dict()) for q in (model.encoder, model.encoder_v1)]
    got, eight = {n: [[], []] for n in nets}, {n: [[], []] for n in nets}
    scans = []
    for v, view in enumerate(("t1", "flair")):
        x = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        scans.append(x)
        with torch.no_grad():
            for i in range(0, 1552, 16):
                q = torch.from_numpy(x[i:i + 16])[:, None]
                for n, pair in nets.items():
                    if n[0] != "untrained" and i + 16 <= 1121:
                        continue
                    h = pair[v][:4](q)
                    got[n][v].append(pair[v][4:](h).numpy()), eight[n][v].append((h.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy())
        print(view, "through the networks", flush=True)
    for n in nets:
        c = np.stack([np.concatenate(q) for q in got.pop(n)])
        inside[n] = np.stack([np.concatenate(q)[-431:] for q in eight[n]])
        if n[0] == "untrained":
            code[n] = c
        elif (np.abs(c[:, -431:] - code[n][:, 1121:]) / np.maximum(code[n][:, 1121:].std(1, keepdims=True), 1e-12)).max() > 1e-2:
            raise SystemExit(f"A CHECK FAILS: {n} gives other codes than the saved ones")
    del eight, nets
    for s in SEEDS:   # part R's check of the rebuilt starts
        a, b = (x[1121:1396].astype(np.float64) for x in code["untrained", s])
        here = float(np.nanmean(np.abs(((a - a.mean(0)) * (b - b.mean(0))).mean(0) / (a.std(0) * b.std(0)))))
        log = json.loads((A / "runs" / P.HEAD.format("", "aeenc", s) / "report.json").read_text())["history"][0]
        if log["step"] != 0 or abs(here - log["heldout"]["cross_view_code_r"]) > 1e-3:
            raise SystemExit(f"A CHECK FAILS: the rebuilt start of seed {s}")
        J.save(O, f"Yu{s}", list(code["untrained", s]), p)
        code["small matches (415)", s] = Q.code_file(A / N.SMALL.format(s), ids)[0]
        code["small matches, own scan (420)", s] = Q.code_file(A / N.OWN.format(s), ids)[0]

    # the fine-detail numbers again; their products are the saved ones
    K.N_FIT = 1121
    fine = L.turned([D.numbers(D.seven(q, y, scans[0].shape[1:], own=False)) for q, y in K.flat(scans)])
    J.save(O, "Yt512N", fine, p)
    with np.load(O / "local/gram_Yt512N.npz") as a, np.load(O / "local/gram_t512N.npz") as b:
        far = max(float(np.abs(a[f"all_{v}"] - b[f"all_{v}"]).max() / np.abs(b[f"all_{v}"]).max()) for v in range(2))
    if far > 1e-3:
        raise SystemExit(f"A CHECK FAILS: other fine-detail numbers, {far}")
    code["512 fine-detail numbers", 0] = np.stack(fine)
    del scans
    print("fine detail again, largest gap", far, flush=True)

    text, last = inspect.getsource(F.sides), "return r, ten, bend, out, np.stack(loud)"
    if text.count(last) != 1:
        raise SystemExit("A CHECK FAILS: part F's program changed")
    space = dict(vars(F))
    exec(text.replace(last, last + ", [x[n:].reshape(C.DRAWS, 431, -1) for x in (p_, q_)]"), space)
    r, _, _, side, loud, moved = space["sides"](A)
    code["512 loudest patterns", 0] = loud
    both = [((x - x[:1121].mean(0)) / x[:1121].std(0))[1121:] for x in side]
    table = np.genfromtxt(out / "fineness.csv", delimiter=",", names=True)
    if np.abs(table["agreement"] - r).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other directions than in part Q")
    group = (r >= .4) & (r < .6)

    # 1 mm, stage 406's files
    if not np.array_equal(np.load(A / "stage406/ids.npy").astype(str), everyone):
        raise SystemExit("A CHECK FAILS: people of the 1 mm files")
    big = {}
    for k, n in zip("cau", ENDS):
        for s in SIX:
            with np.load(A / f"stage406/{k}{s}.npz") as d:
                c, h = d["code"], d["p8"]
            if c.shape != (2, 1552, 512) or h.shape != (2, 1552, 16384 // 2) and h.shape != (2, 1552, 16384):
                raise SystemExit(f"A CHECK FAILS: sizes {c.shape} {h.shape}")
            J.save(O, f"Z{k}{s}", list(c), p), J.save(O, f"Z{k}{s}m", list(h), p, long=True)
            big["code", n, s], big["inside", n, s] = c[:, 1121:], h[:, 1121:]
    print("1 mm files read", flush=True)

    todo = {("2 mm", "code", *n): x[:, 1121:] for n, x in code.items()} | {("2 mm", "inside", *n): x for n, x in inside.items()} | {("1 mm", *n): x for n, x in big.items()}
    if any(x.shape[:2] != (2, 431) or not np.isfinite(x).all() for x in todo.values()):
        raise SystemExit("A CHECK FAILS: people, or not finite")
    turn = np.random.default_rng(0).permutation(431)
    todo |= {("shuffled", *k[1:]): todo[k][:, turn] for k in (("2 mm", "inside", ENDS[0], 42), ("1 mm", "code", ENDS[0], 42))}
    w = np.random.default_rng(4183).multinomial(431, np.full(431, 1 / 431), 2000).astype(np.float64)
    res = dict(zip(todo, Parallel(n_jobs=jobs)(delayed(one)(*x, both, w, group, moved if k[0] == "2 mm" else None) for k, x in todo.items())))
    if max(x[t][0].mean() for k, x in res.items() if k[0] == "shuffled" for t in TARGETS) > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    show = lambda x: " | ".join(f"{e:.3f}" for e in x)

    def value(k, target, draws=False):
        """The five groups' averages (or the middle group's in every draw)."""
        names = TARGETS[:2] if target == "OTHER" else [f"moved, {t}" for t in TARGETS[:2]] if target == "MOVED" else [target]
        return np.mean([res[k][t][1] if draws else box(res[k][t][0]) for t in names], 0)

    old = [k for k in (out / "cross.txt").read_text().splitlines() if ", mean of both ways: " in k]
    gap = max(np.abs(np.mean([value(("2 mm", *k.split(", ")[:2], s), "OTHER") for s in SEEDS], 0) - [float(e) for e in k.split(": ")[1].split("; ")[0].split(" | ")]).max() for k in old)
    if len(old) != 6 or gap > .005:
        raise SystemExit(f"A CHECK FAILS: part X's rows come out {gap} away ({len(old)} rows)")
    lines = [f"checks pass; part X's rows come out again within {gap:.4f}; fine-detail numbers within {far:.1e}", "mean R2 by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2; .4 to .6 in each copy"]
    for size in ("1 mm", "2 mm"):
        for target in ("OTHER", *TARGETS, *(("MOVED",) if size == "2 mm" else ())):
            lines.append(f"-- {size}, {target}")
            for where, n in dict.fromkeys(k[1:3] for k in res if k[0] == size):
                h = [value(k, target) for k in res if k[:3] == (size, where, n)]
                lines.append(f"{n}, {where}: {show(np.mean(h, 0))}; " + ", ".join(f"{x[2]:.3f}" for x in h))
    ends = lambda x: "[{:+.3f}, {:+.3f}]".format(*np.percentile(x, (2.5, 97.5)))

    def gaps(size, a, b, target):
        seeds = SIX if size == "1 mm" else SEEDS
        d = np.array([value((size, *a, s), target)[2] - value((size, *b, s), target)[2] for s in seeds])
        e = np.mean([value((size, *a, s), target, True) - value((size, *b, s), target, True) for s in seeds], 0)
        return d, f"{', '.join(f'{x:+.3f}' for x in d)}; mean {d.mean():+.3f} {ends(e)}"

    C_, A_, I_ = ("code", ENDS[0]), ("code", ENDS[1]), ("inside", ENDS[0])
    d, text = gaps("1 mm", C_, A_, "OTHER")
    lines += ["", f"y1 {'HOLDS' if d.min() >= .025 else 'FAILS'}: 1 mm, OTHER, contrastive code minus autoencoder code: {text}"]
    two = {z: gaps(z, C_, A_, "DIFF") for z in ("1 mm", "2 mm")}
    lines += [f"y2 {'HOLDS' if max(x[0].max() for x in two.values()) <= -.03 else 'FAILS'}: DIFF, contrastive code minus autoencoder code: " + "; ".join(f"{z}: {x[1]}" for z, x in two.items())]
    three = {(z, t): gaps(z, I_, C_, t) for z in ("1 mm", "2 mm") for t in ("DIFF", "OTHER")}
    lines += [f"y3 {'HOLDS' if min(three[z, 'DIFF'][0].min() for z in two) >= .05 and max(three[z, 'OTHER'][0].max() for z in two) <= .025 else 'FAILS'}: contrastive inside minus its code: " + "; ".join(f"{z} {t}: {x[1]}" for (z, t), x in three.items())]
    lines += ["described: " + word + ", " + z + ", " + t + ": " + gaps(z, a, b, t)[1] for word, a, b in (("contrastive minus untrained, inside", I_, ("inside", ENDS[2])), ("contrastive minus autoencoder, inside", I_, ("inside", ENDS[1])), ("contrastive code minus untrained inside", C_, ("inside", ENDS[2]))) for z in ("1 mm", "2 mm") for t in ("OTHER", "DIFF")]
    d = gaps("2 mm", C_, A_, "OTHER")
    lines += ["described: contrastive minus autoencoder, code, 2 mm, OTHER: " + d[1], "described: the same with the MOVED target: " + ", ".join(f"{value(('2 mm', *C_, s), 'MOVED')[2] - value(('2 mm', *A_, s), 'MOVED')[2]:+.3f}" for s in SEEDS)]
    lines.append("Known limits: a side's own noise is part of DIFF; the 300 directions come from the 2 mm scans' loud patterns; the 8 mm layer was picked on 272 of these 431 people.")
    (out / "share.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # the lookup: 253 measures, one scan alone
    rows = {(z, where, n): [f"{k}{s}{'m' if where == 'inside' else ''}" if z == "2 mm" and not (k == "u" and where == "code") else f"{'Y' if z == '2 mm' else 'Z'}{k}{s}{'m' if where == 'inside' else ''}" for s in (SEEDS if z == "2 mm" else SIX)]
            for z in ("2 mm", "1 mm") for where in ("code", "inside") for k, n in zip("ceu" if z == "2 mm" else "cau", ENDS)}
    return O, rows, X.weights(X.COUNTS), jobs, out


def lookup(O, rows, main_, jobs, out):
    from joblib import Parallel, delayed
    Parallel(n_jobs=jobs)(delayed(measures)(O, n, h) for names in rows.values() for n in names for h in ("T1", "FLAIR"))
    r = lambda n, h: float(((1 - np.load(O / f"reads/{n}_{h}.npy"))[0][:253] * main_).sum())
    lines = ["LOOKUP, no rule: R2 of the 253 FreeSurfer measures, 272 new people, usual reader, one scan alone (each copy)"]
    lines += [f"{z}, {n}, {where}, {h} alone: {np.mean([r(k, h) for k in names]):.3f} ({', '.join(f'{r(k, h):.3f}' for k in names)})" for (z, where, n), names in rows.items() for h in ("T1", "FLAIR")]
    (out / "share_measures.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS Y DONE", flush=True)


if __name__ == "__main__":
    import share_bends
    share_bends.lookup(*share_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3])))
