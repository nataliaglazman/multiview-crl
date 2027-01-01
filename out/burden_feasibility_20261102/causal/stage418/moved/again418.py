"""RULES_M7.md.   python again418.py OUT A"""
import json
import sys
from pathlib import Path

import numpy as np

SEEDS, DRAWS, MOVE = (42, 1, 2), 4, (1.5, 3.0)
HEAD = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}"
WAYS = ("reading of the scan as it lies", "reading of the moved scan")


def one(plain, code, reads, some, held, faint):
    """plain: codes of scans as they lie (they choose the look-alikes); code: the codes looked at; reads: {way: (u, v)}, people `some` then `held`."""
    import price418 as M
    import slopes418 as Z
    from steps418 import confusion

    z = lambda c, rows: [M.standard(x[:1121], x[rows]) for x in c]

    def match(rows):
        idx, q = M.batches(*z(plain, rows), True), z(code, rows)
        return [M.loss(M.nrm(q[0]) @ M.nrm(q[1]).T, idx, .1), confusion(*q, idx)]

    rng = np.random.default_rng(418)
    out = {"training": match(np.arange(1121)), "new": match(held), "272 of training": np.mean([match(np.sort(rng.choice(1121, 272, False))) for _ in range(5)], 0).tolist()}
    for name, rows, on in (("training", some, slice(None, len(some))), ("new", held, slice(len(some), None))):
        idx, q = M.batches(*z(plain, rows), True), z(code, rows)
        for way, (u, v) in reads.items():
            g1, g2 = Z.beyond(u[on], q[0]), Z.beyond(v[on], q[1])
            s = np.array([Z.slopes(*q, g1[:, j], g2[:, j], idx) for j in range(253)])
            up = s[:, 0] > s[:, 1]
            out[f"{way}, {name}"] = [float(up.mean()), *np.median(s, 0).tolist(), float(up[faint].mean()), *np.median(s[faint], 0).tolist()]
    return out


def main(out, A):
    import look418 as K
    import price418 as M
    import read384 as Q
    import read420 as R
    import real_k418 as W
    import score418u as U
    import torch
    import warm
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    K.N_FIT = 1121
    p = Q.people_of(A / "stage418u", "all")
    y = R.scaled(p)
    some, held = p.rows[~p.held], p.rows[p.held]
    assert len(some) == 710 and some.max() < 1121 <= held.min() and len(held) == 272
    order = lambda x: np.r_[x[~p.held], x[p.held]][:, :253]
    groups = next(f for f in (Path(q) / "groups419.json" for q in sys.path) if f.exists())
    import all371 as X
    faint = np.isin(X.NAMES, json.loads(groups.read_text())["groups"]["faint"])[:253]
    assert 60 < faint.sum() < 110
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        lying = [order(R.predicted(p, d[f"all_{i}"], d[f"all_{i}_columns"], y)) for i in range(2)]
    nets = {}
    for s in SEEDS:
        for name, tag, steps in (("usual", "", (2000, 8000, 20000)), ("L2", "aimlocal418_small256w0_", (20000,))):
            for step in steps:
                state = torch.load(A / "runs" / HEAD.format(tag, s) / f"model_{step:05d}.pt", map_location="cpu")
                assert state["step"] == step
                nets[f"{name} | {s} | {step}"] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
    code = {n: np.empty((1 + DRAWS, 2, 1552, 512), np.float32) for n in nets}
    reads = [{WAYS[0]: lying}] + [{WAYS[0]: lying, WAYS[1]: []} for _ in range(DRAWS)]
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        assert len(scans) == 1552
        for d in range(1 + DRAWS):
            now, rng = np.empty_like(scans) if d else scans, np.random.default_rng([418, 88, d, v])
            with torch.no_grad():
                for i in range(0, 1552, 32):
                    x = torch.from_numpy(scans[i:i + 32])[:, None]
                    if d:
                        x = warm.jitter(x, *MOVE, rng)
                        now[i:i + 32] = x[:, 0].numpy()
                    for n, pair in nets.items():
                        code[n][d, v, i:i + 32] = pair[v](x).numpy()
            if d:
                (_, flat), = K.flat([now])
                reads[d][WAYS[1]].append(order(R.predicted(p, *W.natural([K.equal(flat)[p.rows]], p.folds), y)))
                del flat, now
            print(view, "draw", d, flush=True)
        del scans
    for s in SEEDS:
        for n, f in ((f"usual | {s} | 20000", "stage333"), (f"L2 | {s} | 20000", "stage418p")):
            old = Q.code_file(A / f / "exports" / (HEAD.format("" if n[0] == "u" else "aimlocal418_small256w0_", s) + "_step20000.npz"))[0]
            if max(float((np.abs(a - b) / np.maximum(b.std(0), 1e-12)).max()) for a, b in zip(code[n][0], old)) > 1e-2:
                raise SystemExit("A CHECK FAILS: other codes than the saved ones")
    jobs = [(n, d) for n in nets for d in range(1 + DRAWS)]
    done = dict(zip(jobs, Parallel(n_jobs=7)(delayed(one)(code[n][0], code[n][d], reads[d], some, held, faint) for n, d in jobs)))
    before = json.loads((A / "stage418moved/steps.json").read_text())
    far = max(abs(done[n, 0][k][1] - before[n][k][1]) for n in nets if n[0] == "u" for k in ("training", "new", "272 of training"))
    print(f"confusion on scans as they lie against M6, farthest {far:.1e}", flush=True)
    if not far < 1e-3:
        raise SystemExit("A CHECK FAILS: another confusion than in M6")
    r2 = lambda x, t: float(np.mean(1 - ((t - x) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))
    t = y[p.held][:, :253]
    lines = [f"710 training people with measures, 272 new; {int(faint.sum())} faintest measures; mean of three copies" + "; moved: mean of four draws",
             "mean R2 of the 253 measures' readings, new people, T1 and FLAIR: " + "; ".join(f"{w}: " + ", ".join(f"{np.mean([r2(q[w][v][710:], t) for q in reads[1:]]):.3f}" for v in range(2)) for w in WAYS)]
    js = {}
    for name in dict.fromkeys(n.rsplit(" | ", 2)[0] + " | " + n.rsplit(" | ", 1)[1] for n in nets):
        a, step = name.split(" | ")
        for what, ds in (("as they lie", [0]), ("moved", range(1, 1 + DRAWS))):
            each = [{k: np.mean([done[f"{a} | {s} | {step}", d][k] for d in ds], 0) for k in done[f"{a} | {s} | {step}", ds[0]]} for s in SEEDS]
            m = {k: np.mean([q[k] for q in each], 0) for k in each[0]}
            js[f"{name} | {what}"] = {"mean": {k: x.tolist() for k, x in m.items()}, "each copy": [{k: x.tolist() for k, x in q.items()} for q in each]}
            lines.append(f"{a}, step {step}, scans {what}: loss, confusion: " + "; ".join(f"{k} {m[k][0]:.4f}, {m[k][1]:.4f}" for k in ("training", "272 of training", "new")))
            for k in m:
                if k.startswith("reading"):
                    x = m[k]
                    lines.append(f"    {k}: pull above room for {x[0]:.1%} of 253 ({x[1]:.3f}, {x[2]:.3f}), {x[3]:.1%} of the faintest third ({x[4]:.3f}, {x[5]:.3f}); copies, faintest third: " + ", ".join(f"{q[k][3]:.1%}" for q in each))
    out.with_suffix(".json").write_text(json.dumps(js, indent=1))
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nAGAIN DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
