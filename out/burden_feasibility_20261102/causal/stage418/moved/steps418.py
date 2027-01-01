"""RULES_M6.md.   python steps418.py OUT A"""
import json
import sys
from pathlib import Path

import numpy as np

STEPS, SEEDS = (2000, 4000, 6000, 8000, 12000, 16000, 20000), (42, 1, 2)


def confusion(c1, c2, idx, T=.1):
    import price418 as M

    s = (M.nrm(c1) @ M.nrm(c2).T)[idx[:, :, None], idx[:, None, :]] / T
    out = []
    for ax in (1, 2):
        p = np.exp(s - s.max(ax, keepdims=True))
        out.append(1 - np.einsum("bii->bi", p / p.sum(ax, keepdims=True)).mean())
    return float(np.mean(out))


def one(c, u, v, some, held, size):
    """c: two codes of all 1,552; u, v: readings of the people `some` (training) then `held`."""
    import price418 as M
    import slopes418 as Z

    z = lambda rows: [M.standard(x[:1121], x[rows]) for x in c]
    def match(rows):
        q = z(rows)
        idx = M.batches(*q, True, n=size)
        return [M.loss(M.nrm(q[0]) @ M.nrm(q[1]).T, idx, .1), confusion(*q, idx)]
    rng, out = np.random.default_rng(418), {}
    out["training"], out["new"] = match(np.arange(1121)), match(held)
    out["272 of training"] = np.mean([match(np.sort(rng.choice(1121, 272, False))) for _ in range(5)], 0).tolist()
    for name, rows, on in (("training", some, slice(None, len(some))), ("new", held, slice(len(some), None))):
        q = z(rows)
        idx = M.batches(*q, True, n=size)
        g1, g2 = Z.beyond(u[on], q[0]), Z.beyond(v[on], q[1])
        s = np.array([Z.slopes(*q, g1[:, j], g2[:, j], idx) for j in range(253)])
        out[f"wanted, {name}"] = [float((s[:, 0] > s[:, 1]).mean()), *np.median(s, 0).tolist()]
    return out


def main(out, A):
    import read384 as Q
    import read420 as R
    import score418u as U
    import torch
    from joblib import Parallel, delayed

    A = Path(A)
    p = Q.people_of(A / "stage418u", "all")
    y = R.scaled(p)
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        u, v = (R.predicted(p, d[f"all_{i}"], d[f"all_{i}_columns"], y)[:, :253] for i in range(2))
    some, held = p.rows[~p.held], p.rows[p.held]
    assert some.max() < 1121 <= held.min() and len(held) == 272
    u, v = (np.r_[x[~p.held], x[p.held]] for x in (u, v))
    scans = [np.concatenate([np.load(A / f"bank_n4_96/{s}_{w}.npy", mmap_mode="r") for s in ("train", "val", "test")]) for w in ("t1", "flair")]
    codes = {}
    for s in SEEDS:
        run = f"adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}"
        for step in STEPS:
            state = torch.load(A / "runs" / run / f"model_{step:05d}.pt", map_location="cpu")
            assert state["step"] == step
            code = []
            for w, prefix in enumerate(("encoder.net.", "encoder_v1.net.")):
                net = U.network({k.removeprefix(prefix): t for k, t in state["model"].items() if k.startswith(prefix)})
                with torch.no_grad():
                    code.append(np.concatenate([net(torch.from_numpy(np.asarray(scans[w][i:i + 16], np.float32))[:, None]).numpy() for i in range(0, len(scans[w]), 16)]))
            if step == STEPS[-1]:
                old = Q.code_file(A / f"stage333/exports/{run}_step20000.npz")[0]
                if max(float((np.abs(a - b) / np.maximum(b.std(0), 1e-12)).max()) for a, b in zip(code, old)) > 1e-2:
                    raise SystemExit("A CHECK FAILS: other codes than the saved ones")
                codes[f"usual, batches of 64 | {s} | {step}"] = code, 64
                codes[f"batches of 64 look-alikes (404), read in 64 | {s} | {step}"] = list(Q.code_file(A / f"stage404/exports/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000.npz")[0]), 64
            codes[f"usual | {s} | {step}"] = code, 32
            print("codes", s, step, flush=True)
    del scans
    got = dict(zip(codes, Parallel(n_jobs=7)(delayed(one)(c, u, v, some, held, n) for c, n in codes.values())))
    lines = [f"{len(some)} training people with measures; per line the mean of three copies", "network, step | loss, confusion: training 1,121 | 272 of training | new 272 | pull above room, training (middle pull, room) | new (middle pull, room)"]
    for name in dict.fromkeys(k.split(" | ")[0] for k in got):
        for step in STEPS:
            q = [got[f"{name} | {s} | {step}"] for s in SEEDS if f"{name} | {s} | {step}" in got]
            if q:
                m = {k: np.mean([x[k] for x in q], 0) for k in q[0]}
                lines.append(f"{name}, {step}: " + " | ".join(f"{m[k][0]:.4f}, {m[k][1]:.4f}" for k in ("training", "272 of training", "new")) + " | " + " | ".join(f"{m[k][0]:.1%} ({m[k][1]:.3f}, {m[k][2]:.3f})" for k in ("wanted, training", "wanted, new")) + "; each copy, share on training: " + ", ".join(f"{x['wanted, training'][0]:.1%}" for x in q))
    Path(out).with_suffix(".json").write_text(json.dumps(got, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nSTEPS DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
