"""Stage 471, second part (RULES_OUT.md).   python out471.py codes | reads | answer"""
import json
import sys
from types import SimpleNamespace

import numpy as np

import look471 as L

O, HERE, SEEDS, VIEWS, KINDS = L.O, L.HERE, L.SEEDS, L.VIEWS, ("big", "small", "auto", "one", "plain")
sys.path.insert(0, str(L.C / "stage418/styleout"))


def codes():
    import adni439
    import score439 as S
    import style420
    import torch
    import warm

    import styleout418 as Y

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    p, at = L.rows_of()
    use = np.load(L.L / "scan_rows.npy")
    train = np.flatnonzero(use < len(adni439.ids()[0][0]))
    chosen = np.sort(np.random.default_rng(0).choice(train, 500, replace=False))
    print(len(train), "training people here", flush=True)
    public = S.public()
    names, taken = [(k, s) for k in KINDS for s in SEEDS], {}
    (O / "out").mkdir(exist_ok=True)
    keep = {n: {} for n in names}
    for v, view in enumerate(VIEWS):
        bank = np.load(L.L / f"scan_{view}.npy", mmap_mode="r")
        nets = {n: L.network(*n, view).cuda() for n in names}
        got = {n: {"base": np.empty((len(train), 512), np.float32), "copies": np.empty((500, 3, 512), np.float32)} for n in names}
        files = [r["file"] for r in public if r["view"] == view]
        pub = {n: np.empty((len(files), 512), np.float32) for n in names}
        rng = np.random.default_rng([471, 31, v])
        with torch.no_grad():
            card = lambda rows: torch.from_numpy(np.asarray(bank[rows], np.float32)).cuda()[:, None]
            for i in range(0, len(train), 16):
                x = card(train[i:i + 16])
                for n, net in nets.items():
                    got[n]["base"][i:i + 16] = net(x).cpu().numpy()
            for m in range(3):
                for i in range(0, 500, 16):
                    rows = chosen[i:i + 16]
                    x = warm.jitter(style420.curve(card(rows), np.exp(rng.uniform(-L.POWER, L.POWER, len(rows)))), L.SHIFT, L.TURN, rng)
                    for n, net in nets.items():
                        got[n]["copies"][i:i + 16, m] = net(x).cpu().numpy()
            for i in range(0, len(files), 16):
                x = torch.from_numpy(np.stack([np.load(f)["x"].astype(np.float32) for f in files[i:i + 16]])).cuda()[:, None]
                for n, net in nets.items():
                    pub[n][i:i + 16] = net(x).cpu().numpy()
        for n in names:
            b = got[n]["base"].astype(np.float64)
            mean, sd = b.mean(0), b.std(0) + 1e-12
            d, e, lam = Y.style_directions((b - mean) / sd, (got[n]["copies"] - mean) / sd)
            clean = lambda x: (lambda z: z - (z @ d) @ e)((x - mean) / sd).astype(np.float32)
            with np.load(O / f"local/{n[0]}_{n[1]}.npz") as z:
                for c in ("clean", *L.CHANGES):
                    keep[n].setdefault(c, []).append(clean(z[c][v]))
            keep[n].setdefault(f"public_{view}", clean(pub[n]))
            taken.setdefault(f"{n[0]}_{n[1]}", []).append(d.shape[1])
        print(view, "done", flush=True)
    for (k, s), x in keep.items():
        np.savez(O / f"local/{k}x_{s}.npz", **{c: np.stack(y) if isinstance(y, list) else y for c, y in x.items()})
    (HERE / "results/taken_out.json").write_text(json.dumps(taken))
    print(taken)


def measures(name, p):
    """The 253 measures from T1's code, FLAIR's, both (1 - R2 by resample), and the map from T1's code to FLAIR's."""
    import read420 as A

    import bias304 as F

    code = np.load(O / f"local/{name}.npz")["clean"].astype(np.float64)
    w, m, out = F.weights(int(p.held.sum()), p.seed), A.scaled(p), {}
    k = [np.stack([(lambda z: z @ z.T)((c - c[f].mean(0)) / (c[f].std(0) + 1e-12)) for f, _ in p.folds]) for c in code]
    for how, g, n in (("T1", k[0], 512.0), ("FLAIR", k[1], 512.0), ("side", k[0] + k[1], 1024.0)):
        out[how] = F.unread(w, m[p.held], A.predicted(p, g, np.full(5, n), m)[p.held])
    fit, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    a, b = ((c - c[fit].mean(0)) / (c[fit].std(0) + 1e-12) for c in code)
    guess = A.ridge(a @ a.T, b, fit, new)
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    near = unit(guess) @ unit(b[new]).T
    out["found"] = np.array((near.argmax(1) == np.arange(len(new))).mean())
    out["map_r2"] = np.array(1 - ((b[new] - guess) ** 2).sum() / ((b[new] - b[new].mean(0)) ** 2).sum())
    np.savez(O / f"out/{name}.npz", **out)


def real_one(name):
    import score439 as S

    p, _, rows = S.scans()
    c = np.load(O / f"local/{name}.npz")
    y, held, out = p["y"].astype(float), p["held"], {}
    keys, i, j = S.both(rows)
    b = S.index(rows, "t1")
    bkeys = [k for k in b if k[0] == "B"]
    t, f = c["clean"]
    for s, x, new, names in (("B", t, c["public_t1"][[b[k] for k in bkeys]], bkeys), ("A", np.hstack([t, f]), np.hstack([c["public_t1"][i], c["public_flair"][j]]), keys)):
        q, r2, a = S.read(x, y, held, new)
        out |= {s: q, f"{s}_r2": r2, f"{s}_spread": a.std(0) / y[held].std(0), f"{s}_keys": np.array(["|".join(k) for k in names])}
    np.savez(O / f"real/{name}.npz", **out)


def reads():
    from joblib import Parallel, delayed

    import out471 as me

    p = L.people()
    all_ = [f"{k}{x}_{s}" for k in KINDS for x in ("", "x") for s in SEEDS]
    new = [n for n in all_ if "x_" in n]
    Parallel(n_jobs=5)([delayed(me.L_one)(n, p) for n in new] + [delayed(me.measures)(n, p) for n in [*all_, *(f"untrained_{s}" for s in SEEDS)]] + [delayed(me.real_one)(n) for n in new])
    print("READS DONE")


def L_one(name, p):
    import look471

    look471.one(*name.split("_"), p)


def answer():
    import read420 as A
    import score439 as S

    names, w = A.P.groups_of()
    w = w[:253, names.index(A.MAIN)]
    sty = lambda n: np.load(O / f"work2/parts/style_{n}.npz")
    f, V, F = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]", {}, {}
    for k in KINDS:
        for x in ("", "x"):
            n = [f"{k}{x}_{s}" for s in SEEDS]
            q = V[k + x] = {c: np.stack([sty(a)[f"{c}|read"].mean(0) for a in n]) for c in L.CHANGES}
            q |= {f"R2 {c}": np.stack([1 - sty(a)[f"{c}|measures"] @ w for a in n]) for c in ("clean", *L.CHANGES)}
            q |= {h: np.stack([1 - np.load(O / f"out/{a}.npz")[h] @ w for a in n]) for h in ("T1", "FLAIR", "side")}
            for t, s, pairs_of in (("movement", "B", S.movement), ("scanner", "A", S.scanners)):
                g = []
                for a in n:
                    z = np.load(O / f"real/{a}.npz")
                    who, pr = pairs_of(z[f"{s}_keys"], z[s] * z[f"{s}_spread"])
                    g.append(S.fake(pr, S.weights(len(who))))
                F[t, k + x] = np.stack(g)
    taken = json.loads((HERE / "results/taken_out.json").read_text())
    lines, out = [], {}
    lines.append("code | brightness | position | R2 | R2 T1 | R2 FLAIR | R2 moved scans | R2 changed brightness | F movement | F scanner | directions out (T1, FLAIR)")
    for k, q in V.items():
        out[k] = {c: x[:, 0].tolist() for c, x in q.items()} | {t: F[t, k][:, 0].tolist() for t in ("movement", "scanner")}
        lines.append(f"{k:7s} " + " ".join(f"{q[c][:, 0].mean():.3f}" for c in ("curve", "moved", "side", "T1", "FLAIR", "R2 moved", "R2 curve")) + " " + " ".join(f"{F[t, k][:, 0].mean():.3f}" for t in ("movement", "scanner")) + ("  " + "; ".join(str(taken[f"{k[:-1]}_{s}"]) for s in SEEDS) if k[-1] == "x" and k != "x" else ""))
    for k in KINDS:
        d = {c: A.over(V[k + "x"][c] - V[k][c]) for c in V[k]}
        lines.append(f"{k} cleaned minus as it is: " + "; ".join(f"{c} {f(v)}" for c, v in d.items()))
        for t in ("movement", "scanner"):
            e = F[t, k + "x"].mean(0) - F[t, k].mean(0)
            lines.append(f"   F {t}: {e[0]:+.4f} [{np.percentile(e[1:], 2.5):+.4f}, {np.percentile(e[1:], 97.5):+.4f}]")
        if k in ("big", "small"):
            b = A.over(V[k + "x"]["curve"] - V["one"]["curve"])
            pos = V[k + "x"]["moved"][:, 0].mean() <= V["one"]["moved"][:, 0].mean()
            lines.insert(0, f"RULES {k}: LOOK IS OUT: {'YES' if b[0] <= -.05 and b[2] < 0 and pos else 'NO'} (against usual {f(b)}); NOTHING LOST: {'YES' if d['side'][0] > -.010 and d['side'][1] > -.015 else 'NO'} ({f(d['side'])})")
    ok = all(abs(V[k]["curve"][:, 0].mean() - c) <= .03 and abs(V[k]["side"][:, 0].mean() - r) <= .005 for k, c, r in (("onex", -.001, .263), ("plainx", .009, .247)))
    lines.insert(0, "GATE " + ("PASSES" if ok else "FAILS"))
    lines.append("FLAIR code found from the T1 code among 272 people; R2 of the map")
    for k in (*V, "untrained"):
        z = [np.load(O / f"out/{k}_{s}.npz") for s in SEEDS]
        lines.append(f"  {k:10s} {np.mean([x['found'] for x in z]):.3f} (" + " ".join(f"{float(x['found']):.3f}" for x in z) + f")  {np.mean([x['map_r2'] for x in z]):.3f}")
    (HERE / "results/out.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/out.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import out471

    getattr(out471, sys.argv[1])()
