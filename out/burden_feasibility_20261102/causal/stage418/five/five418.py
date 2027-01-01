"""Rules: RULES.md.   python five418.py style|codes|read|result O --adni A [--jobs J]"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SEEDS, USUAL, SECOND = (42, 1, 2), (2000, 4000, 6000, 8000, 12000, 16000, 20000), (1250, 2500, 5000, 7500, 10000, 12500, 15000, 20000)
STYLE = {"s": "usual", "l": "L2", "i": "other scan's detail (24)", "h": "shared part (25)", "n": "task without the match", "q": "autoencoder", "r": "autoencoder with the task"}
END = 20000


def style(a):
    """style420.py as it is, for other networks and seed 42; then read420.style."""
    import read420 as T
    import read406 as X
    import style420 as S
    from joblib import Parallel, delayed

    O, A = a.o / "style_run", a.adni
    O.mkdir(parents=True, exist_ok=True)
    S.SEEDS = (42,)
    S.KINDS = {"s": S.KINDS["s"], "q": S.KINDS["q"], **{k: ("stage418p", f"aimlocal418_small256w0{t}_c512_20k_j1p5_{b}") for k, t, b in (("l", "", "aeenc"), ("i", "_itsmove", "aeenc"), ("h", "_shared", "aeenc"), ("n", "_nomatch", "aeenc"), ("r", "", "aerecon"))}}
    if not (O / "style_report.json").exists():
        sys.argv = ["style420.py", "--adni", str(A), "--out", str(O), "--limit", "20000"]
        S.main()
    np.save(O / "ids.npy", np.load(A / "stage384/ids.npy").astype(str))
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=8)(delayed(T.style)(O, f"{k}42") for k in (*STYLE, "u"))
    far = {}
    for k in "sq":
        old = A / f"stage420/parts/style_{k}42.npz"
        with np.load(old) as d, np.load(O / f"parts/style_{k}42.npz") as e:
            far[k] = max(float(np.abs(d[n] - e[n]).max()) for n in d.files if n.endswith(("|read", "|moved")))
    if not max(far.values()) <= 1e-3:
        raise SystemExit(f"A CHECK FAILS: stage 420's numbers come back within {far}")
    d = {k: np.load(O / f"parts/style_{k}42.npz") for k in (*STYLE, "u")}
    import read406 as V

    f3, lines, out = (lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"), [f"stage 420's numbers come back within {max(far.values()):.1e}"], {}
    for c in ("curve", "moved"):
        for k in d:
            x, y = d[k][f"{c}|read"], d[k][f"{c}|moved"]
            lost = d[k][f"{c}|measures"][:, :253].mean(1) - d[k]["clean|measures"][:, :253].mean(1)
            out[f"{c} {k}"] = v = {"read": V.ends(x.mean(0)), "T1": float(x[0, 0]), "FLAIR": float(x[1, 0]), "code moves": V.ends(y.mean(0)), "readings lose": V.ends(lost)}
            lines.append(f"{c}: {STYLE.get(k, 'untrained')}: read {f3(v['read'])} (T1 {v['T1']:.3f}, FLAIR {v['FLAIR']:.3f}); code moves {v['code moves'][0]:.4f}; readings lose {v['readings lose'][0]:+.3f}")
        for k in d:
            if k != "l":
                v = V.ends((d[k][f"{c}|read"] - d["l"][f"{c}|read"]).mean(0))
                w = "" if c != "curve" else ": HOLDS LESS STYLE" if v[0] <= -.05 and v[2] < 0 else ": NOT SHOWN"
                out[f"{c} {k} minus L2"] = v
                lines.append(f"{c}: {STYLE.get(k, 'untrained')} minus L2: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]{w}")
    (a.o / "style.json").write_text(json.dumps(out, indent=1))
    (a.o / "style.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nSTYLE READ", flush=True)


def partner(a, b):
    z = [(x - x.mean(0)) / (x.std(0) + 1e-6) for x in (a.astype(float), b.astype(float))]
    z = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in z]
    s = z[0] @ z[1].T
    return float(((s.argmax(1) == np.arange(len(s))).mean() + (s.argmax(0) == np.arange(len(s))).mean()) / 2)


def codes(a):
    """Products of the 8 mm layer (autoencoders), of the codes by step, and of the codes less each site's average."""
    import torch

    import aside418 as S
    import layers409 as L
    import levels_real418 as J
    import read384 as Q
    import score418p as P
    import score418u as U

    O, A = a.o, a.adni
    P.link(A / "stage418u", O)
    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    have = lambda b: (O / f"local/gram_{b}.npz").exists()
    files = U.found(A)
    labels = np.load(A / "stage212/parcels212.npz")["GEO256"]
    count, m, on = labels.max() + 1, 24, labels >= 0
    cell = np.arange(96) // 4
    at = (cell[:, None, None] * m + cell[None, :, None]) * m + cell[None, None, :]
    share = np.bincount(labels[on].astype(np.int64) * m**3 + at[on], minlength=count * m**3).reshape(count, -1).astype(np.float64)
    share = torch.as_tensor(share / np.maximum(share.sum(1, keepdims=True), 1), dtype=torch.float32)
    scans = [np.concatenate([np.load(A / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]
    match = json.loads((O / "match.json").read_text()) if (O / "match.json").exists() else {}
    held = p.rows[p.held]

    def through(f, step, layer):
        run = f.stem.rsplit("_step", 1)[0]
        state = torch.load(A / "runs" / run / f"model_{step:05d}.pt", map_location="cpu")
        if state["step"] != step:
            raise SystemExit("A CHECK FAILS: a checkpoint of another step")
        code, eights = [], []
        for v, prefix in enumerate(("encoder.net.", "encoder_v1.net.")):
            net = U.network({k.removeprefix(prefix): w for k, w in state["model"].items() if k.startswith(prefix)})
            out, mine = [], []
            with torch.no_grad():
                for i in range(0, len(scans[v]), 16):
                    eight = net[:4](torch.from_numpy(np.asarray(scans[v][i:i + 16], np.float32))[:, None])
                    if layer:
                        out.append((eight.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy())
                    mine.append(net[4:](eight).numpy())
            code.append(np.concatenate(mine))
            eights.append(np.concatenate(out) if layer else None)
        if step == END:
            old = Q.code_file(f)[0]
            gap = max(float((np.abs(code[v] - old[v]) / np.maximum(old[v].std(0), 1e-12)).max()) for v in (0, 1))
            if not gap <= 1e-2:
                raise SystemExit(f"A CHECK FAILS: {run} gives its saved code only within {gap}")
        return code, eights

    def note(name, code):
        match[name] = [partner(code[0][L.N:], code[1][L.N:]), partner(code[0][held], code[1][held])]
        (O / "match.json").write_text(json.dumps(match))

    for n in [f"e{s}" for s in SEEDS] + [f"r{s}" for s in SEEDS if f"r{s}" in files]:
        if not have(f"{n}m"):
            J.save(O, f"{n}m", through(files.get(n) or U.base_file(A, n), END, True)[1], p, long=True)
    site = S.info_of(A, ids)["site"]
    for s in SEEDS:
        for k in "cq":
            f = files.get(f"q{s}") if k == "q" else U.base_file(A, f"c{s}")
            if not have(f"{k}{s}Y"):
                S.store(O, f"{k}{s}Y", [S.average_out(x, site, L.N) for x in Q.code_file(f)[0]], p.folds, p.rows)
            for step in USUAL if k == "c" else SECOND:
                n = f"{k}{s}at{step}"
                if have(n) and n in match:
                    continue
                code, _ = through(f, step, False)
                note(n, code)
                J.save(O, n, code, p)
    print("CODES DONE", flush=True)


def one(O, name, how):
    import local418 as D

    D.SETS[name] = [name]
    D.bias_one(O, name) if how == "bias" else D.read_one(O, name, how)


def read(a):
    from joblib import Parallel, delayed

    O = a.o
    blocks = sorted(f.stem.removeprefix("gram_") for f in (O / "local").glob("gram_*.npz"))
    steps = [b for b in blocks if "at" in b and b[0] in "cq"]
    layer = [b for b in blocks if b[0] in "er" and b.endswith("m")]
    jobs = [(b, h) for b in layer for h in ("T1", "FLAIR", "side", "bias")] + [(f"{k}{s}Y", "bias") for k in "cq" for s in SEEDS] + [(b, "side") for b in steps]
    Parallel(n_jobs=a.jobs)(delayed(one)(O, *j) for j in jobs)
    print("READ DONE", len(jobs), flush=True)


def result(a):
    import all371 as X
    import aside418 as S
    import levels_real418 as J
    import local418 as D
    import read384 as Q
    import read406 as V

    O, A, main = a.o, a.adni, X.weights(X.COUNTS)
    faint = np.isin(X.NAMES, json.loads((Path(S.__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    zero, ten = np.zeros(253), np.zeros(10)
    w = {"R2": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "faint": np.r_[zero, faint / faint.sum(), ten], "lesion": np.r_[(np.array(X.NAMES) == D.LESION).astype(float), zero, ten]}
    r = lambda n, c, h="side": (1 - np.load(O / f"reads/{n}_{h}.npy")) @ w[c]
    price = np.load(A / "stage384/bias/Rc_0_side.npz")["price"]

    def b(n, k):
        d = np.load(O / f"bias/{n}_0_side.npz")
        if np.abs(d["price"] - price).max() > 1e-9:
            raise SystemExit("A CHECK FAILS: other studies")
        return d[k] @ main

    f3, out, lines = (lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"), {}, ["the 8 mm layer, both scans; above 0: the first is better"]
    rs = [s for s in SEEDS if (O / f"local/gram_r{s}m.npz").exists()]
    names = {"q": "contrastive + task", "c": "contrastive", "e": "autoencoder", "r": "autoencoder + task"}
    for x, y, seeds in (("c", "e", SEEDS), ("q", "e", SEEDS), ("r", "e", rs), ("q", "r", rs), ("q", "r code", rs), ("e", "e code", SEEDS), ("r", "r code", rs)):
        m = lambda k, s: f"{k[0]}{s}" + ("" if k.endswith("code") else "m")
        over = lambda f: V.ends(J.drawn(np.stack([f(m(x, s)) - f(m(y, s)) for s in seeds])) if len(seeds) > 1 else f(m(x, seeds[0])) - f(m(y, seeds[0])))
        v = {c: over(lambda n: r(n, c)) for c in w} | {"R2, T1": over(lambda n: r(n, "R2", "T1")), "R2, FLAIR": over(lambda n: r(n, "R2", "FLAIR")), "less bias": over(lambda n: -b(n, "usual")), "gentler": over(lambda n: -b(n, "bias"))}
        word = "LEADS" if v["R2"][0] >= .015 and v["R2"][1] > 0 else "ABOUT THE SAME"
        out[f"{x} against {y}"] = v | {"word": word, "copies": len(seeds)}
        lines.append(f"{names[x]} against {names[y[0]]}{', its own code' if y.endswith('code') else ''}, {len(seeds)} copies: {word}; " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    lines += ["", "layer | bias usual | gentler | halved of 245 | R2 T1, FLAIR, both | own | faint | lesion load"]
    for k, seeds in (("c", SEEDS), ("q", SEEDS), ("e", SEEDS), ("r", rs)):
        h = S.halved(O, A, [O / f"bias/{k}{s}m_0_side.npz" for s in seeds])
        mean = lambda f: float(np.mean([f(f"{k}{s}m") for s in seeds]))
        lines.append(f"{names[k]} | {mean(lambda n: b(n, 'usual')[0]):.3f} | {mean(lambda n: b(n, 'bias')[0]):.3f} | {h} | " + ", ".join(f"{mean(lambda n: r(n, 'R2', q)[0]):.3f}" for q in ("T1", "FLAIR", "side")) + " | " + " | ".join(f"{mean(lambda n: r(n, c)[0]):.3f}" for c in ("own", "faint", "lesion")))
        out[f"halved, {k}"] = h
    lines += ["", "site averages out, halved of 245"] + [f"{names[k]}: {S.halved(O, A, [O / f'bias/{k}{s}Y_0_side.npz' for s in SEEDS])} (as they are {S.halved(O, A, [O / f'bias/{k}{s}_0_side.npz' for s in SEEDS])})" for k in "cq"]
    match = json.loads((O / "match.json").read_text())
    lines += ["", "by training step, means of three copies (each copy): R2 | own | faintest third | lesion load | right partner of 431, of 272"]
    for k, steps in (("c", USUAL), ("q", SECOND)):
        for t in steps:
            each = {c: [float(r(f"{k}{s}at{t}", c)[0]) for s in SEEDS] for c in w}
            mm = np.array([match[f"{k}{s}at{t}"] for s in SEEDS])
            out[f"step {k} {t}"] = each | {"partner": mm.tolist()}
            lines.append(f"{names[k]}, step {t:,}: " + " | ".join(f"{np.mean(v):.3f} ({', '.join(f'{q:.3f}' for q in v)})" for v in each.values()) + f" | {mm[:, 0].mean():.3f}, {mm[:, 1].mean():.3f}")
        last = END
        for t in steps[:-1]:
            v = {c: V.ends(J.drawn(np.stack([r(f"{k}{s}at{last}", c) - r(f"{k}{s}at{t}", c) for s in SEEDS]))) for c in w}
            out[f"step {k} end minus {t}"] = v
            lines.append(f"  last step minus {t:,}: " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    import five418   # so that workers load these functions by name

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("style", "codes", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    getattr(five418, a.what)(a)
