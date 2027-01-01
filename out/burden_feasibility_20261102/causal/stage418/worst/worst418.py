"""Rules: RULES_W.md.   python worst418.py O --adni A"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import blind418 as B
from line418 import line

AT, N, TIMES = (1, 5, 10, 50, 128), B.N, 20
SCANS = ("T1", "FLAIR")


def halves(e, y, times=TIMES):
    """Shares of the mixtures no. AT, found in one half and measured in the other: (2 x times, len(AT))."""
    out, rng = [], np.random.default_rng(418)
    for _ in range(times):
        order = rng.permutation(len(e))
        for a, b in ((order[::2], order[1::2]), (order[1::2], order[::2])):
            u = np.linalg.eigh(np.cov(e[a].T))[1][:, ::-1][:, [k - 1 for k in AT if k <= e.shape[1]]]
            out.append((e[b] @ u).var(0) / (y[b] @ u).var(0))
    return np.array(out)


def spectrum(e, y):
    lam, h = np.linalg.eigvalsh(np.cov(e.T))[::-1], halves(e, y)
    return {"average": float(np.diag(np.cov(e.T)).mean()), "eigenvalues": [float(lam[k - 1]) for k in AT if k <= len(lam)], "halves": h.mean(0).tolist(), "halves, 5th and 95th": np.percentile(h, [5, 95], axis=0).tolist()}


def planted(y):
    rng = np.random.default_rng(5)
    u = rng.normal(size=y.shape[1])
    u /= np.linalg.norm(u)
    e = rng.normal(0, .05**.5, y.shape) * y.std(0)
    return [float(halves(e - g * np.outer(y @ u, u), y, 3)[:, 0].mean()) for g in (1, 0)]


def says(x, m, rows, held, w=None):
    """R2 in the held people of each column of m, from x by least squares on the training people who have it."""
    out = []
    for j in range(m.shape[1]):
        has = np.isfinite(m[:, j])
        fit, new = has & ~held & (rows < N), has & held
        z = np.c_[np.ones(len(rows)), x[rows]]
        c = np.linalg.lstsq(z[fit], m[fit, j], rcond=None)[0]
        out.append(1 - ((m[new, j] - z[new] @ c) ** 2).sum() / ((m[new, j] - m[new, j].mean()) ** 2).sum())
    return np.array(out)


def main(a):
    import all371 as X
    import read384 as Q
    import torch

    O, A = a.o, a.adni
    ids = [np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in B.SPLITS]
    with np.load(A / "stage418p/targets_local.npz") as d:
        half, who = d["train"].shape[1] // 2, str(d["ids"]) if "ids" in d.files else ""
        both = np.concatenate([d["train"], d["rest"]]).astype(np.float64)
    if who != hashlib.sha256("\n".join(ids[0]).encode()).hexdigest() or len(both) != sum(map(len, ids)) or not np.isfinite(both).all():
        raise SystemExit("A CHECK FAILS: the task's numbers are of other people")
    y = [both[:, :half], both[:, half:]]
    y = [(x - x[:N].mean(0)) / x[:N].std(0) for x in y]
    test = [planted(x[N:]) for x in y]
    if not all(p >= .8 and q <= .3 for p, q in test):
        raise SystemExit(f"A CHECK FAILS: the planted mixture comes out as {test}")
    (O / "local").mkdir(parents=True, exist_ok=True)
    for f, to in (("people.npz", A / "stage384/local/people.npz"), ("wmh.npy", A / "stage418l/local/wmh.npy")):
        if not (O / "local" / f).exists():
            (O / "local" / f).symlink_to(to.resolve())
    p = Q.people_of(O, "all")
    m = np.column_stack([p.y, np.load(O / "local/wmh.npy")])
    main_, load = X.weights(X.COUNTS), X.NAMES.index("ST128SV") if isinstance(X.NAMES, list) else int(np.flatnonzero(np.array(X.NAMES) == "ST128SV")[0])
    row = lambda r: {"lesion load": float(r[load]), "lesion volume, FLAIR": float(r[253]), "253 measures": float(r[:253] @ main_)}
    other = np.setdiff1d(np.arange(N, len(both)), p.rows[p.held])
    rng = np.random.default_rng(419)
    chance = []
    for v in range(2):
        got = [row(says(y[v] @ np.linalg.qr(rng.normal(size=(half, 3)))[0], m, p.rows, p.held)) for _ in range(50)]
        chance.append({k: [float(np.mean([g[k] for g in got])), float(np.percentile([g[k] for g in got], 95))] for k in got[0]})
    few = np.sort(np.random.default_rng(418).permutation(N)[:round(N * 710 / 1121)])
    left = np.setdiff1d(np.arange(N), few)
    out = {"planted, with and without": test, "people": [len(both) - N, len(other), int(p.held.sum()), len(few)], "three random mixtures": dict(zip(SCANS, chance)), "codes": {}}
    for name in [f"{k} {s}" for k in ("L2", "usual", "autoencoder") for s in B.SEEDS]:
        file = A / B.CODES[name]
        code, whose = Q.code_file(file)
        if not all(np.array_equal(i, j) for i, j in zip(whose, ids)) or not np.isfinite(code).all():
            raise SystemExit(f"{name}: other people, or not finite")
        for v, scan in enumerate(SCANS):
            z = code[v].astype(np.float64)
            z, guess = (z - z[:N].mean(0)) / (z[:N].std(0) + 1e-6), {}
            if name.startswith("L2"):
                run, step = file.stem.rsplit("_step", 1)
                kept = torch.load(A / "runs" / run / f"model_{step}.pt", map_location="cpu")["small"]
                guess["its own trained line"] = z @ kept[f"say.{v}.weight"].double().numpy().T + kept[f"say.{v}.bias"].double().numpy()
            k = z @ z.T
            guess["line fitted afterwards"], share, step = line(k, y[v][:N])
            order, z = np.r_[few, left, np.arange(N, len(z))], (z - z[few].mean(0)) / (z[few].std(0) + 1e-6)
            g = line(z[order] @ z[order].T, y[v][few])[0]
            back = np.empty_like(g)
            back[order] = g
            guess["line fitted on 710"] = back
            for how, g in guess.items():
                e = g - y[v]
                got = spectrum(e[N:], y[v][N:])
                u = np.linalg.eigh(np.cov(e[other].T))[1][:, ::-1][:, :3]
                got["the worst three say"] = row(says(y[v] @ u, m, p.rows, p.held))
                if how == "line fitted on 710":
                    got["in the 411 training people left out"] = spectrum(e[left], y[v][left])
                if how == "line fitted afterwards":
                    got["leave-one-out share, step"] = [share, step]
                out["codes"][f"{name} | {scan} | {how}"] = got
        print(name, flush=True)
    three = lambda x: ", ".join(f"{q:.3f}" for q in x)
    lines = [f"people: {out['people']}; planted mixture found with share {test[0][0]:.2f} / {test[1][0]:.2f}, without it {test[0][1]:.2f} / {test[1][1]:.2f}", "", "errors as a share of the numbers' variance, mean of three seeds [lowest, highest seed for the quoted number]", "code | scan | line | average | eigenvalues no. 1, 5, 10, 50, 128 | found in one half, measured in the other: no. 1, 5, 10, 50, 128 | the worst three mixtures say: lesion load, lesion volume FLAIR, 253 measures"]
    for k in ("L2", "usual", "autoencoder"):
        for scan in SCANS:
            for how in ("its own trained line", "line fitted afterwards", "line fitted on 710"):
                got = [out["codes"].get(f"{k} {s} | {scan} | {how}") for s in B.SEEDS]
                if got[0] is None:
                    continue
                mean = lambda f: np.mean([f(g) for g in got], 0)
                h = [g["halves"][0] for g in got]
                lines.append(f"{k} | {scan} | {how} | {mean(lambda g: g['average']):.3f} | {three(mean(lambda g: g['eigenvalues']))} | {three(mean(lambda g: g['halves']))} [{min(h):.3f}, {max(h):.3f}] | {three(mean(lambda g: list(g['the worst three say'].values())))}")
                if how == "line fitted on 710":
                    f = lambda key: mean(lambda g: g["in the 411 training people left out"][key])
                    lines.append(f"{k} | {scan} | the same, in the training people left out | {f('average'):.3f} | {three(f('eigenvalues'))} | {three(f('halves'))} |")
    lines += ["", "three random mixtures say (average, 95th percentile of 50): " + "; ".join(f"{s}: " + ", ".join(f"{k} {x[0]:.3f} / {x[1]:.3f}" for k, x in c.items()) for s, c in zip(SCANS, chance))]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    a = q.parse_args()
    import look418

    look418.free()
    main(a)
