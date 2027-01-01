"""Rules: ../RULES_half.md.   python half418.py codes|read|result O --adni A [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS, HALF = (42, 1, 2), (.75, 1.5)
NAMES = {"q": "L2", "c": "usual", "e": "autoencoder", "i": "attempt 24", "s": "attempt 25", "n": "task without the match", "r": "autoencoder with the task"}
NETS = [f"{k}{s}" for k in "qce" for s in SEEDS] + ["i42", "s42", "n42", "r42"]


def make(a):
    import read384 as Q
    import score418u as U
    import torch
    import warm

    O, A = a.o, a.adni
    old, files, nets, saved = A / "stage418style/style_run/style", U.found(A), {}, {}
    for n in NETS:
        f = files.get(n) or U.base_file(A, n)
        run, step = f.stem.rsplit("_step", 1)
        state = torch.load(A / "runs" / run / f"model_{step}.pt", map_location="cpu")["model"]
        nets[n] = [U.network({k.removeprefix(q): w for k, w in state.items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
        saved[n] = Q.code_file(f)[0]
        with np.load(old / f"{n}.npz") as d:
            if np.abs(d["clean"] - saved[n]).max() > 1e-2 * saved[n].std():
                raise SystemExit("A CHECK FAILS: other codes")
    got = {n: np.empty((2, 1552, 512), np.float32) for n in nets}
    with torch.no_grad():
        for v, view in enumerate(("t1", "flair")):
            rng, start = np.random.default_rng([418, 77, v]), 0
            for split in ("train", "val", "test"):
                bank = np.load(A / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r")
                for i in range(0, len(bank), 32):
                    x = warm.jitter(torch.from_numpy(np.array(bank[i:i + 32])).float()[:, None], *HALF, rng)
                    for n, pair in nets.items():
                        got[n][v, start + i:start + i + len(x)] = pair[v](x).numpy()
                start += len(bank)
            print(view, "done", flush=True)
            assert start == 1552
    for n, x in got.items():
        np.savez(O / f"codes_{n}.npz", clean=saved[n], half=x)
    print("CODES DONE", flush=True)


def one(O, A, n):
    import bias304 as F
    import read384 as Q
    import read420 as T
    import score260

    path = O / f"parts_{n}.npz"
    if path.exists():
        return
    p = Q.people_of(A / "stage418u", "all")
    m, w, keep, count = T.scaled(p), F.weights(int(p.held.sum()), p.seed), {}, len(p.rows)
    with np.load(O / f"codes_{n}.npz") as d, np.load(A / f"stage418style/style_run/style/{n}.npz") as e:
        code = {k: np.asarray(x)[:, p.rows].astype(np.float64) for k, x in (("clean", d["clean"]), ("half", d["half"]), ("full", e["moved"]))}
    grid = score260.GRIDS["wide"]
    for fitted, read in (("clean", "clean"), ("clean", "half"), ("clean", "full"), ("half", "half"), ("full", "full")):
        k = np.zeros((5, 2 * count, 2 * count))
        for v in range(2):
            both = np.vstack([code[fitted][v], code[read][v]])
            for f, (fit, _) in enumerate(p.folds):
                z = (both - both[fit].mean(0)) / (both[fit].std(0) + 1e-12)
                k[f] += z @ z.T
        pred = np.zeros(m.shape)
        for f, (fit, out) in enumerate(p.folds):
            pred[out], *_ = score260.kprime_columns(Q.kernel_of(k[f], 1024.0, fit, count + out, grid), m[fit], grid["ridge"])
        keep[f"{fitted}|{read}"] = F.unread(w, m[p.held], pred[p.held])
    np.savez(path, **keep)
    print("READ", n, flush=True)


def read(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(one)(a.o, a.adni, n) for n in NETS)
    print("READ DONE", flush=True)


def result(a):
    import all371 as X
    import aside418 as S
    import levels_real418 as J
    import read406 as V

    main, count = X.weights(X.COUNTS), 253
    faint = np.isin(X.NAMES, json.loads((Path(S.__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    got = {n: dict(np.load(a.o / f"parts_{n}.npz")) for n in NETS}
    wide = got["q42"]["clean|clean"].shape[1]
    sets = {"R2": np.r_[main, np.zeros(wide - count)]}
    if wide >= 2 * count:
        sets |= {"own": np.r_[np.zeros(count), main, np.zeros(wide - 2 * count)], "faint": np.r_[np.zeros(count), faint / faint.sum(), np.zeros(wide - 2 * count)]}
    far = 0.0
    for s in SEEDS:   # the style job's own numbers
        for k in "qc":
            with np.load(a.adni / f"stage418style/style_run/parts/style_{k}{s}.npz") as d:
                far = max(far, *(float(np.abs(d[f"{c}|measures"][:, :count] - got[f"{k}{s}"][f"clean|{w}"][:, :count]).max()) for c, w in (("clean", "clean"), ("moved", "full"))))
    if far > 1e-5:
        raise SystemExit(f"A CHECK FAILS: other readings than the style job's ({far})")
    line = lambda n, way, c: 1 - got[n][way] @ sets[c]
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    ways, lines, js = {"clean|clean": "as they lie, reader on as they lie", "clean|half": "half moves, reader on as they lie", "clean|full": "full moves, reader on as they lie", "half|half": "half moves, reader on half moves", "full|full": "full moves, reader on full moves"}, [], {}
    copies = lambda k: [n for n in NETS if n[0] == k]
    for w, words in ways.items():
        lines.append(f"{words}")
        for k, name in NAMES.items():
            x = {c: float(np.mean([line(n, w, c)[0] for n in copies(k)])) for c in sets}
            js[f"{name} | {w}"] = x
            lines.append(f"  {name} ({len(copies(k))}): " + ", ".join(f"{c} {q:.3f}" for c, q in x.items()))
        for one_, two, seeds in (("q", "c", SEEDS), ("i", "c", (42,)), ("i", "q", (42,)), ("q", "e", SEEDS), ("c", "e", SEEDS), ("r", "e", (42,)), ("q", "r", (42,))):
            v = {c: V.ends(J.drawn(np.stack([line(f"{one_}{s}", w, c) - line(f"{two}{s}", w, c) for s in seeds]))) for c in sets}
            js[f"{NAMES[one_]} minus {NAMES[two]} | {w}"] = v
            lines.append(f"  {NAMES[one_]} minus {NAMES[two]} ({len(seeds)}): " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    v = js["L2 minus usual | full|full"]["R2"]
    js["RULE"] = "HOLDS WITH A FITTED READER" if v[0] >= .015 and v[1] > 0 else "NOT SHOWN"
    lines.insert(0, f"RULE: {js['RULE']}: L2 minus usual, full moves, reader fitted on moved scans {f3(v)}; the style job's readings come back within {far:.1e}")
    (a.o / "result.json").write_text(json.dumps(js, indent=1))
    (a.o / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what")
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    {"codes": make, "read": read, "result": result}[a.what](a)
