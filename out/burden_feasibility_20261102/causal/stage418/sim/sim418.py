"""Stage 418, attempt F (rules: RULES_F.md): stage 418's codes on stage 414's simulated brains. Processor only.
  python sim418.py read 1|2|3        -> setN.json, and the codes of 512 numbers in STORE/codesN.npz
  python sim418.py bias WORKERS      -> bias.json
  python sim418.py answer            -> answer.txt"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C = S.parents[1]
sys.path[:0] = [str(S.parent), str(C / "stage414"), str(C / "stage398"), str(C / "stage409"), str(C / "stage355"), str(C / "stage340"), str(C / "stage343"), str(C / "stage345"), str(C / "stage330"), str(C / "stage384")]
sys.path.append(str(C / "stage303"))
import clean414 as M  # noqa: E402

STORE, BAR, N, STUDIES = Path("/data/natalia/stage418_sim"), .40, 1121, 25
NAMES = {"0": "as drawn patterns", "A": "equal patterns", "C": "predict other", "D1": "three levels, loudest", "D2": "three levels, predict other"}
EXTRA = {"fine": "fine alone, loudest", "fine p": "fine alone, predict other"}


class Codes(dict):
    """Takes the place of levels418's reader and keeps what it is handed."""

    def add(self, name, both):
        self[name] = [np.asarray(x, dtype=np.float64) for x in both]


def arms(files, n, k0=512, widths=(512, 128, 64)):
    """levels418.arms for 0, A, C, fine, D1, D2, and attempt E1's layer (start 1), one scan type and one input at a time (memory). files: the scan types, each a list of arrays of people."""
    import gc

    import levels418 as T
    import look418 as K
    import one418 as E
    import predict418 as P

    K.N_FIT, scores = n, {}
    for parts in files:
        x = np.concatenate([np.asarray(q, np.float32) for q in parts])
        shape = x.shape[1:]
        (at, x), = K.flat([x])
        scores.setdefault("0", []).append(T.scores(x))
        scores.setdefault("equal", []).append(T.scores(K.equal(x)))
        lev = T.levels(at, x, shape)
        del x
        gc.collect()
        scores.setdefault("fine", []).append(T.scores(lev[0]))
        wide = np.empty((len(lev[0]), 3 * lev[0].shape[1]), np.float32)
        for i in range(3):
            wide[:, i * lev[0].shape[1]:(i + 1) * lev[0].shape[1]] = lev[i]
        del lev
        gc.collect()
        scores.setdefault("three", []).append(T.scores(wide))
        del wide
        gc.collect()
        print("numbers of one scan type made", flush=True)
    got = Codes()
    for key, loud, other in (("0", T.NAMES["0"], None), ("equal", T.NAMES["A"], T.NAMES["C"]), ("fine", "fine alone, loudest", "fine alone, predict other"), ("three", T.NAMES["D1"], T.NAMES["D2"])):
        s = scores[key]
        for name, both in ((loud, s), (other, s)):
            if name:
                both = [y[:, :k0] for y in s] if name == loud else [s[v] @ P.learn(s[v][:n], s[1 - v][:n], n)[0][:, :k0] for v in (0, 1)]
                for k in widths:
                    got.add(f"{name} {k}", [y[:, :k].numpy() for y in both])
    return got, [E.scaled(y, n) for y in scores["three"]]


def same():
    """arms() against levels418.arms on few people."""
    import levels418 as T
    import look418 as K

    root, n = M.STORE / "set1", 40
    files = [[np.load(root / f"{s}_{f}.npy", mmap_mode="r")[:m] for s, m in (("train", n), ("test", 20))] for f, _ in M.VIEWS.values()]
    mine, _ = arms(files, n, 8, (8, 4))
    old, K.N_FIT = Codes(), n
    T.arms(old, [np.concatenate([np.asarray(q, np.float32) for q in f]) for f in files], ("0", "A", "C", "fine"), (8, 4), few=True)
    assert set(mine) == set(old), (set(mine) ^ set(old))
    print("SAME", max(float(np.abs(a - b).max() / np.abs(b).max()) for k in old for a, b in zip(mine[k], old[k])))


def read(which):
    import one418 as E

    root = M.STORE / f"set{which}"
    files = [[np.load(root / f"{s}_{f}.npy", mmap_mode="r") for s in ("train", "test")] for f, _ in M.VIEWS.values()]
    if [[len(q) for q in f] for f in files] != [[N, 1000]] * 2:
        raise SystemExit("another number of people")
    got, s = arms(files, N)
    import torch

    _, w, note = E.train(s, N, 1, True)
    got.add("one layer, three levels 512", [(q @ m).numpy() for q, m in zip(s, w)])
    del s
    torch.set_num_threads(1)
    names, _, own, _ = M.own_parts(root)
    if not all(np.isfinite(x).all() for c in got.values() for x in c):
        raise SystemExit("A CHECK FAILS: not finite")
    STORE.mkdir(exist_ok=True)
    np.savez(STORE / f"codes{which}.npz", z=np.load(root / "test_zc.npy"), **{f"{k}|{v}": x[N:].astype(np.float32) for k, c in got.items() if k.endswith(" 512") for v, x in zip(M.VIEWS, c)})
    alike = lambda x: (x[N:] - x[:N].mean(0)) / x[:N].std(0)
    sets = {k: {v: [alike(x)] for v, x in zip(M.VIEWS, c)} for k, c in got.items()}
    sets |= {f"{k}, not scaled": {v: [x[N:]] for v, x in zip(M.VIEWS, c)} for k, c in got.items() if k.endswith(" 512")}
    out = {"names": names, "one layer": note, "readings": M.score(sets, own)}
    shuffled = own[np.random.default_rng(418).permutation(len(own))]
    out["shuffled"] = M.score({k: sets[f"{NAMES[k]} 512"] for k in ("D1", "D2")}, shuffled)
    if which == 1:   # stage 414's 278 loudest patterns
        more = {}
        for v, (x, x_new, _) in M.scans_of(root).items():
            m = x.mean(0, dtype=np.float64).astype(np.float32)
            more[v] = [M.V.loud(x - m, x_new - m, M.MORE)[2]]
        r, was = M.score({"278": more}, own)["278"], json.loads((C / "stage414/set1.json").read_text())["readings"]["278 loudest patterns"]
        out["against stage 414"] = max(abs(a - b) for v in M.VIEWS for a, b in zip(r[v], was[v]))
    bad = max(max(r) for x in out["shuffled"].values() for r in x.values())
    out["passes"] = bool(out.get("against stage 414", 0) <= 1e-4 and bad < .05)
    (S / f"set{which}.json").write_text(json.dumps(out, indent=1) + "\n")
    M.show(names, out["readings"])
    print(f"SET {which} DONE; shuffled, highest {bad:.3f}; stage 414 again {out.get('against stage 414', 0):.1e}", flush=True)


# --- the bias --------------------------------------------------------------------------------------------------------


def study(job):
    import cost303 as P

    which, task, kind = job
    with np.load(STORE / f"codes{which}.npz") as d:
        z, code = d["z"].astype(float), None if kind == "true" else {v: d[f"{kind}|{v}"].astype(float) for v in M.VIEWS}
    folds, j, rows = P.folds_for(len(z)), 3, []
    if kind == "true":
        return [(which, task, key, arm, "", e) for key, arm, _, e, _ in P.control_rows(z, folds, task, j)]
    for key, s in P.studies(z, task, j).items():
        for v, x in code.items():
            x = (x - x.mean(0)) / x.std(0)
            rows.append((which, task, key, kind, v, P.fit(s, np.c_[s["w"], x], folds, s["w"].shape[1])[0]))
    return rows


def bias(workers):
    names = json.loads((S / "set1.json").read_text())["names"]
    if names[3] != "spot":
        raise SystemExit("the spot is not the fourth factor")
    kinds = ["true", *(f"{n} 512" for n in NAMES.values()), "fine alone, predict other 512", "one layer, three levels 512"]
    jobs = [(w, t, k) for t in range(STUDIES) for w in (1, 2, 3) for k in kinds]
    rows = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap(study, jobs), 1):
            rows += r
            if i % 48 == 0:
                print(i, "of", len(jobs), flush=True)
                (S / "bias.json").write_text(json.dumps(rows))
    (S / "bias.json").write_text(json.dumps(rows))
    print("BIAS DONE", flush=True)


def answer():
    sets = {w: json.loads((S / f"set{w}.json").read_text()) for w in (1, 2, 3)}
    if not all(x["passes"] for x in sets.values()):
        raise SystemExit("A CHECK FAILS: NOTHING IS READ")
    names, lines = sets[1]["names"], []
    r = lambda k, f: {w: [x["readings"][k][v][names.index(f)] for v in M.VIEWS] for w, x in sets.items()}
    say = lambda x: ", ".join(f"set {w} {a:.3f}/{b:.3f}" for w, (a, b) in x.items())
    for d in ("D1", "D2"):
        for f in ("spot", "burden"):
            x = r(f"{NAMES[d]} 512", f)
            held = sum(min(v) >= BAR for v in x.values())
            lines.append(f"{'MAIN QUESTION' if f == 'spot' else 'beside it'}, {d}, {f}: {'WORKS' if held == 3 else 'IN PART' if held == 2 else 'NO'}; held in {held} of 3; T1/FLAIR {say(x)}")
        mean = {f: [float(np.mean(list(r(f"{NAMES[k]} 512", f).values()))) for k in (d, "0")] for f in names if f != "spot"}
        lines.append(f"   {d} against the patterns as they are: " + ", ".join(f"{f} {a:.3f} for {b:.3f}{' FALLS' if b - a > .05 else ''}" for f, (a, b) in mean.items()))
    lines += ["", "spot, T1/FLAIR"] + [f"  {k}: {say(r(k, 'spot'))}" for k in sets[1]["readings"]]
    if (S / "bias.json").exists():
        rows, got = json.loads((S / "bias.json").read_text()), {}
        for w, t, key, kind, v, e in rows:
            got.setdefault((kind, v, w), {}).setdefault(key, {})[t] = e
        lines += ["", "bias of the effect, spot counts (on) / spot doesn't (off) / difference; 25 studies a set"]
        for (kind, v, w), x in sorted(got.items()):
            on, off = (np.array([x[k][t] for t in sorted(x[k])]) for k in ("on", "off"))
            lines.append(f"  {kind} {v} set {w}: {on.mean():+.3f} / {off.mean():+.3f} / {(on - off).mean():+.3f} (standard error {(on - off).std() / len(on) ** .5:.3f})")
    (S / "answer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "same":
        same()
    elif sys.argv[1] == "read":
        read(int(sys.argv[2]))
    elif sys.argv[1] == "bias":
        bias(int(sys.argv[2]))
    else:
        answer()
