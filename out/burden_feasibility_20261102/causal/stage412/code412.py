"""Stage 412 (rules in causal/stage412/rules_frozen.md): new 512-number codes made from the 8 mm averages of the six whole-brain pairs, without labels. Nothing is trained.

  python code412.py old O --adni A [--jobs J]       # gate R1 (people); stage 406's readings (36) and bias (12 of 24) made again; gate R2. Before any new code.
  python code412.py squeeze O --adni A [--jobs J]   # the new codes; refuses unless gate R2 passed
  python code412.py arms O --adni A [--jobs J]      # their readings
  python code412.py bias O --adni A [--jobs J]
  python code412.py result O --adni A               # draws.npz, result.json, rule.txt

The reader, folds, people, resamples, penalties and bias test are stage 406's own functions (read406.py, imported). Files with one row a person stay in O on the cluster; the draws file holds means over
groups of measures per network and resample of the 272 people.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import read384 as Q
import read400 as R
import read406 as V

SEEDS, LINE, MAIN = V.SEEDS, .02, V.MAIN
SIZE, OTHER = 512, (256, 1024)  # numbers a scan
SIX = [f"{k}{s}" for k in "cau" for s in SEEDS]
REGIONS = ("c0", "c1", "c2", "a", "u0", "u1", "u2")  # stage 400's names of the region networks
FORMS = {"s8": "8 mm squeezed", "sl": "last layer squeezed", f"n{OTHER[0]}x": f"8 mm, {OTHER[0]} patterns", f"n{OTHER[1]}x": f"8 mm, {OTHER[1]} patterns", "b8": "8 mm, two patterns a box"}
NEW = [f"{f}{r}" for f in FORMS for r in SIX] + [f"{f}{r}" for f in ("r1", "r32") for r in REGIONS]
NEW_BIAS = [f"s8{r}" for r in SIX] + [f"sl{r}" for r in SIX if r[0] != "u"] + [f"r1{r}" for r in REGIONS]
AGAIN = [f"{form}_{r}" for form in ("p8", "code") for r in SIX]
AGAIN_BIAS = [f"{form}_{k}{s}" for form in ("p8", "code") for k in "ca" for s in SEEDS[:3]]


def squeeze(rows, n_train, sizes):
    """(2, people, numbers) -> {size: (2, people, size)}: read384.top for several sizes at once, and the share of the spread the patterns hold in the training people and in the others."""
    from scipy.linalg import hadamard

    out, held = {k: [] for k in sizes}, {k: [] for k in sizes}
    for x in rows:
        x = x.astype(np.float64)
        mean, sd = x[:n_train].mean(0), x[:n_train].std(0)
        on = sd > Q.FLAT
        z = Q.tidy((x[:, on] - mean[on]) / sd[on])
        lam, vec = np.linalg.eigh(z[:n_train] @ z[:n_train].T)
        lam, vec = lam[::-1][: max(sizes)], vec[:, ::-1][:, : max(sizes)]
        score = z @ (z[:n_train].T @ vec) / np.sqrt(lam)
        spread = (z**2).sum(1)
        for k in sizes:
            out[k].append(score[:, :k])
            held[k].append([float((score[a, :k] ** 2).sum() / spread[a].sum()) for a in (slice(None, n_train), slice(n_train, None))])
    return {k: (np.stack(v) @ (hadamard(k) / np.sqrt(k))).astype(np.float32) for k, v in out.items()}, held


def save(O, name, code):
    if not np.isfinite(code).all():
        raise SystemExit(f"R3 FAILS: {name} is not finite")
    new = O / f".{name}.{os.getpid()}.npz"
    np.savez(new, code=code)
    os.replace(new, O / f"{name}.npz")


def make_whole(O, A, run, n_train):
    names = [f"{f}{run}" for f in FORMS]
    if (O / f"held/{run}.json").exists() and all((O / f"{n}.npz").exists() for n in names):
        return
    t0, share = time.time(), {}
    with np.load(A / f"stage406/{run}.npz") as d:
        x, last = d["p8"], d["last"]
    if not (np.isfinite(x).all() and np.isfinite(last).all()):
        raise SystemExit(f"R3 FAILS: {run} is not finite")
    got, held = squeeze(x, n_train, (SIZE, *OTHER))
    for k, f in ((SIZE, "s8"), *((k, f"n{k}x") for k in OTHER)):
        save(O, f"{f}{run}", got[k])
        share[f] = held[k]
    got, held = squeeze(last, n_train, (SIZE,))
    save(O, f"sl{run}", got[SIZE])
    share["sl"] = held[SIZE]
    boxes = x.reshape(2, x.shape[1], 256, -1)
    save(O, f"b8{run}", np.concatenate([Q.top(boxes[:, :, b], n_train, 2) for b in range(256)], axis=2))
    (O / f"held/{run}.json").write_text(json.dumps(share))
    print(f"SQUEEZED {run}: {time.time() - t0:.0f} s", flush=True)


def make_region(O, A, run, n_train):
    if (O / f"held/r{run}.json").exists() and all((O / f"{f}{run}.npz").exists() for f in ("r1", "r32")):
        return
    t0, x = time.time(), []
    for g in Q.REGIONS:
        with np.load(A / f"stage400/avg/{run}_{g}.npz") as d:
            x.append(d["p8"].reshape(2, d["p8"].shape[1], -1))
    if not all(np.isfinite(v).all() for v in x):
        raise SystemExit(f"R3 FAILS: region network {run} is not finite")
    save(O, f"r32{run}", np.concatenate([Q.top(v, n_train) for v in x], axis=2))
    got, held = squeeze(np.concatenate(x, axis=2), n_train, (SIZE,))
    save(O, f"r1{run}", got[SIZE])
    (O / f"held/r{run}.json").write_text(json.dumps({"r1": held[SIZE]}))
    print(f"SQUEEZED regions {run}: {time.time() - t0:.0f} s", flush=True)


def read_one(O, block, keep):
    """Stage 406's reading of one set; its products are kept for the bias test when asked (in this worker only)."""
    V.BIASED = [block] if keep else []
    V.part(O, block)


def bias_one(O, block):
    V.bias_one(O, block)


def many(jobs, f, calls):
    from joblib import Parallel, delayed

    Parallel(n_jobs=jobs)(delayed(f)(*c) for c in calls)


def old(a):
    O, A = a.o, a.adni
    for f in [f"stage406/{r}.npz" for r in SIX] + ["stage406/ids.npy"]:
        link = O / Path(f).name
        if not link.exists():
            link.symlink_to((A / f).resolve())
    V.people(O, A)  # gate R1
    for f in ("parts", "bias_run/bias", "held"):
        (O / f).mkdir(parents=True, exist_ok=True)
    many(a.jobs, read_one, [(O, b, b in AGAIN_BIAS) for b in AGAIN])
    many(a.jobs, bias_one, [(O, b) for b in AGAIN_BIAS])
    far = {"reading, any measure in any resample": max(float(np.abs(np.load(O / f"parts/{b}.npz")["unread"] - np.load(A / f"stage406/parts/{b}.npz")["unread"]).max()) for b in AGAIN)}
    gap = [np.abs(np.load(O / f"bias_run/bias/{b}_0_side.npz")["bias"] - np.load(A / f"stage406/bias_run/bias/{b}_0_side.npz")["bias"]) for b in AGAIN_BIAS]
    far |= {"bias, any measure, all the new people (decides)": max(float(x[0].max()) for x in gap), "bias, any resample (for the record)": max(float(x.max()) for x in gap)}
    ok = far["reading, any measure in any resample"] <= V.KEEP and far["bias, any measure, all the new people (decides)"] <= Q.KEEP_BIAS
    (O / "gate.json").write_text(json.dumps({"R2": far, "lines": [V.KEEP, Q.KEEP_BIAS], "passes": bool(ok)}, indent=1))
    if not ok:
        raise SystemExit(f"R2 FAILS: stage 406's numbers do not come out again: {far}")
    print("OLD", len(AGAIN), len(AGAIN_BIAS), far, flush=True)


def passed(O):
    f = O / "gate.json"
    if not (f.exists() and json.loads(f.read_text())["passes"]):
        raise SystemExit("gate R2 has not passed: no new code is made or read")


def make(a):
    passed(a.o)
    with np.load(a.o / "local/people.npz") as d:
        n = int(d["n_train"])
    many(a.jobs, make_whole, [(a.o, a.adni, r, n) for r in SIX])
    many(a.jobs, make_region, [(a.o, a.adni, r, n) for r in REGIONS])
    print("SQUEEZE", len(NEW), flush=True)


def arms(a):
    passed(a.o)
    many(a.jobs, read_one, [(a.o, f"code_{n}", n in NEW_BIAS) for n in NEW])
    print("ARMS", len(NEW), flush=True)


def bias(a):
    passed(a.o)
    many(a.jobs, bias_one, [(a.o, f"code_{n}") for n in NEW_BIAS])
    print("BIAS", len(NEW_BIAS), flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def edge(v, pairs):
    return "EDGE" if v[0] >= LINE and v[1] > 0 and sum(x > 0 for x in pairs) >= 5 else "NO EDGE" if v[2] < LINE else "CAN'T TELL"


def counts(word, fair):
    return "NO EDGE THAT COUNTS" if word == "EDGE" and fair != "EDGE" else word


def better(v):
    return "BETTER" if v[0] >= LINE and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < LINE else "CAN'T TELL"


def fairer(new, own, at):
    """The autoencoder's better code of the two, pair by pair, chosen on all the 272 people; higher is better."""
    pick = new[:, 0, at] >= own[:, 0, at]
    return np.where(pick[:, None, None], new, own), pick


def result(a):
    O, A = a.o, a.adni
    passed(O)
    draws, out = {}, {"gate": json.loads((O / "gate.json").read_text()), "questions": {}, "described": {}, "arms": {}, "checks": {}}
    reading = lambda folder, blocks: np.stack([1 - np.load(folder / f"parts/{b}.npz")["unread"] for b in blocks])
    left = lambda folder, blocks, key: np.stack([np.load(folder / f"{b}_0_side.npz")[key] for b in blocks])
    each = lambda form, k: [f"{form}{k}{s}" for s in SEEDS]
    old6, new6 = A / "stage406", O
    sets = {"reading": ({f"{t}; {w}": (old6, each(f"{f}_", k)) for f, t in (("p8", "8 mm uncut"), ("last", "last layer uncut"), ("code", "own codes")) for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"))}
                        | {f"{t}; {w}": (new6, each(f"code_{f}", k)) for f, t in FORMS.items() for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"))}
                        | {f"{t}; {w}": (new6, [f"code_{f}{r}" for r in REGIONS if r[0] == k]) for f, t in (("r1", "regions 8 mm, one set"), ("r32", "regions 8 mm, 32 a region")) for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"))})}
    sets["bias"] = {n: ((old6 / "bias_run/bias") if f == old6 else O / "bias_run/bias", b) for n, (f, b) in sets["reading"].items()
                    if (f == old6 and n.split(";")[0] in ("8 mm uncut", "own codes") and "untrained" not in n) or (f == O and all(x[5:] in NEW_BIAS for x in b))}
    sets["bias"]["8 mm uncut; untrained"] = (A / "stage408/bias", [f"start{s}" for s in SEEDS])
    price = None
    for test, g, keys in (("reading", R.weights_of_groups(), ("reading",)), ("bias", Q.groups(), ("bias", "usual"))):
        names, w = list(g), np.stack(list(g.values()), axis=1)
        draws[f"groups; {test}"] = np.array(names)
        for key in keys:
            for n, (folder, blocks) in sets[test].items():
                x = reading(folder, blocks) if test == "reading" else -left(folder, blocks, key)  # so that higher is better in both
                draws[f"{key}; {n}"] = x @ w
                if test == "bias":
                    p = left(folder, blocks, "price")
                    price = p[0] if price is None else price
                    if np.abs(p - price).max() > 1e-9:
                        raise SystemExit("R3 FAILS: the made-up studies differ between the sets")
    if not all(np.isfinite(x).all() for k, x in draws.items() if not k.startswith("groups")):
        raise SystemExit("R3 FAILS: not finite")
    was, wasb = (json.loads((A / f"stage406/{f}.json").read_text()) for f in ("result", "bias"))
    far = max(abs(p - q) for f, t in (("p8", "8 mm uncut"), ("code", "own codes")) for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"))
              for p, q in zip(draws[f"reading; {t}; {w}"][:, 0, draws["groups; reading"].tolist().index(MAIN)], was["arms"][f"{f}_{k}"]["copies"]))
    farb = max(abs(-p - q) for f, t in (("p8", "8 mm uncut"), ("code", "own codes")) for k, w in (("c", "contrastive"), ("a", "autoencoder")) for key in ("bias", "usual")
               for p, q in zip(draws[f"{key}; {t}; {w}"][:, 0, draws["groups; bias"].tolist().index(MAIN)], wasb["arms"][f"{f}_{k}_{key}"]["copies"]))
    out["checks"]["R4 stage 406's reported numbers from its pieces, largest distance (reading, bias)"] = [float(far), float(farb)]
    if max(far, farb) > 1e-9:
        raise SystemExit(f"R4 FAILS: stage 406's reported numbers do not come out of its pieces ({far:.1e}, {farb:.1e})")
    np.savez(O / "draws.npz", seeds=np.array(SEEDS), **draws)
    out["nothing adjusted"] = float(price[0] @ Q.groups()[MAIN])

    def compare(x, y, names):
        d = x - y
        at = names.index(MAIN)
        return {"by": V.ends(V.over_pairs(d[:, :, at])), "pairs": d[:, 0, at].tolist(), "groups": {n: V.ends(V.over_pairs(d[:, :, i])) for i, n in enumerate(names)}}

    for key in ("reading", "bias", "usual"):
        names = draws["groups; reading" if key == "reading" else "groups; bias"].tolist()
        at, get = names.index(MAIN), lambda n: draws[f"{key}; {n}"]
        c, au, own_c, own_a = get("8 mm squeezed; contrastive"), get("8 mm squeezed; autoencoder"), get("own codes; contrastive"), get("own codes; autoencoder")
        best, pick = fairer(au, own_a, at)
        q, fair, gain = compare(c, au, names), compare(c, best, names), compare(c, own_c, names)
        fair["word"] = edge(fair["by"], fair["pairs"])
        fair["the autoencoder's new code was the better one"] = pick.tolist()
        q["word alone"] = edge(q["by"], q["pairs"])
        q["word"] = counts(q["word alone"], fair["word"])
        gain["word"] = better(gain["by"])
        out["questions"][key] = {"1/2 new code, contrastive minus autoencoder": q, "fair: against the autoencoder's better code": fair, "3 contrastive's new code minus its own": gain}
        d = out["described"][key] = {}
        kinds = [n for n in dict.fromkeys(k.split("; ")[1] for k in draws if k.startswith(f"{key}; "))]
        for t in kinds:
            if f"{key}; {t}; autoencoder" in draws:
                x, y = get(f"{t}; contrastive"), get(f"{t}; autoencoder")
                n = len(y)  # one region autoencoder: seed 42 alone
                d[f"{t}: contrastive minus autoencoder" + (" (seed 42)" if n == 1 else "")] = compare(x[:n], y, names)
            for w in ("contrastive", "autoencoder"):
                if f"{key}; {t}; {w}" in draws and f"{key}; {t}; untrained" in draws:
                    x, y = get(f"{t}; {w}"), get(f"{t}; untrained")
                    n = min(len(x), len(y))
                    d[f"{t}: {w} minus untrained"] = compare(x[:n], y[:n], names)
        for t, u in (("8 mm squeezed", "8 mm uncut"), ("last layer squeezed", "last layer uncut")):
            if f"{key}; {u}; autoencoder" in draws:
                n, m = (V.over_pairs((get(f"{z}; contrastive") - get(f"{z}; autoencoder"))[:, :, at]) for z in (t, u))
                d[f"share of the uncut lead kept, {t}"] = {"by": V.ends(n / m) if (m > 0).all() else None, "pairs": []}
        for t in ("8 mm squeezed",):
            for w in ("contrastive", "autoencoder", "untrained"):
                d[f"{w}: {t} minus uncut"] = compare(get(f"{t}; {w}"), get(f"8 mm uncut; {w}"), names)
        d["autoencoder's new code minus its own"] = compare(au, own_a, names)
        sign = 1 if key == "reading" else -1
        for n in [k for k in draws if k.startswith(f"{key}; ")]:
            x = sign * draws[n]
            out["arms"][n] = {g: V.ends(V.over_pairs(x[:, :, i])) for i, g in enumerate(names)} | {"copies": x[:, 0, at].tolist()}
    share = {r: json.loads((O / f"held/{r}.json").read_text()) for r in [*SIX, *(f"r{r}" for r in REGIONS)]}
    out["spread the patterns hold (training people, others)"] = {f"{FORMS.get(f, 'regions, one set')}; {w}": np.mean([share[r][f] for r in runs], axis=(0, 1)).tolist()
        for f in ("s8", "sl", *(f"n{k}x" for k in OTHER)) for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained")) for runs in [[f"{k}{s}" for s in SEEDS]]} | {
        f"regions, one set; {w}": np.mean([share[f"r{r}"]["r1"] for r in REGIONS if r[0] == k], axis=(0, 1)).tolist() for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"))}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: "none" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [json.dumps(out["gate"]), json.dumps(out["checks"]), f"nothing adjusted {out['nothing adjusted']:.3f}. In every line above 0 is better: reads more, or leaves less bias.", ""]
    for part in ("questions", "described"):
        for key, rows in out[part].items():
            label = {"reading": "READING", "bias": "BIAS, gentler (decides)", "usual": "BIAS, usual (beside)"}[key]
            for n, v in rows.items():
                lines.append(f"{label}; {n}: {v.get('word', '')} {f3(v['by'])} pairs " + " ".join(f"{x:+.4f}" for x in v["pairs"]) + (f" (alone: {v['word alone']})" if "word alone" in v else ""))
                if part == "questions" or "minus autoencoder" in n:
                    lines.append("     " + "; ".join(f"{g} {f3(x)}" for g, x in v["groups"].items() if g != MAIN))
        lines.append("")
    lines += [f"{n}: {v[MAIN][0]:.3f} [{v[MAIN][1]:.3f}, {v[MAIN][2]:.3f}] copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for n, v in out["arms"].items()]
    lines += ["", "SPREAD HELD (training people, others)"] + [f"  {n}: {v[0]:.3f} {v[1]:.3f}" for n, v in out["spread the patterns hold (training people, others)"].items()]
    text = "\n".join(lines) + "\n"
    (O / "rule.txt").write_text(text)
    print(text + "RESULT", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("old", "squeeze", "arms", "bias", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"old": old, "squeeze": make, "arms": arms, "bias": bias, "result": result}[a.cmd](a)


if __name__ == "__main__":
    import code412  # so that workers load these functions by name

    code412.main()
