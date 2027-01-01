"""Stage 435. Reuse the fixed readers, folds, weights, and paired draws of stage 418."""
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = {"side": "both scans", "T1": "T1 alone", "FLAIR": "FLAIR alone"}
BASE = {"C": ("q", "contrastive + task"), "A": ("r", "autoencoder + task")}
THIRDS = ("strong", "middle", "faint")
PAIRS = ("MR", "MC", "MA", "RA", "RC", "CA")


def summary(x):
    """x holds three paired seeds, each with the point and 1000 draws of people."""
    from levels_real418 import drawn
    from read406 import ends

    if x.shape != (3, 1001) or not np.isfinite(x).all():
        raise ValueError("invalid draws")
    values = ends(drawn(x))
    return dict(mean=values[0], lo=values[1], hi=values[2], seeds=x[:, 0].tolist())


def weights():
    import all371 as X
    import aside418

    groups = json.loads(Path(aside418.__file__).with_name("groups419.json").read_text())["groups"]
    m = np.stack([np.isin(X.NAMES, groups[k]) for k in THIRDS])
    if m.shape != (3, 253) or not (m.sum(1) == 64).all() or m.sum(0).max() != 1:
        raise ValueError("unexpected groups")
    return X.weights(X.COUNTS), dict(zip(THIRDS, m))


def read(folder, name, view, main, groups, price):
    x = 1 - np.load(folder / f"reads/{name}_{view}.npy")
    if x.shape != (1001, 516) or not np.isfinite(x).all():
        raise ValueError("invalid reading")
    own = x[:, 253:506]
    z = {k: own[:, mask].mean(1) for k, mask in groups.items()}
    z.update(R2=x[:, :253] @ main, own=own @ main, own192=own[:, np.logical_or.reduce(list(groups.values()))].mean(1))
    with np.load(folder / f"bias/{name}_0_{view}.npz") as d:
        np.testing.assert_allclose(d["price"], price, rtol=0, atol=1e-9)
        z.update(bias=d["usual"] @ main, gentler=d["bias"] @ main)
    return z


def across(folder, prefix, view, *args):
    rows = [read(folder, f"{prefix}{s}", view, *args) for s in SEEDS]
    return {k: np.stack([z[k] for z in rows]) for k in rows[0]}


def baseline(old, args):
    ref = json.loads((old / "result.json").read_text())
    out = {}
    for view, label in VIEWS.items():
        out[view] = {}
        for tag, (prefix, title) in BASE.items():
            rows = across(old, prefix, view, *args)
            out[view][tag] = rows
            for k in ("R2", "own", "faint", "bias", "gentler"):
                np.testing.assert_allclose(rows[k][:, 0], ref[f"{label}, {title}"][k], atol=1e-10, rtol=0)
        for k in ("R2", "own", "faint", "bias", "gentler"):
            d = summary(out[view]["C"][k] - out[view]["A"][k])
            expected = ref[f"{label}, contrastive + task minus autoencoder + task"][k]
            np.testing.assert_allclose([d[t] for t in ("mean", "lo", "hi")], expected, atol=1e-10, rtol=0)
    print("BASELINES AND PAIRED INTERVALS REPRODUCED", flush=True)
    return out


def compare(arms):
    result = {a: {k: summary(x) for k, x in z.items()} for a, z in arms.items()}
    for a, b in PAIRS:
        diff = {k: arms[a][k] - arms[b][k] for k in arms[a]}
        diff["faint_minus_strong"] = diff["faint"] - diff["strong"]
        result[a+b] = {k: summary(x) for k, x in diff.items()}
    return result


def evaluate(d, spread):
    increasing = {}
    for key in ("MA", "MR"):
        z = d[key]
        increasing[key] = (z["strong"]["mean"] < z["middle"]["mean"] < z["faint"]["mean"]
                           and z["faint_minus_strong"]["lo"] > 0)
    checks = {
        "grouping": all(x < y for x, y in zip(spread["M"], spread["R"])),
        "faint_target": d["M"]["faint"]["mean"] >= .116,
        "above_random": d["MR"]["faint"]["lo"] > 0,
        "above_contrastive": d["MC"]["faint"]["lo"] > 0,
        "above_autoencoder": d["MA"]["faint"]["mean"] >= .020 and d["MA"]["faint"]["lo"] > 0,
    }
    checks["primary"] = all(checks.values())
    checks["strong_preserved"] = d["MC"]["strong"]["mean"] >= -.010
    checks["usual_bias_lower"] = all(d[k]["bias"]["hi"] < 0 for k in ("MR", "MC"))
    checks["fix"] = all(checks.values())
    checks["increasing_vs_autoencoder"] = increasing["MA"]
    checks["increasing_vs_random"] = increasing["MR"]
    return checks


def run(A):
    import levels_real418 as J
    import read384 as Q
    import three418
    from joblib import Parallel, delayed

    old, root = A / "stage418three", A / "stage435"
    O = root / "score"
    for sub in ("local", "reads", "bias"):
        (O / sub).mkdir(parents=True, exist_ok=True)
    for name in ("own.npz", "people.npz"):
        target, source = O / "local" / name, (old / "local" / name).resolve(strict=True)
        if not target.exists():
            target.symlink_to(source)
        if target.resolve() != source:
            raise ValueError("different measurement sources")
    p = Q.people_of(O, "all")
    ids = np.load(A / "stage384/ids.npy").astype(str)
    if len(np.unique(ids)) != 1552 or len(p.rows) != 982 or p.held.sum() != 272:
        raise ValueError("population differs")
    if not np.array_equal(p.held, p.rows >= 1121):
        raise ValueError("unexpected scoring split")
    with np.load(A / "stage384/bias/Rc_0_side.npz") as z:
        args = (*weights(), z["price"])
    data = baseline(old, args)
    spreads = {"M": [], "R": []}
    nets = []
    for a in ("M", "R"):
        for s in SEEDS:
            n = f"{a}{s}"
            if not (root / f"DONE_{n}").is_file():
                raise ValueError("incomplete runs")
            file = root / f"exports/{n}.npz"
            with np.load(file) as z:
                meta = json.loads(str(z["meta"]))
                if meta["step"] != 20000 or f"_four435{a}_" not in meta["run"] or not meta["run"].endswith(f"_s{s}"):
                    raise ValueError("wrong arm, seed or checkpoint")
            code, who = Q.code_file(file)
            if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, 1552, 512):
                raise ValueError("wrong subject order or code shape")
            # Upper-case M is deliberate. The legacy reader reserves lower-case m for one-view inputs.
            J.save(O, n, list(code), p)
            curve = json.loads((root / f"curves/{n}.json").read_text())
            spreads[a].append(float(np.mean([r["spread4"] for r in curve["losses"]])))
            nets.append(n)
    Parallel(n_jobs=12)(delayed(three418.one)(O, n, view, bias)
                        for bias in (True, False) for n in nets for view in VIEWS)
    for view in VIEWS:
        for a in ("M", "R"):
            data[view][a] = across(O, a, view, *args)
    scores = {view: compare(v) for view, v in data.items()}
    checks = evaluate(scores["side"], spreads)
    out = {"seeds": SEEDS, "spread": spreads, "checks": checks, "scores": scores}
    tmp = root / "summary.tmp"
    tmp.write_text(json.dumps(out, allow_nan=False, indent=1) + "\n")
    tmp.replace(root / "summary.json")
    print("SCORING DONE", checks, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
