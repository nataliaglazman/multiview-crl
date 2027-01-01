"""Stage 305: do the three seeds learn the same code in each parcel? (plan: causal/stage305/NOTES.md, 22 Dec, written before
any score of this stage; described, no rule, no training)

    python agree305.py measure OUT.json ADNI                # cluster, CPU, after "SCORING DONE": aggregates only
    python agree305.py table OUT.json [--summary TXT]       # PC

Stage 236's split of stage 184's agreement a, whose functions are used unchanged (seed_stability.py, daf32adad324), on the
431 people no run trained on: a seed's code predicts another seed's in the same scan (a_new) and in the other scan (s), and
its own code in the other scan (w), by K' over five folds of those people. Each target is first turned to its top 20
principal components, fitted on the training people. Beside a: agreement by component, and weighted by variance.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import score305 as P
import seed_stability as S

TOP = 20
KINDS = ("a_new", "s", "w")
SETS = ("all", "val", "test")
C20 = "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz"
CHECK = {  # stage 236's score.json: stage 131's 20-unit code in raw units, medians
    "all": {"a_new": 0.658262, "s": 0.565616, "w": 0.736744},
    "val": {"a_new": 0.654646, "s": 0.562200, "w": 0.730402},
    "test": {"a_new": 0.626476, "s": 0.518983, "w": 0.708289}}
TOL = 0.002
REFS = {"C32": "whole brain, 32 units (stage 288)", "C512": "whole brain, 512 units (R_stop)", "joined": "the 16 blocks joined, 512 units"}


# --- the codes (cluster) ---------------------------------------------------------------------------------------------


def files(adni):
    """name -> {seed: export}. "ER" and "U" are the 16 blocks side by side, trained and untrained (score305's join)."""
    import score288 as W

    adni = Path(adni)
    stops = W.stops_of(W.curves_of(adni))
    joined = adni / "stage305" / "joined"
    return {"ER": {s: joined / f"{P.ER}_s{s}.npz" for s in P.SEEDS}, "U": {s: joined / f"{P.FLOOR}_s{s}.npz" for s in P.SEEDS},
            "C32": {s: W.ckpt_export(adni, 32, s, stops[f"32_{s}"]) for s in P.SEEDS},
            "C512": {s: adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000) for s in P.SEEDS},
            "C20": {s: adni / C20.format(s=s) for s in P.SEEDS}}


def load(paths):
    """name -> {seed: (views, people, units)}, training people first, then validation and test; and the three counts.
    Only the regional codes may lack a seed (gate T); every code must hold the same people in the same order."""
    codes, ids, missing = {}, None, []
    for name, seeds in paths.items():
        codes[name] = {}
        for s, path in seeds.items():
            if name in ("ER", "U") and not path.exists():
                missing.append(f"{name} s{s}")
                continue
            code, theirs, _ = P.export_of(path)
            ids = ids or theirs
            if any(not np.array_equal(theirs[x], ids[x]) for x in P.SPLITS):
                raise SystemExit(f"{path}: other people, or another order")
            whole = np.concatenate([code[x] for x in P.SPLITS], axis=1).astype(np.float64)
            if whole.shape[0] != 2 or not np.isfinite(whole).all():
                raise SystemExit(f"{path}: expected two scans of finite codes, got {whole.shape}")
            codes[name][s] = whole
    if len(codes["ER"]) < 2 or set(codes["ER"]) != set(codes["U"]):
        raise SystemExit(f"fewer than two whole seeds, or a seed without its untrained code: missing {missing}")
    return codes, tuple(len(ids[x]) for x in P.SPLITS), missing


# --- the measure (cluster) -------------------------------------------------------------------------------------------


def components(code, n_train, k=TOP):
    """Each scan's top k principal components for everyone (stage 184's reduce, fitted on the training people) and their
    shares of the training people's variance over all standardized units."""
    fit = np.arange(n_train)
    out = S.reduce(code, fit, min(k, code.shape[2]))
    varying = (code[:, :n_train].std(1) > 1e-8).sum(1)
    return out, out[:, :n_train].var(1) / varying[:, None]


def stat(values):
    return {"median": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def agreement(seeds, counts, raw=False):
    """One code's a_new, s and w. seeds: {seed: (2, people, units)}. raw: the target's own units in place of components."""
    n_train, n_val, n_test = counts
    new = slice(n_train, None)
    sets = {"all": slice(None), "val": slice(0, n_val), "test": slice(n_val, n_val + n_test)}
    folds = S.fold_list(n_val + n_test)
    turned = {s: (x, None) if raw else components(x, n_train) for s, x in seeds.items()}
    pairs = {kind: {} for kind in KINDS}
    for i, x in seeds.items():
        for v in range(2):
            plan = [("a_new", j, v) for j in seeds if j != i] + [("w" if j == i else "s", j, 1 - v) for j in seeds]
            fits = S.cross_fit(x[v, new], [turned[j][0][u, new] for _, j, u in plan], folds)
            for (kind, j, u), (y, pred) in zip(plan, fits):
                r2 = 1 - ((y - pred["kernel"]) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
                row = {f"a_{name}": S.scores(y[rows], pred["kernel"][rows])["a"] for name, rows in sets.items()}
                row["a_ridge"] = S.scores(y, pred["linear"])["a"]
                row["components"] = r2
                if not raw:
                    share = turned[j][1][u]
                    row["weighted"] = float((r2 * share).sum() / share.sum())
                pairs[kind].setdefault((i, j), []).append(row)
    out = {"units": int(next(iter(seeds.values())).shape[2]), "seeds": list(seeds)}
    for kind, cells in pairs.items():
        mean = [{k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]} for rows in cells.values()]  # the two scans averaged
        out[kind] = {k: stat([m[k] for m in mean]) for k in mean[0] if k != "components"}
        out[kind]["components"] = np.median([m["components"] for m in mean], axis=0).tolist()
    if not raw:
        out["share"] = np.median([share for _, share in turned.values()], axis=(0, 1)).tolist()
    return out


def measure(out, adni):
    codes, counts, missing = load(files(adni))
    result = {"people": dict(zip(P.SPLITS, counts)), "missing": missing, "top": TOP, "blocks": {}, "untrained": {}, "refs": {}}
    print(f"people {result['people']}; missing {missing or 'nothing'}", flush=True)
    t = time.time()
    result["check"] = agreement(codes["C20"], counts, raw=True)
    print("check, stage 131's 20 units: " + ", ".join(f"{k} {result['check'][k]['a_all']['median']:.6f}" for k in KINDS), flush=True)
    for g, name in enumerate(P.PARCELS):
        cut = slice(g * P.UNITS, (g + 1) * P.UNITS)
        for key, arm in (("blocks", "ER"), ("untrained", "U")):
            result[key][name] = agreement({s: x[:, :, cut] for s, x in codes[arm].items()}, counts)
        print(f"{name}: a_new {result['blocks'][name]['a_new']['a_all']['median']:.3f}, untrained "
              f"{result['untrained'][name]['a_new']['a_all']['median']:.3f} ({time.time() - t:.0f} s)", flush=True)
    for name, arm in (("C32", "C32"), ("C512", "C512"), ("joined", "ER")):
        result["refs"][name] = agreement(codes[arm], counts)
        print(f"{name}: a_new {result['refs'][name]['a_new']['a_all']['median']:.3f} ({time.time() - t:.0f} s)", flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    print("MEASURED", out, flush=True)


# --- the table (PC) --------------------------------------------------------------------------------------------------


def check(r):
    """The largest gap to stage 236's nine medians."""
    return max(abs(r["check"][k][f"a_{x}"]["median"] - CHECK[x][k]) for x in SETS for k in KINDS)


def table(path, summary=None):
    r = json.loads(Path(path).read_text())
    people, gap = r["people"], check(r)
    lines = ["== Stage 305: do the three seeds learn the same code in each parcel? (described, no rule; plan in NOTES.md)",
             f"people: {people['val'] + people['test']} not trained on ({people['val']} validation, {people['test']} test); missing: "
             + (", ".join(r["missing"]) or "nothing"),
             f"check, stage 236's nine values for the 20-unit code within {TOL}: {'passes' if gap <= TOL else 'FAILS'} (largest gap {gap:.6f})"]
    if gap > TOL:
        lines.append("NOT READ: the check fails")
    else:
        def med(x, kind, key="a_all"):
            return x[kind][key]["median"]

        def row(label, x, floor=None):
            a = x["a_new"]["a_all"]
            text = (f"  {label:36s}{a['median']:.3f} ({a['min']:.3f}-{a['max']:.3f}){med(x, 's'):8.3f}{med(x, 'w'):8.3f}"
                    f"{med(x, 'a_new') - med(x, 's'):+9.3f}{med(x, 'a_new', 'weighted'):10.3f}{med(x, 's', 'weighted'):8.3f}"
                    f"{med(x, 'a_new', 'a_val'):9.3f}{med(x, 'a_new', 'a_test'):8.3f}")
            return text + ("" if floor is None else "  |" + "".join(f"{med(floor, k):8.3f}" for k in KINDS) + f"{med(floor, 'a_new', 'weighted'):10.3f}")

        lines += [f"a on each target's top {r['top']} components (every component once): medians over the ordered seed pairs, the two scans averaged",
                  f"  {'':36s}{'another seed,':>21s}{'other':>8s}{'own':>8s}{'one scan':>9s}{'by variance':>18s}{'val':>9s}{'test':>8s}  |  untrained",
                  f"  {'':36s}{'same scan (range)':>21s}{'scan':>8s}{'scan':>8s}{'only':>9s}{'same':>10s}{'other':>8s}{'same':>9s}{'same':>8s}"
                  f"  |{'same':>8s}{'other':>8s}{'own':>8s}{'by var.':>10s}"]
        blocks, floor = r["blocks"], r["untrained"]
        lines += [row(g, blocks[g], floor[g]) for g in P.PARCELS]
        a = {g: med(blocks[g], "a_new") for g in P.PARCELS}
        f = {g: med(floor[g], "a_new") for g in P.PARCELS}
        cols = [("a_new", "a_all"), ("s", "a_all"), ("w", "a_all"), ("a_new", "weighted"), ("s", "weighted"), ("a_new", "a_val"), ("a_new", "a_test")]
        lines.append("  the 16 blocks, median: " + ", ".join(
            f"{name} {np.median([med(blocks[g], *c) for g in P.PARCELS]):.3f}" for name, c in zip(
                ("same scan", "other scan", "own other scan", "same by variance", "other by variance", "validation", "test"), cols)))
        lines.append("  untrained blocks, median: " + ", ".join(
            f"{name} {np.median([med(floor[g], *c) for g in P.PARCELS]):.3f}" for name, c in zip(
                ("same scan", "other scan", "own other scan", "same by variance", "other by variance", "validation", "test"), cols)))
        lines.append("  (no choice was made on the validation people for the untrained blocks: their gap between validation and test is the measure's)")
        low, high = min(a, key=a.get), max(a, key=a.get)
        c32 = med(r["refs"]["C32"], "a_new")
        lines.append(f"  lowest {low} {a[low]:.3f}, highest {high} {a[high]:.3f}; above untrained in {sum(a[g] > f[g] for g in a)} of 16; "
                     f"below the whole-brain 32-unit code ({c32:.3f}) in {sum(v < c32 for v in a.values())} of 16")
        lines += [row(REFS[k], x) for k, x in r["refs"].items()]
        lines.append("agreement by component, another seed, same scan (R2 of components 1, 2, ...; under it each one's share of variance, %)")
        for label, xs in (("16 blocks, median", list(blocks.values())), ("untrained blocks", list(floor.values())),
                          *((REFS[k].split(" (")[0], [r["refs"][k]]) for k in ("C32", "C512"))):
            lines.append(f"  {label:26s}" + " ".join(f"{v:5.2f}" for v in np.median([x["a_new"]["components"] for x in xs], axis=0)))
            lines.append(f"  {'':26s}" + " ".join(f"{100 * v:5.1f}" for v in np.median([x["share"] for x in xs], axis=0)))
        lines.append("limit: ADNI has no per-parcel code from C's network, so this cannot say whether E is less stable than C there")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return gap <= TOL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("measure", "table"))
    p.add_argument("paths", nargs="+")
    p.add_argument("--summary")
    a = p.parse_args()
    if a.what == "measure":
        measure(*a.paths)
    else:
        table(a.paths[0], a.summary)


if __name__ == "__main__":
    main()
