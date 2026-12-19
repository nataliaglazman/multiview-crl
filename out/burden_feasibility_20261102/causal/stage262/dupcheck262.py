"""Stage 262's check D (post hoc; definitions in causal/stage262/NOTES.md "Check D", written 18 Dec 17:05 before this
code): are near-duplicate rows behind E512's falling TwoNN curve?

  python dupcheck262.py check OUT.json --adni DIR       # cluster, CPU: aggregates only
  python dupcheck262.py read OUT.json [--summary TXT]   # PC

Run with PYTHONPATH=<stage262>:<stage244>:. Everything written is an aggregate: counts by cohort, shares, summaries of
correlations, TwoNN values. No row, pair or ID is written.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import score262 as X

S244, AP = X.S244, X.AP
CLOSE, VERY, FLOOR = 2.0, 10.0, 1e-12
REF_PAIRS, REF_SEED = 300, 262
BANK = "bank_n4_96"
NULL = (15, 0)
D3_SEED = 42


def pool_index(path, keep):
    """Each pool row's image (bank, split, row), in rows_of's order: kept val, kept test, then every extra row."""
    out = []
    with np.load(path) as d:
        for s in ("val", "test"):
            ids = d[f"ids_{s}"].astype(str)
            out += [("adni", s, int(i)) for i in np.where([x in keep for x in ids])[0]]
        out += [("extra", "train", i) for i in range(d["code_extra"].shape[1])]
    return out


class Images:
    def __init__(self, root, codes):
        self.arr = {}
        with np.load(codes) as d:
            for s in ("val", "test"):
                ids = np.load(root / BANK / f"{s}_ids.npy").astype(str)
                if not np.array_equal(ids, d[f"ids_{s}"].astype(str)):
                    raise SystemExit(f"{BANK}/{s}_ids.npy is not the codes' order")
                for k in ("t1", "flair"):
                    self.arr[("adni", s, k)] = np.load(root / BANK / f"{s}_{k}.npy", mmap_mode="r")
            n_extra = d["code_extra"].shape[1]
        for k in ("t1", "flair"):
            self.arr[("extra", "train", k)] = np.load(root / X.EXTRA / "bank" / f"train_{k}.npy", mmap_mode="r")
            if len(self.arr[("extra", "train", k)]) != n_extra:
                raise SystemExit(f"the extra bank's {k} has {len(self.arr[('extra', 'train', k)])} rows, codes {n_extra}")

    def get(self, where, k):
        bank, split, i = where
        return np.asarray(self.arr[(bank, split, k)][i])


def neighbours(m):
    """Each row's nearest neighbour and its first two distances (TwoNN's floor), from the full distance matrix."""
    dist = S244.distance_matrix(m)
    np.fill_diagonal(dist, np.inf)
    two = np.argpartition(dist, 1, axis=1)[:, :2]
    d = np.take_along_axis(dist, two, 1)
    order = np.argsort(d, 1, kind="stable")
    two, d = np.take_along_axis(two, order, 1), np.maximum(np.take_along_axis(d, order, 1), FLOOR)
    return two[:, 0], d[:, 0], d[:, 1]


def close_stats(m, labels):
    nn, r1, r2 = neighbours(m)
    lr = np.log(r2 / r1)
    close, very = r2 / r1 >= CLOSE, r2 / r1 >= VERY
    mutual = close & (nn[nn] == np.arange(len(nn)))
    labels = np.asarray(labels)
    per = {}
    for c in X.SOURCES:
        s = labels == c
        if s.any():
            per[c] = {"rows": int(s.sum()), "close": int((close & s).sum()), "very": int((very & s).sum()),
                      "mutual": int((mutual & s).sum()), "share": float(lr[close & s].sum() / lr.sum())}
    by = Counter("+".join(sorted({labels[i], labels[nn[i]]})) for i in np.where(close)[0])
    stats = {"n": int(len(m)), "close": int(close.sum()), "very": int(very.sum()), "mutual": int(mutual.sum()),
             "share": float(lr[close].sum() / lr.sum()), "T_all": float((len(m) - 1) / lr.sum()),
             "per_cohort": per, "close_by_cohorts": dict(sorted(by.items()))}
    return stats, nn, close


def pairs_of(nn, close):
    return {tuple(sorted((int(i), int(nn[i])))) for i in np.where(close)[0]}


def copies(images, index, labels):
    """D1: groups of byte-identical arrays among the pool rows; returns the counts and each row's two hashes."""
    hashes = {k: [hashlib.sha256(np.ascontiguousarray(images.get(w, k)).tobytes()).hexdigest() for w in index]
              for k in ("t1", "flair")}
    hashes["both"] = [a + b for a, b in zip(hashes["t1"], hashes["flair"])]
    out = {}
    for k, h in hashes.items():
        members = {}
        for i, x in enumerate(h):
            members.setdefault(x, []).append(i)
        groups = [g for g in members.values() if len(g) > 1]
        by = Counter("+".join(sorted({labels[i] for i in g})) for g in groups)
        out[k] = {"groups": len(groups), "rows": int(sum(len(g) for g in groups)), "by_cohorts": dict(sorted(by.items()))}
    return out, hashes


def corr(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    keep = (a != 0) | (b != 0)
    a, b = a[keep] - a[keep].mean(), b[keep] - b[keep].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def summary(v):
    v = np.asarray(v, dtype=float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}


def images_check(images, index, pairs, nn):
    """D3: the close pairs' image correlations against 300 random rows and their nearest neighbours."""
    rng = np.random.default_rng(REF_SEED)
    ref = [(int(i), int(nn[i])) for i in rng.choice(len(index), min(REF_PAIRS, len(index)), replace=False)]
    out = {}
    for name, ps in (("close", sorted(pairs)), ("random", ref)):
        c = {k: [corr(images.get(index[a], k), images.get(index[b], k)) for a, b in ps] for k in ("t1", "flair")}
        out[name] = {k: summary(v) for k, v in c.items()}
        out[name]["t1_values"] = c["t1"]  # kept only to compare below; removed before writing
    p95 = out["random"]["t1"].get("p95", np.inf)
    out["close_above_random_p95"] = int(sum(v > p95 for v in out["close"]["t1_values"]))
    out["close_t1_at_least_.999"] = int(sum(v >= 0.999 for v in out["close"]["t1_values"]))
    for name in ("close", "random"):
        del out[name]["t1_values"]
    return out


def components(n, edges):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def copy_edges(hashes):
    edges = []
    for k in ("t1", "flair"):
        first = {}
        for i, x in enumerate(hashes[k]):
            if x in first:
                edges.append((first[x], i))
            else:
                first[x] = i
    return edges


def reduced(m, nn, close, hashes):
    """D4: keep the first row of each group linked by closeness or a shared hash; the stage's T(n) on what is left."""
    edges = [(int(i), int(nn[i])) for i in np.where(close)[0]] + copy_edges(hashes)
    root = components(len(m), edges)
    kept = np.where(root == np.arange(len(m)))[0]
    mr = m[kept]
    dist = S244.distance_matrix(mr)
    every = np.arange(len(mr))
    t = {str(n): X.t_at(dist, every, n) for n in X.CURVE_N}
    t["all"] = S244.twonn_rows(dist, every)
    return {"removed": int(len(m) - len(kept)), "n": int(len(kept)), "T": t, "G": t["all"] - t[str(X.G_FROM)]}


def null(score):
    w = score["worlds"]
    out = {}
    for f in X.FAMILIES:
        m, _ = X.matched(*X.world_views(f, NULL[0], NULL[1], w["n_fit"] + w["n_read"], w["nu"], w["r"][f]),
                         w["nu"], w["n_fit"])
        _, r1, r2 = neighbours(m[w["n_fit"]:])
        out[f] = {"close": int((r2 / r1 >= CLOSE).sum()), "very": int((r2 / r1 >= VERY).sum())}
    return out


def check(out, adni):
    root, path = Path(adni), Path(out)
    if path.exists():
        raise SystemExit(f"{out} exists: refused")
    keep = AP.same_visit_subjects(root / X.MANIFEST, root / X.ANCHORS)
    labels_extra = X.sources_of(root / X.EXTRA)
    score = json.loads((root / "stage262" / "score.json").read_text())
    first = root / X.CODES.format(X.SEEDS[0])
    index = pool_index(first, keep)
    images = Images(root, first)
    result = {"keep": len(keep), "null": null(score), "d2": {}, "d4": {}}
    print(f"null worlds (D {NULL[0]}, world {NULL[1]}): {result['null']}", flush=True)
    pair_sets, per_seed = {}, {}
    for s in X.SEEDS:
        x, counts = X.rows_of(root / X.CODES.format(s), keep, extra=True)
        if pool_index(root / X.CODES.format(s), keep) != index:
            raise SystemExit(f"seed {s}: the pool's rows are not seed {X.SEEDS[0]}'s")
        labels = ["ADNI"] * (counts["val"] + counts["test"]) + labels_extra
        m, _ = X.m_e(x, counts["train"])
        m = m[counts["train"]:]
        if len(m) != len(index):
            raise SystemExit(f"seed {s}: {len(m)} pool rows for {len(index)} images")
        stats, nn, close = close_stats(m, labels)
        result["d2"][str(s)] = stats
        pair_sets[s] = pairs_of(nn, close)
        per_seed[s] = (m, nn, close, labels)
        print(f"seed {s}: close rows {stats['close']} (r2/r1 >= 10: {stats['very']}; mutual {stats['mutual']}), "
              f"{100 * stats['share']:.1f}% of TwoNN's sum; T(all) {stats['T_all']:.2f}; "
              f"by cohort {json.dumps({c: v['close'] for c, v in stats['per_cohort'].items()})}", flush=True)
    result["shared_pairs"] = len(set.intersection(*pair_sets.values()))
    labels = per_seed[X.SEEDS[0]][3]
    result["d1"], hashes = copies(images, index, labels)
    print(f"exact copies: {json.dumps(result['d1'])}", flush=True)
    m, nn, close, _ = per_seed[D3_SEED]
    result["d3"] = images_check(images, index, pair_sets[D3_SEED], nn)
    print(f"images (seed {D3_SEED}): {json.dumps(result['d3'])}", flush=True)
    for s, (m, nn, close, _) in per_seed.items():
        result["d4"][str(s)] = reduced(m, nn, close, hashes)
        r = result["d4"][str(s)]
        print(f"seed {s} without them: removed {r['removed']}, T " +
              ", ".join(f"{k} {v:.2f}" for k, v in r["T"].items()) + f"; G_D {r['G']:+.2f}", flush=True)
    result["full"] = {str(s): score["e512"][str(s)]["T"] for s in X.SEEDS}
    path.write_text(json.dumps(result, indent=1))
    print(f"CHECK D {out}", flush=True)


def reading(res):
    g = float(np.median([v["G"] for v in res["d4"].values()]))
    close, random = res["d3"]["close"]["t1"], res["d3"]["random"]["t1"]
    images = close.get("n", 0) > 0 and close["median"] > random["p95"]
    held = (g >= 0) + images
    word = {2: "near-duplicates explain the fall", 1: "partly", 0: "not near-duplicates"}[held]
    return {"G_D": g, "curve": g >= 0, "images": bool(images), "word": word}


def read(path, summary_path=None):
    res = json.loads(Path(path).read_text())
    v = reading(res)
    med = lambda get: float(np.median([get(r) for r in res["d2"].values()]))  # noqa: E731
    lines = ["Stage 262, check D: are near-duplicate rows behind E512's falling TwoNN curve? (post hoc; definitions in "
             "causal/stage262/NOTES.md \"Check D\")", ""]
    for k, d in res["d1"].items():
        lines.append(f"D1 exact copies ({k}): {d['groups']} groups, {d['rows']} rows" +
                     (f"; by cohorts {d['by_cohorts']}" if d["groups"] else ""))
    lines.append(f"D2 close rows (r2/r1 >= {CLOSE:g}), seeds' median: {med(lambda r: r['close']):.0f} of "
                 f"{res['d2'][str(X.SEEDS[0])]['n']} (>= {VERY:g}: {med(lambda r: r['very']):.0f}; mutual "
                 f"{med(lambda r: r['mutual']):.0f}), {100 * med(lambda r: r['share']):.1f}% of TwoNN's sum; "
                 f"no-duplicate worlds: " + ", ".join(f"{f} {n['close']} ({n['very']})" for f, n in res["null"].items()))
    for s, r in res["d2"].items():
        lines.append(f"   seed {s}: {r['close']} close ({r['very']} at >= {VERY:g}); per cohort "
                     + ", ".join(f"{c} {x['close']}/{x['rows']}" for c, x in r["per_cohort"].items())
                     + f"; pairs by cohorts {r['close_by_cohorts']}")
    lines.append(f"   close pairs found in all three seeds: {res['shared_pairs']}")
    d3 = res["d3"]
    for name in ("close", "random"):
        for k in ("t1", "flair"):
            x = d3[name][k]
            lines.append(f"D3 {name} pairs, {k}: " + ("none" if not x.get("n") else
                         f"n {x['n']}, median {x['median']:.4f} [{x['min']:.4f}, {x['max']:.4f}], 5-95% "
                         f"[{x['p05']:.4f}, {x['p95']:.4f}]"))
    lines.append(f"   close pairs above the random pairs' 95th percentile (T1): {d3['close_above_random_p95']}; at "
                 f"T1 correlation >= .999: {d3['close_t1_at_least_.999']}")
    for s, r in res["d4"].items():
        full = res["full"][s]
        lines.append(f"D4 seed {s}: removed {r['removed']} ({r['n']} left): T " +
                     ", ".join(f"{k} {x:.2f}" for k, x in r["T"].items()) + f"; G_D {r['G']:+.2f} (all rows: T " +
                     ", ".join(f"{k} {x:.2f}" for k, x in full.items()) + ")")
    lines += ["", f"READING: {v['word'].upper()} (G_D median {v['G_D']:+.2f} {'>=' if v['curve'] else '<'} 0; close "
              f"pairs' T1 correlation {'above' if v['images'] else 'not above'} the random pairs' 95th percentile)"]
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("out")
    c.add_argument("--adni", required=True)
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "check":
        check(a.out, a.adni)
    else:
        read(a.out, a.summary)


if __name__ == "__main__":
    main()
