"""Stage 262's check B (post hoc; definitions in causal/stage262/NOTES.md "Check B", written 18 Dec 17:29 before this
code): do ADNI's bank people hold near-twins (training included), and did the held-out pairs lower stage 244's
held-out width?

  python bank262.py check OUT.json --adni DIR       # cluster, CPU: aggregates only
  python bank262.py read OUT.json [--summary TXT]   # PC

Run with PYTHONPATH=<stage262>:<stage244>:. Everything written is a count by location, a summary of correlations or a
TwoNN value. No person, pair or ID is written.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import dupcheck262 as D
import score262 as X

S244, AP = X.S244, X.AP
SPLITS = ("train", "val", "test")
C_WIDTHS = (32, 64, 128, 512, 1024)
CITED = (128, 512, 1024)  # the widths finding 9 cites
C_PATH = "stage150/c{u}/exports/adni_n4_96_codebatch_predict1_c{u}_20k_j3_s{s}.npz"
STAGE244 = "2mm_c{u}_s{s}"
MARGIN = 2.0
GATE_TOL = 1e-6
REF_PAIRS, REF_SEED = 300, 262


def codes():
    """(network label, seed, path under adni/) for every code the check reads."""
    out = [(f"c{u}", s, C_PATH.format(u=u, s=s)) for u in C_WIDTHS for s in X.SEEDS]
    return out + [("E512", s, X.CODES.format(s)) for s in X.SEEDS]


def bank_m(path, keep):
    """m for all bank people (train, val, test in file order), each view standardized on the kept training people;
    each person's split and whether they are kept."""
    with np.load(path) as d:
        parts = [np.asarray(d[f"code_{s}"], dtype=np.float64) for s in SPLITS]
        ids = [d[f"ids_{s}"].astype(str) for s in SPLITS]
    where = np.concatenate([[s] * len(i) for s, i in zip(SPLITS, ids)])
    kept = np.concatenate([[x in keep for x in i] for i in ids])
    x = np.concatenate(parts, axis=1)
    _, std = X.standardize(parts[0][:, kept[: len(ids[0])]], x)
    return (std[0] + std[1]) / 2, where, kept, np.concatenate(ids)


def location(a, b, where):
    side = lambda i: "train" if where[i] == "train" else "held-out"  # noqa: E731
    return "–".join(sorted((side(a), side(b)), key=lambda s: s != "train"))


def held_out(m, where, kept):
    """B3: stage 244's t_m on the kept held-out people, and again after keeping the first of each close group."""
    rows = np.where((where != "train") & kept)[0]
    mh = m[rows]
    dist = S244.distance_matrix(mh)
    full = S244.twonn_rows(dist, np.arange(len(mh)))
    nn, r1, r2 = D.neighbours(mh)
    close = r2 / r1 >= D.CLOSE
    root = D.components(len(mh), [(int(i), int(nn[i])) for i in np.where(close)[0]])
    left = np.where(root == np.arange(len(mh)))[0]
    reduced = S244.twonn_rows(S244.distance_matrix(mh[left]), np.arange(len(left)))
    return {"n": int(len(mh)), "close": int(close.sum()), "removed": int(len(mh) - len(left)), "t_m": full,
            "t_m_without": reduced}


def one(path, keep):
    m, where, kept, ids = bank_m(path, keep)
    nn, r1, r2 = D.neighbours(m)
    close = np.where(r2 / r1 >= D.CLOSE)[0]
    pairs = {tuple(sorted((int(i), int(nn[i])))) for i in close}
    stats = {"people": int(len(m)), "close": int(len(close)), "pairs": len(pairs),
             "by_location": dict(sorted(Counter(location(a, b, where) for a, b in pairs).items())),
             "held_out": held_out(m, where, kept)}
    return stats, pairs, where, ids, nn


def images_check(root, pairs, ids_all, where, nn_ref):
    """B2: image correlations of the given pairs against 300 random bank people and their nearest neighbour."""
    arr = {(s, k): np.load(root / D.BANK / f"{s}_{k}.npy", mmap_mode="r") for s in SPLITS for k in ("t1", "flair")}
    start = {s: int(np.argmax(where == s)) for s in SPLITS}
    for s in SPLITS:
        bank_ids = np.load(root / D.BANK / f"{s}_ids.npy").astype(str)
        if not np.array_equal(bank_ids, ids_all[where == s]):
            raise SystemExit(f"{D.BANK}/{s}_ids.npy is not the codes' order")

    def image(i, k):
        return np.asarray(arr[(where[i], k)][i - start[where[i]]])

    rng = np.random.default_rng(REF_SEED)
    ref = [(int(i), int(nn_ref[i])) for i in rng.choice(len(where), REF_PAIRS, replace=False)]
    out = {}
    for name, ps in (("pairs", sorted(pairs)), ("random", ref)):
        c = {k: [D.corr(image(a, k), image(b, k)) for a, b in ps] for k in ("t1", "flair")}
        out[name] = {k: D.summary(v) for k, v in c.items()}
        if name == "pairs":
            t1 = c["t1"]
    p95 = out["random"]["t1"]["p95"]
    out["pairs_above_random_p95"] = int(sum(v > p95 for v in t1))
    out["pairs_t1_at_least_.999"] = int(sum(v >= 0.999 for v in t1))
    return out


def check(out, adni):
    root, path = Path(adni), Path(out)
    if path.exists():
        raise SystemExit(f"{out} exists: refused")
    keep = AP.same_visit_subjects(root / X.MANIFEST, root / X.ANCHORS)
    s244 = json.loads((root / "stage244" / "score.json").read_text())["codes"]
    result = {"codes": {}, "gate": {}}
    shared, ref, ids0 = {}, None, None
    for net, s, rel in codes():
        stats, pairs, where, ids, nn = one(root / rel, keep)
        if ids0 is None:
            ids0 = ids
        elif not np.array_equal(ids, ids0):
            raise SystemExit(f"{rel}: the bank's people are not in the first code's order")
        result["codes"][f"{net}_s{s}"] = stats
        shared[net] = pairs if net not in shared else shared[net] & pairs
        if net == "E512" and s == X.SEEDS[0]:
            ref = (where, ids, nn)
        if net.startswith("c"):
            old = s244[STAGE244.format(u=net[1:], s=s)]["held"]["t_m"]
            result["gate"][f"{net}_s{s}"] = {"stage244": old, "here": stats["held_out"]["t_m"],
                                             "passes": abs(old - stats["held_out"]["t_m"]) <= GATE_TOL}
        h = stats["held_out"]
        print(f"{net} s{s}: {stats['pairs']} pairs {stats['by_location']}; held-out t_m {h['t_m']:.4f} -> "
              f"{h['t_m_without']:.4f} without {h['removed']} of {h['n']}", flush=True)
    where, ids, nn = ref
    result["shared"] = {net: dict(sorted(Counter(location(a, b, where) for a, b in p).items()))
                        for net, p in shared.items()}
    both = shared["c512"] | shared["E512"]
    result["shared_c512_or_E512"] = dict(sorted(Counter(location(a, b, where) for a, b in both).items()))
    result["shared_c512_and_E512"] = len(shared["c512"] & shared["E512"])
    print(f"pairs in all three seeds: {result['shared']}", flush=True)
    result["images"] = images_check(root, both, ids, where, nn)
    print(f"images: {json.dumps(result['images'])}", flush=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"CHECK B {out}", flush=True)


def rises(res):
    out = {}
    for u in C_WIDTHS:
        h = [res["codes"][f"c{u}_s{s}"]["held_out"] for s in X.SEEDS]
        before, after = float(np.median([x["t_m"] for x in h])), float(np.median([x["t_m_without"] for x in h]))
        out[u] = {"before": before, "after": after, "rise": after - before}
    return out


def reading(res):
    gate = all(g["passes"] for g in res["gate"].values())
    r = rises(res)
    up = [r[u]["rise"] >= MARGIN for u in CITED]
    width = "the pairs moved stage 244's width" if all(up) else "not moved" if not any(up) else "mixed"
    leak = res["shared_c512_or_E512"].get("train–held-out", 0)
    return {"gate": gate, "width": width if gate else "not read (the gate fails)",
            "leak": (f"training and held-out people share near-twins ({leak} pairs)" if leak else "none found")
            if gate else "not read (the gate fails)", "rises": r}


def read(path, summary_path=None):
    res = json.loads(Path(path).read_text())
    v = reading(res)
    bad = [k for k, g in res["gate"].items() if not g["passes"]]
    lines = ["Stage 262, check B: near-twins across ADNI's bank, and stage 244's held-out width without them (post hoc; "
             "definitions in causal/stage262/NOTES.md \"Check B\")", "",
             f"gate (15 held-out t_m reproduce stage 244's within {GATE_TOL:g}): "
             + ("passes" if v["gate"] else f"FAILS ({', '.join(bad)})"), ""]
    for net, loc in res["shared"].items():
        per = [res["codes"][f"{net}_s{s}"] for s in X.SEEDS]
        lines.append(f"B1 {net}: pairs per seed {[p['pairs'] for p in per]}; in all three seeds {loc or 'none'}")
    lines.append(f"   in all three seeds of c512 or of E512: {res['shared_c512_or_E512'] or 'none'}; in both networks: "
                 f"{res['shared_c512_and_E512']}")
    im = res["images"]
    for name in ("pairs", "random"):
        for k in ("t1", "flair"):
            x = im[name][k]
            lines.append(f"B2 {name}, {k}: " + ("none" if not x.get("n") else
                         f"n {x['n']}, median {x['median']:.4f} [{x['min']:.4f}, {x['max']:.4f}], 5-95% "
                         f"[{x['p05']:.4f}, {x['p95']:.4f}]"))
    lines.append(f"   pairs above the random pairs' 95th percentile (T1): {im['pairs_above_random_p95']}; at T1 "
                 f"correlation >= .999: {im['pairs_t1_at_least_.999']}")
    for u, r in v["rises"].items():
        h = [res["codes"][f"c{u}_s{s}"]["held_out"] for s in X.SEEDS]
        lines.append(f"B3 c{u}: held-out t_m {r['before']:.2f} -> {r['after']:.2f} ({r['rise']:+.2f}; removed "
                     f"{[x['removed'] for x in h]} of {h[0]['n']})" + ("  <- cited" if u in CITED else ""))
    e = [res["codes"][f"E512_s{s}"]["held_out"] for s in X.SEEDS]
    lines.append(f"   E512 (described): {np.median([x['t_m'] for x in e]):.2f} -> "
                 f"{np.median([x['t_m_without'] for x in e]):.2f} (removed {[x['removed'] for x in e]})")
    lines += ["", f"READING, width: {v['width'].upper()}", f"READING, leak: {v['leak'].upper()}"]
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
