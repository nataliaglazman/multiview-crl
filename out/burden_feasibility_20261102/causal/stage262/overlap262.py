"""Stage 262's check O (post hoc; definitions in causal/stage262/NOTES.md "Check O", written 18 Dec 17:15 before this
code): where do check D's ADNI pairs sit, and do AMIGO's 98 ADNI rows overlap ADNI's own people?

  python overlap262.py check OUT.json --adni DIR       # cluster, CPU: aggregates only
  python overlap262.py read OUT.json [--summary TXT]   # PC

Run with PYTHONPATH=<stage262>:<stage244>:. Everything written is a count by split or location. No row, pair, roster
number or ID is written.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

import dupcheck262 as D
import score262 as X

AP = X.AP
SPLITS = ("train", "val", "test")


def roster(pid):
    return int(str(pid).split("_S_")[-1])


def extra_rows(extra):
    """(folder, roster number or None) per kept extra row, in row order (sources_of's order)."""
    with open(Path(extra) / "bank" / "manifest.csv", newline="") as f:
        kept = sorted((int(r["row"]), r["folder"], r["rid"].strip()) for r in csv.DictReader(f) if int(r["row"]) >= 0)
    return [(folder, int(rid) if rid else None) for _, folder, rid in kept]


def by_id(root, rows):
    """O1: AMIGO ADNI roster numbers found among the bank's people, per split."""
    rids = [rid for folder, rid in rows if folder in X.ADNI_FOLDERS]
    if any(r is None for r in rids):
        raise SystemExit("an AMIGO ADNI row has no roster number")
    out = {"amigo_adni_rows": len(rids), "distinct": len(set(rids))}
    for s in SPLITS:
        bank = {roster(i) for i in np.load(root / D.BANK / f"{s}_ids.npy").astype(str)}
        out[s] = int(sum(r in bank for r in rids))
    return out


def adni_pairs(path, keep, labels_extra):
    """O2: check D's close pairs with both rows labelled ADNI, by location."""
    x, counts = X.rows_of(path, keep, extra=True)
    m, _ = X.m_e(x, counts["train"])
    m = m[counts["train"]:]
    held = counts["val"] + counts["test"]
    labels = ["ADNI"] * held + labels_extra
    _, nn, close = D.close_stats(m, labels)
    where = lambda i: "held-out" if i < held else "AMIGO"  # noqa: E731
    out = Counter("+".join(sorted((where(a), where(b)))) for a, b in D.pairs_of(nn, close)
                  if labels[a] == "ADNI" and labels[b] == "ADNI")
    return dict(sorted(out.items()))


def by_code(path, keep, adni_extra):
    """O3: each AMIGO ADNI row's nearest neighbour among all bank people and the other AMIGO ADNI rows, in m
    standardized on the kept training people. Returns the counts and the close (row, neighbour) pairs with a bank
    neighbour."""
    with np.load(path) as d:
        fit = np.array([i in keep for i in d["ids_train"].astype(str)])
        parts = [np.asarray(d[f"code_{s}"], dtype=np.float64) for s in SPLITS]
        parts.append(np.asarray(d["code_extra"], dtype=np.float64)[:, adni_extra])
    where = np.array(sum(([s] * p.shape[1] for s, p in zip((*SPLITS, "AMIGO"), parts)), []))
    x = np.concatenate(parts, axis=1)
    _, std = X.standardize(parts[0][:, fit], x)
    m = (std[0] + std[1]) / 2
    nn, r1, r2 = D.neighbours(m)
    rows = np.where(where == "AMIGO")[0]
    close = rows[(r2[rows] / r1[rows]) >= D.CLOSE]
    counts = Counter(where[nn[i]] for i in close)
    bank = {(int(i), int(nn[i])) for i in close if where[nn[i]] != "AMIGO"}
    return {"rows": int(len(rows)), "close": int(len(close)), "by_neighbour": dict(sorted(counts.items()))}, bank, where


def check(out, adni):
    root, path = Path(adni), Path(out)
    if path.exists():
        raise SystemExit(f"{out} exists: refused")
    keep = AP.same_visit_subjects(root / X.MANIFEST, root / X.ANCHORS)
    rows = extra_rows(root / X.EXTRA)
    labels_extra = X.sources_of(root / X.EXTRA)
    if [("ADNI" if f in X.ADNI_FOLDERS else f) for f, _ in rows] != labels_extra:
        raise SystemExit("the extra manifest's rows are not sources_of's")
    adni_extra = [i for i, (f, _) in enumerate(rows) if f in X.ADNI_FOLDERS]
    for s in SPLITS:
        with np.load(root / X.CODES.format(X.SEEDS[0])) as d:
            if not np.array_equal(np.load(root / D.BANK / f"{s}_ids.npy").astype(str), d[f"ids_{s}"].astype(str)):
                raise SystemExit(f"{D.BANK}/{s}_ids.npy is not the codes' order")
    result = {"o1": by_id(root, rows), "o2": {}, "o3": {}}
    print(f"O1 by roster number: {result['o1']}", flush=True)
    shared = None
    for s in X.SEEDS:
        p = root / X.CODES.format(s)
        result["o2"][str(s)] = adni_pairs(p, keep, labels_extra)
        result["o3"][str(s)], bank, where = by_code(p, keep, adni_extra)
        shared = bank if shared is None else shared & bank
        print(f"seed {s}: O2 ADNI pairs {result['o2'][str(s)]}; O3 {result['o3'][str(s)]}", flush=True)
    result["o3_shared"] = dict(sorted(Counter(where[b] for _, b in shared).items()))
    print(f"O3 close to a bank person in all three seeds: {result['o3_shared']}", flush=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"CHECK O {out}", flush=True)


def reading(res):
    ids = sum(res["o1"][s] for s in SPLITS)
    code = sum(res["o3_shared"].values())
    training = res["o1"]["train"] > 0 or res["o3_shared"].get("train", 0) > 0
    if ids or code:
        return "AMIGO's ADNI rows overlap ADNI's people" + (", in training" if training else "")
    return "no overlap found"


def read(path, summary_path=None):
    res = json.loads(Path(path).read_text())
    o1 = res["o1"]
    lines = ["Stage 262, check O: AMIGO's ADNI rows against ADNI's own people (post hoc; definitions in "
             "causal/stage262/NOTES.md \"Check O\")", "",
             f"O1 by roster number: {o1['amigo_adni_rows']} AMIGO ADNI rows ({o1['distinct']} distinct); found in the "
             f"bank's train {o1['train']}, val {o1['val']}, test {o1['test']}"]
    for s in X.SEEDS:
        lines.append(f"O2 seed {s}: check D's close pairs within ADNI by location: {res['o2'][str(s)] or 'none'}")
    for s in X.SEEDS:
        o3 = res["o3"][str(s)]
        lines.append(f"O3 seed {s}: {o3['close']} of {o3['rows']} AMIGO ADNI rows are close (r2/r1 >= {D.CLOSE:g}); "
                     f"their neighbours: {o3['by_neighbour'] or 'none'}")
    lines += [f"   close to a bank person in all three seeds: {res['o3_shared'] or 'none'}", "",
              f"READING: {reading(res).upper()}"]
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    return reading(res)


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
