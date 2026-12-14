"""Stage 178, amendment A1 (causal/stage178/NOTES.md, 11 Dec 21:18, written before this code and any run of it): the
label-free map of the GEO16 blocks in amounts, not counts. No labels are used until N178. block_map.py stays as the
record of the count it replaces; this file reuses its toy, loaders, kernel-ridge fit and naming.

For a target block s (its 8 units standardized per unit, one scan) and a set P of blocks from the OTHER scan, the
amount R2(P -> s) = 1 - sum(residual^2) / sum(target^2) (the mean R2 over s's units) with the out-of-fold kernel-ridge
prediction (stage 149's fit, unchanged: block_map.oof_predict), averaged over the two scan orders.
  twin(s) = R2({s} -> s); others(s) = R2(the other 15 -> s)
  own share o(s) = 1 - others(s) / twin(s): own content when o(s) >= .20 (not computed when twin(s) < .10)
  x(r -> s) = [others(s) - R2(others without r -> s)] / twin(s); a pair's score min(x(r -> s), x(s -> r)): exclusive
  when >= .02
Null: s's subjects permuted (seed 178) for twin and others; a block is flagged when either null R2 is >= .02.

    python block_amounts.py toy OUT_JSON --n 1000 [--seeds 190 191 192 193 194] [--jobs 6]
    python block_amounts.py map OUT_JSON EXPORT [EXPORT ...] [--jobs 6]
    python block_amounts.py rules OUT_JSON --toy TOY_JSON [TOY_JSON ...] [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import block_map as B  # noqa: E402

OWN_LINE, PAIR_LINE, NULL_LINE, TWIN_MIN = 0.20, 0.02, 0.02, 0.10
TOY_SEEDS = (190, 191, 192, 193, 194)


def fmt(v):
    return "n/a" if v is None else f"{v:+.3f}"


def amount(src, target, permute=False):
    """Held-out R2 of target's standardized units read from src (summed over units)."""
    y = B.standardized(target)
    if permute:
        y = y[np.random.default_rng(B.SEED).permutation(len(y))]
    pred = B.oof_predict(src, y)
    y = y - y.mean(0)
    return float(1 - np.sum((y - pred) ** 2) / np.sum(y ** 2))


def task(blocks, sources, s, permute=False):
    """R2(sources -> s) in each scan order: s's T1 read from the sources' FLAIR, and s's FLAIR from their T1."""
    return [amount(np.column_stack([blocks[r][B.OTHER[a]] for r in sources]), blocks[s][a], permute) for a in B.VIEWS]


def analyse(blocks, jobs=6):
    """blocks: {name: {"T1": (n, units), "FLAIR": (n, units)}}. Returns the reads per scan order, own shares, pair
    scores and flags."""
    from joblib import Parallel, delayed

    names = sorted(blocks)
    todo = []
    for s in names:
        others = [r for r in names if r != s]
        todo += [("twin", s, None, [s], False), ("others", s, None, others, False),
                 ("twin_null", s, None, [s], True), ("others_null", s, None, others, True)]
        todo += [("without", s, r, [q for q in others if q != r], False) for r in others]
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(task)(blocks, src, s, perm) for _, s, _, src, perm in todo)
    res = {"twin": {}, "others": {}, "twin_null": {}, "others_null": {}, "without": {}}
    for (kind, s, r, _, _), v in zip(todo, rows):
        if kind == "without":
            res[kind].setdefault(s, {})[r] = v
        else:
            res[kind][s] = v
    m = {k: {s: float(np.mean(res[k][s])) for s in names} for k in ("twin", "others", "twin_null", "others_null")}
    ok = {s: m["twin"][s] >= TWIN_MIN for s in names}
    res["own"] = {s: 1 - m["others"][s] / m["twin"][s] if ok[s] else None for s in names}
    res["x"] = {s: {r: (m["others"][s] - float(np.mean(res["without"][s][r]))) / m["twin"][s] if ok[s] else None
                    for r in names if r != s} for s in names}
    res["pairs"] = {}
    for i, r in enumerate(names):
        for s in names[i + 1:]:
            a, b = res["x"][s][r], res["x"][r][s]
            res["pairs"][f"{r}-{s}"] = None if a is None or b is None else min(a, b)
    res["flagged"] = [s for s in names if m["twin_null"][s] >= NULL_LINE or m["others_null"][s] >= NULL_LINE]
    return res


def found(res):
    """The blocks with own content and the exclusive pairs."""
    own = sorted(s for s, v in res["own"].items() if v is not None and v >= OWN_LINE)
    pairs = sorted(p for p, v in res["pairs"].items() if v is not None and v >= PAIR_LINE)
    return own, pairs


def run_ok(res, own_truth, pair_truth):
    own, pairs = found(res)
    return {"own": own == sorted(own_truth), "pairs": pairs == sorted(pair_truth), "flagged": bool(res["flagged"])}


def largest_rest(values, skip):
    rest = [v for k, v in values.items() if k not in skip and v is not None]
    return max(rest) if rest else None


def toy(out, seeds, n, jobs):
    rep = {"n": n, "seeds": list(seeds), "toy": {}, "passed": 0, "check": "running"}
    for seed in seeds:
        res = analyse(B.toy_blocks(seed, n=n), jobs)
        own, pairs = found(res)
        rep["toy"][str(seed)] = {"res": res, "ok": run_ok(res, ["b09"], ["b09-b10"]), "found": [own, pairs]}
        print(f"toy n={n} seed {seed}: own {own} pairs {pairs} flagged {res['flagged']} | own share b09 "
              f"{fmt(res['own']['b09'])} b10 {fmt(res['own']['b10'])} rest max {fmt(largest_rest(res['own'], ('b09', 'b10')))}"
              f" | pair b09-b10 {fmt(res['pairs']['b09-b10'])} rest max {fmt(largest_rest(res['pairs'], ('b09-b10',)))}",
              flush=True)
        Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    rep["passed"] = sum(r["ok"]["own"] and r["ok"]["pairs"] and not r["ok"]["flagged"] for r in rep["toy"].values())
    rep["check"] = "passes" if rep["passed"] >= B.RUNS_NEEDED else "fails"
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"TOY CHECK n={n} {rep['check'].upper()}: {rep['passed']} of {len(seeds)} seeds give own {{b09}} and pairs "
          f"{{b09-b10}}")
    return rep


# ---------------------------------------------------------------- the trained blocks

def name_parts(path):
    """N178 exactly as block_map.name_parts, with its targets standardized instead of whitened (amendment A1): the
    module's whitening is swapped for standardizing for the length of the call."""
    whitened = B.whitened
    B.whitened = B.standardized
    try:
        return B.name_parts(path)
    finally:
        B.whitened = whitened


def map_exports(out, paths, jobs):
    rep = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for p in paths:
        key = Path(p).stem
        if key in rep:
            print(f"{key} already mapped")
            continue
        rep[key] = analyse(B.load_export(p), jobs)
        if key.startswith("d80_") and key.endswith("_trained"):
            rep[key]["named"] = name_parts(p)
        own, pairs = found(rep[key])
        print(f"{key}: own {own}; pairs {pairs}; flagged {rep[key]['flagged']}", flush=True)
        Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def rules(path, toy_paths, summary=None):
    rep = json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
    lines = ["stage 178, amendment A1: a label-free map of the GEO16 blocks in amounts (own share >= .20; exclusive "
             "pair >= .02; null flag >= .02)"]
    for tp in toy_paths:
        t = json.loads(Path(tp).read_text())
        lines.append(f"toy check, n = {t['n']} (seeds {', '.join(map(str, t['seeds']))}): {t['passed']} of "
                     f"{len(t['seeds'])} seeds give own {{b09}} and pairs {{b09-b10}}: {t['check']}")
        for seed, row in t["toy"].items():
            r = row["res"]
            lines.append(f"  seed {seed}: own {row['found'][0]} pairs {row['found'][1]} flagged {r['flagged']}; own share "
                         f"b09 {fmt(r['own']['b09'])}, b10 {fmt(r['own']['b10'])}, largest other "
                         f"{fmt(largest_rest(r['own'], ('b09', 'b10')))}; pair b09-b10 {fmt(r['pairs']['b09-b10'])}, "
                         f"largest other {fmt(largest_rest(r['pairs'], ('b09-b10',)))}")
    runs = [B.MAIN.format(seed=s) for s in B.SEEDS if B.MAIN.format(seed=s) in rep]
    if runs:
        ok_o, ok_x, ok_n = 0, 0, 0
        for k in runs:
            r = rep[k]
            own, pairs = found(r)
            o = own == B.OWN_TRUTH and not r["flagged"]
            x = pairs == B.PAIR_TRUTH and not r["flagged"]
            nm = r["named"]
            n = (B.named_as(nm["own_g09"], "ventricle") and B.named_as(nm["x_g09|g10"], "burden")
                 and B.named_as(nm["x_g10|g09"], "burden"))
            ok_o, ok_x, ok_n = ok_o + o, ok_x + x, ok_n + n
            lines.append(f"  {k}: own {own} ({'ok' if o else 'not'}); exclusive pairs {pairs} ({'ok' if x else 'not'}); "
                         f"flagged {r['flagged']}; named {'ok' if n else 'not'}")
            for part, f in (("own_g09", "ventricle"), ("x_g09|g10", "burden"), ("x_g10|g09", "burden")):
                rd = nm[part]
                best = {a: max(rd[a], key=rd[a].get) for a in rd}
                lines.append(f"    {part}: {f} " + " / ".join(f"{rd[a][f]:.2f}" for a in B.VIEWS)
                             + f" (best: {' / '.join(f'{best[a]} {rd[a][best[a]]:.2f}' for a in B.VIEWS)})")
        lines.append(f"rule O178 (own content only in g09): {ok_o} of {len(runs)} runs: "
                     + B.verdict(ok_o, len(runs), "the label-free map finds the content only one parcel shows",
                                 "it does not"))
        lines.append(f"rule X178 (the only exclusive pair is g09-g10): {ok_x} of {len(runs)} runs: "
                     + B.verdict(ok_x, len(runs), "the label-free map finds the content only two parcels share",
                                 "it does not"))
        lines.append(f"rule N178 (named ventricle and burden): {ok_n} of {len(runs)} runs: "
                     + B.verdict(ok_n, len(runs), "the label-free pieces are ventricle and burden", "they are not"))
    if rep:
        lines.append("-- described")
    for k, r in rep.items():
        shares = " ".join(f"{s[1:]}:{fmt(r['own'][s])}" for s in sorted(r["own"]))
        twin = [float(np.mean(v)) for v in r["twin"].values()]
        top = sorted(((v, p) for p, v in r["pairs"].items() if v is not None), reverse=True)[:4]
        nulls = max(float(np.mean(v)) for kind in ("twin_null", "others_null") for v in r[kind].values())
        lines.append(f"  {k}: own share per block {shares}")
        lines.append(f"    twin read {min(twin):.2f}-{max(twin):.2f}; largest pair scores "
                     + ", ".join(f"{p} {v:+.3f}" for v, p in top) + f"; largest null R2 {nulls:+.3f}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("toy")
    t.add_argument("out", type=Path)
    t.add_argument("--n", type=int, required=True)
    t.add_argument("--seeds", type=int, nargs="+", default=list(TOY_SEEDS))
    t.add_argument("--jobs", type=int, default=6)
    m = sub.add_parser("map")
    m.add_argument("out", type=Path)
    m.add_argument("exports", nargs="+")
    m.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--toy", type=Path, nargs="+", default=[])
    r.add_argument("--summary", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "toy":
        toy(a.out, a.seeds, a.n, a.jobs)
    elif a.cmd == "map":
        map_exports(a.out, a.exports, a.jobs)
    else:
        rules(a.out, a.toy, a.summary)


if __name__ == "__main__":
    sys.exit(main())
