"""Stage 178: a label-free map of the GEO16 blocks (causal/stage178/NOTES.md, rules written 10 Dec 20:35, before any of
this code and any result). No labels are used until N178.

For a target block s (its 8 units, whitened, one scan) and a set P of blocks from the OTHER scan, stage 149's
read_subspace (unchanged; kernel ridge, 5-fold cross-fitted) gives the held-out R2 of each of s's directions;
d(P -> s) counts those at R2 >= .10, averaged over the two scan orders and rounded down (stage 161's count).
  content c(s) = d({s} -> s); own(s) = max(0, c(s) - d(others -> s));
  exclusive x(r -> s) = max(0, d(others -> s) - d(others without r -> s)); a pair's count min(x(r -> s), x(s -> r)).
Null: s's subjects permuted (seed 178) for c(s) and d(others -> s). A pair's x is 0 whenever s's null d(others -> s)
is 0 (x is floored at 0 and the subtracted count is >= 0), so a pair is flagged when either block's null is above 0.

    python block_map.py toy OUT_JSON [--seeds 5] [--jobs 6]
    python block_map.py map OUT_JSON EXPORT [EXPORT ...] [--jobs 6]     (exports: stage 172's {arm}_s{seed}_{kind}.npz)
    python block_map.py rules OUT_JSON [--toy TOY_JSON] [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage149"))
sys.path.insert(0, str(HERE.parent / "stage137"))
import read_map as M  # noqa: E402

LINES = (0.10, 0.30)
SEED = 178
VIEWS = ("T1", "FLAIR")
OTHER = {"T1": "FLAIR", "FLAIR": "T1"}
RUNS_NEEDED, RUNS_NO = 4, 1


def standardized(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.0)


def whitened(x):
    x = standardized(x)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = int(np.sum(s > 1e-9 * s[0]))
    return u[:, :k] * np.sqrt(len(x) - 1)


def counts(src, target, permute=False):
    """Counts at each line of target's whitened directions read from src (held out)."""
    y = whitened(target)
    if permute:
        y = y[np.random.default_rng(SEED).permutation(len(y))]
    _, r2, _, _ = M.read_subspace(standardized(src), y, line=LINES[0])
    return [int(sum(float(v) >= line for v in r2)) for line in LINES]


def task(blocks, sources, s, permute=False):
    """d(sources -> s): both scan orders, averaged and rounded down, at each line."""
    rows = []
    for a in VIEWS:
        src = np.column_stack([blocks[r][OTHER[a]] for r in sources])
        rows.append(counts(src, blocks[s][a], permute))
    return [int(np.floor(np.mean([row[i] for row in rows]))) for i in range(len(LINES))]


def analyse(blocks, jobs=6, pairs=True, plain=False):
    """blocks: {name: {"T1": (n, units), "FLAIR": (n, units)}}. Returns c, d(others), own, null and pair counts; with
    ``plain``, also stage 161's single-block d(r -> s) for every ordered pair (described)."""
    from joblib import Parallel, delayed

    names = sorted(blocks)
    jobs_list = []
    for s in names:
        others = [r for r in names if r != s]
        jobs_list += [("c", s, None, [s], False), ("d", s, None, others, False),
                      ("c_null", s, None, [s], True), ("d_null", s, None, others, True)]
        if pairs:
            jobs_list += [("d_wo", s, r, [q for q in others if q != r], False) for r in others]
        if plain:
            jobs_list += [("d_one", s, r, [r], False) for r in others]
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(task)(blocks, src, s, perm) for _, s, _, src, perm in jobs_list)
    res = {"c": {}, "d": {}, "c_null": {}, "d_null": {}, "d_wo": {}, "d_one": {}}
    for (kind, s, r, _, _), v in zip(jobs_list, rows):
        if kind in ("d_wo", "d_one"):
            res[kind].setdefault(s, {})[r] = v
        else:
            res[kind][s] = v
    if plain:
        res["shared"] = {f"{r}-{s}": [min(res["d_one"][s][r][i], res["d_one"][r][s][i]) for i in range(len(LINES))]
                         for i_r, r in enumerate(names) for s in names[i_r + 1:]}
    res["own"] = {s: [max(0, res["c"][s][i] - res["d"][s][i]) for i in range(len(LINES))] for s in names}
    if pairs:
        x = {s: {r: [max(0, res["d"][s][i] - res["d_wo"][s][r][i]) for i in range(len(LINES))] for r in names if r != s}
             for s in names}
        res["x"] = x
        res["pairs"] = {f"{r}-{s}": [min(x[s][r][i], x[r][s][i]) for i in range(len(LINES))]
                        for i_r, r in enumerate(names) for s in names[i_r + 1:]}
    res["flagged"] = [s for s in names if res["c_null"][s][0] > 0 or res["d_null"][s][0] > 0]
    return res


def found(res, line=0):
    """The blocks with own content and the pairs with exclusive content, at LINES[line]."""
    own = sorted(s for s, v in res["own"].items() if v[line] >= 1)
    pairs = sorted(p for p, v in res.get("pairs", {}).items() if v[line] >= 1)
    return own, pairs


def run_ok(res, own_truth, pair_truth):
    own, pairs = found(res)
    return {"own": own == sorted(own_truth), "pairs": pairs == sorted(pair_truth), "flagged": bool(res["flagged"])}


def verdict(ok_runs, runs, yes, no):
    if runs != 5:
        return "not read (the rule needs 5 runs)"
    if ok_runs >= RUNS_NEEDED:
        return yes
    if ok_runs <= RUNS_NO:
        return no
    return "unresolved"


# ---------------------------------------------------------------- the toy

def toy_blocks(seed, n=1000, units=8, noise=0.3):
    """16 blocks b00..b15; factor a in all, e in b00-b07, f in b08-b15, c in b09 and b10 only, d in b09 only; c depends
    on a (a parent, as burden's). Each block: tanh of a random mix of its factors, then each view's own noise."""
    rng = np.random.default_rng(seed)
    a, e, f, d = (rng.standard_normal(n) for _ in range(4))
    c = 0.6 * a + 0.8 * rng.standard_normal(n)
    names = [f"b{i:02d}" for i in range(16)]
    out = {}
    for i, b in enumerate(names):
        fs = [a, e if i < 8 else f]
        if i in (9, 10):
            fs.append(c)
        if i == 9:
            fs.append(d)
        z = np.column_stack(fs)
        w = rng.standard_normal((z.shape[1], units)) / np.sqrt(z.shape[1])
        h = np.tanh(z @ w + 0.3 * rng.standard_normal(units))
        out[b] = {v: h + noise * rng.standard_normal(h.shape) for v in VIEWS}
    return out


def toy(out, seeds, jobs):
    rows = {}
    for s in range(seeds):
        res = analyse(toy_blocks(SEED + s), jobs)
        rows[str(SEED + s)] = {"res": res, "ok": run_ok(res, ["b09"], ["b09-b10"]), "found": found(res)}
        print(f"toy seed {SEED + s}: own {rows[str(SEED + s)]['found'][0]} pairs {rows[str(SEED + s)]['found'][1]} "
              f"flagged {res['flagged']}", flush=True)
    passed = sum(r["ok"]["own"] and r["ok"]["pairs"] and not r["ok"]["flagged"] for r in rows.values())
    rep = {"toy": rows, "passed": passed, "seeds": seeds, "check": "passes" if passed >= RUNS_NEEDED else "fails"}
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"TOY CHECK {rep['check'].upper()}: {passed} of {seeds} seeds give own {{b09}} and pairs {{b09-b10}}")
    return rep


# ---------------------------------------------------------------- the trained blocks

def load_export(path):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    codes = {"T1": np.asarray(d["emb_view1"], np.float64), "FLAIR": np.asarray(d["emb_view2"], np.float64)}
    return {c: {v: codes[v][:, lo:hi] for v in VIEWS} for c, (lo, hi) in meta["blocks"].items()}


MAIN = "d80_s{seed}_trained"
SEEDS = (166, 167, 168, 169, 170)
OWN_TRUTH, PAIR_TRUTH = ["g09"], ["g09-g10"]
NAME_LINE = 0.30


def oof_predict(x, y, seed=0):
    """Out-of-fold kernel-ridge prediction of y from x (read_subspace's fit, unchanged)."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold

    x, y = standardized(x), np.asarray(y, np.float64) - np.asarray(y, np.float64).mean(0)
    pred = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(x):
        pred[te] = GridSearchCV(KernelRidge(kernel="rbf"), M.G.GRID, cv=3).fit(x[tr], y[tr]).predict(x[te])
    return pred


def factor_reads(part, unique):
    """Each factor's unique part read from ``part`` (stage 145's C1 readout: crop_gate.kernel_r2)."""
    return {f: float(M.G.kernel_r2(part, unique[:, j])) for j, f in enumerate(M.G.NAMES)}


def name_parts(path):
    """N178 (labels only here): g09's own part and the g09-g10 exclusive parts, each read against every factor's
    unique part, per scan order. own: the target block minus its out-of-fold read from the other 15 (other scan);
    exclusive(s | r): the read from all 15 others minus the read from the 14 without r."""
    import factor_map as F

    stage172 = HERE.parent / "stage172"
    sys.path.insert(0, str(stage172))
    import score as S

    z = F.factors("test")
    meta, codes = S.S6.load_blocks(path, z)
    unique = np.load(S.S6.TARGETS)["unique"]
    blk = {c: {v: codes[v][:, lo:hi] for v in VIEWS} for c, (lo, hi) in meta["blocks"].items()}
    names = sorted(blk)
    out = {"own_g09": {}, "x_g09|g10": {}, "x_g10|g09": {}}
    for a in VIEWS:
        def src(excl):
            return np.column_stack([blk[r][OTHER[a]] for r in names if r not in excl])

        y9, y10 = whitened(blk["g09"][a]), whitened(blk["g10"][a])
        p9_all = oof_predict(src(["g09"]), y9)
        out["own_g09"][a] = factor_reads(y9 - p9_all, unique)
        out["x_g09|g10"][a] = factor_reads(p9_all - oof_predict(src(["g09", "g10"]), y9), unique)
        p10_all = oof_predict(src(["g10"]), y10)
        out["x_g10|g09"][a] = factor_reads(p10_all - oof_predict(src(["g10", "g09"]), y10), unique)
    return out


def named_as(reads, factor):
    """The part names ``factor`` in a scan order when it reads factor at >= NAME_LINE and best; True when both orders do."""
    return all(r[factor] >= NAME_LINE and r[factor] == max(r.values()) for r in reads.values())


def map_exports(out, paths, jobs, plain_main=True):
    rep = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for p in paths:
        key = Path(p).stem
        if key in rep:
            print(f"{key} already mapped")
            continue
        main_run = key.startswith("d80_") and key.endswith("_trained")
        rep[key] = analyse(load_export(p), jobs, plain=plain_main and main_run)
        if main_run:
            rep[key]["named"] = name_parts(p)
        own, pairs = found(rep[key])
        print(f"{key}: own {own}; pairs {pairs}; flagged {rep[key]['flagged']}", flush=True)
        Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def rules(path, toy_path=None, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["stage 178: a label-free map of the GEO16 blocks (cross-scan reads, stage 149's read_subspace, R2 >= .10)"]
    if toy_path:
        t = json.loads(Path(toy_path).read_text())
        lines.append(f"toy check: {t['passed']} of {t['seeds']} seeds give own {{b09}} and pairs {{b09-b10}}: "
                     f"{t['check']}")
    runs = [MAIN.format(seed=s) for s in SEEDS if MAIN.format(seed=s) in rep]
    ok_o, ok_x, ok_n = 0, 0, 0
    for k in runs:
        r = rep[k]
        own, pairs = found(r)
        o = own == OWN_TRUTH and not r["flagged"]
        x = pairs == PAIR_TRUTH and not r["flagged"]
        nm = r["named"]
        n = (named_as(nm["own_g09"], "ventricle") and named_as(nm["x_g09|g10"], "burden")
             and named_as(nm["x_g10|g09"], "burden"))
        ok_o, ok_x, ok_n = ok_o + o, ok_x + x, ok_n + n
        lines.append(f"  {k}: own {own} ({'ok' if o else 'not'}); exclusive pairs {pairs} ({'ok' if x else 'not'}); "
                     f"flagged {r['flagged']}; named {'ok' if n else 'not'}")
        for part, f in (("own_g09", "ventricle"), ("x_g09|g10", "burden"), ("x_g10|g09", "burden")):
            rd = nm[part]
            best = {a: max(rd[a], key=rd[a].get) for a in rd}
            lines.append(f"    {part}: {f} " + " / ".join(f"{rd[a][f]:.2f}" for a in VIEWS)
                         + f" (best: {' / '.join(f'{best[a]} {rd[a][best[a]]:.2f}' for a in VIEWS)})")
    lines.append(f"rule O178 (own content only in g09): {ok_o} of {len(runs)} runs: "
                 + verdict(ok_o, len(runs), "the label-free map finds the content only one parcel shows", "it does not"))
    lines.append(f"rule X178 (the only exclusive pair is g09-g10): {ok_x} of {len(runs)} runs: "
                 + verdict(ok_x, len(runs), "the label-free map finds the content only two parcels share", "it does not"))
    lines.append(f"rule N178 (named ventricle and burden): {ok_n} of {len(runs)} runs: "
                 + verdict(ok_n, len(runs), "the label-free pieces are ventricle and burden", "they are not"))
    lines.append("-- described")
    for k, r in rep.items():
        own3, pairs3 = found(r, 1)
        c = " ".join(f"{s[1:]}:{r['c'][s][0]}/{r['own'][s][0]}" for s in sorted(r["c"]))
        lines.append(f"  {k}: content/own per block (R2 >= .10) {c}; at .30 own {own3} pairs {pairs3}")
        if "shared" in r:
            top = sorted(r["shared"].items(), key=lambda kv: -kv[1][0])[:6]
            lines.append(f"    plain shared counts (stage 161's), largest: {', '.join(f'{p} {v[0]}' for p, v in top)}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("toy")
    t.add_argument("out", type=Path)
    t.add_argument("--seeds", type=int, default=5)
    t.add_argument("--jobs", type=int, default=6)
    m = sub.add_parser("map")
    m.add_argument("out", type=Path)
    m.add_argument("exports", nargs="+")
    m.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--toy", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "toy":
        toy(a.out, a.seeds, a.jobs)
    elif a.cmd == "map":
        map_exports(a.out, a.exports, a.jobs)
    else:
        rules(a.out, a.toy, a.summary)


if __name__ == "__main__":
    sys.exit(main())
