"""Stage 145, step C's reading (rules in HANDOFF section 6, written 7 Dec about 11:10, before any step C run): rule C1
on the crop codes' blocks, and the described measures. Rule C2 is region_map.py's (score, then rules).

C1, per run, block (crop) and view; labels only score:
  coverage  every factor whose unique R2 in that crop and view (step A) is at least .30 is read from the block (kernel
            R2 of its unique part) at least .70 of that unique R2;
  purity    the factors that show in the crop (step A's signature) explain at least .80 of the block: kernel R2 of
            each unit from them, variance-weighted over the block's units, over the same from all seven.
A run passes when all four blocks pass in both views. At least 4 of 5 runs works, 2 or fewer fails, 3 is unresolved.

Described:
  width      each block's TwoNN (units standardized), against the number of factors that show in its crop;
  overlaps   per pair of crops, the canonical correlations of at least .9 between one view's block of one and the other
             view's block of the other (mean of the two ways), against the factors step A finds in both;
  complete   the whole code's completeness, stage 96's kernel hold (own parts' last direction >= .40, both views);
  style      each block's ridge R2 of its own view's gain, bias and noise level against the other view's (its null);
  curves     each crop's loss and the step-0 to last-step reading, from the run's report.json.

    python crop_rules.py score OUT_JSON BUNDLE... [--jobs 6]
    python crop_rules.py rules OUT_JSON [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "stage137"))
sys.path.insert(0, str(HERE.parent / "stage96"))
sys.path.insert(0, str(D))
import crop_gate as G  # noqa: E402
import factor_map as F  # noqa: E402

STEP_A = HERE / "factor_map.json"
TARGETS = HERE / "targets.npz"
STYLE = D / "causal" / "stage136" / "style_bank_causal_nofield_fixedpos_1000.npz"
NEEDED, COVERAGE, PURITY, CANONICAL = 0.30, 0.70, 0.80, 0.9
READ = 0.10  # purity is defined only where the seven factors read the block at least this (step B's floor)
EMB = {"T1": "emb_view1", "FLAIR": "emb_view2"}
STYLE_NAMES = ("gain", "bias", "noise")


def weighted_purity(block, z, allowed):
    """Kernel R2 of each unit from the allowed factors and from all seven, variance-weighted over the units."""
    var = block.var(0)
    own = np.array([G.kernel_r2(z[:, allowed], block[:, k]) for k in range(block.shape[1])])
    full = np.array([G.kernel_r2(z, block[:, k]) for k in range(block.shape[1])])
    return float(var @ own / var.sum()), float(var @ full / var.sum())


def canonical(a, b):
    """Canonical correlations between two blocks, each whitened on every component above numerical zero (step B's
    revision 1)."""
    import region_map as R

    wa, wb = R.whiten(a, R.NUMERICAL), R.whiten(b, R.NUMERICAL)
    return np.linalg.svd(wa.T @ wb / (len(wa) - 1), compute_uv=False)


def score_block(block, z, unique, view, crop, step_a):
    u = step_a["regions"][crop][view]["unique"]
    coverage = {}
    for j, f in enumerate(G.NAMES):
        if u[f] >= NEEDED:
            r = G.kernel_r2(block, unique[:, j])
            coverage[f] = {"read": r, "unique": u[f], "ok": bool(r >= COVERAGE * u[f])}
    shows = [G.NAMES.index(f) for f in G.NAMES if crop in step_a["signatures"][f]]
    own, full = weighted_purity(block, z, shows)
    purity = own / full if full >= READ else None
    return {
        "coverage": coverage,
        "own": own,
        "full": full,
        "purity": purity,
        "passes": bool(all(c["ok"] for c in coverage.values()) and purity is not None and purity >= PURITY),
    }


def score_one(path):
    import intrinsic_dimension
    import nonlinear_complete
    import own_variation

    bundle = np.load(path, allow_pickle=True)
    meta = json.loads(str(bundle["meta"]))
    z = F.factors("test")
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), z, atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    step_a = json.loads(STEP_A.read_text())
    unique = np.load(TARGETS)["unique"]
    with np.load(STYLE) as s:
        styles = {"T1": s["t1"], "FLAIR": s["flair"]}
    own_parts = np.asarray(bundle["z_own"], np.float64)
    record = {"bundle": Path(path).name, "untrained": bool(meta.get("untrained")), "step": meta.get("step"),
              "source_run": meta.get("source_run"), "blocks": {}, "described": {}}
    codes = {v: np.asarray(bundle[EMB[v]], np.float64) for v in F.VIEWS}
    spans = meta["blocks"]
    for v in F.VIEWS:
        record["blocks"][v] = {}
        for c in F.CROPS:
            lo, hi = spans[c]
            record["blocks"][v][c] = score_block(codes[v][:, lo:hi], z, unique, v, c, step_a)
    record["passes"] = bool(all(record["blocks"][v][c]["passes"] for v in F.VIEWS for c in F.CROPS))
    width, style = {}, {}
    for v in F.VIEWS:
        other = "FLAIR" if v == "T1" else "T1"
        width[v], style[v] = {}, {}
        for c in F.CROPS:
            lo, hi = spans[c]
            block = codes[v][:, lo:hi]
            width[v][c] = intrinsic_dimension.two_nn(G.standardized(block))
            style[v][c] = {side: [own_variation.ridge(block, target[:, j]) for j in range(len(STYLE_NAMES))]
                           for side, target in (("own", styles[v]), ("other", styles[other]))}
    overlaps = {}
    for i, r in enumerate(F.CROPS):
        for s in F.CROPS[i:]:
            ways = []
            for a, b in (("T1", "FLAIR"), ("FLAIR", "T1")):
                ra, rb = spans[r], spans[s]
                cc = canonical(codes[a][:, ra[0]:ra[1]], codes[b][:, rb[0]:rb[1]])
                ways.append(int((cc >= CANONICAL).sum()))
            overlaps[f"{r}-{s}"] = float(np.mean(ways))
    complete = {v: nonlinear_complete.readouts(codes[v], own_parts) for v in F.VIEWS}
    record["described"] = {
        "width": width,
        "overlaps": overlaps,
        "complete": complete,
        "holds_kernel": bool(all(min(complete[v]["kernel"]) >= nonlinear_complete.HOLD for v in F.VIEWS)),
        "style": style,
    }
    return record


def run(out, bundles, jobs):
    from joblib import Parallel, delayed

    records = Parallel(n_jobs=jobs, backend="loky")(delayed(score_one)(b) for b in bundles)
    Path(out).write_text(json.dumps({"codes": records}, indent=1) + "\n")


def rule_c1(passed):
    if passed >= 4:
        return "crop training gives each crop's sub-combination as a block"
    if passed <= 2:
        return "it does not"
    return "unresolved"


def shared_counts(step_a):
    sig = step_a["signatures"]
    per = {c: sum(c in sig[f] for f in G.NAMES) for c in F.CROPS}
    pair = {}
    for i, r in enumerate(F.CROPS):
        for s in F.CROPS[i:]:
            pair[f"{r}-{s}"] = sum(r in sig[f] and s in sig[f] for f in G.NAMES)
    return per, pair


def curves(run):
    """Per crop, the first and last logged loss, and the whole code's mean R2 over factors at step 0 and the end."""
    path = Path(run) / "report.json"
    if not path.exists():
        return None
    history = json.loads(path.read_text())["history"]
    logged = [h for h in history if h["loss"]]
    out = {}
    if logged:
        out["loss"] = {c: [round(logged[0]["loss"][c], 3), round(logged[-1]["loss"][c], 3)] for c in F.CROPS}
    for key, h in (("first", history[0]), ("last", history[-1])):
        t = h["test"]
        out[key] = {c: round(float(np.mean([min(t["t1"][c][n], t["flair"][c][n]) for n in G.NAMES])), 3)
                    for c in F.CROPS + ("all",)}
    return out


def rules(path, summary=None):
    step_a = json.loads(STEP_A.read_text())
    records = json.loads(Path(path).read_text())["codes"]
    trained = sorted((r for r in records if not r["untrained"]), key=lambda r: r["bundle"])
    floors = sorted((r for r in records if r["untrained"]), key=lambda r: r["bundle"])
    per, pair = shared_counts(step_a)
    lines = ["== Stage 145, step C: crop training (test subjects; one 8-unit block per crop)",
             f"-- rule C1 per block and view: coverage (factors with unique R2 >= {NEEDED:.2f} in the crop read at >= "
             f"{COVERAGE:.2f} of it) and purity (>= {PURITY:.2f})"]
    for group, rows in (("trained", trained), ("floor", floors)):
        for r in rows:
            lines.append(f"   {group} {r['bundle']}: {'passes' if r['passes'] else 'fails'}")
            for v in F.VIEWS:
                cells = []
                for c in F.CROPS:
                    b = r["blocks"][v][c]
                    cov = " ".join(f"{f[:4]} {x['read']:.2f}/{x['unique']:.2f}{'' if x['ok'] else '!'}"
                                   for f, x in b["coverage"].items())
                    pur = "-" if b["purity"] is None else f"{b['purity']:.2f}"
                    cells.append(f"{c}[{cov} | purity {pur}{'' if b['purity'] and b['purity'] >= PURITY else '!'}]")
                lines.append(f"      {v:5s} " + "  ".join(cells))
    passed = sum(r["passes"] for r in trained)
    lines.append(f"rule C1: {passed} of {len(trained)} runs pass: {rule_c1(passed)}")
    lines.append("-- described: TwoNN width per block (T1/FLAIR) against the factors that show in its crop")
    for r in trained + floors:
        w = r["described"]["width"]
        lines.append(f"   {r['bundle'][:48]:48s} " + "  ".join(
            f"{c} {w['T1'][c]:.1f}/{w['FLAIR'][c]:.1f} ({per[c]})" for c in F.CROPS))
    lines.append(f"-- described: cross-view canonical correlations >= {CANONICAL} between blocks, against shared factors")
    for r in trained + floors:
        o = r["described"]["overlaps"]
        lines.append(f"   {r['bundle'][:48]:48s} " + "  ".join(f"{k} {o[k]:.1f} ({pair[k]})" for k in pair))
    lines.append("-- described: completeness of the whole 32-unit code (stage 96's kernel hold; last own direction)")
    for r in trained + floors:
        cpl = r["described"]["complete"]
        lines.append(f"   {r['bundle'][:48]:48s} kernel last {cpl['T1']['kernel'][0]:+.2f}/{cpl['FLAIR']['kernel'][0]:+.2f}"
                     f" linear last {cpl['T1']['linear'][0]:+.2f}/{cpl['FLAIR']['linear'][0]:+.2f} "
                     f"{'holds' if r['described']['holds_kernel'] else 'fails'}")
    lines.append("-- described: style per block, own view's gain/bias/noise R2 against the other view's (T1 block)")
    for r in trained + floors:
        s = r["described"]["style"]["T1"]
        lines.append(f"   {r['bundle'][:48]:48s} " + "  ".join(
            f"{c} " + "/".join(f"{x:+.2f}" for x in s[c]["own"]) + " vs " + "/".join(f"{x:+.2f}" for x in s[c]["other"])
            for c in F.CROPS))
    lines.append("-- described: training curves (loss first/last logged; mean R2 over factors, lower view, step 0 / last)")
    for r in trained:
        cur = curves(r["source_run"]) if r.get("source_run") else None
        if cur is None:
            lines.append(f"   {r['bundle'][:48]:48s} (no report.json)")
            continue
        loss = "  ".join(f"{c} {a:.2f}->{b:.2f}" for c, (a, b) in cur.get("loss", {}).items())
        reading = "  ".join(f"{c} {cur['first'][c]:.2f}->{cur['last'][c]:.2f}" for c in F.CROPS + ("all",))
        lines.append(f"   {r['bundle'][:48]:48s} loss {loss} | R2 {reading}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("bundles", nargs="+", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        run(a.out, a.bundles, a.jobs)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    main()
