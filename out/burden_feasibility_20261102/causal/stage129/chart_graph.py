"""Stage 129 (rules in HANDOFF section 6, written 4 Dec about 15:58, before this code ran): the 64- and 256-unit codes
charted with the method's chart (stage 90's adni_width.py chart, unchanged) after stage 118's 32-component reduction,
at 14 and 17 units, through stage 126's analyses. The user said "let's do this".

    python chart_graph.py reduce OUT_DIR --codes LABEL=NPZ ...         (each view's 32 principal components, as stage
                                                                        118's shared_directions reduces it)
    (then, per reduced export: adni_width.py chart OUT_DIR/chart_LABEL.json OUT_DIR/reduced/LABEL.npz --agree-on unseen
     --units 14 17 --save-units 14 17, which writes OUT_DIR/charts/LABEL_u14.npz and _u17.npz)
    python chart_graph.py score OUT_DIR --group c64|c256 --units U --scans CSV ... --codes LABEL=NPZ ... \
        --floors LABEL=NPZ ... --charts LABEL=NPZ ... [--jobs 30] [--subsamples 50]
    python chart_graph.py read DIR [--summary TXT]
    python chart_graph.py rules DIR --stage118 GROUP=JSON ... --stage126 DIR --ae STAGE124_AE_JSON [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import wide32 as W

AG = W.AG
S, G, SP, SG, WG = AG.S, AG.G, AG.SP, AG.SG, W.WG
COMPONENTS = 32
UNITS = (14, 17)
GROUPS = W.GROUPS
VIEWS = AG.VIEWS
PLASMA = W.PLASMA
SHOWN, RESTORED, NOT_RESTORED, TWINS = 5, 5, 1, 1  # rules M and K
BOTH = W.BOTH


def reduce(path, out, components=COMPONENTS):
    """wide_graph.shared_directions' standardization and reduction (same fitting subjects), without its CCA: each view's
    first `components` principal components of the fitting subjects, every split projected."""
    import adni_width as AW
    import chart_check as CC

    d = np.load(path)
    train = d["code_train"].astype(np.float64)
    splits = {k: d[k].astype(np.float64) for k in ("code_val", "code_test") if k in d.files}
    AW.set_held(train.shape[1])
    order = np.random.default_rng(0).permutation(train.shape[1])
    fit = order[: -CC.HELD]
    mean, sd = train[:, fit].mean(1, keepdims=True), train[:, fit].std(1, keepdims=True)
    z = {"code_train": (train - mean) / sd, **{k: (v - mean) / sd for k, v in splits.items()}}
    bases, kept = [], []
    for v in range(2):
        _, s, vt = np.linalg.svd(z["code_train"][v, fit] - z["code_train"][v, fit].mean(0), full_matrices=False)
        bases.append(vt[:components].T)
        kept.append(round(float((s[:components] ** 2).sum() / (s ** 2).sum()), 4))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{k: np.stack([x[v] @ bases[v] for v in range(2)]).astype(np.float32) for k, x in z.items()})
    return kept


def prepare(tables, codes, floors, charts, units):
    """The charts as the codes' image blocks, each twin's top-`units` shared directions (stage 118's construction) as
    its twin's; stage 115's subjects and tabular nodes."""
    rows, counts = G.tabular(*tables)
    if set(floors) != set(codes) or set(charts) != set(codes):
        raise SystemExit("every code needs its twin and its chart")
    _, (ids_train, ids_held) = G.A.representations(codes, floors, [], None)
    blocks, info = {}, {}
    for label in codes:
        chart = G.load_chart(charts[label], len(ids_train), len(ids_held))
        if chart[0].shape[2] != units:
            raise SystemExit(f"{charts[label]} has {chart[0].shape[2]} units, not {units}")
        t_train, t_held, t_stats = WG.shared_directions(floors[label], units, COMPONENTS)
        blocks[label] = {"code": chart, "twin": (t_train, t_held)}
        info[label] = {"chart": Path(charts[label]).name, "twin": t_stats}
    G.prepare_state(rows, counts, (ids_train, ids_held), blocks)
    return counts, info


def score(out_dir, group, units, counts, labels, info, jobs=30, subsamples=S.SUBSAMPLES):
    name = f"{group}_u{units}"
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    keys = list(G.STATE)
    tasks = [("B", k, kind, b) for kind in S.TESTS for k in keys for b in range(-1, subsamples)]
    tasks += [("S", k, kind, -1) for kind in S.TESTS for k in keys if k.startswith("all/")]
    results = AG.pool_run(tasks, jobs)
    extra = {"units": units, "construction": f"method chart of {COMPONENTS} components; twins top {units} directions"}
    report = {"settings": {"group": group, "labels": labels, "markers": list(S.MARKERS), "alpha": S.ALPHA,
                           "subsamples": subsamples, "sets": {n: list(x) for n, x in AG.SETS.items()}, **extra},
              "counts": counts, "info": info, "B": {}, "separation": {}}
    for k in keys:
        for kind in S.TESTS:
            full = results[("B", k, kind, -1)]
            report["B"][f"{k}/{kind}"] = {
                m: {c: {"p": float(full[m][c]),
                        "rejected": float(np.mean([results[("B", k, kind, b)][m][c] < S.ALPHA
                                                   for b in range(subsamples)]))}
                    for c in S.CONDITIONS} for m in S.MARKERS}
            if k.startswith("all/"):
                report["separation"][f"{k}/{kind}"] = results[("S", k, kind, -1)]
    (d / "s129.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{name}: markers and separation written", flush=True)
    SP.score_prepared(d / "s129_spline.json", name, counts, labels, extra, jobs, subsamples)
    SG.score_prepared(d / "s129_sink.json", name, counts, labels, extra, SG.SINKS, jobs)
    print(f"{name}: graphs written", flush=True)
    return report


def names():
    return [f"{g}_u{u}" for g in GROUPS for u in UNITS]


def read(directory, summary=None):
    lines = []
    charts = sorted(Path(directory).glob("chart_*.json"))
    for path in charts:
        for label, r in json.loads(path.read_text()).items():
            cells = [f"{u}: worst {c['certificate']['worst']:.3f} (<= {c['certificate']['worst_upper95']:.3f})"
                     for u, c in r["charts"].items()]
            lines.append(f"   chart {label}: kept {r['shared']['kept']} shared directions; " + "; ".join(cells))
    for name in names():
        d = Path(directory) / name
        if not (d / "s129.json").exists():
            continue
        r = json.loads((d / "s129.json").read_text())
        labels = r["settings"]["labels"]
        lines += [f"== Stage 129, {name}: {r['settings']['construction']}",
                  "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
                  "   seed-views with p < .01 given age and sex (kernel | linear), code / twin:"]
        for m in S.MARKERS:
            lines.append(f"     {m:8s} " + " / ".join(f"{W.count(r['B'], labels, kind, m)}|"
                                                     f"{W.count(r['B'], labels, kind, m, 'linear')}"
                                                     for kind in ("code", "twin")) + f" of {2 * len(labels)}")
        for test in S.TESTS:
            lines.append(f"   p-tau217 against the image, {test} test, given age, sex and:")
            lines += AG.sep_table(r["separation"], test)
        SP.read(d / "s129_spline.json", d / "s129_spline.txt")
        SG.read(d / "s129_sink.json", d / "s129_sink.txt", d / "s129_consensus.json")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def rules(directory, stage118, stage126, ae, summary=None):
    ae_b = json.loads(Path(ae).read_text())["B"]
    lacks = [m for m in PLASMA if all(ae_b[f"all/ae64/code/{v}/kernel"][m]["age_sex"]["p"] >= S.ALPHA for v in VIEWS)]
    report, lines = {}, [f"== Stage 129 rules (the autoencoder lacks: {', '.join(lacks) or 'none'})"]
    for g in GROUPS:
        b14 = json.loads(Path(stage118[g]).read_text())["B"]
        b32 = json.loads((Path(stage126) / g / "s126.json").read_text())["B"]
        for u in UNITS:
            name = f"{g}_u{u}"
            d = Path(directory) / name
            r = json.loads((d / "s129.json").read_text())
            labels = r["settings"]["labels"]
            counts = {m: {"chart": W.count(r["B"], labels, "code", m), "twins": W.count(r["B"], labels, "twin", m),
                          "14 directions": W.count(b14, labels, "code", m),
                          "32 directions": W.count(b32, labels, "code", m)} for m in PLASMA}
            shown = [m for m in lacks if counts[m]["chart"] >= SHOWN and counts[m]["twins"] <= TWINS]
            n = counts["nfl"]["chart"]
            k = "restored" if n >= RESTORED else "not restored" if n <= NOT_RESTORED else "partly"
            cons = json.loads((d / "s129_consensus.json").read_text())["consensus"]
            code, twin = W.image_edges(cons, "code"), W.image_edges(cons, "twin")
            new = [m for m, t in code.items() if t in BOTH and twin.get(m) not in SG.TIERS]
            sp = json.loads((d / "s129_spline.json").read_text())
            shares = {f"{x} {m}": SP.share(sp, "pc", m, "all", "code", x) for x in ("nfl", "mmse") for m in SP.MODES}
            linked = [q for q, p in r["separation"].items()
                      if "/code/" in q and q.endswith("/kernel") and p["age, sex"] < S.ALPHA]
            sep = {s: (round(float(np.mean([r["separation"][q][s] >= S.ALPHA for q in linked])), 3) if linked else None)
                   for s in ("+ nfl", "+ mmse", "+ nfl, mmse", "+ all six")}
            report[name] = {"counts": counts, "M": ", ".join(shown) or "not shown", "K": k,
                            "D": {"code": code, "twin": twin, "verdict": ", ".join(new) or "none"},
                            "shares": shares, "separation keys": len(linked), "separation": sep}
            lines += [f"-- {name}",
                      "   trained seed-views with kernel p < .01 given age and sex, chart (14 directions, 32 directions), "
                      "twins: " + "; ".join(f"{m} {c['chart']} ({c['14 directions']}, {c['32 directions']}), twins "
                                            f"{c['twins']}" for m, c in counts.items()) + f" of {2 * len(labels)}",
                      f"   M: {report[name]['M']}; K: NfL {n} of {2 * len(labels)}, {k}; D: {report[name]['D']['verdict']} "
                      f"(trained {code or '-'}, twins {twin or '-'})",
                      "   shares at the image: " + "; ".join(f"{x} {v:.2f}" for x, v in shares.items()),
                      f"   part S over {len(linked)} keys: " + "; ".join(f"{s[2:]} {v:.2f}" for s, v in sep.items()
                                                                      if v is not None)]
    (Path(directory) / "rules.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("reduce")
    x.add_argument("out", type=Path)
    x.add_argument("--codes", nargs="+", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--group", choices=GROUPS, required=True)
    s.add_argument("--units", type=int, choices=UNITS, required=True)
    for n in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{n}", type=Path, required=True)
    for n in ("codes", "floors", "charts"):
        s.add_argument(f"--{n}", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--subsamples", type=int, default=S.SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("directory", type=Path)
    r.add_argument("--summary", type=Path)
    u = sub.add_parser("rules")
    u.add_argument("directory", type=Path)
    u.add_argument("--stage118", nargs="+", required=True)
    u.add_argument("--stage126", type=Path, required=True)
    u.add_argument("--ae", type=Path, required=True)
    u.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "reduce":
        for label, path in G.named(a.codes).items():
            kept = reduce(path, a.out / "reduced" / f"{label}.npz")
            print(f"{label}: variance kept {kept}", flush=True)
    elif a.cmd == "score":
        tables = (a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
        codes = G.named(a.codes)
        counts, info = prepare(tables, codes, G.named(a.floors), G.named(a.charts), a.units)
        score(a.out, a.group, a.units, counts, list(codes), info, a.jobs, a.subsamples)
    elif a.cmd == "read":
        read(a.directory, a.summary)
    else:
        rules(a.directory, SP.named(a.stage118), a.stage126, a.ae, a.summary)


if __name__ == "__main__":
    sys.exit(main())
