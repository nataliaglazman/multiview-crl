"""Stage 121 (rules in HANDOFF section 6, written 4 Dec about 10:45, before this code ran): do the linear test's
image–NfL link and the 64-unit code's image–MMSE link survive when every node the test conditions on enters
flexibly? The user asked for it ("ok", to: rerun the linear test with every continuous node it conditions on entered
as a spline, not just age; a synthetic check on the PC first, then one small cluster CPU job).

The test (mode allspline): stage 117's linear group test (partial canonical correlations, Bartlett's chi-square), the
two nodes tested as in its spline mode (age as a spline, every other node as its column, the image as one block),
but every node it conditions on entered flexibly: a node with at most 5 distinct values as indicators, any other as a
restricted cubic spline with knots at its distinct 5/27.5/50/72.5/95% quantiles (linear when fewer than three); the
image block as it is. Mode spline is stage 117's test, unchanged.

    python spline_graph.py synthetic OUT.json [--draws 20] [--jobs 8]
    python spline_graph.py score OUT.json --group charts|refs|c64|c256 --scans CSV --manifest CSV --demographics CSV \
        --apoe CSV --plasma CSV --mmse CSV --codes LABEL=NPZ ... --floors LABEL=NPZ ... [--charts LABEL=NPZ ...] \
        [--jobs 30] [--subsamples 50]
    python spline_graph.py read OUT.json [--summary TXT] [--reference GRAPHS_JSON]
    python spline_graph.py rules OUT.json --reports GROUP=JSON ... --kernel GROUP=JSON ... [--blocks JSON] \
        [--summary TXT]
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import age_check as S
import compare as C
import full_graph as FG
import sink_graph as SG

G, B = S.G, S.B
NODES = FG.NODES
IMAGE = S.IMAGE
MODES = ("spline", "allspline")
ALGORITHMS = ("pc", "fci")
GROUPS = ("charts", "refs", "c64", "c256")
FEW = 5  # a node with at most this many distinct values enters as indicators
SCENARIOS = {"N0": (0.0, 0.0), "N1": (0.0, 1.0), "N2": (0.3, 0.0), "N3": (0.3, 1.0)}  # (gamma, kappa)
KEEP, DROP = 2 / 3, 1 / 3  # rule F1: the allspline share against the spline share


def rcs_at(x, t):
    """age_check.rcs's restricted cubic spline at given (distinct, sorted) knots, standardized."""
    k = len(t)

    def cube(u):
        return np.clip(u, 0, None) ** 3

    cols = [x]
    for j in range(k - 2):
        cols.append(cube(x - t[j]) - cube(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                    + cube(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
    basis = np.column_stack(cols)
    sd = basis.std(0)
    basis = basis[:, sd > 1e-12]
    return (basis - basis.mean(0)) / basis.std(0)


def flexible(x, quantiles=S.KNOTS):
    """One conditioning node's columns: indicators of its values (but the first) when it has at most FEW distinct
    values; otherwise a restricted cubic spline at its distinct quantiles, or the column itself if fewer than 3."""
    values = np.unique(x)
    if len(values) <= FEW:
        cols = np.column_stack([(x == v).astype(float) for v in values[1:]])
        return (cols - cols.mean(0)) / cols.std(0)
    t = np.unique(np.quantile(x, quantiles))
    if len(t) < 3:
        return ((x - x.mean()) / x.std())[:, None]
    return rcs_at(x, t)


class FlexibleTest:
    """Stage 117's linear group test with every conditioning node entered flexibly (the tested nodes as in its spline
    mode); causal-learn's test interface, cached like stage 117's GroupTest."""

    def __init__(self, z):
        self.tested = S.blocks_of(z, "spline")
        self.given = [flexible(z[:, i]) for i in range(IMAGE)] + [self.tested[IMAGE]]
        self.kind, self.method = "linear", "group_linear_allspline"
        self.cache = {}

    def __call__(self, i, j, cond):
        key = (min(i, j), max(i, j), tuple(sorted(int(s) for s in cond)))
        if key not in self.cache:
            zc = np.column_stack([self.given[s] for s in key[2]]) if key[2] else None
            self.cache[key] = S.linear_p(self.tested[key[0]], self.tested[key[1]], zc)
        return self.cache[key]


def discover(z, algorithm, mode, alpha=S.ALPHA):
    """PC or FCI as stage 117b runs them with its linear test (age as a spline): mode spline is that test, mode
    allspline swaps in FlexibleTest through the name stage 117's discover functions build their test with."""
    if mode == "spline":
        return FG.discover(z, algorithm, "linear", "spline", alpha)
    test = FlexibleTest(z)
    made = S.GroupTest
    S.GroupTest = lambda blocks, kind: test
    try:
        return FG.discover(z, algorithm, "linear", "spline", alpha)
    finally:
        S.GroupTest = made


def zs(x):
    return (x - x.mean()) / x.std()


def generate(gamma, kappa, seed, n=456, k=14):
    """Check S14's generator with GFAP, not age, as the node through which NfL and the image both bend: GFAP is a
    common cause of NfL (exponentially, at kappa) and of an image latent (quadratically, at kappa); age enters
    linearly. gamma: a real image–NfL link through a shared disease latent. Normal scores, as on ADNI."""
    rng = np.random.default_rng([121, seed])
    e = lambda: rng.normal(size=n)  # noqa: E731
    age, edu = e(), e()
    male = (rng.random(n) < 0.5).astype(float)
    apoe4 = rng.binomial(2, 0.2, size=n).astype(float)
    gfap = 0.3 * age + e()
    g = zs(gfap)
    bend = zs(np.exp(kappa * g)) if kappa > 0 else g
    gfap_lat = zs(g + kappa * (g ** 2 - 1))
    sex_lat = zs(zs(male) + 0.3 * e())
    disease, mmse_lat, free = e(), e(), e()
    nfl = 0.4 * age + 0.6 * bend + gamma * disease + e()
    ptau = 0.4 * zs(apoe4) + 0.3 * zs(nfl) + e()
    ab = -0.4 * zs(apoe4) - 0.3 * zs(ptau) + e()
    mmse = 0.3 * edu - 0.3 * zs(ptau) - 0.2 * g + 0.3 * mmse_lat + e()
    latents = np.column_stack([zs(age), sex_lat, gfap_lat, disease, mmse_lat, free])
    mix = np.linalg.qr(rng.normal(size=(k, latents.shape[1])))[0].T
    block = latents @ mix + 0.3 * rng.normal(size=(n, k))
    tab = np.column_stack([age, male, edu, apoe4, ptau, ab, nfl, gfap, mmse])
    return G.normal_scores(np.column_stack([tab, block]))


def synthetic_job(task):
    name, draw, mode = task
    gamma, kappa = SCENARIOS[name]
    g = discover(generate(gamma, kappa, draw), "pc", mode)
    return task, bool(g[NODES.index("nfl"), IMAGE] != 0)


def synthetic(out, draws=20, jobs=8):
    """Part A: the share of draws whose PC graph links NfL and the image, per scenario and mode; and the verdict."""
    todo = [(s, d, m) for s in SCENARIOS for d in range(draws) for m in MODES]
    with mp.get_context("fork").Pool(jobs) as pool:
        hits = dict(pool.imap_unordered(synthetic_job, todo))
    f = {s: {m: round(float(np.mean([hits[(s, d, m)] for d in range(draws)])), 3) for m in MODES} for s in SCENARIOS}
    removes = f["N1"]["spline"] >= 0.3 and f["N1"]["allspline"] <= 0.1
    keeps = f["N2"]["allspline"] >= f["N2"]["spline"] - 0.15
    verdict = ("works" if removes and keeps else "no artefact to remove" if f["N1"]["spline"] < 0.3 and keeps
               else "fails")
    report = {"settings": {"draws": draws, "scenarios": {k: {"gamma": v[0], "kappa": v[1]} for k, v in SCENARIOS.items()},
                           "rows": 456, "alpha": S.ALPHA},
              "f": f, "removes the artefact": removes, "keeps a real link": keeps, "verdict": verdict}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def job(task):
    key, algorithm, mode, b = task
    z = G.STATE[key]
    start = time.time()
    return task, discover(z if b < 0 else z[B.subsample(len(z), b)], algorithm, mode), time.time() - start


def score_prepared(out, group, counts, labels, extra, jobs=30, subsamples=S.SUBSAMPLES):
    todo = [(key, a, m, b) for key in G.STATE for a in ALGORITHMS for m in MODES for b in range(-1, subsamples)]
    todo.sort(key=lambda t: -G.STATE[t[0]].shape[0])
    results, seconds = {}, Counter()
    with mp.get_context("fork").Pool(min(jobs, len(todo))) as pool:
        for i, (task, g, sec) in enumerate(pool.imap_unordered(job, todo, chunksize=4)):
            results[task] = g
            seconds[f"{task[1]}/linear/{task[2]}"] += sec
            if (i + 1) % 500 == 0:
                print(f"{i + 1} of {len(todo)} graphs", flush=True)
    report = {"settings": {"group": group, "nodes": NODES, "labels": labels, "alpha": S.ALPHA, "subsamples": subsamples,
                           "fraction": B.FRACTION, "few": FEW, "knots": list(S.KNOTS),
                           "runs": [f"{a}/linear/{m}" for a in ALGORITHMS for m in MODES], **extra},
              "counts": counts, "cpu seconds": {k: round(v) for k, v in seconds.items()}, "graphs": {}}
    for key in G.STATE:
        for a in ALGORITHMS:
            for m in MODES:
                report["graphs"][f"{key}/{a}/linear/{m}"] = {
                    "n": int(G.STATE[key].shape[0]),
                    "pairs": FG.summarize([results[(key, a, m, b)] for b in range(subsamples)]),
                    "full sample": FG.edges(results[(key, a, m, -1)])}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def replica(r, reference):
    """The spline runs against stage 117b's or 118's: every pair's counts over the subsamples and the full-sample
    edges."""
    ref = json.loads(Path(reference).read_text())["graphs"]
    same, differ = 0, []
    for name, e in r["graphs"].items():
        if not name.endswith("/linear/spline"):
            continue
        old = ref[name]
        if e["pairs"] == old["pairs"] and sorted(e["full sample"]) == sorted(old["full sample"]):
            same += 1
        else:
            differ.append(name)
    return {"equal": same, "differ": differ}


def share(r, algorithm, mode, subset, kind, node):
    """The share of subsamples whose graph links node and the image, pooled over the labels and views."""
    k, out = r["settings"]["subsamples"], []
    for label in r["settings"]["labels"]:
        for view in C.VIEWS:
            pairs = r["graphs"][f"{subset}/{label}/{kind}/{view}/{algorithm}/linear/{mode}"]["pairs"]
            out.append(sum(pairs.get(f"{node}|image", {}).values()) / k)
    return round(float(np.mean(out)), 3)


def full_count(r, algorithm, mode, subset, kind, a, b):
    """In how many full-sample graphs (labels x views) a and b are adjacent."""
    n = 0
    for label in r["settings"]["labels"]:
        for view in C.VIEWS:
            edges = r["graphs"][f"{subset}/{label}/{kind}/{view}/{algorithm}/linear/{mode}"]["full sample"]
            n += any({x.split()[0], x.split()[2]} == {a, b} for x in edges)
    return n


def read(path, summary=None, reference=None):
    r = json.loads(Path(path).read_text())
    s = r["settings"]
    lines = [f"== Stage 121, {s['group']}: the linear test with age as a spline (spline) and with every conditioning "
             f"node flexible (allspline); {s['subsamples']} subsamples of 80%, alpha {s['alpha']}",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
             "   cpu seconds: " + ", ".join(f"{k} {v}" for k, v in r["cpu seconds"].items())]
    if reference:
        c = replica(r, reference)
        lines.append(f"   replica (spline runs against the earlier run): {c['equal']} equal, {len(c['differ'])} differ"
                     + (": " + ", ".join(c["differ"]) if c["differ"] else ""))
    lines.append("\n-- share of subsamples linking each node to the image, spline -> allspline")
    for a in ALGORITHMS:
        for subset in G.SUBSETS:
            for kind in ("code", "twin"):
                cells = [f"{n} {share(r, a, 'spline', subset, kind, n):.2f}->{share(r, a, 'allspline', subset, kind, n):.2f}"
                         for n in NODES[:-1]]
                lines.append(f"   {a.upper()} {subset:7s} {kind}: " + "  ".join(cells))
    lines.append("\n-- full-sample graphs with the edge (of labels x views), spline -> allspline, all subjects")
    for a in ALGORITHMS:
        for kind in ("code", "twin"):
            cells = [f"{x}-{y} {full_count(r, a, 'spline', 'all', kind, x, y)}->"
                     f"{full_count(r, a, 'allspline', 'all', kind, x, y)}"
                     for x, y in (("nfl", "image"), ("mmse", "image"), ("gfap", "mmse"), ("ptau217", "image"),
                                  ("gfap", "image"))]
            lines.append(f"   {a.upper()} {kind}: " + "  ".join(cells))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return r


def kernel_graphs(group, kernel, blocks=None):
    """The kernel test's full-sample graphs, keyed subset/label/kind/view/run as stage 118's reports: stage 118's for
    the widths; for the charts, stage 117b's FCI and stage 115b's PC (its old notation, converted)."""
    k = json.loads(Path(kernel).read_text())["graphs"]
    out = {name: {"full sample": e["full sample"]} for name, e in k.items() if "/kernel/single" in name}
    if group == "charts" and blocks:
        old = json.loads(Path(blocks).read_text())["graphs"]
        for name, e in old.items():
            if name.endswith("/kernel/knowledge@0.01"):
                out[name[: -len("/kernel/knowledge@0.01")] + "/pc/kernel/single"] = {"full sample": FG.old_edges(e)}
    return out


def consensus_with(r, kernel, mode):
    """compare.consensus with the linear test in mode and the kernel test as before."""
    graphs = dict(kernel)
    for name, e in r["graphs"].items():
        if name.endswith(f"/linear/{mode}"):
            graphs[name[: -len(f"/linear/{mode}")] + "/linear/spline"] = e
    view = {"settings": {"labels": r["settings"]["labels"]}, "graphs": graphs}
    return {a: {s: {k: C.consensus(view, a, s, k) for k in ("code", "twin")} for s in G.SUBSETS} for a in ALGORITHMS}


def rules(out, reports, kernels, blocks=None, summary=None):
    rs = {g: json.loads(Path(p).read_text()) for g, p in reports.items()}
    f1 = {}
    for g, r in rs.items():
        before, after = share(r, "pc", "spline", "all", "code", "nfl"), share(r, "pc", "allspline", "all", "code", "nfl")
        state = ("survives" if after >= KEEP * before else "artefact" if after <= DROP * before else "partly")
        f1[g] = {"spline": before, "allspline": after, "state": state}
    n = Counter(v["state"] for v in f1.values())
    f1_verdict = "survives" if n["survives"] >= 3 else "artefact" if n["artefact"] >= 3 else "mixed"
    f2 = None
    if "c64" in rs:
        before = full_count(rs["c64"], "pc", "spline", "all", "code", "mmse", "image")
        after = full_count(rs["c64"], "pc", "allspline", "all", "code", "mmse", "image")
        f2 = {"spline": before, "allspline": after,
              "verdict": "survives" if after >= 4 else "artefact" if after <= 1 else "mixed"}
    cons = {}
    for g, r in rs.items():
        kern = kernel_graphs(g, kernels[g], blocks)
        cons[g] = {m: consensus_with(r, kern, m) for m in MODES}
    report = {"F1": {"groups": f1, "verdict": f1_verdict}, "F2": f2, "consensus": cons}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    lines = ["== Stage 121 rules",
             "   F1, image–NfL, PC, all subjects, trained code, share of subsamples spline -> allspline: "
             + "; ".join(f"{g} {v['spline']:.2f} -> {v['allspline']:.2f} ({v['state']})" for g, v in f1.items())
             + f"  => {f1_verdict}"]
    if f2:
        lines.append(f"   F2, image–MMSE at 64 units, PC, full-sample graphs of the trained code: {f2['spline']} -> "
                     f"{f2['allspline']} of 6 => {f2['verdict']}")
    lines.append("\n-- consensus with the kernel test as before, linear test spline -> allspline (drawn: solid, "
                 "majority, one test)")
    for g in rs:
        for a in ALGORITHMS:
            for s in G.SUBSETS:
                for k in ("code", "twin"):
                    old = {(e["a"], e["b"]): e for e in cons[g]["spline"][a][s][k] if e["tier"] in SG.TIERS}
                    new = {(e["a"], e["b"]): e for e in cons[g]["allspline"][a][s][k] if e["tier"] in SG.TIERS}
                    moved = [f"{p[0]}–{p[1]} {old[p]['tier'] if p in old else '-'} -> {new[p]['tier'] if p in new else '-'}"
                             for p in sorted(set(old) | set(new), key=lambda q: (NODES.index(q[0]), NODES.index(q[1])))
                             if (old.get(p) or {}).get("tier") != (new.get(p) or {}).get("tier")]
                    lines.append(f"   {g:6s} {a.upper()} {s:7s} {k}: " + ("; ".join(moved) or "no tier changes"))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def named(pairs):
    return dict(p.split("=", 1) for p in pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    y = sub.add_parser("synthetic")
    y.add_argument("out", type=Path)
    y.add_argument("--draws", type=int, default=20)
    y.add_argument("--jobs", type=int, default=8)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--group", choices=GROUPS, required=True)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--charts", nargs="+")
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--subsamples", type=int, default=S.SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--reference", type=Path)
    u = sub.add_parser("rules")
    u.add_argument("out", type=Path)
    u.add_argument("--reports", nargs="+", required=True)
    u.add_argument("--kernel", nargs="+", required=True, help="GROUP=stage 117b's graphs_117b.json or 118's graphs.json")
    u.add_argument("--blocks", type=Path, help="stage 115b's blocks.json (the charts' PC with the kernel test)")
    u.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "synthetic":
        synthetic(a.out, a.draws, a.jobs)
    elif a.cmd == "score":
        if (a.group == "charts") != bool(a.charts):
            raise SystemExit("--charts goes with --group charts, and only with it")
        charts = G.named(a.charts) if a.charts else None
        counts, labels, extra = SG.prepare(a.group, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse,
                                           G.named(a.codes), G.named(a.floors), charts)
        score_prepared(a.out, a.group, counts, labels, extra, a.jobs, a.subsamples)
        read(a.out)
    elif a.cmd == "read":
        read(a.report, a.summary, a.reference)
    else:
        rules(a.out, named(a.reports), named(a.kernel), a.blocks, a.summary)


if __name__ == "__main__":
    sys.exit(main())
