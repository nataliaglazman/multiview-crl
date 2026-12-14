"""Stage 115b (rules in HANDOFF section 6, written 3 Dec about 12:20, before this code ran): stage 115's causal discovery
with the image as one block node instead of its units.

Stage 115's data, imported unchanged (biomarker_graph.prepare: the same subjects, tabular nodes, charts, twins and
normal scores). Ten nodes: the nine tabular ones and "image", the chart's or twin's units as one multivariate node.
causal-learn's own pc (stable, uc_rule 0, uc_priority 2), plain and with stage 115's background knowledge, with a
block-aware test plugged in through PC's test factory (causal-learn's files are not modified). Two tests: linear, a
partial canonical-correlation test (Bartlett's chi-square on the canonical correlations of the residuals of X and Y on
Z); kernel, causal-learn's KCI with the block as one multi-dimensional variable (the primary reading). Subsamples of
80% without replacement, the same for a code and its twin. f is the share of subsamples in which a tabular node is
adjacent to the image node. Rule B2, per test: for each pick and view, delta = the sum over p-tau217, Abeta42/40, NfL,
GFAP and MMSE of f(code) - f(twin); works if delta >= 1.0 in all 4 pairs, fails if delta < 0.5 in 2 or more.

    python block_graph.py score OUT.json --scans CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV \
        --mmse CSV --codes NAME=NPZ ... --floors NAME=NPZ ... --charts NAME=NPZ ... [--jobs 16] [--subsamples 50]
    python block_graph.py read OUT.json [--summary TXT]
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import biomarker_graph as G  # stage 115's module, unchanged

NODES = list(G.TABULAR) + ["image"]
IMAGE = len(G.TABULAR)
TESTS = ("kernel", "linear")
SUBSAMPLES, FRACTION = 50, 0.8
ALPHA = 0.01
WORKS, FAILS = G.WORKS, G.FAILS


RANK_TOL = 1e-8  # a residual direction counts when its singular value passes this share of its block's own norm


def residual_basis(a, zz):
    """An orthonormal basis of a's residuals on zz and its rank (code audit, 3 Dec). QR supplies a direction even for a
    constant or repeated column, which can pass for a perfect correlation; here such a column adds none."""
    r = a - zz @ np.linalg.lstsq(zz, a, rcond=None)[0]
    u, s, _ = np.linalg.svd(r, full_matrices=False)
    k = int(np.sum(s > RANK_TOL * np.linalg.norm(a)))
    return u[:, :k], k


def linear_p(x, y, z):
    """X independent of Y given Z: Bartlett's chi-square on the canonical correlations of X's and Y's residuals on Z
    (with an intercept), p*q degrees of freedom with p, q the residuals' ranks and r the conditioning set's. On
    full-rank blocks these are the column counts (the test as stage 115b ran it); a block with no residual variation
    is independent of the other (p-value 1)."""
    n = len(x)
    zz = np.ones((n, 1)) if z is None else np.column_stack([np.ones(n), z])
    (qx, p), (qy, q) = residual_basis(x, zz), residual_basis(y, zz)
    if p == 0 or q == 0:
        return 1.0
    rho = np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1 - 1e-12)
    r = np.linalg.matrix_rank(zz) - 1
    stat = -(n - 1 - r - (p + q + 1) / 2) * float(np.sum(np.log1p(-rho ** 2)))
    return float(chi2.sf(max(stat, 0.0), p * q))


def kernel_p(x, y, z):
    from causallearn.utils.KCI.KCI import KCI_CInd, KCI_UInd

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if z is None:  # median-heuristic widths, as the rules say: the default empirical width has no power on a block
            return float(KCI_UInd(est_width="median").compute_pvalue(x, y)[0])
        return float(KCI_CInd(est_width="median").compute_pvalue(x, y, z)[0])


class BlockTest:
    """causal-learn's test interface (method, __call__(i, j, S) -> p) over node column groups."""

    def __init__(self, data, k, kind):
        self.data, self.kind = data, kind
        self.cols = [[i] for i in range(IMAGE)] + [list(range(IMAGE, IMAGE + k))]
        self.method = f"block_{kind}"
        self.cache, self.calls = {}, 0

    def __call__(self, i, j, S):
        key = (min(i, j), max(i, j), tuple(sorted(int(s) for s in S)))
        if key not in self.cache:
            x, y = self.data[:, self.cols[key[0]]], self.data[:, self.cols[key[1]]]
            z = self.data[:, [c for s in key[2] for c in self.cols[s]]] if key[2] else None
            self.cache[key] = (linear_p if self.kind == "linear" else kernel_p)(x, y, z)
            self.calls += 1
        return self.cache[key]


def discover(z, alpha, version, kind):
    """causal-learn's pc over the ten nodes with the block test; its endpoint matrix (g[i, j] = -1, g[j, i] = 1: i -> j)."""
    import causallearn.search.ConstraintBased.PC as P

    test = BlockTest(z, z.shape[1] - IMAGE, kind)
    factory = P.CIT
    P.CIT = lambda data, method, **kwargs: test  # pc_alg builds its test here; the data passed only sets the node count
    try:
        bk = G.knowledge(NODES) if version == "knowledge" else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cg = P.pc(z[:, : IMAGE + 1], alpha, "fisherz", True, 0, 2, background_knowledge=bk, show_progress=False,
                      node_names=NODES)
    finally:
        P.CIT = factory
    return np.asarray(cg.G.graph, dtype=np.int8), test.calls


def subsample(n, b):
    return np.sort(np.random.default_rng([1152, b]).choice(n, int(round(FRACTION * n)), replace=False))


def job(task):
    key, kind, version, alpha, b = task
    z = G.STATE[key]
    start = time.time()
    g, calls = discover(z if b < 0 else z[subsample(len(z), b)], alpha, version, kind)
    return task, g, calls, time.time() - start


def summarize(graphs):
    g = np.stack(graphs)
    adj = g[:, :IMAGE, IMAGE] != 0
    into = (g[:, :IMAGE, IMAGE] == 1) & (g[:, IMAGE, :IMAGE] == -1)  # image -> node
    out = (g[:, :IMAGE, IMAGE] == -1) & (g[:, IMAGE, :IMAGE] == 1)  # node -> image
    return {"f": dict(zip(G.TABULAR, adj.mean(0).round(4).tolist())),
            "image into node": dict(zip(G.TABULAR, into.mean(0).round(4).tolist())),
            "node into image": dict(zip(G.TABULAR, out.mean(0).round(4).tolist())),
            "tabular edges": (g[:, :IMAGE, :IMAGE] != 0).mean(0).round(4).tolist()}


def tasks_for(keys, subsamples):
    out = []
    for key in keys:
        for kind in TESTS:
            for version in G.VERSIONS:
                alphas = (ALPHA, 0.05) if kind == "linear" and key.startswith("all/") else (ALPHA,)
                out += [(key, kind, version, a, b) for a in alphas for b in range(-1, subsamples)]
    return out


def score(out, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts, jobs=16,
          subsamples=SUBSAMPLES):
    counts, names, widths, _ = G.prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts)
    return score_prepared(out, counts, names, widths, jobs, subsamples)


def score_prepared(out, counts, names, widths, jobs=16, subsamples=SUBSAMPLES, *, apply_rule=True):
    tasks = tasks_for(list(G.STATE), subsamples)
    tasks.sort(key=lambda t: (t[1] != "kernel", -G.STATE[t[0]].shape[0]))  # the slow kernel runs first
    results, seconds = {}, {k: 0.0 for k in TESTS}
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (task, g, calls, sec) in enumerate(pool.imap_unordered(job, tasks)):
            results[task] = g
            seconds[task[1]] += sec
            if (i + 1) % 200 == 0:
                print(f"{i + 1} of {len(tasks)} graphs", flush=True)
    report = {"settings": {"nodes": NODES, "tests": list(TESTS), "versions": list(G.VERSIONS), "alpha": ALPHA,
                           "subsamples": subsamples, "fraction": FRACTION, "picks": names, "widths": widths,
                           "disease": list(G.DISEASE)},
              "counts": counts, "cpu seconds": {k: round(v) for k, v in seconds.items()}, "graphs": {}}
    combos = {t[:4] for t in tasks}
    for key, kind, version, alpha in sorted(combos):
        full = results[(key, kind, version, alpha, -1)]
        entry = summarize([results[(key, kind, version, alpha, b)] for b in range(subsamples)])
        entry.update({"n": int(G.STATE[key].shape[0]), "units": int(G.STATE[key].shape[1] - IMAGE),
                      "full sample": G.edges_of(full, NODES)})
        report["graphs"][f"{key}/{kind}/{version}@{alpha}"] = entry
    if apply_rule:
        report["rules"] = {kind: {version: rules(report, kind, version) for version in G.VERSIONS} for kind in TESTS}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def rules(report, kind, version, subset="all", alpha=ALPHA):
    deltas = {}
    for units in G.RULED:
        for view in ("T1", "FLAIR"):
            g = report["graphs"]
            code = g[f"{subset}/{units}/code/{view}/{kind}/{version}@{alpha}"]["f"]
            twin = g[f"{subset}/{units}/twin/{view}/{kind}/{version}@{alpha}"]["f"]
            deltas[f"{units}/{view}"] = round(sum(code[v] - twin[v] for v in G.DISEASE), 4)
    low = sum(d < FAILS for d in deltas.values())
    verdict = "works" if all(d >= WORKS for d in deltas.values()) else "fails" if low >= 2 else "unresolved"
    return {"B2": verdict, "delta": deltas}


def read(path, summary=None):
    r = json.loads(Path(path).read_text())
    s = r["settings"]
    lines = [f"== Stage 115b: the image as one block node; causal-learn PC with a block test; {s['subsamples']} "
             f"subsamples of {s['fraction']:.0%} without replacement",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
             "   cpu seconds: " + ", ".join(f"{k} {v}" for k, v in r["cpu seconds"].items())]
    cols = " ".join(f"{v:>9s}" for v in G.TABULAR)
    for kind in TESTS:
        for version in G.VERSIONS:
            for subset in G.SUBSETS:
                lines.append(f"\n-- {kind} test, {version}, {subset}, alpha {ALPHA}: f (image adjacent) | image -> node "
                             f"| node -> image")
                lines.append("   " + " " * 20 + cols)
                for units in G.RULED:
                    for view in ("T1", "FLAIR"):
                        for k in ("code", "twin"):
                            e = r["graphs"][f"{subset}/{units}/{k}/{view}/{kind}/{version}@{ALPHA}"]
                            lines.append(f"   {units}/{k}/{view:6s} n {e['n']:4d} "
                                         + " ".join(f"{e['f'][v]:9.2f}" for v in G.TABULAR))
                            for name in ("image into node", "node into image"):
                                lines.append("   " + " " * 20 + " ".join(f"{e[name][v]:9.2f}" for v in G.TABULAR))
    for kind in TESTS:
        for version in G.VERSIONS:
            b2 = r["rules"][kind][version]
            lines.append(f"\nB2 ({kind}, {version}): {b2['B2']} | "
                         + " ".join(f"{k} {v:+.2f}" for k, v in b2["delta"].items()))
    lines.append("\nfull-sample graphs (all subjects, alpha .01), edges at the image node:")
    for kind in TESTS:
        for version in G.VERSIONS:
            for units in G.RULED:
                for view in ("T1", "FLAIR"):
                    for k in ("code", "twin"):
                        e = r["graphs"][f"all/{units}/{k}/{view}/{kind}/{version}@{ALPHA}"]
                        at = [x for x in e["full sample"] if "image" in x.split()]
                        lines.append(f"   {kind} {version} {units}/{k}/{view}: " + ("; ".join(at) or "-"))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return {kind: {v: r["rules"][kind][v]["B2"] for v in G.VERSIONS} for kind in TESTS}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors", "charts"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=16)
    s.add_argument("--subsamples", type=int, default=SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, G.named(a.codes), G.named(a.floors),
              G.named(a.charts), a.jobs, a.subsamples)
        read(a.out)
    else:
        read(a.report, a.summary)


if __name__ == "__main__":
    sys.exit(main())
