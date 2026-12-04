"""Stage 117 (rules in HANDOFF section 6, written 3 Dec about 22:50, before this code ran): on ADNI, stage 115b's
linear block test with age entered non-linearly, and the image's relation to each marker.

Stage 115b's data and settings through stage 115's biomarker_graph and block_graph as committed (HEAD at the time;
copied beside this file on the cluster). Part A: causal-learn's PC with the linear block test, background knowledge on,
alpha .01, where age is a block node, a restricted cubic spline of its normal score (knots at the 5, 27.5, 50, 72.5
and 95% quantiles; 4 columns), beside a replica with age as one column. Part B: for each marker (p-tau217,
Abeta42/40, NfL, GFAP, MMSE), the image's marginal test and its test given age (spline) and sex, by the kernel test
(KCI, median widths) and the linear test. All subjects (p) and 50 subsamples of 80% (the share with p < .01). The
linear test drops residual directions below 1e-10 of the input's norm (the code audit's rank finding).

    python age_check.py score OUT.json --scans CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV \
        --mmse CSV --codes NAME=NPZ ... --floors NAME=NPZ ... --charts NAME=NPZ ... [--jobs 30] [--subsamples 50]
    python age_check.py read OUT.json [--summary TXT] [--reference STAGE115B_BLOCKS_JSON]
"""

import argparse
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import biomarker_graph as G
import block_graph as B

KNOTS = (0.05, 0.275, 0.5, 0.725, 0.95)
MARKERS = ("ptau217", "ab42_40", "nfl", "gfap", "mmse")
NODES = list(G.TABULAR) + ["image"]
AGE, MALE, IMAGE = 0, 1, len(G.TABULAR)
ALPHA, SUBSAMPLES = 0.01, 50
MODES = ("spline", "single")
CONDITIONS = ("marginal", "age_sex")
TESTS = ("kernel", "linear")
SURVIVES, ARTEFACT = 0.75, 0.25


def rcs(x, quantiles=KNOTS):
    """Restricted cubic spline (Harrell): x and k - 2 non-linear terms with k knots at the quantiles, standardized."""
    t = np.quantile(x, quantiles)
    k = len(t)

    def cube(u):
        return np.clip(u, 0, None) ** 3

    cols = [x]
    for j in range(k - 2):
        cols.append(cube(x - t[j]) - cube(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                    + cube(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
    basis = np.column_stack(cols)
    return (basis - basis.mean(0)) / basis.std(0)


def orthobasis(r, scale):
    """An orthonormal basis of r's columns, dropping directions below 1e-10 of the input's norm."""
    u, s, _ = np.linalg.svd(r, full_matrices=False)
    return u[:, s > 1e-10 * max(scale, 1e-300)]


def linear_p(x, y, z):
    """Stage 115b's partial canonical-correlation test (Bartlett's chi-square), safe for rank-deficient residuals: an
    empty side after residualizing gives p = 1."""
    n = len(x)
    zz = np.ones((n, 1)) if z is None else np.column_stack([np.ones(n), z])
    rx = x - zz @ np.linalg.lstsq(zz, x, rcond=None)[0]
    ry = y - zz @ np.linalg.lstsq(zz, y, rcond=None)[0]
    qx, qy = orthobasis(rx, np.linalg.norm(x)), orthobasis(ry, np.linalg.norm(y))
    if qx.shape[1] == 0 or qy.shape[1] == 0:
        return 1.0
    rho = np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1 - 1e-12)
    p, q, r = qx.shape[1], qy.shape[1], np.linalg.matrix_rank(zz) - 1
    stat = -(n - 1 - r - (p + q + 1) / 2) * float(np.sum(np.log1p(-rho ** 2)))
    return float(chi2.sf(max(stat, 0.0), p * q))


def test_p(kind, x, y, z):
    return linear_p(x, y, z) if kind == "linear" else B.kernel_p(x, y, z)


def blocks_of(z, mode):
    """Each node's columns: age as a spline block (mode spline) or one column, the image as one block."""
    out = [rcs(z[:, AGE]) if mode == "spline" else z[:, [AGE]]]
    out += [z[:, [i]] for i in range(1, IMAGE)]
    out.append(z[:, IMAGE:])
    return out


class GroupTest:
    """causal-learn's test interface over node column blocks."""

    def __init__(self, blocks, kind):
        self.blocks, self.kind, self.method = blocks, kind, f"group_{kind}"
        self.cache = {}

    def __call__(self, i, j, S):
        key = (min(i, j), max(i, j), tuple(sorted(int(s) for s in S)))
        if key not in self.cache:
            z = np.column_stack([self.blocks[s] for s in key[2]]) if key[2] else None
            self.cache[key] = test_p(self.kind, self.blocks[key[0]], self.blocks[key[1]], z)
        return self.cache[key]


def discover(z, mode, kind="linear", alpha=ALPHA):
    import causallearn.search.ConstraintBased.PC as P

    test = GroupTest(blocks_of(z, mode), kind)
    factory = P.CIT
    P.CIT = lambda data, method, **kwargs: test
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cg = P.pc(z[:, : len(NODES)], alpha, "fisherz", True, 0, 2, background_knowledge=G.knowledge(NODES),
                      show_progress=False, node_names=NODES)
    finally:
        P.CIT = factory
    return np.asarray(cg.G.graph, dtype=np.int8)


def marker_tests(z, kind):
    """p of image vs each marker, marginal and given age (spline) and sex."""
    image, given = z[:, IMAGE:], np.column_stack([rcs(z[:, AGE]), z[:, [MALE]]])
    return {m: {"marginal": test_p(kind, image, z[:, [G.TABULAR.index(m)]], None),
                "age_sex": test_p(kind, image, z[:, [G.TABULAR.index(m)]], given)} for m in MARKERS}


def job(task):
    part, key, a, b = task
    z = G.STATE[key]
    zb = z if b < 0 else z[B.subsample(len(z), b)]
    if part == "A":
        return task, discover(zb, a)
    return task, marker_tests(zb, a)


def score(out, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts, jobs=30,
          subsamples=SUBSAMPLES):
    counts, names, widths, _ = G.prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts)
    keys = list(G.STATE)
    tasks = [("B", k, kind, b) for kind in ("kernel", "linear") for k in keys for b in range(-1, subsamples)]
    tasks += [("A", k, mode, b) for mode in MODES for k in keys for b in range(-1, subsamples)]
    results = {}
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (task, value) in enumerate(pool.imap_unordered(job, tasks, chunksize=2)):
            results[task] = value
            if (i + 1) % 500 == 0:
                print(f"{i + 1} of {len(tasks)} tasks", flush=True)
    report = {"settings": {"knots": KNOTS, "markers": list(MARKERS), "alpha": ALPHA, "subsamples": subsamples,
                           "picks": names, "widths": widths},
              "counts": counts, "A": {}, "B": {}}
    t = IMAGE
    for k in keys:
        for mode in MODES:
            gs = np.stack([results[("A", k, mode, b)] for b in range(subsamples)])
            adj = gs[:, :t, t] != 0
            into = (gs[:, :t, t] == 1) & (gs[:, t, :t] == -1)
            full = results[("A", k, mode, -1)]
            report["A"][f"{k}/{mode}"] = {"f": dict(zip(G.TABULAR, adj.mean(0).round(4).tolist())),
                                          "image into node": dict(zip(G.TABULAR, into.mean(0).round(4).tolist())),
                                          "full sample": [e for e in G.edges_of(full, NODES) if "image" in e.split()]}
        for kind in ("kernel", "linear"):
            full = results[("B", k, kind, -1)]
            report["B"][f"{k}/{kind}"] = {
                m: {c: {"p": full[m][c], "rejected": float(np.mean([results[("B", k, kind, b)][m][c] < ALPHA
                                                                    for b in range(subsamples)]))}
                    for c in CONDITIONS} for m in MARKERS}
    report["rules"] = rules(report)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def rules(r, subset="all"):
    out = {}
    pairs = [(u, v) for u in G.RULED for v in ("T1", "FLAIR")]
    for m in ("gfap", "nfl"):
        delta = {}
        for mode in MODES:
            delta[mode] = round(sum(r["A"][f"{subset}/{u}/code/{v}/{mode}"]["f"][m]
                                    - r["A"][f"{subset}/{u}/twin/{v}/{mode}"]["f"][m] for u, v in pairs), 4)
        ratio = delta["spline"] / delta["single"] if delta["single"] > 0 else None
        verdict = ("not testable (no code-twin difference in the replica)" if ratio is None else
                   "survives" if ratio >= SURVIVES else "age artefact" if ratio <= ARTEFACT else "partly")
        out[f"A1 {m}"] = {"delta spline": delta["spline"], "delta single": delta["single"], "kept": ratio,
                          "verdict": verdict}
    for kind in ("code", "twin"):
        hits = {c: sum(r["B"][f"{subset}/{u}/{kind}/{v}/kernel"]["ptau217"][c]["p"] < ALPHA for u, v in pairs)
                for c in CONDITIONS}
        out[f"B1 p-tau217 {kind}"] = {"marginal": hits["marginal"], "age_sex": hits["age_sex"],
                                      "related": hits["marginal"] >= 3, "beyond age and sex": hits["age_sex"] >= 3}
    return out


def replica(r, reference):
    """The replica (age as one column) against stage 115b's linear test with background knowledge at alpha .01: the
    largest |f difference| and the full-sample image edges, over every key both reports hold."""
    ref = json.loads(Path(reference).read_text())["graphs"]
    gaps, same, keys = [], 0, 0
    for name, e in r["A"].items():
        if not name.endswith("/single"):
            continue
        old = ref.get(f"{name[: -len('/single')]}/linear/knowledge@{ALPHA}")
        if old is None:
            continue
        keys += 1
        gaps.append(max(abs(e["f"][v] - old["f"][v]) for v in G.TABULAR))
        same += sorted(e["full sample"]) == sorted(x for x in old["full sample"] if "image" in x.split())
    return {"keys": keys, "largest f gap": round(max(gaps), 4) if gaps else None,
            "keys with a gap": int(sum(g > 0 for g in gaps)), "full-sample image edges equal": same}


def read(path, summary=None, reference=None):
    r = json.loads(Path(path).read_text())
    lines = [f"== Stage 117: ADNI, age entered non-linearly, and the image against each marker "
             f"({r['settings']['subsamples']} subsamples of 80%)",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items())]
    if reference:
        c = replica(r, reference)
        lines.append(f"   replica (age as one column) against stage 115b's linear test, background knowledge, alpha "
                     f".01: {c['keys']} keys, largest f gap {c['largest f gap']}, {c['keys with a gap']} keys with "
                     f"any gap, full-sample image edges equal in {c['full-sample image edges equal']}")
    cols = " ".join(f"{v:>9s}" for v in G.TABULAR)
    for subset in G.SUBSETS:
        lines.append(f"\n-- A, {subset}: f (image adjacent; linear block test, background knowledge on), age as a "
                     f"spline | as one column")
        lines.append("   " + " " * 24 + cols)
        for units in G.RULED:
            for view in ("T1", "FLAIR"):
                for kind in ("code", "twin"):
                    for mode in MODES:
                        e = r["A"][f"{subset}/{units}/{kind}/{view}/{mode}"]
                        lines.append(f"   {units}/{kind}/{view:5s} {mode:6s} " + " ".join(f"{e['f'][v]:9.2f}"
                                                                                       for v in G.TABULAR))
    for subset in G.SUBSETS:
        lines.append(f"\n-- B, {subset}: the image against each marker; p on all rows (share of subsamples with "
                     f"p < .01), marginal | given age (spline) and sex")
        for test in ("kernel", "linear"):
            for units in G.RULED:
                for view in ("T1", "FLAIR"):
                    for kind in ("code", "twin"):
                        e = r["B"][f"{subset}/{units}/{kind}/{view}/{test}"]
                        lines.append(f"   {test:6s} {units}/{kind}/{view:5s} " + " ".join(
                            f"{m} {e[m]['marginal']['p']:.0e}({e[m]['marginal']['rejected']:.2f})|"
                            f"{e[m]['age_sex']['p']:.0e}({e[m]['age_sex']['rejected']:.2f})" for m in MARKERS))
    ru = r["rules"]
    lines.append("")
    for m in ("gfap", "nfl"):
        a = ru[f"A1 {m}"]
        kept = "-" if a["kept"] is None else f"{a['kept']:.2f}"
        lines.append(f"A1 {m}: {a['verdict']} (delta with the spline {a['delta spline']:+.2f}, as one column "
                     f"{a['delta single']:+.2f}, kept {kept}; survives at .75 or more, artefact at .25 or less)")
    for kind in ("code", "twin"):
        b = ru[f"B1 p-tau217 {kind}"]
        lines.append(f"B1 p-tau217, {kind}: marginal kernel p < .01 in {b['marginal']} of 4 "
                     f"({'related' if b['related'] else 'not related'}); given age and sex in {b['age_sex']} of 4 "
                     f"({'related beyond age and sex' if b['beyond age and sex'] else 'not beyond age and sex'})")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return ru


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors", "charts"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--subsamples", type=int, default=SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--reference", type=Path, help="stage 115b's blocks.json, for the replica check")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, G.named(a.codes), G.named(a.floors),
              G.named(a.charts), a.jobs, a.subsamples)
        read(a.out)
    else:
        read(a.report, a.summary, a.reference)


if __name__ == "__main__":
    sys.exit(main())
