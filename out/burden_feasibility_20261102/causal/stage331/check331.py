"""Stage 331, a second look at the main numbers, written apart from graph331.py.

  python check331.py again OUT.json --result RESULT.json <input flags>    # cluster: the verdict's codes once more, one graph at a time, with causal-learn itself
  python check331.py words RESULT.json                                    # anywhere: gaps, intervals and words again, from each seed's saved scores"""

import argparse
import json
from multiprocessing import get_context

import numpy as np

SEVEN = ["ST154SV", "ST37SV", "ST128SV", "ST29SV", "ST24TA", "ST61SV", "ST56SA"]


def graphs(job):
    """Every study's F1 over the brain-to-table links for one code, by the simulation benchmark's own scorer."""
    from eval.causal.tabular_discovery import score_discovery
    from eval.causal.tabular_scm import simulate_tabular

    code, seed, x, m, held, first, last = job
    got = []
    for s in range(first, last):
        q = simulate_tabular(m, seed=s)
        table = np.column_stack([q.covariates, q.discovery_treatment, q.discovery_outcome])[held]
        got.append(score_discovery(np.column_stack([x, table]), q.adjacency, alpha=0.05, n_image_factors=7)["edge_groups"]["image_tabular"]["f1"])
    return code, seed, first, got


def again(a):
    import both304 as B
    import code_to_code as T
    import core281 as C
    import graph331 as G

    old, jobs = json.loads(open(a.result).read()), []
    for code in ("R", "A", "E", "X"):
        codes, ids = G.load(argparse.Namespace(**{**vars(a), "code": code, "how": "both"}))
        names, rows, y, _, _ = B.table("whole", ids, a)
        m = y[:, [names.index(x) for x in SEVEN]]
        m, held = (m - m.mean(0)) / m.std(0), rows >= len(ids[0])
        people = np.random.default_rng(323).permutation(len(rows)) if code == "X" else np.arange(len(rows))
        for k, c in enumerate(codes.values()):
            x = C.cross_predict(c[rows][people], m, T.fold_list(len(rows)), C.predict_k("wide"))[1]["kernel"][held]
            jobs += [(code, k, x, m, held, f, f + 50) for f in range(0, old["studies"], 50)]
    jobs += [("true", 0, m[held], m, held, f, f + 50) for f in range(0, old["studies"], 50)]
    new = {c: np.zeros(np.shape(v)) for c, v in old["study"].items()}
    with get_context("fork").Pool(a.procs) as pool:
        for code, k, f, got in pool.imap_unordered(graphs, jobs):
            new[code][k, f : f + len(got)] = got
    out = {"graphs": sum(v.size for v in new.values()), "differ": int(sum((np.abs(v - old["study"][c]) > 1e-9).sum() for c, v in new.items())),
           "gap": max(float(np.abs(v.mean(1) - np.array(old["rows"][c])[:, 0]).max()) for c, v in new.items()), "scores": {c: v.mean(1).tolist() for c, v in new.items()}}
    open(a.out, "w").write(json.dumps(out))
    print("AGAIN", {k: v for k, v in out.items() if k != "scores"}, flush=True)


def words(path):
    d = json.loads(open(path).read())
    r = {c: np.array(v) for c, v in d["rows"].items()}
    good = True
    for rule, first, second in (("A", "R", "A"), ("B", "E", "R")):
        gap = r[first].mean(axis=0) - r[second].mean(axis=0)
        subsets = gap[1:]
        sd = 2 * float(np.sqrt(((subsets - subsets.mean()) ** 2).mean()))
        low, high = gap[0] - 1.96 * sd, gap[0] + 1.96 * sd
        pairs = [r[first][i, 0] - r[second][j, 0] for i in range(3) for j in range(3)]
        up, down = gap[0] >= .05 and low > 0 and all(p > 0 for p in pairs), gap[0] <= -.05 and high < 0 and all(p < 0 for p in pairs)
        word = "better graph" if up else "worse graph" if down else "no clear difference"
        v = d["verdicts"]["both"][rule]
        same = word == v["word"] and np.allclose([gap[0], low, high], v["gap"], atol=1e-6)
        good &= same
        print(f"Rule {rule}: {gap[0]:+.4f} [{low:+.4f}, {high:+.4f}], seed pairs {min(pairs):+.4f} to {max(pairs):+.4f}, {word}: {'the same' if same else 'DIFFERS'}")
    for c, v in r.items():
        x = v.mean(0)
        sd = 2 * x[1:].std()
        s = d["codes"]["both"][c]["score"]
        same = np.allclose([x[0], x[0] - 1.96 * sd, x[0] + 1.96 * sd], s, atol=1e-6) and np.allclose(v[:, 0], d["codes"]["both"][c]["seeds"], atol=1e-6)
        good &= same
        print(f"{d['codes']['both'][c]['name']:16s} {x[0]:.4f} [{x[0] - 1.96 * sd:.4f}, {x[0] + 1.96 * sd:.4f}]: {'the same' if same else 'DIFFERS'}")
    print("CHECK", "PASSES" if good else "FAILS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("again", "words"))
    p.add_argument("out")
    p.add_argument("--result")
    p.add_argument("--procs", type=int, default=8)
    for f in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs"):
        p.add_argument(f)
    a = p.parse_args()
    words(a.out) if a.command == "words" else again(a)
