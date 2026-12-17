"""Stage 226's scorer on stand-ins (no ADNI data).

1. run_pc: the copy equals score225's on graphs without the planted node (edges, marks and order).
2. plant: the sample R2 of the outcome on its parent equals the strength; noise alone is standardized; on a large
   sample the outcome is independent of the other nodes given its parent.
3. Planted runs on a known world: a strong box link is found and named right, including a box with a correlated
   neighbour; a noise outcome and an age-only outcome get no box link; age is found for the age-only outcome.
4. Summaries and rules on made-up records: each rule on either side of its line.
5. End to end on stage 213's stand-in world (n = 112), after score225 on the same world: gate G1 passes, the report is
   complete, no ID-like string appears, the rules print; a reference graph that differs stops the job at G1.

    python test_score226.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage225")]
import test_score225 as T25  # noqa: E402  (stage 225's stand-ins; puts stage 221's and 213's on the path)
import score225 as S225  # noqa: E402
import score226 as S  # noqa: E402


def world(n=730, seed=1):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal
    age, male = g(n), rng.integers(0, 2, n).astype(float)
    apoe4 = rng.choice([0.0, 1.0, 2.0], n, p=[0.5, 0.4, 0.1])
    box1 = 0.6 * age + g(n)
    box2 = g(n)
    box3 = 0.7 * box1 + g(n)
    mmse = 0.5 * box1 + 0.3 * apoe4 + g(n)
    adas = 0.6 * mmse + g(n)
    data = np.column_stack([box1, box2, box3, age, male, apoe4, mmse, adas])
    return data, ["box001", "box002", "box003", "age", "male", "apoe4", "mmse", "adas13"]


def test_pc_copy():
    for seed in (1, 2, 3):
        data, names = world(seed=seed)
        assert S.run_pc(data, names) == S225.run_pc(data, names), seed
    data, names = T25.planted()
    assert S.run_pc(data, names) == S225.run_pc(data, names)
    print("run_pc: the copy equals score225's on four graphs without the planted node")


def test_plant():
    rng = np.random.default_rng(0)
    p = rng.standard_normal(500) * 3 + 1
    for st in S.STRENGTHS:
        y = S.plant(p, st, np.random.default_rng(1))
        assert abs(np.corrcoef(p, y)[0, 1] ** 2 - st) < 1e-12 and abs(y.std() - 1) < 1e-12, st
    y0 = S.plant(None, 0.0, np.random.default_rng(1), n=500)
    assert abs(y0.mean()) < 1e-12 and abs(y0.std() - 1) < 1e-12
    # independent of the others given its parent: large sample, the parent's own parent and a sibling
    n = 200_000
    a = rng.standard_normal(n)
    parent = 0.8 * a + rng.standard_normal(n)
    sibling = 0.8 * a + rng.standard_normal(n)
    y = S.plant(parent, 0.16, np.random.default_rng(2))
    assert S.partial_r2(y, sibling, parent[:, None]) < 1e-4 and S.partial_r2(y, a, parent[:, None]) < 1e-4
    print("plant: sample R2 equals the strength exactly; independent of the others given its parent")


def test_planted_runs():
    data, names = world()
    t0 = [names.index(c) for c in S.TIER0]

    def runs(col, key, n=20):  # one draw can carry a chance link (alpha .01 per pair), so count over draws
        return [S.planted_run(data, names, None if col is None else data[:, col], 0.16, [key, r], t0) for r in range(n)]

    two = runs(1, 1)
    assert all(nb[0] == ["box002"] or "box002" in nb[0] and len(nb[0]) == 2 for nb in two), two
    assert sum(nb[0] == ["box002"] for nb in two) >= 18 and min(pr2 for _, pr2 in two) > 0.1, two
    three = [nb for nb, _ in runs(2, 2)]
    assert all("box003" in nb for nb in three) and sum("box001" in nb for nb in three) <= 1, three
    noise = [nb for nb, _ in runs(None, 3)]
    assert sum(any(S.is_box(x) for x in nb) for nb in noise) <= 2, noise
    age = [nb for nb, _ in runs(3, 4)]
    assert all("age" in nb for nb in age) and sum(any(S.is_box(x) for x in nb) for nb in age) <= 2, age
    b = S.resample_run(data, names, [5])
    assert all(len(e) == 2 for e in b)
    rng = np.random.default_rng([5])
    idx = np.sort(rng.choice(len(data), int(round(0.8 * len(data))), replace=False))
    assert len(set(idx.tolist())) == len(idx) == 584
    print(f"planted runs (20 draws each): box002 found in 20, alone in {sum(nb[0] == ['box002'] for nb in two)}; "
          f"box003 found in 20, box001 with it in {sum('box001' in nb for nb in three)}; noise outcomes linked to a box "
          f"in {sum(any(S.is_box(x) for x in nb) for nb in noise)}; age-only: age found in 20, a box in "
          f"{sum(any(S.is_box(x) for x in nb) for nb in age)}")


def records(hit, wrong, linked, mtl, age_false, null_false, n=100):
    recs = []
    for k, (h, w, l, m, af) in enumerate(zip(hit, wrong, linked, mtl, age_false)):
        for i in range(n):
            nb = (["box001"] if i < h * n else []) + (["box009"] if i < w * n else [])
            recs.append({"seed": 42, "cond": "in", "parent": 1, "k": k, "r": i, "nbrs": nb, "pr2": 0.0})
            recs.append({"seed": 42, "cond": "out", "parent": 5, "k": k, "r": i,
                         "nbrs": ["box002"] if i < l * n else [], "pr2": 0.0})
            recs.append({"seed": 42, "cond": "out", "parent": S.MTL_BOX, "k": k, "r": i,
                         "nbrs": ["box002"] if i < m * n else ["age"], "pr2": 0.0})
            recs.append({"seed": 42, "cond": "age", "parent": "age", "k": k, "r": i,
                         "nbrs": ["age"] + (["box003"] if i < af * n else []), "pr2": 0.0})
    for i in range(n):
        recs.append({"seed": 42, "cond": "null", "parent": None, "k": None, "r": i,
                     "nbrs": ["box004"] if i < null_false * n else [], "pr2": None})
    return recs


def test_rules():
    hit = (0.1, 0.3, 0.6, 0.85, 0.95, 1.0)
    base = dict(hit=hit, wrong=(0, 0, 0, 0.05, 0.05, 0.05), linked=(0, 0, 0.1, 0.3, 0.85, 0.9),
                mtl=(0, 0, 0, 0, 0.8, 0.9), age_false=(0.02,) * 6, null_false=0.03)  # out pools box 214's runs
    resample = {"42": {"freq": {"adas13-box224": 0.8, "box224-faq": 0.6}}, "1": {"freq": {"adas13-box224": 0.75,
            "box224-faq": 0.55}}, "2": {"freq": {"adas13-box224": 0.4, "box224-faq": 0.9}}}
    edges = [("adas13", "box224"), ("box224", "faq")]

    def v(**kw):
        return S.verdicts(S.summarise(records(**dict(base, **kw))), resample, edges)

    r = v()
    assert r["R226a"]["s80"] == 0.04 and r["R226b"]["reading"] == "specific", r
    assert r["R226c"]["reading"] == "the graph's boxes stand in for the boxes left out" and r["R226c"]["s80_mtl"] == 0.08
    assert r["R226d"]["adas13-box224"]["verdict"] == "robust" and r["R226d"]["box224-faq"]["verdict"] == "moderate"
    r = v(hit=(0.1, 0.3, 0.6, 0.7, 0.75, 0.79))
    assert r["R226a"]["s80"] is None and r["R226b"]["reading"].startswith("specific (naming not ruled"), r
    assert "noise outcomes" in v(null_false=0.08)["R226b"]["reading"]
    assert "age-only" in v(age_false=(0.02, 0.02, 0.04, 0.06, 0.1, 0.2))["R226b"]["reading"]  # pooled .073
    assert v(age_false=(0.02, 0.02, 0.02, 0.02, 0.02, 0.1))["R226b"]["reading"] == "specific"  # pooled .033
    assert "named with other boxes" in v(wrong=(0, 0, 0, 0.05, 0.2, 0.05))["R226b"]["reading"]
    assert v(wrong=(0.5, 0.5, 0.5, 0.05, 0.05, 0.05))["R226b"]["reading"] == "specific"  # below s80 not ruled
    assert v(linked=(0, 0, 0, 0, 0.5, 0.85))["R226c"]["reading"] == "links through boxes left out are seen only when stronger"
    assert v(linked=(0, 0, 0, 0, 0.5, 0.7), mtl=(0, 0, 0, 0, 0.2, 0.5))["R226c"]["reading"] == \
        "links through boxes left out are not seen"
    assert S.edge_verdict([0.3, 0.4, 0.9]) == "fragile" and S.edge_verdict([0.7, 0.7, 0.1]) == "robust"
    assert S.edge_verdict([0.6, 0.5, 0.9]) == "moderate"
    print("rules: R226a's s80, R226b's three lines, R226c's three readings and R226d's three verdicts on either side")


def expect_stop(argv, words):
    try:
        S.main(argv)
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads(Path(argv[0]).read_text())["stopped"]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_pc_copy()
    test_plant()
    test_planted_runs()
    test_rules()
    bank, work = T25.build(out)
    S225.main(T25.args(out, work, "score225.json"))
    ref = json.loads((out / "score225.json").read_text())
    assert "stopped" not in ref, ref.get("stopped")

    def args(name, ref_name="score225.json"):
        return [str(out / name), "--codes", str(out / "long"), "--work", str(work), "--bank", str(out / "bank"),
                "--stage225", str(out / ref_name), "--jobs", "8", "--min-cases", "50", "--subjects-from-bank",
                "--quick"]

    S.main(args("score.json"))
    S.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    assert rep["gate"]["boxes_equal"] and all(rep["gate"]["graphs_equal"].values())
    for part in ("left_out", "real_pr2", "left_out_stand_in", "summary", "per_box_in", "per_box_out", "resample",
                 "verdicts", "runs"):
        assert part in rep, f"the report lacks {part}"
    assert rep["left_out"][0] == S.MTL_BOX and len(rep["left_out"]) == 1 + S.LEFT_OUT
    n_in = len(S.STRENGTHS) * 32 * 3
    assert sum(1 for r in rep["runs"] if r[1] == "in") == n_in
    assert "_S_" not in json.dumps(rep) and "rule R226a:" in (out / "rules.txt").read_text()
    print(f"end to end: passes; G1 equal; {len(rep['runs'])} planted runs; {rep['verdicts']['R226a']['reading']} "
          f"(stand-in, n = {rep['subjects']}, quick)")
    bad = dict(ref)
    bad["graphs"] = {k: dict(g, edges=g["edges"][1:]) for k, g in ref["graphs"].items()}
    (out / "score225_bad.json").write_text(json.dumps(bad))
    expect_stop(args("bad.json", "score225_bad.json"), "G1: the rebuilt graphs differ")
    print("checks: a reference graph that differs stops the job at G1")
    print("TEST SCORE226 PASSES")
