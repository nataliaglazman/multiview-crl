"""Stage 229's scorer on stand-ins (no ADNI data).

1. run_pc_cg: its adjacencies and marks equal score226's run_pc on graphs with and without a planted node.
2. arrows_of and separations on known worlds: a chain's middle node is in the separating set (no collider), a
   collider's is not; a pair inside tier 0 is marked as set by the tiers.
3. Summaries and rules on made-up records: R229a's three readings (with d exactly at the margin), R229b's lines,
   R229c's three verdicts for edges and arrows (reversed arrows counted apart), R229d with and without an s80.
4. End to end on stage 213's stand-in world (n = 112), after score225, score225_a1 (40%) and score226 (quick) on the
   same world: gates G1-G3 pass, the report is complete, no ID-like string appears, the rules print; a stage 226
   reference with another |r| for box 214 stops at G2, and an A1 reference with an edge removed stops at G3.

    python test_score229.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage226"), str(HERE.parent / "stage225")]
import test_score225 as T25  # noqa: E402  (stage 225's stand-ins; puts stage 221's and 213's on the path)
import score225 as S225  # noqa: E402
import score225_a1 as A1  # noqa: E402
import score226 as S226  # noqa: E402
import score229 as S  # noqa: E402


def world(n=800, seed=1):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal
    age, male = g(n), rng.integers(0, 2, n).astype(float)
    apoe4 = rng.choice([0.0, 1.0, 2.0], n, p=[0.5, 0.4, 0.1])
    ab = -0.6 * apoe4 + g(n)
    ptau = -0.8 * ab + g(n)
    tau = 0.8 * ptau + g(n)
    nfl = 0.7 * age + g(n)
    gfap = 0.7 * age + 0.7 * ptau + g(n)  # a collider of age and ptau217
    box1 = 0.6 * age + g(n)
    mmse = 0.5 * box1 + g(n)
    data = np.column_stack([box1, age, male, apoe4, ab, ptau, tau, nfl, gfap, mmse])
    return data, ["box001", "age", "male", "apoe4", "ab42_40", "ptau217", "tau_meta_temporal", "nfl", "gfap", "mmse"]


def test_pc_cg():
    for seed in (1, 2):
        data, names = world(seed=seed)
        adj, edges, _ = S.run_pc_cg(data, names)
        assert (adj, edges) == S226.run_pc(data, names), seed
        y = S226.plant(data[:, 5], 0.16, np.random.default_rng(seed))
        d2, n2 = np.column_stack([data, y]), names + [S226.PLANTED]
        adj, edges, _ = S.run_pc_cg(d2, n2)
        assert (adj, edges) == S226.run_pc(d2, n2), seed
    print("run_pc_cg: adjacencies and marks equal score226's, with and without a planted node")


def test_separations():
    data, names = world()
    adj, edges, cg = S.run_pc_cg(data, names)
    bio = S.bio_of(names)
    assert bio == ["ab42_40", "ptau217", "tau_meta_temporal", "nfl", "gfap"], bio
    arr = S.arrows_of(edges, S.with_bio(bio))
    assert arr["age gfap"] == "age -> gfap" and arr["gfap ptau217"] == "ptau217 -> gfap", arr
    pairs, triples = S.separations(cg, names, adj, ("apoe4", "age") + tuple(bio))
    t = {(x["x"], x["y"], x["z"]): x for x in triples}
    assert t[("age", "gfap", "ptau217")]["collider"], t  # age -> gfap <- ptau217
    assert not t[("ab42_40", "ptau217", "tau_meta_temporal")]["collider"], t  # the chain's middle node
    assert pairs["apoe4 age"]["tiers"] and not pairs["apoe4 ptau217"]["tiers"], pairs
    assert any("ab42_40" in s for s in pairs["apoe4 ptau217"]["sets"]), pairs["apoe4 ptau217"]
    print(f"separations: the collider at GFAP found, the chain's middle node not one; APOE4-pTau217 separated by "
          f"{pairs['apoe4 ptau217']['sets']}; APOE4-age set by the tiers")


def test_rules():
    def subs(ds):
        return {str(s): {"d": d} for s, d in zip(S.SEEDS, ds)}

    assert S.verdict_a(subs([0.3, 0.3, -0.9]), 224) == "the link stays on box 224"  # at the margin counts
    assert S.verdict_a(subs([0.29, 0.5, 0.1]), 224) == "neither box carries it alone"
    assert S.verdict_a(subs([-0.3, -1.0, 0.4]), 224) == "the link moves to box 214"
    assert S.verdict_a(subs([0.0, -0.1, 0.05]), 224) == "neither box carries it alone"

    def row(found, other):
        return {"found": S226.rate([True] * found + [False] * (100 - found)),
                "other": S226.rate([True] * other + [False] * (100 - other))}

    ok = {"box214": [row(50, 0), row(80, 10)], "box224": [row(60, 0), row(95, 2)]}
    assert S.verdict_b(ok, 224)["reading"] == "separates"
    bad = {"box214": [row(50, 0), row(79, 10)], "box224": [row(95, 0), row(95, 11)]}
    v = S.verdict_b(bad, 224)
    assert v["reading"].startswith("does not separate") and len(v["fails"]) == 2, v
    sub = {str(s): {"edges": {"a b": f, "c d": g}, "arrows": {"a -> b": h}} for s, f, g, h in
           zip(S.SEEDS, (0.7, 0.9, 0.1), (0.4, 0.49, 0.9), (0.5, 0.6, 0.69))}
    c = S.verdict_c(sub, ["a b", "c d"], ["a -> b"])
    assert c["edges"]["a b"]["verdict"] == "robust" and c["edges"]["c d"]["verdict"] == "fragile"
    assert c["arrows"]["a -> b"]["verdict"] == "moderate", c
    curve = [{"strength": st, "found": S226.rate([True] * k + [False] * (10 - k))} for st, k in
             zip(S.B_STRENGTHS, (1, 3, 7, 8, 10))]
    assert S.verdict_d(curve)["s80_bio"] == 0.16
    curve[3]["found"] = S226.rate([True] * 7 + [False] * 3)
    curve[4]["found"] = S226.rate([True] * 7 + [False] * 3)
    assert S.verdict_d(curve)["s80_bio"] is None and "no strength" in S.verdict_d(curve)["reading"]
    # summaries: arrows and their reversals counted apart; the planted rows per cause
    runs = [{"a b": "a -> b", "a c": "a -- c"}, {"a b": "b -> a"}, {"a b": "a -> b", "b x": "b -> x"}, {}]
    _, _, _, sb = S.b_summary([], {42: runs}, ["a b", "a c"], ["a -> b"], ["a", "b"])
    x = sb["42"]
    assert x["edges"] == {"a b": 0.75, "a c": 0.25} and x["arrows"]["a -> b"] == 0.5 and x["reversed"]["a -> b"] == 0.25
    assert x["other_edges"] == {"b x": 0.25}, x
    recs = [{"cond": "a_plant", "parent": 214, "k": 1, "nbrs": ["box214"] if i < 9 else ["box224"], "pr2": 0.1}
            for i in range(10)] + [{"cond": "a_plant", "parent": 224, "k": 1, "nbrs": ["box224", "box214"], "pr2": 0.1}]
    subs_a = {42: [{"with": [["box224", "faq"]], "without": [["box224", "faq"]]},
                   {"with": [["adas13", "box214"]], "without": []}]}
    pl, _, sa = S.a_summary(recs, subs_a, 224)
    assert pl["box214"][1]["found"]["k"] == 9 and pl["box224"][1]["other"]["k"] == 1
    assert sa["42"]["f_keep"] == 0.5 and sa["42"]["f214"] == 0.5 and sa["42"]["f_keep_without"] == 0.5
    print("rules: R229a's three readings (the margin counts), R229b's two lines, R229c's verdicts, R229d with and "
          "without s80; summaries count arrows, reversals and each box's share apart")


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
    test_pc_cg()
    test_separations()
    test_rules()
    bank, work = T25.build(out)
    S225.main(T25.args(out, work, "score225.json"))
    A1.main(T25.args(out, work, "score_cov40.json") + ["--coverage", "0.40"])
    common = ["--codes", str(out / "long"), "--work", str(work), "--bank", str(out / "bank"), "--jobs", "8",
              "--min-cases", "50", "--subjects-from-bank", "--quick"]
    S226.main([str(out / "score226.json"), "--stage225", str(out / "score225.json")] + common)
    for f in ("score225.json", "score_cov40.json", "score226.json"):
        assert "stopped" not in json.loads((out / f).read_text()), f

    def args(name, r225="score225.json", r40="score_cov40.json", r226="score226.json"):
        return [str(out / name), "--stage225", str(out / r225), "--stage225-a1", str(out / r40), "--stage226",
                str(out / r226)] + common

    S.main(args("score.json"))
    S.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    g = rep["gate"]
    assert g["boxes_equal"] and all(g["graphs_equal"].values()) and all(g["a1_graphs_equal"].values()), g
    for part in ("graphs", "pr2", "planted", "null", "subsamples", "runs"):
        assert part in rep["a"], f"part A lacks {part}"
    for part in ("separations", "corr", "pr2_score", "pr2_box", "planted", "per_biomarker", "null", "subsamples",
                 "runs", "ref_edges", "ref_arrows"):
        assert part in rep["b"], f"part B lacks {part}"
    for k in ("R229a", "R229b", "R229c", "R229d"):
        assert k in rep["verdicts"], k
    assert all(len(rep["a"]["subsamples"][str(s)]) and rep["a"]["subsamples"][str(s)]["resamples"] == 3 for s in S.SEEDS)
    text = (out / "rules.txt").read_text()
    assert "_S_" not in json.dumps(rep) and "rule R229a:" in text and "rule R229d:" in text
    print(f"end to end: passes; G1-G3 equal; R229a {rep['verdicts']['R229a']['reading']}; biomarkers "
          f"{rep['b']['biomarkers']} (stand-in, n = {rep['a']['subjects']} and {rep['b']['subjects']}, quick)")
    r226 = json.loads((out / "score226.json").read_text())
    for s in r226["left_out_stand_in"]:
        r226["left_out_stand_in"][s]["box214"]["r"] += 0.01
    (out / "score226_bad.json").write_text(json.dumps(r226))
    expect_stop(args("bad_g2.json", r226="score226_bad.json"), "G2: box 214's node differs")
    r40 = json.loads((out / "score_cov40.json").read_text())
    r40["graphs"] = {k: dict(v, edges=v["edges"][1:]) for k, v in r40["graphs"].items()}
    (out / "score_cov40_bad.json").write_text(json.dumps(r40))
    expect_stop(args("bad_g3.json", r40="score_cov40_bad.json"), "G3: the rebuilt graphs differ")
    print("checks: another |r| for box 214 stops the job at G2; an A1 graph that differs stops it at G3")
    print("TEST SCORE229 PASSES")
