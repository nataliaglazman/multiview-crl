"""Stage 232's scorer on stand-ins (no ADNI data).

1. run_pc_t equals score226's run_pc on graphs without the composite node, and puts the composite in tier 2.
2. fisher_test equals causal-learn's own Fisher z test (the one PC runs) on several pairs and sets.
3. composite is the scores' first principal component, signed by ADAS-13, with the right variance share.
4. screen_tests on known worlds: with ten redundant copies of one factor caused by tau PET, the strong pairs are
   independent given the other scores (R232a reads "screen"); with tau PET in one score's own part, that pair is not;
   r2_beyond and sepset_kinds on known cases.
5. The verdicts at their margins (R232a's .80 and .20, R232b's .70 and .50).
6. End to end on stage 213's stand-in world (n = 112), after score225_a1 (40%) on the same world: the gate passes, the
   report is complete, no ID-like string appears, the rules print; a stage 229 reference with matching R2 passes, one
   with an R2 moved stops the job, and an A1 graph with an edge removed stops it.

    python test_score232.py OUT_DIR
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage229"), str(HERE.parent / "stage226"), str(HERE.parent / "stage225")]
import test_score225 as T25  # noqa: E402  (stage 225's stand-ins; puts stage 221's and 213's on the path)
import score225_a1 as A1  # noqa: E402
import score226 as S226  # noqa: E402
import test_score229 as T29  # noqa: E402
import score232 as S  # noqa: E402

SC = ["mmse", "adas13", "cdrsb", "faq", "moca", "ravlt_immediate", "ravlt_delayed", "logical_memory_delayed",
      "animal_fluency", "trails_b"]


def factor_world(n=303, seed=0, direct=False, load=0.95):
    """Tier 0, three biomarkers (pTau217 -> tau PET), ten scores. Not direct: the scores are copies of one factor caused
    by tau PET. Direct: the factor has no cause; tau PET enters ADAS-13's own part."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal
    age, male = g(n), rng.integers(0, 2, n).astype(float)
    apoe4 = rng.choice([0.0, 1.0, 2.0], n, p=[0.5, 0.4, 0.1])
    ab = -0.6 * apoe4 + g(n)
    ptau = -0.8 * ab + g(n)
    tau = S226.standardize(0.8 * ptau + g(n))
    f = (0.0 if direct else 0.7) * tau + g(n) * (1.0 if direct else math.sqrt(0.51))
    f = S226.standardize(f)
    cols = []
    for s in SC:
        y = load * f + math.sqrt(1 - load * load) * g(n)
        if direct and s == "adas13":
            y = 0.6 * y + 0.8 * tau
        cols.append(y)
    data = np.column_stack([age, male, apoe4, ab, ptau, tau] + cols)
    return data, ["age", "male", "apoe4", "ab42_40", "ptau217", "tau_meta_temporal"] + SC


def test_pc():
    for seed in (1, 2):
        data, names = T29.world(seed=seed)
        adj, edges, _ = S.run_pc_t(data, names)
        assert (adj, edges) == S226.run_pc(data, names), seed
    data, names = T29.world(seed=3)
    names = [S.COG if c == "mmse" else c for c in names]
    adj, edges, _ = S.run_pc_t(data, names)
    assert S.tier_of(S.COG) == 2 and not any(e[2] == S.COG and e[1] == "<-" for e in edges), edges
    print("run_pc_t: equals score226's run_pc; the composite sits in tier 2 (no arrow out of it into tier 1)")


def test_fisher():
    from causallearn.utils.cit import CIT

    data, names = factor_world(seed=4)
    z = (data - data.mean(0)) / data.std(0)
    cit = CIT(z, "fisherz")
    corr = np.corrcoef(z.T)
    for i, j, cond in ((5, 7, []), (5, 7, [8, 9]), (3, 12, [0, 1, 2]), (4, 15, list(range(6, 15)))):
        _, p = S.fisher_test(corr, i, j, cond, len(z))
        assert abs(p - cit(i, j, cond)) < 1e-10, (i, j, cond, p, cit(i, j, cond))
    print("fisher_test: equals causal-learn's fisherz to 1e-10")


def test_composite():
    data, names = factor_world(seed=5)
    x = data[:, 6:]
    c, w, share = S.composite(x, names=SC)
    z = (x - x.mean(0)) / x.std(0)
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    pc1 = z @ vt[0]
    assert abs(abs(np.corrcoef(c, pc1)[0, 1]) - 1) < 1e-10 and w[SC.index("adas13")] > 0
    assert abs(share - sv[0] ** 2 / (sv ** 2).sum()) < 1e-10 and abs(c.std() - 1) < 1e-10
    print(f"composite: the first principal component (share {share:.2f}), signed by ADAS-13")


def test_screen():
    for direct in (False, True):
        data, names = factor_world(seed=6, direct=direct)
        bio = ["ab42_40", "ptau217", "tau_meta_temporal"]
        pairs = S.strong_pairs(data, names, bio, SC)
        tests = S.screen_tests(np.corrcoef(data.T), names, len(data), pairs, bio, SC)
        v = S.verdict_a(tests)
        top = tests[0]
        if not direct:
            assert v["reading"] == "the other scores screen the links", v
            assert top["tier0"]["p"] < 1e-6 and top["other_scores"]["independent"], top
        else:
            assert top["score"] == "adas13" and not top["other_scores"]["independent"], top
        adj, _, cg = S.run_pc_t(data, names)
        kinds = S.sepset_kinds(cg, names, bio, SC)
        if not direct:
            k = kinds.get("tau_meta_temporal adas13")
            assert k is not None and k["other_score"], kinds.get("tau_meta_temporal adas13")
        else:
            assert "tau_meta_temporal adas13" not in kinds  # PC keeps the direct link
    rng = np.random.default_rng(7)
    z, x = rng.standard_normal((5000, 2)), rng.standard_normal((5000, 1))
    y = z @ [1.0, 1.0] + x[:, 0] + rng.standard_normal(5000)
    assert abs(S.r2_beyond(y, x, z) - 0.5) < 0.03
    print("screen_tests: redundant copies are screened by the other scores, a direct link is not; PC's stored sets "
          "say which; r2_beyond recovers a known share")


def test_verdicts():
    def tests(k, n=10):
        return [{"other_scores": {"independent": i < k}} for i in range(n)]

    assert S.verdict_a(tests(8))["reading"] == "the other scores screen the links"
    assert S.verdict_a(tests(7))["reading"] == "partly"
    assert S.verdict_a(tests(2))["reading"] == "the other scores do not screen them"
    assert S.verdict_a(tests(3))["reading"] == "partly"
    assert S.verdict_a([])["reading"].startswith("not ruled")
    assert S.verdict_b([0.7, 0.7, 0.1]) == "the link appears"
    assert S.verdict_b([0.69, 0.9, 0.49]) == "moderate"
    assert S.verdict_b([0.49, 0.2, 0.9]) == "it does not appear"
    assert S.verdict_b([0.5, 0.5, 0.0]) == "moderate"
    print("verdicts: R232a's .80 and .20 and R232b's .70 and .50 at their margins")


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
    test_pc()
    test_fisher()
    test_composite()
    test_screen()
    test_verdicts()
    bank, work = T25.build(out)
    A1.main(T25.args(out, work, "score_cov40.json") + ["--coverage", "0.40"])
    assert "stopped" not in json.loads((out / "score_cov40.json").read_text())
    common = ["--codes", str(out / "long"), "--work", str(work), "--bank", str(out / "bank"), "--jobs", "8",
              "--subjects-from-bank", "--quick"]

    def args(name, r40="score_cov40.json", r229=None):
        return [str(out / name), "--stage225-a1", str(out / r40)] + (["--stage229", str(out / r229)] if r229
                                                                    else []) + common

    S.main(args("score.json"))
    S.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    assert rep["gate"]["boxes_equal"] and all(rep["gate"]["graphs_equal"].values()), rep["gate"]
    for part in ("pr2_tier0", "strong_pairs", "tests", "sepsets", "structure", "corr", "variants", "verdicts"):
        assert part in rep, f"the report lacks {part}"
    assert set(rep["variants"]["42"]) == {"full", S.COG} | set(rep["scores"]), rep["variants"]["42"].keys()
    k = len(rep["corr"]["names"])
    assert all(np.asarray(m).shape == (k, k) for m in rep["corr"]["by_seed"].values())
    text = (out / "rules.txt").read_text()
    assert "_S_" not in json.dumps(rep) and "rule R232a:" in text and "rule R232b:" in text
    print(f"end to end: passes; G1 equal; R232a {rep['verdicts']['R232a']['reading']}; R232b "
          f"{rep['verdicts']['R232b']['reading']} (stand-in, n = {rep['subjects']}, quick; biomarkers "
          f"{rep['biomarkers']})")
    (out / "s229.json").write_text(json.dumps({"b": {"pr2_score": rep["pr2_tier0"]}}))
    S.main(args("score_229ok.json", r229="s229.json"))
    assert json.loads((out / "score_229ok.json").read_text())["gate"]["pr2_equal_229"]
    bad = dict(rep["pr2_tier0"])
    first = next(iter(bad))
    bad[first] += 1e-6
    (out / "s229_bad.json").write_text(json.dumps({"b": {"pr2_score": bad}}))
    expect_stop(args("bad_229.json", r229="s229_bad.json"), "G1: the biomarker-score R2 given tier 0 differ")
    r40 = json.loads((out / "score_cov40.json").read_text())
    r40["graphs"] = {key: dict(v, edges=v["edges"][1:]) for key, v in r40["graphs"].items()}
    (out / "score_cov40_bad.json").write_text(json.dumps(r40))
    expect_stop(args("bad_g1.json", r40="score_cov40_bad.json"), "G1: the rebuilt graphs differ")
    print("checks: stage 229's R2 matched passes, one moved by 1e-6 stops the job; an A1 graph that differs stops it")
    print("TEST SCORE232 PASSES")
