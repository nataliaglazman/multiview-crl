"""Stage 237's scorer on stand-ins (no ADNI data).

1. merge_rows equals the standardized sum of the two z-scored measures, and the correlation matrix of its output with
   the composite equals posthoc232_merged.merged's (the PC-side check that found the link) to 1e-12.
2. variants: b0 is stage 232's composite graph column for column; b and a hold the merged node, not the pair, in tier 1.
3. read_graph on stage 232's simulated worlds: in F the merged node is adjacent to the composite (b) and to a score
   (a); in N to neither.
4. The verdict at its margins (.70 robust and .50 fragile in two or more seeds).
5. End to end on stage 225's stand-in world (n = 112), after score225_a1 (40%) and score232 (quick) on the same world,
   merging csf_ptau and csf_tau (the stand-in has one tau PET measure): G1 and G2 pass, the report is complete, no
   ID-like string appears, the rules print. A stage 232 result with a correlation moved by 1e-6 stops the job (G1), one
   with a composite share changed stops it (G2), one with another number of subsamples stops it, and a pair that is
   not among the clinical variables stops it.

    python test_score237.py OUT_DIR
"""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage232"), str(HERE.parent / "stage229"), str(HERE.parent / "stage226"),
                str(HERE.parent / "stage225")]
import test_score225 as T25  # noqa: E402  (stage 225's stand-ins; puts stage 221's and 213's on the path)
import score225_a1 as A1  # noqa: E402
import noise232 as NZ  # noqa: E402
import posthoc232_merged as PM  # noqa: E402
import score232 as S232  # noqa: E402
import score237 as S  # noqa: E402

WEIGHTS = json.loads((HERE.parent / "stage232" / "noise232.json").read_text())["weights"]


def test_merge():
    data, names = NZ.world_data("F", WEIGHTS["F"], 0, n=500)
    md, mn = S.merge_rows(data, names)
    i, j = names.index(S.PAIR[0]), names.index(S.PAIR[1])
    z = (data[:, [i, j]] - data[:, [i, j]].mean(0)) / data[:, [i, j]].std(0)
    want = (z.sum(1) - z.sum(1).mean()) / z.sum(1).std()
    assert mn.index(S.TAU) == i and S.PAIR[1] not in mn and len(mn) == len(names) - 1
    assert np.allclose(md[:, i], want, atol=1e-12)
    assert np.allclose(np.delete(md, i, axis=1), np.delete(np.delete(data, j, axis=1), i, axis=1))
    scores = [c for c in names if S.S.tier_of(c) == 2]
    comp, _, _ = S.S.composite(data[:, [names.index(c) for c in scores]], names=scores)
    R, nm = PM.merged(np.corrcoef(data.T), names, scores)
    direct = np.corrcoef(np.column_stack([md, comp]).T)
    assert nm == mn + [S.S.COG] and np.abs(R - direct).max() < 1e-12, np.abs(R - direct).max()
    print("merge_rows: the standardized sum of the z-scored pair, at the first one's place; with the composite its "
          "correlation matrix equals posthoc232_merged's to 1e-12")


def test_variants():
    data, names = NZ.world_data("F", WEIGHTS["F"], 1, n=303)
    scores = [c for c in names if S.S.tier_of(c) == 2]
    comp, _, _ = S.S.composite(data[:, [names.index(c) for c in scores]], names=scores)
    var = S.variants(data, names, comp)
    keep = [k for k, c in enumerate(names) if S.S.tier_of(c) != 2]
    assert np.array_equal(var["b0"][0], np.column_stack([data[:, keep], comp]))
    assert var["b0"][1] == [names[k] for k in keep] + [S.S.COG] and var["b0"][2] == {S.S.COG}
    for v in ("b", "a"):
        assert S.TAU in var[v][1] and not set(S.PAIR) & set(var[v][1]) and S.S.tier_of(S.TAU) == 1
    assert var["b"][1][-1] == S.S.COG and len(var["b"][1]) == len(var["b0"][1]) - 1
    assert var["a"][2] == set(scores) and len(var["a"][1]) == len(names) - 1
    print("variants: b0 is stage 232's composite graph column for column; b and a hold the merged node in tier 1")


def test_read_graph():
    got = {}
    for world in ("F", "N"):
        data, names = NZ.world_data(world, WEIGHTS[world], 0, n=303)
        bio = [c for c in names if c in NZ.S225_BIO]
        bio_m = [S.TAU if c == S.PAIR[0] else c for c in bio if c != S.PAIR[1]]
        scores = [c for c in names if S.S.tier_of(c) == 2]
        comp, _, _ = S.S.composite(data[:, [names.index(c) for c in scores]], names=scores)
        var = S.variants(data, names, comp)
        got[world] = {v: S.read_graph(var[v][0], var[v][1], bio_m, var[v][2], None) for v in ("b", "a")}
    assert got["F"]["b"][1] == [S.S.COG] and got["F"]["a"][1], got["F"]
    assert not got["N"]["b"][1] and not got["N"]["a"][1] and not got["N"]["b"][0] and not got["N"]["a"][0], got["N"]
    print(f"read_graph: in F the merged node is adjacent to the composite and to {got['F']['a'][1]}; in N to neither")


def test_verdict():
    assert S.verdict([0.7, 0.7, 0.1]) == "robust"
    assert S.verdict([0.69, 0.9, 0.49]) == "moderate"
    assert S.verdict([0.49, 0.2, 0.9]) == "fragile"
    assert S.verdict([0.5, 0.5, 0.0]) == "moderate"
    print("verdict: .70 robust and .50 fragile in two or more seeds, at their margins")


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
    test_merge()
    test_variants()
    test_read_graph()
    test_verdict()
    bank, work = T25.build(out)
    A1.main(T25.args(out, work, "score_cov40.json") + ["--coverage", "0.40"])
    assert "stopped" not in json.loads((out / "score_cov40.json").read_text())
    common = ["--codes", str(out / "long"), "--work", str(work), "--bank", str(out / "bank"), "--jobs", "6",
              "--subjects-from-bank", "--quick"]
    S232.main([str(out / "score232.json"), "--stage225-a1", str(out / "score_cov40.json")] + common)
    ref = json.loads((out / "score232.json").read_text())
    assert "stopped" not in ref and ref["resamples"] == 3, ref.get("stopped")
    pair = ["--merge", "csf_ptau,csf_tau"]

    def args(name, r232="score232.json", merge=pair):
        return [str(out / name), "--stage225-a1", str(out / "score_cov40.json"), "--stage232", str(out / r232)] + \
            merge + common

    S.main(args("score.json"))
    S.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    g = rep["gate"]
    assert g["boxes_equal"] and all(g["graphs_equal"].values()) and all(g["b0_equal_232"].values()), g
    assert max(g["corr_max_difference"].values()) < 1e-12, g["corr_max_difference"]
    for part in ("variants", "verdicts", "biomarkers_merged", "scores"):
        assert part in rep, f"the report lacks {part}"
    for s in ("42", "1", "2"):
        assert set(rep["variants"][s]) == {"b0", "b", "a", "paired"}, rep["variants"][s].keys()
        assert len(rep["variants"][s]["b"]["linked"]) == 3
    assert S.TAU in rep["biomarkers_merged"] and "csf_tau" not in rep["biomarkers_merged"]
    text = (out / "rules.txt").read_text()
    assert "_S_" not in json.dumps(rep) and "rule R237a:" in text and "rule R237b:" in text
    print(f"end to end: passes; G1 and G2 equal; R237b {rep['verdicts']['R237b']['reading']}; R237a "
          f"{rep['verdicts']['R237a']['reading']} (stand-in, n = {rep['subjects']}, quick; merged csf_ptau and csf_tau)")
    bad = copy.deepcopy(ref)
    m = np.array(bad["corr"]["by_seed"]["1"])
    m[0, 1] += 1e-6
    m[1, 0] += 1e-6
    bad["corr"]["by_seed"]["1"] = m.tolist()
    (out / "s232_corr.json").write_text(json.dumps(bad))
    expect_stop(args("bad_corr.json", r232="s232_corr.json"), "G1: the correlation matrices differ")
    bad = copy.deepcopy(ref)
    bad["variants"]["2"][S.S.COG]["share"] = 1.0 - bad["variants"]["2"][S.S.COG]["share"]
    (out / "s232_share.json").write_text(json.dumps(bad))
    expect_stop(args("bad_share.json", r232="s232_share.json"), "G2: the unmerged composite graph")
    bad = dict(ref, resamples=100)
    (out / "s232_n.json").write_text(json.dumps(bad))
    expect_stop(args("bad_n.json", r232="s232_n.json"), "G2: stage 232's result is unusable")
    expect_stop(args("bad_pair.json", merge=["--merge", "csf_ptau,tau_entorhinal"]), "G1: the pair to merge")
    print("checks: a correlation moved by 1e-6 stops the job (G1); a composite share changed stops it (G2); another "
          "number of subsamples stops it; a pair outside the clinical variables stops it")
    print("TEST SCORE237 PASSES")
