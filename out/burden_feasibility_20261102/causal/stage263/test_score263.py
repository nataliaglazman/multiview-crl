"""Stage 263's scorer on stand-ins (no ADNI data).

1. The copied linear_p equals stage 115's block_graph.linear_p (the PC's audited copy) on full-rank blocks, and the
   cluster's original when its path is given.
2. BlockTest with one-column nodes equals causal-learn's Fisher z; run_block_pc with one-column nodes equals
   score232.run_pc_t edge for edge, marks included (stage 237's tiers).
3. The sink: run_block_pc with cognition as the sink equals stage 237's sink_pc.pc_sinks on one-column graphs.
4. A planted block: a block carrying the cognition factor is adjacent to cognition in the full-sample graph; a block
   without it is adjacent to no disease node.
5. verdict, words and deltas_of at their margins.
6. load_code: the bank's subjects in the bank's order, two views, finite; each failure raises with its words. The G3
   rank check sees a rank-deficient code.
7. End to end on stage 225's stand-in world after score225_a1 (40%), score232 (quick) and score237 (quick, merging
   csf_ptau and csf_tau, as test_score237): stand-in E512 and U512 exports on the stand-in bank. The gates pass, the
   report is complete, no ID-like string appears, the rules print. A stage 237 result with one subsample's outcome
   flipped stops the job (G2), a stage 232 correlation moved by 1e-6 stops it (G1), another number of subsamples stops
   it, an export in another order stops it (G3), a rank-deficient export stops it (G3), and swapped arms stop it (G3, by
   the steps the exports' meta records).

    python test_score263.py OUT_DIR [--cluster-block-graph PATH]
"""

import argparse
import ast
import copy
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage237"), str(HERE.parent / "stage232"), str(HERE.parent / "stage229"),
                str(HERE.parent / "stage226"), str(HERE.parent / "stage225"), str(HERE.parent / "stage222")]
import test_score225 as T25  # noqa: E402  (stage 225's stand-ins; puts stage 221's and 213's on the path)
import score225_a1 as A1  # noqa: E402
import score232 as S232  # noqa: E402
import score237 as S237  # noqa: E402
import noise263 as NZ  # noqa: E402
import score263 as S  # noqa: E402

BLOCK_GRAPH = HERE.parent / "stage115" / "block_graph.py"


def functions_from(path, names):
    """The named functions and constants of a module, without importing it (block_graph imports stage 115's data
    modules)."""
    tree = ast.parse(Path(path).read_text())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))]
    ns = {"np": np, "chi2": chi2}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_linear_p(cluster=None):
    pc = functions_from(BLOCK_GRAPH, {"RANK_TOL", "residual_basis", "linear_p"})
    other = functions_from(cluster, {"linear_p"}) if cluster else None
    rng = np.random.default_rng(263)
    worst, worst_c, n_cases = 0.0, 0.0, 0
    for n in (242, 303):
        for p, q, r in ((20, 1, 0), (20, 1, 3), (20, 1, 8), (1, 1, 21), (20, 3, 5)):
            for strength in (0.0, 0.15, 0.4):
                z = rng.standard_normal((n, r)) if r else None
                x = rng.standard_normal((n, p))
                y = strength * x[:, :q] + rng.standard_normal((n, q))
                if z is not None:
                    x, y = x + z[:, :1], y + 0.5 * z[:, -1:]
                mine, theirs = S.linear_p(x, y, z), pc["linear_p"](x, y, z)
                assert mine == theirs, (mine, theirs)
                worst = max(worst, abs(mine - theirs))
                if other:
                    c = other["linear_p"](x, y, z)
                    assert np.isclose(mine, c, rtol=1e-8, atol=1e-300), (mine, c, n, p, q, r)
                    worst_c = max(worst_c, abs(mine - c) / max(mine, 1e-300))
                n_cases += 1
    print(f"linear_p: the copy equals block_graph's (the PC's audited copy) exactly on {n_cases} full-rank cases"
          + (f"; the cluster's original within relative {worst_c:.1e}" if other else "; cluster original not given"))


def world(key, strength=1.0, a=0.756, b=0.318):
    clin, zg, znfl, head, agedir = NZ.parts(key, NZ.N_SUB)
    v = float(np.var(a * zg + b * znfl))
    blk = NZ.block(key, "E512", 42, strength, zg, znfl, head, agedir, a, b, v)
    return clin, blk


def test_fisherz_and_pc():
    from causallearn.utils.cit import FisherZ

    clin, blk = world((90, 0))
    x = S.standardize(np.column_stack([blk[:, :1], clin]))
    names = [S.IMAGE] + NZ.OTHERS
    groups = [[i] for i in range(x.shape[1])]
    test, fz = S.BlockTest(x, groups), FisherZ(x)
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.choice(x.shape[1], 2, replace=False)
        cond = sorted(rng.choice([k for k in range(x.shape[1]) if k not in (i, j)], rng.integers(0, 5), replace=False))
        assert test(i, j, cond) == fz(int(i), int(j), [int(c) for c in cond])
    same = []
    for k in range(6):
        clin, blk = world((91, k))
        x1 = np.column_stack([blk[:, :1], clin])
        _, mine, _ = S.run_block_pc(S.standardize(x1), groups, names)
        same.append(mine == S232.run_pc_t(x1, names)[1])
        xc = clin
        _, mine, _ = S.run_block_pc(S.standardize(xc), [[i] for i in range(xc.shape[1])], NZ.OTHERS)
        same.append(mine == S232.run_pc_t(xc, NZ.OTHERS)[1])
    assert all(same), same
    print(f"BlockTest: equals causal-learn's Fisher z on 200 one-column tests; run_block_pc equals run_pc_t on "
          f"{len(same)} graphs (with and without a one-column image)")


def edges_of(cg, names):
    g, edges = cg.G.graph, []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if g[i, j] != 0 or g[j, i] != 0:
                mark = "->" if (g[i, j] == -1 and g[j, i] == 1) else "<-" if (g[i, j] == 1 and g[j, i] == -1) else "--"
                edges.append([names[i], mark, names[j]])
    return edges


def test_sink():
    import sink_pc
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    names = [S.IMAGE] + NZ.OTHERS
    groups = [[i] for i in range(len(names))]
    same, differs = [], 0
    for k in range(8):
        clin, blk = world((92, k), a=1.2, b=0.6)
        z = S.standardize(np.column_stack([blk[:, :1], clin]))
        _, mine, _ = S.run_block_pc(z, groups, names, sink="cognition")
        nodes = [GraphNode(f"X{i + 1}") for i in range(len(names))]
        bk = BackgroundKnowledge()
        for node, name in zip(nodes, names):
            bk.add_node_to_tier(node, S.tier_of(name))
        bk.forbid_within_tier(0)
        theirs = edges_of(sink_pc.pc_sinks(z, S.ALPHA, bk, sinks=[names.index("cognition")]), names)
        same.append(mine == theirs)
        differs += mine != S.run_block_pc(z, groups, names)[1]
    assert all(same), same
    assert differs, "the sink never changed a graph: the test does not reach the sink path"
    print(f"sink: run_block_pc with cognition as the sink equals stage 237's sink_pc on {len(same)} graphs "
          f"({differs} of them differ from the plain graph)")


def test_planted():
    names = [S.IMAGE] + NZ.OTHERS
    groups = [list(range(S.K))] + [[S.K + i] for i in range(len(NZ.OTHERS))]
    clin, blk = world((93, 0), strength=1.0, a=1.5, b=0.5)
    marks, edges = S.image_graph(np.column_stack([blk, clin]), groups, names, None, None)
    assert "cognition" in marks and edges is not None, marks
    clin, blk = world((93, 1), strength=0.0)
    marks0, _ = S.image_graph(np.column_stack([blk, clin]), groups, names, None, None)
    assert not set(marks0) & set(S.DISEASE), marks0
    print(f"planted: a block carrying the cognition factor is adjacent to {sorted(marks)}; one without it to "
          f"{sorted(marks0)}")


def test_verdict():
    assert (S.ADDS, S.NONE) == (0.5, 0.5)  # the rules' lines since 18 Dec 15:26
    assert S.verdict([0.5, 0.5, 0.5]) == "training adds links"
    assert S.verdict([0.5, 0.5, 0.49]) == "unresolved"
    assert S.verdict([0.5, 0.49, 0.49]) == "training adds none"
    assert S.verdict([0.49, 0.49, 3.0]) == "training adds none"
    assert S.words([0.7, 0.7, 0.1]) == "robust" and S.words([0.69, 0.9, 0.49]) == "moderate"
    assert S.words([0.49, 0.2, 0.9]) == "fragile"
    f = {d: 0.5 for d in S.DISEASE}
    arms = {"E512": {str(s): {"T1": {"f": dict(f, nfl=1.0)}} for s in S.SEEDS},
            "U512": {str(s): {"T1": {"f": dict(f, nfl=0.0, age=1.0)}} for s in S.SEEDS}}
    assert S.deltas_of(arms, S.DISEASE) == [1.0, 1.0, 1.0]
    print("verdict: adds >= .5 in all seeds, none < .5 in two, unresolved with one seed below, at their margins; "
          "words .70/.50; deltas_of over the disease nodes only")


def make_bank(path, sizes=(30, 10, 8)):
    path.mkdir(parents=True, exist_ok=True)
    k = 0
    for split, m in zip(S.SPLITS, sizes):
        np.save(path / f"{split}_ids.npy", np.array([f"T{k + i:04d}" for i in range(m)]))
        k += m
    return path


def make_export(path, bank, rng, units=512, z=None, w=0.0, low_rank=None, step=20000):
    parts = {}
    off = 0
    mix = rng.standard_normal((low_rank, units)) if low_rank else None  # one mixing for every split
    for split in S.SPLITS:
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        n = len(ids)
        if low_rank:
            code = rng.standard_normal((2, n, low_rank)) @ mix
        else:
            code = rng.standard_normal((2, n, units))
        if z is not None:
            code[:, :, :3] += w * z[off:off + n, :1]
        parts[f"code_{split}"] = code.astype(np.float32)
        parts[f"ids_{split}"] = ids
        off += n
    np.savez(path, meta=json.dumps({"run": "stand-in", "step": step, "units": units}), **parts)


def expect_raise(fn, words):
    try:
        fn()
    except ValueError as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")


def test_load_code(out):
    bank = make_bank(out / "mini_bank")
    rng = np.random.default_rng(5)
    make_export(out / "good.npz", bank, rng)
    code = S.load_code(out / "good.npz", bank)
    assert code.shape == (2, 48, 512) and code.dtype == np.float64 and S.export_step(out / "good.npz") == 20000
    c = S.cut(code, 30)
    assert c.shape == (2, 48, S.K)
    e = dict(np.load(out / "good.npz"))
    for name, change, words in (
            ("order", lambda d: d.update(ids_val=d["ids_val"][::-1]), "does not hold the bank's val subjects"),
            ("missing", lambda d: d.pop("ids_test"), "does not hold the bank's test subjects"),
            ("view", lambda d: d.update(code_train=d["code_train"][:1]), "code_train is missing, misshapen"),
            ("nan", lambda d: d["code_val"].__setitem__((1, 2, 3), np.nan), "code_val is missing, misshapen or not")):
        d = copy.deepcopy(e)
        change(d)
        np.savez(out / f"bad_{name}.npz", **d)
        expect_raise(lambda: S.load_code(out / f"bad_{name}.npz", bank), words)
    make_export(out / "low.npz", bank, rng, low_rank=10)
    blk = S.cut(S.load_code(out / "low.npz", bank), 30)[0]
    rank, _ = S.block_rank(blk)
    assert rank == 10, rank
    full, share = S.block_rank(c[0])
    assert full == S.K, (full, share)
    print(f"load_code: the bank's subjects in its order, two views, finite; another order, a missing split, one view "
          f"and a NaN each raise; a code of rank 10 cuts to rank {rank} under G3's check")


def expect_stop(argv, words):
    try:
        S.main(argv)
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads(Path(argv[0]).read_text())["stopped"]


def end_to_end(out, jobs):
    bank, work = T25.build(out)
    A1.main(T25.args(out, work, "score_cov40.json") + ["--coverage", "0.40"])
    assert "stopped" not in json.loads((out / "score_cov40.json").read_text())
    common = ["--codes", str(out / "long"), "--work", str(work), "--bank", str(out / "bank"), "--jobs", str(jobs),
              "--subjects-from-bank", "--quick"]
    S232.main([str(out / "score232.json"), "--stage225-a1", str(out / "score_cov40.json")] + common)
    ref232 = json.loads((out / "score232.json").read_text())
    assert "stopped" not in ref232 and ref232["resamples"] == 3, ref232.get("stopped")
    pair = ["--merge", "csf_ptau,csf_tau"]
    S237.main([str(out / "score237.json"), "--stage225-a1", str(out / "score_cov40.json"), "--stage232",
               str(out / "score232.json")] + pair + common)
    ref237 = json.loads((out / "score237.json").read_text())
    assert "stopped" not in ref237, ref237.get("stopped")
    ex = out / "exports263"
    ex.mkdir(exist_ok=True)
    with np.load(work / "inputs.npz", allow_pickle=True) as w:
        z = np.asarray(w["z"], np.float64)
    for s in S.SEEDS:
        make_export(ex / f"E512_s{s}.npz", out / "bank", np.random.default_rng([263, 1, s]), z=z, w=3.0)
        make_export(ex / f"U512_s{s}.npz", out / "bank", np.random.default_rng([263, 2, s]), step=0)

    def args(name, r232="score232.json", r237="score237.json", e512="E512_s{}.npz", u512="U512_s{}.npz"):
        return [str(out / name), "--stage225-a1", str(out / "score_cov40.json"), "--stage232", str(out / r232),
                "--stage237", str(out / r237), "--e512", str(ex / e512), "--u512", str(ex / u512)] + pair + common

    S.main(args("score.json"))
    S.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    g = rep["gate"]
    assert g["boxes_equal"] and all(g["graphs_equal"].values()) and all(g["b0_b_equal_237"].values()), g
    assert max(g["corr_max_difference"].values()) < 1e-12 and all(g["factory_equals_pc"].values()), g
    assert all(x["rank"] == S.K and x["finite"] and x["units"] == 512 for x in g["exports"].values()), g["exports"]
    assert len(g["exports"]) == 12 and len(g["factory_equals_pc"]) == 4
    for part in ("arms", "r263", "node_words", "described_deltas", "partial_r2", "acquisition_r2", "disease",
                 "trained_on", "held_out"):
        assert part in rep, f"the report lacks {part}"
    assert rep["nodes"][0] == S.IMAGE and rep["nodes"][-1] == "cognition" and S237.TAU in rep["nodes"]
    for arm in S.ARMS:
        for s in map(str, S.SEEDS):
            assert set(rep["arms"][arm][s]) == set(S.VARIANTS)
            assert all(len(v) == 3 for v in rep["arms"][arm][s]["T1"]["linked"].values())
    assert set(rep["described_deltas"]) == {"sink", "FLAIR"} and len(rep["partial_r2"]) == 12
    assert rep["trained_on"] + rep["held_out"] == rep["subjects"]
    text = (out / "rules.txt").read_text()
    assert "_S_" not in json.dumps(rep) and "rule R263:" in text and "-- gates: G1 True" in text, text[:400]
    print(f"end to end: passes; G1-G4 hold; R263 {rep['r263']['verdict']} (deltas {rep['r263']['deltas']}; stand-in, "
          f"n = {rep['subjects']}, {rep['trained_on']} in training, quick)")

    bad = copy.deepcopy(ref237)
    bad["variants"]["1"]["b"]["linked"][0] = not bad["variants"]["1"]["b"]["linked"][0]
    (out / "s237_flip.json").write_text(json.dumps(bad))
    expect_stop(args("bad_flip.json", r237="s237_flip.json"), "G2: stage 237's graphs b0 and b")
    bad = copy.deepcopy(ref232)
    m = np.array(bad["corr"]["by_seed"]["1"])
    m[0, 1] += 1e-6
    m[1, 0] += 1e-6
    bad["corr"]["by_seed"]["1"] = m.tolist()
    (out / "s232_corr.json").write_text(json.dumps(bad))
    expect_stop(args("bad_corr.json", r232="s232_corr.json"), "G1: the correlation matrices differ")
    (out / "s237_n.json").write_text(json.dumps(dict(ref237, resamples=100)))
    expect_stop(args("bad_n.json", r237="s237_n.json"), "G2: stage 237's result is unusable")
    e = dict(np.load(ex / "E512_s1.npz"))
    e["ids_train"] = e["ids_train"][[1, 0] + list(range(2, len(e["ids_train"])))]
    np.savez(ex / "E512o_s1.npz", **e)
    for s in (42, 2):
        shutil.copyfile(ex / f"E512_s{s}.npz", ex / f"E512o_s{s}.npz")
    expect_stop(args("bad_order.json", e512="E512o_s{}.npz"), "G3: E512 s1")
    make_export(ex / "U512r_s42.npz", out / "bank", np.random.default_rng(7), low_rank=10, step=0)
    for s in (1, 2):
        shutil.copyfile(ex / f"U512_s{s}.npz", ex / f"U512r_s{s}.npz")
    expect_stop(args("bad_rank.json", u512="U512r_s{}.npz"), "not finite or not of rank")
    expect_stop(args("bad_swap.json", e512="U512_s{}.npz", u512="E512_s{}.npz"), "G3: E512 s42: 512 units at step 0")
    print("checks: a flipped stage 237 outcome stops the job (G2); a correlation moved by 1e-6 stops it (G1); another "
          "number of subsamples stops it; an export in another order stops it (G3); a rank-10 export stops it (G3); "
          "swapped arms stop it (G3, by the exports' steps)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--cluster-block-graph")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--unit-only", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_linear_p(a.cluster_block_graph)
    test_fisherz_and_pc()
    test_sink()
    test_planted()
    test_verdict()
    test_load_code(out)
    if not a.unit_only:
        end_to_end(out, a.jobs)
    print("TEST SCORE263 PASSES" + (" (unit tests only)" if a.unit_only else ""))
