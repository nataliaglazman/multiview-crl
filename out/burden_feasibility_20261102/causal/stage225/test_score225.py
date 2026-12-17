"""Stage 225's scorer on stand-ins (no ADNI data).

1. The clinical table keeps variables by coverage and drops the least observed until enough complete cases remain.
2. The tiered PC finds a planted box -> cognition edge, orients it away from cognition, leaves an unrelated box out,
   and never points anything into age; the permutation null finds fewer box-cognition adjacencies than the truth.
3. R225's verdict on either side of its lines.
4. The first shared direction is stage 221's shared part's best direction (it holds a planted shared latent).
5. End to end on stage 213's stand-in world (n = 112; 5 permutations, 50 complete cases, for time): the report is
   complete, no ID-like string appears, the rules print; damaged codes stop the job.

    python test_score225.py OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage221"), str(HERE.parent / "stage213"), str(HERE.parent / "stage212"),
                str(HERE.parent / "stage197"), str(D), str(D.parent / "regional_pilot_20261028" / "shim"),
                str(D.parents[1])]
import test_score221 as T21  # noqa: E402  (stage 221's stand-ins; puts stage 213's world on the path)
import score225 as SC  # noqa: E402
import region_adni as R  # noqa: E402

LAB = list(R.STEP_C_LABELS)


def test_clinical():
    rng = np.random.default_rng(0)
    n = 1000
    labels = rng.standard_normal((n, len(LAB)))
    for name, frac in (("tau_meta_temporal", 0.3), ("csf_tau", 0.72), ("csf_ptau", 0.75), ("nfl", 0.9)):
        labels[rng.random(n) > frac, LAB.index(name)] = np.nan
    base = np.column_stack([rng.normal(73, 7, n), rng.integers(0, 2, n)])
    clin, ok, observed, dropped = SC.clinical_table(labels, LAB, base, min_cases=600)
    assert "tau_meta_temporal" not in clin and "observed" in dropped["tau_meta_temporal"]
    assert ok.sum() >= 600 and "age" in clin and "male" in clin
    assert "csf_tau" not in clin and "complete cases" in dropped["csf_tau"], dropped
    print(f"clinical: coverage cut and complete-case drops work ({int(ok.sum())} cases; dropped {sorted(dropped)})")


def planted(n=800, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.normal(0, 1, n)
    male = rng.integers(0, 2, n).astype(float)
    box1 = 0.6 * age + rng.normal(0, 1, n)
    box2 = rng.normal(0, 1, n)
    box3 = 0.7 * box1 + rng.normal(0, 1, n)
    mmse = 0.7 * box1 + rng.normal(0, 1, n)
    adas = 0.6 * mmse + rng.normal(0, 1, n)
    data = np.column_stack([box1, box2, box3, age, male, mmse, adas])
    return data, ["box001", "box002", "box003", "age", "male", "mmse", "adas13"]


def test_pc():
    data, names = planted()
    adj, edges = SC.run_pc(data, names)
    bc = SC.box_cognition(adj)
    assert ("box001", "mmse") in bc and not any("box002" in e for e in bc), (bc, edges)
    for a, mark, b in edges:
        assert not (b == "age" and mark == "->") and not (a == "age" and mark == "<-"), edges
        if {a, b} == {"box001", "mmse"}:
            assert (a, mark, b) in (("box001", "->", "mmse"), ("mmse", "<-", "box001")), (a, mark, b)
    null = [SC.permuted_count(data, names, [0, 1, 2], p) for p in range(10)]
    assert len(bc) > np.percentile(null, 95), (bc, null)
    print(f"PC: planted box001 -> mmse found and oriented, box002 left out, nothing into age; null {null} "
          f"against {len(bc)}")


def test_verdict():
    def g(obs, n95, edges):
        return {"observed": obs, "null95": n95, "box_cognition": edges}
    e1, e2, e3 = ["box001", "mmse"], ["box002", "faq"], ["box003", "cdrsb"]
    v = SC.verdict({"42": g(3, 1, [e1, e2]), "1": g(2, 1, [e1, e2]), "2": g(0, 1, [])})
    assert v["verdict"] == "a stable box-to-cognition graph", v
    v = SC.verdict({"42": g(3, 1, [e1, e2]), "1": g(2, 1, [e3]), "2": g(0, 1, [])})
    assert v["verdict"] == "edges, not stable", v
    v = SC.verdict({"42": g(3, 1, [e1]), "1": g(1, 1, [e1]), "2": g(0, 1, [])})
    assert v["verdict"] == "no box-to-cognition graph", v
    print("verdict: beyond chance in 2 seeds and half the adjacencies in two seeds")


def test_first_direction():
    rng = np.random.default_rng(0)
    x, y, z = T21.curved_views(rng, 2)
    v, ag = SC.first_direction(x[:T21.N_TR], y[:T21.N_TR], x[T21.N_TR:], y[T21.N_TR:])
    feats = np.column_stack([z, np.sin(z), z ** 2 - 1])
    r2 = 1 - np.linalg.lstsq(np.column_stack([np.ones(len(v)), feats]), v, rcond=None)[1][0] / ((v - v.mean()) ** 2).sum()
    assert ag > 0.9 and r2 > 0.9, (ag, r2)
    v2, _ = SC.first_direction(*(rng.standard_normal((m, 32)) for m in (T21.N_TR, T21.N_TR, T21.N_HO, T21.N_HO)))
    assert v2 is None
    print(f"first direction: held-out agreement {ag:.2f}, explained by the planted latents R2 {r2:.2f}; none when "
          "nothing is shared")


def build(out):
    bank, work = T21.build(out)
    rng = np.random.default_rng(225)
    inp = dict(np.load(work / "inputs.npz", allow_pickle=True))
    n = len(inp["z"])
    labels = rng.standard_normal((n, len(LAB)))
    labels[:, LAB.index("mmse")] += inp["z"][:, 0]
    labels[rng.random(n) > 0.3, LAB.index("tau_entorhinal")] = np.nan
    inp["labels"] = labels
    inp["base"] = np.column_stack([rng.normal(73, 7, n), rng.integers(0, 2, n)])
    np.savez(work / "inputs.npz", **inp)
    return bank, work


def args(out, work, name, codes="long"):
    return [str(out / name), "--codes", str(out / codes), "--work", str(work), "--bank", str(out / "bank"),
            "--jobs", "8", "--perms", "5", "--min-cases", "50", "--subjects-from-bank"]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_clinical()
    test_pc()
    test_verdict()
    test_first_direction()
    bank, work = build(out)
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("selection", "clinical", "graphs", "global_check", "edges_seeds", "r225", "naming", "cross_seed_r"):
        assert part in rep, f"the report lacks {part}"
    assert len(rep["selection"]["stability"]) == 32 and "tau_entorhinal" not in rep["clinical"]["kept"]
    assert "_S_" not in json.dumps(rep) and "rule R225:" in (out / "rules.txt").read_text()
    print(f"end to end: passes; {rep['clinical']['subjects']} cases, kept {len(rep['clinical']['kept'])} clinical; "
          f"{rep['r225']['verdict']} (stand-in, n = 112)")
    bad = out / "long_bad"
    shutil.copytree(out / "long", bad, dirs_exist_ok=True)
    e = dict(np.load(bad / "s2_160k.npz"))
    e["val_t1"] = e["val_t1"].copy()
    e["val_t1"][0, 0, 0] = np.nan
    np.savez(bad / "s2_160k.npz", **e)
    try:
        SC.main(args(out, work, "bad.json", codes="long_bad"))
    except SystemExit as err:
        assert "not finite" in str(err), err
    else:
        raise AssertionError("damaged codes not caught")
    print("checks: damaged codes stop the job")
    print("TEST SCORE225 PASSES")
