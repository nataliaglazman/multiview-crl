"""Stage 203's scorer on stand-ins (no ADNI data).

1. Helpers: kernel_pred at scale 1 is crop_gate.kernel_r2; group_reads on a 64-wide block is read_crop's row;
   geometric_seed at seed 156 is stage 156's geometric; grids_differ flags identical grids; blocks have the set widths;
   R203's verdicts on either side of the .05 gain.
2. End to end on stage 200's stand-in builder (stage 197's fake bank, 112 subjects on a 40^3 grid, fake stage 156 work
   folder with grid parcels, fake stretch maps) with stage 200's scorer run on it for the parity reads: every check
   passes, every part of the report is there, the widths are the rules', no ID-like string appears and the rules
   print. The reads at n = 112 mean nothing.
3. The parity check bites: with stage 200's GEO64_35 read moved by .1, the job stops before reading the sets.

    python test_score203.py OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage200"), str(HERE.parent / "stage197")]
import test_score200 as T200  # noqa: E402  (puts stage197, stage179, stage156 and the repo's folder on sys.path)
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score200 as SC200  # noqa: E402
import score203 as SC  # noqa: E402

WIDTHS = {"P": 704, "S": 1536, "W704": 704, "W1536": 1536, "G512": 512}


def test_helpers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(90, 64))
    y = x[:, 0] + 0.5 * rng.normal(size=90)
    t, p = SC.kernel_pred(x, y, 1.0)
    assert abs(SC.r2(t, p) - G.kernel_r2(x, y)) < 1e-12, (SC.r2(t, p), G.kernel_r2(x, y))

    groups = {"A": [0, 1], "B": [2]}
    z = np.column_stack([x[:, 0] + rng.normal(size=90), x[:, 1] + rng.normal(size=90), rng.normal(size=90)])
    unique = z - z.mean(0)
    _, _, row = R.read_crop("c", "STRETCH", x, z, unique, groups, 1)
    preds = {}
    for kind, tgt in (("raw", z), ("unique", unique)):
        for j in range(3):
            *_, tt, pp = SC.predict(("X", "kernel", kind, j, x, tgt[:, j]))
            preds[(kind, j)] = (tt, pp)
    mine = SC.group_reads(preds, groups, {"raw": z.var(0), "unique": unique.var(0)})
    for kind in ("raw", "unique"):
        for g in groups:
            assert abs(mine[kind][g] - row[kind][g]) < 1e-12, (kind, g, mine[kind][g], row[kind][g])

    domain = np.zeros((20, 20, 20), bool)
    domain[3:17, 2:18, 4:16] = True
    assert np.array_equal(SC.geometric_seed(domain, 8, R.SEED), R.geometric(domain, 8))
    labels = {"GEO64": SC.geometric_seed(domain, 64, 156)}
    labels["GEO64b"] = labels["GEO64c"] = labels["GEO64"]
    assert not SC.grids_differ(labels, domain)[1]
    labels["GEO64b"], labels["GEO64c"] = SC.geometric_seed(domain, 64, 157), SC.geometric_seed(domain, 64, 158)
    ari, ok = SC.grids_differ(labels, domain)
    assert ok, ari

    masks = {n: {f"{n}_{i:02d}": None for i in range(k)} for n, (k, _) in SC.GRIDS.items()}
    feats = {c: np.zeros((5, 64)) for n in masks for c in masks[n]}
    for s, spec in SC.SETS.items():
        assert SC.block(feats, masks, spec).shape[1] == WIDTHS[s], s

    def verdict(p_m, p_d):
        reads = {"P": {"unique": {"MTL": p_m, "DGM": p_d}}, "W704": {"unique": {"MTL": 0.1, "DGM": 0.3}},
                 "S": {"unique": {"MTL": 0.1, "DGM": 0.3}}, "W1536": {"unique": {"MTL": 0.1, "DGM": 0.3}}}
        return SC.verdicts(reads)["P"]["verdict"]

    assert verdict(0.16, 0.36) == "helps (MTL, DGM)"
    assert verdict(0.16, 0.34) == "helps (MTL)"
    assert verdict(0.14, 0.36) == "helps (DGM)"
    assert verdict(0.14, 0.34) == "does not"
    print("helpers: kernel_r2 and read_crop reproduced at scale 1; seed 156 is geometric; identical grids flagged; "
          f"widths {WIDTHS}; verdicts on either side of .05; stand-in grids' ARI {ari}")


def args(out, work, cached, name):
    return [str(out / name), "--work", str(work), "--bank", str(out / "bank"), "--maps", str(out / "maps"),
            "--cached200", str(cached), "--jobs", "8", "--subjects-from-bank"]


def test_end_to_end(out):
    bank, work, maps = T200.build(out)
    SC200.main(T200.args(out, work, "score200.json"))
    SC.main(args(out, work, out / "score200.json", "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("ari", "sizes", "parity", "widths", "reads", "r203", "best200"):
        assert part in rep, f"the report lacks {part}"
    assert rep["widths"] == WIDTHS, rep["widths"]
    for readout in ("kernel", "linear"):
        assert set(rep["reads"][readout]) == set(SC.SETS)
    for s in SC.RULES:
        for g in SC.RULE_GROUPS:
            lo, hi = rep["r203"][s]["intervals"][g]
            assert lo <= hi and np.isfinite([lo, hi]).all(), (s, g, lo, hi)
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    text = (out / "rules.txt").read_text()
    assert "rule R203 the pyramid:" in text and "rule R203 several grids:" in text
    print("end to end: passes;", "; ".join(f"{v['label']} {v['verdict']}" for v in rep["r203"].values()),
          "(stand-in, n = 112)")
    return work


def test_parity_check(out, work):
    cached = json.loads((out / "score200.json").read_text())
    cached["stretch"]["GEO64"]["GEO64_35"]["unique"]["DGM"] += 0.1
    bad = out / "score200_bad.json"
    bad.write_text(json.dumps(cached))
    try:
        SC.main(args(out, work, bad, "score_bad.json"))
    except SystemExit as e:
        assert "recompute" in str(e), e
    else:
        raise AssertionError("the moved stage 200 read was not caught")
    rep = json.loads((out / "score_bad.json").read_text())
    assert "recompute" in rep["stopped"] and "reads" not in rep
    print("parity check: a stage 200 read moved by .1 stops the job before the sets are read")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_helpers()
    work = test_end_to_end(out)
    test_parity_check(out, work)
    print("TEST SCORE203 PASSES")
