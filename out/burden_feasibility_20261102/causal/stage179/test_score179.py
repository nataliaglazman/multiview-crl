"""Stage 179's scorer on stand-ins (no ADNI data): a fake stage 156 work folder (targets z, acquisition one-hots, 64
components per GEO16 parcel and view, a C20 code, facts.json, and GEO16.json from stage 156's own step_a) over a fake
bank's subjects, and the fake bank run's export as one seed's three exports. Runs score179.py end to end with
--subjects-from-bank (the cluster rebuilds stage 156's subjects instead), then its rules.

    python test_score179.py FAKE_BANK_DIR FAKE_EXPORT OUT_DIR
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage156"))
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402


def main(bank, export, out):
    bank, out = Path(bank), Path(out)
    work, exports = out / "work", out / "exports"
    work.mkdir(parents=True, exist_ok=True)
    exports.mkdir(parents=True, exist_ok=True)
    where = R.bank_index(bank)
    n = len(where)
    rng = np.random.default_rng(179)
    groups = R.column_groups()
    k = sum(len(c) for c in groups.values())
    latent = rng.standard_normal((n, 6))
    z = G.standardized(latent @ rng.standard_normal((6, k)) + 0.5 * rng.standard_normal((n, k)))
    acq = np.eye(4)[rng.integers(0, 4, n)]
    feats = {}
    for i in range(16):
        for v in ("T1", "FLAIR"):
            feats[f"GEO16_{i:02d}_{v}"] = latent @ rng.standard_normal((6, 64)) + rng.standard_normal((n, 64))
    c20 = np.stack([latent @ rng.standard_normal((6, 20)) + 0.3 * rng.standard_normal((n, 20)) for _ in range(2)])
    np.savez(work / "inputs.npz", z=z, acq=acq, labels=np.zeros((n, 1)), base=np.zeros((n, 2)),
             geometry=np.zeros((n, 1)), code__C20_s42=c20, **{f"feat__{k_}": v for k_, v in feats.items()})
    facts = {"crops": {"GEO16": {f"GEO16_{i:02d}": 5000 for i in range(16)}}}
    (work / "facts.json").write_text(json.dumps(facts))
    zz, _, ff, _ = R.load_work(work)
    step, _ = R.step_a(ff, R.set_crops("GEO16", ff), zz, groups, facts["crops"]["GEO16"], 6)
    (work / "GEO16.json").write_text(json.dumps({"step_a": step}))
    for kind in ("trained", "at20000", "untrained"):
        shutil.copy(export, exports / f"s42_{kind}.npz")
    cmd = [sys.executable, str(HERE / "score179.py"), str(out / "score.json"), "--work", str(work), "--exports",
           str(exports), "--bank", str(bank), "--seeds", "42", "--jobs", "6", "--subjects-from-bank"]
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(HERE / "score179.py"), "rules", str(out / "score.json"), "--summary",
                    str(out / "rules.txt")], check=True)
    rep = json.loads((out / "score.json").read_text())
    assert rep["subjects"] == n and "a179" in rep and "map" in rep, "the report lacks a part"
    assert not any(c.isdigit() and "_S_" in c for c in json.dumps(rep)), "an ID-like string in the report"
    print("TEST SCORE179 PASSES")


if __name__ == "__main__" and sys.argv[1:2] != ["verdict"]:
    main(*sys.argv[1:4])


def test_verdict_and_entries():
    """A179's entries, gains and verdict on made-up reads (no data): run with ``python test_score179.py verdict``."""
    import score179 as S

    groups = ["GLOBAL", "VENT", "MTL"]
    seeds = [42, 1, 2]

    def row(x):
        return {v: {"unique": {g: x[g] for g in groups}, "raw": {g: x[g] for g in groups}} for v in ("T1", "FLAIR")}

    comp = {f"GEO16_{k:02d}": row({"GLOBAL": 0.30, "VENT": 0.05, "MTL": 0.02}) for k in range(16)}
    blocks = {str(s): {"trained": {f"g{k:02d}": row({"GLOBAL": 0.40, "VENT": 0.20, "MTL": 0.01}) for k in range(16)}}
              for s in seeds}
    rep = {"groups": groups, "seeds": seeds, "components": comp, "blocks": blocks}
    sm = S.summarize(rep)
    assert len(sm["entries"]) == 32, len(sm["entries"])  # GLOBAL and VENT in every parcel; MTL in none
    assert abs(sm["median_gain"] - 0.125) < 1e-9 and sm["gaining"] == 32, sm
    assert sm["verdict"] == "the trained parcels read their regions better than their fixed-voxel components"
    assert S.verdict_a179([-0.06, -0.1, 0.2]) == "worse"
    assert S.verdict_a179([0.06, 0.07, -0.01, -0.02]) == "no different"  # median .025
    assert S.verdict_a179([0.06, 0.07, 0.08, -0.5]) == "the trained parcels read their regions better than their fixed-voxel components"
    assert S.verdict_a179([0.06, 0.07, -0.01, 0.08, -0.02, -0.03]) == "no different"  # median .025 under .05
    assert S.verdict_a179([]).startswith("not read")
    print("TEST VERDICT PASSES")


if len(sys.argv) > 1 and sys.argv[1] == "verdict":
    test_verdict_and_entries()
