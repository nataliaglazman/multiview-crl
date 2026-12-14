"""Stage 190's scorer on stand-ins (no ADNI data).

1. End to end: a fake 1 mm bank (40^3) and its 2 mm block means (20^3), the same subjects and order; a fake stage 156
   work folder (targets, acquisition one-hots, GEO16 parcels by stage 156's own geometric(), the 2 mm components by its
   own crop_voxels and pcs, and GEO16.json from its own step_a). score190.py runs with --subjects-from-bank, then its
   rules; the report must hold every part and no ID-like string.
2. The alignment guard: the same, with the 2 mm bank built from the 1 mm scans moved by one voxel. score190.py must
   stop on alignment.
3. R190's verdicts at their thresholds, on made-up reads.

    python test_score190.py OUT_DIR
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage179"), str(HERE.parent / "stage156")]
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score190 as S  # noqa: E402

SPLITS = {"train": 80, "val": 16, "test": 16}
EDGE = 40


def fake_scans(rng, n, latent):
    """1 mm scans per view: a ball of tissue whose smooth patterns follow the latents, plus a 1-voxel checkerboard
    (fine detail that 2 mm block means cancel) scaled by latent 0."""
    c = (np.indices((EDGE,) * 3) - (EDGE - 1) / 2) / (EDGE / 2)
    ball = (c ** 2).sum(0) < 0.8 ** 2
    smooth = [np.cos(np.pi * (k + 1) * c[k % 3] + k) for k in range(6)]
    checker = (-1.0) ** np.indices((EDGE,) * 3).sum(0)
    out = {}
    for view in ("t1", "flair"):
        mix = rng.standard_normal((6, 6))
        x = np.einsum("nk,kxyz->nxyz", latent @ mix, np.stack(smooth)) + 3.0
        x += 0.8 * latent[:, :1, None, None] * checker + 0.3 * rng.standard_normal((n,) + (EDGE,) * 3)
        out[view] = (x * ball).astype(np.float32)
    return out


def write_bank(path, ids, scans):
    path.mkdir(parents=True, exist_ok=True)
    start = 0
    for split, n in SPLITS.items():
        np.save(path / f"{split}_ids.npy", np.array(ids[start:start + n], dtype=object), allow_pickle=True)
        for view, x in scans.items():
            np.save(path / f"{split}_{view}.npy", x[start:start + n])
        start += n


def build(out, misaligned=False):
    rng = np.random.default_rng(190)
    n = sum(SPLITS.values())
    ids = [f"stand{i:04d}" for i in range(n)]
    latent = rng.standard_normal((n, 6))
    scans1 = fake_scans(rng, n, latent)
    bank1, bank2 = out / "bank1", out / "bank2"
    write_bank(bank1, ids, scans1)
    moved = {v: np.roll(x, 1, axis=1) if misaligned else x for v, x in scans1.items()}
    scans2 = {v: np.stack([S.block_means(s) for s in x]).astype(np.float32) for v, x in moved.items()}
    write_bank(bank2, ids, scans2)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    groups = R.column_groups()
    k = sum(len(c) for c in groups.values())
    z = G.standardized(latent @ rng.standard_normal((6, k)) + 0.7 * rng.standard_normal((n, k)))
    acq = np.eye(4)[rng.integers(0, 4, n)]
    domain = (scans2["t1"] != 0).all(0)
    parcels = R.geometric(domain, 16)
    masks = {f"GEO16_{i:02d}": parcels == i for i in range(16)}
    vox, _ = R.crop_voxels(bank2, masks)
    where = R.bank_index(bank2)
    feats = {}
    for c in masks:
        for v in R.VIEWS:
            per = {sp: vox[(sp, v)][c] for sp in SPLITS}
            rows = np.stack([per[where[s][0]][where[s][1]] for s in ids])
            feats[f"{c}_{v}"] = R.pcs(per["train"], rows)
    np.savez(work / "inputs.npz", z=z, acq=acq, labels=np.zeros((n, 1)), base=np.zeros((n, 2)),
             geometry=np.zeros((n, 1)), **{f"feat__{c}": v for c, v in feats.items()})
    np.savez_compressed(work / "parcels.npz", GEO16=parcels, domain=domain)
    facts = {"crops": {"GEO16": {c: int(m.sum()) for c, m in masks.items()}}}
    (work / "facts.json").write_text(json.dumps(facts))
    zz, _, ff, _ = R.load_work(work)
    step, _ = R.step_a(ff, R.set_crops("GEO16", ff), zz, groups, facts["crops"]["GEO16"], 6)
    (work / "GEO16.json").write_text(json.dumps({"step_a": step}))
    return work, bank1, bank2


def run(out, work, bank1, bank2):
    cmd = [sys.executable, str(HERE / "score190.py"), str(out / "score.json"), "--work", str(work), "--bank2",
           str(bank2), "--bank1", str(bank1), "--jobs", "6", "--subjects-from-bank"]
    path = [str(HERE), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path + [os.environ.get("PYTHONPATH", "")])}
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def test_end_to_end(out):
    work, bank1, bank2 = build(out)
    res = run(out, work, bank1, bank2)
    print(res.stdout[-2000:], res.stderr[-2000:])
    assert res.returncode == 0, "score190.py failed on aligned stand-ins"
    path = [str(HERE), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path + [os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, str(HERE / "score190.py"), "rules", str(out / "score.json"), "--summary",
                    str(out / "rules.txt")], check=True, env=env)
    rep = json.loads((out / "score.json").read_text())
    for part in ("alignment", "voxels", "two_mm", "one_mm", "acquisition", "r190"):
        assert part in rep, f"the report lacks {part}"
    assert all(rep["voxels"]["one_mm"][c] == 8 * rep["voxels"]["two_mm"][c] for c in rep["voxels"]["two_mm"])
    assert min(min(v["r"]) for v in rep["alignment"].values()) > 0.999
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    print("end to end: passes;", rep["r190"]["verdict"])


def test_alignment_guard(out):
    work, bank1, bank2 = build(out, misaligned=True)
    res = run(out, work, bank1, bank2)
    assert res.returncode != 0 and "alignment fails" in (res.stdout + res.stderr), res.stdout[-1500:] + res.stderr
    print("alignment guard: stops on a one-voxel shift")


def made_up(reads1, reads2, groups):
    def regions(reads):
        return {f"GEO16_{k:02d}": {v: {"unique": {g: reads.get((k, g), 0.0) for g in groups},
                                       "raw": {g: 0.0 for g in groups}} for v in ("T1", "FLAIR")}
                for k in range(16)}
    return {"groups": groups, "one_mm": regions(reads1), "two_mm": regions(reads2)}


def test_verdicts():
    groups = ["GLOBAL", "VENT", "MTL", "THICK", "DGM", "WMH", "ASYM"]
    base = {(3, "GLOBAL"): 0.12, (14, "VENT"): 0.20}
    cases = [
        ({**base, (9, "MTL"): 0.11, (2, "WMH"): 0.105}, "1 mm helps"),
        ({**base, (9, "MTL"): 0.11}, "unresolved"),
        ({(3, "GLOBAL"): 0.18, (14, "VENT"): 0.26}, "1 mm helps"),
        ({(3, "GLOBAL"): 0.16, (14, "VENT"): 0.21}, "1 mm does not help"),
        ({(3, "GLOBAL"): 0.13, (14, "VENT"): 0.22, (9, "MTL"): 0.099}, "1 mm does not help"),
    ]
    for reads1, want in cases:
        got = S.summarize(made_up(reads1, base, groups))["verdict"]
        assert got.startswith(want), f"{reads1}: {got}, wanted {want}"
    print("verdicts: pass at their thresholds")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    test_verdicts()
    test_end_to_end(out / "aligned")
    test_alignment_guard(out / "misaligned")
    print("TEST SCORE190 PASSES")
