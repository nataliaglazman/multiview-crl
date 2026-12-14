"""Stage 190's scorer on stand-ins (no ADNI data).

0. The grid (amendment A1): bank_start's offsets equal what adni_bank.py's own block_mean and centre_box do to voxel
   indices, on the real input grid (181 x 217 x 181 into 192^3 at 1 mm and 96^3 at 2 mm) and on the stand-in grid
   below: (-1, 0, -1) on both.
1. End to end: fake scans on a 41 x 49 x 41 input grid, made into a 1 mm bank (44^3) and a 2 mm bank (22^3) by
   adni_bank.py's own block_mean, centre_box and standardize, as its prepare() does (no N4), stored as float16 with
   bank_meta.json. Their boxes are centred 1 mm apart on the two 41-voxel axes, as the real banks' are on the two
   181-voxel axes. A fake stage 156 work folder: targets, acquisition one-hots, GEO16 parcels by stage 156's own
   geometric(), the 2 mm components by its own crop_voxels and pcs, and GEO16.json from its own step_a. score190.py
   runs with --subjects-from-bank, then its rules. The report must hold every part, the offsets, r > .999 on the
   corrected grid and lower on the old one, and no ID-like string.
2. The alignment guard: the same, with the 2 mm bank built from scans moved by one voxel. score190.py must stop on
   alignment.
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
PATH = [str(HERE), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
sys.path[:0] = PATH
import adni_bank as B  # noqa: E402
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score190 as S  # noqa: E402

SPLITS = {"train": 80, "val": 16, "test": 16}
GRID = (41, 49, 41)
RES1, RES2 = 44, 22


def index_offsets(shape, res1, res2):
    """Per axis, the offsets read off adni_bank.py's own block_mean and centre_box run on the voxel indices."""
    ones = np.ones(shape, bool)
    out = []
    for ax in range(3):
        idx = np.indices(shape)[ax].astype(np.float32) + 1
        two = B.centre_box(B.block_mean(idx, ones, 2)[0], res2)
        one = B.centre_box(B.block_mean(idx, ones, 1)[0], res1)
        line2 = two[tuple(slice(None) if a == ax else res2 // 2 for a in range(3))]
        line1 = one[tuple(slice(None) if a == ax else res1 // 2 for a in range(3))]
        offs = {int(np.flatnonzero(line1 == line2[i] - 0.5)[0]) - 2 * i for i in range(res2) if line2[i]}
        assert len(offs) == 1, offs
        out.append(offs.pop())
    return tuple(out)


def test_geometry():
    for shape, res1, res2 in (((181, 217, 181), 192, 96), (GRID, RES1, RES2)):
        want = index_offsets(shape, res1, res2)
        got = tuple(S.bank_start(n, 2, res2) - S.bank_start(n, 1, res1) for n in shape)
        assert got == want == (-1, 0, -1), (shape, got, want)
    print("geometry: offsets (-1, 0, -1) on the real grid and on the stand-in grid, as adni_bank.py does")


def fake_scans(rng, n, latent):
    """Scans per view on the input grid: a ball of tissue whose smooth patterns follow the latents, plus a 1-voxel
    checkerboard (fine detail that 2 mm block means cancel) scaled by latent 0; and the ball, the brain mask."""
    c = (np.indices(GRID) - (np.array(GRID)[:, None, None, None] - 1) / 2) / 20
    ball = (c ** 2).sum(0) < 0.8 ** 2
    smooth = [np.cos(np.pi * (k + 1) * c[k % 3] + k) for k in range(6)]
    checker = (-1.0) ** np.indices(GRID).sum(0)
    out = {}
    for view in ("t1", "flair"):
        mix = rng.standard_normal((6, 6))
        x = np.einsum("nk,kxyz->nxyz", latent @ mix, np.stack(smooth)) + 3.0
        x += 0.8 * latent[:, :1, None, None] * checker + 0.3 * rng.standard_normal((n,) + GRID)
        out[view] = (x * ball).astype(np.float32)
    return out, ball


def bank_scans(scans, mask, k, res):
    """adni_bank.py's prepare() without N4: brain-voxel block means, centre box, z-scored over the brain; float16."""
    out = []
    for x in scans:
        volume, brain = B.block_mean(x, mask, k)
        out.append(B.standardize(B.centre_box(volume, res), B.centre_box(brain, res)))
    return np.stack(out).astype(np.float16)


def write_bank(path, ids, scans, k, res):
    path.mkdir(parents=True, exist_ok=True)
    start = 0
    for split, n in SPLITS.items():
        np.save(path / f"{split}_ids.npy", np.array(ids[start:start + n], dtype=object), allow_pickle=True)
        for view, x in scans.items():
            np.save(path / f"{split}_{view}.npy", x[start:start + n])
        start += n
    grid = {"shape": list(GRID), "spacing_mm": [1.0, 1.0, 1.0], "affine": np.eye(4).tolist()}
    meta = {"input_grid": grid, "spacing_mm": float(k), "block": k, "res": res}
    (path / "bank_meta.json").write_text(json.dumps(meta))


def build(out, misaligned=False):
    rng = np.random.default_rng(190)
    n = sum(SPLITS.values())
    ids = [f"stand{i:04d}" for i in range(n)]
    latent = rng.standard_normal((n, 6))
    scans, ball = fake_scans(rng, n, latent)
    bank1, bank2 = out / "bank1", out / "bank2"
    write_bank(bank1, ids, {v: bank_scans(x, ball, 1, RES1) for v, x in scans.items()}, 1, RES1)
    if misaligned:
        scans, ball = {v: np.roll(x, 1, axis=2) for v, x in scans.items()}, np.roll(ball, 1, axis=1)
    scans2 = {v: bank_scans(x, ball, 2, RES2) for v, x in scans.items()}
    write_bank(bank2, ids, scans2, 2, RES2)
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
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(PATH + [os.environ.get("PYTHONPATH", "")])}
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def test_end_to_end(out):
    work, bank1, bank2 = build(out)
    res = run(out, work, bank1, bank2)
    print(res.stdout[-2000:], res.stderr[-2000:])
    assert res.returncode == 0, "score190.py failed on aligned stand-ins"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(PATH + [os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, str(HERE / "score190.py"), "rules", str(out / "score.json"), "--summary",
                    str(out / "rules.txt")], check=True, env=env)
    rep = json.loads((out / "score.json").read_text())
    for part in ("alignment", "voxels", "two_mm", "one_mm", "acquisition", "r190"):
        assert part in rep, f"the report lacks {part}"
    assert all(rep["voxels"]["one_mm"][c] == 8 * rep["voxels"]["two_mm"][c] for c in rep["voxels"]["two_mm"])
    assert rep["offsets"] == [-1, 0, -1], rep["offsets"]
    al = rep["alignment"]
    assert min(min(v["r"]) for v in al.values()) > 0.999, al
    assert all(max(v["old_grid"]) < min(v["r"]) for v in al.values()), al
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
    test_geometry()
    test_verdicts()
    test_end_to_end(out / "aligned")
    test_alignment_guard(out / "misaligned")
    print("TEST SCORE190 PASSES")
