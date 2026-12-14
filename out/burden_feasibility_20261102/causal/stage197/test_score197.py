"""Stage 197's stretch maps and scorer on stand-ins (no ADNI data).

1. A fake 2 mm bank on a 40^3 grid (80 training, 16 validation, 16 test subjects; T1 and FLAIR, z-scored over the
   brain by adni_bank.py's standardize, float16): a blurred ball of tissue whose size follows a latent, a central dark
   region (a ventricle) and a small bright structure whose size follows other latents, plus noise. Seven fake
   anatomical crops in the order of stage 156's crops.json. A fake stage 156 work folder: targets for every column of
   stage 156's groups (MTL from the structure's latent, VENT from the ventricle's, the rest mixed), acquisition
   one-hots, and the crops' intensity components by stage 156's own crop_voxels and pcs. The cached ANAT step A
   is stage 156's own step_a on those, written as stage 156's score.json lays it out.
2. registration_image(): background 0, the brain's minimum at 1.
3. stretch197.py builds a template (32 training scans, one round) and every subject's map; score197.py runs with
   --subjects-from-bank and its rules print. The report must hold every part, the parity check must pass, every map is
   finite, and no ID-like string appears. The VENT check is computed but not enforced at n = 112.
4. R197's verdicts at the line, on made-up reads.

    python test_score197.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PATH = [str(HERE), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
sys.path[:0] = PATH
import adni_bank as B  # noqa: E402
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score197 as SC  # noqa: E402
import stretch197 as ST  # noqa: E402

SPLITS = {"train": 80, "val": 16, "test": 16}
GRID = (40, 40, 40)


def anatomy(rng, n):
    c = (np.indices(GRID) - (np.array(GRID)[:, None, None, None] - 1) / 2)
    r = np.sqrt((c ** 2).sum(0))
    lat = rng.standard_normal((n, 4))  # brain size, ventricle, structure, structure 2
    t1, flair, brains = [], [], []
    for i in range(n):
        brain_r = 15 + 1.0 * lat[i, 0]
        vent_r = 4 + 0.6 * lat[i, 1]
        s1 = np.sqrt(((c - np.array([6, -6, -4])[:, None, None, None]) ** 2).sum(0)) < 3.0 + 0.4 * lat[i, 2]
        s2 = np.sqrt(((c - np.array([-5, 4, 2])[:, None, None, None]) ** 2).sum(0)) < 2.5 + 0.3 * lat[i, 3]
        brain = r < brain_r
        x = np.where(brain, 1.0, 0.0) - 0.7 * (r < vent_r) + 0.5 * s1 + 0.4 * s2
        from scipy import ndimage

        x = ndimage.gaussian_filter(x, 0.8) + 0.03 * rng.standard_normal(GRID)
        t1.append(x * brain)
        flair.append((1.2 - x) * brain)
        brains.append(brain)
    return lat, np.stack(t1), np.stack(flair), np.stack(brains)


def masks():
    c = (np.indices(GRID) - (np.array(GRID)[:, None, None, None] - 1) / 2)
    r = np.sqrt((c ** 2).sum(0))
    ball = lambda centre, rad: np.sqrt(((c - np.array(centre)[:, None, None, None]) ** 2).sum(0)) < rad  # noqa: E731
    return {"MT": ball([6, -6, -4], 5), "V": r < 6, "PV": (r >= 6) & (r < 9), "LT": ball([10, 0, -6], 5),
            "CX": (r >= 11) & (r < 15) & (c[2] > 2), "DG": ball([-5, 4, 2], 4.5), "CB": ball([0, -10, -8], 5)}


def build(out):
    rng = np.random.default_rng(197)
    n = sum(SPLITS.values())
    ids = [f"stand{i:04d}" for i in range(n)]
    lat, t1, flair, brains = anatomy(rng, n)
    bank = out / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    start = 0
    for split, k in SPLITS.items():
        sl = slice(start, start + k)
        np.save(bank / f"{split}_ids.npy", np.array(ids[sl], dtype=object), allow_pickle=True)
        for view, x in (("t1", t1), ("flair", flair)):
            z = np.stack([B.standardize(v, b) for v, b in zip(x[sl], brains[sl])]).astype(np.float16)
            np.save(bank / f"{split}_{view}.npy", z)
        start += k
    crops = masks()
    np.savez(out / "crops_anat.npz", **crops)
    groups = R.column_groups()
    k = sum(len(c) for c in groups.values())
    mix = rng.standard_normal((4, k)) * 0.3
    for j in groups["MTL"]:
        mix[2, j] = 1.0
    for j in groups["VENT"]:
        mix[1, j] = 1.0
    for j in groups["DGM"]:
        mix[3, j] = 1.0
    z = G.standardized(lat @ mix + 0.5 * rng.standard_normal((n, k)))
    acq = np.eye(4)[rng.integers(0, 4, n)]
    vox, _ = R.crop_voxels(bank, crops)
    where = R.bank_index(bank)
    feats = {}
    for c in crops:
        for v in R.VIEWS:
            per = {sp: vox[(sp, v)][c] for sp in SPLITS}
            rows = np.stack([per[where[s][0]][where[s][1]] for s in ids])
            feats[f"{c}_{v}"] = R.pcs(per["train"], rows)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "inputs.npz", z=z, acq=acq, labels=np.zeros((n, 1)), base=np.zeros((n, 2)),
             geometry=np.zeros((n, 1)), **{f"feat__{c}": v for c, v in feats.items()})
    zz, _, ff, _ = R.load_work(work)
    order = R.set_crops("ANAT", ff)
    assert order == ["MT", "V", "PV", "LT", "CX", "DG", "CB"], order
    step, _ = R.step_a(ff, order, zz, groups, {c: int(crops[c].sum()) for c in order}, 6)
    (out / "stage156_score.json").write_text(json.dumps({"sets": {"ANAT": {"step_a": step}}}))
    return bank, work


def test_registration_image():
    x = np.zeros((4, 4, 4), np.float32)
    x[1:3, 1:3, 1:3] = [-1.5, 0.5]
    y = ST.registration_image(x)
    assert (y[x == 0] == 0).all() and np.isclose(y[x != 0].min(), 1.0) and np.allclose(y[x != 0], x[x != 0] + 2.5)
    print("registration image: background 0, brain minimum at 1")


def test_end_to_end(out):
    bank, work = build(out)
    ST.TEMPLATE_N, ST.ROUNDS = 32, 1
    ST.build_template(bank, out / "template", workers=16)
    q = ST.register_bank(bank, out / "template", out / "maps", workers=16)
    print("stand-in registration:", {k: v for k, v in q.items() if k != "stage"})
    SC.VENT_CHECK, SC.FLOORED_MAX = -1.0, 1.0
    args = ["dummy", str(out / "score.json"), "--work", str(work), "--bank", str(bank), "--maps", str(out / "maps"),
            "--crops", str(out / "crops_anat.npz"), "--cached156", str(out / "stage156_score.json"), "--jobs", "8",
            "--subjects-from-bank"]
    SC.main(args[1:])
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    for part in ("stretch", "intensity", "r197", "checks", "finite", "quality", "voxels", "floored_fraction"):
        assert part in rep, f"the report lacks {part}"
    assert all(rep["finite"].values())
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    print("end to end: passes;", rep["r197"]["verdict"], "(stand-in, n = 112)")


def test_verdicts():
    def rep(mt, dg):
        stretch = {"MT": {"unique": {"MTL": mt}}, "DG": {"unique": {"DGM": dg}}}
        inten = {"MT": {"T1": {"unique": {"MTL": 0.08}}, "FLAIR": {"unique": {"MTL": 0.04}}},
                 "DG": {"T1": {"unique": {"DGM": 0.14}}, "FLAIR": {"unique": {"DGM": 0.06}}}}
        return SC.summarize(stretch, inten)["verdict"]

    assert rep(0.14, 0.20) == "the stretch maps read more of this anatomy"  # gains .06 and .06
    assert rep(0.14, 0.18) == "partly (MT-MTL)"  # gains .06 and .04
    assert rep(0.12, 0.20) == "partly (DG-DGM)"  # gains .04 and .06
    assert rep(0.12, 0.10) == "they do not"
    print("verdicts: pass on either side of the .05 gain")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_registration_image()
    test_verdicts()
    test_end_to_end(out)
    print("TEST SCORE197 PASSES")
