"""Stage 211's scorer on stand-ins (no ADNI data), on the PC's GPU with the real 3DINO weights (the exported backbone).

1. Helpers: token_of_voxels follows 3DINO's own patch order and the trilinear resize; parcel_weights averages exactly
   the tokens over a parcel's voxels; prepared() sets the background to the brain's lowest value, so it maps to -1;
   kernel_pred is crop_gate.kernel_r2; R211's verdicts fall on either side of the bar and of the twin.
2. End to end on stage 197's stand-in builder (112 fake subjects on a 40^3 grid) with GEO16 parcels added as stage 200's
   builder adds them: every check passes, every part of the report is there, no ID-like string appears and the rules
   print. The reads at n = 112 mean nothing.
3. The checks bite: a moved stage 156 read, a changed fingerprint and an impossible VENT check each stop the job.

    python test_score211.py OUT_DIR ENCODER_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
UPSTREAM = Path.home() / "projects" / "3DINO"
sys.path[:0] = [str(HERE), str(HERE.parent / "stage197"), str(REPO)]
import test_score197 as T7  # noqa: E402  (puts stage179, stage156 and the stage folders' parent on sys.path)
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score211 as SC  # noqa: E402


def test_helpers(encoder):
    import torch
    import torch.nn.functional as F

    model, device = SC.load_model(UPSTREAM, encoder, 0, "cuda")
    x = torch.zeros(1, 1, SC.SIZE, SC.SIZE, SC.SIZE, device=device)
    base = model.backbone.patch_embed(x)
    t = (1, 4, 6)
    x[..., 16 * t[0]:16 * t[0] + 16, 16 * t[1]:16 * t[1] + 16, 16 * t[2]:16 * t[2] + 16] = 1.0
    moved = (model.backbone.patch_embed(x) - base).abs().sum(-1)[0]
    index = (t[0] * SC.GRID + t[1]) * SC.GRID + t[2]
    assert int(moved.argmax()) == index and int((moved > 1e-6).sum()) == 1, (int(moved.argmax()), index)
    assert SC.token_of_voxels((SC.SIZE,) * 3)[16 * t[0] + 3, 16 * t[1] + 3, 16 * t[2] + 3] == index

    shape = (80, 88, 78)
    tok = SC.token_of_voxels(shape)
    rng = np.random.default_rng(0)
    agree = 0
    for _ in range(40):
        v = tuple(int(rng.integers(0, n)) for n in shape)
        ind = torch.zeros((1, 1) + shape)
        ind[(0, 0) + v] = 1.0
        up = F.interpolate(ind, size=(SC.SIZE,) * 3, mode="trilinear", align_corners=False)[0, 0]
        mass = up.reshape(SC.GRID, 16, SC.GRID, 16, SC.GRID, 16).sum((1, 3, 5)).flatten()
        agree += int(int(mass.argmax()) == tok[v])
    assert agree >= 38, f"token_of_voxels agrees with the resize for {agree} of 40 voxels"

    labels = rng.integers(-1, 5, shape)
    w = SC.parcel_weights(labels, 5)
    feats = rng.standard_normal((SC.GRID ** 3, 3))
    for p in range(5):
        brute = feats[tok[labels == p]].mean(0)
        assert np.allclose(w[p] @ feats, brute), p

    owner = SC.token_owner(labels, 5)
    counts = np.zeros((5, SC.GRID ** 3), int)
    for p in range(5):
        counts[p] = np.bincount(tok[labels == p], minlength=SC.GRID ** 3)
    touched = counts.sum(0) > 0
    assert (owner[~touched] == -1).all() and (owner[touched] == counts[:, touched].argmax(0)).all()
    full = rng.standard_normal((3, SC.GRID ** 3, 4))
    keep = np.flatnonzero(owner >= 0)
    dense, own = full[:, keep], owner[owner >= 0]
    for p in range(5):
        assert np.array_equal(dense[:, own == p], full[:, owner == p]), p

    vol = np.zeros((1, 40, 40, 40), np.float32)
    vol[0, 10:30, 10:30, 10:30] = rng.standard_normal((20, 20, 20))
    pix = SC.prepared(vol, (slice(5, 35),) * 3, device)
    assert pix.shape == (1, 1, SC.SIZE, SC.SIZE, SC.SIZE)
    assert abs(float(pix[0, 0, 0, 0, 0]) + 1.0) < 1e-5 and float(pix.max()) <= 1.0, (float(pix[0, 0, 0, 0, 0]),
                                                                                    float(pix.max()))

    xx = rng.standard_normal((90, 64))
    y = xx[:, 0] + 0.5 * rng.standard_normal(90)
    tt, pp = SC.kernel_pred(xx, y)
    assert abs(SC.r2(tt, pp) - G.kernel_r2(xx, y)) < 1e-12

    bar = {"MTL": 0.083, "DGM": 0.137}

    def verdict(m, d, tm=0.05, td=0.10):
        pre = {"MTL": ("a", m), "DGM": ("b", d)}
        twin = {"MTL": ("c", tm), "DGM": ("d", td)}
        return SC.verdicts(pre, twin, bar)[1]

    assert verdict(0.14, 0.19) == "it reads them (MTL, DGM)"
    assert verdict(0.14, 0.18) == "partly (MTL)"
    assert verdict(0.13, 0.19) == "partly (DGM)"
    assert verdict(0.14, 0.19, tm=0.10) == "partly (DGM)"  # the twin, not the bar, sets MTL's need
    assert verdict(0.10, 0.10) == "it does not"
    del model
    print(f"helpers: token order is 3DINO's ({index}); token_of_voxels agrees with the resize for {agree} of 40 "
          "voxels; parcel pooling exact; each token owned by its majority parcel and gathered side by side in token "
          "order; background maps to -1; kernel_pred is kernel_r2; verdicts on both sides")


def build(out):
    """Stage 197's stand-in bank and work folder, with stage 156's GEO16 parcels and their T1 components added as
    stage 200's builder adds them."""
    bank, work = T7.build(out)
    x = np.load(bank / "train_t1.npy").astype(np.float32)
    fl = np.load(bank / "train_flair.npy").astype(np.float32)
    sd = np.maximum(x.std(0), fl.std(0))
    domain = sd > R.DOMAIN * sd.max()
    labels = R.geometric(domain, 16)
    np.savez_compressed(work / "parcels.npz", GEO16=labels, domain=domain)
    masks = {f"GEO16_{i:02d}": labels == i for i in range(16)}
    vox, _ = R.crop_voxels(bank, masks)
    where = R.bank_index(bank)
    ids = list(where)
    d = dict(np.load(work / "inputs.npz", allow_pickle=True))
    for c in masks:
        for v in R.VIEWS:
            per = {sp: vox[(sp, v)][c] for sp in T7.SPLITS}
            rows = np.stack([per[where[s][0]][where[s][1]] for s in ids])
            d[f"feat__{c}_{v}"] = R.pcs(per["train"], rows)
    np.savez(work / "inputs.npz", **d)
    return bank, work


def args(out, work, encoder, name, parity=None, cached=None):
    return [str(out / name), "--work", str(work), "--bank", str(out / "bank"),
            "--cached156", str(cached or out / "stage156_score.json"), "--encoder", str(encoder),
            "--repo", str(UPSTREAM), "--parity", str(parity or Path(encoder) / "parity211.json"), "--jobs", "8",
            "--device", "cuda", "--twins", "1", "--subjects-from-bank", "--features-out", str(out / name) + ".npz"]


def test_end_to_end(out, encoder):
    bank, work = build(out)
    SC.VENT_RAW_CHECK = -1.0  # the stand-in's ventricles are not the check's business here
    SC.main(args(out, work, encoder, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("parity156", "model", "box", "reads", "vent_check", "best", "r211"):
        assert part in rep, f"the report lacks {part}"
    assert set(rep["reads"]) == {"pretrained", "twin0", "T1", "null"}, set(rep["reads"])
    r = rep["reads"]["pretrained"]
    assert len([c for c in r if c.startswith("GEO16")]) == 16 and len([c for c in r if c.startswith("AVG16")]) == 16
    assert {"CLS", "MEAN", "ALL"} <= set(r)
    assert "best_averaged" in rep and sum(rep["box"]["owned_per_parcel"]) == rep["box"]["brain_tokens"]
    assert rep["model"]["fingerprint_difference"] < 1e-4, rep["model"]
    for g in SC.RULE_GROUPS:
        lo, hi = rep["r211"]["groups"][g]["interval"]
        assert lo <= hi and np.isfinite([lo, hi]).all(), (g, lo, hi)
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    text = (out / "rules.txt").read_text()
    assert "rule R211 MTL" in text and "rule R211: " in text and "dense parcel (the rule)" in text
    print("end to end: passes;", rep["r211"]["verdict"], "(stand-in, n = 112); box", rep["box"]["shape"])
    return work


def expect_stop(fn, words):
    try:
        fn()
    except SystemExit as e:
        assert words in str(e), e
        return str(e)
    raise AssertionError(f"no stop ({words})")


def test_checks_bite(out, work, encoder):
    cached = json.loads((out / "stage156_score.json").read_text())
    cached["sets"]["ANAT"]["step_a"]["regions"]["MT"]["T1"]["unique"]["MTL"] += 0.1
    moved = out / "stage156_moved.json"
    moved.write_text(json.dumps(cached))
    expect_stop(lambda: SC.main(args(out, work, encoder, "bad156.json", cached=moved)), "does not recompute")
    assert "reads" not in json.loads((out / "bad156.json").read_text())

    parity = json.loads((Path(encoder) / "parity211.json").read_text())
    parity["sample"] = (np.array(parity["sample"]) + 0.01 * np.std(parity["sample"])).tolist()
    bad = out / "parity_moved.json"
    bad.write_text(json.dumps(parity))
    expect_stop(lambda: SC.main(args(out, work, encoder, "badfp.json", parity=bad)), "differ from the PC's")

    SC.VENT_RAW_CHECK = 2.0
    expect_stop(lambda: SC.main(args(out, work, encoder, "badvent.json")), "the input is likely wrong")
    SC.VENT_RAW_CHECK = 0.50
    print("checks bite: a moved stage 156 read, a moved fingerprint and an impossible VENT check each stop the job")


if __name__ == "__main__":
    out, encoder = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    test_helpers(encoder)
    work = test_end_to_end(out, encoder)
    test_checks_bite(out, work, encoder)
    print("TEST SCORE211 PASSES")
