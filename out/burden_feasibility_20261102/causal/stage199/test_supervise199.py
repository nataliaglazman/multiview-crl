"""Stage 199's trainer and readout on stand-ins (no ADNI data).

1. The readout: column_r2 equals crop_gate.kernel_r2's R² for given predictions, and group_reads weights columns by
   their variances as region_adni.read_crop does.
2. R199's verdicts on either side of the .05 gain.
3. load_images puts each subject's T1 and residual in its row, whatever split it is in.
4. End to end on stage 197's stand-in builder (a fake 2 mm bank on a 40^3 grid, 112 subjects, a fake stage 156 work
   folder and its cached ANAT step A), with fake residual channels: the network is the cluster's warm.py's, every part
   of the report is there, no ID-like string appears and the rules print. The VENT check is computed but not enforced
   at n = 112 and 40 steps; the reads mean nothing (the stand-in's own parts are sub-voxel by design).
5. The network learns: on the same stand-in images, three targets read straight off the images (brain voxels, bright
   and dark voxel sums) reach a held-out R² of at least .80 in every group within 400 steps of one fold, with either
   gauge.
6. Amendment A1: with the running gauge, the trained network's predictions in training mode and in evaluation mode
   agree (largest gap under 5% of each output's SD). The gap with the BatchNorm gauge is printed beside it.
7. Amendment A2: the dense readout runs end to end (the report and rules name it), learns the easy targets (held-out
   R² at least .80) and computes the same in both modes. The stand-in's 40^3 input gives a 10^3 map, 2^3 after the
   two stride-2 convolutions, so the test flattens a 2^3 grid (the job: 6^3 at 96^3).

    python test_supervise199.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import supervise199 as SV  # noqa: E402
import warm  # noqa: E402,F401  (first: test_score197 puts the repo's own warm.py ahead on sys.path)
import test_score197 as T7  # noqa: E402


def test_readout():
    import crop_gate as G
    import region_adni as R

    rng = np.random.default_rng(1)
    t = rng.standard_normal((200, 5)) * [1, 2, 0.5, 1, 3]
    p = t * 0.6 + rng.standard_normal(t.shape)
    r2 = SV.column_r2(t, p)
    for j in range(5):
        ts = G.standardized(t[:, [j]])[:, 0]
        ps = (p[:, j] - t[:, j].mean()) / t[:, j].std()
        assert np.isclose(r2[j], 1 - np.mean((ts - ps) ** 2) / ts.var())
    owner = ["MTL", "MTL", "DGM", "DGM", "VENT"]
    reads = SV.group_reads(t, p, owner)
    assert np.isclose(reads["MTL"], R.weighted(r2[:2], t[:, :2].var(0)))
    assert np.isclose(reads["DGM"], R.weighted(r2[2:4], t[:, 2:4].var(0)))
    print("readout: column R² as kernel_r2's, groups weighted as read_crop")


def test_verdicts():
    comps = {"MTL": 0.083, "DGM": 0.137}
    assert SV.summarize({"MTL": 0.14, "DGM": 0.19}, comps)["verdict"] == "the network can read this anatomy"
    assert SV.summarize({"MTL": 0.13, "DGM": 0.19}, comps)["verdict"] == "partly (DG-DGM)"
    assert SV.summarize({"MTL": 0.14, "DGM": 0.18}, comps)["verdict"] == "partly (MT-MTL)"
    assert SV.summarize({"MTL": 0.12, "DGM": 0.18}, comps)["verdict"] == "it cannot"
    print("verdicts: pass on either side of the .05 gain")


def add_residuals(bank):
    for split in ("train", "val", "test"):
        x = np.load(bank / f"{split}_t1.npy").astype(np.float32)
        np.save(bank / f"{split}_t1_res.npy", (x - x.mean(0)).astype(np.float16))


def test_images(bank):
    import region_adni as R

    where = R.bank_index(bank)
    subjects = np.array(sorted(where, reverse=True))
    x = SV.load_images(bank, subjects, where)
    for row in (0, 7, len(subjects) - 1):
        split, i = where[subjects[row]]
        assert np.array_equal(x[row, 0], np.load(bank / f"{split}_t1.npy")[i].astype(np.float16))
        assert np.array_equal(x[row, 1], np.load(bank / f"{split}_t1_res.npy")[i].astype(np.float16))
    print("images: each subject's T1 and residual in its own row")


def test_end_to_end(out, readout="pooled"):
    name = "score.json" if readout == "pooled" else f"score_{readout}.json"
    bank, work = out / "bank", out / "work"
    if readout == "pooled":
        bank, work = T7.build(out)
        add_residuals(bank)
        test_images(bank)
    SV.VENT_CHECK = -10.0
    SV.main([str(out / name), "--work", str(work), "--bank", str(bank), "--cached156",
             str(out / "stage156_score.json"), "--preds", str(out / "preds.npz"), "--jobs", "8", "--steps", "40",
             "--every", "20", "--subjects-from-bank", "--gauge", "running", "--readout", readout])
    SV.main(["rules", str(out / name), "--summary", str(out / f"rules_{readout}.txt")])
    rep = json.loads((out / name).read_text())
    for part in ("reads", "columns", "components", "intervals", "folds", "checks", "r199"):
        assert part in rep, f"the report lacks {part}"
    assert len(rep["columns"]) == 26 and len(rep["folds"]) == 5 and rep["readout"] == readout
    text = (out / f"rules_{readout}.txt").read_text()
    assert ("readout dense;" in text) if readout == "dense" else ("TailCode gauge running" in text), text[:300]
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    import warm as W
    import hashlib
    assert hashlib.sha256(Path(W.__file__).read_bytes()).hexdigest()[:12] == "69506dc92387", W.__file__
    print(f"end to end ({readout}): passes;", rep["r199"]["verdict"], "(stand-in, n = 112, 40 steps)")


def test_learns(out, gauge, readout="pooled"):
    import region_adni as R

    bank = out / "bank"
    subjects = np.array(list(R.bank_index(bank)))
    x = SV.load_images(bank, subjects, R.bank_index(bank))
    xf = x[:, 0].astype(np.float32)
    easy = np.stack([(xf != 0).sum((1, 2, 3)), (xf * (xf > 0.5)).sum((1, 2, 3)), (xf < -0.5).sum((1, 2, 3))], 1)
    t = np.repeat(easy.astype(np.float64), [12, 8, 6], axis=1)
    owner = ["MTL"] * 12 + ["DGM"] * 8 + ["VENT"] * 6
    weights = np.repeat([1 / 36, 1 / 24, 1 / 18], [12, 8, 6])
    held = SV.folds(len(t))[0]
    train_rows, inner_rows = SV.inner_split(np.setdiff1d(np.arange(len(t)), held))
    net, mean, sd, _, _ = SV.train_fold(bank, x, t, weights, train_rows, inner_rows, "cpu", 400, 100, 0, gauge,
                                        readout)
    reads = SV.group_reads(t[held], SV.predict(net, x, held, "cpu") * sd + mean, owner)
    assert min(reads.values()) >= 0.80, reads
    print(f"learns ({readout}, {gauge} gauge): image-read targets reach held-out R²", {g: round(v, 2) for g, v in reads.items()})
    return mode_gap(net, x, train_rows[:64])


def mode_gap(net, x, rows):
    """Largest |training-mode - evaluation-mode| prediction over the rows, per output in units of its evaluation-mode
    SD. The training-mode pass runs on a copy whose running averages are frozen (momentum 0), so it measures how the
    two modes normalize, not the 1% update a training step makes to the averages (the first version of this check
    let that update in: 0.117 SD with the running gauge, test_supervise199_a1_run1.log)."""
    import copy

    import torch

    at_test = SV.predict(net, x, rows, "cpu")
    twin = copy.deepcopy(net)
    if twin.pool is not None:
        twin.pool.momentum = 0.0
        for g in twin.pool.gauges:
            g.momentum = 0.0
    twin.train(True)
    with torch.no_grad():
        in_training = np.concatenate([twin(torch.from_numpy(x[rows[i:i + SV.BATCH]].astype(np.float32))).numpy()
                                      for i in range(0, len(rows), SV.BATCH)])
    return float((np.abs(in_training - at_test).max(0) / at_test.std(0)).max())


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    test_readout()
    test_verdicts()
    SV.DENSE_GRID = 2
    test_end_to_end(out)
    test_end_to_end(out, "dense")
    gap_running = test_learns(out, "running")
    gap_batch = test_learns(out, "batch")
    print(f"modes: training vs evaluation gap {gap_running:.4f} SD with the running gauge, {gap_batch:.4f} SD with the "
          "BatchNorm gauge")
    assert gap_running < 0.05, gap_running
    gap_dense = test_learns(out, "batch", "dense")
    print(f"modes: training vs evaluation gap {gap_dense:.4f} SD with the dense readout")
    assert gap_dense < 0.05, gap_dense
    print("TEST SUPERVISE199 PASSES")
