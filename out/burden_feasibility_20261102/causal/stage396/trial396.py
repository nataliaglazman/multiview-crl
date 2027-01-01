"""Run the same scorer on made-up codes, with a shuffled measurement list and small folds."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import score396 as s


def trial(root):
    root.mkdir(exist_ok=False)
    out = root / "stage396"
    out.mkdir()
    s.TRAIN, s.OTHER, s.PEOPLE, s.HELD, s.WIDTH = 130, 70, 160, 60, 10
    s.A.BOOT = 25
    s.F.K = 4
    rng = np.random.default_rng(396)
    n = s.TRAIN + s.OTHER
    z = rng.normal(size=(n, 8))
    rows = np.r_[np.arange(100), np.arange(130, 190)]
    y = z[rows] @ rng.normal(size=(8, 253)) + rng.normal(size=(160, 253))
    order = rng.permutation(253)
    names = [s.NAMES[i] for i in order]
    s.B.table = lambda *_: (names, rows, y[:, order], None, 181)
    old = root / "stage328/parts"
    old.mkdir(parents=True)
    reads = root / "stage313/score/parts"
    reads.mkdir(parents=True)
    for k in s.KINDS:
        for seed in s.SEEDS:
            spec = s.CODES[k][seed]
            p = root / spec["file"]
            p.parent.mkdir(parents=True, exist_ok=True)
            weights = rng.normal(size=(8, s.WIDTH))
            x = np.stack(
                [
                    z @ (weights if k == "R1" else rng.normal(size=weights.shape))
                    + rng.normal(size=(n, s.WIDTH))
                    for v in range(2)
                ]
            )
            arrays = {}
            for lab, sl in zip(("train", "val", "test"), (slice(0, 130), slice(130, 160), slice(160, 200))):
                arrays["ids_" + lab] = np.arange(n)[sl].astype(str)
                arrays["code_" + lab] = x[:, sl]
            np.savez(p, meta=json.dumps({"step": spec["step"]}), **arrays)
            spec["sha"] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    reps, _ = s.codefiles(root)
    data = s.inputs(root, out)
    np.testing.assert_array_equal(data.y, y)
    for i, k in enumerate(s.KINDS):
        labels = [k + "_s" + a for a in s.SEEDS]
        for j, mode in enumerate(s.MODES):
            codes = {lab: reps[lab] for lab in labels}
            if mode == "average":
                for lab, (_, w, _, fit, new) in list(codes.items()):
                    x = np.concatenate([fit, new], 1)
                    avg = ((x - fit.mean(1, keepdims=True)) / (fit.std(1, keepdims=True) + 1e-12)).mean(0)
                    a = np.stack([avg, avg])
                    codes[lab] = ("code", w, None, a[:, : s.TRAIN], a[:, s.TRAIN :])
            how = "T1" if mode == "average" else mode
            r2, _, held = s.B.read(codes, rows, s.TRAIN, y[:, order], None, 181, how, labels)
            np.savez(reads / f"read_{k}_{mode}.npz", names=names, held=held, r2=r2)
            expected = np.hstack([s.B.block(codes[lab], how)[rows] for lab in labels])
            np.testing.assert_allclose(data.x[i, j, 3], expected)
        for c in range(6):
            idx = s.chunk_indices(c)
            want = [s.NAMES[j] for j in idx]
            part = [
                s.M.estimate(data.x[i, s.MAIN[i], r], data.y[:, idx], want, data.held, data.seed)
                for r in range(3)
            ]
            way = ("average", "side")[i]
            np.savez(
                old / f"bias_{k}_{way}_{c}of6.npz",
                labels=labels,
                held=s.HELD,
                ways=s.M.WAYS,
                names=want,
                bias=np.stack([v[2] for v in part]),
                price=part[0][0],
            )
    s.run(data, 4)
    for key in ["reading", "bias"]:
        with np.load(out / (key + ".npz")) as d:
            print(key, d["scores"].shape, "repeat", d["repeat"])
            assert d["scores"].shape[-2:] == (26, 253)
            assert d["repeat"] < 1e-8
    spec["sha"] = "bad"
    try:
        s.codefiles(root)
    except ValueError as e:
        assert str(e) == "code checksum"
    else:
        raise AssertionError("unrecognised changed code file")
    print("TRIAL PASSED")


if __name__ == "__main__":
    trial(Path(sys.argv[1]))
