"""Diagnose numerical replay differences without reading any recovery label or factor."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from volume import D, HERE, ROOT, BANK, KEYS, N, runs, sha


def discrepancy(x, ref):
    diff = x.astype(float) - ref
    ratio = np.sqrt(np.mean(diff ** 2, axis=1)) / ref.astype(float).std(1)
    assert ratio.shape == (2, 8) and np.isfinite(ratio).all()
    return float(ratio.max())


def main():
    os.chdir(ROOT)
    sys.path[:0] = [str(D), str(ROOT)]
    import code_audit
    import warm

    device = torch.device("cuda")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    test = warm.Bank(BANK, "test", KEYS[0], n=N, residual=True, real=True)
    assert test.zc is test.vox is None and len(test) == N
    record = {}
    for name, folder in runs():
        path = HERE / "blind" / (name + ".npz")
        original = D / "causal" / (folder.name + ".npz")
        with np.load(path) as b, np.load(original) as a:
            assert b["program"] == sha(Path(__file__).with_name("volume.py"))
            assert b["model"] == sha(folder / "model.pt")
            score = b["raw"].astype(float)
            ref = np.stack([a["emb_view1"], a["emb_view2"]]).astype(float)
            assert score.shape == ref.shape == (2, N, 8)
            check = dict(checkpoint=str(b["model"]), scores=sha(path), source=original.name,
                         score_vs_archive=discrepancy(score, ref))
        record[name] = check
        if check["score_vs_archive"] <= .001:
            continue
        _, model, pool, residual, step = code_audit.load_run(folder, device)
        assert step == 20000 and residual and pool.units == 8

        def export(tf32, batch=32):
            torch.backends.cudnn.allow_tf32 = tf32
            return np.stack(warm.features(model, test, device, batch=batch, pool=pool)["code"]).astype(float)

        standard = export(True)
        full = export(False)
        small = export(False, 16)
        check.update(tf32_vs_archive=discrepancy(standard, ref), tf32_vs_score=discrepancy(standard, score),
                     fp32_vs_archive=discrepancy(full, ref), fp32_vs_score=discrepancy(full, score),
                     fp32_b16_vs_score=discrepancy(small, score))
        print(name, {k:v for k,v in check.items() if "_vs_" in k}, flush=True)
    (HERE / "replay.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    for r in record.values():
        if r["score_vs_archive"] > .001:
            assert max(r["tf32_vs_archive"], r["fp32_vs_score"], r["fp32_b16_vs_score"]) <= .001
    print(len(record), "checkpoint replays verified")


if __name__ == "__main__":
    main()
