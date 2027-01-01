"""Fail closed on bad exports and incomplete diagnostics."""
import json
import sys
from pathlib import Path

import numpy as np


def verify(run, export, curve):
    report = json.loads((run / "report.json").read_text())
    bank = Path(report["args"]["bank"])
    with np.load(export) as z:
        meta = json.loads(str(z["meta"]))
        if meta["step"] != 20000 or meta["run"] != run.name or meta["gauge"] != "recomputed":
            raise ValueError("wrong checkpoint or gauge")
        for split, n in zip(("train", "val", "test"), (1121, 275, 156)):
            ids = np.load(bank / f"{split}_ids.npy", allow_pickle=True).astype(str)
            x = z[f"code_{split}"]
            if not np.array_equal(ids, z[f"ids_{split}"]) or x.shape != (2, n, 512) or not np.isfinite(x).all():
                raise ValueError("bad export or row order")
    keys = ("global", "small", "four", "correct4", "spread4")
    losses = [{k: row["loss"][k] for k in keys} for row in report["history"][1:]]
    if len(losses) != 16 or not np.isfinite([list(row.values()) for row in losses]).all():
        raise ValueError("missing or invalid losses")
    data = json.loads(curve.read_text())
    data["losses"] = losses
    curve.write_text(json.dumps(data, indent=1, allow_nan=False))
    print("verified", run.name, "mean spread ratio", np.mean([x["spread4"] for x in losses]))


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
