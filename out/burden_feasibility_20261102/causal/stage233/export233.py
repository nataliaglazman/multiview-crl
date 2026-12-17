"""Stage 233's export (rules in causal/stage233/NOTES.md): stage 220's export220.py with stage 233's copy of warm.py
(stage90/adni_width.py's export, unchanged). For a run trained with --train-rows, the gauge the export recomputes over
the bank's clean training images (stage 73) is recomputed over the run's listed rows only, after the rows' file is
checked against the sha256 the run recorded. Codes are still written for every subject of every split, in the bank's
order. A run without --train-rows exports as export220.py does.

  python export233.py OUT_DIR RUN

Run with this folder first on PYTHONPATH (warm is this stage's copy), then stage90 (adni_width) and the stage root.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import warm


def rows_of(run):
    """The run's listed training rows (None for a run on the whole training split), checked against its record."""
    report = json.loads((Path(run) / "report.json").read_text())
    info = report.get("train_rows")
    if info is None:
        if report["args"].get("train_rows", "None") != "None":
            raise SystemExit(f"{run}: trained with --train-rows but its report holds no train_rows record")
        return None
    path = Path(info["file"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != info["sha256"]:
        raise SystemExit(f"{path}: sha256 {digest[:12]}, but the run recorded {info['sha256'][:12]}")
    rows = np.load(path)
    if len(rows) != info["n"]:
        raise SystemExit(f"{path}: {len(rows)} rows, but the run recorded {info['n']}")
    return rows


def patch(rows, bank, t1key, residual):
    """warm.recalibrated_pool over the listed training rows in place of the whole training split."""
    original = warm.recalibrated_pool

    def on_listed_rows(model, pool, train_bank, device, batch=32):
        listed = warm.RowBank(bank, "train", t1key, rows, residual=residual, real=True)
        print(f"gauge recomputed over {len(listed)} listed training rows of {len(train_bank)}", flush=True)
        return original(model, pool, listed, device, batch)

    warm.recalibrated_pool = on_listed_rows


def main():
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    if not warm.__file__.endswith("/stage233/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 233's copy")
    args = json.loads((run / "report.json").read_text())["args"]
    if args.get("backbone_scale", "None") not in (None, "None"):
        raise SystemExit("stage 233 scales no backbone")
    rows = rows_of(run)
    if rows is not None:
        patch(rows, args["bank"], args["t1key"], args.get("residual") == "True")
    import adni_width  # imports warm (this copy) and code_audit

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
