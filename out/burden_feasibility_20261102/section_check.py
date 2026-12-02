"""Stage 87 (rules in HANDOFF.md section 6): how well each code reads which of the four sections holds the lesion.

The section of each test subject is the SECTION_CENTRES entry nearest the load-weighted centre of its 16^3 lesion
cells; the reading is 5-fold stratified logistic regression on the standardized code, test subjects only, per view,
against 25% chance.

    python section_check.py OUT.json --detect DETECT.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bank
import pool_check

REPO = Path(__file__).resolve().parents[2]


def sections_of(cells):
    """The section of each subject from its 16^3 lesion load (load-weighted centre, in 64^3 voxels)."""
    grid = np.stack(np.meshgrid(*[np.arange(16)] * 3, indexing="ij"), -1).reshape(-1, 3) * 4 + 1.5
    load = np.asarray(cells, dtype=np.float64).reshape(len(cells), -1)
    centres = load @ grid / load.sum(1, keepdims=True)
    return np.array([bank.section_of(c) for c in centres])


def accuracy(code, labels, seed=0):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(model, code, labels, cv=folds).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--detect", type=Path, required=True)
    a = p.parse_args()
    rows = json.loads(a.detect.read_text())["rows"]
    report, by_cell = {}, {}
    print("== The lesion's section read from each code (test subjects, 5-fold logistic regression; chance .25)")
    for label, row in sorted(rows.items()):
        args = json.loads((pool_check.HERE / "runs" / row["run"] / "report.json").read_text())["args"]
        labels = sections_of(np.load(REPO / args["bank"] / "test_cells.npy", mmap_mode="r"))
        code = np.load(pool_check.POOL / f"{row['run']}.npz")["code_test"].astype(np.float64)
        acc = [accuracy(code[v], labels) for v in range(2)]
        report[label] = {"holds": row["holds"], "accuracy": acc, "shares": np.bincount(labels, minlength=4).tolist()}
        by_cell.setdefault(row["cell"], []).append(acc)
        print(f"  {label:14s} {'holds' if row['holds'] else 'fails'}  section accuracy T1 {acc[0]:.2f} / FLAIR {acc[1]:.2f}")
    for cell, accs in sorted(by_cell.items()):
        m = np.mean(accs, axis=0)
        print(f"  {cell}: mean {m[0]:.2f} / {m[1]:.2f} over {len(accs)} codes")
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
