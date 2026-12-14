"""Stage 158, described (asked by the user after the rules, 8 Dec): which measurements drive the shared scores. Reads
stage 156's cached measure columns (adni/stage156/work/inputs.npz, read only) and writes aggregates only: each
column's correlation with the first three shared scores (shared_atrophy.shared_scores, the same balanced PCA), each
group's share of each score, the scores' variance shares, and the first score's correlation with any age or sex
column the cached inputs hold.

    python loadings.py WORK156 OUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402
import shared_atrophy as SA  # noqa: E402


def main(work156, out):
    d = np.load(Path(work156) / "inputs.npz")
    z = np.asarray(d["z"], np.float64)
    groups = RA.column_groups()
    scores, share = SA.shared_scores(z, groups, 3)
    labels = json.loads((HERE / "columns.json").read_text())["labels"]
    lead = groups["VENT"]
    report = {"subjects": int(len(z)), "share": [float(x) for x in share[:5]], "keys": [k for k in d.files
                                                                                          if not k.startswith(("feat__", "code__"))],
              "scores": []}
    for i in range(scores.shape[1]):
        s = scores[:, i]
        r = np.array([np.corrcoef(s, z[:, j])[0, 1] for j in range(z.shape[1])])
        if i == 0 and np.mean(r[lead]) < 0:  # orient the first score so that larger ventricles score higher
            s, r = -s, -r
        w = np.empty(z.shape[1])
        for cols in groups.values():
            w[cols] = 1.0 / len(cols)
        groups_share = {g: float(np.sum(w[cols] * r[cols] ** 2)) for g, cols in groups.items()}
        total = sum(groups_share.values())
        entry = {"columns": {labels[j]: float(r[j]) for j in range(z.shape[1])},
                 "group_share": {g: v / total for g, v in groups_share.items()}}
        if i == 0:
            extra = {}
            for k in report["keys"]:
                a = np.asarray(d[k])
                if a.ndim == 1 and len(a) == len(z) and np.issubdtype(a.dtype, np.number) and np.std(a) > 0:
                    extra[k] = float(np.corrcoef(s, a.astype(np.float64))[0, 1])
                elif a.ndim == 2 and a.shape[0] == len(z) and a.shape[1] <= 8 and np.issubdtype(a.dtype, np.number):
                    extra[k] = [float(np.corrcoef(s, a[:, c].astype(np.float64))[0, 1]) if np.std(a[:, c]) > 0 else None
                                for c in range(a.shape[1])]
            entry["other_columns"] = extra
        report["scores"].append(entry)
    text = json.dumps(report, indent=1)
    if RA.SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print("LOADINGS", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
