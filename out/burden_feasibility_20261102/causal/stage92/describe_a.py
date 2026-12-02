"""Stage 92 A, described only (written 30 Nov about 18:30, after a.txt; it changes no verdict).

For each S11cb code: burden's own part read from the code (5-fold ridge, as stage 91), and the section's N (stage 91's
RBF SVM) from its saved 8- and 9-unit charts, beside whether each chart holds. Prints S10cb's burden own part from stage
91's scores.json alongside.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python out/burden_feasibility_20261102/causal/stage92/describe_a.py > .../causal/stage92/a_described.txt
"""

import json
from pathlib import Path

import numpy as np
import pool_check
import section_complete as SC
import section_readout as SR

HERE = Path(__file__).resolve().parents[2]
S92 = HERE / "causal" / "stage92"
T = SC.T

rows = {k: r for k, r in json.loads((S92 / "detect.json").read_text())["rows"].items() if r["cell"] == "c11_scb"}
done = json.loads((S92 / "section_complete.json").read_text())["codes"]
charts = SC.chart_rows(sorted(S92.glob("chart_c11_scb_u*.json")))
old = json.loads((HERE / "causal" / "stage91" / "scores.json").read_text())
seed_of = lambda label: int(label.rsplit("_s", 1)[1])  # noqa: E731

print("== S11cb: burden's own part from the code (ridge R2, T1 / FLAIR); section N of the saved 8- and 9-unit charts")
summary = {8: [], 9: []}
for label in sorted(rows, key=seed_of):
    r = rows[label]
    bundle = np.load(HERE / "causal" / f"{r['run']}.npz")
    names = json.loads(str(bundle["meta"]))["content_factor_names"]
    burden = bundle["z_own"][:, names.index("burden")].astype(np.float64)
    code = np.load(pool_check.POOL / f"{r['run']}.npz")["code_test"].astype(np.float64)
    own = [SR.ridge_r2(code[v], burden) for v in range(2)]
    labels = SC.labels_of(r["run"])
    cells = []
    for u in (8, 9):
        c = charts[label][u]
        saved = SC.CHARTS_DIR / f"{c['key']}_u{u}.npz"
        n = [SR.svm(np.load(saved)["code_test"][v].astype(np.float64), labels) for v in range(2)]
        complete = SC.complete(c["holds"], float(np.mean(n)))
        if done[label]["complete"]:
            summary[u].append(complete)
        cells.append(f"{u}u {'holds' if c['holds'] else 'fails'} N {np.mean(n):.3f}: {'complete' if complete else 'no'}")
    s10 = next((k for k in old if k.startswith("c10_scb") and k.endswith(f"_s{seed_of(label)}")), None)
    s10_own = (
        " | S10cb burden own " + "/".join(f"{old[s10]['views'][v]['burden_own_r2']['code']:.2f}" for v in (0, 1))
        if s10
        else ""
    )
    print(
        f"  {label:12s} {'complete' if done[label]['complete'] else 'holds' if r['holds'] else 'fails':8s} "
        f"burden own {own[0]:.2f}/{own[1]:.2f} | " + " | ".join(cells) + s10_own,
        flush=True,
    )
for u in (8, 9):
    print(f"\ncomplete codes' {u}-unit charts complete: {sum(summary[u])} of {len(summary[u])}")
