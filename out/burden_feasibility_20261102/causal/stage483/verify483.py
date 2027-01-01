"""Cross-check exported group tables without reading any scan or per-person result."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def equal(x, y, tol=1e-9):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def check(report, name, ref):
    model = report[name]
    scores = model["scores"]
    equal(scores["old"]["mean"]["linear"][0], ref["agree"], .002)
    d = np.genfromtxt(ROOT/"back"/f"{name}_directions.csv", delimiter=",", names=True)
    equal(d["rank"], np.arange(1, 513))
    assert all(np.isfinite(d[col]).all() for col in d.dtype.names)
    total = np.cumsum(np.clip(d["correlation"], 0, 1)**2)
    equal(d["cumulative_score"], total)
    equal(total[-1], ref["count"], 1.)
    equal(total[-1], model["paired"]["sum"])
    equal((d["correlation"] > .5).sum(), model["paired"]["above_half"])
    for row in scores.values():
        for key, (point, lo, hi) in row["mean"].items():
            equal(point, .5 * (row["T1"][key] + row["FLAIR"][key]))
            assert lo <= hi
        for view in ("T1", "FLAIR"):
            for method in ("linear", "gaussian"):
                t = row[view]
                equal(t["full_"+method], t["kept"]*t[method])
    for view in ("T1", "FLAIR"):
        shares = d[view+"_extra_share"]
        assert shares.min() >= 0
        equal(np.cumsum(shares), d[view+"_cumulative_share"])
        equal(shares.sum(), 1)
        equal(shares[0], d[view+"_variance_share"][0])
        retained = []
        for k in (8, 16, 32, 64, 128, 256):
            retained.append(scores[f"both{k}"][view]["kept"])
            equal(retained[-1], scores[f"target{k}"][view]["kept"])
        assert np.all(np.diff([0, *retained, 1]) >= 0)
        for method in ("linear", "gaussian"):
            equal(d[view+"_cumulative_"+method][-1], scores["full"][view][method])
            assert scores["shuffle"][view][method] < .03
    print(name, "verified against stage 476 and the direction table")


def main():
    original = json.loads((ROOT.parent/"stage476/back/netrule.json").read_text())["values"]
    report = json.loads((ROOT/"back/results.json").read_text())
    equal(sum(report["old_n"]), 4*272)
    equal(np.subtract(report["max_n"], report["old_n"]), np.full(5, 159))
    check(report, "original", original["plain"])
    check(report, "agnostic", original["new"])

    def gap(fit, method="linear"):
        x, y = [report[m]["scores"][fit]["mean"][method][0] for m in ("original", "agnostic")]
        return x-y

    for test, before, after in [
            ("more_people", gap("218"), gap("full")),
            ("nonlinear", gap("full"), gap("full", "gaussian")),
            ("retain64", gap("full"), gap("both64")),
            ("both_changes", gap("218"), gap("full", "gaussian"))]:
        c = report["contrasts"][test]
        equal(c["narrowing"][0], before-after)
        equal(c["over_half"][0], before/2-after)
        assert c["majority"] == (c["over_half"][1] > 0)
    print("fit counts, gap changes and rules verified")


if __name__ == "__main__":
    main()
