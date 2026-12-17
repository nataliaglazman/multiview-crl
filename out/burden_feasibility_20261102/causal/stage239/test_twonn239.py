"""Stage 239's code on stand-ins (no ADNI data), for the 16 Dec 16:20 rule.

1. The mapping on a made-up reference table: a reference's own curve reads its own D at a grid ratio and between grid
   ratios (linear in log r: a log-midpoint gives the mean of its neighbours); restricting to one family reads only that
   family's curves; off the grid outside the bands and when one condition and D's measured ratios miss r.
2. Trust: the trusted range runs from width 1 up to the first width that fails in either family (a share of .6, or 4
   codes); none when width 1 fails; the fit threshold is the 95th percentile of the control's nearest distances.
3. The boxes' calls: measured (the seeds' median), seeds disagree, wider than the trusted range, seeds straddling it,
   off the grid, no reference fits, no width trusted; R239 at 50% and 10%.
4. End to end on a reduced grid: calibrate (both families, the control), a stand-in bank and 160k exports whose boxes
   hold 1, 2 and 4 shared latents and two unrelated views, measure as the cluster job does, read: K within 1 of 1, 2
   and 4 in every seed, the unrelated views off the grid; no ID-like string; the summary prints.

    python test_twonn239.py OUT_DIR
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(D), str(D.parents[1])]
import twonn239 as T  # noqa: E402


def made_up(shift=None, tanh_offset=0.0):
    """{condition: {D: (measured ratios, log curves)}}: the log curve of D at ratio r is log(D (1 + r)) plus a slope
    over the scales; tanh conditions add tanh_offset; shift maps a D to a factor on its measured ratios."""
    shift = shift or {}
    slope = np.linspace(0.0, -0.3, len(T.SCALES))
    out = {}
    for c in T.conds():
        off = tanh_offset if T.family(c) == "tanh" else 0.0
        out[c] = {d: (np.array([r * shift.get(d, 1.0) for r in T.RATIOS]),
                      np.array([np.log(d * (1 + r)) + slope + off for r in T.RATIOS])) for d in T.DIMS}
    return out


def test_mapping():
    tab = made_up()
    c = T.conds()[0]
    for j, r in enumerate(T.RATIOS):
        if T.band_of(r) is None:
            continue
        for d in T.DIMS:
            k, dist, cond = T.nearest(tab, np.exp(tab[c][d][1][j]), r)
            assert k == d and dist < 1e-20 and cond == c, (r, d, k, dist, cond)
    r0, r1 = 0.01, 0.02
    mid = float(np.sqrt(r0 * r1))
    want = (tab[c][3][1][T.RATIOS.index(r0)] + tab[c][3][1][T.RATIOS.index(r1)]) / 2
    assert np.allclose(T.curve_at(tab[c][3], mid), want)
    assert T.nearest(tab, np.exp(want), mid)[0] == 3
    # a curve between widths 4 and 5 (log-closer to 5) reads 5
    assert T.nearest(tab, np.exp(np.log(4.6 * (1 + 0.04)) + np.linspace(0.0, -0.3, len(T.SCALES))), 0.04)[0] == 5
    assert T.nearest(tab, np.exp(want), 0.004) is None and T.nearest(tab, np.exp(want), 0.33) is None
    assert T.nearest(made_up(shift={6: 3.0}), np.exp(want), 0.006) is None  # width 6's ratios start at .0075
    assert T.nearest(made_up(shift={6: 0.4}), np.exp(want), 0.30) is None  # ... or stop at .256
    assert T.nearest(made_up(shift={6: 3.0}), np.exp(want), 0.01)[0] == 3
    tab2 = made_up(tanh_offset=np.log(2.0))  # each tanh curve reads like a sine curve of twice its width
    sine4 = np.exp(tab2[c][4][1][T.RATIOS.index(0.04)])
    assert T.nearest(tab2, sine4, 0.04)[0] == 4 and T.nearest(tab2, sine4, 0.04, ("sine",))[0] == 4
    assert T.nearest(tab2, sine4, 0.04, ("tanh",))[0] == 2
    print("mapping: own curves read their own width on and between grid ratios; one family's curves when asked; "
          "off the grid outside the bands and where a width's ratios miss r")


def control_codes(band_r, misses=None, counts=None, dist=0.01):
    """Control entries and reads at noise ratio band_r: per family and width `counts` codes (default 5), all read
    exactly, except misses {(family, d): share recovered}."""
    misses, counts = misses or {}, counts or {}
    control, reads = [], []
    for fam in ("sine", "tanh"):
        for d in T.DIMS:
            n = counts.get((fam, d), 5)
            good = int(round(misses.get((fam, d), 1.0) * n))
            for i in range(n):
                control.append({"family": fam, "k": d, "r": band_r})
                k = d if i < good else d + 5
                reads.append((k, dist * (1 + i / 10), "x"))
    return control, reads


def test_trust():
    tab = None
    ctl, rd = control_codes(0.007)
    b = T.trust(tab, ctl, rd)["0"]
    assert b["trusted_up_to"] == T.DIMS[-1] and b["control_codes"] == len(ctl), b["trusted_up_to"]
    assert np.isclose(b["fit_max"], np.percentile([x[1] for x in rd], 95))
    assert T.trust(tab, *control_codes(0.007, misses={("tanh", 4): 0.6}))["0"]["trusted_up_to"] == 3
    assert T.trust(tab, *control_codes(0.007, counts={("sine", 6): 4}))["0"]["trusted_up_to"] == 5
    assert T.trust(tab, *control_codes(0.007, misses={("sine", 1): 0.6}))["0"]["trusted_up_to"] is None
    assert T.trust(tab, *control_codes(0.007))["1"]["trusted_up_to"] is None  # no codes in band .01-.02
    print("trust: the range stops at the first failing width in either family (share .6, or 4 codes); none when "
          "width 1 fails or the band is empty; fit threshold = the 95th percentile")


def test_calls():
    bands = {"0": {"trusted_up_to": 5, "fit_max": 0.05}, "1": {"trusted_up_to": None, "fit_max": 0.05}}

    def seeds(ks, dist=0.01, band=0):
        return [{"K": k, "distance": dist, "band": band} for k in ks]

    assert T.box_call(seeds([2, 3, 2]), bands) == ("measured", 2.0, "")
    assert T.box_call(seeds([1, 4, 2]), bands) == ("unmeasured", None, "seeds disagree")
    assert T.box_call(seeds([8, 10, 12]), bands) == ("wider than the trusted range", None, "")
    assert T.box_call(seeds([4, 8, 5]), bands) == ("unmeasured", None, "seeds straddle the trusted range")
    assert T.box_call(seeds([2, None, 2]), bands)[2] == "off the grid"
    assert T.box_call([{"K": 2, "distance": 0.01, "band": None}] + seeds([2, 2]), bands)[2] == "off the grid"
    assert T.box_call(seeds([2, 2, 2], dist=0.06), bands)[2] == "no reference fits"
    assert T.box_call(seeds([2, 2, 2], band=1), bands)[2] == "no width trusted in the band"
    assert T.verdict(["measured", "measured", "unmeasured", "wider than the trusted range"])[0] == "per-box widths measured"
    assert T.verdict(["measured"] + ["unmeasured"] * 9)[0] == "partly measured"
    assert T.verdict(["measured"] + ["unmeasured"] * 10)[0] == "unmeasured"
    print("calls: measured, seeds disagree, wider than the trusted range, straddling, off the grid, no fit, no trusted "
          "width; R239 at 50% and 10%")


def stand_in(out, widths):
    bank, ex = out / "bank", out / "exports"
    bank.mkdir(parents=True, exist_ok=True)
    ex.mkdir(exist_ok=True)
    sizes = {"train": T.N_FIT, "val": 215, "test": T.N - T.N_FIT - 215}
    ids = {sp: np.array([f"x{sp}{i:04d}" for i in range(m)], dtype=object) for sp, m in sizes.items()}
    for sp in sizes:
        np.save(bank / f"{sp}_ids.npy", ids[sp], allow_pickle=True)
    for s in T.SEEDS:
        boxes = [T.code(cond, d, 0.01, [77, s, d]) for cond, d in widths]
        boxes.append(np.random.default_rng(s).standard_normal((2, T.N, T.UNITS)))  # two unrelated views
        x = np.stack(boxes, 2)  # (2, n, boxes, units)
        arrays, start = {}, 0
        for sp, m in sizes.items():
            arrays[f"{sp}_t1"] = x[0, start:start + m].astype(np.float32)
            arrays[f"{sp}_flair"] = x[1, start:start + m].astype(np.float32)
            arrays[f"{sp}_ids"] = ids[sp].astype(str)
            start += m
        np.savez(ex / f"s{s}_160k.npz", **arrays)
    return bank, ex


def test_end_to_end(out):
    names = ("LAWS", "SIGMAS", "CURVATURES", "DIMS", "RATIOS", "BAND_EDGES", "CONTROL_DRAWS", "MIN_PER_K")
    keep = {k: getattr(T, k) for k in names}
    T.LAWS, T.SIGMAS, T.CURVATURES = ("uniform",), (0.75,), (1.0,)
    T.DIMS, T.RATIOS, T.BAND_EDGES = (1, 2, 3, 4, 6, 8), (0.0025, 0.005, 0.01, 0.02, 0.04), (0.005, 0.01, 0.02)
    T.CONTROL_DRAWS, T.MIN_PER_K = 2, 1
    widths = (("sine uniform 0.75", 1), ("tanh 1", 2), ("sine uniform 0.75", 4))
    try:
        T.calibrate(out / "cal.json", draws=2, jobs=4)
        bank, ex = stand_in(out, widths)
        T.measure(out / "meas.json", ex, bank, jobs=4)
        rep = T.read(out / "cal.json", out / "meas.json", out / "read.json", out / "summary.txt")
    finally:
        for k, v in keep.items():
            setattr(T, k, v)
    cal = json.loads((out / "cal.json").read_text())
    assert len(cal["control"]) == 2 * 5 * 6 * 2 and {c["family"] for c in cal["control"]} == {"sine", "tanh"}
    assert all(len(cal["references"][c]["0.01"]["4"]) == 2 for c in cal["conditions"])
    got = []
    for b, (_, d) in enumerate(widths):
        ks = [s["K"] for s in rep["boxes"][str(b)]["seeds"]]
        assert all(k is not None and abs(k - d) <= 1 for k in ks), (d, ks)
        assert rep["boxes"][str(b)]["reason"] != "off the grid"
        got.append(ks)
    assert rep["boxes"][str(len(widths))]["reason"] == "off the grid", rep["boxes"][str(len(widths))]["reason"]
    text = (out / "summary.txt").read_text() + (out / "meas.json").read_text() + (out / "read.json").read_text()
    assert not re.search(r"[0-9]{3}_S_[0-9]{3,5}", text) and "VERDICT R239" in text
    print("end to end (reduced grid): K per seed " + "; ".join(f"{d} latents {ks}" for (_, d), ks in zip(widths, got))
          + f"; unrelated views off the grid; calls {[rep['boxes'][str(b)]['call'] for b in range(len(widths))]}; "
          + rep["r239"])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_mapping()
    test_trust()
    test_calls()
    test_end_to_end(out)
    print("TEST TWONN239 PASSES")
