"""Stage 371, Part B: what decides something in refit371.py, on the trial's made-up numbers.   python test371b.py ADNI_FOLDER"""
import json, sys, tempfile
from argparse import Namespace
from pathlib import Path
import numpy as np
import refit371 as E

adni = Path(sys.argv[1]); parts, result = adni / "stage371b/parts", adni / "stage371/result.json"
# 1. the interval: kept or replaced, and the word read again
old = [.0169, .0027, .0269]
def spread(sd): x = np.random.default_rng(0).standard_normal(100); return .5 + sd * (x - x.mean()) / x.std(ddof=1)
new, use, wider, word = E.verdict(old, spread(.004)); assert use == old and not wider and word == "CLEAR BUT SMALL, first named better" and np.isclose(new[2] - new[1], 2 * 1.98 * .004)
_, use, wider, word = E.verdict(old, spread(.0063)); assert wider and np.allclose(use, [.0169, .0169 - 1.98 * .0063, .0169 + 1.98 * .0063]) and word.startswith("CLEAR BUT SMALL")
_, use, wider, word = E.verdict(old, spread(.0085)); assert wider and use[1] > 0 and word.startswith("CLEAR BUT SMALL")
_, use, wider, word = E.verdict(old, spread(.0086)); assert wider and use[1] < 0 and word == "CANNOT TELL"
_, use, _, word = E.verdict([-.03, -.04, -.02], spread(.0086)); assert word == "REAL DIFFERENCE, first named worse"
# 2. resamples: sizes, the same again, others for others; folds that split nobody; Part A's folds and studies
held = np.arange(982) >= 710
c = E.drawn_people(3, held); assert (c[~held].sum(), c[held].sum()) == (710, 272) and np.array_equal(c, E.drawn_people(3, held)) and not np.array_equal(c, E.drawn_people(4, held)) and c.max() > 1
f = E.folds_of(np.flatnonzero(c)); assert sorted(np.concatenate(f)) == list(range((c > 0).sum())) and all(np.array_equal(p, q) for p, q in zip(E.folds_of(np.arange(982)), E.T.fold_list(982)))
y = np.random.default_rng(1).standard_normal((50, 2)); s20, s = E.studies(y, ["ST1SV", "ST7SV"], 20), E.studies(y, ["ST1SV", "ST7SV"], E.F.K)
assert all(np.array_equal(p[:, 20:], q[:, E.F.K : E.F.K + 20]) and np.array_equal(p[:, :20], q[:, :20]) for p, q in zip(s20, s))
# 3. every check can fail
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    def broken(name, change):
        for f in d.glob("*.npz"): f.unlink()
        for x in E.CHECKS: (d / f"{x}.npz").symlink_to((parts / f"{x}.npz").resolve())
        if name:
            with np.load(parts / f"{name}.npz") as z: v = {k: z[k].copy() for k in z.files}
            change(v); (d / f"{name}.npz").unlink(); np.savez(d / f"{name}.npz", **v)
        good = E.gate(Namespace(parts=d, result=result, out=d / "g.json"))
        return good, [k[0] for k, ok in E.passed(json.loads((d / "g.json").read_text())).items() if not ok]
    def add(key, by):
        def change(v): v[key] = v[key] + by
        return change
    assert broken(None, None) == (True, [])
    assert broken("original_T40_T1", add("bias", 3e-6)) == (False, ["a"]) and broken("folds_all_all", add("most", 1)) == (False, ["b"])
    assert broken("shuffled_original_T1", add("bias", -.06)) == (False, ["c"]) and broken("shuffled_r000_FLAIR", add("bias", .06)) == (False, ["c"])
    json.dump({"a": 1.0, "b": 1, "c1": 0, "c2": 0}, open(d / "bad.json", "w"))
    try: E.join(Namespace(parts=parts, result=result, checks=d / "bad.json", out=d / "o", text=d / "t")); raise SystemExit("joined in spite of a failed check")
    except AssertionError as e: assert "a check fails" in str(e)
# 4. the join, counted again with plain loops
R = json.loads((adni / "stage371b/partb.json").read_text())
fam = {"SV": 48, "SA": 69, "CV": 68, "TA": 68}; pick = np.random.default_rng(344).integers(0, 3, (1000, 3)); far = 0
for b in range(100):
    with np.load(parts / f"r{b:03d}.npz") as z:
        m = {k: sorted(sum(sum(z[f"{k}_{h}"][r][i] / fam[str(x)[-2:]] / 4 / 2 for i, x in enumerate(z["names"])) for h in ("T1", "FLAIR")) for r in pick[b])[1] for k in ("Se", "T40")}
    far = max(far, abs(m["T40"] - m["Se"] - R["gaps"][b]))
mean = sum(R["gaps"]) / 100; sd = (sum((g - mean) ** 2 for g in R["gaps"]) / 99) ** .5
assert far < 1e-12 and abs(R["refitted"][2] - R["refitted"][0] - 1.98 * sd) < 1e-12
print("PART B TESTS PASS; join counted again, largest distance", f"{far:.0e}")
