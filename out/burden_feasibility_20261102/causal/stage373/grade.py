"""Use true factors only after the volume decisions have been frozen and verified."""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from roster import S, D, OLD, NEW, TARGETS, runs, sha
from verify import verify

FACTORS = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
CACHED = S / "grade_cache"


def evaluate(code, own):
    """The stage 96 readout with its per-column predictions kept for the named omissions."""
    sys.path.insert(0, str(S.parent/"stage96"))
    import nonlinear_complete as n
    x = n.O.standardized(code)
    y = n.O.standardized(own)
    pred = n.cross_val_predict(n.GridSearchCV(n.KernelRidge(kernel="rbf"), n.GRID, cv=3), x, y, cv=n.O.FOLDS)
    last = [float(n.spectrum(y, pred)[-1]), float(n.spectrum(y[:, n.PAIR], pred[:, n.PAIR])[-1])]
    # Standard held-out R² for each named factor, plus centered version for consistency.
    r2 = 1 - np.mean((y-pred)**2, axis=0)
    centered = 1 - np.var(y-pred, axis=0)
    assert np.isfinite(np.r_[last, r2, centered]).all()
    return dict(kernel=last, r2=r2.tolist(), centered=centered.tolist())


def reference(group, seed, path):
    if group == "tau1":
        return json.loads((OLD/"more/readouts.json").read_text())[f"tau1_{seed}"]["kernel"]
    if group in ("plain", "plain_euc"):
        g = group.replace("_", "")
        src = json.loads((S.parent/f"stage116/main8{g}.json").read_text())[f"main8{g}_s{seed}"]
        assert (D.parents[1] / src["path"]).resolve() == path.resolve()
        return [src[view]["kernel"] for view in ("T1", "FLAIR")]


def one(task):
    group, seed, name, folder, exception = task
    b = D/"causal"/(folder.name+".npz")
    out = CACHED / (name + ".json")
    identity = [sha(b), sha(S/"blind"/(name+".npz")), sha(S/"grade.py")]
    if out.is_file():
        r = json.loads(out.read_text())
        if r["inputs"] == identity:
            return name, r
    from threadpoolctl import threadpool_limits
    with np.load(b) as a:
        assert json.loads(str(a["meta"]))["content_factor_names"] == FACTORS
        own = a["z_own"].astype(float)
        raw = np.stack([a["emb_view1"], a["emb_view2"]]).astype(float)
    assert own.shape == (1000, 7)
    with threadpool_limits(1):
        values = [evaluate(x, own) for x in raw]
        if exception:
            with np.load(S/"blind"/(name+".npz")) as d:
                alt = [evaluate(x, own) for x in d["raw"].astype(float)]
            assert (np.min([v["kernel"] for v in alt]) >= .4) == (np.min([v["kernel"] for v in values]) >= .4)
            assert np.array_equal(np.array([v["r2"] for v in alt]) < .4, np.array([v["r2"] for v in values]) < .4)
    known = reference(group, seed, b)
    kernel = [v["kernel"] for v in values]
    if known is not None:
        np.testing.assert_allclose(kernel, known, atol=1e-5, rtol=0)
    result = dict(inputs=identity, views=values, complete=bool(np.min(kernel) >= .4),
                  weakest=float(np.min(kernel)))
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(name, "graded", flush=True)
    return name, result


def grade():
    verify()
    CACHED.mkdir(exist_ok=True)
    checks = json.loads((S/"replay.json").read_text())
    original = {}
    for folder in [OLD, OLD/"more"]:
        with (folder/"by_run.csv").open() as f:
            for row in csv.DictReader(f):
                key = row["method"]+"_"+row["seed"]
                oldfile = folder/"blind"/(key+".npz")
                with np.load(oldfile) as d, np.load(S/"blind"/(key+".npz")) as a:
                    assert d["model"] == a["model"]
                original[key] = dict(complete=bool(int(row["complete"])), weakest=float(row["weakest_r2"]))
    assert len(original) == 50
    for name, v in checks.items():
        if name in original and v["rms"] > .001:
            assert v["exact_replay"] and "precision" in v
            again = json.loads((OLD/"rechecked.json").read_text())[name]
            assert (again["weakest_fp32"] >= .4) == original[name]["complete"]
    tasks = [(g, seed, n, p, checks[n]["rms"] > .001) for g, seed, n, p in runs()
             if g in NEW or g in TARGETS]
    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", 4))) as pool:
        extra = dict(pool.map(one, tasks))
    assert len(extra) == 35
    for n in extra.keys() & original.keys():
        assert original[n]["complete"] == extra[n]["complete"]
    original.update(extra)
    assert set(original) == set(checks)
    (S/"outcomes.json").write_text(json.dumps(original, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    grade()
