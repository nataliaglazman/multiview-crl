"""Freeze, verify, and separately grade the additional 20 models."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from roster import S, D, OLD, sha
from extra_runs import extra
from grade import one, FACTORS
from score import read_one, log_volume
from report import named, assess


def freeze():
    m = json.loads((S/"manifest.json").read_text())
    seen = {r["model"] for r in m["models"].values()}
    rows = []
    records = {}
    for g, seed, n, p in extra():
        f = S/"blind"/(n+".npz")
        with np.load(f) as a:
            assert a["model"] == sha(p/"model.pt") and str(a["model"]) not in seen
            seen.add(str(a["model"]))
            assert a["program"] == sha(S/"measure.py") and a["source"] == sha(OLD/"volume.py")
            assert a["error"].max() < .05 and a["gap"].max() < .0001
            records[n] = dict(model=str(a["model"]), scores=sha(f))
            row = dict(group=g, seed=seed, name=n, **read_one(f))
            e = a["eig"][:, :, 0, :]
            direct = np.exp2((log_volume(e) - e.shape[-1]/2*np.log2(e.mean(-1))).mean())
            assert abs(direct-float(row["fraction"])) < 1e-9
            rows.append(row)
    assert len(seen) == 100 and sha(S/"score.py") == m["program"]
    with (S/"extra_decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    digest = sha(S/"extra_decisions.csv")
    print("Additional scores frozen",digest,flush=True)
    for _,_,n,p in extra():
        with np.load(S/"blind"/(n+".npz")) as a, np.load(D/"causal"/(p.name+".npz")) as b:
            ref = np.stack([b["emb_view1"], b["emb_view2"]]).astype(float)
            r = float((np.sqrt(((a["raw"] - ref)**2).mean(1)) / ref.std(1)).max())
            records[n]["rms"] = r
    (S/"extra_manifest.json").write_text(json.dumps(dict(models=records, decisions=digest),indent=2)+"\n")
    assert all(r["rms"] <= .001 for r in records.values()), [k for k,v in records.items() if v["rms"]>.001]
    return rows, digest


def main():
    rows, digest = freeze()
    with ProcessPoolExecutor(max_workers=5) as pool:
        truth = dict(pool.map(one, [(*t, False) for t in extra()]))
    assert sha(S/"extra_decisions.csv") == digest
    for row in rows:
        v = truth[row["name"]]
        row.update(complete=int(v["complete"]), weakest=v["weakest"])
    with (S/"extra_by_model.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (S/"extra_factors.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "name", "view", *FACTORS])
        for row in rows:
            for v, z in zip(("T1","FLAIR"),truth[row["name"]]["views"]):
                w.writerow([row["group"],row["name"],v,*z["r2"]])
    result = {}
    for g in ("suff","lean"):
        group = [r for r in rows if r["group"] == g]
        a = dict(named=named(group, truth), **assess(group))
        result[g] = a
        print(g, a["named"]["common"], a["warning"])
    with (S/"by_model.csv").open() as f:
        initial = [dict(r,complete=int(r["complete"])) for r in csv.DictReader(f)]
    result["all_100"] = assess(initial + rows)
    print("Combined",result["all_100"]["warning"])
    (S/"extra_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
