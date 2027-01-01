"""Join outcomes only when all single-model decisions have been fixed."""
import csv
import json
import math
from collections import defaultdict

import numpy as np

from inventory import S, OLD, ROOT, SPOT, roster, challenge, digest


def frozen():
    table = S/"scores_before_join.csv"
    m = json.loads((S/"manifest.json").read_text())
    assert m["frozen"] == digest(table)
    assert m["inputs"] == [digest(S/f) for f in ("measure.py","inventory.py","residuals.py","rules.md","images.py")]
    with table.open() as f:
        scores = {r["name"]: r for r in csv.DictReader(f)}
    assert len(scores) == 130 and set(m["models"]) == set(scores)
    for n,r in scores.items():
        assert digest(S/"blind"/(n+".npz")) == m["models"][n]["measurement"]
        assert int(r["flag"]) == (float(r["scan"])>.50)
    return scores


def combine():
    scores = frozen()
    prior = {}
    for fname in ("by_model.csv","extra_by_model.csv"):
        with (OLD/fname).open() as f:
            for r in csv.DictReader(f):
                n = r["name"]
                prior[n] = {"complete":int(r["complete"]), "fraction":float(r["fraction"]),
                            "volume_flag":int(r["warning"])}
    assert len(prior) == 100
    rows = []
    extra = {n:archive for g,i,n,_,_,archive in challenge()}
    for g,seed,n,p,b,path in roster():
        if g in SPOT:
            suffix = "_wr" if g=="wr" else ""
            stage = 351 if g=="h11" else 302
            record = json.loads((S.parent/f"stage{stage}/run/scores{suffix}.json").read_text())["rows"][f"{g}_s{seed}"]
            assert (ROOT / record["path"]).resolve() == extra[n].resolve()
            j = record["names"].index("spot")
            r2 = np.array([record[v]["r2"] for v in ("T1","FLAIR")])
            assert (np.delete(r2,j,axis=1) >= .4).all()
            assert (r2[:,j].min() >= .4) == record["complete"] == (g=="h11")
            with np.load(path) as d:
                frac = float(d["fraction"])
                e = d["eig"]
                direct = np.sqrt(e).prod(-1)/(e.mean(-1)**(e.shape[-1]/2))
                assert abs(np.exp(np.mean(np.log(direct))) - frac) < 1e-9
            outcome = dict(complete=int(record["complete"]),fraction=frac,volume_flag=int(frac<.10),
                           spot_t1=r2[0,j],spot_flair=r2[1,j])
        else:
            outcome = dict(**prior[n],spot_t1="",spot_flair="")
        assert outcome["volume_flag"] == (outcome["fraction"] < .1)
        rows.append(dict(group=g,seed=seed,bank=b,**scores[n],**outcome))
    with (S/"by_model.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def score(r,k):
    if k=="volume":
        return -float(r["fraction"])
    return float(r[k])


def flag(r,k):
    if k=="volume":
        return bool(r["volume_flag"])
    if k in ("scan40","scan60"):
        return score(r,"scan") > (.40 if k=="scan40" else .60)
    return score(r,k) > .50


def summarize(rows,method):
    failed = [r for r in rows if not r["complete"]]
    ok = [r for r in rows if r["complete"]]
    caught = sum(flag(r,method) for r in failed)
    errors = sum(flag(r,method) for r in ok)
    out = dict(incomplete=len(failed),complete=len(ok),caught=caught,false_alarms=errors)
    k = "scan" if method in ("scan40","scan60") else method
    vals = [score(r,k) for r in rows]
    out.update(lo=min(vals),hi=max(vals),median=float(np.median(vals)))
    if failed and ok:
        pairs = [(score(a,k)>score(b,k))+.5*(score(a,k)==score(b,k)) for a in failed for b in ok]
        fp_budget = sum(flag(r,"volume") for r in ok)
        # Descriptive upper count among thresholds at or below volume's false alarm count.
        boundary = sorted([score(r,k) for r in ok],reverse=True)
        edge = boundary[fp_budget] if fp_budget<len(ok) else -math.inf
        out.update(sensitivity=caught/len(failed),specificity=1-errors/len(ok),
                   balanced=.5*(caught/len(failed)+1-errors/len(ok)),auc=sum(pairs)/len(pairs),
                   pairs=len(pairs),wins=sum(pairs),at_same_fp=sum(score(r,k)>edge for r in failed))
    return out


METHODS = ("volume","scan","scaled","backbone","separate","scan40","scan60",
           "from_t1","from_flair","subset","half1","half2","scan_shuffled","backbone_shuffled")


def judge():
    rows = combine()
    cells = defaultdict(list)
    main = [r for r in rows if r["group"] not in SPOT]
    spot = [r for r in rows if r["group"] in SPOT]
    assert len(main)==100 and len(spot)==30
    for r in rows:
        cells[r["group"]].append(r)
    mixed = {g:rr for g,rr in cells.items() if len({r["complete"] for r in rr}) == 2}
    selections = {**cells, "main":main,"challenge":spot,
                  "mixed":[r for r in main if r["group"] in mixed],
                  "other":[r for r in main if r["group"] not in ("suff","lean")]}
    stats = {g:{m:summarize(rr,m) for m in METHODS} for g,rr in selections.items()}
    ref = stats["main"]["volume"]
    assert (ref["incomplete"],ref["caught"],ref["false_alarms"]) == (67,25,1)
    desc = {}
    for m in METHODS:
        a = stats["main"][m]
        wins = sum(stats[g][m]["wins"] for g in mixed)
        n = sum(stats[g][m]["pairs"] for g in mixed)
        misses = {g:stats[g][m]["caught"]/len(cells[g]) for g in ("tau1","w","wr")}
        sup = (a["balanced"] >= ref["balanced"]+.05 and a["auc"]>ref["auc"])
        useful = min(a["sensitivity"],a["specificity"],*misses.values())>=.8 and stats["h11"][m]["false_alarms"]<=2
        better = [r for r in main if flag(r,m)!=flag(r,"volume")]
        desc[m] = dict(within_wins=wins,within_pairs=n,within_auc=wins/n,better=bool(sup),
                       useful=bool(useful), gained=sum(flag(r,m) for r in better if not r["complete"]),
                       lost=sum(not flag(r,m) for r in better if not r["complete"]))
    report = dict(by_group=stats,comparison=desc,mixed=list(mixed))
    (S/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("100 models       caught/67  FP/33  balanced   AUROC    within   at 1 FP")
    for m,d in desc.items():
        a = stats["main"][m]
        print(f"{m:18s}{a['caught']:4d}      {a['false_alarms']:3d}    {a['balanced']:.3f}     {a['auc']:.3f}     "
              f"{d['within_auc']:.3f}    {a['at_same_fp']:3d}")
    for g in ("tau1","w","wr","h11","mixed","suff","lean","other"):
        print(g, [(m,stats[g][m]["caught"],stats[g][m]["false_alarms"]) for m in METHODS[:5]])
    print("Primary",desc["scan"])
    for g in SPOT:
        print(g, "spot recovery min, max", [(k, min(r[k] for r in cells[g]),max(r[k] for r in cells[g]))
               for k in ("spot_t1","spot_flair")])


if __name__=="__main__":
    judge()
