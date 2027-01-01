"""Join labels only to frozen measurements. Recount all warnings and within-group pairs."""
import csv
import json
import hashlib
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
OLD = S.parent/"stage378"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_check():
    meta = json.loads((S/"manifest.json").read_text())
    file = S/"scores_before_join.json"
    assert meta["scores"]==digest(file)
    rows = json.loads(file.read_text())
    assert len(rows)==130 and set(rows)==set(meta["models"])
    assert digest(S/"controls.json")==meta["controls"]
    assert all(digest(S/name)==value for name,value in meta["scripts"].items())
    for n,h in meta["models"].items():
        path = S/"blind"/(n+".json")
        assert digest(path)==h
        out = json.loads(path.read_text())
        assert rows[n]==out["result"] and out["data"]==digest(path.with_suffix(".npz"))
        for key in ("whole","local"):
            win = max(rows[n][key].values(),key=lambda item:item["val"])
            assert win==rows[n][key+"_best"]
            assert win["flag"]==(win["gain"]>=.03 and win["low"]>0)
    return rows


def rank(sub,metric):
    positive = [r for r in sub if not r["pass"]]
    negative = [r for r in sub if r["pass"]]
    pairs = [(r[metric]-s[metric],r["group"]==s["group"]) for r in positive for s in negative]
    def count(xs):
        wins = sum((x>0)+.5*(x==0) for x in xs)
        return dict(wins=wins,n=len(xs),fraction=wins/len(xs))
    return dict(all=count([v for v,_ in pairs]),same=count([v for v,same in pairs if same]))


def summary(sub,key):
    entry = [r[key] for r in sub]
    def med(name):
        return float(np.median([r[name] for r in entry]))
    return dict(n=len(entry),flag=sum(r["flag"] for r in entry),
                at01=sum(int(r["low"]>0 and r["gain"]>=.01) for r in entry),
                at05=sum(int(r["low"]>0 and r["gain"]>=.05) for r in entry),
                positive=sum(r["positive"] for r in entry),
                half=sum(r["first"]>0 and r["second"]>0 for r in entry),
                both=sum(r["t1_to_flair"]>0 and r["flair_to_t1"]>0 for r in entry),
                mean=float(np.mean([r["gain"] for r in entry])),
                **{k:med(k) for k in ("gain","t1_to_flair","flair_to_t1","base","aug","shuffled","mean_gain")})


def main():
    blind = freeze_check()
    with (OLD/"by_model.csv").open() as f:
        old = {r["name"]:r for r in csv.DictReader(f)}
    assert set(old)==set(blind)
    rows, long = [],[]
    for n,out in blind.items():
        labels = old[n]
        fields = dict(name=n,bank=labels["bank"],group=labels["group"],seed=int(labels["seed"]),
                      complete=int(labels["complete"]),volume=-float(labels["fraction"]),
                      scan=float(labels["scan"]),volume_flag=int(labels["volume_flag"]),scan_flag=int(labels["flag"]))
        row = {**fields,"pass":fields["complete"]}
        for kind in ("whole","local"):
            win = out[kind+"_best"]
            row[kind+"_best"]=win
            row[kind+"_gain"]=win["gain"]
            row[kind+"_mean"]=out[kind+"_mean"]
            for k,r in out[kind].items():
                row[kind+k]=r
                long.append(dict(**fields,method=kind,chosen=r==win,cube=r.get("cube",""),
                                 **{s:v for s,v in r.items() if s!="cube"}))
        rows.append(row)
    with (S/"per_scale.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(long[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(long)
    main = [r for r in rows if r["bank"]=="main"]
    groups = dict(main=main,passed=[r for r in main if r["pass"]],failed=[r for r in main if not r["pass"]],
                  faint=[r for r in rows if r["bank"]=="faint"])
    for g in sorted(set(r["group"] for r in rows)):
        groups[g]=[r for r in rows if r["group"]==g]
    assert tuple(len(groups[k]) for k in ("main","passed","failed","faint","h11","tau1"))==(100,33,67,20,10,5)
    stats = {}
    for g,sub in groups.items():
        totals = {k:sum(r[k] for r in sub) for k in ("volume_flag","scan_flag")}
        stats[g] = {**totals,**{k:summary(sub,k) for k in sub[0] if isinstance(sub[0][k],dict)}}
    metrics = ["volume","scan","whole_gain","local_gain","whole_mean","local_mean"]
    rankings = {key:rank(main,key) for key in metrics}
    useful = {}
    for kind in ("whole_best","local_best"):
        useful[kind] = all(stats[g][kind]["flag"]/len(groups[g])>=.8 for g in ("failed","w","wr","tau1")) and all(
            stats[g][kind]["flag"]/len(groups[g])<=.2 for g in ("passed","h11"))
    table=dict(summary=stats,ranking=rankings,useful=useful)
    (S/"summary.json").write_text(json.dumps(table,indent=2,allow_nan=False)+"\n")
    for k in ("whole_best","local_best"):
        print(k,"n   flag  positive  median   shuffled   directions")
        for g in ("main","passed","failed","tau1","w","wr","faint","h11"):
            a=stats[g][k]
            print(f"{g:9s}",a["n"],a["flag"],a["positive"],*(round(a[s],5) for s in ("gain","shuffled","t1_to_flair","flair_to_t1")))
    print("ranking",rankings)
    print("useful",useful)


if __name__=="__main__":
    main()
