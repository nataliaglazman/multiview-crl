"""Exploratory location checks. Read ranks from frozen validation measurements only."""
import csv
import json
import numpy as np

from report import S, freeze_check


def at(data, xyz):
    grid=data["grid"]
    i = np.ravel_multi_index(np.array(xyz)//4,(16,)*3)
    where = np.flatnonzero((grid[:,0]==4)&(grid[:,1]==i))
    assert len(where)==1
    j=where.item()
    val=data["validation"]
    gain=data["summary"][:, :,0].mean(1)
    better=val>val[j]
    top = np.argsort(-val[grid[:,0]==4])[:5]
    ids = grid[grid[:,0]==4,1][top]
    coords = np.array(np.unravel_index(ids,(16,)*3)).T
    nearby = bool(np.any(np.max(abs(coords-np.array(xyz)//4),axis=1)<=1))
    assert sum(grid[:,0]==4)==912
    return dict(index=int(i),nearby=nearby,rank=int(1+sum(better & (grid[:,0]==4))),all_sizes=int(1+sum(better)),
                gain=float(gain[j]),val=float(val[j]),above=int(sum((gain>=.03)&(grid[:,0]==4))))


def analyze():
    scores=freeze_check()
    reads={}
    for filename in ("per_factor.csv","extra_factors.csv"):
        with (S.parent/"stage373"/filename).open() as f:
            for r in csv.DictReader(f):
                reads.setdefault(r["name"],[]).append(float(r["burden"]))
    for n,views in json.loads((S/"individual.json").read_text()).items():
        reads[n]=[r["r2"][2] for r in views]
    assert len(reads)==100
    for n,v in reads.items():
        assert len(v)==2
    table=[]
    with (S.parent/"stage378/by_model.csv").open() as f:
        for r in csv.DictReader(f):
            n=r["name"]
            b=r["bank"]
            xyz=dict(faint=(35,38,38),strong=(40,32,37),main=(27,22,37))[b]
            weak=sum(u<.4 for u in reads[n]) if b=="main" else (2 if b=="faint" else 0)
            with np.load(S/"blind"/(n+".npz")) as data:
                stats=at(data,xyz)
            table.append(dict(name=n,group=r["group"],bank=b,weak=weak,**stats))
            assert (stats["all_sizes"]==1)==(scores[n]["local_best"]["cube"]==stats["index"])
    with (S/"locations.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,table[0],lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    groups={k:[v for v in table if v["bank"]==k] for k in ("faint","strong")}
    groups.update({str(i)+" weak":[v for v in table if v["bank"]=="main" and v["weak"]==i] for i in range(3)})
    groups["tau1"]=[v for v in table if v["group"]=="tau1"]
    for k,rows in groups.items():
        if not rows:
            continue
        ranks=[r["rank"] for r in rows]
        all_ranks=[r["all_sizes"] for r in rows]
        print(k,len(rows),"min/median/max ranks",min(ranks),np.median(ranks),max(ranks),
              "top 5",sum(j<=5 for j in ranks),"all sizes",sum(j<=5 for j in all_ranks),
              "gain median pp",round(100*np.median([r["gain"] for r in rows]),3),
              "above .03",int(np.median([r["above"] for r in rows])),"nearby",sum(r["nearby"] for r in rows))
    print("five ranks",[v["rank"] for v in groups["tau1"]])


if __name__=="__main__":
    analyze()
