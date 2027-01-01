"""Summaries of the frozen test and separate labeled checks."""
import json

import numpy as np

from report import S,freeze_check


def compare():
    frozen = freeze_check()
    s = json.loads((S/"summary.json").read_text())["summary"]
    for g in ("main","passed","failed","tau1","faint","h11"):
        print(g,"selected and by scale. Median change in percentage points")
        for k,order in (("whole",["best",1,2,4,8,16]),("local",["best",4,8,16,32,64])):
            rows = [s[g][k+("_best" if j=="best" else str(j))] for j in order]
            print(" ",k, [round(100*v["gain"],3) for v in rows],"flags",[v["flag"] for v in rows],
                  "positive",[v["positive"] for v in rows])
    for b in ("main","faint","strong"):
        path=S/f"attribution_{b}.json"
        if not path.exists():
            continue
        d=json.loads(path.read_text())
        print(b,"oracle controls (missing variable, whole, best local, 4,8,16,32,64 at center), pp")
        for key,r in d["oracle"].items():
            print(key,*[round(v["gain"]*100,3) for v in (r["whole"],r["local"],*r["center"].values())])
        if b=="main":
            continue
        groups = d["learned"]
        print(b,"top hits",sum(v["hit"] for v in groups.values()),"median and best read",
              np.median([v["best_read"] for v in groups.values()],0),np.max([v["best_read"] for v in groups.values()],0))
        for k in ("4","8","16","32","64"):
            c = [v["center"][k] for v in groups.values()]
            a = np.array([v["gain"] for v in c])
            print(" scale",k,"hits",sum(v["hits"][k] for v in groups.values()),"median",round(100*np.median(a),4),
                  "T1->FL / FL->T1",np.round(100*np.median([v["by_view"] for v in c],0),3),end=" ")
            if b=="faint":
                extra = np.array([v["restored_center"][k]["gain"] for v in groups.values()])
                print("with spot",round(100*np.median(extra),4),"median reduction",round(100*np.median(a-extra),4),
                      "fell",int((a>extra).sum()),"times")
            else:
                print()
        if b=="faint":
            for method in ("local","whole"):
                a=np.array([frozen[n][method+"_best"]["gain"] for n in groups])
                c=np.array([v["restored_"+("best" if method=="local" else "whole")]["gain"] for v in groups.values()])
                print(method, "after add-back gain pp",np.round(100*np.median(c),3),
                      "median reduction",np.round(100*np.median(a-c),3),"fell",int((a>c).sum()))


if __name__=="__main__":
    compare()
