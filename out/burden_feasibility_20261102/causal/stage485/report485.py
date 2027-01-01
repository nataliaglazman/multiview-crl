"""Validate stage 485's aggregate comparisons and write the group tables."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
MODELS=("original","agnostic")
CONTROLS=("intact","random","matched")
ORDER=("intact","joint8","matched","random","scanner","motion","contrast","joint0",
       "joint1","joint2","joint4","joint16","difference","separate")


def records(model,verbose=True):
    data=json.loads((HERE/(model+".json")).read_text())
    scores=data["scores"]
    ref=json.loads((HERE.parent/"stage476/back/netrule.json").read_text())["values"]["plain" if model=="original" else "new"]
    assert set(ORDER)==set(scores)
    def at(arm,key):
        return scores[arm]["measurements"][key]["value"][0]
    for a,b in (("whole","read"),("independent","own"),("faint","faint"),
                ("predict","agree"),("T1_whole","T1"),("FLAIR_whole","FLAIR")):
        np.testing.assert_allclose(at("intact",a),ref[b],atol=.001)
    table=[]
    for arm in ORDER:
        row=scores[arm]
        for key,vals in row["measurements"].items():
            assert np.isfinite(list(vals.values())).all()
            assert all(q[1]<=q[2] for q in vals.values())
            line=[model,arm,key,*vals["value"]]
            for base in CONTROLS:
                k="minus_"+base
                if k in vals:
                    np.testing.assert_allclose(vals[k][0],at(arm,key)-at(base,key),atol=1e-10)
                    line.extend(vals[k])
                else:
                    line.extend([""]*3)
            table.append(line)
        for key in ("whole","T1_whole","FLAIR_whole","removed_whole"):
            if key in row["measurements"]:
                f=["volumes inside the brain","cortical area","cortical volume","cortical thickness"]
                np.testing.assert_allclose(at(arm,key),np.mean([at(arm,key.replace("whole",x)) for x in f]))
    m=scores["joint8"]["measurements"]
    stable=all(m[k]["minus_"+b][2]<0 for b in ("intact","matched") for k in ("motion","scanner"))
    gain=min(m["correlation"]["minus_"+b][1] for b in ("intact","matched"))>0
    kept=min(m[k]["minus_intact"][1]+v for k,v in (("whole",.005),("independent",.005),("faint",.01)))>0
    assert data["checks"]=={"more_stable":stable,"improved_alignment":gain,
                            "anatomy_within_margin":kept,"useful":stable and gain and kept}
    for kind in ("random","matched"):
        for k,j in data["controls"][kind].items():
            assert j["min"]-1e-9<=at(kind,k)<=j["max"]+1e-9
            assert j["n"]==(32 if k in ("correlation","cosine","scanner","motion","repeat","contrast") else 4)
    if verbose:
        print(model,data["checks"])
        cols=("correlation","cosine","predict","whole","independent","faint","scanner","motion","repeat","contrast")
        print("arm",*cols,"variance, association (whole, independent)")
        for label in ORDER:
            g=scores[label]["geometry"]
            print(label.ljust(11),*[format(at(label,k),".4f") for k in cols],
                  " | ",*[format(g[k],".4f") for k in ("variance_removed","association","independent_association")])
        for k,v in m.items():
            if k[:2] in ("T1","FL") and "whole" not in k:
                continue
            print(k, " ".join(f"{b} {x[0]:.5f} [{x[1]:.5f},{x[2]:.5f}]" for b,x in v.items() if b!="minus_random"))
        for k in CONTROLS+("joint8",):
            print(k,scores[k]["geometry"])
    return scores,table


def main():
    all_rows,geo=[],[]
    for model in (sys.argv[1:] or MODELS):
        data,rows=records(model)
        all_rows.extend(rows)
        for arm in ORDER:
            g=data[arm]["geometry"]
            geo.append([model,arm,*g["removed"],*[g[k] for k in (
                "variance_removed","association","independent_association","power_t1","power_flair")]])
    if not sys.argv[1:]:
        with (HERE/"scores.csv").open("w") as f:
            out=csv.writer(f,lineterminator="\n")
            out.writerow(["model","projection","metric"]+[tag+s for tag in ["value",*["minus_"+c for c in CONTROLS]]
                         for s in ["","_low95","_high95"]])
            out.writerows(all_rows)
        with (HERE/"overlap.csv").open("w") as f:
            out=csv.writer(f,lineterminator="\n")
            out.writerow(["model","projection","directions_T1","directions_FLAIR","variance_removed",
                          "anatomy_association_share","independent_association_share","contrast_R2_T1","contrast_R2_FLAIR"])
            out.writerows(geo)
        print("Verified",len(all_rows),"scores and",len(geo),"projection summaries")


if __name__=="__main__":
    main()
