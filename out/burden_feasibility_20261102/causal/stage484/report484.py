"""Make a compact comparison from group data only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
models = ("original","agnostic")
colors = ("#244e89","#b44b15")
r = json.loads((HERE/"results.json").read_text())
u = json.loads((HERE/"repeat.json").read_text())
rows = []
for view in ("t1","flair"):
    vals = [r["entropy"][view][m] for m in models]
    for key in ("spectrum","cosine_spectrum"):
        for stat in ("bits","effective_rank","rank90"):
            a,b = [v[key][stat] for v in vals]
            rows.append(["entropy",view,key+"_"+stat,272,a,b,b-a,None,None])
    for key in ("projected_bits","sign_bits"):
        a,b = [v[key] for v in vals]
        rows.append(["entropy",view,key,272,a,b,b-a,None,None])

def add(group,name,metric,x):
    rows.append([group,name,metric,x["n"],x["original"][0],x["agnostic"][0],*x["delta"]])

for name,sub in r["conditions"].items():
    for key in ("standard","raw","cohort"):
        add("shift",name,key,sub[key])
    for view,vals in sub["per_view"].items():
        add("shift",name,view,vals)
for name,sub in r["decoding"].items():
    for view,vals in sub.items():
        add("accuracy",name,view,vals)
for view,sub in r["contrast"].items():
    add("contrast",view,"shift",sub["shift"])
    a,b = [sub["power_r2"][m] for m in models]
    rows.append(["contrast",view,"power_r2",272,a,b,b-a,None,None])
for name,sub in u.items():
    for key,vals in sub.items():
        add("followup",name,key,vals)
with (HERE/"comparison.csv").open("w") as f:
    w = csv.writer(f,lineterminator="\n")
    w.writerow(["group","condition","measure","n",*models,"agnostic_minus_original","delta_low95","delta_high95"])
    w.writerows(rows)

plt.rcParams.update({"font.size":10,"text.color":"#172e43","axes.labelcolor":"#314860",
                     "xtick.color":"#314860","ytick.color":"#314860","axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#a8b4be"})
fig,(left,right) = plt.subplots(1,2,figsize=(12.3,5.35),gridspec_kw={"width_ratios":[.83,1.2]})
fig.subplots_adjust(left=.085,right=.955,top=.72,bottom=.235,wspace=.55)
fig.text(.045,.902,"Code variation and response to repeat scans",weight="bold",fontsize=18)
fig.text(.045,.835,"Frozen 2 mm networks    /    Seed 42    /    T1 and FLAIR unless specified",fontsize=10)
for ax,title in zip((left,right),("Effective directions on ADNI","Change within the same person")):
    ax.set_title(title,loc="left",pad=12,weight="bold",fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dfe6eb")
    ax.tick_params(axis="y",length=0,pad=8)
for j,(m,c) in enumerate(zip(models,colors)):
    y = np.arange(2)+(j-.5)*.31
    vals = [r["entropy"][v][m]["spectrum"]["effective_rank"] for v in ("t1","flair")]
    left.barh(y,vals,height=.27,label=("Original contrastive","Agnostic")[j],color=c)
    for yv,value in zip(y,vals):
        left.text(value+4,yv,f"{value:.1f}",va="center",color=c,weight="bold")
    vals = np.array([r["conditions"][q]["standard"][m] for q in ("repeat","scanner","less_motion","motion")])
    y = np.arange(4)+(j-.5)*.28
    right.errorbar(vals[:,0],y,xerr=[vals[:,0]-vals[:,1],vals[:,2]-vals[:,0]],fmt="o",color=c,
                   capsize=3,ms=6,linewidth=1.8)
    for yv,(x,_,hi) in zip(y,vals):
        right.text(hi+.008,yv,f"{x:.3f}",va="center",color=c,fontsize=9)
left.set_yticks([0,1],["T1","FLAIR"])
left.set_xlim(0,200)
left.set_ylim(1.7,-.7)
left.set_xlabel("Effective rank from spectral entropy",labelpad=8)
right.set_yticks(range(4),["Same scanner (9)","Other scanner (20)","Slight motion, T1 (141)","Strong motion, T1 (147)"])
right.set_ylim(3.55,-.55)
right.set_xlim(0,.35)
right.set_xlabel("Mean squared code change relative to differences between people",labelpad=8,fontsize=9)
fig.legend(loc="upper right",bbox_to_anchor=(.967,.888),frameon=False,ncol=2)
fig.text(.045,.075,"Reference group of 272 people. A shift of 1 equals the mean squared difference between two independent draws from that group.",fontsize=9)
fig.text(.045,.033,"Bars on the right show 95% intervals for each mean. See the paired differences in the table to compare models. Participant counts are in parentheses.",fontsize=9)
fig.savefig(HERE/"comparison.png",dpi=145)
