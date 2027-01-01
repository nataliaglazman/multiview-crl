"""Reproduce the main figure from the aggregate CSV only."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
with (HERE/"scores.csv").open() as f:
    results={(r["model"],r["projection"],r["metric"]):r for r in csv.DictReader(f)}

plt.rcParams.update({"font.size":10,"axes.edgecolor":"#c2d1d7","axes.labelcolor":"#294052",
                     "text.color":"#192f40","axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":"#345165","ytick.color":"#345165"})
fig,axes=plt.subplots(2,2,figsize=(11.5,7.8))
fig.subplots_adjust(left=.095,right=.97,bottom=.17,top=.80,wspace=.22,hspace=.53)
fig.text(.06,.926,"What changes when scan-sensitive directions are removed?",fontsize=17,weight="bold")
fig.text(.06,.865,"2 mm    /    Seed 42    /    Changes relative to the intact codes",fontsize=10)
counts=[3,4,5,7,11,19]
labels=["joint"+str(k-3) for k in counts]
colors=["#244e89","#b54917"]
for ax,key,title,yl in zip(axes.flat,["scanner","motion","correlation","whole"],
         ["Different scanners, 20 volunteers","Strong motion, 147 volunteers, T1",
          "T1–FLAIR alignment, 272 people","Anatomical prediction, 253 measures"],
         ["Reduction in squared shift","Reduction in squared shift","Change in mean correlation","Change in R²"]):
    ax.set_title(title,loc="left",fontsize=12,pad=9,weight="bold")
    ax.set_ylabel(yl,labelpad=6)
    ax.set_xticks(counts)
    ax.grid(axis="y",color="#e5eaee")
    ax.axvline(11,ls=":",c="#657b89",lw=1)
    ax.axhline(0,c="#8da0ae",lw=1)
    ax.set_axisbelow(True)
    for i,(model,color) in enumerate(zip(("original","agnostic"),colors)):
        vals=np.array([[float(results[model,label,key]["minus_intact"+ext]) for ext in ("","_low95","_high95")]
                       for label in labels])
        if key in ("motion","scanner"):
            vals= -vals[:,[0,2,1]]/float(results[model,"intact",key]["value"])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            mark=f"{vals[4,0]:.0%}"
        else:
            mark=f"{vals[4,0]:+.4f}"
            ax.fill_between(counts,vals[:,1],vals[:,2],color=color,alpha=.12,lw=0)
        ax.plot(counts,vals[:,0],lw=2,color=color,marker=("o","s")[i],ms=4.5)
        ax.scatter([11],[vals[4,0]],s=66,marker=("o","s")[i],color=color,edgecolors="white",zorder=4)
        off=10 if (i==0) != (key=="whole") else -16
        if key=="correlation" and i==0:
            off=23
        ax.annotate(mark,(11,vals[4,0]),xytext=(5,off),textcoords="offset points",
                    color=color,fontsize=10,weight="bold")
    if key in ("motion","scanner"):
        ax.set_ylim(-.025,.64)
    elif key=="correlation":
        ax.set_ylim(-.004,.020)
    else:
        ax.set_ylim(-.064,.004)
    if key in ("correlation","whole"):
        ax.set_xlabel("Directions removed from each scan")
handles=[Line2D([0],[0],c=c,marker=m,lw=2,label=l) for c,m,l in zip(colors,["o","s"],["Original contrastive","Agnostic"])]
fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.98,.912),ncol=2,frameon=False)
fig.text(.06,.073,"Each point removes one motion direction and two contrast directions, plus 0–16 scanner directions. The main test removes 11 in total.",fontsize=9.4)
fig.text(.06,.042,"Shading shows paired 95% intervals on the lower panels. Anatomy and alignment are scored on the same held-out people.",fontsize=9.4)
fig.savefig(HERE/"comparison.png",dpi=145)
