"""Overview of the blind measurements and the diagnostic follow-up."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from report import S


def main():
    s=json.loads((S/"summary.json").read_text())["summary"]
    m=json.loads((S/"matched.json").read_text())
    with (S/"locations.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["bank"]=="faint"]
    ink,grey,grid,teal,orange,blue="#163248","#47647A","#DAE3E9","#007968","#B6481B","#3168A1"
    plt.rcParams.update({"font.sans-serif":["Lato","DejaVu Sans"],"font.size":11,"text.color":ink,
                         "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey,"pdf.fonttype":42})
    fig=plt.figure(figsize=(12.6,8.4))
    def title(x,y,t,size=14):
        fig.text(x,y,t,weight="bold",fontsize=size)
    def text(x,y,t,size=11):
        fig.text(x,y,t,fontsize=size,color=grey)
    def clean(ax):
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=grid,lw=.75)
    title(.046,.943,"How much does the original scan add?",21)
    text(.046,.903,"Gain in prediction on unseen people, measured in extra percentage points of variation explained.",12)
    title(.046,.83,"Whole scan added to the code")
    title(.544,.83,"One local region added to the code")
    text(.046,.79,"Target scan averaged over blocks of different sizes")
    text(.544,.79,"Best region per size, chosen on separate people")
    legend=[Line2D([],[],marker=m,color=c,label=label,lw=2) for c,label,m in
            [(orange,"67 failed recovery","o"),(teal,"33 passed recovery","s")]]
    legend.append(Line2D([],[],color=grey,ls="--",label="3-point warning threshold"))
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.894),ncol=3,frameon=False,fontsize=10.9)
    scales=[]
    for left,which,ks,lim in [(.082,"whole",[1,2,4,8,16],15),(.579,"local",[4,8,16,32,64],40)]:
        ax=fig.add_axes([left,.538,.347,.212])
        ax.axhline(3,ls="--",lw=1.2,color=grey)
        for g,c,marker in [("failed",orange,"o"),("passed",teal,"s")]:
            values=[100*s[g][which+str(k)]["gain"] for k in ks]
            ax.plot(range(5),values,c=c,lw=2.2,marker=marker,ms=7)
            scales.extend((which,g,k,v) for k,v in zip(ks,values))
        ax.set_xlim(-.16,4.16)
        ax.set_ylim(-.6,lim)
        ax.set_yticks([0,5,10,15] if lim==15 else [0,10,20,30,40])
        ax.set_xticks(range(5),ks)
        ax.set_xlabel("Block side in voxels" if which=="whole" else "Region side in voxels",labelpad=6)
        clean(ax)
    with (S/"scales.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["method","group","side","median_gain_percentage_points"])
        w.writerows(scales)
    title(.046,.416,"All 20 models missed the same faint spot")
    text(.046,.374,"The spot region ranked second to fourth out of 912. It never ranked first. Each line below follows one model.")
    ax=fig.add_axes([.082,.128,.52,.195])
    vals=np.array([[m[r["name"]][k]["gain"]*100 for k in ("original","shuffled","restored")] for r in rows])
    ax.plot([0,1,2],vals.T,lw=1.1,c=blue,alpha=.32)
    ax.axhline(3,ls="--",lw=1,color=grey)
    for i,v in enumerate(np.median(vals,axis=0)):
        ax.scatter(i,v,s=70,c=blue,edgecolor="white",zorder=3)
        ax.text(i,v+6.2 if i<2 else v+3.1,f"{v:.1f}",color=ink,ha="center",weight="bold",fontsize=12)
    ax.set_xticks([0,1,2],["Original code","Add shuffled spot value","Add true spot value"])
    ax.set_xlim(-.16,2.16)
    ax.set_yticks([0,10,20])
    ax.set_ylim(-1,29)
    clean(ax)
    title(.675,.281,"Why the gain matters",13)
    text(.675,.235,"Adding the true value removes most")
    text(.675,.206,"of the scan’s advantage at the spot.")
    text(.675,.158,"We used the known location only")
    text(.675,.129,"after the scores were frozen.")
    text(.046,.038,"Top panels show medians over 100 models. The location check at bottom is exploratory. Two directions were averaged.",10.5)
    fig.savefig(S/"comparison.png",dpi=140)
    fig.savefig(S/"comparison.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
