"""Plot the predeclared comparisons from the frozen model tables."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
from inventory import S


def main():
    with (S/"by_model.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    report = json.loads((S/"results.json").read_text())
    stats = report["by_group"]
    ref = json.loads((S/"oracle.json").read_text())["complete_input_correlation"]
    ink, grey, grid, good, bad = "#102F40","#466172","#D5E2E7","#007E70","#B44B21"
    plt.rcParams.update({"font.sans-serif":["Lato","DejaVu Sans"],"font.size":11.4,
                         "text.color":ink,"axes.labelcolor":grey,"xtick.color":grey,
                         "ytick.color":ink, "pdf.fonttype":42})
    fig=plt.figure(figsize=(12.6,7.6))
    fig.text(.04,.934,"What does a warning tell us about a single model?",fontsize=20,weight="bold")
    fig.text(.04,.884,"Each method scored one model at a time. Recovery of the known simulated factors was checked separately.",color=grey,fontsize=12.2)
    fig.text(.04,.799,"Original 100 models",weight="bold",size=14.5)
    fig.text(.535,.799,"30 models with a planted spot",weight="bold",size=14.5)
    hs=[Line2D([],[],marker=m,ms=8,color=c,ls="none",label=lbl) for m,c,lbl in
        [("o",good,"Incomplete models caught"),("X",bad,"Complete models flagged by mistake")]]
    fig.legend(handles=hs,loc="center right",bbox_to_anchor=(.979,.73),frameon=False,ncol=2,columnspacing=1.6,handletextpad=.3)
    for left,g in zip([.19,.68],["main","challenge"]):
        ax = fig.add_axes([left,.423,.273,.25])
        items = [("volume","Volume"),("scan","Scan errors"),("backbone","Internal features\none code for both"),("separate","Internal features\neach scan’s code")]
        for y,(k,_) in enumerate(items):
            entry = stats[g][k]
            for pos,num,den,marker,color in [(y-.18,entry["caught"],entry["incomplete"],"o",good),
                                              (y+.18,entry["false_alarms"],entry["complete"],"X",bad)]:
                x = num/den
                ax.scatter(x,pos,c=color,s=83 if marker=="o" else 105,marker=marker,zorder=4,clip_on=False)
                ax.text(x+(.038 if x<.73 else -.038),pos,f"{num}/{den}",ha="left" if x<.73 else "right",
                        va="center",color=color,size=10.2,weight="bold")
            if y!=3:
                ax.axhline(y+.5,lw=.7,color=grid)
        ax.set_xlim(-.02,1.02)
        ax.set_ylim(3.5,-.5)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_yticks(range(4),[t for k,t in items],fontsize=11.5)
        ax.grid(axis="x",color=grid,lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.04,.311,"The scan test raised an alarm even with all seven true factors as input",weight="bold",size=14.5)
    fig.text(.04,.263,"Held-out correlation between T1 and FLAIR prediction errors in the original bank. Each dot is one model.",color=grey)
    ax=fig.add_axes([.19,.115,.756,.099])
    for j,label in enumerate([1,0]):
        a = np.asarray([float(r["scan"]) for r in rows if r["bank"]=="main" and int(r["complete"])==label])
        ax.scatter(a,j+np.random.default_rng(378).uniform(-.17,.17,len(a)),s=21,c="#346C9F",alpha=.69,lw=.2,ec="white")
    ax.axvline(ref,ymax=.735,ls="--",lw=1.4,color=ink)
    ax.text(ref,-.62,f"True factors   {ref:.3f}",ha="center",va="center",fontsize=10.6,weight="bold")
    ax.set_yticks([0,1],["Complete","Incomplete"])
    ax.set_ylim(1.54,-.96)
    ax.set_xlim(.96,.98)
    ax.set_xticks([.96,.965,.970,.975,.980])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    fig.text(.04,.023,"The scan warning threshold was 0.50, well below the range shown. The faint and stronger spots came from different image banks.",fontsize=10.4,color=grey)
    fig.savefig(S/"comparison.png",dpi=140)
    fig.savefig(S/"comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
