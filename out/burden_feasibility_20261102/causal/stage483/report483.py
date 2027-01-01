"""Create group comparison tables and the diagnostic plot from aggregate outputs only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = HERE / "back"
MODELS = ("original", "agnostic")
COLORS = ("#30559a", "#b84c15")
WIDTH = [8, 16, 32, 64, 128, 256, 512]


def main():
    r = json.loads((RESULT / "results.json").read_text())
    sizes = [32, 64, 128, 218, 300, int(round(np.mean(r["max_n"])))]
    case = [str(n) for n in sizes[:-1]]+["full"]
    cuts = ["both"+str(k) for k in WIDTH[:-1]]+["full"]
    with (HERE/"agreement.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "fit", "quantity", "mean", "lower95", "upper95",
                         "FLAIR_to_T1", "T1_to_FLAIR"])
        for m in MODELS:
            for key,row in r[m]["scores"].items():
                for q,v in row["mean"].items():
                    writer.writerow([m,key,q,*v,row["T1"][q],row["FLAIR"][q]])
    plt.rcParams.update({"font.size":10, "axes.spines.right":False, "axes.spines.top":False,
                         "axes.edgecolor":"#bac1c8", "text.color":"#162837", "axes.labelcolor":"#31475c",
                         "xtick.color":"#395066", "ytick.color":"#395066"})
    fig, axs = plt.subplots(2, 2, figsize=(12,8.6))
    fig.subplots_adjust(top=.83, bottom=.12, hspace=.53, wspace=.21, left=.075, right=.97)
    blocks = []
    for m, color in zip(MODELS, COLORS):
        tab = r[m]["scores"]
        for ax, x, names in ((axs[0,0], sizes, case), (axs[0,1], WIDTH, cuts)):
            for kind, style, marker in (("linear","-","o"), ("gaussian","--","s")):
                y = np.array([tab[n]["mean"][kind] for n in names])
                ax.plot(x, y[:,0], color=color, ls=style, marker=marker, lw=2,
                        markersize=5, markerfacecolor=color if kind=="linear" else "white")
                if kind=="linear":
                    ax.fill_between(x,y[:,1],y[:,2],color=color,alpha=.1,lw=0)
        d = np.genfromtxt(RESULT/(m+"_directions.csv"),names=True,delimiter=",")
        assert np.array_equal(d["rank"], np.arange(1,513))
        assert np.isclose(d["cumulative_score"][-1],r[m]["paired"]["sum"])
        cum = (d["T1_cumulative_share"]+d["FLAIR_cumulative_share"])/2
        assert np.isclose(cum[-1],1) and np.all(np.diff(cum)>=0)
        totals = [d["cumulative_score"],cum]
        for method in ("linear", "gaussian"):
            totals.append((d["T1_cumulative_"+method]+d["FLAIR_cumulative_"+method])/2)
        for start, end in [(0,64), (64,512), (0,512)]:
            blocks.append([m,start+1,end,*[v[end-1]-(v[start-1] if start else 0) for v in totals]])
        for ax,y in zip(axs[1],(d["cumulative_score"],cum)):
            ax.plot(d["rank"],y,color=color,lw=2.5)
            ax.plot(64,y[63],"o",color=color,ms=6)
        axs[1,0].annotate(f"{d['cumulative_score'][-1]:.1f}", (512,d["cumulative_score"][-1]),
                          xytext=(-6,4), textcoords="offset points", ha="right",
                          color=color,weight="bold")
        axs[1,1].annotate(f"{cum[63]:.0%}", (64,cum[63]), xytext=(-7,3),
                          textcoords="offset points",ha="right",color=color,weight="bold")
    with (HERE/"paired_blocks.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["model","first_rank","last_rank","sum_positive_squared_correlations",
                         "variance_share","linear_full_R2_contribution","gaussian_full_R2_contribution"])
        writer.writerows(blocks)
    axs[1,0].annotate("Both near 43 at 64", (64,43.4), xytext=(-10,18),
                      textcoords="offset points", ha="right",fontsize=9,
                      arrowprops={"arrowstyle":"-", "color":"#687987"})
    for ax, title, xlabel, ylabel in zip(axs.ravel(),
        ("A    More people to fit the predictor", "B    Predicting the retained components",
         "C    Sum of squared positive correlations", "D    Share of code variance in the paired directions"),
        ("People per fit", "Leading components kept in both codes", "Number of paired directions", "Number of paired directions"),
        ("Full-code R²", "Retained-code R²", "Cumulative score", "Cumulative variance")):
        ax.set_title(title, loc="left", pad=11, fontsize=12, weight="bold")
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y",color="#e5eaee")
        ax.set_axisbelow(True)
    axs[0,0].set_xticks(sizes)
    axs[0,1].set_xscale("log",base=2)
    axs[0,1].set_xticks(WIDTH,labels=list(map(str,WIDTH)))
    for ax in axs[0]:
        ax.set_ylim(bottom=0)
    for ax in axs[1]:
        ax.axvline(64, ls=":", lw=1.3, color="#9da8af", zorder=0)
        ax.set_xscale("log",base=2)
        ax.set_xticks([1,4,16,64,256,512], labels=["1","4","16","64","256","512"])
        ax.set_ylim(bottom=0)
    axs[1,0].set_ylim(top=187)
    axs[1,1].set_ylim(top=1.08)
    axs[1,1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.text(.075,.947,"How well does each scan predict the other?",fontsize=19,weight="bold")
    fig.text(.075,.90,"ADNI    /    2 mm    /    seed 42    /    272 scored people",fontsize=10)
    legends = [Line2D([0],[0],color=c,lw=3,label=m.title()) for m,c in zip(MODELS,COLORS)]
    legends += [Line2D([0],[0],color="#384955",ls=s,marker=k,label=h) for s,k,h in
                (("-","o","Linear"),("--","s","Gaussian"))]
    fig.legend(handles=legends,loc="lower right",bbox_to_anchor=(.98,.88),frameon=False,ncol=4)
    fig.text(.075,.042,"Shading shows 95% intervals for the linear predictor. In B, each fit uses about 377 people. The point at 512 uses the full code.",fontsize=9)
    fig.text(.075,.020,"Panels C and D use the same order of paired directions. Panel D counts overlapping variance only once.",fontsize=9)
    fig.savefig(HERE/"agreement.png",dpi=170)


if __name__ == "__main__":
    main()
