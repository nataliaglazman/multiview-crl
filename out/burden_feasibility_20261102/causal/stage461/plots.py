"""Figures for RESULTS.md. Uses only the stage's CSV tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from anatomy import ROOT

INK, MUTE, GRID = "#182E42", "#43596C", "#DEE6ED"
TEAL, BLUE, OCHRE = "#067766", "#3657AE", "#AB482C"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "font.family": "DejaVu Sans"})


def figure(title, sub):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.1))
    fig.subplots_adjust(left=.195, bottom=.22, right=.972, top=.685, wspace=.16)
    fig.text(.033, .91, title, size=18, weight="bold")
    fig.text(.034, .85, sub, color=MUTE, size=11)
    for ax in axes:
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.85)
    return fig, axes


def real():
    d = pd.read_csv(ROOT / "anatomy.csv").set_index(["mm","measure","comparison","metric"])
    fig, axes = figure("Where does the contrastive model lead?",
                       "ADNI    /    272 held-out people    /    Contrastive minus autoencoder in R²    /    Higher favours contrastive")
    specs = [("plain", 1, "1 mm   No local task", MUTE), ("local", 1, "1 mm   Across scans", BLUE),
             ("plain", 2, "2 mm   No local task", MUTE), ("local", 2, "2 mm   Across scans", BLUE),
             ("withinLead", 2, "2 mm   Within scan", TEAL)]
    ys = [4.6, 3.6, 2, 1, 0]
    for i, (ax, (what, text)) in enumerate(zip(axes, [("whole","Whole measures"),("all","After removing five shared patterns")])):
        ax.set_title(text, loc="left", pad=15, size=12.2, weight="bold")
        ax.axvline(0, color=MUTE, lw=1.1)
        ax.axvline(.015, color=OCHRE, lw=1.15, ls=(0,(3,3)))
        ax.axhspan(2.75, 2.85, color=GRID, lw=0)
        ax.set(yticks=ys, yticklabels=[s[2] if not i else "" for s in specs], ylim=(-.58,5.18),
               xlim=(-.009,.052), xticks=[0,.015,.03,.045])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"+{x:.3f}" if x else "0"))
        for y,(tag,mm,name,c) in zip(ys,specs):
            row = d.loc[(mm, what, tag, "both")]
            ax.plot([row.lo,row.hi], [y,y], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(row["mean"], y, "o", markersize=8.2, color=c, mec="white", mew=1.1)
            ax.text(.033, y, f"{row['mean']:+.4f}", va="center", color=c, fontsize=10.5, weight="bold")
    fig.text(.034, .098, "Dots show three-run means with both scans. Lines show paired 95% intervals. The dashed line marks +.015.", size=10.5)
    fig.text(.034, .048, "Rows name the contrastive local task. The local autoencoder always matches within one scan. Image movements differ.", size=10.5, color=MUTE)
    fig.savefig(ROOT / "adni.png", dpi=165)
    plt.close(fig)


def simulated():
    data = pd.read_csv(ROOT / "scores.csv").query("view=='both' and seed!=0")
    fig, axes = figure("Does a stronger whole-brain task recover more anatomy?",
                       "Simulated brains    /    1,000 test people    /    Mean R² across eight independent inputs, both scans")
    models = [("C", "Contrastive", BLUE, "o"), ("A", "Autoencoder", TEAL, "s")]
    handles = [Line2D([0],[0],color=c, marker=m, lw=2, label=label) for _,label,c,m in models]
    handles.append(Line2D([0],[0],color=MUTE,ls="--",label="Local matching alone"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.49,.826),frameon=False,ncol=3)
    fig.subplots_adjust(left=.093, right=.953, top=.626, bottom=.225, wspace=.24)
    lo, hi = data["mean"].min(), data["mean"].max()
    for ax, loc in zip(axes, ("within","cross")):
        ax.grid(False)
        ax.grid(axis="y", color=GRID, linewidth=.9)
        ax.set_title("Within one scan" if loc=="within" else "Across scan types", size=13, weight="bold", pad=12)
        ax.set(xticks=range(3), xticklabels=["No local task", "1×", "13×"], xlim=(-.3,2.33), ylim=(lo-.005,hi+.005))
        avg = data.groupby("model")["mean"].mean()
        ax.axhline(avg["L"+loc], color=MUTE, ls="--")
        for i,(g,_,color,marker) in enumerate(models):
            tags = [g, g+loc+"1", g+loc+"13"]
            pos = np.arange(3) + (i-.5)*.09
            ax.plot(pos,avg[tags],color=color,marker=marker,lw=2.3, ms=7)
            for x,k in zip(pos,tags):
                ys = data[data.model==k]["mean"].values
                ax.scatter(x+np.array([-.045,0,.045]),ys,s=22,marker=marker,color=color,alpha=.7,edgecolor="white",linewidth=.5,zorder=4)
    fig.text(.034,.097, "The multiplier is the local gradient norm divided by the whole-brain gradient norm at the code. Small points show seeds.", size=10.5)
    fig.text(.034,.047, "All networks use the same reduced input. One faint feature is already unreadable in that input.", color=MUTE, size=10.5)
    fig.savefig(ROOT / "simulation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    real()
    if (ROOT / "scores.csv").exists() and len(pd.read_csv(ROOT / "scores.csv").query("view=='both'")) == 39:
        simulated()
