"""One point per checkpoint. Only the x coordinate enters the volume verdict."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from roster import S


def main(extended=False):
    with (S/"by_model.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = json.loads((S/"results.json").read_text())
    titles = [("plain","Plain cosine"), ("plain_euc","Plain Euclidean"), ("tau1","Higher temperature"),
              ("proj_pc","Projection head, PC"), ("proj_a100","Projection head, A100"), ("recipe","Original training"),
              ("aninfonce","Learned metric"), ("euc","Euclidean loss"), ("e100","Faster batch refresh"),
              ("harm","Redundancy penalty")]
    if extended:
        titles += [("suff", "Sufficiency penalty"), ("lean", "Penalty, lean training")]
        with (S/"extra_by_model.csv").open() as f:
            rows.extend(csv.DictReader(f))
    ink, muted, good, bad = "#16374A", "#465F70", "#067A71", "#BD522A"
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Lato","DejaVu Sans"], "font.size":12,
                         "text.color":ink, "axes.labelcolor":ink, "xtick.color":muted, "ytick.color":ink,
                         "pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(11.5,8.2 if extended else 7.1))
    fig.subplots_adjust(left=.225, right=.79, top=.76, bottom=.206)
    fig.text(.041,.927,"Can one model warn us when it loses information?",fontsize=19,weight="bold")
    fig.text(.041,.874,"Each mark represents one model. The warning uses only the model and its scans. Color shows the later recovery test.",fontsize=11.5,color=muted)
    keys = [Line2D([],[],marker=m,ms=8,color=c,ls="none",label=label)
            for m,c,label in [("X", bad,"Incomplete"), ("o",good,"Complete")]]
    fig.legend(handles=keys, ncol=2, frameon=False, handletextpad=.35, columnspacing=1.3,
               loc="upper left",bbox_to_anchor=(.028,.848))
    ax.set_yticks(np.arange(len(titles)), [label for _,label in titles])
    ax.set_ylim(len(titles)-.5,-.5)
    xlim = max(.35, np.ceil(10*max(float(r["fraction"]) for r in rows)+.2)/10)
    ax.set_xlim(0,xlim)
    ax.set_xticks(np.arange(0,xlim+.001,.05 if xlim <= .5 else .1))
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.axvspan(0,.10,color="#FEEDDC", zorder=0)
    ax.axvline(.1, color=bad, lw=1.3, dashes=(3,3))
    ax.text(.05,-.80,"Warning",ha="center",color=bad,weight="bold")
    ax.text(1.12,1.034,"Flagged",transform=ax.transAxes,ha="center",weight="bold")
    for i,(key,_) in enumerate(titles):
        ax.axhline(i+.5,lw=.6,color="#C8D5D8")
        points = sorted([r for r in rows if r["group"]==key],key=lambda r:float(r["fraction"]))
        locations=[]
        for r in points:
            val = float(r["fraction"])
            used = [off for x,off in locations if abs(val-x) < .021*xlim]
            offset = next(o for o in [0,-.25,.25,-.375,.375,-.125,.125,-.43,.43,.18,-.18]+list(np.linspace(-.425,.425,30))
                          if o not in used)
            locations.append((val,offset))
            ok = bool(int(r["complete"]))
            ax.scatter(val,i+offset,marker="o" if ok else "X",s=64 if ok else 80,
                       color=good if ok else bad,edgecolor="white",linewidth=.7,zorder=4,clip_on=False)
        ax.text(1.12,i,f"{sum(int(r['warning']) for r in points)} of {len(points)}",transform=ax.get_yaxis_transform(),
                ha="center",va="center",weight="bold")
    ax.tick_params(length=0, pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Volume as a fraction of the model’s maximum at the same total sensitivity",labelpad=9,fontsize=11.5)
    if extended:
        a = json.loads((S/"extra_results.json").read_text())["all_100"]["warning"]
    else:
        a = data["pooled"]["all"]["warning"]
    fig.text(.041,.051,f"Below 10%, the warning caught {a['caught']} of {a['caught']+a['missed']} incomplete models and falsely flagged {a['false_alarm']} of {a['false_alarm']+a['cleared']} complete models.",weight="bold",fontsize=12.2)
    stem = "all_warnings" if extended else "warnings"
    fig.savefig(S/f"{stem}.png",dpi=145)
    fig.savefig(S/f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
    if (S/"extra_results.json").is_file():
        main(True)
