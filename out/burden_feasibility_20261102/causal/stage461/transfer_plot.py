"""Paired change in the contrastive model alone, holding the resolution fixed."""
import pandas as pd

from plots import BLUE, INK, MUTE, ROOT, TEAL, FuncFormatter, figure, plt


def main():
    d = pd.read_csv(ROOT / "anatomy.csv").query("measure=='whole' and comparison=='withinOverCross'")
    e = pd.read_csv(ROOT / "external.csv").query("comparison=='withinOverCross'")
    data = [d.set_index("metric"), e.set_index("outcome")]
    titles = ["ADNI   /   253 measures", "AMIGO   /   146 volumes"]
    fig, axes = figure("A second look at the same scan improves the 2 mm model",
                       "Change in R² when local matches move within each scan type. The whole-brain match stays across T1 and FLAIR.")
    fig.subplots_adjust(left=.14, right=.965, top=.69, bottom=.245, wspace=.16)
    for i, (ax, title, tab, color) in enumerate(zip(axes, titles, data, [BLUE, TEAL])):
        ax.set_title(title, loc="left", pad=15, size=13, color=INK, weight="bold")
        ax.axvline(0, color=MUTE, lw=1.2)
        ax.set(yticks=[2,1,0], yticklabels=["T1 alone","FLAIR alone","Both scans"] if i==0 else [""]*3,
               xlim=(-.014,.053), ylim=(-.55,2.55), xticks=[-.01,0,.01,.02,.03,.04])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:+.2f}" if x else "0"))
        ax.tick_params(axis="x", length=0, labelsize=10)
        for y,k in enumerate(("both","FLAIR","T1")):
            row = tab.loc[k]
            ax.plot([row.lo,row.hi],[y,y],lw=3,color=color,solid_capstyle="round")
            ax.plot(row["mean"],y,"o",color=color,mec="white",mew=1.2,ms=10)
            ax.text(.051,y,f"{row['mean']:+.4f}",va="center",ha="right",weight="bold",
                    color=color,fontsize=11,bbox=dict(facecolor="white",pad=1,edgecolor="none"))
    fig.text(.035,.124,"Positive values favour matching an independently moved copy of the same scan. Lines show paired 95% intervals.",fontsize=10.8)
    fig.text(.035,.067,"Three runs per model. ADNI used 272 held-out people. AMIGO used 1,354 people in four other studies with a refitted reader.",color=MUTE,fontsize=10.3)
    fig.savefig(ROOT / "transfer.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
