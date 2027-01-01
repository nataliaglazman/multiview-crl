"""Stage 497: graph score with the lesion measure from T1, from FLAIR, and with both.   python draw497.py OUT.png"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage495"))
import draw495 as D  # noqa: E402

plt = D.plt
WHO = (("n", "new network", D.BLUE, D.BLUE), ("c", "usual contrastive network", D.GREY, D.GREY), ("e", "autoencoder", D.WHITE, D.GREY))


def main(out):
    first, both = (json.loads((HERE / f"back/{f}.json").read_text()) for f in ("answer", "together"))
    rows = [("seven FreeSurfer measures,\nlesions from T1", lambda v: first["versions"][v]["T1 lesions"]["side"]["F1"][0], first["checks"]["T1 lesions"]["measured values"]),
            ("lesions from FLAIR instead", lambda v: first["versions"][v]["FLAIR lesions"]["side"]["F1"][0], first["checks"]["FLAIR lesions"]["measured values"]),
            ("all together: seven FreeSurfer\nmeasures and lesions from FLAIR", lambda v: both["versions"][f"{v}, side"]["F1"][0], both["measured values"]["score"])]
    fig = plt.figure(figsize=(9.6, 4.6))
    ax = fig.add_axes([.31, .14, .66, .56])
    for i, (name, get, _) in enumerate(rows):
        x = {v: get(v) for v, *_ in WHO}
        ax.plot([min(x.values()), max(x.values())], [i, i], color=D.HAIR, lw=3, zorder=1)
        for v, text, fill, edge in WHO:
            ax.scatter(x[v], i, s=120, color=fill, edgecolors=edge, linewidths=1.8, zorder=3)
            ax.annotate(f"{x[v]:.2f}", (x[v], i), xytext=(0, -11), textcoords="offset points", ha="center", va="top", color=D.INK, fontsize=11)
            if i == 0:
                ax.annotate(text, (x[v], i), xytext=(0, 11), textcoords="offset points", ha="center", va="bottom", color=D.INK, fontsize=11.5)
    lo, hi = min(get(v) for _, get, _ in rows for v, *_ in WHO), max(get(v) for _, get, _ in rows for v, *_ in WHO)
    ax.set(xlim=(lo - .035, hi + .035), ylim=(2.55, -.55), yticks=range(3), yticklabels=[r[0] for r in rows], xlabel="graph score (F1)")
    ax.tick_params(axis="y", labelsize=11.5, labelcolor=D.INK, length=0, pad=10)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", color=D.HAIR, lw=1)
    ax.set_axisbelow(True)
    [s.set_visible(False) for s in ax.spines.values()]
    fig.text(.02, .97, sys.argv[2] if len(sys.argv) > 2 else "Graph score with brain measures from FreeSurfer and from FLAIR", fontsize=15, fontweight="bold", va="top")
    fig.text(.02, .885, sys.argv[3] if len(sys.argv) > 3 else f"{first['people']['scored']} people nobody trained on, scans at 2 mm. Measured brain values score {min(r[2] for r in rows):.2f} to {max(r[2] for r in rows):.2f}.", fontsize=11, color=D.GREY, va="top", linespacing=1.35)
    fig.savefig(out, dpi=170)
    print("picture:", out)


if __name__ == "__main__":
    main(sys.argv[1])
