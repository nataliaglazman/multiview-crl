"""How much of the medial temporal lobe (MTL) and deep grey matter (DGM) the T1 scan and the FLAIR scan each show,
with the ventricles (VENT) as a reference: for each scan, the best of stage 212's 256 label-free boxes (64 principal
components per box, no training) predicting each group's own part.
  left    T1 against FLAIR per group (R2);
  middle  T1 minus FLAIR with its paired 95% interval, anchored at zero;
  right   FLAIR's read as a share of T1's.
Numbers: stage 235's corrected readout (honest targets) of stage 227's comparison R227b (1,014 people, each FLAIR
aligned to its own T1). The footnote's whole-measure shares are stage 227's raw reads. Nothing is recomputed; the
comparison's reads are checked against stage 235's per-family reads and box picks.

    python t1_vs_flair.py [OUT_DIR]       (writes t1_vs_flair.png, .pdf and the .csv twin)
"""

import csv
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, RULE, FAINT = "#222222", "#6b6b6b", "#d4d4d4", "#eeeeee"
T1C, FLC = "#2a78d6", "#eb6834"  # the reference palette's slots 1 and 2 (validated together, light surface)
GROUPS = ("MTL", "DGM", "VENT")
NAMES = {"MTL": "medial temporal lobe", "DGM": "deep grey matter", "VENT": "ventricles"}
ROWS = {"MTL": 0.0, "DGM": 1.0, "VENT": 2.45}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def fmt(v, sign=False, places=2):
    s = f"{v:+.{places}f}" if sign else f"{v:.{places}f}"
    return s.replace("0.", ".", 1).replace("-", "−")


def load():
    s = json.loads((D / "causal/stage235/run/score.json").read_text())
    s227 = json.loads((D / "causal/stage227/run/score.json").read_text())
    comp = s["comparisons"]["corrected"]["R227b"]
    reads = s["reads"]["corrected"]["pass_b"]
    picks = s["picks"]["corrected"]["pass_b"]
    rows = []
    for g in GROUPS:
        c = comp[g]
        assert (c["x"], c["y"]) == ("T1", "FLAIR"), c
        assert abs(c["read"] - reads["T1"][g]) < 1e-12 and abs(c["against_read"] - reads["FLAIR"][g]) < 1e-12, g
        assert abs(c["gain"] - (c["read"] - c["against_read"])) < 1e-12, g
        box = {f: sorted(set(p.split("|")[1] for p in picks[f][g])) if g in picks[f] else [] for f in ("T1", "FLAIR")}
        raw = {f: s227["families"][f]["raw"][g]["read"] for f in ("T1", "FLAIR")}
        rows.append({"group": g, "t1": c["read"], "flair": c["against_read"], "difference": c["gain"],
                     "low": c["interval"][0], "high": c["interval"][1], "flair_share": c["against_read"] / c["read"],
                     "t1_boxes": " ".join(box["T1"]), "flair_boxes": " ".join(box["FLAIR"]),
                     "t1_whole": raw["T1"], "flair_whole": raw["FLAIR"], "flair_share_whole": raw["FLAIR"] / raw["T1"]})
    return rows, s["subjects"]["pass_b"]


def main(out):
    rows, n = load()
    for r in rows:
        print(f"{r['group']}: T1 {r['t1']:.4f} ({r['t1_boxes']}), FLAIR {r['flair']:.4f} ({r['flair_boxes']}), "
              f"difference {r['difference']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}], FLAIR/T1 {r['flair_share']:.1%}; "
              f"whole measures {r['t1_whole']:.3f} / {r['flair_whole']:.3f} ({r['flair_share_whole']:.1%})")

    fig = plt.figure(figsize=(6.8, 3.35), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.62], wspace=0.10, left=0.205, right=0.845, top=0.73, bottom=0.35)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1], sharey=a)

    for r in rows:
        y = ROWS[r["group"]]
        apart = r["t1"] - r["flair"] > 0.012
        # coincident reads (the ventricles) are dodged up and down so neither marker hides the other
        yt, yf = (y, y) if apart else (y - 0.12, y + 0.12)
        if apart:
            a.plot([r["flair"], r["t1"]], [y, y], color=RULE, lw=2.4, zorder=1, solid_capstyle="round")
        a.scatter(r["t1"], yt, s=50, marker="o", color=T1C, edgecolor="white", linewidths=0.9, zorder=3)
        a.scatter(r["flair"], yf, s=42, marker="s", color=FLC, edgecolor="white", linewidths=0.9, zorder=4)
        if apart:
            a.text(r["flair"] - 0.006, y, fmt(r["flair"], places=3), ha="right", va="center", fontsize=6.8, color=INK)
            a.text(r["t1"] + 0.006, y, fmt(r["t1"], places=3), ha="left", va="center", fontsize=6.8, color=INK)
        else:
            both = (fmt(r["t1"], places=3) if fmt(r["t1"], places=3) == fmt(r["flair"], places=3) else None)
            label = f"both {both}" if both else f"{fmt(r['t1'], places=3)} and {fmt(r['flair'], places=3)}"
            a.text(min(r["t1"], r["flair"]) - 0.007, y, label, ha="right", va="center", fontsize=6.8, color=INK)
    a.set_xlim(0, 0.215)
    a.set_xticks([0, 0.05, 0.10, 0.15, 0.20], ["0", ".05", ".10", ".15", ".20"])
    a.set_xlabel("R² for the group's own part (best box)", fontsize=7.3)
    a.set_yticks([ROWS[g] for g in GROUPS], [NAMES[g] + (" (reference)" if g == "VENT" else "") for g in GROUPS],
                 fontsize=7.6)
    a.tick_params(axis="y", length=0)
    a.set_ylim(2.95, -0.55)
    a.axhline(1.72, color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=0)
    a.grid(axis="x", color=FAINT, lw=0.6, zorder=0)
    a.set_axisbelow(True)
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    a.scatter([], [], s=50, marker="o", color=T1C, label="T1 scan")
    a.scatter([], [], s=42, marker="s", color=FLC, label="FLAIR scan")
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=7.3, handletextpad=0.25,
             columnspacing=1.4, borderaxespad=0.2)

    b.axvline(0, color=INK, lw=0.7, zorder=1)
    for r in rows:
        y = ROWS[r["group"]]
        b.plot([r["low"], r["high"]], [y, y], color=INK, lw=1.3, zorder=2, solid_capstyle="butt")
        for end in (r["low"], r["high"]):
            b.plot([end, end], [y - 0.12, y + 0.12], color=INK, lw=0.9, zorder=2)
        b.scatter(r["difference"], y, s=20, color=INK, zorder=3, linewidths=0)
        b.text(r["difference"], y - 0.22, fmt(r["difference"], sign=True, places=3), ha="center", va="bottom",
               fontsize=6.6, color=INK, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    b.set_xlim(-0.035, 0.115)
    b.set_xticks([0, 0.05, 0.10], ["0", "+.05", "+.10"])
    b.set_xlabel("T1 minus FLAIR (95% interval)", fontsize=7.3)
    b.tick_params(axis="y", length=0, labelleft=False)
    b.axhline(1.72, color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=0)
    b.grid(axis="x", color=FAINT, lw=0.6, zorder=0)
    b.set_axisbelow(True)
    for side in ("top", "right", "left"):
        b.spines[side].set_visible(False)

    right = mtransforms.blended_transform_factory(b.transAxes, b.transData)
    b.text(1.07, -0.36, "FLAIR shows\nof T1's read", transform=right, ha="left", va="bottom", fontsize=6.8,
           color=MID, linespacing=1.2)
    for r in rows:
        share = r["flair_share"]
        b.text(1.07, ROWS[r["group"]], f"{share:.0%}", transform=right, ha="left", va="center", fontsize=8.2,
               color=INK, fontweight="bold" if share < 0.9 else "normal")

    fig.text(0.02, 0.975, "FLAIR shows half as much medial temporal and deep grey anatomy as T1", fontsize=9.2,
             color=INK, ha="left", va="top", fontweight="bold")
    fig.text(0.02, 0.905, "How well each scan predicts each structure group's own part, from the best of 256 boxes "
             "drawn without labels; the ventricles as a reference", fontsize=7.2, color=MID, ha="left", va="top")

    byg = {r["group"]: r for r in rows}
    note = (f"ADNI, {n:,} people with a T1 and a FLAIR scan at 2 mm, each FLAIR aligned to the same person's T1 "
            "(stage 227). The brain is cut into 256 boxes without labels, and each box of each scan is summarised by "
            "its top 64 principal components (no training). In each of five folds, the box that predicts best on the "
            "training folds is scored on the held-out fold: box 214 (left hippocampus and amygdala) for the medial "
            "temporal lobe in both scans; box 121 (right putamen) for deep grey matter in T1, its left twin 028 in "
            "FLAIR. Own part: the part of a group's FreeSurfer measures that the other six groups (whole-brain volumes, "
            "cortical thickness and others) do not explain (kernel-ridge R², targets built on separate folds; stage "
            "235). Intervals: paired, 1,000 resamples over people. Whole measures, before the other groups are "
            f"removed: FLAIR reads {byg['MTL']['flair_share_whole']:.0%} (medial temporal), "
            f"{byg['DGM']['flair_share_whole']:.0%} (deep grey) and {byg['VENT']['flair_share_whole']:.0%} "
            "(ventricles) of what T1 reads.")
    fig.text(0.02, 0.012, textwrap.fill(note, 152), fontsize=5.9, color=MID, va="bottom", ha="left", linespacing=1.38)

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"t1_vs_flair.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.06)
    with open(out / "t1_vs_flair.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["subjects", "source"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()}, "subjects": n,
                        "source": "stage235 corrected R227b (pass b); whole measures: stage227 raw"})
    print(f"wrote {out / 't1_vs_flair.png'}, .pdf and .csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
