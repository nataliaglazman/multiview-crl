"""ADNI's average 1 mm and 2 mm images in stage 243's anchor boxes, and where people differ at each scale (stage 245's
avg245.npz and score.json: aggregates over the bank's training subjects; no single person's scan).

Rows: each anchor box, T1 then FLAIR. Columns: the whole coronal slice (mean 1 mm image, box in orange); the box's mean
image at 1 mm; at 2 mm (its 2 mm part); the person-to-person SD of the 2 mm part; the person-to-person SD of the 1 mm-only
part (the image minus its 2 mm part), on the same scale as the 2 mm part's SD. The numbers over the last panel are the
box's shares from score.json.

    python adni_average.py [RUN_DIR]   (default: causal/stage245/run)
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "causal" / "stage245" / "run"
WHAT = {"GEO256_214": "medial temporal box", "GEO256_028": "deep grey box", "GEO256_121": "deep grey box"}
PAD = 10
ORANGE = "#e8890c"


def outline(m):
    e = np.zeros(m.shape, bool)
    e[:-1] |= m[:-1] != m[1:]
    e[1:] |= m[1:] != m[:-1]
    e[:, :-1] |= m[:, :-1] != m[:, 1:]
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    return e & m


def overlay(ax, m, colour):
    from matplotlib.colors import to_rgb

    rgba = np.zeros(m.shape + (4,))
    rgba[outline(m)] = (*to_rgb(colour), 1.0)
    ax.imshow(rgba, interpolation="nearest")


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(RUN / "avg245.npz")
    rep = json.loads((RUN / "score.json").read_text())
    boxes = [k.split("|")[1] for k in z.files if k.startswith("mask|")]
    boxes = [b for b in WHAT if b in boxes] + [b for b in boxes if b not in WHAT]
    views = [v for v in ("T1", "FLAIR") if f"{v}|{boxes[0]}|mean_1mm" in z.files]
    rows = [(b, v) for b in boxes for v in views]
    fig, axes = plt.subplots(len(rows), 5, figsize=(16.5, 3.3 * len(rows)), facecolor="white")
    axes = np.atleast_2d(axes)
    table = []
    for r, (b, v) in enumerate(rows):
        m, dom = z[f"mask|{b}"], z[f"domain|{b}"]
        get = lambda k: z[f"{v}|{b}|{k}"]  # noqa: E731
        vals = np.concatenate([z[f"{v}|{c}|mean_1mm"][z[f"domain|{c}"]] for c in boxes])
        vmax = float(np.percentile(vals, 99.5))
        ys, xs = np.where(m)
        y0, y1 = max(ys.min() - PAD, 0), ys.max() + PAD + 1
        x0, x1 = max(xs.min() - PAD, 0), xs.max() + PAD + 1
        crop = lambda a: a[y0:y1, x0:x1]  # noqa: E731
        sd_top = float(np.percentile(np.concatenate([crop(get("sd_2mm"))[crop(dom)], crop(get("sd_fine"))[crop(dom)]]),
                                     99.5))
        sh = rep["shares"][v][b]
        y_mm = rep["slices"][b]["y_mm"]
        panels = [(get("mean_1mm"), "gray", vmax, "mean image, 1 mm, whole slice", m),
                  (crop(get("mean_1mm")), "gray", vmax, "mean image, 1 mm", crop(m)),
                  (crop(get("mean_2mm")), "gray", vmax, "mean image, 2 mm", crop(m)),
                  (crop(get("sd_2mm")), "Blues", sd_top, "how much people differ:\n2 mm part (SD)", crop(m)),
                  (crop(get("sd_fine")), "Blues", sd_top,
                   f"how much people differ: 1 mm-only part (SD)\n{sh['f']:.0%} of the box's differences; the top 64 "
                   f"keep {sh['kept_fine']:.0%}", crop(m))]
        for c, (img, cmap, top, title, mk) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap, vmin=0, vmax=top, interpolation="nearest")
            overlay(ax, mk, ORANGE if cmap == "gray" else "#222222")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f"{v}\n{b}\n{WHAT.get(b, '')}\ncoronal y = {y_mm:.0f} mm", fontsize=10)
        table.append({"box": b, "scan": v, "y_mm": round(y_mm, 1), "fine_share_f": round(sh["f"], 4),
                      "top64_keep_2mm_part": round(sh["kept_coarse"], 4),
                      "top64_keep_1mm_only_part": round(sh["kept_fine"], 4),
                      "own_top64_1mm_only": round(sh["own_fine"], 4),
                      "white_noise_own_top64": round(sh["noise_own_fine"], 4)})
    fig.suptitle(f"ADNI, average over {rep['training_subjects']:,} training subjects (stage 245; no single person's "
                 "scan). Orange/black outline: the box. Left is on the left.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.988))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"adni_average.{ext}", dpi=120, bbox_inches="tight")
    with open(HERE / "adni_average.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for row in table:
        print(row)


if __name__ == "__main__":
    main()
