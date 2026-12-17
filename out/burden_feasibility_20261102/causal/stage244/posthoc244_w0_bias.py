"""Stage 244, post-hoc (after the reading; synthetic only): how far W_0 sits from the true number of latents in each
simulated world type. Each world's held-out TwoNN of m (sim/worlds_*.json) is read through ADNI's own inverse: the
no-noise held-out calibration in run/read.json (stage 242's held-out protocol, noise 0, median over conditions).
The worlds' shared signal is stage 108's generator, as in the calibration, so in a world without disagreement W_0 would
read near its D.

    python posthoc244_w0_bias.py > run/posthoc_w0_bias.txt
"""

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage242"), str(HERE.parent / "stage150")]
import noise244 as N  # noqa: E402
import read242 as R242  # noqa: E402

READABLE = ("64", "128", "512", "1024")


def main():
    held0 = json.loads((HERE / "run" / "read.json").read_text())["calibrations"]["held0"]
    rows = {}
    for w in N.load(HERE / "sim"):
        per_width = {}
        for u in READABLE:
            seeds = w["widths"][u]["seeds"]
            reads = [R242.invert(held0[u], s["t_m"]) for s in seeds]
            reads = [r for r in reads if r is not None]
            per_width[u] = statistics.median(reads) if len(reads) == len(seeds) else None
        rows.setdefault((w["type"], w["d"]), []).append(per_width)
    print("Stage 244 post-hoc: W_0 (held-out reading on the no-noise held-out curves, ADNI's inverse) in the simulated "
          "worlds, against their true D. Per world: per-width median over seeds; shown: median over worlds per width, "
          "then the median over 128 / 512 / 1,024 units; 'out' counts worlds out of range.")
    print("type   D | " + " | ".join(f"{u:>5s}" for u in READABLE) + " | 128-1024 | minus D | out")
    for (kind, d), ws in sorted(rows.items(), key=lambda kv: (N.TYPES.index(kv[0][0]), kv[0][1])):
        meds, out = [], 0
        for u in READABLE:
            vals = [w[u] for w in ws if w[u] is not None]
            out += sum(w[u] is None for w in ws)
            meds.append(statistics.median(vals) if vals else None)
        wide = [m for u, m in zip(READABLE, meds) if u != "64" and m is not None]
        pooled = statistics.median(wide) if len(wide) == 3 else None
        cells = " | ".join("    -" if m is None else f"{m:5.2f}" for m in meds)
        tail = "        -" if pooled is None else f"{pooled:8.2f} | {pooled - d:+7.2f}"
        print(f"{kind:4s} {d:3d} | {cells} | {tail} | {out}")
    adni = json.loads((HERE / "run" / "read.json").read_text())["noise_free"]
    meds = [statistics.median(v for v in adni[u]["w0"].values() if v is not None) for u in ("128", "512", "1024")]
    print(f"ADNI W_0 (median over seeds) at 128 / 512 / 1,024 units: " + " / ".join(f"{m:.2f}" for m in meds)
          + f"; median {statistics.median(meds):.2f}")


if __name__ == "__main__":
    main()
