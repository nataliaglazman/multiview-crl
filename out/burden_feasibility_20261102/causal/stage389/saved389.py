"""Recount the whole-brain change from saved group summaries only."""

import json
from pathlib import Path

import numpy as np

CAUSAL = Path(__file__).resolve().parent.parent


def rows():
    path = CAUSAL / "stage371/explore/parcels_both/rows_averaged.txt"
    return dict(json.loads("{" + s + "}").popitem() for s in path.read_text().splitlines() if s.startswith('"'))


def report():
    table = rows()
    region_avg, region, avg, side, ae, *intervals = table["all 253"]
    print("253 measures, mean of per-measure medians across three runs")
    print(f"Whole brain, side {side:.4f}, average {avg:.4f}, AE side {ae:.4f}")
    print(f"Gap {side-ae:.4f} to {avg-ae:.4f}, change {avg-side:+.4f}")
    print("Interval for final gap only", intervals[-2:])
    print(f"Regions, side {region:.4f}, average {region_avg:.4f}, change {region_avg-region:+.4f}")
    print("Runs, whole brain, side, average, AE side, C gain, final gap")
    for a, b, r, p in zip((42, 1, 2), *table["runs, all 253"][2:]):
        print(f"{a:2d} {r:.4f} {b:.4f} {p:.4f} {b-r:+.4f} {b-p:+.4f}")
    d = json.loads((CAUSAL / "stage315/score/score.json").read_text())
    print("192 measures, same steps, three runs, medians per measure")
    print("Width, C side, C avg, AE side, AE avg, side gap, C avg vs better AE, change")
    for width in (512, 256, 128, 64):
        key = 1 if width == 512 else width
        c, a, r, b = [
            d["reads"][k][how]["mean"]["point"] for k in (f"R{key}", f"P{key}t") for how in ("both", "average")
        ]
        np.testing.assert_allclose(a - r, d["leads"][f"lead_{width}_mean_twin"]["point"], atol=1e-10)
        gap = a - max(r, b)
        print(width, *(f"{x:.4f}" for x in (c, a, r, b, c - r, gap, gap - (c - r))))
    print("Regional linear readers, 253 measures with equal family weights")
    recount = json.loads((CAUSAL / "stage386/out/recount.json").read_text())
    if not recount["same words"] or recount["largest difference"] > 0.002:
        raise ValueError("regional recount disagrees")
    for k in ("W0", "chosen"):
        arm = recount[k]
        print(k, f"C {np.mean(arm['contrastive']):.4f}, AE {arm['autoencoder']:.4f}, gap {arm['gap'][0]:.4f}")


if __name__ == "__main__":
    report()
