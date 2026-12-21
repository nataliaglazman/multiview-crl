"""Stage 283, sizing and gates on the PC, no training (rules in causal/stage283/NOTES.md).

    python causal/stage283/size283.py place OUT.json [--radius 0.09] [--workers 6]
        every subject of the three splits: is there room for the spot, where does it go, are the latents the main bank's
    python causal/stage283/size283.py effect OUT.json --gain G [--radius 0.09] [--subjects 120] [--workers 6] [--parts ...]
        stage 278's image effect E (effect.py, unchanged) of each own part with the spot drawn, the spot's among them.
        A subject whose moved anatomy has no room for the spot is dropped for that part, as effect.py drops one whose
        move makes the generator redraw it (its "kept" column counts the rest)

The spot (spot.py) is put on the renderer through bank.set_position, which both bank.chunk and effect.py call, so
the measured renderer is the one that builds the bank.
"""

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(D / "causal" / "stage278"), str(D), str(HERE.parents[3])]
import effect as E  # noqa: E402  (stage 278)
import spot as S  # noqa: E402

MAIN = D / "bank_causal_nofield_fixedpos"
SIZES = {"train": 2000, "val": 400, "test": 1000}


def with_spot(spot):
    """Stage 278's effect.py with the spot as an eighth part: a root, so its own SD is 1 and it moves by half of it."""
    S.configure(spot)
    E.FACTORS[S.NAME], E.OWN_SD[S.NAME] = S.DIM, 1.0


def place_chunk(job):
    import torch

    split, start, stop, spot = job
    torch.set_num_threads(1)
    with_spot(spot)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds, _ = E.dataset(split, SIZES[split], {}, None)
        main = np.load(MAIN / f"{split}_zc.npy", mmap_mode="r")
        state = ds._inner.renderer._spot283
        for i in range(start, stop):
            try:
                item = ds[i]
            except S.SpotPlacementError as error:
                rows.append({"split": split, "subject": i, "room": False, "why": str(error)})
                continue
            z = np.asarray(item["gt_latents"]["z_content"], dtype=np.float32)[:9]
            white = state["tissue"].numpy() == 2
            lesion, voxel = S.place(white, 2.0 / (ds._inner.renderer.res - 1), ds._inner.renderer.lesion_radius,
                                    spot["radius"])
            rows.append({"split": split, "subject": i, "room": True, "same_latents": bool(np.array_equal(z, main[i])),
                         "voxel": [int(v) for v in voxel], "lesion": [int(v) for v in lesion],
                         "load": float(state["load"].sum())})
    return rows


def place(radius, workers):
    spot = {"gain": 1.0, "radius": radius}
    jobs = []
    for split, n in SIZES.items():
        step = max(1, n // (workers * 2))
        jobs += [(split, s, min(s + step, n), spot) for s in range(0, n, step)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(place_chunk, jobs):
            rows += part
            print(f"done {len(rows)}", flush=True)
    ok = [r for r in rows if r["room"]]
    voxels = np.array([r["voxel"] for r in ok], dtype=float)
    lesions = np.array([r["lesion"] for r in ok], dtype=float)
    gaps = np.linalg.norm(voxels - lesions, axis=1)
    values, counts = np.unique(voxels, axis=0, return_counts=True)
    report = {
        "radius": radius, "centre": list(S.CENTRE), "subjects": len(rows),
        "no_room": {split: sum(not r["room"] for r in rows if r["split"] == split) for split in SIZES},
        "latents_differ_from_main_bank": {split: sum(not r["same_latents"] for r in ok if r["split"] == split)
                                          for split in SIZES},
        "spot_voxel": {"most_common": [int(v) for v in values[counts.argmax()]],
                       "share_at_most_common": float(counts.max() / len(ok)),
                       "total_sd_voxels": float(np.sqrt(voxels.var(0).sum())),
                       "lesion_total_sd_voxels": float(np.sqrt(lesions.var(0).sum()))},
        "centre_to_centre_voxels": {"min": float(gaps.min()), "median": float(np.median(gaps))},
        "first_without_room": [r for r in rows if not r["room"]][:5],
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("place", "effect"))
    p.add_argument("out", type=Path)
    p.add_argument("--gain", type=float)
    p.add_argument("--radius", type=float, default=0.09)
    p.add_argument("--subjects", type=int, default=120)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--parts", nargs="+", default=None)
    a = p.parse_args()
    if a.what == "place":
        report = place(a.radius, a.workers)
        a.out.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1))
        return
    if a.gain is None:
        p.error("effect needs --gain")
    spot = {"gain": a.gain, "radius": a.radius, "no_room": "redraw"}
    with_spot(spot)  # before the pool starts: the workers are forked copies of this process
    parts = a.parts or list(E.FACTORS)
    report = E.measure(a.subjects, a.workers, {name: 1.0 for name in E.FACTORS if name != S.NAME}, None, parts)
    report["settings"]["spot"] = spot
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    text = f"spot: gain {a.gain:g}, full radius {a.radius:g}\n" + E.show(report)
    a.out.with_suffix(".txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
