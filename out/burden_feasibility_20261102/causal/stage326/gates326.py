"""Stage 326's gate on the scans (rules in causal/stage326/NOTES.md). From the repository root:

    python causal/stage326/gates326.py s326a40        reads gates/s326a40/size.json (size326.py on the bank) too
    python causal/stage326/gates326.py s326a10 FOLDER  stage 295's scans at that strength lie in FOLDER (removed here since 22 Dec)

  same people     the latents, the lesion's records and the stored graph equal the main bank's; nobody was redrawn
  same scans      outside the spot's cube every voxel equals stage 295's scans with the same sulcal width, in every person
                  and view; inside it every person's scan changed, and the change is centred on one of the three places
  both are shown  the label reader (lower view) finds the spot at .60 or more in g01 and in g09, and sulcal width at .40 or
                  more in at least 12 of the 16 regions
Writes gates/s326a40/gates.json and gates.txt."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
MAIN = D / "bank_causal_nofield_fixedpos"
SIZES = {"train": 2000, "val": 400, "test": 1000}
VIEWS = ("t1_04", "flair")
CUBE = ((27, 43), (30, 46), (30, 46))  # spot302.CUBE: every voxel the spot can reach, both ends included
SPOT_READ, SULCAL_READ, SULCAL_REGIONS, NEAR = 0.60, 0.40, 12, 1.0


def places():
    """spot302.py's three planned centres, from its source (no torch needed here)."""
    text = (HERE.parent / "stage302" / "spot302.py").read_text()
    line = next(x for x in text.splitlines() if x.startswith("PLACES = "))
    assert f"CUBE = {CUBE!r}" in text
    return np.array(eval(line.split("=", 1)[1].split("#")[0], {}), dtype=float)


def compare(bank, reference, planned, step=100):
    """The scans of a bank against the reference's, person by person."""
    box = tuple(slice(a, b + 1) for a, b in CUBE)
    grid = np.stack(np.meshgrid(*(np.arange(a, b + 1.0) for a, b in CUBE), indexing="ij"), -1).reshape(-1, 3)
    out = {"voxels_changed_outside_the_cube": 0, "person_views_unchanged": 0, "largest_centre_offset": 0.0, "largest_change": 0.0}
    nearest = np.zeros(len(planned), dtype=int)
    for split, n in SIZES.items():
        new, old = ([np.load(b / f"{split}_{v}.npy", mmap_mode="r") for v in VIEWS] for b in (bank, reference))
        if any(len(x) != n for x in new + old):
            raise SystemExit(f"{split}: not {n} people")
        for lo in range(0, n, step):
            total = 0
            for a, b in zip(new, old):
                a, b = (np.array(x[lo : lo + step]) for x in (a, b))
                inside = np.abs(a[(slice(None), *box)].astype(np.float32) - b[(slice(None), *box)].astype(np.float32))
                a[(slice(None), *box)] = 0
                b[(slice(None), *box)] = 0
                out["voxels_changed_outside_the_cube"] += int((a != b).sum())
                flat = inside.reshape(len(inside), -1)
                out["person_views_unchanged"] += int((flat.max(1) == 0).sum())
                out["largest_change"] = max(out["largest_change"], float(flat.max()))
                total = total + flat
            centre = (total @ grid) / np.maximum(total.sum(1), 1e-12)[:, None]
            offset = np.linalg.norm(centre[:, None] - planned[None], axis=2)
            nearest += np.bincount(offset.argmin(1), minlength=len(planned))
            out["largest_centre_offset"] = max(out["largest_centre_offset"], float(offset.min(1).max()))
    out["people_per_place"] = nearest.tolist()
    return out


def shown(size):
    names, regions = size["names"], size["regions"]
    low = lambda r, f: regions[r]["lower_view"][names.index(f)]
    sulcal = {r: low(r, "sulcal") for r in regions if r != "whole"}
    return {"spot": {r: low(r, "spot") for r in ("g01", "g09")}, "sulcal": sulcal,
            "sulcal_regions": sum(v >= SULCAL_READ for v in sulcal.values()),
            "whole": dict(zip(names, regions["whole"]["lower_view"]))}


def main(tag, elsewhere=None):
    bank, out = D / f"bank_causal_nofield_fixedpos_{tag}", HERE / "gates" / tag
    meta = json.loads((bank / "bank326.json").read_text())
    dose = meta["amps"]["sulcal"]
    reference = Path(elsewhere) if elsewhere else D / f"bank_causal_nofield_fixedpos_s295a{round(100 * dose)}"
    if tag != f"s326a{round(100 * dose)}":
        raise SystemExit(f"{tag} was built with sulcal width at {dose}")
    records = [f"{s}_{k}" for s in SIZES for k in ("zc", "vox", "cells") if not np.array_equal(np.load(bank / f"{s}_{k}.npy"), np.load(MAIN / f"{s}_{k}.npy"))]
    if not np.array_equal(np.load(bank / "causal_adj.npy"), np.load(MAIN / "causal_adj.npy")):
        records.append("causal_adj")
    redrawn = sum(count for count, _ in meta["redrawn_against_main_bank"].values())
    scans = compare(bank, reference, places())
    size = shown(json.loads((out / "size.json").read_text())[bank.name])
    row = {"tag": tag, "dose": dose, "records_differ": records, "redrawn": redrawn, "scans": scans, "label_reader": size,
           "same people": bool(meta["limit"] is None and not records and redrawn == 0),
           "same scans": bool(scans["voxels_changed_outside_the_cube"] == 0 and scans["person_views_unchanged"] == 0 and scans["largest_centre_offset"] <= NEAR),
           "both are shown": bool(min(size["spot"].values()) >= SPOT_READ and size["sulcal_regions"] >= SULCAL_REGIONS)}
    row["passes"] = all(row[k] for k in ("same people", "same scans", "both are shown"))
    word = lambda k: "passes" if row[k] else "FAILS"
    lines = [f"Stage 326's scans, {bank.name} (sulcal width at {dose:g}, the spot at {meta['spot']['gain']:g}): {word('passes')}",
             f"  same people: {word('same people')}: records that differ from the main bank's: {records or 'none'}; redrawn {redrawn}",
             f"  same scans: {word('same scans')}: against {reference.name}, voxels changed outside the spot's cube {scans['voxels_changed_outside_the_cube']}; "
             f"person-views without a spot {scans['person_views_unchanged']}; the change is centred within {scans['largest_centre_offset']:.2f} voxels of a planned "
             f"place (bar {NEAR:g}; people per place {scans['people_per_place']}); largest change {scans['largest_change']:.2f}",
             f"  both are shown: {word('both are shown')}: spot g01 {size['spot']['g01']:.2f}, g09 {size['spot']['g09']:.2f} (bar {SPOT_READ:g}); sulcal width at "
             f"{SULCAL_READ:g} or more in {size['sulcal_regions']} of 16 regions (bar {SULCAL_REGIONS}): " + " ".join(f"{r} {v:.2f}" for r, v in size["sulcal"].items()),
             "  the whole scan, label reader, lower view: " + " ".join(f"{k} {v:.2f}" for k, v in size["whole"].items())]
    (out / "gates.json").write_text(json.dumps(row, indent=1) + "\n")
    (out / "gates.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if row["passes"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
