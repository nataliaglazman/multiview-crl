"""Stage 302: the bank gates B0-B3 and gate S for one rung (rules in causal/stage302/NOTES.md).

    python causal/stage302/gates302.py LETTER      (from the repository root; a or b)

Reads the rung's bank against the main bank, voxel by voxel, for every subject, and gates/LETTER/size.json
(size302.py). Writes gates/LETTER/gates.json and gates.txt. Nothing is trained and no code is read.

  B0  same people: the nine stored latent columns equal the main bank's in every split; no subject redrawn.
  B1  same scans outside the spot: every voxel that differs from the main bank lies inside the cube, in every
      subject, split and view; the lesion's records (vox, cells) are the main bank's.
  B2  one place: every subject's spot centre (stage 283's placement on that subject's white matter, from the
      generator) is one of the three planned voxels, and the scans' change is centred within a voxel of it.
  B3  the link: on the training subjects the spot's value has SD within .03 of 1 and correlates with brain within
      .03 of .60; its own part correlates below .05 with each of the other seven factors.
  S   the scans show it: the supervised reader finds the spot's own part from the cube's voxels at .50 or more in
      the lower view. Beside it, the build's bar for the region arms' control: brain from the cube at .70 or more.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(HERE))
import spot302 as S2  # noqa: E402

S = S2.S
MAIN = D / "bank_causal_nofield_fixedpos"
SPLITS, SIZES = ("train", "val", "test"), (2000, 400, 1000)
VIEWS = ("t1_04", "flair")
SD_WITHIN, LINK_WITHIN, FREE, READ_S, READ_BRAIN, NEAR = 0.03, 0.03, 0.05, 0.50, 0.70, 1.0
SPACING = 2.0 / 63


def placed(white):
    """Stage 283's placement of this stage's spot on one subject's white matter (the generator's own rule)."""
    return tuple(int(v) for v in S.place(white, SPACING, 0.1, S2.RADIUS, S2.CENTRE)[1])


def compare(bank):
    """Per split: records that differ, and per subject the voxels that changed (count, any outside the cube), the
    centre of the change over both views and its distance to the subject's placed voxel, and the summed change."""
    cube = S2.box_mask(S2.CUBE)
    grid = np.indices(cube.shape).reshape(3, -1).T.astype(np.float64)
    out = {}
    for split, n in zip(SPLITS, SIZES):
        records = [key for key in ("zc", "vox", "cells") if not np.array_equal(
            np.load(bank / f"{split}_{key}.npy", mmap_mode="r"), np.load(MAIN / f"{split}_{key}.npy", mmap_mode="r"))]
        white = np.load(HERE / "site" / f"white_{split}.npz")["white"]
        new = [np.load(bank / f"{split}_{key}.npy", mmap_mode="r") for key in VIEWS]
        old = [np.load(MAIN / f"{split}_{key}.npy", mmap_mode="r") for key in VIEWS]
        if len(new[0]) != n or len(white) != n:
            raise SystemExit(f"{split}: {len(new[0])} subjects in the bank, {len(white)} white-matter maps, {n} expected")
        outside, unchanged, counts, offsets, totals, places, largest = 0, 0, [], [], [], [], 0.0
        for i in range(n):
            total = np.zeros(cube.size)
            changed_any = np.zeros(cube.shape, dtype=bool)
            for a, b in zip(new, old):
                x, y = np.asarray(a[i], dtype=np.float32), np.asarray(b[i], dtype=np.float32)
                changed = x != y
                if not changed.any():
                    unchanged += 1
                outside += int((changed & ~cube).sum())
                changed_any |= changed
                total += np.abs(x - y).ravel()
                largest = max(largest, float(np.abs(x - y).max()))
            place = placed(white[i])
            places.append(place)
            counts.append(int(changed_any.sum()))
            totals.append(float(total.sum()))
            centre = (grid * total[:, None]).sum(0) / total.sum() if total.sum() > 0 else np.full(3, np.nan)
            offsets.append(float(np.linalg.norm(centre - np.asarray(place))))
        out[split] = {"subjects": n, "records_differ": records, "voxels_changed_outside_the_cube": outside,
                      "subject_views_unchanged": unchanged, "changed_voxels": counts, "centre_offset": offsets,
                      "total_change": totals, "places": places, "largest_change": largest}
    return out


def gates(letter):
    bank = D / f"bank_causal_nofield_fixedpos_s302{letter}"
    meta = json.loads((bank / "bank302.json").read_text())
    size = json.loads((HERE / "gates" / letter / "size.json").read_text())
    seen = compare(bank)
    redrawn = sum(count for count, _ in meta["redrawn_against_main_bank"].values())
    whole = meta["limit"] is None and meta["sizes"] == list(SIZES)
    records = sorted({key for cell in seen.values() for key in cell["records_differ"]})
    outside = sum(cell["voxels_changed_outside_the_cube"] for cell in seen.values())
    unchanged = sum(cell["subject_views_unchanged"] for cell in seen.values())
    places = [tuple(p) for cell in seen.values() for p in cell["places"]]
    stray = sum(p not in S2.PLACES for p in places)
    offsets = np.array([v for cell in seen.values() for v in cell["centre_offset"]])
    zc = np.load(bank / "train_zc.npy").astype(np.float64)
    value, own = S2.value(zc), zc[:, S2.DIM]
    link = float(np.corrcoef(value, zc[:, S2.PARENT])[0, 1])
    free = {name: float(np.corrcoef(own, zc[:, column])[0, 1]) for column, name in S.FACTORS7.items()}
    rank = lambda v: np.argsort(np.argsort(v)).astype(np.float64)  # noqa: E731
    follows = float(np.corrcoef(rank(value), rank(np.array(seen["train"]["total_change"])))[0, 1])
    names = size["names"]
    cube = size["regions"]["cube"]
    read = {name: cube["lower_view"][names.index(name)] for name in names}
    counts = np.array([v for cell in seen.values() for v in cell["changed_voxels"]])
    row = {
        "letter": letter, "gain": meta["spot"]["gain"], "radius": meta["spot"]["radius"], "link": meta["spot"]["link"],
        "B0": bool(whole and redrawn == 0 and "zc" not in records), "whole_bank": whole, "redrawn": redrawn,
        "B1": bool(outside == 0 and not records and unchanged == 0), "records_differ": records,
        "voxels_changed_outside_the_cube": outside, "subject_views_unchanged": unchanged,
        "B2": bool(stray == 0 and np.isfinite(offsets).all() and float(offsets.max()) <= NEAR),
        "places": {str(p): places.count(p) for p in sorted(set(places))}, "largest_centre_offset": float(np.nanmax(offsets)),
        "B3": bool(abs(value.std() - 1) <= SD_WITHIN and abs(link - S2.LINK) <= LINK_WITHIN
                   and max(abs(v) for v in free.values()) < FREE),
        "value_sd": float(value.std()), "corr_brain_value": link, "own_part_corr": free,
        "S": bool(read["spot"] >= READ_S), "read_cube_lower_view": read,
        "read_cube": {name: [cube["T1"][names.index(name)], cube["FLAIR"][names.index(name)]] for name in names},
        "read_cube_value": [cube["T1_value"], cube["FLAIR_value"]],
        "brain_bar": bool(read["brain"] >= READ_BRAIN),
        "described": {"changed_voxels_median": float(np.median(counts)), "changed_voxels_range": [int(counts.min()), int(counts.max())],
                      "largest_change": max(cell["largest_change"] for cell in seen.values()),
                      "value_rank_corr_with_total_change_train": follows,
                      "other_regions": {k: {"lower_view": dict(zip(names, v["lower_view"])), "value": v["value_lower_view"]}
                                        for k, v in size["regions"].items() if k != "cube"}},
    }
    row["passes"] = bool(row["B0"] and row["B1"] and row["B2"] and row["B3"] and row["S"])
    return row


def show(row):
    yes = lambda flag: "passes" if flag else "FAILS"  # noqa: E731
    d = row["described"]
    lines = [
        f"rung {row['letter'].upper()} (gain {row['gain']:g}, radius {row['radius']:g}, link {row['link']:g}): {yes(row['passes'])}",
        f"  B0 {yes(row['B0'])}: {'the whole bank' if row['whole_bank'] else 'NOT the whole bank'}; redrawn subjects {row['redrawn']}",
        f"  B1 {yes(row['B1'])}: voxels changed outside the cube {row['voxels_changed_outside_the_cube']}; records that differ "
        f"from the main bank's: {row['records_differ'] or 'none'}; subject-views unchanged {row['subject_views_unchanged']}",
        f"  B2 {yes(row['B2'])}: the spot's centre by subject: " + ", ".join(f"{k} x{v}" for k, v in row["places"].items())
        + f"; the scans' change is centred within {row['largest_centre_offset']:.2f} voxels of it (bar {NEAR:g})",
        f"  B3 {yes(row['B3'])}: the value's SD {row['value_sd']:.3f}; its correlation with brain {row['corr_brain_value']:.3f}; "
        "the own part's with the other factors " + ", ".join(f"{k} {v:+.3f}" for k, v in row["own_part_corr"].items()),
        f"  S  {yes(row['S'])}: the spot's own part from the cube's voxels, lower view {row['read_cube_lower_view']['spot']:.2f} "
        f"(bar {READ_S})",
        "     cube (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in row["read_cube"].items())
        + f"; the spot's value {row['read_cube_value'][0]:.2f} / {row['read_cube_value'][1]:.2f}",
        f"  brain in the cube {row['read_cube_lower_view']['brain']:.2f} (the build's bar {READ_BRAIN}): "
        + ("above" if row["brain_bar"] else "BELOW: stop before any training"),
        f"  described: a subject's changed voxels median {d['changed_voxels_median']:.0f} ({d['changed_voxels_range'][0]} to "
        f"{d['changed_voxels_range'][1]}); largest change {d['largest_change']:.2f}; rank correlation of the value with the "
        f"scans' summed change {d['value_rank_corr_with_total_change_train']:.3f}",
    ]
    for region, cell in d["other_regions"].items():
        lines.append(f"  described, {region}: " + ", ".join(f"{n} {v:.2f}" for n, v in cell["lower_view"].items())
                     + f"; the spot's value {cell['value']:.2f} (lower view)")
    return "\n".join(lines)


def main():
    letter = sys.argv[1]
    row = gates(letter)
    out = HERE / "gates" / letter
    (out / "gates.json").write_text(json.dumps(row, indent=1) + "\n")
    text = show(row)
    (out / "gates.txt").write_text(text + "\n")
    print(text)
    return 0 if row["passes"] and row["brain_bar"] else 1


if __name__ == "__main__":
    sys.exit(main())
