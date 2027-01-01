"""Stage 302's masked bank (rules: causal/stage302/NOTES.md, gate M): a copy of one rung's bank in which every scan
is zero outside the region and unchanged inside it. The region is the rules' 17-voxel cube (spot302.CUBE), or with
`crop` the 11-voxel cube of the small-crop addition (spot302.CROP). As stage 293's mask293.py, each written array is
read back and checked (inside equal, outside zero) and manifest.json records it. The latents, the lesion cells, the
graph and bank302.json are links to the rung's files; nothing else is in the folder. Run from the repo root.

    python out/burden_feasibility_20261102/causal/stage302/mask302.py write a [cube|crop]
    python out/burden_feasibility_20261102/causal/stage302/mask302.py check a [cube|crop]      # gate M again
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
SPLITS = ("train", "val", "test")
VIEWS = ("t1_04", "flair")
LINKED = [f"{s}_{k}.npy" for s in SPLITS for k in ("vox", "zc", "cells")] + ["causal_adj.npy", "bank302.json"]
BOXES = {"cube": ((27, 43), (30, 46), (30, 46)), "crop": ((30, 40), (33, 43), (33, 43))}  # = spot302.CUBE, .CROP
CHUNK = 100


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def source_dir(letter):
    return D / f"bank_causal_nofield_fixedpos_s302{letter}"


def bank_dir(letter, region):
    return D / f"bank_causal_nofield_fixedpos_s302{letter}_{region}"


def box_mask(box, shape):
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(lo, hi + 1) for lo, hi in box)] = True
    return mask


def same_boxes():
    """The boxes above are the rules' (spot302.py's), read from its source so that torch is not needed here."""
    text = (HERE / "spot302.py").read_text()
    return all(f"{name} = {BOXES[key]!r}" in text for name, key in (("CUBE", "cube"), ("CROP", "crop")))


def compare(src, out, mask):
    """(largest |out - src| inside the region, largest |out| outside it), over every subject."""
    inside = outside = 0.0
    for lo in range(0, len(src), CHUNK):
        a = np.asarray(src[lo : lo + CHUNK], dtype=np.float32)
        b = np.asarray(out[lo : lo + CHUNK], dtype=np.float32)
        inside = max(inside, float(np.abs(b[:, mask] - a[:, mask]).max()))
        outside = max(outside, float(np.abs(b[:, ~mask]).max()))
    return inside, outside


def write(letter, region):
    source, out_dir = source_dir(letter), bank_dir(letter, region)
    if not (source / "bank302.json").exists():
        raise SystemExit(f"{source} is not a stage 302 bank")
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists")
    out_dir.mkdir()
    files, mask = {}, None
    for split in SPLITS:
        for view in VIEWS:
            name = f"{split}_{view}.npy"
            src = np.load(source / name, mmap_mode="r")
            mask = box_mask(BOXES[region], src.shape[1:])
            out = np.lib.format.open_memmap(out_dir / name, mode="w+", dtype=src.dtype, shape=src.shape)
            for lo in range(0, len(src), CHUNK):
                block = np.array(src[lo : lo + CHUNK])
                block[:, ~mask] = 0
                out[lo : lo + CHUNK] = block
            out.flush()
            del out
            inside, outside = compare(src, np.load(out_dir / name, mmap_mode="r"), mask)
            files[name] = {"shape": list(src.shape), "dtype": str(src.dtype), "inside_max_diff": inside,
                           "outside_max_abs": outside, "sha256": sha256(out_dir / name)}
            print(f"{letter} {region} {name}: inside max diff {inside}, outside max {outside}", flush=True)
    for name in LINKED:
        os.symlink(os.path.relpath(source / name, out_dir), out_dir / name)
    manifest = {
        "source": str(source.relative_to(D.parents[1])), "region": region, "box": [list(b) for b in BOXES[region]],
        "voxels": int(mask.sum()), "files": files, "linked": LINKED,
        "writer_sha256": sha256(Path(__file__))[:12],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return check(letter, region)


def check(letter, region, deep=False):
    """Gate M: the arrays as the manifest says, the links to the rung's files, nothing else in the folder.
    With deep, every array is compared with the rung's again (not only the manifest's record of the write)."""
    source, out_dir = source_dir(letter), bank_dir(letter, region)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    problems = []
    if not same_boxes():
        problems.append("the boxes here are not spot302.py's")
    if manifest["box"] != [list(b) for b in BOXES[region]] or manifest["region"] != region:
        problems.append("the region differs from the manifest's")
    for name, rec in manifest["files"].items():
        if rec["inside_max_diff"] != 0 or rec["outside_max_abs"] != 0:
            problems.append(f"{name}: inside {rec['inside_max_diff']}, outside {rec['outside_max_abs']}")
        got = np.load(out_dir / name, mmap_mode="r")
        if list(got.shape) != rec["shape"] or got.shape != np.load(source / name, mmap_mode="r").shape:
            problems.append(f"{name}: its shape is not the rung's")
        elif deep:
            mask = box_mask(BOXES[region], got.shape[1:])
            inside, outside = compare(np.load(source / name, mmap_mode="r"), got, mask)
            if inside != 0 or outside != 0 or int(mask.sum()) != manifest["voxels"]:
                problems.append(f"{name} read again: inside {inside}, outside {outside}")
    if sorted(manifest["files"]) != sorted(f"{s}_{v}.npy" for s in SPLITS for v in VIEWS):
        problems.append("the manifest does not list every split and view")
    for name in LINKED:
        if not (out_dir / name).is_symlink() or (out_dir / name).resolve() != (source / name).resolve():
            problems.append(f"{name} is not a link to the rung's file")
    extra = {p.name for p in out_dir.iterdir()} - (set(manifest["files"]) | set(LINKED) | {"manifest.json"})
    if extra:
        problems.append(f"unexpected files: {sorted(extra)}")
    print(f"gate M rung {letter} {region}: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}", flush=True)
    return problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("write", "check"))
    p.add_argument("letter", choices=("a", "b"))
    p.add_argument("region", nargs="?", default="cube", choices=sorted(BOXES))
    p.add_argument("--deep", action="store_true", help="check: compare every array with the rung's again")
    a = p.parse_args()
    problems = write(a.letter, a.region) if a.what == "write" else check(a.letter, a.region, a.deep)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
