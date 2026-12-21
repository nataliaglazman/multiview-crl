"""Stage 293's banks (rules: causal/stage293/NOTES.md, written 21 Dec 14:00): a copy of bank_causal_nofield_fixedpos
in which every scan is zero outside one of stage 151's geometric parcels and unchanged inside it. The latents, the
lesion cells and the causal graph are linked to the main bank's files; the residuals and bases are left out, so nothing
can read them. Each written array is read back and checked (inside equal, outside zero); manifest.json records it.
Run from the repo root.
    python out/burden_feasibility_20261102/causal/stage293/mask293.py write g10 [g09 ...]
    python out/burden_feasibility_20261102/causal/stage293/mask293.py check g10 [g09 ...]   # gate M again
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
SOURCE = D / "bank_causal_nofield_fixedpos"
PARCELS = D / "causal" / "stage151" / "parcels.npz"
SPLITS = ("train", "val", "test")
VIEWS = ("t1_04", "flair")
LINKED = [f"{s}_{k}.npy" for s in SPLITS for k in ("vox", "zc", "cells")] + ["causal_adj.npy"]
CHUNK = 100


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def bank_dir(parcel):
    return D / f"bank_causal_nofield_fixedpos_{parcel}"


def mask_for(parcel):
    label = int(parcel[1:])
    geo = np.load(PARCELS)["geometric"]
    return geo == label, label


def compare(src, out, mask):
    """(largest |out - src| inside the parcel, largest |out| outside it), over every subject."""
    inside = outside = 0.0
    for lo in range(0, len(src), CHUNK):
        a = np.asarray(src[lo : lo + CHUNK], dtype=np.float32)
        b = np.asarray(out[lo : lo + CHUNK], dtype=np.float32)
        inside = max(inside, float(np.abs(b[:, mask] - a[:, mask]).max()))
        outside = max(outside, float(np.abs(b[:, ~mask]).max()))
    return inside, outside


def write(parcel):
    mask, label = mask_for(parcel)
    out_dir = bank_dir(parcel)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists")
    out_dir.mkdir()
    files = {}
    for split in SPLITS:
        for view in VIEWS:
            name = f"{split}_{view}.npy"
            src = np.load(SOURCE / name, mmap_mode="r")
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
            print(f"{parcel} {name}: inside max diff {inside}, outside max {outside}", flush=True)
    for name in LINKED:
        os.symlink(os.path.relpath(SOURCE / name, out_dir), out_dir / name)
    manifest = {
        "source": str(SOURCE.relative_to(D.parents[1])), "parcels": str(PARCELS.relative_to(D.parents[1])),
        "parcels_sha256": sha256(PARCELS), "key": "geometric", "label": label, "voxels": int(mask.sum()),
        "files": files, "linked": LINKED, "left_out": "every *_res.npy and basis_*.npz",
        "writer_sha256": sha256(Path(__file__))[:12],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return check(parcel)


def check(parcel):
    """Gate M: the arrays as the manifest says, the links to the main bank's files, nothing else in the folder."""
    out_dir = bank_dir(parcel)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    mask, label = mask_for(parcel)
    problems = []
    if manifest["label"] != label or manifest["voxels"] != int(mask.sum()) or manifest["parcels_sha256"] != sha256(PARCELS):
        problems.append("mask differs from the manifest's")
    for name, rec in manifest["files"].items():
        if rec["inside_max_diff"] != 0 or rec["outside_max_abs"] != 0:
            problems.append(f"{name}: inside {rec['inside_max_diff']}, outside {rec['outside_max_abs']}")
    for name in LINKED:
        if not (out_dir / name).is_symlink() or (out_dir / name).resolve() != (SOURCE / name).resolve():
            problems.append(f"{name} is not a link to the main bank's file")
    expected = set(manifest["files"]) | set(LINKED) | {"manifest.json"}
    extra = {p.name for p in out_dir.iterdir()} - expected
    if extra:
        problems.append(f"unexpected files: {sorted(extra)}")
    print(f"gate M {parcel}: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}", flush=True)
    return problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("write", "check"))
    p.add_argument("parcels", nargs="+")
    a = p.parse_args()
    problems = [x for parcel in a.parcels for x in (write if a.what == "write" else check)(parcel)]
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
