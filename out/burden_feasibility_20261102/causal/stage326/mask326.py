"""Stage 326's region scans (rules in causal/stage326/NOTES.md): a copy of the stage's bank in which every scan is zero
outside one of stage 151's 16 regions and unchanged inside it. Stage 293's mask293.py (its masks, its comparison) for this
bank, written beside the bank on /data; the latents, the lesion's records, the graph and bank326.json are links to the bank's
files. Every array is read back and compared as it is written; manifest.json keeps each file's checksum.

    python causal/stage326/mask326.py write|check FOLDER/bank_causal_nofield_fixedpos_s326a40 g00 [g01 ...]
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage293"))
import mask293 as M  # noqa: E402

LINKED = M.LINKED + ["bank326.json"]


def folder(source, region):
    return source.parent / f"{source.name}_{region}"


def write(source, regions):
    """Cuts all the regions in one pass over the bank (each pass reads 3.4 GB from a slow disk)."""
    masks = {r: M.mask_for(r) for r in regions}
    files = {r: {} for r in regions}
    for r in regions:
        folder(source, r).mkdir()
    for split in M.SPLITS:
        for view in M.VIEWS:
            name = f"{split}_{view}.npy"
            src = np.load(source / name, mmap_mode="r")
            new = {r: np.lib.format.open_memmap(folder(source, r) / name, mode="w+", dtype=src.dtype, shape=src.shape) for r in regions}
            for lo in range(0, len(src), M.CHUNK):
                block = np.array(src[lo : lo + M.CHUNK])
                for r, (mask, _) in masks.items():
                    new[r][lo : lo + M.CHUNK][:, mask] = block[:, mask]  # the rest stays unwritten: zeros that take no disk
            for r in regions:
                new[r].flush()
            new = {r: np.load(folder(source, r) / name, mmap_mode="r") for r in regions}
            worst = {r: (0.0, 0.0) for r in regions}
            for lo in range(0, len(src), M.CHUNK):
                block = np.array(src[lo : lo + M.CHUNK])
                for r, (mask, _) in masks.items():
                    worst[r] = tuple(map(max, worst[r], M.compare(block, new[r][lo : lo + M.CHUNK], mask)))
            for r in regions:
                files[r][name] = {"shape": list(src.shape), "dtype": str(src.dtype), "inside_max_diff": worst[r][0], "outside_max_abs": worst[r][1],
                                  "sha256": M.sha256(folder(source, r) / name)}
            print(name, "cut and compared", flush=True)
    links = {n: M.sha256(source / n) for n in LINKED}
    for r, (mask, label) in masks.items():
        for name in LINKED:
            os.symlink(f"../{source.name}/{name}", folder(source, r) / name)
        manifest = {"source": source.name, "source_sha256": links, "parcels": "causal/stage151/parcels.npz", "parcels_sha256": M.sha256(M.PARCELS),
                    "key": "geometric", "label": label, "voxels": int(mask.sum()), "files": files[r], "linked": LINKED,
                    "writer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}
        (folder(source, r) / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def check(source, region):
    """The gate on the regions, from the manifest and the folder. Returns what is wrong."""
    mask, label = M.mask_for(region)
    out, problems = folder(source, region), []
    m = json.loads((out / "manifest.json").read_text())
    if (m["source"], m["label"], m["voxels"], m["parcels_sha256"]) != (source.name, label, int(mask.sum()), M.sha256(M.PARCELS)):
        problems.append("another bank or another mask")
    if sorted(m["files"]) != sorted(f"{s}_{v}.npy" for s in M.SPLITS for v in M.VIEWS):
        problems.append("a split or view is missing")
    problems += [f"{n}: inside {r['inside_max_diff']}, outside {r['outside_max_abs']}" for n, r in m["files"].items() if r["inside_max_diff"] != 0 or r["outside_max_abs"] != 0]
    problems += [f"{n} is not a link to the bank's file" for n in LINKED if not (out / n).is_symlink() or (out / n).resolve() != (source / n).resolve()]
    extra = {p.name for p in out.iterdir()} ^ (set(m["files"]) | set(LINKED) | {"manifest.json"})
    if extra:
        problems.append(f"files too many or missing: {sorted(extra)}")
    print(f"region gate {source.name} {region}: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}", flush=True)
    return problems


if __name__ == "__main__":
    what, source, regions = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3:]
    if what == "write":
        write(source, regions)
    sys.exit(1 if [x for r in regions for x in check(source, r)] else 0)
