"""Stage 367, check 3. `scan` (this PC) writes one line per FLAIR file: person, file, slice thickness and spacing from the sidecar, voxel sizes from the image header. `count LISTS...` (login node, no numpy) reads those lines from
standard input and prints counts only, for the people of each list in manifest.csv."""
import csv
import glob
import json
import os
import sys

if sys.argv[1] == "scan":
    import nibabel as nib

    for f in sorted(glob.glob("/data/natalia/ADNI_nifti/*/t2/*.nii*")):
        j = f.split(".nii")[0] + ".json"
        d = json.load(open(j)) if os.path.exists(j) else {}
        z = nib.load(f).header.get_zooms()[:3]
        print(f.split("/")[4], os.path.basename(f).split(".nii")[0], d.get("SliceThickness", ""), d.get("SpacingBetweenSlices", ""), *(f"{v:.3f}" for v in z), sep="\t")
else:
    files = {}
    for line in sys.stdin:
        s, *rest = line.rstrip("\n").split("\t")
        files.setdefault(s, []).append(rest)
    rows = [r for r in csv.DictReader(open(sys.argv[2]))]
    read = {x.strip() for x in open(sys.argv[3])} if len(sys.argv) > 3 else None
    train = {x.strip() for x in open(sys.argv[4])} if len(sys.argv) > 4 else {r["subject"] for r in rows if r["split"] == "train"}
    groups = {"everyone in the bank": {r["subject"] for r in rows}, "training people": train}
    if read:
        groups["the 982 read"] = read
    used = {r["subject"]: r["flair_file"] for r in rows}
    for name, people in groups.items():
        n = dict(people=len(people), no_files=0, file_not_matched=0, no_sidecar=0, sidecar_over_3=0, header_over_3=0, header_over_1p8=0, any_over_3=0)
        kinds = {}
        for s in people:
            fs = files.get(s)
            if not fs:
                n["no_files"] += 1
                continue
            mine = [f for f in fs if f[0] in used.get(s, "")] or [f for f in fs if used.get(s, "").replace(s + "_", "", 1).split("_RAS")[0] in f[0]]
            if not mine:
                n["file_not_matched"] += 1
            th = [float(f[1]) for f in mine if f[1]]
            n["no_sidecar"] += bool(mine) and not th
            n["sidecar_over_3"] += any(t > 3 for t in th)
            zs = [max(map(float, f[3:6])) for f in mine]
            n["header_over_3"] += any(z > 3 for z in zs)
            n["header_over_1p8"] += any(z > 1.8 for z in zs)
            n["any_over_3"] += any(f[1] and float(f[1]) > 3 or max(map(float, f[3:6])) > 3 for f in fs)
            for f in mine:
                if f[1] and float(f[1]) > 3:
                    k = f"thickness {f[1]}, spacing {f[2]}, voxels {'x'.join(f[3:6])}"
                    kinds[k] = kinds.get(k, 0) + 1
        print(name, n, kinds)
