"""Stage 330 (rules: causal/stage330/NOTES.md): E's network on one region of the 1 mm ADNI scans, cut out in a window.

  python window330.py cut CUTS BANK SPLIT VIEW                          once, before training: every region's box of every scan
  python window330.py train ARM gPP CUTS BANK_2MM BANK RUN cold STEPS EVERY ...   stage 301's warm.py (first on PYTHONPATH)
  python window330.py export ARM gPP CUTS OUT_DIR RUN_FOLDER...         stage 228's export (its warm.py first); a folder
                                                                        without model.pt gives the untrained network's code

ARM: F16, F64 (the 1 mm scans) or B16, B64 (the same scans blurred to 2 mm detail), with 16 or 64 regions.
Training and export are the checked scripts, unchanged, with two things replaced: the class they read scans through
(warm.Bank) and the edge the network is built for (warm.ae_arm). The stand-in returns the region, zero outside it, in the
middle of a window of 96 (16 regions) or 64 voxels (64 regions), and keeps the region's box on the GPU, as stage 305's does.
A run's name must hold _ARM_gPP_, so a run and its exports cannot be paired with another region or arm.
"""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAPS = {16: ("GEO16", "f328bd4c6074"), 64: ("GEO64", "94fd3469c36f")}  # sha256 of each map's bytes: stages 156 and 212
WINDOW = {16: 96, 64: 64}
ARMS = {f"{kind}{n}": (kind == "B", n) for kind in "FB" for n in MAPS}  # arm -> (blurred, regions)
OFFSETS = (-1, 0, -1)  # 2 mm voxel i starts at 1 mm voxel 2i + offset (stage 190's grid_offsets of these two banks)
TRAINER_SHA = "74919e5963e4"  # stage 301's warm.py
SAME_TISSUE, FEW = 0.99, 8  # gate M: the lowest r, and how many of its 32 scans may lack the region (a scan can be cut off)


# --- the regions ----------------------------------------------------------------------------------------------------


def region_mask(count, region):
    """The region's voxels on the 2 mm grid and on the 1 mm grid."""
    name, sha = MAPS[count]
    if region not in {f"g{i:02d}" for i in range(count)}:
        raise SystemExit(f"REFUSED: {region} is not one of g00 to g{count - 1}")
    geo = np.load(HERE / "maps330.npz")[name]
    have = hashlib.sha256(geo.tobytes()).hexdigest()[:12]
    if have != sha:
        raise SystemExit(f"REFUSED: {name} is {have}, wanted {sha}")
    coarse = geo == int(region[1:])
    return coarse, to_1mm(coarse)


def to_1mm(coarse):
    """Each 2 mm voxel as its eight 1 mm voxels, on the 1 mm bank's grid."""
    fine = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    for axis, o in enumerate(OFFSETS):
        if o and fine.take(range(-o) if o < 0 else range(fine.shape[axis] - o, fine.shape[axis]), axis=axis).any():
            raise SystemExit("REFUSED: the region would wrap around the 1 mm box")
        fine = np.roll(fine, o, axis=axis)
    return fine


def box_of(mask):
    where = np.argwhere(mask)
    return tuple(slice(int(a), int(b) + 1) for a, b in zip(where.min(0), where.max(0)))


def block_means(x):
    """Each 2 x 2 x 2 block's mean over its brain (non-zero) voxels, 0 where under half the block is brain: how
    adni_bank.py made the 2 mm bank."""
    blocks = np.asarray(x, dtype=np.float32).reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, x.shape[2] // 2, 2)
    brain = (blocks != 0).sum((1, 3, 5))
    return np.where(brain >= 4, blocks.sum((1, 3, 5)) / np.maximum(brain, 1), 0).astype(np.float32)


def blurred(x):
    return block_means(x).repeat(2, 0).repeat(2, 1).repeat(2, 2)


# --- the cut (one CPU job) --------------------------------------------------------------------------------------------


def cut_file(cuts, count, region, split, view):
    return Path(cuts) / f"{MAPS[count][0]}_{region}_{split}_{view}.npy"


def cut(cuts, bank, split, view, chunk=16):
    """Every region's box of every scan, zero outside the region, in the bank's dtype: one pass through the scans, one file
    per region. A file has its final name only once it is whole."""
    scans = np.load(f"{bank}/{split}_{view}.npy", mmap_mode="r")
    zero, plans = scans.dtype.type(0), []
    for count in MAPS:
        for i in range(count):
            _, mask = region_mask(count, f"g{i:02d}")
            if scans.shape[1:] != mask.shape:
                raise SystemExit(f"REFUSED: the scans are {scans.shape[1:]}, the regions {mask.shape}")
            box = box_of(mask)
            plans.append((cut_file(cuts, count, f"g{i:02d}", split, view), box, mask[box]))
    Path(cuts).mkdir(parents=True, exist_ok=True)
    files = [open(f"{path}.part", "wb") for path, _, _ in plans]
    for f, (_, _, inside) in zip(files, plans):
        np.lib.format.write_array_header_1_0(
            f, {"descr": np.lib.format.dtype_to_descr(scans.dtype), "fortran_order": False, "shape": (len(scans), *inside.shape)})
    for a in range(0, len(scans), chunk):
        block = np.array(scans[a : a + chunk])
        for f, (_, box, inside) in zip(files, plans):
            f.write(np.where(inside, block[(slice(None), *box)], zero).tobytes())
    for f, (path, _, _) in zip(files, plans):
        f.close()
        os.replace(f"{path}.part", path)
    print(f"CUT {split} {view}: {len(plans)} regions of {len(scans)} scans", flush=True)


# --- the stand-in bank ------------------------------------------------------------------------------------------------


def window_bank(base, cuts, arm, region):
    """`base` (warm.Bank) cut to `region` in the middle of its window, zero outside it; block means in a blurred arm."""
    import torch

    blur, count = ARMS[arm]
    edge, (coarse, mask) = WINDOW[count], region_mask(count, region)
    box = box_of(mask)
    sides = tuple(s.stop - s.start for s in box)
    if max(sides) > edge:
        raise SystemExit(f"REFUSED: a region of {sides} voxels does not fit a window of {edge}")
    if any((s.start - o) % 2 or side % 2 for s, side, o in zip(box, sides, OFFSETS)):
        raise SystemExit("REFUSED: the region is not made of whole 2 mm voxels")
    start = [(edge - side) // 2 for side in sides]
    place = tuple(slice(a, a + side) for a, side in zip(start, sides))

    class WindowBank(base):
        held = {}  # (root, split, T1 key, device) -> the two views' boxes; the banks of one process share them

        def __init__(self, root, split, t1key, n=None, residual=False, real=False):
            if residual:
                raise SystemExit("REFUSED: a region's run reads the scan alone")
            super().__init__(root, split, t1key, n, residual, real)
            if self.t1.shape[1:] != mask.shape:
                raise SystemExit(f"REFUSED: the scans are {self.t1.shape[1:]}, the regions {mask.shape}")
            self.key = (str(root), split, t1key)

        def boxes(self, device):
            key = (*self.key, str(device))
            if key not in self.held:
                views = []
                for name, scans in ((self.key[2], self.t1), ("flair", self.flair)):
                    x = np.load(cut_file(cuts, count, region, self.key[1], name))
                    if x.shape != (len(scans), *sides) or x.dtype != scans.dtype:
                        raise SystemExit(f"REFUSED: the cut of {region} {self.key[1]} {name} is {x.shape} {x.dtype}")
                    if blur:
                        for i in range(len(x)):
                            x[i] = blurred(x[i])
                    views.append(torch.from_numpy(x).to(device))
                self.held[key] = views
            return self.held[key]

        def images(self, indices, device):
            rows = torch.as_tensor(np.asarray(indices), dtype=torch.long, device=device)
            x = torch.zeros(2 * len(rows), 1, edge, edge, edge, device=device)
            x[(slice(None), 0, *place)] = torch.cat([view[rows] for view in self.boxes(device)]).float()
            return x

    WindowBank.coarse, WindowBank.mask, WindowBank.blur = coarse, mask, blur
    WindowBank.box, WindowBank.place, WindowBank.edge = box, place, edge
    return WindowBank


def replace(warm, cuts, arm, region):
    """Put the window in place of the whole scans, and build the network for the window: the trainer and the export both
    take its edge from the bank's files (192)."""
    if arm not in ARMS:
        raise SystemExit(f"REFUSED: {arm} is not one of {', '.join(ARMS)}")
    bank, ae_arm = window_bank(warm.Bank, cuts, arm, region), warm.ae_arm
    warm.Bank = bank
    warm.ae_arm = lambda model, model_seed, channels, _bank_edge, units: ae_arm(model, model_seed, channels, bank.edge, units)


def check(bank_class, root, root_2mm, t1key, device):
    """Gate M, on 16 people: the windows hold the bank's scans inside the region (their block means in a blurred arm) and
    zeros outside, and the region's block means are the same tissue as the region in the same person's 2 mm scan. A few
    people's scans end above a region at the brain's edge: those hold no brain there and are counted, not compared."""
    import torch

    people, lowest, empty = 0, 1.0, 0
    mask, coarse = bank_class.mask, bank_class.coarse
    shift = np.array([[s.start - p.start] for s, p in zip(bank_class.box, bank_class.place)])
    at = tuple(torch.as_tensor(np.argwhere(mask).T - shift))
    outside = torch.ones((bank_class.edge,) * 3, dtype=torch.bool)
    outside[at] = False
    for split in ("train", "val"):
        ids = [np.load(f"{r}/{split}_ids.npy", allow_pickle=True).astype(str) for r in (root, root_2mm)]
        if not np.array_equal(*ids):
            raise SystemExit(f"REFUSED: gate M: the 1 mm and 2 mm banks hold other {split} people")
        bank = bank_class(root, split, t1key, None, False, real=True)
        rows = np.unique(np.linspace(0, len(bank) - 1, 8).astype(int))[::-1].copy()
        ours = bank.images(rows, device)[:, 0].cpu()
        for v, name in enumerate((t1key, "flair")):
            whole, small = (np.load(f"{r}/{split}_{name}.npy", mmap_mode="r") for r in (root, root_2mm))
            for k, row in enumerate(rows):
                window, scan = ours[v * len(rows) + k], np.asarray(whole[row])
                means = block_means(np.roll(scan, tuple(-o for o in OFFSETS), axis=(0, 1, 2)))  # blocks start at even voxels
                if bank_class.blur:
                    scan = np.roll(means.repeat(2, 0).repeat(2, 1).repeat(2, 2), OFFSETS, axis=(0, 1, 2)).astype(scan.dtype)
                if not np.array_equal(window[at].numpy(), scan[mask].astype(np.float32)) or window[outside].any():
                    raise SystemExit(f"REFUSED: gate M fails on {split} {name}")
                a, b = means[coarse], np.asarray(small[row], dtype=np.float32)[coarse]
                brain = b != 0
                if brain.sum() < 100:
                    empty += 1
                    continue
                lowest = min(lowest, float(np.corrcoef(a[brain], b[brain])[0, 1]))
        people += len(rows)
    if empty > FEW:
        raise SystemExit(f"REFUSED: gate M: {empty} of {2 * people} scans hold no brain in the region")
    if not lowest >= SAME_TISSUE:
        raise SystemExit(f"REFUSED: gate M: the region is other tissue than in the 2 mm scans (r {lowest:.3f})")
    return people, lowest, empty


# --- training and export ----------------------------------------------------------------------------------------------


def named(run, arm, region):
    return f"_{arm}_{region}_" in Path(run).name


def train(arm, region, cuts, root_2mm, arguments):
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is {have}, not stage 301's {TRAINER_SHA}")
    bank, run = arguments[0], arguments[1]
    if not named(run, arm, region):
        raise SystemExit(f"REFUSED: {Path(run).name} is not named for {arm} {region}")
    replace(warm, cuts, arm, region)
    t1key = arguments[arguments.index("--t1key") + 1]
    people, lowest, empty = check(warm.Bank, bank, root_2mm, t1key, warm.pick_device())
    print(f"arm {arm} region {region}: {int(warm.Bank.mask.sum())} voxels in a window of {warm.Bank.edge},"
          f" {'blurred to 2 mm detail' if warm.Bank.blur else '1 mm detail'}; gate M passes on {people} people"
          f" (lowest r with the 2 mm scans {lowest:.4f}; {empty} of their scans hold no brain there)", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def export(arm, region, cuts, out, runs):
    import code_audit
    import export228
    import warm

    if not warm.__file__.endswith("/stage228/warm.py") or code_audit.warm is not warm:
        raise SystemExit(f"REFUSED: the export needs stage 228's warm.py, got {warm.__file__}")
    for run in runs:
        if not named(run, arm, region) or not export228.is_ae(run):
            raise SystemExit(f"REFUSED: {run} is not a run of E's network for {arm} {region}")
    replace(warm, cuts, arm, region)
    code_audit.load_run = lambda run, device, trained=True: warm.load_ae_run(run, device, (Path(run) / "model.pt").exists())
    import adni_width

    adni_width.export(Path(out), runs)


def main():
    what, *a = sys.argv[1:]
    if what == "cut":
        return cut(*a)
    if what == "train":
        return train(*a[:4], a[4:])
    if what == "export":
        return export(*a[:4], a[4:])
    raise SystemExit(f"REFUSED: {what} is not cut, train or export")


if __name__ == "__main__":
    sys.exit(main())
