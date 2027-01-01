"""Stage 305 (rules: causal/stage305/NOTES.md): E's network on one parcel of the ADNI scans.

Runs a checked trainer or export unchanged, with one thing replaced: the class both read scans through (warm.Bank). Its
stand-in returns the same scans, zero outside one of stage 156's 16 geometric parcels. It keeps only the parcel's box,
on the GPU, so a step no longer waits for the disk.

  python region305.py train  gPP MAP.npz BANK RUN cold STEPS EVERY ...      stage 301's warm.py (first on PYTHONPATH)
  python region305.py export gPP MAP.npz OUT_DIR RUN_FOLDER...              stage 228's export (its warm.py first)
  python region305.py untrained gPP MAP.npz OUT_DIR RUN_FOLDER...           the same, with untrained weights

A run's name must hold _geo16_gPP_, so a run and its exports cannot be paired with another parcel.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

MAP_SHA = "f328bd4c6074"  # sha256 of GEO16's bytes; the same array as adni/stage156/work/parcels.npz (CRC 0ebc7dcc)
TRAINER_SHA = "74919e5963e4"  # stage 301's warm.py
PARCELS = tuple(f"g{i:02d}" for i in range(16))


def load_map(path):
    geo = np.load(path)["GEO16"]
    have = hashlib.sha256(geo.tobytes()).hexdigest()[:12]
    if have != MAP_SHA:
        raise SystemExit(f"REFUSED: {path} is not stage 156's GEO16 ({have}, wanted {MAP_SHA})")
    return geo


def mask_of(geo, parcel):
    if parcel not in PARCELS:
        raise SystemExit(f"REFUSED: {parcel} is not one of {PARCELS[0]} to {PARCELS[-1]}")
    return geo == int(parcel[1:])


def region_bank(base, mask):
    """`base` (warm.Bank) with every scan zero outside `mask`."""
    where = np.argwhere(mask)
    box = tuple(slice(int(a), int(b) + 1) for a, b in zip(where.min(0), where.max(0)))
    outside = ~mask[box]

    class RegionBank(base):
        held = {}  # (root, split, T1 key, device) -> the two views' boxes; the banks of one process share them

        def __init__(self, root, split, t1key, n=None, residual=False, real=False):
            if residual:
                raise SystemExit("REFUSED: a parcel's run reads the scan alone")
            super().__init__(root, split, t1key, n, residual, real)
            if self.t1.shape[1:] != mask.shape:
                raise SystemExit(f"REFUSED: the scans are {self.t1.shape[1:]}, the parcels {mask.shape}")
            self.key = (str(root), split, t1key)

        def boxes(self, device):
            key = (*self.key, str(device))
            if key not in self.held:
                views = []
                for view in (self.t1, self.flair):
                    cut = np.stack([np.asarray(scan[box]) for scan in view])
                    cut[:, outside] = 0
                    views.append(torch.from_numpy(cut).to(device))
                self.held[key] = views
            return self.held[key]

        def images(self, indices, device):
            rows = torch.as_tensor(np.asarray(indices), dtype=torch.long, device=device)
            x = torch.zeros(2 * len(rows), 1, *mask.shape, device=device)
            x[(slice(None), 0, *box)] = torch.cat([view[rows] for view in self.boxes(device)]).float()
            return x

    RegionBank.whole = base
    return RegionBank


def check(bank_class, mask, root, t1key, device):
    """Gate M: the scans the run will read equal the bank's inside the parcel and are zero outside it."""
    people = 0
    inside = torch.as_tensor(mask, device=device)
    for split in ("train", "val"):
        bank = bank_class(root, split, t1key, None, False, real=True)
        rows = np.unique(np.linspace(0, len(bank) - 1, 8).astype(int))[::-1].copy()
        ours, whole = bank.images(rows, device), bank_class.whole.images(bank, rows, device)
        if not torch.equal(ours[:, 0, inside], whole[:, 0, inside]) or ours[:, 0, ~inside].any():
            raise SystemExit(f"REFUSED: gate M fails on {split}")
        if not ours[:, 0, inside].any():
            raise SystemExit(f"REFUSED: gate M: the parcel is empty on {split}")
        people += len(rows)
    return people


def train(parcel, map_path, arguments):
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is {have}, not stage 301's {TRAINER_SHA}")
    bank, run = arguments[0], Path(arguments[1])
    if f"_geo16_{parcel}_" not in run.name:
        raise SystemExit(f"REFUSED: {run.name} is not named for {parcel}")
    mask = mask_of(load_map(map_path), parcel)
    warm.Bank = region_bank(warm.Bank, mask)
    t1key = arguments[arguments.index("--t1key") + 1]
    people = check(warm.Bank, mask, bank, t1key, warm.pick_device())
    print(f"parcel {parcel}: {int(mask.sum())} voxels of map {MAP_SHA}; gate M passes on {people} people (equal inside,"
          " zero outside)", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def export(parcel, map_path, out, runs, trained):
    import code_audit
    import export228
    import warm

    if not warm.__file__.endswith("/stage228/warm.py") or code_audit.warm is not warm:
        raise SystemExit(f"REFUSED: the export needs stage 228's warm.py, got {warm.__file__}")
    for run in runs:
        if f"_geo16_{parcel}_" not in Path(run).name or not export228.is_ae(run):
            raise SystemExit(f"REFUSED: {run} is not a run of E's network on {parcel}")
    warm.Bank = region_bank(warm.Bank, mask_of(load_map(map_path), parcel))
    code_audit.load_run = lambda run, device, trained=True, wanted=trained: warm.load_ae_run(run, device, wanted)
    import adni_width

    adni_width.export(Path(out), runs)


def main():
    what, parcel, map_path, *rest = sys.argv[1:]
    if what == "train":
        return train(parcel, map_path, rest)
    if what in ("export", "untrained"):
        return export(parcel, map_path, rest[0], rest[1:], what == "export")
    raise SystemExit(f"REFUSED: {what} is not train, export or untrained")


if __name__ == "__main__":
    sys.exit(main())
