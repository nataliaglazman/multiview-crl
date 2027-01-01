"""Stage 368 (rules: causal/stage368/NOTES.md): stage 330's 1 mm region networks with the AMIGO people as extra training rows.

  python window368.py cut CUTS EXTRA EXTRA_2MM KEEP DIGEST DIGEST_2MM KEEP_SHA      once, one CPU job: the four regions of the extra scans, checked
  python window368.py train gPP CUTS_330 CUTS COARSE EXTRA_2MM BANK RUN cold STEPS EVERY ...    stage 276's warm.py (first on PYTHONPATH)

Stage 330's window330.py does the work, unchanged; its export is used as it is. New here: the trainer is stage 276's (--extra-bank,
--extra-keep, --resume), the extra bank's regions come from this stage's files, and stage 330's gate M is repeated on the extra people.
The cut job hashes the extra scans once and notes every cut file's checksum; training checks its cut files against that note
instead of hashing 44 GB again on a GPU.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage330"))
import window330 as W  # noqa: E402

WINDOW_SHA, TRAINER_SHA = "4ae52d88c660", "7722db0a2a5e"  # stage 330's window330.py, stage 276's warm.py
ARM, COUNT, REGIONS = "F16", 16, ("g02", "g06", "g09", "g10")
VIEWS = ("t1", "flair")
MOST_BAD = 0.01  # check 3: the share of kept scans that may be other tissue, and of kept people that may lack a region


def sha(path, size=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()[:size]


def extra_file(cuts, region, view):
    return Path(cuts) / f"AMIGO_GEO16_{region}_train_{view}.npy"


# --- the cut (one CPU job) --------------------------------------------------------------------------------------------


def cut_view(cuts, bank, view, chunk=16):
    """The four regions' boxes of every extra scan, zero outside the region, in the bank's dtype, as window330.cut stores them."""
    scans = np.load(f"{bank}/train_{view}.npy", mmap_mode="r")
    outs = []
    for region in REGIONS:
        mask = W.region_mask(COUNT, region)[1]
        if scans.shape[1:] != mask.shape:
            raise SystemExit(f"REFUSED: the scans are {scans.shape[1:]}, the regions {mask.shape}")
        box = W.box_of(mask)
        part = Path(f"{extra_file(cuts, region, view)}.part")
        outs.append((part, box, mask[box], np.lib.format.open_memmap(part, "w+", scans.dtype, (len(scans), *mask[box].shape))))
    for a in range(0, len(scans), chunk):
        block = np.array(scans[a : a + chunk])
        for _, box, inside, out in outs:
            out[a : a + chunk] = np.where(inside, block[(slice(None), *box)], scans.dtype.type(0))
    for part, _, _, out in outs:
        out.flush()
        part.replace(part.with_suffix(""))


def tissue(cuts, bank_2mm, region, view, rows):
    """r of each row's cut region (block means) with the same person's 2 mm scan over that scan's brain; nan if it holds none."""
    coarse, mask = W.region_mask(COUNT, region)
    box, small_box = W.box_of(mask), W.box_of(coarse)
    if any(s.start != 2 * c.start + o or s.stop != 2 * c.stop + o for s, c, o in zip(box, small_box, W.OFFSETS)):
        raise SystemExit("REFUSED: the 1 mm and 2 mm boxes do not match")
    fine, small = np.load(extra_file(cuts, region, view), mmap_mode="r"), np.load(f"{bank_2mm}/train_{view}.npy", mmap_mode="r")
    out = []
    for row in rows:
        a, b = W.block_means(fine[row])[coarse[small_box]], np.asarray(small[row][small_box], dtype=np.float32)[coarse[small_box]]
        brain = b != 0
        out.append(np.corrcoef(a[brain], b[brain])[0, 1] if brain.sum() >= 100 else np.nan)
    return np.array(out)


def same_people(bank, bank_2mm, split="train"):
    ids = [np.load(f"{r}/{split}_ids.npy", allow_pickle=True).astype(str) for r in (bank, bank_2mm)]
    if not np.array_equal(*ids):
        raise SystemExit(f"REFUSED: the 1 mm and 2 mm banks hold other {split} people")


def cut(cuts, bank, bank_2mm, keep, digest, digest_2mm, keep_sha):
    import warm
    from joblib import Parallel, delayed

    pinned(warm)
    cuts = Path(cuts)
    cuts.mkdir(parents=True, exist_ok=True)
    same_people(bank, bank_2mm)
    n, have = warm.extra_digest(bank, "t1", False)
    small = warm.extra_digest(bank_2mm, "t1", False)
    rows, have_keep = warm.kept_rows(keep, n)
    if (have, small, have_keep) != (digest, (n, digest_2mm), keep_sha):
        raise SystemExit("REFUSED: check 3: the extra scans or the kept list are not stage 276's")
    print(f"the extra scans and the kept list are stage 276's: {n} people, {len(rows)} kept", flush=True)
    Parallel(n_jobs=2)(delayed(cut_view)(cuts, bank, v) for v in VIEWS)
    print("cut", flush=True)
    jobs = [(g, v) for g in REGIONS for v in VIEWS]
    r = np.stack(Parallel(n_jobs=8)(delayed(tissue)(cuts, bank_2mm, g, v, rows) for g, v in jobs))
    empty, other = np.isnan(r), np.nan_to_num(r, nan=1.0) < W.SAME_TISSUE
    for (g, v), x, e, o in zip(jobs, r, empty, other):
        print(f"{g} {v}: r with the 2 mm scans, median {np.nanmedian(x):.4f}, lowest {np.nanmin(x):.4f}; under {W.SAME_TISSUE}: {int(o.sum())}; no brain: {int(e.sum())}", flush=True)
    lacking = int(empty.any(0).sum())
    if other.mean() > MOST_BAD or lacking > MOST_BAD * len(rows):
        raise SystemExit(f"REFUSED: check 3: {int(other.sum())} of {other.size} cuts are other tissue, {lacking} people lack a region")
    files = {extra_file(cuts, g, v).name: sha(extra_file(cuts, g, v)) for g, v in jobs}
    note = {"rows": n, "sha256": digest, "keep_sha256": keep_sha, "files": files}
    (cuts / "SOURCE.json").write_text(json.dumps(note, indent=1))
    print(f"CUT AMIGO: {len(files)} files of {n} people; {int(other.sum())} of {other.size} cuts under {W.SAME_TISSUE}; {lacking} of {len(rows)} kept people lack a region", flush=True)


# --- training ---------------------------------------------------------------------------------------------------------


def pinned(warm):
    for path, want in ((W.__file__, WINDOW_SHA), (warm.__file__, TRAINER_SHA)):
        if sha(path, 12) != want:
            raise SystemExit(f"REFUSED: {path} is not {want}")


def with_extra(bank_class, extra, cuts, region):
    """window330's stand-in, whose boxes for the bank at `extra` come from this stage's files. They stay in the computer's
    memory (four regions of both banks would nearly fill a V100) and only a batch's rows go to the GPU; the values are the same."""
    import torch

    sides = tuple(s.stop - s.start for s in bank_class.box)

    class Bank(bank_class):
        def boxes(self, device):
            if self.key[0] != str(extra):
                return super().boxes(device)
            if self.key not in self.held:
                views = []
                for name, scans in zip(VIEWS, (self.t1, self.flair)):
                    x = np.load(extra_file(cuts, region, name))
                    if x.shape != (len(scans), *sides) or x.dtype != scans.dtype:
                        raise SystemExit(f"REFUSED: the extra cut of {region} {name} is {x.shape} {x.dtype}")
                    views.append(torch.from_numpy(x))
                self.held[self.key] = views
            return self.held[self.key]

        def images(self, indices, device):
            if self.key[0] != str(extra):
                return super().images(indices, device)
            rows = torch.as_tensor(np.asarray(indices), dtype=torch.long)
            x = torch.zeros(2 * len(rows), 1, *(self.edge,) * 3, device=device)
            x[(slice(None), 0, *self.place)] = torch.cat([view[rows] for view in self.boxes(device)]).to(device).float()
            return x

    return Bank


def check_extra(bank_class, root, root_2mm, kept, device):
    """Stage 330's gate M on 16 kept people of the extra bank: the windows hold the scans inside the region and zeros outside,
    and the region is the same tissue as in the 2 mm scans."""
    import torch

    same_people(root, root_2mm)
    bank, rows = bank_class(root, "train", "t1", None, False, real=True), kept[np.linspace(0, len(kept) - 1, 16).astype(int)][::-1].copy()
    windows, lowest, empty = bank.images(rows, device)[:, 0].cpu().numpy(), 1.0, 0
    small_box = tuple(slice((s.start - o) // 2, (s.stop - o) // 2) for s, o in zip(bank_class.box, W.OFFSETS))
    inside = bank_class.coarse[small_box]
    for v, name in enumerate(VIEWS):
        whole, small = (np.load(f"{r}/train_{name}.npy", mmap_mode="r") for r in (root, root_2mm))
        for k, row in enumerate(rows):
            want = np.zeros((bank_class.edge,) * 3, np.float32)
            want[bank_class.place] = np.where(bank_class.mask, whole[row], 0)[bank_class.box]
            if not np.array_equal(windows[v * len(rows) + k], want):
                raise SystemExit(f"REFUSED: gate M fails on the extra people's {name}")
            a, b = W.block_means(want[bank_class.place])[inside], np.asarray(small[row][small_box], dtype=np.float32)[inside]
            brain = b != 0
            if brain.sum() < 100:
                empty += 1
                continue
            lowest = min(lowest, float(np.corrcoef(a[brain], b[brain])[0, 1]))
    if empty > W.FEW or not lowest >= W.SAME_TISSUE:
        raise SystemExit(f"REFUSED: gate M on the extra people: lowest r {lowest:.3f}, {empty} scans without the region")
    torch.cuda.empty_cache()
    return len(rows), lowest, empty


def noted_digest(cuts, region, extra):
    """What stands in for warm.extra_digest: the cut job's (rows, digest), once this region's cut files match its note."""
    note = json.loads((Path(cuts) / "SOURCE.json").read_text())
    for v in VIEWS:
        path = extra_file(cuts, region, v)
        if sha(path) != note["files"][path.name]:
            raise SystemExit(f"REFUSED: {path.name} is not the file the cut job wrote")

    def digest(root, t1key, residual):
        if (str(root), t1key, residual) != (str(extra), "t1", False):
            raise SystemExit(f"REFUSED: the cut job noted no digest for {root} {t1key}")
        return note["rows"], note["sha256"]

    return digest


def train(region, cuts_330, cuts, root_2mm, extra_2mm, arguments):
    import torch
    import warm

    pinned(warm)
    bank, run = arguments[0], arguments[1]
    if region not in REGIONS or not W.named(run, ARM, region):
        raise SystemExit(f"REFUSED: {Path(run).name} is not named for {ARM} {region}")
    if ("_amigo_" in Path(run).name) != ("--extra-bank" in arguments) or ("--extra-bank" in arguments) != ("--extra-keep" in arguments):
        raise SystemExit("REFUSED: the run's name and its extra people do not agree")
    ae_arm = warm.ae_arm
    W.replace(warm, cuts_330, ARM, region)
    # stage 276's trainer also says whether the network has a fifth convolution, which stage 330's stand-in does not take
    warm.ae_arm = lambda model, model_seed, channels, _edge, units, five=False: ae_arm(model, model_seed, channels, W.WINDOW[COUNT], units, five)
    device = warm.pick_device()
    people, lowest, empty = W.check(warm.Bank, bank, root_2mm, "t1", device)
    extra_line = "no extra people"
    if "--extra-bank" in arguments:
        extra = arguments[arguments.index("--extra-bank") + 1]
        warm.Bank = with_extra(warm.Bank, extra, cuts, region)
        warm.extra_digest = noted_digest(cuts, region, extra)
        kept, _ = warm.kept_rows(arguments[arguments.index("--extra-keep") + 1], warm.extra_digest(extra, "t1", False)[0])
        extra_line = "on %d extra people (lowest r %.4f; %d empty)" % check_extra(warm.Bank, extra, extra_2mm, kept, device)
    print(f"arm {ARM} region {region}: {int(warm.Bank.mask.sum())} voxels in a window of {warm.Bank.edge}, 1 mm detail; gate M passes"
          f" on {people} people (lowest r with the 2 mm scans {lowest:.4f}; {empty} of their scans hold no brain there); {extra_line}", flush=True)
    sys.argv = [warm.__file__, *arguments]
    warm.main()
    if torch.cuda.is_available():
        print(f"GPU memory of this run: at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GB used, {torch.cuda.max_memory_reserved() / 2**30:.1f} GB held", flush=True)


def main():
    what, *a = sys.argv[1:]
    if what == "cut":
        return cut(*a)
    if what == "train":
        return train(*a[:5], a[5:])
    raise SystemExit(f"REFUSED: {what} is not cut or train")


if __name__ == "__main__":
    sys.exit(main())
