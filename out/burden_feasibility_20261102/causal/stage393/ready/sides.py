"""Left-right pilot (stage 393; rules: RULES.md): stage 330's F16 network for region g09, trained on BOTH sides of the brain.

  python sides.py cut CUTS BANK SPLIT VIEW                      once: the right side's boxes, from the scans flipped about the midline
  python sides.py numbers CUTS30 CUTS BANK OUT.json              the start check: brain voxels of the boxes, left against right (group numbers)
  python sides.py train ARM CUTS30 CUTS BANK_2MM BANK RUN cold STEPS EVERY ...    stage 301's warm.py first on PYTHONPATH
  python sides.py export CUTS30 CUTS OUT.npz RUN_FOLDER STEP    every person's four codes (T1, FLAIR; left, right) and its matching

ARM  usual       T1 of a side with FLAIR of the same side
     leftright   T1 of a side with FLAIR of the person's OTHER side
Left = g09 as it is (CUTS30, stage 330's boxes). Right = the flipped scan cut with g09's own mask, so both sides have one shape and one place.
One network per scan type reads both sides. The trainer is stage 301's, unchanged; what it reads scans through (warm.Bank) is replaced:
a training row is (person, side), rows 0..N-1 left and N..2N-1 right. Look-alikes are found within a side only, so a batch holds ONE side (its
anchor's, and anchors are shuffled over both) and nobody twice. A guard stops the run if a batch breaks this.
Held-out people: blocks of 32, all left then all right, so the held-out loss is over batches of one side too (the 256 of 275 people stage 330's was over).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for up in (HERE.parent / "stage330", Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage330")):
    if (up / "window330.py").exists():
        sys.path.append(str(up))
        break
import window330 as W  # noqa: E402

ARMS, REGION, ARM330, BATCH, EDGE = ("usual", "leftright"), "g09", "F16", 32, 192
ALIKE = 0.05  # how far the two sides' mean volumes may lie apart
MIRROR = 190  # the midline (x = 0 mm) is voxel 95 of the 1 mm bank: voxel j's mirror image is 190 - j


def flipped(scan):
    """The scan mirrored about the midline; voxel 191, beyond the head's box, stays where it is."""
    return np.roll(np.flip(scan, axis=0), -1, axis=0)


def side_file(cuts, split, view):
    return Path(cuts) / f"RIGHT_{REGION}_{split}_{view}.npy"


def cut(cuts, bank, split, view, chunk=16):
    scans = np.load(f"{bank}/{split}_{view}.npy", mmap_mode="r")
    _, mask = W.region_mask(16, REGION)
    if scans.shape[1:] != mask.shape or mask.shape[0] != EDGE:
        raise SystemExit(f"REFUSED: the scans are {scans.shape[1:]}, the region {mask.shape}")
    box = W.box_of(mask)
    inside, zero = mask[box], scans.dtype.type(0)
    across = slice(MIRROR - box[0].stop + 1, MIRROR - box[0].start + 1)
    if across.start < 0:
        raise SystemExit("REFUSED: the mirrored region leaves the scan")
    Path(cuts).mkdir(parents=True, exist_ok=True)
    path = side_file(cuts, split, view)
    part = path.with_name(path.name + ".part")
    out = np.lib.format.open_memmap(part, "w+", scans.dtype, (len(scans), *inside.shape))
    for a in range(0, len(scans), chunk):
        block = np.array(scans[(slice(a, a + chunk), across, *box[1:])])[:, ::-1]
        out[a : a + chunk] = np.where(inside, block, zero)
    out.flush()
    os.replace(part, path)
    print(f"CUT right {split} {view}: {len(scans)} scans of {inside.shape}", flush=True)


def numbers(cuts30, cuts, bank, out):
    """Refuses boxes that are empty, or a right side whose mean volume is more than ALIKE away from the left's, in any split and scan type."""
    found, bad = {}, []
    for split in ("train", "val", "test"):
        n = len(np.load(f"{bank}/{split}_ids.npy", allow_pickle=True))
        for view in ("t1", "flair"):
            x = [np.load(f, mmap_mode="r") for f in (W.cut_file(cuts30, 16, REGION, split, view), side_file(cuts, split, view))]
            if any(len(v) != n for v in x) or x[0].shape != x[1].shape:
                raise SystemExit(f"REFUSED: the boxes of {split} {view} are {[v.shape for v in x]} for {n} people")
            full = [np.array([np.count_nonzero(v[i]) for i in range(n)]) for v in x]
            finite = all(np.isfinite(v[i]).all() for v in x for i in range(n))
            ratio = float(full[1].mean() / full[0].mean())
            found[f"{split} {view}"] = {"people": n, "mean voxels left": round(float(full[0].mean())), "mean voxels right": round(float(full[1].mean())), "right / left": round(ratio, 4),
                                        "empty": int(sum((f == 0).sum() for f in full)), "smallest, share of the mean": round(float(min((f / f.mean()).min() for f in full)), 3), "finite": bool(finite)}
            if abs(ratio - 1) > ALIKE or found[f"{split} {view}"]["empty"] or not finite:
                bad.append(f"{split} {view}")
    Path(out).write_text(json.dumps(found, indent=1))
    print(json.dumps(found))
    if bad:
        raise SystemExit(f"REFUSED: the boxes of {', '.join(bad)}")
    print("NUMBERS PASS", flush=True)


# --- the bank and the batches -----------------------------------------------------------------------------------------


def side_bank(window, cuts, arm, both=True):
    """`window` (stage 330's stand-in for warm.Bank, region g09) with a row per person and side. both=False: the left side alone, which is stage
    330's own training (for the tests only)."""
    import torch

    if arm not in ARMS or (arm == "leftright" and not both):
        raise SystemExit(f"REFUSED: {arm} is not one of {', '.join(ARMS)}")

    class SideBank(window):
        sides = {}  # (root, split, T1 key) -> [T1, FLAIR], each 2N boxes

        def __init__(self, root, split, t1key, n=None, residual=False, real=False):
            super().__init__(root, split, t1key, None, residual, real)
            self.people = self.n
            if split == "train" and n is None:
                self.rows = np.arange(self.people * (2 if both else 1))
            else:  # evaluations: whole batches of one side
                m = min(self.people, self.people if n is None else n // (2 if both else 1)) // BATCH * BATCH
                if m < BATCH:
                    raise SystemExit(f"REFUSED: fewer than {BATCH} people to evaluate on")
                self.rows = np.concatenate([np.arange(m), self.people + np.arange(m)]) if both else np.arange(m)
            self.n = len(self.rows)

        def boxes(self):
            """In the computer's memory: four networks with both sides on the GPU would nearly fill a V100. Only a batch's rows go there."""
            key = self.key
            if key not in self.sides:
                left, views = [np.load(W.cut_file(cuts[0], 16, REGION, self.key[1], v), mmap_mode="r") for v in (self.key[2], "flair")], []
                for name, x in zip((self.key[2], "flair"), left):
                    wanted = (self.people, *(s.stop - s.start for s in self.box))
                    parts = [x] + ([np.load(side_file(cuts[1], self.key[1], name), mmap_mode="r")] if both else [])
                    if any(p.shape != wanted or p.dtype != self.t1.dtype for p in parts):
                        raise SystemExit(f"REFUSED: the boxes of {self.key[1]} {name} are {[(p.shape, p.dtype) for p in parts]}, wanted {wanted}")
                    views.append(torch.cat([torch.from_numpy(np.array(p)) for p in parts]))
                self.sides[key] = views
            return self.sides[key]

        def partner(self, rows):
            """The row whose FLAIR goes with the T1 of each row."""
            return rows if arm == "usual" else (rows + self.people) % (2 * self.people)

        def images(self, indices, device):
            rows = self.rows[np.asarray(indices)]
            x = torch.zeros(2 * len(rows), 1, self.edge, self.edge, self.edge, device=device)
            t1, flair = self.boxes()
            put = lambda r: torch.as_tensor(r, dtype=torch.long)
            x[(slice(None), 0, *self.place)] = torch.cat([t1[put(rows)], flair[put(self.partner(rows))]]).to(device).float()
            return x

    return SideBank


def one_side(batch, people):
    """Refuse a training batch that mixes sides or holds a person twice."""
    batch = np.asarray(batch)
    if len(np.unique(batch // people)) != 1 or len(np.unique(batch % people)) != len(batch):
        raise SystemExit("REFUSED: a batch mixes the sides or holds a person twice")


def batches_within_sides(cb, people, sides=2):
    """Put look-alikes within a side, and the guard, in place of data.cluster_batches' two functions the trainer calls."""
    nearest, sampler, tally = cb.nearest_neighbours, cb.NeighbourhoodBatchSampler, [0, 0]

    def within(features, count):
        if len(features) != sides * people:
            raise SystemExit(f"REFUSED: look-alikes asked among {len(features)} rows, not {sides * people}")
        return np.concatenate([nearest(features[s * people : (s + 1) * people], count) + s * people for s in range(sides)])

    class Guarded(sampler):
        def __iter__(self):
            for batch in super().__iter__():
                one_side(batch, people)
                tally[batch[0] // people] += 1
                yield batch

    cb.nearest_neighbours, cb.NeighbourhoodBatchSampler = within, Guarded
    return tally


def check_right(bank_class, root):
    """On 8 people of each split: the right side's window is the flipped scan inside the region and zero outside it."""
    _, mask = W.region_mask(16, REGION)
    for split in ("train", "val"):
        bank = bank_class(root, split, "t1", None, False, real=True)
        picks = np.unique(np.linspace(0, bank.people - 1, 8).astype(int))
        for v, name in enumerate(("t1", "flair")):
            whole, held = np.load(f"{root}/{split}_{name}.npy", mmap_mode="r"), bank.boxes()[v]
            for i in picks:
                want = np.where(mask, flipped(np.asarray(whole[i])), 0)
                if not np.array_equal(held[bank.people + i].numpy(), want[bank.box]) or np.count_nonzero(want) != np.count_nonzero(want[bank.box]):
                    raise SystemExit(f"REFUSED: the right side of {split} {name} is not the flipped scan")
    return 2 * len(picks)


# --- training and export ----------------------------------------------------------------------------------------------


def named(run, arm):
    return f"_{ARM330}_{REGION}_sides_{arm}_" in Path(run).name


def train(arm, cuts30, cuts, root_2mm, arguments, both=True):
    import hashlib

    import warm

    import data.cluster_batches as cb

    if hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12] != W.TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is not stage 301's trainer")
    bank, run = arguments[0], arguments[1]
    if both and not named(run, arm):
        raise SystemExit(f"REFUSED: {Path(run).name} is not named for {arm}")
    if arguments[arguments.index("--t1key") + 1] != "t1" or "--code-batches" not in arguments:
        raise SystemExit("REFUSED: this pilot reads T1 key t1 in look-alike batches")
    W.replace(warm, cuts30, ARM330, REGION)
    device = warm.pick_device()
    people, lowest, empty = W.check(warm.Bank, bank, root_2mm, "t1", device)
    warm.Bank.held.clear()
    warm.Bank = side_bank(warm.Bank, (cuts30, cuts), arm, both)
    right = check_right(warm.Bank, bank) if both else 0
    last_step = warm.cut_residual_channel

    def noted(model):
        """The trainer's last building step; a fingerprint of the weights it starts from goes into the log."""
        last_step(model)
        sha = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        print(f"start weights {sha[:16]}", flush=True)

    warm.cut_residual_channel = noted
    n = len(np.load(f"{bank}/train_ids.npy", allow_pickle=True))
    tally = batches_within_sides(cb, n, 2 if both else 1)
    print(f"arm {ARM330} region {REGION} sides {arm}: {int(warm.Bank.mask.sum())} voxels a side; gate M passes on {people} people (lowest r with the 2 mm"
          f" scans {lowest:.4f}; {empty} hold no brain there); the right side is the flipped scan on {right} people; {n} people, {'two sides' if both else 'one side'}", flush=True)
    sys.argv = [warm.__file__, *arguments]
    status = warm.main()
    print(f"batches of this start (with those drawn again after a stop): left {tally[0]}, right {tally[1]}", flush=True)
    return status


def match(a, b):
    """The person's own partner is the nearest of all people, both ways (chance 1 / people)."""
    import warm

    return warm.cross_view_top1(a, b)["mean"]


def export(cuts30, cuts, out, run, step):
    """codes: code_SPLIT (2 scan types, people, 64): 32 numbers of the left side, then 32 of the right. Aggregates (matching) in the metadata."""
    import torch
    import warm

    W.replace(warm, cuts30, ARM330, REGION)
    warm.Bank = side_bank(warm.Bank, (cuts30, cuts), "usual")
    device, run, step = warm.pick_device(), Path(run), int(step)
    report = json.loads((run / "report.json").read_text())
    arm = next(a for a in ARMS if named(run, a))
    root = report["args"]["bank"]
    torch.manual_seed(0)
    model = warm.T.build_encoder(warm.run_args())
    pool = warm.ae_arm(model, 0, 1, EDGE, int(report["args"]["content_units"]))
    state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
    if state["step"] != step:
        raise SystemExit(f"REFUSED: the checkpoint says step {state['step']}")
    model.load_state_dict(state["model"])
    pool.load_state_dict(state["pool"])
    model, pool = model.to(device).eval(), pool.to(device).eval()
    arrays, found = {}, {}
    for split in ("train", "val", "test"):
        bank = warm.Bank(root, split, "t1", None, False, True)
        bank.rows = np.arange(2 * bank.people)
        bank.n = len(bank.rows)
        with torch.no_grad():
            t1, flair = warm.features(model, bank, device, pool=pool)["code"]
        n = bank.people
        arrays[f"code_{split}"] = np.stack([np.concatenate([c[:n], c[n:]], 1) for c in (t1, flair)]).astype(np.float32)
        arrays[f"ids_{split}"] = np.load(f"{root}/{split}_ids.npy", allow_pickle=True).astype(str)
        side = {"T1 left": t1[:n], "T1 right": t1[n:], "FLAIR left": flair[:n], "FLAIR right": flair[n:]}
        found[split] = {"people": n, **{f"{a} with {b}": match(side[a], side[b]) for a, b in (
            ("T1 left", "FLAIR left"), ("T1 right", "FLAIR right"), ("T1 left", "FLAIR right"), ("T1 right", "FLAIR left"), ("T1 left", "T1 right"), ("FLAIR left", "FLAIR right"))}}
        bank.sides.clear()
    if any(not np.isfinite(v).all() for k, v in arrays.items() if k[:4] == "code"):
        raise SystemExit("REFUSED: a code is not finite")
    meta = {"run": str(run), "step": step, "arm": arm, "bank": str(root).rstrip("/"), "seed": report["args"]["seed"], "parts": [32, 32], "match": found}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".{out.name}.{os.getpid()}.npz")
    np.savez(part, **arrays, meta=json.dumps(meta))
    os.replace(part, out)
    print(f"EXPORT {out.name} step {step}; own partner found, new people (val):", json.dumps({k: round(v, 3) for k, v in found["val"].items()}), flush=True)


def main():
    what, *a = sys.argv[1:]
    if what == "cut":
        return cut(*a)
    if what == "numbers":
        return numbers(*a)
    if what == "train":
        return train(*a[:4], a[4:])
    if what == "export":
        return export(*a)
    raise SystemExit(f"REFUSED: {what} is not cut, numbers, train or export")


if __name__ == "__main__":
    sys.exit(main())
