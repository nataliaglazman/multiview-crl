"""Stage 319 (rules: causal/stage319/NOTES.md): the recipe's trainer and export, fed pairs from a person's two visits.

Runs a checked trainer or export unchanged, with one thing replaced in training: the class the trainer reads scans
through (warm.Bank). Its stand-in serves the two-visit bank (visits319.py) from the GPU:
  S  T1 and FLAIR of the same visit
  F  T1 of one visit, FLAIR of the person's other visit
A training batch draws each person's T1 visit at random (the same draws in both arms) and holds 32 different people. Every
other reading is fixed: the validation people in both orders (all people in the first order, then all in the second), the
training people in the first order, and the neighbour lists from both scans of the first visit in both arms.

  python pair319.py train ARM VISITS BANK RUN cold STEPS EVERY ...   stage 301's warm.py first on PYTHONPATH; BANK is
                                                                     bank_n4_96, which gives the split
  python pair319.py export VISITS OUT_DIR RUN_FOLDER                 stage 228's export of the bank's people, then the
  python pair319.py untrained VISITS OUT_DIR RUN_FOLDER              same network and gauge on both visits of every
                                                                     person of VISITS (RUN_FOLDER.name + _visits.npz)

A run's name must hold _visits_S_ or _visits_F_, so its arm cannot be mistaken.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRAINER_SHA = "74919e5963e4"  # stage 301's warm.py
ARMS = ("S", "F")
VIEWS = ("t1", "flair")


class Visits:
    """The two-visit bank and its people by the split of the one-visit bank; scans go to the device on first use."""

    def __init__(self, root, bank):
        self.root = Path(root)
        with open(self.root / "people.csv", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.subjects = [r["subject"] for r in self.rows]
        if len(set(self.subjects)) != len(self.subjects):
            raise SystemExit("REFUSED: people.csv names a person twice")
        self.arrays = {(v, view): np.load(self.root / f"visit{v + 1}_{view}.npy", mmap_mode="r")
                       for v in range(2) for view in VIEWS}
        shapes = {a.shape for a in self.arrays.values()}
        if len(shapes) != 1 or next(iter(shapes))[0] != len(self.rows):
            raise SystemExit(f"REFUSED: scans of shapes {shapes} for {len(self.rows)} people")
        if not np.load(self.root / "done.npy").all():
            raise SystemExit("REFUSED: the two-visit bank is not finished")
        self.keep = np.load(self.root / "keep.npy")  # visits319.py check: people whose two visits line up
        if self.keep.dtype != bool or self.keep.shape != (len(self.rows),):
            raise SystemExit("REFUSED: keep.npy is not one mark per person")
        ids = {s: set(np.load(f"{bank}/{s}_ids.npy", allow_pickle=True).astype(str)) for s in ("train", "val", "test")}
        if ids["train"] & (ids["val"] | ids["test"]) or ids["val"] & ids["test"]:
            raise SystemExit("REFUSED: a person is in two splits of the bank")
        self.split = {s: np.array([i for i, p in enumerate(self.subjects) if p in ids[s] and self.keep[i]], dtype=int)
                      for s in ids}
        self.held = {}

    def on(self, device, people):
        """{(visit, view): scans of these people, float16 on the device}, kept for later calls."""
        key = (str(device), tuple(people))
        if key not in self.held:
            self.held[key] = {k: torch.from_numpy(np.asarray(a[people])).to(device) for k, a in self.arrays.items()}
        return self.held[key]


def visit_bank(base, visits, arm):
    """`base` (warm.Bank) serving the two visits of `visits` in the pairs of `arm`."""
    if arm not in ARMS:
        raise SystemExit(f"REFUSED: {arm} is not S or F")

    class VisitBank(base):
        tally = {"drawn": 0, "fixed": 0}

        def __init__(self, root, split, t1key, n=None, residual=False, real=False):
            if residual or not real or t1key != "t1":
                raise SystemExit("REFUSED: these runs read the scan alone, from a --real bank, with T1 key t1")
            self.people = visits.split[split]
            if not len(self.people):
                raise SystemExit(f"REFUSED: nobody of the {split} split has two visits")
            self.drawn = split == "train" and n is None  # the trainer's own training people
            orders = (0,) if split == "train" else (0, 1)
            self.table = [(k, first) for first in orders for k in range(len(self.people))]
            self.table = self.table[:n]
            self.t1, self.flair = visits.arrays[0, "t1"], visits.arrays[0, "flair"]
            self.residuals, self.vox, self.zc = (None, None), None, None
            self.n = len(self.table)

        def visit_pairs(self, indices, rng=None):
            """(person, T1's visit, FLAIR's visit) per row; T1 visits drawn from `rng` when it is given."""
            person = np.array([self.table[int(i)][0] for i in indices])
            if rng is not None:
                if len(set(person)) != len(person):
                    raise SystemExit("REFUSED: a training batch holds a person twice")
                first = rng.integers(0, 2, len(person)) if hasattr(rng, "integers") else rng.randint(0, 2, len(person))
            elif self.drawn:  # neighbour lists: both scans of the first visit, in both arms
                return person, np.zeros(len(person), int), np.zeros(len(person), int)
            else:
                first = np.array([self.table[int(i)][1] for i in indices])
            return person, first, first if arm == "S" else 1 - first

        def gather(self, person, first, second, device):
            held = visits.on(device, self.people)
            size = held[0, "t1"].shape[1:]
            x = torch.empty(2 * len(person), 1, *size, device=device, dtype=torch.float32)
            p = torch.as_tensor(person, device=device)
            for half, (visit, view) in enumerate(((first, "t1"), (second, "flair"))):
                v = torch.as_tensor(visit, device=device)
                block = slice(half * len(person), (half + 1) * len(person))
                for k in (0, 1):
                    at = (v == k).nonzero().squeeze(1)
                    if len(at):
                        x[block.start + at, 0] = held[k, view][p[at]].float()
            return x

        def images(self, indices, device):
            training = self.drawn and sys._getframe(1).f_code.co_name == "main"  # only the trainer's step draws
            VisitBank.tally["drawn" if training else "fixed"] += 1
            return self.gather(*self.visit_pairs(indices, np.random if training else None), device)

    return VisitBank


def check(bank_class, visits, arm, root, device):
    """Gate 2: the scans served are the bank's, from the visits this arm pairs; nobody is in two splits."""
    if set(visits.split["train"]) & set(visits.split["val"]):
        raise SystemExit("REFUSED: gate 2: a person is in both training and validation")
    rng = np.random.default_rng(319)
    seen = 0
    for split in ("train", "val"):
        bank = bank_class(root, split, "t1", None, False, real=True)
        rows = np.unique(np.linspace(0, len(bank) - 1, 8).astype(int))[::-1].copy()
        for draw in ([rng] if split == "train" else []) + [None]:
            person, first, second = bank.visit_pairs(rows, draw)
            same = first == second
            if draw is None and split == "train":
                wanted = same.all() and not first.any()  # neighbour lists
            else:
                wanted = same.all() if arm == "S" else not same.any()
            if not wanted:
                raise SystemExit(f"REFUSED: gate 2: {split} pairs are not arm {arm}'s")
            x = bank.gather(person, first, second, device).cpu().numpy()
            for j, (k, a, b) in enumerate(zip(person, first, second)):
                row = bank.people[k]
                for got, visit, view in ((x[j, 0], a, "t1"), (x[len(person) + j, 0], b, "flair")):
                    if not np.array_equal(got, np.asarray(visits.arrays[visit, view][row], np.float32)):
                        raise SystemExit(f"REFUSED: gate 2: {split} row {j} is not the bank's {view} of visit {visit + 1}")
            seen += len(person)
    n = 32
    for start in range(0, 2 * len(visits.split["val"]) - n + 1, n):  # the trainer's held-out loss batches
        bank = bank_class(root, "val", "t1", None, False, real=True)
        person = bank.visit_pairs(np.arange(start, start + n))[0]
        if len(set(person)) != n:
            raise SystemExit("REFUSED: gate 2: a held-out batch holds a person twice")
    return seen


def train(arm, visit_root, arguments):
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is {have}, not stage 301's {TRAINER_SHA}")
    bank, run = arguments[0], Path(arguments[1])
    if f"_visits_{arm}_" not in run.name:
        raise SystemExit(f"REFUSED: {run.name} is not named for arm {arm}")
    if "--cut-residual" not in arguments or "--real" not in arguments:
        raise SystemExit("REFUSED: these runs read the scan alone from real people (--cut-residual, --real)")
    visits = Visits(visit_root, bank)
    warm.Bank = visit_bank(warm.Bank, visits, arm)
    device = warm.pick_device()
    seen = check(warm.Bank, visits, arm, bank, device)
    n = {s: len(visits.split[s]) for s in ("train", "val")}
    print(f"arm {arm}: {n['train']} training people, {n['val']} validation people in both orders, two visits each, "
          f"{int((~visits.keep).sum())} people left out because their visits do not line up; "
          f"gate 2 passes on {seen} pairs", flush=True)
    seed = int(arguments[arguments.index("--seed") + 1])
    np.random.seed(319000 + seed)  # the visit draws; a resumed run's own state replaces it
    sys.argv = [warm.__file__, *arguments]
    status = warm.main()
    print(f"visits: {warm.Bank.tally['drawn']} batches drawn, {warm.Bank.tally['fixed']} fixed readings", flush=True)
    if not warm.Bank.tally["drawn"]:
        raise SystemExit("REFUSED: no training batch drew its visits: the trainer's step was not recognised")
    return status


def export(visit_root, out, run, trained):
    import code_audit
    import export228
    import warm

    if not warm.__file__.endswith("/stage228/warm.py") or code_audit.warm is not warm:
        raise SystemExit(f"REFUSED: the export needs stage 228's warm.py, got {warm.__file__}")
    run, out = Path(run), Path(out)
    if "_visits_" not in run.name or not export228.is_ae(run):
        raise SystemExit(f"REFUSED: {run} is not a run of this stage")
    code_audit.load_run = lambda folder, device, trained=True, wanted=trained: warm.load_ae_run(folder, device, wanted)
    import adni_width

    adni_width.export(out, [run])
    bank_codes = np.load(out / f"{run.name}.npz")
    device = warm.pick_device()
    report, model, pool, residual, step = code_audit.load_run(run, device)
    bank = report["args"]["bank"]
    visits = Visits(visit_root, bank)
    pool = warm.recalibrated_pool(model, pool, warm.Bank(bank, "train", "t1", None, residual, real=True), device)
    gauge = [g.running_mean if hasattr(g, "running_mean") else g.mean for g in pool.gauges]
    if not np.allclose(np.stack([m.double().cpu().numpy() for m in gauge]), bank_codes["gauge_recomputed_mean"],
                       rtol=1e-4, atol=1e-6):
        raise SystemExit("REFUSED: the second reading's gauge is not the export's")

    class Fixed(warm.Bank):  # one visit, both scans, every person of the two-visit bank
        def __init__(self, visit):
            self.visit, self.n = visit, len(visits.rows)
            self.residuals, self.vox, self.zc = (None, None), None, None

        def images(self, indices, where):
            rows = np.asarray(indices)
            x = np.concatenate([np.asarray(visits.arrays[self.visit, v][rows], np.float32) for v in VIEWS])
            return torch.from_numpy(x[:, None]).to(where)

    codes = [np.stack(warm.features(model, Fixed(v), device, pool=pool)["code"]).astype(np.float32) for v in (0, 1)]
    meta = {"run": run.name, "step": step, "trained": trained, "units": int(report["args"]["content_units"])}
    np.savez_compressed(out / f"{run.name}_visits.npz", code_visit1=codes[0], code_visit2=codes[1],
                        subjects=np.array(visits.subjects), meta=json.dumps(meta))
    print(f"VISITS {run.name} {codes[0].shape} step {step}", flush=True)


def main():
    what, *rest = sys.argv[1:]
    if what == "train":
        return train(rest[0], rest[1], rest[2:])
    if what in ("export", "untrained"):
        return export(rest[0], rest[1], rest[2], what == "export")
    raise SystemExit(f"REFUSED: {what} is not train, export or untrained")


if __name__ == "__main__":
    sys.exit(main())
