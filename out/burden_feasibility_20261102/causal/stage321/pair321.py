"""Stage 321, step 2 (rules: NOTES.md): stage 301's trainer, unchanged, fed pairs from a person's two visits.

Two names the trainer looks up are replaced; its code is not:
  warm.Bank                       for the training people it also holds the second visits (visit321.py)
  cb.NeighbourhoodBatchSampler    gives the trainer's own batches, and draws for each person the visit the T1 is from
Arm S pairs that T1 with the FLAIR of the same visit, arm F with the FLAIR of the other visit. The visit draws have their
own random stream, so both arms draw the same visits and every other draw is the plain recipe's. All else the trainer
reads (neighbour lists, the prediction term's starting statistics, the test people) is the first visits, in both arms.

A person p of N has index p for both first scans, and N x (1 + v) + p in a training batch, v being the T1's visit (0, 1).

  python pair321.py ARM SIZE VISITS BANK RUN cold STEPS EVERY ...   the trainer's own arguments from BANK on; ARM S or F,
                                                                   SIZE r90, r60, r30 or r00, VISITS the folder of all sizes

RUN's name must hold _visits_ARM_SIZE_, so a run cannot be mistaken for another.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

TRAINER_SHA = "74919e5963e4"  # stage 301's warm.py
ARMS = ("S", "F")
SIZES = {"r90": 0.9, "r60": 0.6, "r30": 0.3, "r00": 0.0}
LR, LASTING = 7, [0, 1, 2, 5, 6]  # columns of the latents; lr has no cause, so it is its own part
OFF_TARGET = 0.05
NEEDS = ("--residual", "--code-batches")
OTHER_BATCHES = ("--uniform", "--queue", "--supervise", "--remainder-units", "--predict-batches", "--harmonic-weight", "--real")


def refuse(why):
    raise SystemExit(f"REFUSED: {why}")


def visit_bank(base, second_root, arm):
    """`base` (warm.Bank), whose training people also have the visit in `second_root`, paired as `arm` says."""
    if arm not in ARMS:
        refuse(f"arm {arm} is not S or F")

    class VisitBank(base):
        tally = {"batches": 0, "first": 0, "people": 0}

        def __init__(self, root, split, t1key, n=None, residual=False, real=False):
            super().__init__(root, split, t1key, n, residual, real)
            self.visits = None
            if split != "train":
                return
            other = base(second_root, "train", t1key, n, residual, real)
            if len(other) != len(self) or other.t1.shape != self.t1.shape:
                refuse(f"{len(other)} second visits for {len(self)} first visits")
            self.visits = [((b.t1, b.residuals[0]), (b.flair, b.residuals[1])) for b in (self, other)]

        def pairs(self, indices):
            """(person, the T1's visit, the FLAIR's visit) for each row."""
            indices, n = np.asarray(indices), len(self)
            if self.visits is None or (indices < n).all():
                return indices, np.zeros(len(indices), int), np.zeros(len(indices), int)
            visit, person = np.divmod(indices - n, n)
            if not np.isin(visit, (0, 1)).all():
                refuse("a batch mixes training draws with plain indices")
            if len(set(person.tolist())) != len(person):
                refuse("a training batch holds a person twice")
            return person, visit, visit if arm == "S" else 1 - visit

        def images(self, indices, device):
            person, first, second = self.pairs(indices)
            if self.visits is None or (np.asarray(indices) < len(self)).all():
                return super().images(person, device)
            VisitBank.tally["batches"] += 1
            VisitBank.tally["first"] += int((first == 0).sum())
            VisitBank.tally["people"] += len(person)
            views = []
            for view, visit in enumerate((first, second)):
                channels = []
                for channel in range(2):  # the scan and its residual
                    out = None
                    for v in (0, 1):
                        source = self.visits[v][view][channel]
                        if source is None:
                            continue
                        rows = np.flatnonzero(visit == v)
                        rows = rows[np.argsort(person[rows])]
                        if out is None:
                            out = np.empty((len(person), *source.shape[1:]), np.float32)
                        if len(rows):
                            out[rows] = source[person[rows]]
                    if out is not None:
                        channels.append(out)
                views.append(np.stack(channels, 1))
            return torch.from_numpy(np.concatenate(views)).to(device)

    return VisitBank


def visit_sampler(base):
    """The trainer's batch sampler with the visit of each person's T1 drawn beside it, from a stream of its own. A resumed
    run builds the sampler again from the same seed and draws the batches it had given, so it gets the same visits."""

    class VisitSampler(base):
        def __init__(self, neighbours, batch_size, seed, balance=0.0):
            super().__init__(neighbours, batch_size, seed, balance)
            self._visit_draws = np.random.default_rng([321, int(seed)])

        def __iter__(self):
            n = len(self.neighbours)
            for batch in super().__iter__():
                visit = self._visit_draws.integers(0, 2, len(batch))
                yield [n * (1 + int(v)) + int(p) for p, v in zip(batch, visit)]

    return VisitSampler


def check(bank_class, sampler_class, arm, size, root, second_root, t1key):
    """Gate 2: the second visits are this size's, a training batch is the files' scans of the visits this arm pairs, and
    everything else is first visits."""
    first_z, second_z = (np.load(f"{r}/train_zc.npy") for r in (root, second_root))
    if first_z.shape != second_z.shape or not np.array_equal(first_z[:, LASTING], second_z[:, LASTING]):
        refuse("gate 2: the lasting factors differ between the visits")
    got = float(np.corrcoef(first_z[:, LR], second_z[:, LR])[0, 1])
    if abs(got - SIZES[size]) > OFF_TARGET:
        refuse(f"gate 2: lr correlates {got:.3f} between visits, not {SIZES[size]} ({size})")
    files = {(v, key): np.load(f"{r}/train_{key}.npy", mmap_mode="r") for v, r in enumerate((root, second_root))
             for key in (t1key, f"{t1key}_res", "flair", "flair_res")}
    bank = bank_class(root, "train", t1key, residual=True)
    n = len(bank)
    rng = np.random.default_rng(321)
    ring = (np.arange(n)[:, None] + np.arange(1, 32)) % n  # any neighbour lists do for this check
    batch = np.asarray(next(iter(sampler_class(ring, 32, 5))))
    person, visit = (batch - n) % n, (batch - n) // n
    if len(set(person.tolist())) != 32 or not {0, 1} == set(visit.tolist()):
        refuse("gate 2: a training batch does not hold 32 people at both visits")
    plain = rng.choice(n, 8, replace=False)
    for indices, who, t1, flair in ((batch, person, visit, visit if arm == "S" else 1 - visit),
                                    (plain, plain, np.zeros(8, int), np.zeros(8, int))):
        x = bank.images(indices, "cpu").numpy()
        if x.shape[:2] != (2 * len(who), 2):
            refuse(f"gate 2: a batch of shape {x.shape}")
        for j, p in enumerate(who):
            for row, v, key in ((j, t1[j], t1key), (len(who) + j, flair[j], "flair")):
                for channel, name in enumerate((key, f"{key}_res")):
                    if not np.array_equal(x[row, channel], np.asarray(files[v, name][p], np.float32)):
                        refuse(f"gate 2: row {row} is not the file's {name} of person {p}, visit {v + 1}")
    bank_class.tally.update(batches=0, first=0, people=0)
    return got


def train(arm, size, visits, arguments):
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != TRAINER_SHA:
        refuse(f"{warm.__file__} is {have}, not stage 301's {TRAINER_SHA}")
    if arm not in ARMS or size not in SIZES:
        refuse(f"{arm} {size} is not an arm and a size")
    bank, run = arguments[0], Path(arguments[1])
    if f"_visits_{arm}_{size}_" not in run.name:
        refuse(f"{run.name} is not named for arm {arm} at size {size}")
    for flag in NEEDS:
        if flag not in arguments:
            refuse(f"the recipe needs {flag}")
    for flag in OTHER_BATCHES:
        if flag in arguments:
            refuse(f"{flag} would train on batches this wrapper does not pair")
    second = f"{visits}/{size}"
    warm.Bank = visit_bank(warm.Bank, second, arm)
    warm.cb.NeighbourhoodBatchSampler = visit_sampler(warm.cb.NeighbourhoodBatchSampler)
    got = check(warm.Bank, warm.cb.NeighbourhoodBatchSampler, arm, size, bank, second,
                arguments[arguments.index("--t1key") + 1])
    latents = hashlib.sha256(Path(second, "train_zc.npy").read_bytes()).hexdigest()[:12]
    print(f"arm {arm}, size {size}: T1 of one visit with the FLAIR of the {'same' if arm == 'S' else 'other'} visit; lr "
          f"correlates {got:.3f} between visits; second visits' latents {latents}; gate 2 passes", flush=True)
    sys.argv = [warm.__file__, *arguments]
    status = warm.main()
    drawn = warm.Bank.tally
    if drawn["batches"]:
        print(f"visits: {drawn['batches']} batches in this start, {drawn['first'] / drawn['people']:.3f} of the T1s from "
              "the first visit", flush=True)
    return status


if __name__ == "__main__":
    if len(sys.argv) < 8:
        sys.exit(__doc__)
    sys.exit(train(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]))
