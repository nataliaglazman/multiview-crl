"""Stage 382 (rules: NOTES.md): can the network tell apart people who differ only inside one small cube? People it was never trained on; described only, no word.

  python match382.py OUT.json BANK SWAP_RUN PLAIN_RUN PLAIN_CODES.npz [--batches 400]        (this stage's folder first on PYTHONPATH, then stage 305)

Batches as in training: a person and the 31 nearest of the new people (validation and test together), by the plain partner's code at its last step, so both networks see the very same scans. Rows 17 to 32 are swapped
as in training, then T1 and FLAIR are shifted and turned apart as in training. Each unit is standardized within the batch, as the loss does. Right match: among the 4 rows of a group, a T1 code is most like its own
FLAIR code (and the other way round); chance 1 in 4. Fixed random numbers. Group results only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import cubes382 as K
import region305 as R
import warm

BATCH, SEED = 32, 382


class NewPeople:
    """The validation and test people of a bank as one, their scans kept on the device."""

    def __init__(self, base, root):
        self.banks = [base(root, split, "t1", None, False, real=True) for split in ("val", "test")]
        self.first = len(self.banks[0])

    def __len__(self):
        return sum(map(len, self.banks))

    def images(self, rows, device):
        views = [torch.cat([bank.boxes(device)[v] for bank in self.banks]) for v in range(2)] if not hasattr(self, "views") else self.views
        self.views = views
        at = torch.as_tensor(np.asarray(rows), dtype=torch.long, device=device)
        return torch.cat([v[at] for v in views])[:, None].float()


def hits(code, groups):
    """For each group: how many of its 4 T1 rows find their own FLAIR row, and of its 4 FLAIR rows their own T1 row (0 to 8)."""
    pair = warm.T.standardize_contrastive_code(torch.stack(code.chunk(2)))
    pair = torch.nn.functional.normalize(pair, dim=-1)
    out, first, own = [], pair.shape[1] - K.GROUPS * K.DONORS, torch.arange(K.DONORS, device=pair.device)
    for g in range(groups):
        rows = slice(first + g * K.DONORS, first + (g + 1) * K.DONORS)
        s = pair[0, rows] @ pair[1, rows].T
        out.append(int((s.argmax(1) == own).sum() + (s.argmax(0) == own).sum()))
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for name in ("out", "bank", "swap", "plain", "codes"):
        p.add_argument(name, type=Path)
    p.add_argument("--batches", type=int, default=400)
    a = p.parse_args()
    device = warm.pick_device()
    shape = np.load(a.bank / "train_t1.npy", mmap_mode="r").shape[1:]
    base = R.region_bank(warm.Bank, np.ones(shape, bool))
    train = base(a.bank, "train", "t1", None, False, real=True)
    places = K.corners(K.brain_counts(train, device), len(train))  # as in training: where the training people have brain
    people = NewPeople(base, a.bank)
    with np.load(a.codes) as d:
        codes = np.concatenate([np.concatenate([d["code_val"][v], d["code_test"][v]]) for v in range(2)], 1)
        names = np.concatenate([d["ids_val"], d["ids_test"]]).astype(str)
    there = np.concatenate([np.load(a.bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("val", "test")])
    if not np.array_equal(names, there) or len(codes) != len(people):
        raise SystemExit("REFUSED: the codes hold other people than the scans")
    sampler = warm.cb.NeighbourhoodBatchSampler(warm.cb.nearest_neighbours(codes, BATCH - 1), BATCH, SEED, 0.0)
    nets = {}
    for name, run in (("swap", a.swap), ("plain", a.plain)):
        report, model, pool, _, step = warm.load_ae_run(run, device)
        if str(step) != report["args"]["steps"] or (report["args"].get("cube_swap") == "True") != (name == "swap"):
            raise SystemExit(f"REFUSED: {run} is not the finished {name} run")
        nets[name] = model, pool, float(report["args"]["jitter"]), float(report["args"]["rotate"])
    (_, _, shift, turn), cube, moves, got = nets["swap"], np.random.default_rng(SEED), np.random.default_rng(SEED + 1), {k: {s: [] for s in K.SIDES} for k in nets}
    done = 0
    while done < a.batches:
        for rows in sampler:
            rows = np.asarray(rows)
            x, sides = K.swapped(people.images(rows, device), rows, people, places, cube, device)
            x = warm.jitter(x, shift, turn, moves)
            for name, (model, pool, *_rest) in nets.items():
                code = pool(model._encode(x, 2, None))[:, : pool.units]
                for side, n in zip(sides, hits(code, K.GROUPS)):
                    got[name][side].append(n)
            done += 1
            if done == a.batches:
                break
    share = lambda x: float(np.mean(x)) / (2 * K.DONORS)
    out = {"people": len(people), "batches": done, "chance": 1 / K.DONORS,
           "share": {k: {**{str(s): share(v[s]) for s in K.SIDES}, "all": share(sum(v.values(), []))} for k, v in got.items()}, "groups": {str(s): len(got["swap"][s]) for s in K.SIDES}}
    a.out.write_text(json.dumps(out))
    print(f"matching of swapped cubes counted in {done} batches of new people", flush=True)


if __name__ == "__main__":
    main()
