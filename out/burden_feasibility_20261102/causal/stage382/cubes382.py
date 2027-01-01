"""Stage 382 (rules: NOTES.md): half of a batch becomes people who differ only inside one small cube, the same cube in T1 and FLAIR."""

import numpy as np

SIDES = (8, 12, 16, 24)  # voxels of 2 mm: 16, 24, 32 and 48 mm
GROUPS, DONORS = 4, 4  # 16 of the 32 people of a batch
FILL = 0.75  # a cube may only lie where this share of it is brain, averaged over the training people


def brain_counts(bank, device, step=32):
    """How many of the bank's people have a T1 voxel that is not 0, at every voxel (whole numbers, so every machine finds the same places)."""
    total = 0
    for start in range(0, len(bank), step):
        rows = np.arange(start, min(start + step, len(bank)))
        total = total + (bank.images(rows, device)[: len(rows), 0] != 0).sum(0)
    return total.cpu().numpy().astype(np.int64)


def corners(counts, people):
    """{side: every allowed corner}, in the scan's order. ``counts`` (D, H, W) from brain_counts, ``people`` how many were counted."""
    if people < 1 or counts.min() < 0 or counts.max() > people:
        raise ValueError("these are not counts of that many people")
    total = np.zeros([n + 1 for n in counts.shape], np.int64)
    total[1:, 1:, 1:] = counts.cumsum(0).cumsum(1).cumsum(2)
    found = {}
    for s in SIDES:
        inside = total
        for axis in range(3):
            inside = np.diff(np.stack([np.take(inside, np.arange(inside.shape[axis] - s), axis), np.take(inside, np.arange(s, inside.shape[axis]), axis)]), axis=0)[0]
        found[s] = np.argwhere(inside >= FILL * people * s**3)
    empty = [s for s, c in found.items() if not len(c)]
    if empty:
        raise SystemExit(f"REFUSED: no place for a cube of {empty} voxels")
    return found


def draw(places, rng):
    side = SIDES[rng.integers(len(SIDES))]
    at = places[side][rng.integers(len(places[side]))]
    return side, tuple(slice(int(a), int(a) + side) for a in at)


def plan(indices, people, places, rng):
    """The 16 donors (rows of the bank, none of them in the batch) and each group's (side, cube)."""
    outside = np.setdiff1d(np.arange(people), np.asarray(indices))
    return rng.choice(outside, GROUPS * DONORS, replace=False), [draw(places, rng) for _ in range(GROUPS)]


def swapped(x, indices, bank, places, rng, device):
    """``x`` (2B, 1, D, H, W): T1 of B people, then their FLAIR. The first B - 16 stay. The last 16 become 4 groups of 4: one person of the
    batch, one cube, 4 donors from outside the batch. Returns the scans and each group's cube side."""
    people, rows = len(x) // 2, GROUPS * DONORS
    first = people - rows
    if first < 0:
        raise ValueError(f"a batch of {people} has no room for {rows} swapped people")
    donors, groups = plan(indices, len(bank), places, rng)
    given, out = bank.images(donors, device), x.clone()
    for g, (_, cube) in enumerate(groups):
        for d in range(DONORS):
            row = g * DONORS + d
            for view in range(2):
                scan = x[view * people + first + g].clone()
                scan[(slice(None), *cube)] = given[view * rows + row][(slice(None), *cube)]
                out[view * people + first + row] = scan
    return out, [side for side, _ in groups]
