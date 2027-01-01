"""Tests of sides.py on made-up scans, CPU only.  python test_sides.py WORK   (WORK: a folder made by stage 330's standin330.py 40 34 34)"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(C / "stage301")]
import warm  # noqa: E402
import sides as S  # noqa: E402
import window330 as W  # noqa: E402

import data.cluster_batches as cb  # noqa: E402

work = Path(sys.argv[1])
fine, small, c30, cr = (str(work / x) for x in ("bank_n4_192", "bank_n4_96", "boxes330", "right"))
done = lambda text: print("ok  ", text, flush=True)

# 1. the flip
r = np.random.default_rng(0)
x = r.normal(size=(192, 5, 4))
f = S.flipped(x)
assert all(np.array_equal(f[j], x[190 - j]) for j in range(191)) and np.array_equal(f[95], x[95]) and np.array_equal(S.flipped(f), x)
done("flip: voxel j goes to 190 - j, the midline stays, twice gives the scan back")
W.MAPS = {16: W.MAPS[16]}
for s in ("train", "val", "test"):
    for v in ("t1", "flair"):
        if not S.side_file(cr, s, v).exists():
            S.cut(cr, fine, s, v)
_, mask = W.region_mask(16, "g09")
box = W.box_of(mask)
for s in ("train", "val", "test"):
    for v in ("t1", "flair"):
        whole, left, right = np.load(f"{fine}/{s}_{v}.npy", mmap_mode="r"), np.load(W.cut_file(c30, 16, "g09", s, v)), np.load(S.side_file(cr, s, v))
        for i in (0, len(whole) - 1):
            assert np.array_equal(right[i], np.where(mask, S.flipped(np.asarray(whole[i])), 0)[box]) and np.array_equal(left[i], np.where(mask, whole[i], 0)[box])
done("cut: the right boxes are the flipped scans inside g09's mask, the left ones stage 330's")

# 2. rows and partners
base, start = warm.Bank, warm.ae_arm
W.replace(warm, c30, "F16", "g09")
window = warm.Bank
plain = window(fine, "train", "t1", None, False, True)
banks = {a: S.side_bank(window, (c30, cr), a) for a in S.ARMS}
u, l = (banks[a](fine, "train", "t1", None, False, True) for a in S.ARMS)
n = len(plain)
assert len(u) == len(l) == 2 * n
rows = np.array([3, 0, n - 1, 17])
pu, pl, pr, today = u.images(rows, "cpu"), l.images(rows, "cpu"), l.images(rows + n, "cpu"), plain.images(rows, "cpu")
right_usual = u.images(rows + n, "cpu")
assert torch.equal(pu, today)
done("usual arm, left rows: exactly the images today's trainer gets")
assert torch.equal(pl[:4], pu[:4]) and torch.equal(pl[4:], right_usual[4:]) and torch.equal(pr[:4], right_usual[:4]) and torch.equal(pr[4:], pu[4:])
flair = np.load(f"{fine}/train_flair.npy", mmap_mode="r")
at = tuple(slice(p.start, p.stop) for p in l.place)
assert all(np.array_equal(pl[4 + k, 0][at].numpy(), np.where(mask, S.flipped(np.asarray(flair[i])), 0)[box].astype(np.float32)) for k, i in enumerate(rows))
done("left-right arm: T1 of a side comes with the SAME person's FLAIR of the other side, from the scans themselves")

# 3. held-out rows
for a in S.ARMS:
    v = banks[a](fine, "val", "t1", 1000, False, True)
    seen = banks[a](fine, "train", "t1", len(v), False, True)
    assert len(v) == 64 and all(len(np.unique(b.rows[k : k + 32] // b.people)) == 1 and len(np.unique(b.rows[k : k + 32] % b.people)) == 32 for b in (v, seen) for k in (0, 32))
done("held-out loss: every block of 32 holds one side and 32 different people")

# 4. batches
near, samp = cb.nearest_neighbours, cb.NeighbourhoodBatchSampler
people = 200
tally = S.batches_within_sides(cb, people)
code = r.normal(size=(2 * people, 8))
nb = cb.nearest_neighbours(code, 40)
assert np.array_equal(nb[:people], near(code[:people], 40)) and np.array_equal(nb[people:], near(code[people:], 40) + people)
it, count = cb.NeighbourhoodBatchSampler(nb, 32, 1, 0.0), 0
for _ in range(100):
    for b in it:
        b = np.asarray(b); count += 1
        assert len(set(b // people)) == 1 and len(set(b % people)) == 32
assert sum(tally) == count and .4 < tally[0] / count < .6
done(f"batches: {count} drawn, one side each, nobody twice; left {tally[0]}, right {tally[1]}")
for bad in ([1, 2, people + 5], [1, 2, 1]):
    try: S.one_side(bad, people); raise AssertionError("not refused")
    except SystemExit: pass
bad = nb.copy(); bad[:, 0] = (np.arange(2 * people) + people) % (2 * people)
try: [None for _ in range(20) for b in cb.NeighbourhoodBatchSampler(bad, 32, 1, 0.0)]; raise AssertionError("not refused")
except SystemExit: pass
done("guard: a batch with two sides, or a person twice, stops the run")
cb.nearest_neighbours, cb.NeighbourhoodBatchSampler = near, samp

# 5. the same loss and gradient as today's trainer on the same batch
args = warm.run_args()
batch = np.random.default_rng(1).choice(n, 32, replace=False)
def step(images):
    torch.manual_seed(42); model = warm.T.build_encoder(args); pool = warm.ae_arm(model, 42, 2, 192, 32); warm.cut_residual_channel(model)
    y = warm.jitter(images, 3, 3, np.random.default_rng(43)); z = pool(model._encode(y, 2, None))
    loss = warm.T.contrastive_loss(z, model, args, torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss(), None); loss.backward()
    return float(loss), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
(a, ga), (b, gb), (c, gc) = (step(k.images(batch, "cpu")) for k in (plain, u, l))
assert a == b and torch.equal(ga, gb) and a != c
done(f"one step: usual arm's loss {b:.4f} and gradients equal today's trainer's exactly; the left-right arm's differ ({c:.4f})")
print("ALL TESTS PASS")
