"""Stage 493, part 2 (RULES2.md): stage 481's network on 1 mm scans. Stage 421's 1 mm trainer as it is, without small matches; both codes say set D's numbers (asked_D.npz, part 1) through ONE layer.
  python run493.py train ASKED BANK RUN cold STEPS EVERY ...                  stage 421's warm.py first on PYTHONPATH; S421_BOXES names the 1 mm boxes; S493_LEFT: seconds of the card that are left
  python run493.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json  the run is stage 276's of its seed but for its task; writes its curves (runl418.check)"""
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import run481
import runl418 as R

SHAS = {"warm": "24518f19c93e", "local421": "9c544a9d9baa", "local415": "97ef4359c192", "aim418": "a5887a0f0fba", "fly418": "299c41162b95", "pairs476": "62b88bbc77b8", "run481": "ff63c63dd000", "runl418": "7d9d98c47e12", "pairs493": "7fe23f5f56ff"}
LOOK_AT, PEOPLE, FEW = 2000, 64, 8   # rule 6's step; people of each kind on whom the task's error is looked at, and how many at once
SPARE, JUDGED = 900, (10, 20)        # seconds kept for the looks and the export; the loss lines (one every 50 steps) between which the pace is taken


def named(run):
    if not re.search(r"^adni_n4_192_codebatch_predict0_aimalign493_c512_20k_j3_aeenc5_scanonly_s\d+$", Path(run).name):
        raise SystemExit(f"REFUSED: {run} is not a run of stage 493")
    return "finer", 0.0


R.named = named


def paced(say, run, steps):
    """Gate M: steps 500 to 1,000 of this start give the pace (the first read every scan from the disk). The rest has to fit the card's time, or the run ends here."""
    began, left, seen = time.time(), float(os.environ.get("S493_LEFT", "inf")), []

    def out(*words, **more):
        say(*words, **more)
        found = re.match(r"step +(\d+) global .* [0-9.]+s/step$", " ".join(map(str, words)))
        if not found or len(seen) == JUDGED[1]:
            return
        seen.append((int(found[1]), time.time()))
        if len(seen) == JUDGED[1]:
            (s0, t0), (s1, t1) = seen[JUDGED[0] - 1], seen[-1]
            pace = (t1 - t0) / (s1 - s0)
            need, have = pace * (steps - s1) + SPARE, left - (t1 - began)
            say(f"gate M: {pace:.2f} s a step; {need:.0f} s to go, {have:.0f} s of the card left", flush=True)
            if need > have:
                Path(f"{run}.stopped").write_text(f"gate M: at {pace:.2f} s a step the run needs {need:.0f} s more, and {have:.0f} s are left\n")
                raise SystemExit("GATE M STOPS THIS RUN: it does not fit the card's time")
    return out


def eight(w):
    """3x3x3 filters on the 1 mm grid as one step on the 2 mm grid: from the 8 voxels of a block and of its neighbours to the 8 answers of every filter inside the block."""
    import torch

    out = torch.zeros(8 * len(w), 8, 3, 3, 3)
    for p in range(8):
        for d in np.ndindex(3, 3, 3):
            to = [(p >> k & 1) + i - 1 for k, i in zip((2, 1, 0), d)]   # the voxel that this weight reads, from the block's first: -1 to 2
            q = [i % 2 for i in to]
            out[p * len(w):(p + 1) * len(w), q[0] * 4 + q[1] * 2 + q[2], to[0] // 2 + 1, to[1] // 2 + 1, to[2] // 2 + 1] = w[:, 0, d[0], d[1], d[2]].cpu()
    return out


def quick(slow):
    """pairs493.Finer, whose numbers are worked out about 1.5 times faster on the card: many maps at once, and the 1 mm filters on blocks of 8 voxels, there at half precision. alike() checks that nothing changes."""
    import pairs476 as P
    import torch
    from pairs493 import lined_up
    from torch.nn import functional as F

    class Quick(slow):
        def __init__(self, d):
            super().__init__(d)
            self.register_buffer("blocks", eight(self.filters[:4]), persistent=False)
            self.register_buffer("at", self.keep.nonzero()[:, 0], persistent=False)

        def averages(self, y, how):
            """y: (people, maps, a, b, c) inside the brain -> (people, maps x places)."""
            z = self.through(y.flatten(0, 1), {"w": "near", "s": "sharp"}[how]).flatten(1).index_select(1, self.at) / {"w": self.norm, "s": self.sharpnorm}[how]
            return z.view(len(y), -1)

        def numbers(self, x):
            x, maps = lined_up(x), {}
            v = F.avg_pool3d(x, 2)[:, 0][(slice(None), *self.box)] * self.inside
            two = [P.spaced(self.through(v, f"blur{s}") if blur else v, self.filters[4 * s:4 * s + 4], step).abs_() for s, (step, blur) in enumerate(P.SPACING)]
            maps["2"] = torch.cat([*two, v[:, None]], 1).mul_(self.inside)
            if any(q[0] == "1" for q in self.parts):
                y = x[:, 0][(slice(None), *self.wide)] * self.fine
                n, a, b, c = len(y), *(k // 2 for k in y.shape[1:])
                y, w = y.view(n, a, 2, b, 2, c, 2).permute(0, 2, 4, 6, 1, 3, 5).reshape(n, 8, a, b, c), self.blocks
                if y.is_cuda:
                    y, w = (q.half().contiguous(memory_format=torch.channels_last_3d) for q in (y, w))
                y = F.conv3d(y, w, padding=1).abs_()
                maps["1"] = y.view(n, 8, 4, a, b, c).mean(1, dtype=torch.float32).mul_(self.inside)
            return torch.cat([self.averages(maps[q[0]], q[1]) for q in self.parts], 1)

    return Quick


def alike(slow, fast, scans, say=print):
    """The largest gap between both ways, over the spread of the numbers asked for, on scans as the network is shown them."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    far = []
    for s, f, x in zip(slow, fast, scans):
        x = torch.from_numpy(np.asarray(x, np.float32))[:, None].to(device)
        a, b = s.to(device)(x), f.to(device)(x)
        far.append(float((a - b).abs().max() / a.std(0).mean()))
        s.cpu(), f.cpu()
    say(f"stage 493: the faster way gives the same numbers, largest gap {max(far):.5f} of their spread, {len(x)} people", flush=True)
    if not max(far) < .01:
        raise SystemExit("REFUSED: the faster way gives other numbers")


def train(asked, *arguments):
    import aim418
    import fly418
    import local415
    import local421
    import pairs476
    import pairs493
    import torch
    import warm

    mine = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12] for m in (warm, local421, local415, aim418, fly418, pairs476, run481, R, pairs493)}
    bank, run, steps = arguments[0], Path(arguments[1]), int(arguments[3])
    after = lambda flag: arguments[arguments.index(flag) + 1]
    kind, small = named(run)
    if mine != SHAS or not {"--cut-residual", "--fifth-conv", "--resume"} <= set(arguments) or (after("--jitter"), after("--rotate")) != ("3", "3") or {"--shared-jitter", "--imix", "--recon-only"} & set(arguments):
        raise SystemExit(f"REFUSED: {({k: v for k, v in mine.items() if SHAS[k] != v})}, run {run.name}, or not stage 421's network and moves")
    if not run.name.endswith(f"_s{after('--seed')}"):
        raise SystemExit(f"REFUSED: seed {after('--seed')} under the name {run.name}")
    slow, who = pairs493.load(asked)
    first, pairs493.Finer = pairs493.Finer, quick(pairs493.Finer)
    flies, _ = pairs493.load(asked)
    pairs493.Finer = first
    ids, edge = np.load(f"{bank}/train_ids.npy", allow_pickle=True).astype(str), np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[1]
    k = flies[0].matrix.shape[1]
    if who != hashlib.sha256("\n".join(ids).encode()).hexdigest() or any(f.kind != kind or f.shape != (edge,) * 3 or f.parts != pairs493.SETS["D"] or f.matrix.shape[1] != k for f in flies):
        raise SystemExit(f"REFUSED: numbers of kind {[(f.kind, f.parts) for f in flies]}, of other people, or of other scans")
    alike(slow, flies, [np.load(f"{bank}/train_{v}.npy", mmap_mode="r")[:8] for v in ("t1", "flair")])
    del slow
    warm.print = paced(R.watched(print, run, int(os.environ.get("S418_LOOK", LOOK_AT))), run, steps)
    people = {}
    for name, split in (("training people", "train"), ("other people", "val")):
        scans = [np.load(f"{bank}/{split}_{v}.npy", mmap_mode="r") for v in ("t1", "flair")]
        few = np.linspace(0, len(scans[0]) - 1, min(PEOPLE, len(scans[0]))).astype(int)
        people[name] = [np.asarray(x[few], np.float16) for x in scans]
    aim418.switch_on(small, flies, None, [(np.eye(k, dtype=np.float32), np.zeros(k, np.float32))] * 2, people)
    run481.one_layer(local415)

    class Finest(local415.SmallMatches):
        def look(self, pair, size=FEW):   # 1 mm scans: fewer at once
            return super().look(pair, size)

    local415.SmallMatches, local421.WEIGHT = Finest, 1.0   # the trainer adds 1 x what forward gives
    print(f"stage 493: set D's numbers, {k} a scan type, from {edge}-voxel scans, each code its own scan's", flush=True)
    sys.argv = [warm.__file__, *arguments]
    done = warm.main()
    if torch.cuda.is_available():
        print(f"most memory of the card in use: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
    return done


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": R.check}[what](*rest))
