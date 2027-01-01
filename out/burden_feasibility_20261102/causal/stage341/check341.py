"""Stage 341: does the graphics card do what the processor does? Before the pilot.   python check341.py  -> out/check.txt"""
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import train341 as A
from train341 import S, T
import read332 as Rd

lines, ok = [], True


def say(good, text):
    global ok
    ok &= bool(good)
    lines.append(f"{'ok  ' if good else 'FAIL'} {text}")
    print(lines[-1], flush=True)


a, b = S.parts("train", 5, 0, 400), S.parts("train", 5, 0, 400, "cuda")
gap = max(float((a[k] - b[k].cpu()).abs().max()) for k in ("objects", "disc", "stripes"))
say(gap < 1e-4, f"scenes without noise: largest difference {gap:.1e}")
say(all(np.array_equal(a[k], b[k]) for k in ("z", "own", "seen", "gain", "shift")), "the numbers behind the scenes are equal")
n = b["noise"]
say(abs(float(n.mean())) < .002 and abs(float(n.std()) - 1) < .002, f"noise drawn on the card: mean {float(n.mean()):+.4f}, SD {float(n.std()):.4f}")
say(not torch.equal(S.parts("train", 6, 0, 4, "cuda")["noise"], n[:4]) and torch.equal(S.parts("train", 5, 0, 400, "cuda")["noise"], n), "the noise has its own stream for every seed, and comes back")

real = S.scenes
same = lambda kind, seed, pool, count, strength=None, device="cpu", dtype=torch.float32: {k: v.to(device) if torch.is_tensor(v) else v for k, v in real(kind, seed, pool, count, strength, "cpu", dtype).items()}
with tempfile.TemporaryDirectory() as d, mock.patch.multiple(T, POOL=200, EVERY=50, READS=(0, 50), KEEP=50, MEAN=10), mock.patch.object(S, "scenes", same):
    for goal in ("match", "labels", "rebuild"):
        got = {}
        for device in ("cpu", "cuda"):
            out = Path(d) / f"{goal}_{device}"
            A.train("disc05", [1, 2], 50, out, device) if goal == "rebuild" else T.train("disc05", goal, "random", [1, 2], 50, out, device=device)
            got[device] = np.load(out / "run.npz")
        x, y = got["cpu"]["codes"], got["cuda"]["codes"]
        flat = lambda c: T.level(torch.as_tensor(c)).numpy()   # the shift and size of a unit are free under these losses (rounding alone moves the last bias), and no reader sees them
        moved, gap = np.abs(flat(x[1]) - flat(x[0])).max(), np.abs(flat(x[1]) - flat(y[1])).max()
        say(np.abs(x[0] - y[0]).max() < 1e-4 and gap < .02 * moved, f"{goal}: after 50 steps the standardized codes moved {moved:.3f} and differ by {gap:.1e}")
        if goal == "match":
            own = S.held_out_parts()["own"]
            u, v = (Rd.read(x[1, 0, 0], own, dev) for dev in ("cpu", "cuda"))
            say(np.abs(u - v).max() < 1e-4, f"reads: largest difference {np.abs(u - v).max():.1e}")
found = {k: S.held_out(k)["sha"] == S.RECORDED[k] for k in S.SETS}
say(all(found.values()), "the held-out scenes have the recorded checksums")
lines.append("ALL OK" if ok else "NOT OK")
print(lines[-1])
(A.HERE / "out").mkdir(exist_ok=True)
(A.HERE / "out/check.txt").write_text("\n".join(lines) + "\n")
