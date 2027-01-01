"""bends/RULES.md, part M.   python loud_bends.py OUT A MAPS      Group numbers only; scans only, no network."""
import sys
from pathlib import Path

import cond_bends as C
import numpy as np


def main(out, A, maps):
    import torch
    import warm

    A, out, n = Path(A), Path(out), 1121 * C.DRAWS
    grid = np.load(maps)["GEO16"].ravel()
    if sorted(np.unique(grid)) != list(range(-1, 16)):
        raise SystemExit("A CHECK FAILS: regions")
    scores = {g: [] for g in ("whole", *range(16))}
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        on = (scans.max(0) != scans.min(0)).ravel()
        near = torch.nn.functional.max_pool3d(torch.from_numpy(on.reshape(scans.shape[1:]).astype(np.float32))[None, None], 7, 1, 3)[0, 0].numpy().ravel() > 0
        at, flats = np.flatnonzero(near), []
        for d in range(C.DRAWS):            # part F's moves, the same draws
            rng, now = np.random.default_rng([418, 88, d + 1, v]), np.empty((1552, len(at)), np.float32)
            for i in range(0, 1552, 32):
                now[i:i + 32] = warm.jitter(torch.from_numpy(scans[i:i + 32])[:, None], *C.MOVE, rng).numpy().reshape(-1, scans[0].size)[:, at]
            flats.append(now)
        del scans
        fit, new = torch.from_numpy(np.concatenate([f[:1121] for f in flats])), torch.from_numpy(np.concatenate([f[1121:] for f in flats]))
        del flats
        mean = fit.mean(0)
        for name in scores:
            col = np.arange(len(at)) if name == "whole" else np.flatnonzero(grid[at] == name)
            g, c = torch.zeros(len(fit), len(fit), dtype=torch.float64), torch.zeros(len(new), len(fit), dtype=torch.float64)
            for i in range(0, len(col), 32768):
                w = slice(i, i + 32768) if name == "whole" else torch.from_numpy(col[i:i + 32768])
                a = fit[:, w] - mean[w]
                g += (a @ a.T).double()
                c += ((new[:, w] - mean[w]) @ a.T).double()
            lam, u = np.linalg.eigh(g.numpy())
            lam, u = lam[::-1][:C.K1], u[:, ::-1][:, :C.K1]
            if lam[-1] <= 1e-9 * lam[0]:
                raise SystemExit("A CHECK FAILS: fewer patterns than 300")
            scores[name].append(np.concatenate([u * np.sqrt(lam), c.numpy() @ (u / np.sqrt(lam))]))
        print(view, "read", flush=True)
        del fit, new
    count, table, lines = {}, {}, ["directions with agreement above .8 | above .6 | above .4 (300 patterns a scan type, moved scans, people not fitted on)"]
    for name, pair in scores.items():
        r = C.directions(*pair, n, 431, C.K1)[2]
        table[name] = np.sort(r)[::-1]
        count[name] = [int((r > x).sum()) for x in (.8, .6, .4)]
    if count["whole"][:2] != [13, 31]:
        raise SystemExit(f"A CHECK FAILS: whole brain {count['whole']}, not 13 and 31")
    head = ["whole brain" if g == "whole" else f"region {g}" for g in table]
    np.savetxt(out / "loud.csv", np.stack(list(table.values()), 1), fmt="%.5f", delimiter=",", header=",".join(head), comments="")
    each = np.array([count[g] for g in range(16)])
    lines += ["whole brain: " + " | ".join(map(str, count["whole"]))] + [f"region {g}: " + " | ".join(map(str, count[g])) for g in range(16)]
    mid = np.median(each, 0)
    lines += ["median region: " + " | ".join(f"{x:g}" for x in mid) + "; smallest " + " | ".join(map(str, each.min(0))) + "; largest " + " | ".join(map(str, each.max(0))), f"PREDICTION {'HOLDS' if mid[1] <= 15 else 'FAILS'}"]
    (out / "loud.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS M DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
