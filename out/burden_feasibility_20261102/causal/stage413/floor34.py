"""Rule 11: the best straight line from a MOVED scan to the unmoved one through 512 or 128 numbers, turned-up scans. Reduced-rank ridge on the 2,000 training people, two draws of the training's moves (2 voxels, 3 degrees).
Error: warm.recon_loss on the 1,000 test people (the trainer's held-out people), input unmoved and input moved. The ridge is chosen on people 1,801 to 2,000 (fitted on the first 1,800, moved input)."""
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path[:0] = [str(S.parent / "stage267")]
import torch  # noqa: E402
import warm  # noqa: E402

ROOT = D / "bank_causal_nofield_fixedpos_s302a_quiet398"


def moved(x, seed):
    rng, out = np.random.default_rng([3411, seed]), np.empty_like(x)
    for i in range(0, len(x), 50):
        out[i:i + 50] = warm.jitter(torch.from_numpy(x[i:i + 50])[:, None], 2.0, 3.0, rng).numpy()[:, 0]
    return out


for v in ("t1_04", "flair"):
    tr = np.load(ROOT / f"train_{v}.npy").astype(np.float32)
    te = np.load(ROOT / f"test_{v}.npy").astype(np.float32)
    x = [moved(tr, d).reshape(2000, -1) for d in (1, 2)]
    on = np.max([q.max(0) != q.min(0) for q in x] + [(tr.reshape(2000, -1).max(0) > 0)], 0)
    x = torch.from_numpy(np.concatenate([q[:, on] for q in x]))
    y, inside = torch.from_numpy(tr.reshape(2000, -1)[:, on]), None
    mx, my = x.mean(0), y.mean(0)
    x -= mx
    y = y - my
    g, h = (x @ x.T).double(), (y @ y.T).double()
    h = torch.cat([torch.cat([h, h], 1)] * 2)      # each person's two moved draws have the same target

    def fit(rows, lam, ranks):
        """Dual reduced-rank ridge: predictions of new rows = k_new @ a @ Y through the first patterns of the fitted Y."""
        k = g[rows][:, rows]
        a = torch.linalg.inv(k + lam * k.diagonal().mean() * torch.eye(len(rows), dtype=torch.float64))
        f = k @ a
        e, u = torch.linalg.eigh(f @ h[rows][:, rows] @ f.T)
        return a, u.flip(1)[:, :max(ranks)], f

    def score(rows, a, u, f, new, truth, k):
        """warm.recon_loss. Fitted Y = f Y; its first k left patterns u: best rank-k map is new -> k_new a Y V V^T, V from f Y = U S V^T."""
        fy = (f.float() @ y[[r % 2000 for r in rows]])
        w = (u[:, :k].float().T @ fy)
        vt = w / w.norm(dim=1, keepdim=True)
        p = (((new @ x[rows].T).double() @ a).float() @ y[[r % 2000 for r in rows]]) @ vt.T @ vt + my
        weight = (truth != 0).float() + .1
        full = 0.1 * (~torch.from_numpy(on)).sum()      # voxels never filled: rebuilt as 0, weight .1
        return float((((p - truth)**2 * weight).sum(1) / (weight.sum(1) + full)).mean())

    first, last = [i for i in range(4000) if i % 2000 < 1800], [i for i in range(4000) if i % 2000 >= 1800]
    truth = torch.from_numpy(tr.reshape(2000, -1)[:, on])
    pick = {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        a, u, f = fit(first, lam, (512,))
        for k in (512, 128):
            pick[k, lam] = score(first, a, u, f, x[last], truth[[i % 2000 for i in last]], k)
    new = {"unmoved input": te.reshape(1000, -1)[:, on], "moved input": moved(te, 9).reshape(1000, -1)[:, on]}
    truth = torch.from_numpy(te.reshape(1000, -1)[:, on])
    for k in (512, 128):
        lam = min((1e-4, 1e-3, 1e-2, 1e-1), key=lambda q: pick[k, q])
        a, u, f = fit(list(range(4000)), lam, (512,))
        print(v, k, "numbers, ridge", lam, *(f"{n}: {score(list(range(4000)), a, u, f, torch.from_numpy(z) - mx, truth, k):.5f}" for n, z in new.items()), flush=True)
    m = tr.reshape(2000, -1)[:, on].mean(0)
print("FLOOR DONE")
