"""bends/RULES.md, part G1.   bash m26/py26.sh sim_level.py      Simulated scans only; opens no code. All scans stay on the card (the PC is short of memory)."""
import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "moved")]
import sim_moved as V  # noqa: E402  (stage 267's warm.py first)

sys.path[:0] = [str(S)]
import cond_bends as C  # noqa: E402
import torch  # noqa: E402

CARD, DRAWS, D = V.CARD, V.DRAWS, V.D


def scans(bank, split, v, draw, on):
    m, out = V.Moved(bank, split, draw), []
    for i in range(0, len(m), 32):
        out.append(m.one(v, i)[:, 0].flatten(1)[:, on])
    return torch.cat(out)


def gram(x, y=None):
    k = torch.zeros(len(x if y is None else y), len(x), dtype=torch.float64, device=CARD)
    for i in range(0, x.shape[1], 8192):
        z = x[:, i:i + 8192]
        k += ((z if y is None else y[:, i:i + 8192]) @ z.T).double()
    return k


def fitted(k, y, groups, cross):
    """sim_moved.fitted from the products k of the centred training rows and cross = new rows by training rows."""
    n = len(k)
    lam, u = torch.linalg.eigh(k)
    lam = lam.clamp(min=0)
    t = torch.as_tensor(y, dtype=torch.float64, device=CARD)
    mean = t.mean(0)
    t = t - mean
    ut, copies = u.T @ t, n // groups
    ug = u.view(copies, groups, n).transpose(0, 1)
    eye, best = torch.eye(copies, dtype=torch.float64, device=CARD), None
    for q in lam[-1] * torch.logspace(-8, 1, 28, dtype=torch.float64, device=CARD):
        s = lam / (lam + q)
        r = (t - u @ (s[:, None] * ut)).view(copies, groups, -1).transpose(0, 1)
        e = (torch.linalg.solve(eye - (ug * s) @ ug.transpose(1, 2) - 1 / n, r) ** 2).mean((0, 1))
        a = u @ (ut / (lam + q)[:, None])
        best = (e, a) if best is None else (torch.where(e < best[0], e, best[0]), torch.where(e < best[0], a, best[1]))
    return (cross @ best[1] + mean).cpu().numpy(), best[0].cpu().numpy(), lam, u


def main():
    import causal_bundle
    import wide413

    truth, (names, test) = D / "bank_causal_nofield_fixedpos_s302a", wide413.truth()
    own = {}
    for s in ("train", "test"):
        z = np.load(truth / f"{s}_zc.npy").astype(np.float64)
        own[s] = np.insert(np.asarray(causal_bundle.own_noise(z, str(truth), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    if np.abs(own["test"] - test).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other own parts")
    bank, y, patterns, said = str(truth) + "_quiet398", np.tile(own["train"], (DRAWS, 1)), [], []
    for v in range(2):
        on = torch.zeros(64**3, dtype=torch.bool)
        x = np.load(f"{bank}/train_{('t1_04', 'flair')[v]}.npy", mmap_mode="r")
        for i in range(0, 64, 8):
            on[i * 4096:(i + 8) * 4096] = torch.from_numpy((np.asarray(x[:, i:i + 8], np.float32).std(0) > 0).ravel())
        on = on.to(CARD)
        a = torch.empty(2000 * DRAWS, int(on.sum()), device=CARD)
        for d in range(DRAWS):
            a[2000 * d:2000 * (d + 1)] = scans(bank, "train", v, d, on)
        b = torch.cat([scans(bank, "test", v, d, on) for d in range(DRAWS)])
        m = a.mean(0)
        sd = a.std(0)
        a -= m
        b -= m
        got, e, lam, u = fitted(gram(a), y, 2000, gram(a, b))
        lam, u = lam.flip(0)[:C.K1], u.flip(1)[:, :C.K1]
        patterns.append(np.concatenate([(u * lam.sqrt()).cpu().numpy(), (gram(a, b) @ (u / lam.sqrt())).cpu().numpy()]))
        sd = torch.maximum(sd, torch.quantile(sd[torch.randperm(len(sd), generator=torch.Generator().manual_seed(0))[:200000].to(CARD)], .05))
        a.div_(sd).clamp_(-5, 5)
        b.div_(sd).clamp_(-5, 5)
        m = a.mean(0)
        a -= m
        b -= m
        got2, e2, *_ = fitted(gram(a), y, 2000, gram(a, b))
        said.append(np.where(e2 < e, got2, got).reshape(DRAWS, 1000, 8))
        del a, b, u
        torch.cuda.empty_cache()
        print(("T1", "FLAIR")[v], "voxels", int(on.sum()), "equal spread chosen for", (e2 < e).tolist(), flush=True)
    _, _, r = C.directions(*patterns, 2000 * DRAWS, 1000, C.K1)
    f = own["test"]
    agree = np.array([[np.corrcoef(said[0][d][:, j], said[1][d][:, j])[0, 1] for j in range(8)] for d in range(DRAWS)]).mean(0)
    r2 = [np.mean([1 - ((f - q) ** 2).sum(0) / ((f - f.mean(0)) ** 2).sum(0) for q in s], 0) for s in said]
    lines = ["300 straight directions of the turned-up brains, moved as in training: highest ten " + " ".join(f"{x:.3f}" for x in np.sort(r)[::-1][:10])]
    for low, high in ((.8, 2), (.6, .8), (.4, .6), (.2, .4), (-2, .2)):
        q = r[(r >= low) & (r < high)]
        lines.append(f"  {'above .8' if low == .8 else 'below .2' if high == .2 else f'{low} to {high}'}: {len(q)}, mean agreement " + (f"{q.mean():.3f}" if len(q) else "-"))
    c = C.cut(np.maximum(r, 0))
    lines.append(f"level (sum of max(agreement - level, 0) = 10): " + ("none, the sum is below 10" if c is None else f"{c:.3f}, {(r > c).sum()} directions above it") + f"; sum of positive agreements {np.maximum(r, 0).sum():.1f}")
    for j in np.argsort(-agree):
        lines.append(f"  own part of {names[j]}: agreement {agree[j]:.3f}; R2 T1 {r2[0][j]:.2f}, FLAIR {r2[1][j]:.2f}")
    lines.append(f"(g1) {'HOLDS' if names[int(agree.argmin())] == 'spot' else 'FAILS'}")
    (S / "sim_level.json").write_text(json.dumps({"agreements": sorted((round(float(x), 4) for x in r), reverse=True), "own parts": dict(zip(names, agree.tolist()))}))
    (S / "sim_level.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS G1 DONE", flush=True)


if __name__ == "__main__":
    main()
