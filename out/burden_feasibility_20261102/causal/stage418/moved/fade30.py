"""Point 3 of ../../stage413/RULES_attempt30_reading.md.   py26.sh fade30.py OUT new|old      Uses sim_moved.py's scans and codes; nothing is trained."""
import json
import sys
from pathlib import Path

import numpy as np

import sim_moved as V   # puts stage 267's warm.py first
import price418 as M
import slopes418 as Z
import torch

D, C, CARD = V.D, V.C, V.CARD


def fitted(train, y, groups, new):
    """V.fitted, with the training people's own left-out predictions of their first copy beside the new people's."""
    n, m = len(train), train.mean(0)
    x = train - m
    k = torch.zeros(n, n, dtype=torch.float64, device=CARD)
    for i in range(0, x.shape[1], 8192):
        z = x[:, i:i + 8192].to(CARD)
        k += (z @ z.T).double()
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
        out = torch.linalg.solve(eye - (ug * s) @ ug.transpose(1, 2) - 1 / n, r)
        e, a, p = (out**2).mean((0, 1)), u @ (ut / (lam + q)[:, None]), t[:groups] - out[:, 0]
        if best is None:
            best = [e, a, p]
        else:
            on = e < best[0]
            best = [torch.where(on, b, c) for b, c in zip((e, a, p), best)]
    line, mean = x.T @ best[1].float().cpu(), mean.cpu().numpy()
    return ((new - m) @ line).double().numpy() + mean, best[2].cpu().numpy() + mean, best[0].cpu().numpy()


def readings(bank, own):
    """T1 and FLAIR: (new people, training people) under move 0, the better of voxels at their own size and at equal spread."""
    got = []
    for v in range(2):
        x = np.load(f"{bank}/train_{('t1_04', 'flair')[v]}.npy", mmap_mode="r")
        on = torch.from_numpy((np.asarray(x[:], np.float32).std(0) > 0).ravel()).to(CARD)
        a = torch.empty(2000 * V.DRAWS, int(on.sum()))
        for d in range(V.DRAWS):
            a[2000 * d:2000 * (d + 1)] = V.scans(bank, "train", v, d, on)
        new, y = V.scans(bank, "test", v, 0, on), np.tile(own, (V.DRAWS, 1))
        one = fitted(a, y, 2000, new)
        m, sd = a.mean(0), a.std(0)
        sd = torch.maximum(sd, torch.quantile(sd[torch.randperm(len(sd), generator=torch.Generator().manual_seed(0))[:200000]], .05))
        a.sub_(m).div_(sd).clamp_(-5, 5)
        two = fitted(a, y, 2000, new.sub_(m).div_(sd).clamp_(-5, 5))
        got.append([np.where(two[2] < one[2], q, p) for p, q in zip(one[:2], two[:2])])
        del a, new
    return got


def confusion(c1, c2, idx, T=.1):
    s = (M.nrm(c1) @ M.nrm(c2).T)[idx[:, :, None], idx[:, None, :]] / T
    out = []
    for ax in (1, 2):
        p = np.exp(s - s.max(ax, keepdims=True))
        out.append(1 - np.einsum("bii->bi", p / p.sum(ax, keepdims=True)).mean())
    return float(np.mean(out))


def main(out, kind):
    import bundle277
    import causal_bundle
    import wide413
    import warm

    truth, (names, test) = D / "bank_causal_nofield_fixedpos_s302a", wide413.truth()
    z = np.load(truth / "train_zc.npy").astype(np.float64)
    own = np.insert(np.asarray(causal_bundle.own_noise(z, str(truth), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    bank, tag = str(truth) + ("_quiet398" if kind == "new" else ""), "_quiet398" if kind == "new" else ""
    said, js, lines = readings(bank, own), {}, ["steps; people; loss; leftover confusion; pull / room of " + " ".join(names)]
    for g, f in ((0, test), (1, own)):
        r2 = [1 - ((f - s[g]) ** 2).mean(0) / f.var(0) for s in said]
        agree = [np.corrcoef(said[0][g][:, j], said[1][g][:, j])[0, 1] for j in range(8)]
        js["new people" if g == 0 else "training people"] = {"R2": [x.tolist() for x in r2], "agreement": agree}
        lines.append(f"readers, {'new' if g == 0 else 'training'} people: R2 T1 " + " ".join(f"{x:.2f}" for x in r2[0]) + " | FLAIR " + " ".join(f"{x:.2f}" for x in r2[1]) + " | agreement " + " ".join(f"{x:.2f}" for x in agree))
    print("\n".join(lines), flush=True)
    base = f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{tag}_"
    for what, run, alike in (("random batches", f"{base}nb1999_codebatch_predict0_c512_20k_s6", False), ("look-alike batches", f"{base}alike413_nb31_codebatch_predict0_c512_20k_s6", True)):
        if not (D / "runs" / run / "model_20000.pt").exists():
            continue
        _, model, pool, _, _ = bundle277.load(D / "runs" / run, CARD)
        for step in range(2000, 20001, 2000):
            state = torch.load(D / "runs" / run / f"model_{step:05d}.pt", map_location="cpu")
            model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
            a, b = (np.stack(warm.features(model, V.Moved(bank, s, 0), CARD, pool=pool)["code"]).astype(float) for s in ("train", "test"))
            for people, c, g in (("training", a, 1), ("new", b, 0)):
                c = [M.standard(a[v], c[v]) for v in range(2)]
                idx = M.batches(*c, alike)
                g1, g2 = (Z.beyond(said[v][g], c[v]) for v in range(2))
                s = np.array([Z.slopes(*c, g1[:, j], g2[:, j], idx) for j in range(8)])
                q = js[f"{what} {step} {people}"] = {"loss": M.loss(M.nrm(c[0]) @ M.nrm(c[1]).T, idx, .1), "confusion": confusion(*c, idx), "pull": s[:, 0].tolist(), "room": s[:, 1].tolist()}
                lines.append(f"{what}, step {step:>6}, {people:>8}: loss {q['loss']:.4f} confusion {q['confusion']:.4f} | " + " ".join(f"{p:.3f}/{r:.3f}" for p, r in s))
                print(lines[-1], flush=True)
    Path(out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("FADE DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
