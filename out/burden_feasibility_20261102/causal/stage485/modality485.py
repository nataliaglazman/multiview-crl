"""Stage 485 exploratory scan type comparison. No held-out code is used to fit its transformation."""
import json
import sys
from pathlib import Path

import numpy as np

import design485 as d
import score485 as s

sys.path.insert(0, str(d.HERE.parent / "stage474"))
import align474 as M


def encode(weight):
    """Just the paired, unmodified scans from the main test."""
    import torch

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    h, y, w, folds, at, _ = d.N.D.people()
    assert len(set(at)) == 982 and h.sum() == 272
    states = []
    for path, digest in zip([d.A.scans.R / "nets/contrastive_42.pt", weight], d.A.CHECKSUMS):
        assert d.sha256(path.read_bytes()).hexdigest() == digest
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["step"] == 20000
        states.append(state["model"])
    codes = np.empty((2, 2, len(at), 512), float)
    with torch.inference_mode():
        for v, view in enumerate(d.A.VIEWS):
            bank = np.load(d.A.scans.L / f"scan_{view}.npy", mmap_mode="r")
            nets = [d.A.network(st, view).cuda() for st in states]
            for i in range(0, len(at), 16):
                sl = slice(i, i+16)
                x = torch.as_tensor(bank[at[sl]].astype(np.float32), device="cuda")[:, None]
                for j, net in enumerate(nets):
                    codes[j, v, sl] = net(x).cpu().numpy()
            print(view, "encoded", flush=True)
    assert np.isfinite(codes).all()
    return (h, y, w, folds, None), codes


def agreeing(z, train, near):
    step = M.Step(z, train, near)
    a, b = [M.scaled(x @ q, near)[near] for x, q in zip(z, step.scores)]
    r = (a * b).mean(0)
    smooth = np.array([r[max(0, i-7):i+8].mean() for i in range(len(r))])
    k = int(np.flatnonzero(np.r_[smooth < .5, True])[0])
    keep = np.stack(step.change("agree", k))
    for x, q, p, kept in zip(z, step.scores, step.patterns, keep):
        t = x @ q
        np.testing.assert_allclose(t[:, :k] @ p[:k], kept, atol=1e-8)
        np.testing.assert_allclose(t[:, k:] @ p[k:], x - kept, atol=1e-8)
        np.testing.assert_allclose(kept @ q, t * (np.arange(len(r)) < k), atol=1e-8)
    return keep, k


def split(z, h, folds):
    out, counts = [], []
    tr = np.flatnonzero(~h)
    q = d.top(z[0, tr] - z[1, tr], 11)
    reduced = d.project(z, [q, q])
    np.testing.assert_allclose(reduced @ q, 0, atol=1e-8)
    for fit, test in folds:
        near, ev = fit[h[fit]], test[h[test]]
        assert not np.intersect1d(test, fit).size and not np.intersect1d(ev, np.r_[near, tr]).size
        assert len(near) + len(ev) == h.sum()
        keep, k = agreeing(z, tr, near)
        counts.append(k)
        out.append({"intact": z, "difference11": reduced, "cut": keep,
                    "half": .5 * z + .5 * keep, "quarter": .75 * z + .25 * keep})
    return out, counts


def evaluate(parts, ctx):
    h, y, w, folds, _ = ctx
    # Match score485.anatomy and cross, with the representation refitted per fold.
    grid = d.N.score260.GRIDS["wide"]
    target = (y - y.mean(0)) / y.std(0)
    pred = np.full_like(target, np.nan)
    codes = np.full_like(parts[0], np.nan)
    errors = np.full((2, len(y), 2), np.nan)
    for (fit, test), z in zip(folds, parts):
        codes[:, test] = z[:, test]
        x = M.scaled(np.hstack(z), fit)
        kernel = d.N.A.Q.kernel_of(x @ x.T, x.shape[1], fit, test, grid)
        pred[test] = d.N.score260.kprime_columns(kernel, target[fit], grid["ridge"])[0]
        tr, ev = fit[h[fit]], test[h[test]]
        for v, (a, b) in enumerate((z, z[::-1])):
            u, t = [d.A.agreement.standard(c, tr)[0] for c in (a, b)]
            guess = d.A.agreement.fit_kernel(u[tr] @ u[tr].T, u[ev] @ u[tr].T, t[tr])[0]
            errors[v, ev, 0] = np.square(t[ev] - guess).sum(1)
            errors[v, ev, 1] = np.square(t[ev]).sum(1)
    draws = s.weights(int(h.sum()))
    a = target[h]
    r2 = 1 - (draws @ (a - pred[h])**2) / (draws @ a**2 - (draws @ a)**2)
    whole, own = np.split(r2, 2, axis=1)
    scores = s.direct(codes[:, h])
    cov = np.corrcoef(*[a.T for a in codes[:, h]])
    np.testing.assert_allclose(scores["correlation"][0], np.diag(cov, 512).mean(), atol=1e-8)
    miss = draws @ errors[:, h]
    scores.update(whole=whole @ w["all"], independent=own @ w["all"], faint=own @ w["faint"],
                  predict=1 - (miss[:, :, 0] / miss[:, :, 1]).mean(0))
    return scores


def run(model, x, ctx):
    h, _, _, folds, _ = ctx
    z = np.stack([M.scaled(a, ~h) for a in x])
    parts, counts = split(z, h, folds)
    prev = json.loads((d.HERE / f"{model}.json").read_text())["scores"]["intact"]["measurements"]
    results = {}
    for label in parts[0]:
        scores = evaluate([p[label] for p in parts], ctx)
        if label == "intact":
            base = scores
            for key, val in base.items():
                np.testing.assert_allclose(s.interval(val), prev[key]["value"], atol=.0001, rtol=0)
        results[label] = {k: dict(value=s.interval(v), minus_intact=s.interval(v-base[k]))
                          for k, v in scores.items()}
        print(model, label, "scored", flush=True)
    if model == "agnostic":
        assert abs(np.mean(counts) - 236) <= 2, counts
        assert abs(results["cut"]["independent"]["minus_intact"][0] + .015) <= .002
    return {"retained_pairs": counts, "scores": results}


if __name__ == "__main__":
    ctx, clean = encode(Path(sys.argv[1]))
    report = {m: run(m, x, ctx) for m, x in zip(d.A.MODELS, clean)}
    (d.HERE / "modality.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print("DONE")
