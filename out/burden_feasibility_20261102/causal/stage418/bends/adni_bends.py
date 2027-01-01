"""bends/RULES.md, part A.   python adni_bends.py OUT A JOBS      Group numbers only."""
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS = (42, 1, 2)
HEAD = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}"
TASK = "aimlocal418_small256w0_"
KIND = {"usual contrastive": ("stage333", "", "aeenc", 20000), "contrastive + task": ("stage418p", TASK, "aeenc", 20000), "autoencoder": ("stage344", "", "aerecon", 20000), "autoencoder + task": ("stage418p", TASK, "aerecon", 20000),
        "contrastive + task, step 2,500": ("stage418p", TASK, "aeenc", 2500), "contrastive + task, step 7,500": ("stage418p", TASK, "aeenc", 7500)}
ONE = {"attempt 24": TASK + "itsmove_", "attempt 25": TASK + "shared_"}


def one(x, sets, parts):
    from threadpoolctl import threadpool_limits
    (tr, te), (some, held) = parts
    y_tr, y_te, m_tr, m_te = sets   # columns: 10 loud things, then 55 bends
    with threadpool_limits(limits=1):
        out = {"main": B.line(x[tr], y_tr, x[te])}
        fair = []
        for k in range(5):
            w = np.random.default_rng([418, k]).permutation(len(te))
            p = np.empty_like(y_te)
            for a, b in ((w[:215], w[215:]), (w[215:], w[:215])):
                p[b] = B.line(x[te][a], y_te[a], x[te][b])
            fair.append(p)
        out["fair"], out["measures"] = np.stack(fair), B.line(x[some], m_tr, x[held])
    return out


def canonical(a, b, n, k, ridge=.1):
    """Agreement of the canonical directions of two sets of numbers, fitted on the first n people, in the others."""
    a, b = ((x[:, :k] - x[:n, :k].mean(0)) / x[:n, :k].std(0) for x in (a, b))
    root = []
    for x in (a, b):
        lam, u = np.linalg.eigh(x[:n].T @ x[:n] / n + ridge * np.eye(k))
        root.append((u / np.sqrt(lam)) @ u.T)
    u, _, vt = np.linalg.svd(root[0] @ (a[:n].T @ b[:n] / n) @ root[1])
    p, q = a[n:] @ root[0] @ u, b[n:] @ root[1] @ vt.T
    return np.array([np.corrcoef(p[:, j], q[:, j])[0, 1] for j in range(k)])


def condition(grams, loudest, p, y, A, R):
    """Part C1 and C2."""
    x, lines, top = [loudest(g, 512) for g in grams], [], None
    for k in (300, 100, 512):
        r = np.sort(canonical(*x, 1121, k))[::-1]
        top = r[0] if top is None else top
        lines.append(f"C1 {'' if k == 300 else '(described) '}{k} patterns a scan: ten highest " + " ".join(f"{q:.3f}" for q in r[:10]) + "; " + ", ".join(f"above {c}: {(r > c).sum()}" for c in (.95, .9, .8, .7)) + f"; square of the highest {r[0]**2:.3f}")
    with np.load(A / "stage418k/local/own.npz") as d:
        own = d["own"][:, :253].astype(float)
    if own.shape != y.shape or not np.isfinite(own).all():
        raise SystemExit("A CHECK FAILS: own variation of other people")
    m = np.c_[y, (own - own.mean(0)) / own.std(0)]
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        u, v = (R.predicted(p, d[f"all_{i}"], d[f"all_{i}_columns"], m)[p.held] for i in range(2))
    r = np.array([np.corrcoef(u[:, j], v[:, j])[0, 1] for j in range(506)])
    good = [B.r2(m[p.held], w) for w in (u, v)]
    for name, on in (("own parts", slice(253, None)), ("whole measures", slice(253))):
        q = r[on]
        n = int((q > top**2).sum())
        lines.append(f"C2 {name}: agreement quartiles " + " ".join(f"{e:.3f}" for e in np.percentile(q, [25, 50, 75])) + f", highest {q.max():.3f}; above {top**2:.3f}: {n} of 253; middle R2 T1 {np.median(good[0][on]):.3f} FLAIR {np.median(good[1][on]):.3f}" + (f": PREDICTION {'HOLDS' if n <= 5 else 'FAILS'}" if on.stop is None else ""))
    return "\n".join(lines)


def main(out, A, jobs):
    import look418 as K
    import read384 as Q
    import read420 as R
    import score418u as U
    import torch
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    K.N_FIT = 1121
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    p = Q.people_of(A / "stage418u", "all")
    y = R.scaled(p)[:, :253]
    some, held = p.rows[~p.held], p.rows[p.held]
    assert len(some) == 710 and some.max() < 1121 <= held.min() and len(held) == 272
    code, nets = {}, {}
    for name, (stage, tag, loss, step) in KIND.items():
        for s in SEEDS:
            code[f"{name} | {s}"] = Q.code_file(A / stage / "exports" / (HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
    for name, tag in ONE.items():
        code[f"{name} | 42"] = Q.code_file(A / "stage418p/exports" / (HEAD.format(tag, "aeenc", 42) + "_step20000.npz"), ids)[0]
    for s in SEEDS:
        for step in (2000, 8000, 20000):
            state = torch.load(A / "runs" / HEAD.format("", "aeenc", s) / f"model_{step:05d}.pt", map_location="cpu")
            assert state["step"] == step
            nets[f"usual contrastive, step {step:,} | {s}"] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
        fresh = []
        torch.manual_seed(s)
        for net in nets[f"usual contrastive, step 20,000 | {s}"]:
            new = U.network(net.state_dict())
            for m in new:
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
            fresh.append(new)
        nets[f"untrained | {s}"] = fresh
    made = {n: np.empty((2, 1552, 512), np.float32) for n in nets}
    grams = []
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        assert len(scans) == 1552
        with torch.no_grad():
            for i in range(0, 1552, 32):
                x = torch.from_numpy(scans[i:i + 32])[:, None]
                for n, pair in nets.items():
                    made[n][v, i:i + 32] = pair[v](x).numpy()
        (_, x), = K.flat([scans])
        del scans
        x -= x[:1121].mean(0, dtype=np.float64).astype(np.float32)
        t, g = torch.from_numpy(x), torch.zeros(1552, 1121, dtype=torch.float64)
        for i in range(0, x.shape[1], 32768):
            z = t[:, i:i + 32768]
            g += (z @ z[:1121].T).double()
        grams.append(g.numpy())
        del x, t
        print(view, "read", flush=True)

    def loudest(g, k):
        lam, u = np.linalg.eigh(g[:1121])
        lam, u = lam[::-1][:k], u[:, ::-1][:, :k]
        return g @ (u / np.sqrt(lam))

    for s in SEEDS:
        a, b = made[f"usual contrastive, step 20,000 | {s}"], code[f"usual contrastive | {s}"]
        if (np.abs(a - b) / np.maximum(b.std(1, keepdims=True), 1e-12)).max() > 1e-2:
            raise SystemExit("A CHECK FAILS: other codes than the saved ones")
        del made[f"usual contrastive, step 20,000 | {s}"]
    code |= made
    code["512 loudest patterns of each scan"] = np.stack([loudest(g, 512) for g in grams])
    tr, te = np.arange(1121), np.arange(1121, 1552)
    both = loudest(grams[0] + grams[1], 10)
    a, b, q, w = B.targets(both[tr], both[te])
    sets = [np.c_[a, q], np.c_[b, w]]
    m = y[~p.held].mean(0)
    vt = np.linalg.svd(y[~p.held] - m, full_matrices=False)[2][:10].T
    a, b, q, w = B.targets((y[~p.held] - m) @ vt, (y[p.held] - m) @ vt)
    sets += [np.c_[a, q], np.c_[b, w]]
    wide = {n: np.concatenate(list(x), 1).astype(np.float64) for n, x in code.items()}
    if not all(np.isfinite(x).all() for x in [*wide.values(), *sets]):
        raise SystemExit("A CHECK FAILS: not finite")
    wide["shuffled"] = wide["usual contrastive | 42"][np.random.default_rng(0).permutation(1552)]
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(one)(x, sets, ((tr, te), (some, held))) for x in wide.values())))
    draws = {n: np.stack([np.bincount(np.random.default_rng([418, n, i]).integers(n, size=n), minlength=n) for i in range(10000)]).astype(float) for n in (431, 272)}
    score, boot = {}, {}
    for n, g in got.items():
        for how, t, ps in (("main", sets[1], [g["main"]]), ("fair", sets[1], g["fair"]), ("measures", sets[3], [g["measures"]])):
            r = np.mean([B.r2(t, x) for x in ps], 0)
            score[n, how] = r[:10].mean(), r[10:].mean(), float(np.median(r[10:]))
            boot[n, how] = np.mean([B.r2(t, x, draws[len(t)])[:, 10:].mean(1) for x in ps], 0)
    if max(score["shuffled", h][1] for h in ("main", "fair", "measures")) > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    names = list(dict.fromkeys(n.split(" | ")[0] for n in wide))
    copies = lambda n: [k for k in wide if k.split(" | ")[0] == n]
    c = condition(grams, loudest, p, y, A, R)
    print(c, flush=True)
    lines, js = [f"1,121 training people, 431 no network saw; described part: 710 and 272 people; variance of the 10 loud patterns: {(both[tr].var(0) / np.trace((grams[0] + grams[1])[:1121]) * 1121).sum():.1%} of the scans'"], {}
    for how, word in (("main", "MAIN READING (fitted on the 1,121 training people)"), ("fair", "FAIR READING (halves of the 431)"), ("measures", "DESCRIBED: the 253 measures' 10 main patterns as loud things")):
        lines.append(word)
        for n in names:
            e = [score[k, how] for k in copies(n)]
            js[f"{how} | {n}"] = e
            lines.append(f"  {n}: loud {np.mean([x[0] for x in e]):.3f} | bends {np.mean([x[1] for x in e]):+.3f} (" + ", ".join(f"{x[1]:+.3f}" for x in e) + f"), median bend {np.mean([x[2] for x in e]):+.3f}")
        ok = {}
        for k, a, b in (("(a) usual contrastive above autoencoder", "usual contrastive", "autoencoder"), ("(b) usual contrastive above contrastive + task", "usual contrastive", "contrastive + task"), ("(c) usual contrastive, step 20,000 above 2,000", "usual contrastive", "usual contrastive, step 2,000"),
                        ("described: contrastive + task above autoencoder + task", "contrastive + task", "autoencoder + task")):
            each = [score[f"{a} | {s}", how][1] - score[f"{b} | {s}", how][1] for s in SEEDS]
            d = np.mean([boot[f"{a} | {s}", how] - boot[f"{b} | {s}", how] for s in SEEDS], 0)
            low, high = np.percentile(d, [2.5, 97.5])
            ok[k[:3]] = min(each) > 0 and (k[:3] != "(a)" or low > 0)
            lines.append(f"  {k}: {np.mean(each):+.3f} [{low:+.3f}, {high:+.3f}], pairs " + ", ".join(f"{x:+.3f}" for x in each) + ("" if k[0] == "d" else ": HOLDS" if ok[k[:3]] else ": FAILS"))
        if how != "measures":
            lines.append(f"  {'VERDICT' if how == 'main' else 'the same line by the fair reading'}: the idea {'HOLDS' if ok['(a)'] and ok['(b)'] else 'DOES NOT HOLD'} on ADNI")
    (out / "adni.json").write_text(json.dumps(js, indent=1))
    (out / "adni.txt").write_text("\n".join(lines) + "\n" + c + "\n")
    print("\n".join(lines) + "\nBENDS A DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
