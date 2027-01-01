"""Stage 474, addition (RULES_STEPS.md): agreement in new and in training people, and the reading, along the training.
  python steps474.py fetch | codes | read [jobs] | answer"""
import json
import subprocess
import sys

import numpy as np

import align474 as M

O, STEPS = M.O, (4000, 8000, 12000, 16000)
RUN = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}"
ALONG = {"one": "", "big": "own256w4_", "cross": "small256w4_"}
NETS = [(k, s, t) for k in ALONG for s in M.SEEDS for t in STEPS]
ALL = NETS + [(k, s, 20000) for k, s in M.NETS]


def fetch():
    far = "aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/runs/"
    (O / "nets_steps").mkdir(exist_ok=True)
    for k, s, t in NETS:
        to = O / f"nets_steps/{k}_{s}_{t}.pt"
        if not to.exists():
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{far}{RUN.format(ALONG[k], s)}/model_{t:05d}.pt", f"{to}.part"], check=True, stdin=subprocess.DEVNULL)
            (O / f"nets_steps/{k}_{s}_{t}.pt.part").rename(to)
    print("FETCHED", len(NETS))


def codes():
    import look471 as L
    import torch
    import warm

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    p, at = L.rows_of()
    out = {n: np.empty((2, len(at), 512), np.float32) for n in NETS}
    for v, view in enumerate(M.VIEWS):
        bank, nets = np.load(L.L / f"scan_{view}.npy", mmap_mode="r"), {}
        for n in NETS:
            s, q = torch.load(O / f"nets_steps/{n[0]}_{n[1]}_{n[2]}.pt", map_location="cpu"), "encoder." if v == 0 else "encoder_v1."
            assert s["step"] == n[2]
            net = warm.FlatEncoder(1, 96, 512)
            net.load_state_dict({k.removeprefix(q): x for k, x in s["model"].items() if k.startswith(q)})
            nets[n] = net.net.eval().cuda()
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                for n, net in nets.items():
                    out[n][v, j] = net(x).cpu().numpy()
        print(view, "done", flush=True)
    for (k, s, t), x in out.items():
        assert np.isfinite(x).all()
        np.savez(O / f"local/{k}_{s}_step{t}.npz", clean=x)


def one(kind, seed, step, p):
    import read420 as A

    import bias304 as F

    path = O / f"steps/{kind}_{seed}_{step}.npz"
    if path.exists():
        return
    code = np.load(O / (f"local/{kind}_{seed}.npz" if step == 20000 else f"local/{kind}_{seed}_step{step}.npz"))["clean"]
    train, new, out = np.flatnonzero(~p.held), np.flatnonzero(p.held), {}
    drawn = np.sort(np.random.default_rng(474).choice(train, len(new), replace=False))
    order = np.random.default_rng(0).permutation(len(new))
    for name, rows in (("training", drawn), ("new", new)):
        far = np.empty((2, 2, 2, len(rows)))
        for i, (_, o) in enumerate(p.folds):
            test = np.isin(rows, o) if name == "new" else np.isin(np.arange(len(rows)), np.array_split(order, len(p.folds))[i])
            far[..., test] = M.agreement(code, rows[~test], rows[test])
        out[name] = far
    if kind in ALONG and step != 20000:
        w, m = F.weights(len(new), p.seed), A.scaled(p)
        k = sum(np.stack([M.gram(c, fit) for fit, _ in p.folds]) for c in code)
        out["read"] = M.reading(p, w, m, k, 1024)
    np.savez(path, **out)
    print("STEP READ", kind, seed, step, flush=True)


def read(jobs):
    from joblib import Parallel, delayed

    import look471 as L
    import steps474 as me

    (O / "steps").mkdir(exist_ok=True)
    p = L.people()
    Parallel(n_jobs=jobs)([delayed(me.one)(*n, p) for n in ALL])
    print("STEPS DONE", flush=True)


def answer():
    import answer474 as W
    import look471 as L

    n, lines, out = W.Numbers(O, L.people()), [], {}
    z = {q: dict(np.load(O / f"steps/{q[0]}_{q[1]}_{q[2]}.npz")) for q in ALL}
    level = lambda k, t, who, i=0: np.stack([np.mean([n.r2(z[k, s, t][who][i, v]) for v in range(2)], 0) for s in M.KINDS[k]])
    lines.append("network, step: agreement in training people / in new people (64 directions) | reading, both scans")
    for k in ALONG:
        for t in (*STEPS, 20000):
            r = n.read(k, "untouched|0") if t == 20000 else np.stack([1 - z[k, s, t]["read"] @ n.gw[:, n.main] for s in M.SEEDS])
            a, b = level(k, t, "training"), level(k, t, "new")
            out[f"{k} {t}"] = dict(training=n.over(a), new=n.over(b), reading=n.over(r))
            lines.append(f"  {W.LABEL[k]:34s} {t:6d}: {W.f(n.over(a))} / {W.f(n.over(b))} ({level(k, t, 'training', 1)[:, 0].mean():.3f} / {level(k, t, 'new', 1)[:, 0].mean():.3f}) | {W.f(n.over(r))}")
    lines.append("last step, every network: agreement in training people / in new people")
    single = lambda x: x if len(x) > 1 else np.repeat(x, 3, 0)
    for k in M.KINDS:
        a, b = single(level(k, 20000, "training")), single(level(k, 20000, "new"))
        assert abs(b[:, 0].mean() - n.agree(k, "untouched|0")[:, 0].mean()) < 1e-6
        out[f"last {k}"] = dict(training=n.over(a), new=n.over(b))
        lines.append(f"  {W.LABEL[k]:38s} {W.f(n.over(a))} / {W.f(n.over(b))}")
    (M.HERE / "results/steps.json").write_text(json.dumps(out, indent=1, default=float))
    (M.HERE / "results/steps.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import steps474 as me

    a = sys.argv[1]
    {"fetch": me.fetch, "codes": me.codes, "read": lambda: me.read(int((sys.argv[2:] or [5])[0])), "answer": me.answer}[a]()
