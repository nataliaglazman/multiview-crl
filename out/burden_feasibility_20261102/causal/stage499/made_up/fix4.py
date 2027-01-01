"""The programs' own functions (score499) in world499 at the study's size, six kinds of scanners: both steps, stage 492's settings and the new ones; two folds, 40 volumes a world of volumes. Also the finished system's agreement."""
import sys, time, tempfile
from pathlib import Path
from cal4 import *
import score499 as F, other492 as B, score431 as R, read384 as Q, score260
from types import SimpleNamespace
STUDY = np.repeat(np.arange(4), (708, 351, 230, 65)); WH = np.eye(4)[STUDY]; N = N0 + N1; grid = score260.GRIDS["wide"]; WORLDS = ("shared", "mixed", "one", "nothing")
f = lambda l: " ".join(f"{v:+.3f}" for v in l); ALL = ("same", "better", "moved", "more", "swapped", "less")
def strength(_):
    got, *_ = joins("same"); got = {k: v for k, v in got.items() if k[0] != "U"}; here = Path(tempfile.mkdtemp()); (here / "stage492/local").mkdir(parents=True)
    bl = {q: F.X.block([np.asarray(v, float) for v in x], N0, q[0] == "N") for q, x in got.items()}
    z = {"NP42": F.X.joined(bl["N", 42], bl["P", 42]), "NP1": F.X.joined(bl["N", 1], bl["P", 1]), "NN42": F.X.joined(bl["N", 42], bl["N", 1])}
    for k, v in z.items(): np.savez(here / f"stage492/local/set_{k}.npz", t1=v[0][:N], flair=v[1][:N])
    w = {k: F.within(here, k)[1] for k in z}; path = np.mean([w["NP42"], w["NP1"]], 0); t = F.reached(path, w["NN42"][0])
    return round(t, 2), f"ADNI's 431: N+N' {w['NN42'][0]:.3f}, N+P {' '.join(f'{v:.3f}' for v in path)} -> {t:.2f} trips"
def go(scanners, fixed):
    t0 = time.time(); got, shared, own_, _ = joins(scanners); x = blocks({k: v for k, v in got.items() if k[0] != "U"})
    y = np.hstack([W.volumes(w, shared, own_, np.random.default_rng([499, 7]), 40) for w in WORLDS])[N:]; p = SimpleNamespace(study=STUDY, where=WH, folds=S.folds(STUDY)[:2])
    def norm(z, fit):
        w = [S.without(WH, v, fit) for v in z]; w = [v / (v[fit].std(0) + 1e-12) for v in w]; return [S.without(WH, v, fit) for v in w]
    def ag(z, k=1):
        m = []
        for fit, out in p.folds[:k]:
            w = norm(z, fit); m.append([B.crossed(w[1 - v], w[v], WH, fit, out) for v in range(2)])
        return float(np.mean([1 - sum(q[v][0].sum() for q in m) / sum(q[v][1].sum() for q in m) for v in range(2)]))
    ts = [S.without(WH, y, fit) for fit, _ in p.folds]; ts = [t / t[fit].std(0) for t, (fit, _) in zip(ts, p.folds)]; truth = np.vstack([t[out] for t, (_, out) in zip(ts, p.folds)])
    r2 = lambda g: (1 - ((truth - np.vstack(g)) ** 2).sum(0) / (truth ** 2).sum(0)).reshape(4, -1).mean(1)
    def all_(z):
        us, old, new = [], [[], []], [[], []]
        for t, (fit, out) in zip(ts, p.folds):
            w, wide = norm(z, fit), z[0].shape[1]
            us.append(R.two_steps(R.ready(Q.kernel_of(sum(v @ v.T for v in w), 2 * wide, fit, out, grid), p, fit, 0), t[fit], grid["ridge"])[0])
            for v in range(2):
                u = w[v].copy(); u[out] = w[1 - v][out]
                old[v].append(R.two_steps(R.ready(Q.kernel_of(u @ u.T, wide, fit, out, grid), p, fit, 0), t[fit], grid["ridge"])[0]); new[v].append(F.by_the_other(w[v], w[1 - v], t[fit], fit, out, R.own_share(p, fit), grid)[0])
        return r2(us), (r2(old[0]) + r2(old[1])) / 2, (r2(new[0]) + r2(new[1])) / 2
    new = lambda k: [v[N:] for v in x[k]]; goal = ag(new("NN")); few = M.Step([M.scaled(v[N0:], np.arange(N1)) for v in x["NP"]], np.arange(N1), None, naive=True); mine = F.learned(x["NP"], np.arange(N0, N))
    steps = {"492's": lambda t: [v[N:] for v in F.after(mine, t)], "from the 431": lambda t: [v[N1:] for v in few.change("trip", t)]}
    b, a = all_(new("NN")), all_(new("NP")); d = lambda q: f"usual {f(q[0] - b[0])} | other: new settings {f(q[2] - b[2])} | 492's settings {f(q[1] - b[1])}"
    lines = [f"== {scanners}: N+N' {goal:.3f} (usual {f(b[0])}, other new {f(b[2])}, 492's {f(b[1])}); fixed step: N+P {ag(steps[chr(52)+'92' + chr(39) + 's'](fixed)):.3f}", f"   as they are     {d(a)}"]
    for w, m in steps.items():
        at = [ag(new("NP"))]
        for t in T[1:]:
            if at[-1] >= goal: break
            at.append(ag(m(t)))
        i = len(at) - 1; q = T[i - 1] + (T[i] - T[i - 1]) * (goal - at[i - 1]) / (at[i] - at[i - 1]) if at[-1] >= goal else None
        lines.append(f"   step {w}: agreement {' '.join(f'{v:.3f}' for v in at)} needs {'none' if q is None else f'{q:.2f}'}")
        if q: lines.append(f"   same agreement  {d(all_(m(q)))}")
    return "\n".join(lines + [f"   {time.time() - t0:.0f} s"])
if __name__ == "__main__":
    from joblib import Parallel, delayed
    print("volumes:", WORLDS, flush=True); t, said = strength(0); print(said, flush=True)
    for s in Parallel(n_jobs=int(sys.argv[1]), return_as="generator_unordered")(delayed(go)(k, t) for k in (sys.argv[2:] or ALL)): print(s, flush=True)
