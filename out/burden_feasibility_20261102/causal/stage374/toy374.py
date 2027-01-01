"""Made-up numbers with known answers: is a lost factor flagged, and a bent copy not, with and without rule (d)? No saved code or scan is opened."""
import sys, time
import numpy as np
import patch374 as P
N, C = 1000, 300
def world(seed, loss):
    r = np.random.default_rng(seed); own = r.standard_normal((N, 7)); z = own.copy()
    z[:, 1] = .64 * z[:, 0] + .77 * own[:, 1]; z[:, 2] = .5 * z[:, 0] + .42 * z[:, 1] + .6 * own[:, 2]; z[:, 3] = .5 * z[:, 1] + .87 * own[:, 3]
    lost = z.copy(); lost[:, 2] -= .6 * own[:, 2]                # factor 2 (lesion-like) loses its own part
    load = np.zeros((C, 4, 7)); place = r.integers(0, 7, C); place[:290] = np.where(place[:290] == 2, 0, place[:290]); place[290:] = 2
    for c in range(C):
        load[c, :, place[c]] = r.standard_normal(4); load[c] += .25 * r.standard_normal((4, 7)) * (np.arange(7) != 2)
    s = np.einsum("nf,ckf->nck", np.tanh(z) + .5 * z, load); noise = r.uniform(.3, 3, C)
    y = s + r.standard_normal(s.shape) * noise[None, :, None] * s.std(0).mean(1)[None, :, None]
    def code(base, k):
        q = np.random.default_rng([seed, k]); u = base[:, [f for f in range(7)]] / base.std(0); return P.bend(np.hstack([u, .3 * q.standard_normal((N, 1))]) @ np.linalg.qr(q.standard_normal((8, 8)))[0] + .12 * q.standard_normal((N, 8)), .4, [seed, k])[0]
    return y, [code(z, k) for k in range(6)], [code(lost, 10 + k) for k in range(3)], place
if __name__ == "__main__":
    w = P.weights(N, 300); t = time.time()
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        y, full, lost, place = world(seed, 2); flat = y.reshape(N, -1); sc = lambda c: P.scores(y, P.read(c, flat).reshape(y.shape), w)
        F, L = [sc(c) for c in full], [sc(c) for c in lost]; bent = {}
        for goal in (.9, .97):
            gs = [P.bend_to(c, [seed, 99, i], goal) for i, c in enumerate(full[3:])]; bent[goal] = [sc(P.bend(c, g[0], [seed, 99, i])[0]) for i, (c, g) in enumerate(zip(full[3:], gs))]
        for name, a, b in (("loss", F[:3], L), ("loss reversed", L, F[:3]), ("same", F[:3], F[3:]), ("bent .9", F[:3], bent[.9]), ("bent .97", F[:3], bent[.97]), ("bent .9 reversed", bent[.9], F[:3])):
            out = []
            for sh in (None, .9, .85, .8, .75):
                k, d = P.judge(a, b, share=sh); best = np.where(k, d, -1).argmax(); out.append(f"{'off' if sh is None else sh}: {k.sum()} ({'right' if place[best] == 2 else 'other'})" if k.any() else f"{'off' if sh is None else sh}: 0")
            print(seed, name, "| largest D %.3f |" % P.judge(a, b)[1].max(), "  ".join(out), flush=True)
        r = np.mean([l[0] for l in L], 0) / np.mean([f[0] for f in F[:3]], 0); rb = np.mean([l[0] for l in bent[.9]], 0) / np.mean([f[0] for f in F[:3]], 0); g = np.mean([f[0] for f in F[:3]], 0) > .1
        print("   share kept in the lost factor's cubes", np.round(r[290:], 2), "| bent .9, all readable cubes: min %.2f 5%% %.2f median %.2f" % (rb[g].min(), np.percentile(rb[g], 5), np.median(rb[g])), "| %.0f s" % (time.time() - t), flush=True)
