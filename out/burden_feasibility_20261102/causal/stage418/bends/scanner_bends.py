"""bends/RULES_AA.md.   python scanner_bends.py OUT A JOBS      Group averages only; saved networks and codes only."""
import json
import re
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS, SIX, HOWS = (42, 1, 2), (42, 1, 2, 3, 4, 5), ("T1", "FLAIR", "side")
CO, AU, UN = "contrastive", "autoencoder", "untrained"
OTHER = ("T1 to FLAIR", "FLAIR to T1")


# --- reading 1 -------------------------------------------------------------------------------------------------------


class Reader:
    """cov418.Reader (stage 384's repair): the columns are part of the model, without a penalty, and count in the leave-one-out errors of both steps."""

    def __init__(self, k, wide, fit, new, c):
        import recount384 as C
        import repair384 as P

        size, (a, b), self.C = np.diag(k), (c[fit], c[new]), C
        self.gram, self.cross, s, t, self.used = P.cleared(k[np.ix_(fit, fit)], k[np.ix_(new, fit)], size[fit], size[new], a, b)
        eig, self.basis = np.linalg.eigh(self.gram)
        self.eig, self.kernels = np.clip(eig, 0, None), []
        near, away = np.maximum(s[:, None] + s[None] - 2 * self.gram, 0), np.maximum(t[:, None] + s[None] - 2 * self.cross, 0)
        for w in C.WIDTHS:
            kk, ko = np.exp(-w / wide * near), np.exp(-w / wide * away)
            kk, ko, _, _, _ = P.cleared(kk, ko, np.ones(len(kk)), np.ones(len(ko)), a, b)
            lam, vec = np.linalg.eigh(kk)
            self.kernels.append((np.clip(lam, 0, None), vec, ko))

    def read(self, y):
        """Predictions, share of targets with the smallest ridge penalty, and the smallest room 1 - share - leverage."""
        C = self.C
        pick = C.errors(y, self.basis, self.eig, C.RIDGES, self.used).argmin(0)
        dual = self.basis @ ((self.basis.T @ y) / (self.eig[:, None] + C.RIDGES[pick]))
        out, rest = self.cross @ dual, y - self.gram @ dual
        best = np.concatenate([C.errors(rest, vec, lam, C.ALPHAS, self.used) for lam, vec, _ in self.kernels]).argmin(0)
        for b in np.unique(best):
            at, (lam, vec, ko) = best == b, self.kernels[b // len(C.ALPHAS)]
            out[:, at] += ko @ (vec @ ((vec.T @ rest[:, at]) / (lam + C.ALPHAS[b % len(C.ALPHAS)])[:, None]))
        room = 1 - self.used - (self.basis**2 @ (self.eig / (self.eig + C.RIDGES[pick.min()])))
        return out, float((pick == 0).mean()), float(room.min())


def products(both, rows, folds, c, long):
    """read384.gram's products of one set for these people: the columns are taken out of the numbers, learned on the people fitted on. {scan: (5, n, n)}, widths."""
    import read384 as Q

    k, wide = np.zeros((2, 5, len(rows), len(rows))), np.zeros((2, 5))
    for v in range(2):
        x = both[v][rows].astype(np.float64)
        for f, (fit, _) in enumerate(folds):
            z = x
            if long:
                sd = x[fit].std(0)
                on = sd > Q.FLAT
                z = Q.tidy((x[:, on] - x[fit][:, on].mean(0)) / sd[on])
            z = Q.without(c, z, fit)
            z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
            z = Q.tidy(z) if long else z
            k[v, f], wide[v, f] = z @ z.T, z.shape[1]
            if wide[v, f] > Q.LONG:
                k[v, f] *= Q.SHORT / wide[v, f]
                wide[v, f] = Q.SHORT
    return k, wide


def measured(both, long, O, w, turn=False):
    """{(columns, scans): (R2 of the 253 for every draw of people, share smallest penalty, smallest room)} by the repaired reader."""
    import bias304 as F
    import read384 as Q
    from threadpoolctl import threadpool_limits

    out = {}
    with threadpool_limits(limits=1):
        p = Q.people_of(O, "cov")
        if turn:
            both = np.asarray(both)[:, np.random.default_rng(0).permutation(both.shape[1])]
        m, draws = (p.y - p.y.mean(0)) / p.y.std(0), F.weights(int(p.held.sum()), p.seed)
        for word, c in (("scanner in the model", p.cov), ("nothing taken out", np.ones((len(p.rows), 1)))):
            k, wide = products(both, p.rows, p.folds, c, long)
            for how, vs in zip(HOWS, ((0,), (1,), (0, 1))):
                pred, seen, small, room = np.zeros(m.shape), np.zeros(m.shape), [], []
                for f, (fit, new) in enumerate(p.folds):
                    y = Q.without(c, m, fit)
                    pred[new], a, b = Reader(sum(k[v, f] for v in vs), sum(wide[v, f] for v in vs), fit, new, c).read(y[fit])
                    seen[new] = y[new]
                    small.append(a), room.append(b)
                out[word, how] = (1 - F.unread(draws, seen[p.held], pred[p.held]))[:, :253] @ w, float(np.mean(small)), float(min(room))
    return out


# --- reading 2 -------------------------------------------------------------------------------------------------------


def line(x, y, new):
    """bend418.line, which also says for how many targets the smallest penalty won."""
    m, s = x.mean(0), x.std(0)
    on = s > 1e-6 * max(s.max(), 1e-30)
    x, new = (np.clip((q[:, on] - m[on]) / s[on], -20, 20) for q in (x, new))
    m, c, n = x.mean(0), y.mean(0), len(x)
    u, s, vt = np.linalg.svd(x - m, full_matrices=False)
    uy, out, first = u.T @ (y - c), np.full(y.shape[1], np.inf), np.zeros(y.shape[1], int)
    keep = np.zeros((len(s), y.shape[1]))
    for i, lam in enumerate(s[0]**2 * np.logspace(-9, 1, 41)):
        h = s**2 / (s**2 + lam)
        e = (y - c - u @ (h[:, None] * uy)) / (1 - 1 / n - (u**2) @ h)[:, None]
        q = (e**2).mean(0)
        k = q < out
        out[k], keep[:, k], first[k] = q[k], (s / (s**2 + lam))[:, None] * uy[:, k], i
    return c + (new - m) @ (vt.T @ keep), first == 0


def halves(x, sets):
    """share_bends.halves for several targets at once: [(20, people, columns) targets], predictions, share smallest penalty per target set."""
    n = len(x)
    cut = np.cumsum([0, *(make(both, slice(None)).shape[1] for both, make in sets)])
    y, p, small = np.empty((20, n, cut[-1])), np.empty((20, n, cut[-1])), np.zeros(cut[-1])
    for k in range(20):
        w = np.random.default_rng([418, k]).permutation(n)
        for i, j in ((w[:n // 2], w[n // 2:]), (w[n // 2:], w[:n // 2])):
            z = np.concatenate([make(both, i) for both, make in sets], 1)
            p[k][j], s = line(x[i], z[i], x[j])
            y[k][j], small = z[j], small + s / 40
    return [(y[..., a:b], p[..., a:b], small[a:b]) for a, b in zip(cut, cut[1:])]


def shared(both, sides, w, group):
    """{(sides, target): (R2 of each direction, the group's mean R2 in every draw of people, share smallest penalty)}; sides = {name: (T1's and FLAIR's side, their mean)}"""
    from share_bends import apart, toward
    from threadpoolctl import threadpool_limits

    out, x = {}, [np.asarray(q, np.float64) for q in both]
    mean = lambda q, i: q
    with threadpool_limits(limits=1):
        for z, todo in ((x[0], [(OTHER[0], toward(1), 0)]), (x[1], [(OTHER[1], toward(0), 0)]), (np.concatenate(x, 1), [("MEAN", mean, 1), ("DIFF", apart, 0)])):
            names = [(s, t) for s in sides for t, _, _ in todo]
            got = halves(z, [(sides[s][at], make) for s in sides for _, make, at in todo])
            for name, (y, p, small) in zip(names, got):
                out[name] = np.mean([B.r2(a, q) for a, q in zip(y, p)], 0), np.mean([B.r2(a[:, group], q[:, group], w).mean(1) for a, q in zip(y, p)], 0), float(small.mean())
    return out


# --- blind418 --------------------------------------------------------------------------------------------------------


def blind(O, name, way, turn):
    """blind418.one for a code alone, main version, once more; with the smallest penalty counted, and with scrambled people."""
    import bias304 as F
    import blind418 as V
    import read384 as Q
    import score260
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        y, x = np.load(O / "sets/t.npz")[f"aim|{1 - way}|{V.MAIN}"], np.load(O / f"sets/{name}.npz")[f"{way}|{V.MAIN}"]
        n, pred, grid, small = len(y), np.empty_like(y), score260.GRIDS["wide"], []
        if turn:
            x = x[np.random.default_rng(0).permutation(n)]
        for out in np.array_split(np.random.default_rng(418).permutation(n), 5):
            fit = np.setdiff1d(np.arange(n), out)
            sd = x[fit].std(0)
            on = sd > 1e-9
            z, mean = np.clip((x[:, on] - x[fit][:, on].mean(0)) / sd[on], -Q.FAR, Q.FAR), y[fit].mean(0)
            p, _, first = score260.kprime_columns(Q.kernel_of(z @ z.T, z.shape[1], fit, out, grid), y[fit] - mean, grid["ridge"])
            pred[out] = mean + p
            small.append(np.isclose(first, grid["ridge"][0]).mean())
        r = 1 - F.unread(np.ones((1, n)), y, pred)[0]
    old = 1 - np.load(O / f"reads/{name}|{V.MAIN}|{way}|code.npy")[0]
    return float(r.mean()), float(np.mean(small)), None if turn else float(np.abs(r - old).max())


# --- the numbers -----------------------------------------------------------------------------------------------------


def networks(A, ids):
    """2 mm: codes and 8 mm layer of all 1,552 people through the saved networks and their rebuilt starts, with part X's checks."""
    from types import SimpleNamespace

    import adni_bends as P
    import read384 as Q
    import score418u as U
    import torch
    import warm

    labels = np.load(A / "stage212/parcels212.npz")["GEO256"]
    count, m, on, cell = labels.max() + 1, 24, labels >= 0, np.arange(96) // 4
    at = (cell[:, None, None] * m + cell[None, :, None]) * m + cell[None, None, :]
    share = np.bincount(labels[on].astype(np.int64) * m**3 + at[on], minlength=count * m**3).reshape(count, -1).astype(np.float64)
    share = torch.as_tensor(share / np.maximum(share.sum(1, keepdims=True), 1), dtype=torch.float32)
    nets, saved, x = {}, {}, {}
    for n, name in ((CO, "usual contrastive"), (AU, AU)):
        stage, tag, loss, step = P.KIND[name]
        for s in SEEDS:
            state = torch.load(A / "runs" / P.HEAD.format(tag, loss, s) / f"model_{step:05d}.pt", map_location="cpu")
            if state["step"] != step:
                raise SystemExit("A CHECK FAILS: a checkpoint of another step")
            nets[n, s] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
            saved[n, s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
    for s in SEEDS:
        model = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(model, s, 2, 96, 512)
        warm.cut_residual_channel(model)
        nets[UN, s] = [U.network(q.net.state_dict()) for q in (model.encoder, model.encoder_v1)]
    got, eight = {n: [[], []] for n in nets}, {n: [[], []] for n in nets}
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        with torch.no_grad():
            for i in range(0, 1552, 16):
                q = torch.from_numpy(scans[i:i + 16])[:, None]
                for n, pair in nets.items():
                    h = pair[v][:4](q)
                    eight[n][v].append((h.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy()), got[n][v].append(pair[v][4:](h).numpy())
        del scans
        print(view, "through the networks", flush=True)
    for n in nets:
        c = np.stack([np.concatenate(q) for q in got.pop(n)])
        x["2 mm", "inside", *n], x["2 mm", "code", *n] = np.stack([np.concatenate(q) for q in eight.pop(n)]), saved.get(n, c)
        if n in saved and (np.abs(c - saved[n]) / np.maximum(saved[n].std(1, keepdims=True), 1e-12)).max() > 1e-2:
            raise SystemExit(f"A CHECK FAILS: {n} gives other codes than the saved ones")
        if n[0] == UN:
            a, b = (q[1121:1396].astype(np.float64) for q in c)
            here = float(np.nanmean(np.abs(((a - a.mean(0)) * (b - b.mean(0))).mean(0) / (a.std(0) * b.std(0)))))
            log = json.loads((A / "runs" / P.HEAD.format("", "aeenc", n[1]) / "report.json").read_text())["history"][0]
            if log["step"] != 0 or abs(here - log["heldout"]["cross_view_code_r"]) > 1e-3:
                raise SystemExit(f"A CHECK FAILS: the rebuilt start of seed {n[1]}")
    return x


def rows_of(text, head):
    """share.txt's rows of one section: {(network, where): the numbers of each copy}."""
    part = text.split(f"-- {head}\n")[1].split("\n--")[0].split("\n\n")[0]
    return {tuple(k.split(": ")[0].rsplit(", ", 1)): [float(e) for e in k.split("; ")[1].split(", ")] for k in part.splitlines() if ": " in k and "; " in k}


def main(out, A, jobs):
    import all371 as X
    import aside418 as S
    import first_bends as F
    from joblib import Parallel, delayed
    from share_bends import measures

    A, out = Path(A), Path(out)
    O, everyone, w = A / "stage418five", np.load(A / "stage384/ids.npy").astype(str), X.weights(X.COUNTS)
    ids, lines = tuple(everyone[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552))), []
    ends = lambda x: "{:+.3f} [{:+.3f}, {:+.3f}]".format(x[0], *np.percentile(x[1:], (2.5, 97.5)))
    seeds = {"1 mm": SIX, "2 mm": SEEDS}

    # known numbers of reading 1, nothing taken out, the usual reader (saved products of parts S and Y)
    names = {("1 mm", n, s): f"Z{k}{s}m" for k, n in zip("cau", (CO, AU, UN)) for s in SIX} | {("2 mm", n, s): f"{k}{s}m" for k, n in zip("ceu", (CO, AU, UN)) for s in SEEDS}
    Parallel(n_jobs=jobs)(delayed(measures)(O, n, "side") for n in names.values())
    usual = {k: float((1 - np.load(O / f"reads/{n}_side.npy"))[0, :253] @ w) for k, n in names.items()}
    far = [abs(usual["1 mm", n, s] - float((1 - np.load(A / f"stage406/parts/p8_{k}{s}.npz")["unread"][0, :253]) @ w)) for k, n in zip("cau", (CO, AU, UN)) for s in SIX]
    far += [abs(np.mean([usual["2 mm", n, s] for s in SEEDS]) - x) for n, x in ((CO, .3091), (AU, .2464))]
    if max(far) > 2e-3:
        raise SystemExit(f"A CHECK FAILS: the known readings of the layer come out {max(far)} away")
    lines.append(f"known numbers, nothing taken out, usual reader, 272 people: the layer's readings come out again within {max(far):.1e}")

    x = networks(A, ids)
    if not np.array_equal(np.load(A / "stage406/ids.npy").astype(str), everyone):
        raise SystemExit("A CHECK FAILS: people of the 1 mm files")
    for k, n in zip("cau", (CO, AU, UN)):
        for s in SIX:
            with np.load(A / f"stage406/{k}{s}.npz") as d:
                x["1 mm", "code", n, s], x["1 mm", "inside", n, s] = d["code"], d["p8"]
    if any(q.shape[:2] != (2, 1552) or not np.isfinite(q).all() for q in x.values()):
        raise SystemExit("A CHECK FAILS: people, or not finite")
    print("numbers ready", flush=True)

    # reading 1
    import read384 as Q
    p = Q.people_of(O, "cov")
    keys = [*x, *(("scrambled", *k) for k in x if k[2:] == (CO, 42))]
    one = dict(zip(keys, Parallel(n_jobs=jobs)(delayed(measured)(x[k[-4:]], k[-3] == "inside", O, w, k[0] == "scrambled") for k in keys)))
    lines += ["", f"READING 1: {len(p.rows)} people with every column, {p.cov.shape[1] - 1} columns; scored on {int(p.held.sum())} of the 272. R2 of the 253 measures: nothing taken out | scanner in the model (repaired reader): T1, FLAIR, both; each copy, both scans"]
    NO, IN = "nothing taken out", "scanner in the model"
    for z in seeds:
        for where in ("code", "inside"):
            for n in (CO, AU, UN):
                g = lambda c, h: np.array([one[z, where, n, s][c, h][0][0] for s in seeds[z]])
                lines.append(f"{z}, {n}, {where}: " + " | ".join(", ".join(f"{g(c, h).mean():.3f}" for h in HOWS) for c in (NO, IN)) + "; " + " ".join(f"{e:.3f}" for e in g(IN, "side")))
    pairs = lambda z, where, a, b, c, h: np.array([one[z, where, a, s][c, h][0] - one[z, where, b, s][c, h][0] for s in seeds[z]])
    good = []
    for z in seeds:
        d = pairs(z, "inside", CO, AU, IN, "side")
        m = d.mean(0)
        good.append(m[0] >= .03 and np.percentile(m[1:], 2.5) > 0 and d[:, 0].min() > 0)
        for where in ("inside", "code"):
            for a, b in ((CO, AU), (CO, UN)):
                for h in HOWS:
                    lines.append(f"  {z}, {where}, {a} minus {b}, {h if h != 'side' else 'both scans'}: nothing taken out {ends(pairs(z, where, a, b, NO, h).mean(0))}; scanner in the model {ends(pairs(z, where, a, b, IN, h).mean(0))}, pairs " + ", ".join(f"{e:+.3f}" for e in pairs(z, where, a, b, IN, h)[:, 0]))
    said = [f"aa1 {'HOLDS' if all(good) else 'FAILS'} ({', '.join(f'{z} ' + ('holds' if g else 'fails') for z, g in zip(seeds, good))})"]
    lines.append("smallest penalty wins, share of targets (all sets, mean and highest): " + "; ".join(f"{c}: {np.mean([q[c, h][1] for q in one.values() for h in HOWS]):.3f}, {max(q[c, h][1] for q in one.values() for h in HOWS):.3f}" for c in (NO, IN)) + f"; smallest 1 - share - leverage {min(q[c, h][2] for q in one.values() for c in (NO, IN) for h in HOWS):.4f}")
    lines.append("scrambled people, mean R2, both scans: " + "; ".join(f"{k[1]} {k[2]}: " + ", ".join(f"{c} {one[k][c, 'side'][0][0]:+.3f}" for c in (NO, IN)) for k in one if k[0] == "scrambled"))
    (out / "scanner.txt").write_text("\n".join([*said, *lines]) + "\n")
    print("\n".join([*said, *lines]), flush=True)

    # reading 2
    r, _, _, side, _ = F.sides(A)
    if np.abs(np.genfromtxt(out / "fineness.csv", delimiter=",", names=True)["agreement"] - r).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other directions than in part Q")
    info, group = S.info_of(A, everyone), (r >= .4) & (r < .6)
    clean = [S.average_out(S.average_out(q, info[f"{v}_protocol"], 1121), info["site"], 1121) for q, v in zip(side, ("t1", "flair"))]
    z_ = lambda q: (q - q[:1121].mean(0)) / q[:1121].std(0)

    def made(two):
        two = [z_(q) for q in two]
        value = np.mean(two, 0)
        return [q[1121:] for q in two], (value / value[:1121].std(0))[1121:]

    sides = {NO: made(side), "site and protocol out": made(clean)}
    OUT = "site and protocol out"
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    show = lambda h: " | ".join(f"{e:.3f}" for e in box(h))
    lines += ["", f"READING 2: 431 people; {sum(k is None or k not in set(info['site'][:1121]) for k in info['site'][1121:])} of them from a site without training people. Groups: agreement above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2"]
    lines += [f"share of the spread that site and protocol explain, {t}'s side: training people {show(1 - a[:1121].var(0) / b[:1121].var(0))}; new people {show(1 - a[1121:].var(0) / b[1121:].var(0))}" for t, a, b in zip(("T1", "FLAIR"), clean, side)]
    cor = lambda two: np.array([np.corrcoef(two[0][1121:, k], two[1][1121:, k])[0, 1] for k in range(len(r))])
    lines += [f"straight-line agreement of the two sides, new people, {t}: {show(cor(q))}" for t, q in ((NO, side), (OUT, clean))]
    draws = np.random.default_rng(4183).multinomial(431, np.full(431, 1 / 431), 2000).astype(np.float64)
    turn = np.random.default_rng(0).permutation(431)
    todo = {k: q[:, 1121:] for k, q in x.items()} | {("scrambled", *k): q[:, 1121:][:, turn] for k, q in x.items() if k[2:] == (CO, 42)}
    two = dict(zip(todo, Parallel(n_jobs=jobs)(delayed(shared)(q, sides, draws, group) for q in todo.values())))
    value = lambda k, c, t: np.mean([box(two[k][c, h][0]) for h in (OTHER if t == "OTHER" else (t,))], 0)
    spread = lambda k, c, t: np.mean([two[k][c, h][1] for h in (OTHER if t == "OTHER" else (t,))], 0)
    old, text = {}, (out / "share.txt").read_text()
    word = {CO: "usual contrastive", AU: AU, UN: UN}
    far = [abs(value((z, where, n, s), NO, "OTHER")[2] - rows_of(text, f"{z}, OTHER")[word[n], where][i]) for z in seeds for where in ("code", "inside") for n in word for i, s in enumerate(seeds[z])]
    was = {n: [float(e) for e in re.findall(r"[0-9.]+", next(k for k in (out / "inner.txt").read_text().splitlines() if k.startswith(f"{word[n]}, inside")).split("; ")[-1])] for n in word}
    far += [abs(value(("2 mm", "inside", n, s), NO, "MEAN")[2] - was[n][i]) for n in word for i, s in enumerate(SEEDS)]
    if max(far) > 5e-3:
        raise SystemExit(f"A CHECK FAILS: parts R and Y come out {max(far)} away")
    lines.append(f"known numbers, nothing taken out: parts R and Y come out again within {max(far):.4f}")
    for t in ("OTHER", *OTHER, "MEAN", "DIFF"):
        for z in seeds:
            for where in ("code", "inside"):
                for n in word:
                    for c in (NO, OUT):
                        h = [value((z, where, n, s), c, t) for s in seeds[z]]
                        lines.append(f"{t}, {z}, {n}, {where}, {c}: " + " | ".join(f"{e:.3f}" for e in np.mean(h, 0)) + "; " + ", ".join(f"{e[2]:.3f}" for e in h))

    def gap(z, where, t, c, b=AU):
        d = np.array([value((z, where, CO, s), c, t)[2] - value((z, where, b, s), c, t)[2] for s in seeds[z]])
        e = np.mean([spread((z, where, CO, s), c, t) - spread((z, where, b, s), c, t) for s in seeds[z]], 0)
        low, high = np.percentile(e, (2.5, 97.5))
        return d, low, f"{d.mean():+.3f} [{low:+.3f}, {high:+.3f}] ({', '.join(f'{q:+.3f}' for q in d)})"

    a, b = gap("1 mm", "code", "OTHER", OUT), gap("2 mm", "code", "OTHER", OUT)
    aa2 = int((a[0] > 0).sum() + (b[0] > 0).sum()) >= 8 and a[0].mean() >= .018 and b[0].mean() >= .027 and min(a[1], b[1]) > 0
    said.append(f"aa2 {'HOLDS' if aa2 else 'FAILS'}: codes, one scan says the other's side: 1 mm {a[2]}; 2 mm {b[2]}")
    c, d = gap("2 mm", "inside", "MEAN", OUT), gap("2 mm", "inside", "OTHER", OUT)
    said += [f"aa3 {'HOLDS' if c[0].min() >= .05 else 'FAILS'}: inside, both scans, mean of the sides, 2 mm: {c[2]}", f"aa4 {'HOLDS' if d[0].min() >= .025 else 'FAILS'}: inside, one scan says the other's side, 2 mm: {d[2]}"]
    lines += ["contrastive minus the other network, group .4 to .6"] + [f"  {t}, {z}, {where}, minus {n}: " + "; ".join(f"{c}: {gap(z, where, t, c, n)[2]}" for c in (NO, OUT)) for t in ("OTHER", "MEAN", "DIFF") for z in seeds for where in ("code", "inside") for n in (AU, UN)]
    lines.append("smallest penalty wins, share of targets (all sets, mean and highest): " + "; ".join(f"{c}: {np.mean([q[c, t][2] for q in two.values() for t in (*OTHER, 'MEAN', 'DIFF')]):.3f}, {max(q[c, t][2] for q in two.values() for t in (*OTHER, 'MEAN', 'DIFF')):.3f}" for c in (NO, OUT)))
    lines.append("scrambled people, mean R2 of the 300: " + "; ".join(f"{k[1]} {k[2]}: " + ", ".join(f"{c}, {t} {two[k][c, t][0].mean():+.3f}" for c in (NO, OUT) for t in (*OTHER, "MEAN", "DIFF")) for k in two if k[0] == "scrambled"))
    (out / "scanner.txt").write_text("\n".join([*said, *lines]) + "\n")

    # blind418, the check without FreeSurfer
    todo = [(n, v, t) for n in ("usual 42", "L2 42") for v in (0, 1) for t in (False, True)]
    got = Parallel(n_jobs=jobs)(delayed(blind)(A / "stage418b", *q) for q in todo)
    if max(g[2] for g in got if g[2] is not None) > 1e-3:
        raise SystemExit("A CHECK FAILS: blind418's readings do not come out again")
    lines += ["", "BLIND418, code alone, averages out: reading, share of targets with the smallest penalty"] + [f"{'usual' if n[0] == 'u' else 'second task'}, {OTHER[v]}{', scrambled people' if t else ''}: {g[0]:+.3f}, {g[1]:.3f}" for (n, v, t), g in zip(todo, got)]
    lines.append("Known limits: the 8 mm layer was picked on the 272 people; sites without training people keep their average; motion and drift aren't in the columns.")
    (out / "scanner.txt").write_text("\n".join([*said, *lines]) + "\n")
    print("\n".join([*said, *lines]) + "\nBENDS AA DONE", flush=True)


if __name__ == "__main__":
    import scanner_bends
    scanner_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
