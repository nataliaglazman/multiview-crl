"""Second version of the check without FreeSurfer (rules: RULES-2.md). numpy and scipy only.

Question: of what the region networks find in one region only, and in both scans, how much does the whole-brain code hold?

    python check2.py safety 1000 20 out.jsonl     made-up codes (no scans): 20 worlds in which the whole-brain code holds everything,
                                                  and the same worlds with three quarters of the local factors missing from it
    python check2.py real codes.npz out.json      saved codes. codes.npz holds reg and whole, both (runs, 2 scans, people, 512),
                                                  is_new (people,), and optionally more whole-brain codes named extra_<name>
Prints and saves averages and intervals only, no person's values.
"""
import sys, time, json
import numpy as np
from scipy.linalg import eigh

LAMBDAS_READER = 10.0 ** np.arange(-4, 3)
LAMBDAS_OWN = 10.0 ** np.arange(0, 6)


def standardise(X, ref):
    return (X - X[ref].mean(0)) / X[ref].std(0)


def own_part(R, regions=16, folds=5, seed=5):
    """what is left of each region's units after a ridge on the other regions' units (same run, same scan); every person is predicted from other people"""
    n, d = R.shape; w = d // regions; out = np.zeros_like(R); parts = np.array_split(np.random.default_rng(seed).permutation(n), folds)
    for r in range(regions):
        ix = np.arange(w * r, w * r + w); X = np.delete(R, ix, 1); Q = R[:, ix]
        for te in parts:
            fit = np.setdiff1d(np.arange(n), te); m, s = X[fit].mean(0), X[fit].std(0); A = (X[fit] - m) / s; mu = Q[fit].mean(0); Y = Q[fit] - mu
            v, V = eigh(A.T @ A, driver="evd"); v = np.clip(v, 0, None); c = V.T @ (A.T @ Y); yy = (Y ** 2).sum(0)
            best = np.full(w, np.inf); co = np.zeros((A.shape[1], w))
            for lam in LAMBDAS_OWN:                                            # penalty by generalised cross-validation, one per unit
                g = 1 / (v + lam); df = (v * g).sum(); rss = yy - 2 * (c ** 2 * g[:, None]).sum(0) + (c ** 2 * (v * g * g)[:, None]).sum(0)
                gcv = rss / (len(fit) - df) ** 2; b = gcv < best; best[b] = gcv[b]; co[:, b] = (c * g[:, None])[:, b]
            out[np.ix_(te, ix)] = Q[te] - (((X[te] - m) / s) @ (V @ co) + mu)
    return out


def read(X, Q, new, seed=0, shuffle=None):
    """the reader of Appendix A.3: ridge, then a Gaussian-kernel ridge on what is left; penalties by leave-one-out for each target;
    five folds of the new people, each read by a reader taught on everyone else. Returns predictions for the new people."""
    n = len(X); old = np.setdiff1d(np.arange(n), new); X = standardise(X, old) / np.sqrt(X.shape[1])
    if shuffle is not None: X = X[np.random.default_rng(shuffle).permutation(n)]
    sq = (X ** 2).sum(1); K1 = X @ X.T; D = sq[:, None] + sq - 2 * K1; K2 = np.exp(-D / np.median(D)); pred = np.zeros((len(new), Q.shape[1]))
    for f in np.array_split(np.random.default_rng(seed).permutation(len(new)), 5):
        te = new[f]; fit = np.setdiff1d(np.arange(n), te); m = Q[fit].mean(0); res = Q[fit] - m; out = np.zeros((len(te), Q.shape[1]))
        for K in (K1, K2):
            v, U = eigh(K[np.ix_(fit, fit)], driver="evd"); v = np.clip(v, 0, None); Uy = U.T @ res; U2 = U ** 2
            best = np.full(Q.shape[1], np.inf); co = np.zeros_like(res); left = np.zeros_like(res)
            for lam in LAMBDAS_READER:
                h = v / (v + lam); e = (res - U @ (h[:, None] * Uy)) / (1 - U2 @ h)[:, None]; s = (e ** 2).mean(0); b = s < best; best[b] = s[b]
                if b.any(): co[:, b] = (Uy / (v + lam)[:, None])[:, b]; left[:, b] = e[:, b]
            use = best < (res ** 2).mean(0); out[:, use] += K[np.ix_(te, fit)] @ (U @ co[:, use]); res = np.where(use, left, res)
        pred[f] = out + m
    return pred


def scramble(X, old, seed, hidden=1088, gain=1.5):
    """a random curved map of 512 numbers into 512 new ones: the result holds what the input holds, in a mixed form"""
    r = np.random.default_rng(seed); X = standardise(X, old); d = X.shape[1]
    A = r.standard_normal((d, hidden)) / np.sqrt(d); b = r.uniform(-1, 1, hidden); C = r.standard_normal((hidden, d)) / np.sqrt(hidden)
    return np.tanh(gain * X @ A + b) @ C


def errors(Q, P, new):
    """per new person: squared error and squared distance from the mean, summed over the targets"""
    y = Q[new]; return ((y - P) ** 2).sum(1), ((y - y.mean(0)) ** 2).sum(1)


def r2(e): return 1 - e[0].sum() / e[1].sum()


def score(target_code, inputs, new, seed=0, shuffle=None):
    """target_code: one region run, one scan. inputs: dict of codes of the OTHER scan. Returns errors for the own part and for everything."""
    T = standardise(target_code, new); O = own_part(T); d = T.shape[1]; out = {}
    for k, X in inputs.items():
        P = read(X, np.concatenate([O, T], 1), new, seed, shuffle); out[k] = (errors(O, P[:, :d], new), errors(T, P[:, d:], new))
    return out, float((O[new] ** 2).mean())


def shares(per_direction, a, b, part, rng, draws=1000):
    """share = R2 from input a / R2 from input b, the mean of the two directions, with a 95% interval over the new people (readers not refitted)"""
    n = len(per_direction[0][a][part][0]); num = lambda ix: np.mean([1 - d[a][part][0][ix].sum() / d[a][part][1][ix].sum() for d in per_direction]); den = lambda ix: np.mean([1 - d[b][part][0][ix].sum() / d[b][part][1][ix].sum() for d in per_direction])
    al = np.arange(n); bo = [rng.integers(0, n, n) for _ in range(draws)]; s = np.array([num(i) / den(i) for i in bo]); df = np.array([den(i) - num(i) for i in bo])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(share=float(num(al) / den(al)), interval=q(s), difference=float(den(al) - num(al)), difference_interval=q(df), r2=[float(num(al)), float(den(al))])


def fires(s_second, s_scrambled):
    """one run lacks things: the share is at most .50, its interval ends below .70, and the code tells less than the scrambled second run"""
    return bool(s_second["share"] <= .50 and s_second["interval"][1] < .70 and s_scrambled["difference_interval"][0] > 0)


# ---------------------------------------------------------------- made-up codes
def world(seed, missing=.75, ntr=1121, nnew=431):
    """T1 and FLAIR show every factor with some error. New people: the two codes carry separate errors. Training people: most of the error is the same
    in both codes (memorised, different in every run), because training brought the pair together. Six factors show everywhere, the others in one region
    and half of them in its neighbour too. The whole-brain code of a complete world holds all factors, in a mixed and bent form."""
    p = np.random.default_rng(500000 + seed); K = int(p.integers(60, 201)); rb, wb = p.uniform(.1, 1, 2); rg, wg = p.uniform(1.5, 3, 2); rn = p.uniform(.35, .5); wn = rn * p.uniform(.75, 1.05)
    rs, ws = p.uniform(.1, .8, 2); mem = p.uniform(.8, .95); rel = p.uniform(.2, .8); kin = p.uniform(0, .9)
    rng = np.random.default_rng(seed); n = ntr + nnew; tr = np.arange(ntr); z = rng.standard_normal((n, K)); sig = np.exp(rng.uniform(-rel, rel, K)); scan = [rng.standard_normal((n, K)) * sig for _ in range(2)]

    def maps(i, o):
        h = 64 + 2 * i; return rng.standard_normal((i, h)) / np.sqrt(i), rng.uniform(-1, 1, h), rng.standard_normal((h, o)) / np.sqrt(h), rng.standard_normal((i, o)) / np.sqrt(i)

    def networks(S, o, bend, gain, noise, spread, runs):
        S = np.asarray(S); common = maps(len(S), o); st0 = rng.normal(0, spread, len(S)); outs = []
        for _ in range(runs):                                                  # kin: how alike two runs are
            st = np.exp(np.sqrt(kin) * st0 + np.sqrt(1 - kin) * rng.normal(0, spread, len(S))); A, b, C, L = [np.sqrt(kin) * s + np.sqrt(1 - kin) * q for s, q in zip(common, maps(len(S), o))]
            own = [rng.standard_normal((n, len(S))) for _ in range(2)]; M = rng.standard_normal((n, len(S))); two = []
            for a in range(2):
                err = .7 * scan[a][:, S] + .7 * own[a] * sig[S]; err[tr] = np.sqrt(1 - mem) * err[tr] + np.sqrt(mem) * M[tr] * sig[S]
                x = (z[:, S] + noise * err) * st; hh = np.tanh(gain * x @ A + b) @ C; l = x @ L; two.append((1 - bend) * l / l.std(0) + bend * hh / hh.std(0))
            outs.append(two)
        return outs
    glob = np.arange(6); loc = np.array_split(np.arange(6, K), 16); per = [networks(np.r_[glob, loc[r], loc[(r + 1) % 16][:max(1, len(loc[r]) // 2)]], 32, rb, rg, rn, rs, 2) for r in range(16)]
    reg = [[np.concatenate([per[r][run][a] for r in range(16)], 1) for a in range(2)] for run in range(2)]
    lost = set(rng.choice(np.arange(6, K), int(round(missing * (K - 6))), replace=False).tolist())
    whole = dict(complete=networks(np.arange(K), 512, wb, wg, wn, ws, 1)[0], lacking=networks([k for k in range(K) if k not in lost], 512, wb, wg, wn, ws, 1)[0])
    return reg, whole, np.arange(ntr, n), dict(factors=K, bend=[round(rb, 2), round(wb, 2)], gain=[round(rg, 1), round(wg, 1)], noise=[round(rn, 2), round(wn, 2)], runs_alike=round(kin, 2), memorised=round(mem, 2))


def match(two, ix): return float(np.mean([np.corrcoef(two[0][ix, k], two[1][ix, k])[0, 1] for k in range(two[0].shape[1])]))


def safety(first, count, path):
    rows = []
    for seed in range(first, first + count):
        t = time.time(); reg, whole, new, info = world(seed); old = np.setdiff1d(np.arange(len(reg[0][0])), new); a = seed % 2; o = 1 - a
        out, _ = score(reg[0][a], dict(second=reg[1][o], scrambled=scramble(reg[1][o], old, seed), complete=whole["complete"][o], lacking=whole["lacking"][o]), new)
        rng = np.random.default_rng(seed); row = dict(seed=seed, **info, match_new=[round(match(reg[0], new), 2), round(match(whole["complete"], new), 2)])
        for k in ("complete", "lacking"):
            s, h = shares([out], k, "second", 0, rng), shares([out], k, "scrambled", 0, rng); row[k] = dict(share=round(s["share"], 3), interval=[round(q, 2) for q in s["interval"]], of_scrambled=round(h["share"], 2), fires=fires(s, h), share_of_everything=round(shares([out], k, "second", 1, rng)["share"], 2))
        row["second_r2"] = round(s["r2"][1], 3); row["seconds"] = round(time.time() - t); rows.append(row); print(json.dumps(row), flush=True); open(path, "a").write(json.dumps(row) + "\n")
    low = min(r["complete"]["share"] for r in rows); hit = sum(r["lacking"]["fires"] for r in rows); false = sum(r["complete"]["fires"] for r in rows)
    print(f"complete codes: lowest share {low:.2f}, false alarms {false} of {count} | codes that lack three quarters: found in {hit} of {count}")
    print("SAFETY TEST", "PASSED" if low > .55 and false == 0 and hit >= .9 * count else "FAILED")


def real(path, out_path):
    f = np.load(path); reg, whole, new = f["reg"], f["whole"], np.where(f["is_new"])[0]; n = reg.shape[2]; old = np.setdiff1d(np.arange(n), new); runs = len(reg); extra = [k for k in f.files if k.startswith("extra_")]; rows = []
    for i in range(runs):
        j = (i + 1) % runs; per = []
        for a in range(2):
            o = 1 - a; inputs = dict(second=reg[j][o], scrambled=scramble(reg[j][o], old, i), whole=whole[i][o]); inputs.update({k: f[k][min(i, len(f[k]) - 1)][o] for k in extra})
            out, ownvar = score(reg[i][a], inputs, new); per.append(out)
            if i == 0 and a == 0: sh, _ = score(reg[i][a], dict(second=reg[j][o], whole=whole[i][o]), new, shuffle=1); shuffled = {k: float(r2(v[0])) for k, v in sh.items()}
        rng = np.random.default_rng(i); row = dict(run=i, own_part_of_variance=ownvar)
        for part, name in ((0, "own_part"), (1, "everything")): row[name] = {f"{k}_of_{b}": shares(per, k, b, part, rng) for k in ["whole"] + extra for b in ("second", "scrambled")}; row[name]["scrambled_of_second"] = shares(per, "scrambled", "second", part, rng)
        rows.append(row)
    ok = all(abs(v) < .01 or v < 0 for v in shuffled.values()) and all(r["own_part"]["whole_of_second"]["r2"][1] >= .05 for r in rows)
    fire = [fires(r["own_part"]["whole_of_second"], r["own_part"]["whole_of_scrambled"]) for r in rows]; sh = sorted(r["own_part"]["whole_of_second"]["share"] for r in rows)
    verdict = "cannot tell (a check failed)" if not ok else "the whole-brain code lacks things that both scans show" if all(fire) else "no sign of it" if sh[1] >= .75 else "small or unclear"
    res = dict(verdict=verdict, checks_pass=ok, shuffled=shuffled, rows=rows); json.dump(res, open(out_path, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "safety": safety(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else: real(sys.argv[2], sys.argv[3])
