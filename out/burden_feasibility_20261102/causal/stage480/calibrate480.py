"""Is stage 388's region test fair for codes whose T1 and FLAIR halves agree less (small matches, fine detail)? Made-up worlds only, no real code.
Each world: the regions of stage 388's own worlds; whole-brain codes that hold all factors / lack half / lack three quarters, each with and without PRIVATE factors
(things only one scan shows), as many as bring the agreement of single numbers in new people from about .82 to about .65, what stage 474 measured (usual .82, repaired .65-.66).
    python calibrate480.py FIRST COUNT OUT.jsonl"""
import json, sys, time
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "stage388/version-2"))
import check2 as C


def world(seed, ntr=1121, nnew=431):
    p = np.random.default_rng(500000 + seed); K = int(p.integers(60, 201)); rb, wb = p.uniform(.1, 1, 2); rg, wg = p.uniform(1.5, 3, 2); rn = p.uniform(.35, .5); wn = rn * p.uniform(.75, 1.05)
    rs, ws = p.uniform(.1, .8, 2); mem = p.uniform(.8, .95); rel = p.uniform(.2, .8); kin = p.uniform(0, .9); low = p.uniform(0, .4)
    rng = np.random.default_rng(seed); n = ntr + nnew; tr = np.arange(ntr); z = rng.standard_normal((n, K)); sig = np.exp(rng.uniform(-rel, rel, K)); scan = [rng.standard_normal((n, K)) * sig for _ in range(2)]

    def maps(i, o):
        h = 64 + 2 * i; return rng.standard_normal((i, h)) / np.sqrt(i), rng.uniform(-1, 1, h), rng.standard_normal((h, o)) / np.sqrt(h), rng.standard_normal((i, o)) / np.sqrt(i)

    def networks(S, o, bend, gain, noise, spread, runs, private=0, mem=mem):
        S = np.asarray(S); k = len(S) + private; common = maps(k, o); st0 = rng.normal(0, spread, k); outs = []
        alone = [rng.standard_normal((n, private)) for _ in range(2)]
        for _ in range(runs):
            st = np.exp(np.sqrt(kin) * st0 + np.sqrt(1 - kin) * rng.normal(0, spread, k)); A, b, D, L = [np.sqrt(kin) * s + np.sqrt(1 - kin) * q for s, q in zip(common, maps(k, o))]
            own = [rng.standard_normal((n, len(S))) for _ in range(2)]; M = rng.standard_normal((n, len(S))); two = []
            for a in range(2):
                err = .7 * scan[a][:, S] + .7 * own[a] * sig[S]; err[tr] = np.sqrt(1 - mem) * err[tr] + np.sqrt(mem) * M[tr] * sig[S]
                x = np.concatenate([z[:, S] + noise * err, alone[a]], 1) * st; hh = np.tanh(gain * x @ A + b) @ D; l = x @ L; two.append((1 - bend) * l / l.std(0) + bend * hh / hh.std(0))
            outs.append(two)
        return outs
    glob = np.arange(6); loc = np.array_split(np.arange(6, K), 16); per = [networks(np.r_[glob, loc[r], loc[(r + 1) % 16][:max(1, len(loc[r]) // 2)]], 32, rb, rg, rn, rs, 2) for r in range(16)]
    reg = [[np.concatenate([per[r][run][a] for r in range(16)], 1) for a in range(2)] for run in range(2)]
    order = rng.permutation(np.arange(6, K)); whole = {}
    for name, miss in (("complete", 0), ("half", .5), ("quarter", .75)):
        keep = np.setdiff1d(np.arange(K), order[:int(round(miss * (K - 6)))])
        whole[name] = networks(keep, 512, wb, wg, wn, ws, 1)[0]
        whole[name + "_private"] = networks(keep, 512, wb, wg, wn, ws, 1, private=int(round(.3 * len(keep))), mem=low)[0]
    return reg, whole, np.arange(ntr, n), K


for seed in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
    t = time.time(); reg, whole, new, K = world(seed); old = np.setdiff1d(np.arange(len(reg[0][0])), new); a = seed % 2; o = 1 - a
    out, _ = C.score(reg[0][a], dict(second=reg[1][o], scrambled=C.scramble(reg[1][o], old, seed), **{k: v[o] for k, v in whole.items()}), new)
    rng = np.random.default_rng(seed); row = dict(seed=seed, factors=K, match={k: round(C.match(v, new), 2) for k, v in whole.items()})
    for k in whole:
        s, h = C.shares([out], k, "second", 0, rng), C.shares([out], k, "scrambled", 0, rng)
        row[k] = dict(share=round(s["share"], 3), top=round(s["interval"][1], 3), fires=C.fires(s, h))
    row["seconds"] = round(time.time() - t); open(sys.argv[3], "a").write(json.dumps(row) + "\n")
