"""Stage 439, follow-up (rules: RULES_FOLLOW.md).
  python follow439.py make             the made-up scans (500 people) and the table of people, on /data
  python follow439.py nets [--jobs 5]
  python follow439.py print"""
import csv
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

import score439 as S
import warm  # stage 442's, before prep439 puts the older one of the root folder first

assert "stage442" in warm.__file__
W = S.R / "follow"
KINDS, SEEDS, N = ("tunedcon", "contrastive", "tuned", "CF", "AF"), S.SEEDS, 500
TABLES = Path.home() / "projects/siemens/data_adni"


def day(s):
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def make():
    import torch

    import disturb442
    import move442
    from adni439 import ids

    torch.set_num_threads(8)
    W.mkdir(exist_ok=True)
    who, _ = ids()
    who, rows = np.concatenate(who), np.load(S.L / "scan_rows.npy")
    anchors = {r["subject"]: r for r in csv.DictReader(open(S.L / "anchors.csv"))}
    born, sex, dx = {}, {}, {}
    for r in csv.DictReader(open(TABLES / "demographics.csv")):
        if r["PTDOBYY"][:4].isdigit():
            born[r["PTID"]] = int(r["PTDOBYY"][:4])
        if r["PTGENDER"] in ("1", "2"):
            sex[r["PTID"]] = int(r["PTGENDER"])
    for r in csv.DictReader(open(TABLES / "diagnosis.csv")):
        a, b = day(r["EXAMDATE"]), day(anchors.get(r["PTID"], {}).get("t1_date", ""))
        if a and b and r["DIAGNOSIS"][:1] in ("1", "2", "3") and abs((a - b).days) <= 365:
            dx.setdefault(r["PTID"], []).append((abs((a - b).days), int(r["DIAGNOSIS"][:1])))
    scan = {s: day(r["t1_date"]) for s, r in anchors.items()}
    m = np.load(S.L / "models.npz")
    model = dict(zip(m["rows"].tolist(), m["model"].tolist()))
    num = lambda s: float(s) if s not in ("", None) else np.nan
    age = np.array([scan[s].year + scan[s].timetuple().tm_yday / 365 - born[s] - 0.5 if scan.get(s) and s in born else np.nan for s in who[rows]])
    np.savez(W / "people.npz", rows=rows, age=age, sex=np.array([sex.get(s, np.nan) for s in who[rows]], float), icv=np.array([num(anchors.get(s, {}).get("icv")) for s in who[rows]]), dx=np.array([min(dx[s])[1] if s in dx else 0 for s in who[rows]]), model=np.array([model.get(int(r), "").replace("magnetom ", "") for r in rows]))
    p = np.load(W / "people.npz")
    print("people", len(rows), "diagnosis", Counter(p["dx"].tolist()), "missing age, sex, head size", [int(np.isnan(p[k]).sum()) for k in ("age", "sex", "icv")])
    assert (rows[:N] < 1121).all()
    bank = {v: np.load(S.L / f"scan_{v}.npy", mmap_mode="r") for v in S.VIEWS}
    out = {k: np.lib.format.open_memmap(W / f"{k}.npy", "w+", np.float16, (N, 96, 96, 96)) for k in ("moved_t1", "look0_t1", "look1_t1", "look0_flair", "look1_flair")}
    rng = np.random.default_rng([439, 1])
    for i in range(0, N, 20):
        x = {v: torch.from_numpy(np.asarray(bank[v][i : i + 20], np.float32)) for v in S.VIEWS}
        out["moved_t1"][i : i + 20] = move442.apply(x["t1"][:, None], move442.plan(len(x["t1"]), 1.0, 96, rng, still=0.0, strength=1.0))[:, 0].numpy()
        for v in S.VIEWS:
            for n in (0, 1):
                g = torch.Generator().manual_seed(int(rng.integers(2**62)))
                out[f"look{n}_{v}"][i : i + 20] = disturb442.look(x[v], generator=g, **disturb442.STRONG).numpy()
    print("MADE", {k: float(np.mean([np.array_equal(a[i], bank["flair" if "flair" in k else "t1"][i]) for i in range(N)])) for k, a in out.items()}, "(share unchanged)")


def reader(x, y, held, new, dirs):
    """score439.reader on codes with ``dirs(left out rows)`` taken out: in every fold the directions are learned without its people."""
    fit = np.flatnonzero(~held)

    def solve(v, a, tests, pick=None):
        off = lambda z: z - (z @ v.T) @ v
        z0 = off(x[a])
        m, s, c = z0.mean(0), z0.std(0) + 1e-9, y[a].mean(0)
        z = (z0 - m) / s
        e, u = np.linalg.eigh(z @ z.T / z.shape[1])
        e, uy = np.maximum(e, 0), u.T @ (y[a] - c)
        ks = [((off(t) - m) / s) @ z.T / z.shape[1] @ u for t in tests]
        if pick is None:
            return np.stack([ks[0] @ (uy / (e + r)[:, None]) + c for r in S.RIDGE])
        return [k @ (uy / (e[:, None] + S.RIDGE[pick][None])) + c for k in ks]

    err = np.zeros((len(S.RIDGE), y.shape[1]))
    for f in range(S.FOLDS):
        out = fit[np.arange(len(fit)) % S.FOLDS == f]
        err += ((solve(dirs(out), np.setdiff1d(fit, out), [x[out]]) - y[out]) ** 2).sum(1)
    return solve(dirs(fit[:0]), fit, [x[held], new], err.argmin(0))


def main_directions(d, k):
    return np.linalg.svd(d, full_matrices=False)[2][:k]


def average_first(d, k):
    v = d.mean(0, keepdims=True) / np.linalg.norm(d.mean(0))
    return v if k == 1 else np.vstack([v, main_directions(d - (d @ v.T) @ v, k - 1)])


def models(z, p, keep, least=20):
    """The average code per scanner model after age, sex, head size and diagnosis; less the mean of the averages."""
    ok = keep & np.isfinite(p["age"] + p["sex"] + p["icv"]) & (p["dx"] > 0) & (p["model"] != "")
    n = Counter(p["model"][ok].tolist())
    use = np.flatnonzero(ok & np.isin(p["model"], [m for m, c in n.items() if c >= least]))
    c = np.column_stack([np.ones(len(use)), *[(p[k][use] - p[k][use].mean()) / p[k][use].std() for k in ("age", "sex", "icv")], p["dx"][use] == 2, p["dx"][use] == 3]).astype(float)
    r = z[use] - c @ np.linalg.lstsq(c, z[use], rcond=None)[0]
    a = np.stack([r[p["model"][use] == m].mean(0) for m in sorted(set(p["model"][use]))])
    return a - a.mean(0), {m: int((p["model"][use] == m).sum()) for m in sorted(set(p["model"][use]))}


def one(kind, seed):
    import torch
    from scipy.stats import ttest_ind

    path = W / f"{kind}_{seed}.json"
    if path.exists():
        return
    torch.set_num_threads(2)
    q0, at, rows = S.scans()
    y, held, p = q0["y"].astype(float), q0["held"], dict(np.load(W / "people.npz"))
    code = {}
    for v in S.VIEWS:
        net, res = S.network(kind, seed, v)
        bank, files = np.load(S.L / f"scan_{v}.npy", mmap_mode="r"), [r["file"] for r in rows if r["view"] == v]
        code["all", v] = S.encode(net, res, lambda j: bank[j], len(bank))[0].astype(float)
        code["public", v] = S.encode(net, res, lambda j: np.load(files[j])["x"], len(files))[0].astype(float)
        for k in ("moved", "look0", "look1") if v == "t1" else ("look0", "look1"):
            a = np.load(W / f"{k}_{v}.npy", mmap_mode="r")
            code[k, v] = S.encode(net, res, lambda j: a[j], N)[0].astype(float)
    side = lambda k: np.hstack([code[k, v] for v in S.VIEWS])
    keys, i, j = S.both(rows)
    b = S.index(rows, "t1")
    bkeys, out = [k for k in b if k[0] == "B"], {}
    train = p["rows"] < 1121
    who_fit = at  # the readers' people as places among all scans here
    for s, x, new, names, pairs in (("B", code["all", "t1"], code["public", "t1"][[b[k] for k in bkeys]], bkeys, S.movement), ("A", side("all"), np.hstack([code["public", "t1"][i], code["public", "flair"][j]]), keys, S.scanners)):
        sd, text = x[at[~held]].std(0) + 1e-9, ["|".join(k) for k in names]
        z, new = x / sd, new / sd
        people, base = pairs(text, new)
        w = S.weights(len(people))
        off_people = lambda left: ~np.isin(np.arange(len(z)), who_fit[left])
        none = lambda left: np.zeros((1, z.shape[1]))
        ways = {"before": none}
        if s == "B":
            d = code["moved", "t1"] / sd - z[:N]
            for k in (1, 2, 4):
                ways[f"M1_{k}"] = lambda left, k=k: average_first(d[off_people(left)[:N]], k)
            real = base[0][1]
            out["cosine"] = float(d.mean(0) @ real.mean(0) / np.linalg.norm(d.mean(0)) / np.linalg.norm(real.mean(0)))
            out["cosine_random"] = float(np.mean([abs(r @ real.mean(0)) / np.linalg.norm(r) / np.linalg.norm(real.mean(0)) for r in np.random.default_rng([439, 5]).standard_normal((200, N)) @ (z[:N] - z[:N].mean(0))]))
            K, own = 1, average_first(real, 1)
        else:
            a, out["models"] = models(z, p, train)
            K = min(8, len(a) - 1)
            for k in sorted({1, 2, 4, K}):
                ways[f"S1_{k}"] = lambda left, k=k: main_directions(models(z, p, train & off_people(left))[0], k)
            e = np.hstack([(code["look1", v] - code["look0", v]) for v in S.VIEWS]) / sd
            ways["S2_8"] = lambda left: main_directions(e[off_people(left)[:N]], 8)
            own = main_directions(np.vstack([d for _, d in base]), K)
        ways["own"] = lambda left: own  # learned from all volunteers: for the ADNI side only
        zc = z[at[~held]] - z[at[~held]].mean(0)
        for r in range(10):
            v = np.linalg.qr((np.random.default_rng([439, 6, r]).standard_normal((K, len(zc))) @ zc).T)[0].T
            ways[f"random{r}"] = lambda left, v=v: v
        first = None
        ill, well = (np.flatnonzero(p["dx"][at[held]] == k) for k in (3, 1))
        out[f"{s}_dementia"] = [len(ill), len(well)]
        for name, dirs in ways.items():
            a, q = reader(z[at], y, held, new, dirs)
            t = y[held]
            true = a[ill].mean(0) - a[well].mean(0)
            first = true if first is None else first
            got = pairs(text, q / a.std(0))[1]
            f = S.fake(got, w)
            o = dict(F=f.tolist() if name in ("before", "M1_1", f"S1_{K}") else [float(f[0])], units=float(S.fake(pairs(text, q / t.std(0))[1], np.ones((1, len(people))))[0]), r2=float((1 - ((t - a) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)).mean()), slope=float(first @ true / (first @ first)))
            if name in ("before", "M1_1"):
                l = {tuple(k.split("|")): n for n, k in enumerate(text)}
                still, moved = ((q / a.std(0))[[l["B", u, c, "1"] for u in people]] for c in ("standard", "headmotion2")) if s == "B" else (None, None)
                if s == "B":
                    o["spread"] = float((moved - still).std(0).mean())
                    o["wrong"] = [int((ttest_ind(still[g[: len(g) // 2]], moved[g[len(g) // 2 :]], equal_var=False).pvalue < 0.05).sum()) for g in (np.random.default_rng([442, m]).permutation(len(people)) for m in range(200))]
            out[f"{s} {name}"] = o
        best = []
        for m in range(5):
            order = np.random.default_rng([439, m]).permutation(len(people))
            for find, use in ((order[::2], order[1::2]), (order[1::2], order[::2])):
                part = np.vstack([d[np.isin(n, find)] for n, d in base])
                v = average_first(part, 1) if s == "B" else main_directions(part, K)
                a, q = reader(z[at], y, held, new, lambda left: v)
                h = np.zeros((1, len(people)))
                h[0, use] = 1
                best.append(float(S.fake(pairs(text, q / a.std(0))[1], h)[0]))
        out[f"{s} volunteers"] = float(np.mean(best))
        out[f"{s} K"] = K
    path.write_text(json.dumps(out))
    print(kind, seed, "done", flush=True)


def show():
    d = {(k, s): json.loads((W / f"{k}_{s}.json").read_text()) for k in KINDS for s in SEEDS if (W / f"{k}_{s}.json").exists()}
    some = next(iter(d.values()))
    print("scanner models and people:", some["models"], "; dementia and no memory problems in the test people:", some["B_dementia"])
    F = lambda k, w: np.array([d[k, s][w]["F"] for s in SEEDS])
    m = lambda k, w, q: float(np.mean([d[k, s][w][q] for s in SEEDS]))
    for k in [k for k in KINDS if all((k, s) in d for s in SEEDS)]:
        for n, (s, way) in enumerate((("B", "M1_1"), ("A", f"S1_{some['A K']}")), 1):
            x, y = F(k, f"{s} {way}"), F(k, f"{s} before")
            e = x.mean(0) - y.mean(0)
            lo, hi = np.percentile(e[1:], [1.25, 98.75])
            r, r2, r0, low = x.mean(0)[0] / y.mean(0)[0], m(k, f"{s} {way}", "r2"), m(k, f"{s} before", "r2"), int((x[:, 0] < y[:, 0]).sum())
            yes = r <= 0.67 and hi < 0 and low == 3 and r2 >= r0 - 0.02
            print(f"{'QUESTION ' + str(n) + ': ' + ('YES' if yes else 'NO') if k == 'tunedcon' else 'described'}: {k}, {way}: F {x.mean(0)[0]:.4f} against {y.mean(0)[0]:.4f}, ratio {r:.3f}, difference {e[0]:+.4f} [{lo:+.4f}, {hi:+.4f}], {low} of 3, ADNI {r2:.4f} against {r0:.4f}; copies {np.round(x[:, 0], 3).tolist()} against {np.round(y[:, 0], 3).tolist()}")
        for s in "BA":
            for w in [w for w in d[k, 42] if w.startswith(s + " ") and isinstance(d[k, 42][w], dict) and "random" not in w]:
                print(f"   {k} {'movement' if s == 'B' else 'scanner'} {w[2:]}: F {np.mean([d[k, q][w]['F'][0] for q in SEEDS]):.3f}, in measure units {m(k, w, 'units'):.3f}, ADNI {m(k, w, 'r2'):.3f}, dementia difference kept {m(k, w, 'slope'):.3f}" + (f", wrongly different {np.mean([np.mean(d[k, q][w]['wrong']) for q in SEEDS]):.0f}, single people's spread {m(k, w, 'spread'):.3f}" if "wrong" in d[k, 42][w] else ""))
            r = [[d[k, q][f"{s} random{n}"] for n in range(10)] for q in SEEDS]
            print(f"   {k} {'movement' if s == 'B' else 'scanner'} random: F {np.mean([[a['F'][0] for a in b] for b in r]):.3f}, ADNI {np.mean([[a['r2'] for a in b] for b in r]):.3f}, dementia kept {np.mean([[a['slope'] for a in b] for b in r]):.3f}; volunteers' own, other half: F {np.mean([d[k, q][f'{s} volunteers'] for q in SEEDS]):.3f}")
        print(f"   {k} cosine of made-up and real movement {np.mean([d[k, q]['cosine'] for q in SEEDS]):.3f} (size for random directions {np.mean([d[k, q]['cosine_random'] for q in SEEDS]):.3f})")
    for s, way in (("B", "M1_1"), ("A", f"S1_{some['A K']}")):
        for a, b in (("tunedcon", "tuned"), ("contrastive", "tuned"), ("CF", "AF")):
            if (a, 42) in d and (b, 42) in d:
                for w in ("before", way):
                    e = F(a, f"{s} {w}").mean(0) - F(b, f"{s} {w}").mean(0)
                    print(f"{'movement' if s == 'B' else 'scanner'}, {w}: {a} - {b}: {e[0]:+.4f} [{np.percentile(e[1:], 2.5):+.4f}, {np.percentile(e[1:], 97.5):+.4f}] (95%)")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    elif sys.argv[1] == "nets":
        from joblib import Parallel, delayed

        import follow439 as me

        Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv) > 3 else 4)(delayed(me.one)(k, s) for k in KINDS for s in SEEDS)
    else:
        show()
