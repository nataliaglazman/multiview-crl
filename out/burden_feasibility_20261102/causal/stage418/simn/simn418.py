"""Stage 418, attempt N (rules: RULES_N.md): local detail beside the paper's own simulated codes. Processor only, nothing is trained.
  python simn418.py detail BANK...       the added numbers of a bank's people -> STORE/detail_BANK.npz
  python simn418.py checks WORKERS       people, codes, the paper's causal test repeated, shuffled people -> checks.json
  python simn418.py reads|bias|graph WORKERS   -> reads.json, bias.json, graph.json
  python simn418.py answer               -> answer.txt"""
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(S.parent), str(D), str(D.parents[1])]
sys.path += [str(C / f"stage{k}") for k in ("409", "355", "340", "343", "345", "330", "384", "406", "400", "326", "303", "96")]
OUT = Path(os.environ.get("SN_OUT", S))
STORE, TRAIN, SMALL = Path(os.environ.get("SN_STORE", "/data/natalia/stage418_simn")), 2000, bool(os.environ.get("SN_FEW"))
FEW = 1 if os.environ.get("SN_FEW") else 5   # 32 and 512 numbers: the first five runs of each width
SCANS, KS, BAR, DRAWS = ("T1", "FLAIR"), (512, 128, 32), .40, 10000
OLD = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos{}_abl_codebatch_predict1_c{}_20k_a100_s{}.npz"
NET = "stage{}/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_{}_codebatch_predict0_c{}_20k_s{}.npz"
TEN, FULL = range(6, 16), (*range(36, 41), *range(66, 76))
BANKS = {"s295a40": D / "bank_causal_nofield_fixedpos_s295a40", "s302a": D / "bank_causal_nofield_fixedpos_s302a", "s283l": STORE / "s283l", "s279s1": STORE / "s279s1"}
COMPLETE = {"sulcal": {10: [OLD.format("", 10, s) for s in FULL], 8: [OLD.format("_s279m", 8, s) for s in TEN]}, "spot": {w: [OLD.format("_s283h", w, s) for s in TEN] for w in (9, 11)}}
CASES = {  # name: factor, bank, incomplete codes by width, complete reference by width
    "sulcal 40%": ("sulcal", "s295a40", {w: [OLD.format("_s295a40", w, s) for s in TEN] for w in (10, 8)}, COMPLETE["sulcal"]),
    "spot": ("spot", "s283l", {w: [OLD.format("_s283l", w, s) for s in TEN] for w in (9, 11)}, COMPLETE["spot"]),
    "sulcal 5%": ("sulcal", "s279s1", {w: [OLD.format("_s279s1", w, s) for s in TEN] for w in (10, 8)}, COMPLETE["sulcal"]),
    "caused spot": ("spot", "s302a", {11: [NET.format(302, "s302a", 11, s) for s in range(6, 21)]}, {}),
}
SECOND = [NET.format(326, "s295a40", 10, s) for s in range(16, 21)]   # the simpler network, which holds sulcal width at 40%
ADD = ("", "t128", "p128", "t32", "p32", "t512", "p512")
if SMALL:
    CASES = {k: (f, b, {w: x[:2] for w, x in i.items()}, {w: x[:2] for w, x in c.items()}) for k, (f, b, i, c) in CASES.items()}


def say(*a, t0=time.time()):
    print(f"{time.time() - t0:5.0f} s", *a, flush=True)


def write(name, x):
    (OUT / f".{name}").write_text(json.dumps(x, indent=1) + "\n")
    os.replace(OUT / f".{name}", OUT / name)


def detail(names):
    """Local detail (t) and plain patterns (p) of the new people, each number at equal spread over the training people."""
    import local418 as L
    import look418 as K

    for b in names:
        out, K.N_FIT = {}, 40 if SMALL else TRAIN
        for scan, f in zip(SCANS, ("t1_04", "flair")):
            x = np.concatenate([np.asarray(np.load(BANKS[b] / f"{s}_{f}.npy", mmap_mode="r")[: 40 if SMALL and s == "train" else None], np.float32) for s in ("train", "test")])
            shape = x.shape[1:]
            (at, x), = K.flat([x])
            for kind, y in (("p", lambda: x), ("t", lambda: L.seven(at, x, shape, own=False))):
                n = L.numbers(y(), max(KS))
                fit = n[: K.N_FIT]
                n = (n - fit.mean(0)) / fit.std(0)
                if not np.isfinite(n).all():
                    raise SystemExit("A CHECK FAILS: not finite")
                out[f"{kind}|{scan}"] = n[K.N_FIT:]
            say(b, scan, "made")
        np.savez(STORE / f"detail_{b}.npz", **out)


def code(file):
    with np.load(C / file, allow_pickle=False) as d:
        m = json.loads(str(d["meta"]))
        x = {v: d[k].astype(float) for v, k in zip(SCANS, ("emb_view1", "emb_view2"))}
        return x, d["z_content"].astype(float), d["z_own"].astype(float), d["causal_adj"].astype(int), m["content_factor_names"]


def added(bank, what):
    """what: t128 and so on, or nothing."""
    if not what:
        return None
    if SMALL:   # tests only: made-up numbers, so that a test shows nothing
        rng = np.random.default_rng([1, what[0] == "t"])
        return {v: rng.normal(size=(1000, 512))[:, : int(what[1:])] for v in SCANS}
    with np.load(STORE / f"detail_{bank}.npz") as d:
        return {v: d[f"{what[0]}|{v}"][:, : int(what[1:])] for v in SCANS}


def arms(described=True):
    """(case, label, code file or None, added): every arm; label: missing WIDTH, complete WIDTH, second, none."""
    out = []
    for case, (_, _, old, full) in CASES.items():
        ruled = case in ("sulcal 40%", "spot")
        for w, files in old.items():
            out += [(case, f"missing {w}", f, a) for i, f in enumerate(files) for a in (ADD if ruled and i < FEW else ADD[:3])]
        if ruled:
            for w, files in full.items():
                out += [(case, f"complete {w}", f, a) for f in files for a in ("",)]
        if case == "sulcal 40%":
            out += [(case, "second", f, a) for f in SECOND[: 2 if SMALL else None] for a in ADD[:3]]
        out += [(case, "none", None, a) for a in ADD[1:]]
    return out


def blocks(case, file, what, v):
    x = [] if file is None else [code(file)[0][v]]
    if what:
        x.append(added(CASES[case][1], what)[v])
    return x


def truth(case):
    """The people's true values, own parts, graph and names: from a code of the case."""
    _, z, own, adj, names = code(next(iter(CASES[case][2].values()))[0])
    return z, own, adj, names


def read_job(a):
    """R2 of each factor's own part, T1 and FLAIR; and the cross products of what the code leaves unread of the whole factors, each at spread 1 (for the predicted bias)."""
    import read326 as W
    from threadpoolctl import threadpool_limits

    case, _, file, what = a[:4]
    z, own, _, _ = truth(case)
    if len(a) > 4:
        turn = np.random.default_rng(418).permutation(len(own))
        z, own = z[turn], own[turn]
    out = {"own": [], "left": []}
    with threadpool_limits(limits=1):
        for v in SCANS:
            x = blocks(case, file, what, v)
            r2, left = fast(W, np.hstack(x), np.hstack([own, z]), [y.shape[1] for y in x])
            out["own"].append(r2[: own.shape[1]].tolist())
            left = left[:, own.shape[1]:]
            out["left"].append((left.T @ left / len(left)).tolist())
    return out


def fast(W, code, own, widths):
    """read326.read with a Cholesky factor per penalty in place of the eigenvectors: the same readings (test418.py)."""
    import own_directions as O
    from scipy.linalg import cho_factor, cho_solve
    from sklearn.model_selection import KFold

    x, y = O.standardized(code), O.standardized(own)
    ks, predicted = W.kernels(x, widths), np.empty_like(y)
    for tr, te in O.FOLDS.split(x):
        scores = np.zeros((len(ks), len(W.ALPHAS), y.shape[1]))
        inner = [(tr[a], tr[b]) for a, b in KFold(3).split(tr)]
        for i, k in enumerate(ks):
            for a, b in inner:
                inside, outside, centred = k[np.ix_(a, a)], k[np.ix_(b, a)], ((y[b] - y[b].mean(0)) ** 2).sum(0)
                for j, alpha in enumerate(W.ALPHAS):
                    m = inside.copy()
                    m.flat[:: len(a) + 1] += alpha
                    p = outside @ cho_solve(cho_factor(m, lower=True, overwrite_a=True, check_finite=False), y[a], check_finite=False)
                    scores[i, j] += (1 - ((y[b] - p) ** 2).sum(0) / centred) / len(inner)
        for f, b in enumerate(scores.reshape(len(ks) * len(W.ALPHAS), -1).argmax(0)):
            k, alpha = ks[b // len(W.ALPHAS)], W.ALPHAS[b % len(W.ALPHAS)]
            predicted[te, f] = k[np.ix_(te, tr)] @ np.linalg.solve(k[np.ix_(tr, tr)] + alpha * np.eye(len(tr)), y[tr, f])
    return 1 - ((y - predicted) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0), y - predicted


def joined(x):
    """The blocks at the same total spread; a code alone as it is."""
    if len(x) == 1:
        return x[0]
    x = [y / np.sqrt((y.std(0) ** 2).sum()) for y in x]
    return np.hstack(x)


def bias_job(a):
    """The paper's 100 studies in which every factor drives treatment and outcome, T1 and FLAIR: with the penalties chosen (est418.py), and the paper's own estimator (penalties 1). "true": the factor itself beside the code.
    file None and nothing added: the table columns alone, the price."""
    import cost303 as B
    from est418 import chosen
    from threadpoolctl import threadpool_limits

    case, _, file, what = a
    z, _, _, names = truth(case)
    j, folds = names.index(CASES[case][0]), B.folds_for(len(z))
    own = 3 + (what == "true")
    if file is None and not what:
        x = [np.zeros((len(z), 0))]
    else:
        x = [joined(blocks(case, file, "" if what == "true" else what, v)) for v in SCANS]
    out = {"chosen": [], "paper": []}
    with threadpool_limits(limits=1):
        for t in range(4 if SMALL else 100):
            s = B.studies(z, t, j)["on"]
            w = np.c_[s["w"], z[:, j]] if what == "true" else s["w"]
            out["chosen"].append([chosen(s, np.c_[w, y], folds, own) for y in x])
            out["paper"].append([B.fit(s, np.c_[w, y], folds, own)[0] for y in x])
    return out


def bias_arms():
    """The codes alone first (also the paper's own, for the check), then what is new."""
    first, new = [], []
    for case in ("sulcal 40%", "spot"):
        _, _, old, full = CASES[case]
        first += [(case, "price", None, "")] + [(case, f"missing {w}", f, "") for w, files in old.items() for f in files] + [(case, f"complete {w}", f, "") for w, files in full.items() for f in files]
        new += [(case, f"missing {w}", f, a) for w, files in old.items() for f in files for a in ("t128", "p128", "true")] + [(case, "none", None, a) for a in ("t128", "p128")]
        if case == "sulcal 40%":
            new += [(case, "second", f, a) for f in SECOND for a in ("", "t128")]
    first += [("sulcal 5%", "missing 10", f, "") for f in CASES["sulcal 5%"][2][10]]
    if SMALL:
        first, new = [a for i, a in enumerate(first) if i % 7 == 0 or a[1] == "price"] + [("sulcal 5%", "missing 10", CASES["sulcal 5%"][2][10][0], ""), ("spot", "missing 9", CASES["spot"][2][9][0], ""), ("spot", "complete 9", CASES["spot"][3][9][0], ""), ("sulcal 40%", "complete 10", CASES["sulcal 40%"][3][10][0], "")], [a for a in new if a[2] is None] + [(c, l, f, a) for c, l, f, _ in list(dict.fromkeys((q[0], q[1], q[2], 0) for q in new if q[2]))[::7] for a in ("t128", "p128", "true")]
        first += [(c, l, f, "") for c, l, f, _ in new if f]
    return list(dict.fromkeys(first)), list(dict.fromkeys(new))


def graph_job(a):
    """F1 of the links between the scan's factors and the other variables, for the reader of the rules and for the paper's own."""
    import read326 as W
    from sklearn.model_selection import KFold, train_test_split
    from threadpoolctl import threadpool_limits

    import eval.causal.tabular_benchmark as T

    case, _, file, what = a
    z, own, adj, _ = truth(case)
    if case == "caused spot":   # the bank stores the main bank's graph; brain size -> spot was added
        adj = adj.copy()
        adj[0, 3] = 1
    fit, held = train_test_split(np.arange(len(z)), test_size=.5, random_state=0)
    out = {}
    with threadpool_limits(limits=1):
        for v in SCANS:
            x = blocks(case, file, what, v)
            read = {"paper's reader": T.decode_factors(np.hstack(x), z, fit, held, "rbf"), "blocks": W_decode(W, KFold, x, z, fit, held)}
            for how, f in read.items():
                out[f"{v} {how}"] = [score(T, z, own, adj, held, f, t) for t in ((*range(2),) if SMALL else (*range(10), *range(100, 150)))]
    return out


def W_decode(W, KFold, x, z, fit, held):
    m, s = z[fit].mean(0), z[fit].std(0)
    y, widths = (z - m) / s, [b.shape[1] for b in x]
    x = np.hstack(x)
    x = (x - x[fit].mean(0)) / x[fit].std(0)
    ks, inner = W.kernels(x, widths), [(fit[a], fit[b]) for a, b in KFold(3).split(fit)]
    scores = np.zeros((len(ks), len(W.ALPHAS), z.shape[1]))
    for i, k in enumerate(ks):
        for a, b in inner:
            lam, q = np.linalg.eigh(k[np.ix_(a, a)])
            turned, out = q.T @ y[a], k[np.ix_(b, a)] @ q
            for j, alpha in enumerate(W.ALPHAS):
                scores[i, j] -= ((y[b] - out @ (turned / (np.maximum(lam, 0) + alpha)[:, None])) ** 2).sum(0)
    p = np.zeros((len(held), z.shape[1]))
    for f, b in enumerate(scores.reshape(-1, z.shape[1]).argmax(0)):
        k, alpha = ks[b // len(W.ALPHAS)], W.ALPHAS[b % len(W.ALPHAS)]
        p[:, f] = k[np.ix_(held, fit)] @ np.linalg.solve(k[np.ix_(fit, fit)] + alpha * np.eye(len(fit)), y[fit, f])
    return p * s + m


def score(T, z, own, adj, held, f, t):
    m = T.simulate_tabular(z, seed=t, effect=1.0, heterogeneity=0.0, confounding=1.0, overlap=.1, image_adjacency=adj, own_noise=own)
    first = z.shape[1] + m.covariates.shape[1]
    rest = np.column_stack((m.covariates, m.causes, m.discovery_treatment, m.discovery_outcome))[held]
    try:
        r = T.score_discovery(np.column_stack((f, rest)), m.adjacency, alpha=.05, n_image_factors=z.shape[1], tabular_causes=range(first, first + m.causes.shape[1]))
    except np.linalg.LinAlgError:   # a reading that is flat or copies another: no graph, as in the paper's test
        return float("nan")
    return r["edge_groups"]["image_tabular"]["f1"]


def run(name, job, jobs, workers):
    old = json.loads((OUT / f"{name}.json").read_text()) if (OUT / f"{name}.json").exists() else {}
    key = lambda a: "|".join(str(q) for q in a)
    todo = [a for a in jobs if key(a) not in old]
    say(f"{name}: {len(todo)} of {len(jobs)} to do")
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (a, r) in enumerate(zip(todo, pool.imap(job, todo)), 1):
            old[key(a)] = r
            if i % 40 == 0:
                write(f"{name}.json", old), say(i)
    write(f"{name}.json", old)
    say(f"{name.upper()} DONE")


def checks(workers):
    out = {}
    for case, (factor, bank, old, full) in CASES.items():
        z, own, adj, names = truth(case)
        same = all(np.array_equal(p, q) for w in (*old.values(), *full.values()) for f in w for p, q in zip(code(f)[1:3], (z, own)))
        cols = [0, 1, 2, 5, 6, 7, 8] if len(names) == 7 else [0, 1, 2, 3, 5, 6, 7, 8]
        there = np.load(BANKS[bank] / "test_zc.npy")[:, cols].astype(float)
        far = np.abs(there - z).max(0)
        if case == "caused spot":   # the spot's value is written over its own column in the codes' files
            far = np.delete(far, names.index("spot"))
        rebuilt = True
        if BANKS[bank].parent == STORE:
            saved = D / f"bank_causal_nofield_fixedpos_{bank}"
            rebuilt = all(np.array_equal(np.load(BANKS[bank] / f"{s}_{k}.npy"), np.load(saved / f"{s}_{k}.npy")) for s in ("train", "test") for k in ("zc", "vox", "cells"))
        out[case] = {"same people": bool(same), "scans' people, largest difference": float(far.max()), "rebuilt as saved": bool(rebuilt)}
        say(case, out[case], names)
    with mp.get_context("spawn").Pool(workers) as pool:
        few = [(c, "missing", next(iter(CASES[c][2].values()))[0], "t128", "shuffled") for c in CASES]
        out["shuffled"] = {a[0]: float(np.max(r["own"])) for a, r in zip(few, pool.map(read_job, few))}
    out["fine"] = {"people": all(out[c]["same people"] and out[c]["scans' people, largest difference"] < 1e-5 and out[c]["rebuilt as saved"] for c in CASES), "shuffled": max(out["shuffled"].values()) < .05}
    write("checks.json", out)
    say("CHECKS", out["fine"], out["shuffled"])


def ci(x, boot):
    """x: codes x studies (or codes x 1). Mean and 95% interval over codes and studies."""
    r, t = boot
    x = np.asarray(x)
    d = np.array([x[np.ix_(p % x.shape[0], q % x.shape[1])].mean() for p, q in zip(r, t)])
    return [float(x.mean()), *map(float, np.percentile(d, [2.5, 97.5]))]


PAPER = (("sulcal 5%", "missing 10", .132, .132), ("sulcal 40%", "complete 10", .068, .066), ("spot", "missing 9", .150, .146), ("spot", "complete 9", .100, .099))   # Appendix A.4


def shares(case):
    """Per study, the function that turns what a code leaves unread (read_job's "left") into the unread share of S, the signed sum of factors that drives treatment and outcome."""
    z = truth(case)[0]
    z = (z - z.mean(0)) / z.std(0)
    c, n = z.T @ z / len(z), 4 if SMALL else 100
    signs = np.array([np.random.default_rng(np.random.SeedSequence(t).spawn(5)[0]).choice((-1.0, 1.0), size=z.shape[1]) for t in range(n)])
    return lambda left: np.einsum("ti,ij,tj->t", signs, np.asarray(left), signs) / np.einsum("ti,ij,tj->t", signs, c, signs)


def answer():
    checked = json.loads((OUT / "checks.json").read_text())
    reads, bias, graph = (json.loads((OUT / f"{n}.json").read_text()) for n in ("reads", "bias", "graph"))
    fmt = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    pick = lambda d, case, label, a: {k.split("|")[2]: v for k, v in d.items() if (q := k.split("|"))[0] == case and q[1].startswith(label) and q[3] == a}   # code file -> value
    near, lines, out = {}, [], {}
    for case, label, *was in PAPER:
        b = pick(bias, case, label, "")
        got = {how: np.mean([v[how] for v in b.values()], (0, 1)) for how in ("chosen", "paper")}
        near[f"{case}, {label}"] = {"codes": len(b), "the paper": was, "its own estimator here": got["paper"].tolist(), "penalties chosen": got["chosen"].tolist(), "far": float(np.abs(got["chosen"] - was).max())}
    fair = all(v["far"] <= .02 for v in near.values())
    lines.append(f"CHECK, codes alone within .02 of the paper with the penalties chosen: {'PASSES' if fair else 'FAILS: question 2 is only described'}")
    lines += [f"  {k}: {v['codes']} codes; the paper {v['the paper'][0]:.3f}/{v['the paper'][1]:.3f}; its estimator here {v['its own estimator here'][0]:.3f}/{v['its own estimator here'][1]:.3f}; penalties chosen {v['penalties chosen'][0]:.3f}/{v['penalties chosen'][1]:.3f}" for k, v in near.items()]
    lines.append(f"other checks: {json.dumps(checked['fine'])}; shuffled {json.dumps({k: round(v, 3) for k, v in checked['shuffled'].items()})}")
    rng = np.random.default_rng(4182)
    for case, (factor, _, _, full) in CASES.items():
        names, j, ruled = truth(case)[3], truth(case)[3].index(factor), case in ("sulcal 40%", "spot")
        own = lambda a, label="missing": pick(reads, case, label, a)
        alone = own("")
        lines += ["", f"=== {case}: {len(alone)} codes ==="]
        if full:
            r = np.array([v["own"] for v in own("", "complete").values()])
            if len(r):
                lines.append(f"  complete codes ({len(r)}): own part T1 {r[:, 0, j].mean():.3f}, FLAIR {r[:, 1, j].mean():.3f}")
        if ruled:
            part, price = shares(case), np.array(pick(bias, case, "price", "")["None"]["chosen"])[:, 0]
            B = {a: {f: np.array(v["chosen"]) for f, v in pick(bias, case, "missing", a).items()} for a in ("", "t128", "p128", "true")}   # studies x scans
            P = {a: {f: np.array(v["paper"]) for f, v in pick(bias, case, "missing", a).items()} for a in B}
            said = lambda a, f: [float((price * part(own(a)[f]["left"][v])).mean()) for v in (0, 1)]
            whole = np.array([v["chosen"] for v in pick(bias, case, "complete", "").values()])
            predicted = np.mean([[float((price * part(x["left"][v])).mean()) for v in (0, 1)] for x in own("", "complete").values()], 0)
            mean = lambda d: np.mean(list(d.values()), (0, 1))
            lines.append(f"  bias, penalties chosen, T1/FLAIR: nothing from the scan {price.mean():.3f}; complete codes {whole.mean((0, 1))[0]:.3f}/{whole.mean((0, 1))[1]:.3f} (predicted from the readings {predicted[0]:.3f}/{predicted[1]:.3f})")
            for a in B:
                if B[a]:
                    p = np.mean([said(a, f) for f in B[a] if f in own(a)], 0) if a != "true" else None
                    lines.append(f"    code {'alone' if not a else '+ the true factor' if a == 'true' else '+ ' + a}: {mean(B[a])[0]:.3f}/{mean(B[a])[1]:.3f}" + (f" (predicted {p[0]:.3f}/{p[1]:.3f})" if p is not None else "") + f"; the paper's estimator {mean(P[a])[0]:.3f}/{mean(P[a])[1]:.3f}, one study's spread {np.std(list(P[a].values()), 1).mean():.3f} against {np.std(list(B[a].values()), 1).mean():.3f}")
        for a in ADD:
            r = np.array([v["own"] for v in own(a).values()])
            if not len(r):
                continue
            t, f = r[:, 0, j], r[:, 1, j]
            lines.append(f"  code {'+ ' + a if a else 'alone'}: own part T1 {t.mean():.3f} ({int((t >= BAR).sum())} of {len(r)} at .40), FLAIR {f.mean():.3f} ({int((f >= BAR).sum())} of {len(r)})")
            if not a:
                continue
            files = list(own(a))
            R, R0 = (np.array([d[f]["own"] for f in files]) for d in (own(a), alone))
            row = {"read": bool(min(R[:, v, j].mean() for v in (0, 1)) >= BAR and max(R0[:, v, j].mean() for v in (0, 1)) < BAR)}
            row["harm"] = {f"{names[f]} {s}": round(float((R - R0)[:, v, f].mean()), 3) for v, s in enumerate(SCANS) for f in range(len(names)) if f != j and (R - R0)[:, v, f].mean() < -.02}
            text = f"      {'HELD' if row['read'] else 'NOT HELD'}; other factors {'lose nothing over .02' if not row['harm'] else 'that lose more than .02: ' + json.dumps(row['harm'])}"
            if ruled and B.get(a):
                both = [f for f in B[a] if f in B[""]]
                n, t = len(both), next(iter(B[a].values())).shape[0]
                boot = rng.integers(0, 10**6, (DRAWS, n)), rng.integers(0, 10**6, (DRAWS, t))
                row["fall"] = [ci(np.array([B[""][f][:, v] - B[a][f][:, v] for f in both]), boot) for v in (0, 1)]
                row["gap"] = (np.mean([B[""][f] for f in both], (0, 1)) - whole.mean((0, 1))).tolist()
                row["halved"] = bool(fair and all(g > 0 and f[0] >= g / 2 and f[1] > 0 for f, g in zip(row["fall"], row["gap"])))
                text += f"; bias falls by {fmt(row['fall'][0])} T1, {fmt(row['fall'][1])} FLAIR of a gap of {row['gap'][0]:.3f}, {row['gap'][1]:.3f}: {'HALVED' if row['halved'] else 'NOT HALVED' if fair else 'described'}"
            lines.append(text)
            g, g0 = pick(graph, case, "missing", a), pick(graph, case, "missing", "")
            if g:
                both = [f for f in g if f in g0]
                boot = rng.integers(0, 10**6, (DRAWS, len(both))), rng.integers(0, 10**6, (DRAWS, 10))
                f1 = lambda d, s, how: np.array([d[f][f"{s} {how}"][:10] for f in both])
                row["graph"] = {s: ci(f1(g, s, "blocks") - f1(g0, s, "blocks"), boot) for s in SCANS}
                row["better"] = all(x[0] >= .05 and x[1] > 0 for x in row["graph"].values())
                lines.append("      graph F1 (described): " + "; ".join(f"{s} {f1(g0, s, 'blocks').mean():.3f} -> {f1(g, s, 'blocks').mean():.3f}, {fmt(row['graph'][s])}; the paper's reader {f1(g0, s, chr(112) + 'aper' + chr(39) + 's reader').mean():.3f} -> {f1(g, s, chr(112) + 'aper' + chr(39) + 's reader').mean():.3f}" for s in SCANS) + f": {'BETTER' if row['better'] else 'NOT BETTER'}")
            out[f"{case}|{a}"] = row
        for a in ADD[1:]:
            for v in own(a, "none").values():
                b = pick(bias, case, "none", a)
                r = np.array(v["own"])
                lines.append(f"  {a} without a code: own part T1 {r[0, j]:.3f}, FLAIR {r[1, j]:.3f}; weakest other factor {np.delete(r, j, 1).min():.3f}" + (f"; bias {np.mean(b['None']['chosen'], 0)[0]:.3f}/{np.mean(b['None']['chosen'], 0)[1]:.3f}" if b else ""))
        if case == "sulcal 40%":
            for a in ("", "t128", "p128"):
                r, b = np.array([v["own"] for v in own(a, "second").values()]), pick(bias, case, "second", a)
                if len(r):
                    lines.append(f"  simpler network {'+ ' + a if a else 'alone'}: own part T1 {r[:, 0, j].mean():.3f}, FLAIR {r[:, 1, j].mean():.3f}" + (f"; bias {np.mean([x['chosen'] for x in b.values()], (0, 1))[0]:.3f}/{np.mean([x['chosen'] for x in b.values()], (0, 1))[1]:.3f}" if b else ""))
            g = np.array([[x[f"{s} blocks"][:10] for s in SCANS] for x in pick(graph, case, "complete", "").values()])
            if len(g):
                lines.append(f"  complete codes' graph F1, T1/FLAIR: {np.nanmean(g[:, 0]):.3f}/{np.nanmean(g[:, 1]):.3f}")
    a, b = out["sulcal 40%|t128"], out["spot|t128"]
    works = all(x["read"] and x["halved"] and not x["harm"] for x in (a, b))
    bad = [k for k, v in checked["fine"].items() if not v]
    lines.insert(0, f"RULED: {'THE FIX WORKS IN THE PAPER SIMULATION' if works else 'NOT ALL LINES PASS'}" + (f"; CHECKS THAT FAIL: {bad}" if bad else ""))
    out["check"] = near
    write("answer.json", out)
    (OUT / "answer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "detail":
        detail(rest)
    elif what == "answer":
        answer()
    elif what == "checks":
        checks(int(rest[0]))
    else:
        jobs = sum(bias_arms(), []) if what == "bias" else [a for a in arms() if what != "graph" or (a[0] != "spot" and a[1] != "second")]
        run(what, {"reads": read_job, "bias": bias_job, "graph": graph_job}[what], jobs, int(rest[0]))
