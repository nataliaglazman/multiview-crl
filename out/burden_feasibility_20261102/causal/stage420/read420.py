"""Stage 420, the jobs without a graphics card (rules: causal/stage420/NOTES.md). Nothing is trained.

  python read420.py first O --adni A --jobs J       # saved codes only: gates R1, R2; D (what each code adds to the other); the prediction check on stages 333, 344 and 415
  python read420.py firstresult O --adni A          # first.json, first.txt, first_draws.npz
  python read420.py arms O --adni A --jobs J        # the new codes: readings, prediction check, and the changed scans' codes from style420.py
  python read420.py result O --adni A               # result.json, rule.txt, draws.npz: the answers
  python read420.py bias O --adni A --jobs J        # described: bias left in the new codes, gate B1
  python read420.py biasresult O --adni A
  python read420.py bias415 O --adni A --jobs J     # the bias of stage 415's codes from both scans (stage 415 read them from T1 alone, see AFTER.md), bias415.txt

Reader, folds, people, measures and resamples are stage 406's through stage 415's program (read406.py, read415.py, imported). Files with one row a person stay in O on the cluster.
Kinds: m many small matches answered by the other scan (stage 415), s one match (333), q autoencoder (344), a small matches answered by the own scan, b autoencoder with those; u untrained.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P

SEEDS, HOWS, MAIN = P.SEEDS, P.HOWS, P.MAIN
WORDS = {"m": "answers of the other scan (415)", "s": "one match (333)", "q": "autoencoder (344)", "a": "answers of the own scan", "b": "autoencoder with own-scan matches", "u": "untrained"}
RUN = "stage420/exports/adni_n4_96_codebatch_predict0_{}_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
OLD = {f"{k}{s}": P.FILES[f"{k}e{s}"] for k in "msq" for s in SEEDS}
NEW = {f"{k}{s}": RUN.format(name, loss, s) for k, name, loss in (("a", "own256w4", "aeenc"), ("b", "own256share", "aerecon")) for s in SEEDS}
CHANGES = {"moved": 6, "curve": 1}
FEATURES = {"public SimCLR": "stage384/local/gram_Sf.npz", "random ResEnc-L": "stage384/local/gram_Uf.npz"}
SAME, EDGE, KEEP, DIRECTIONS = .015, .03, 1e-4, 64
CLEAN = .05  # style: a difference worth naming, in the ratio and in how well a change is read


def put(path, **arrays):
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **arrays)
    os.replace(new, path)


def codes(O, A, files):
    who = np.load(A / "stage384/ids.npy").astype(str)
    if not (O / "ids.npy").exists():
        np.save(O / "ids.npy", who)
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    for name, f in files.items():
        x, ids = Q.code_file(A / f)
        meta = json.loads(str(np.load(A / f)["meta"]))
        if x.shape != (2, len(who), 512) or not np.array_equal(np.concatenate(ids), who) or not np.isfinite(x).all() or meta["step"] != 20000 or not meta["run"].startswith(f.split("/")[-1][:-4]):
            raise SystemExit(f"R1 FAILS: {name} is not the expected code")
        put(O / f"{name}.npz", code=x)


def scaled(p):
    return (p.y - p.y.mean(0)) / p.y.std(0)


def predicted(p, k, wide, m):
    """Out-of-fold readings of the columns of m by the paper's reader, from products between people (5, n, n)."""
    import score260

    grid, pred = score260.GRIDS["wide"], np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        pred[out], *_ = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])
    return pred


def finite(name, keep):
    if not all(np.isfinite(x).all() for x in keep.values()):
        raise SystemExit(f"R3 FAILS: {name} is not finite")
    return keep


def read(O, blocks, hows=("side",), gram=False):
    """1 - R2, (1 + 1,000 resamples, 253 + 12), of one code, or of two codes side by side."""
    import bias304 as F

    path = O / f"parts/{'+'.join(blocks)}.npz"
    if path.exists():
        return
    t0, p = time.time(), Q.people_of(O, "all")
    m, got = scaled(p), [X.products(O, f"code_{b}") for b in blocks]
    k, wide = sum(g[0] for g in got), sum(g[1] for g in got)
    keep = {}
    for how in hows:
        both, width = (k.sum(0), wide.sum(0)) if how == "side" else (k[HOWS.index(how) - 1], wide[HOWS.index(how) - 1])
        keep[how] = F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], predicted(p, both, width, m)[p.held])
    if gram:
        put(O / f"bias_run/local/gram_{blocks[0]}.npz", **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
    put(path, **finite(path.stem, keep))
    print(f"ARM {path.stem}: {time.time() - t0:.0f} s", flush=True)


# --- C, the check that changes no scan ---------------------------------------------------------------------------------


def directions(z, n_train):
    """The code's strongest directions among the training people, each scaled to the same size there."""
    z = z.astype(np.float64)
    z = (z - z[:n_train].mean(0)) / (z[:n_train].std(0) + 1e-12)
    _, s, vt = np.linalg.svd(z[:n_train], full_matrices=False)
    n = min(DIRECTIONS, int((s > s[0] * 1e-6).sum()))
    return z @ (vt[:n].T / s[:n]) * n_train**.5


def ridge(k, y, fit, new):
    """Each column of y from products k: penalty per column by leaving one person out of `fit`."""
    c = np.eye(len(k))
    c[:, fit] -= 1 / len(fit)
    k = c @ k @ c.T
    s, u = np.linalg.eigh(k[np.ix_(fit, fit)])
    s, mean, best = np.maximum(s, 0), y[fit].mean(0), None
    t = y[fit] - mean
    ut = u.T @ t
    for lam in s.max() * np.logspace(-7, 1, 25):
        left = (t - u @ ((s / (s + lam))[:, None] * ut)) / (1 - 1 / len(fit) - u**2 @ (s / (s + lam)))[:, None]
        err, guess = (left**2).sum(0), mean + k[np.ix_(new, fit)] @ (u @ (ut / (s + lam)[:, None]))
        if best is None:
            best = [err, guess]
        else:
            on = err < best[0]
            best[0][on], best[1][:, on] = err[on], guess[:, on]
    return best[1]


def look(O, A, name, n_train=None):
    """R2 of each direction of scan v's code from neutral features of the other scan and of the same scan: means per scan, per resample of the 272."""
    import bias304 as F

    path = O / f"parts/look_{name}.npz"
    if path.exists():
        return
    p, keep = Q.people_of(O, "all"), {}
    n_train = int(np.load(O / "bias_run/local/people.npz")["n_train"]) if n_train is None else n_train
    fit, new, w = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed)
    code = np.load(O / f"{name}.npz")["code"]
    y = [directions(code[v], n_train)[p.rows] for v in range(2)]
    for label, f in FEATURES.items():
        with np.load(A / f) as d:
            k = [d[f"all_{v}"][0] for v in range(2)]
        for which, of in (("other", lambda v: 1 - v), ("same", lambda v: v)):
            keep[f"{label}|{which}"] = np.stack([(1 - F.unread(w, y[v][new], ridge(k[of(v)], y[v], fit, new))).mean(1) for v in range(2)])
    put(path, count=np.array([x.shape[1] for x in y]), **finite(path.stem, keep))
    print(f"LOOK {name}", flush=True)


# --- C, the changed scans -----------------------------------------------------------------------------------------------


def style(O, name):
    """From style420.py's codes: how well each change is read from the code; how far it moves the code; what the reading of the 253 measures loses when the read scans are changed."""
    import bias304 as F

    path = O / f"parts/style_{name}.npz"
    if path.exists():
        return
    p, keep = Q.people_of(O, "all"), {}
    w, m, n = F.weights(int(p.held.sum()), p.seed), scaled(p), len(p.rows)
    with np.load(O / f"style/{name}.npz") as d, np.load(O / "style/truth.npz") as t:
        code, truth = {k: d[k][:, p.rows].astype(np.float64) for k in ("clean", *CHANGES)}, {k: t[k][:, p.rows].astype(np.float64) for k in CHANGES}
    for change, count in CHANGES.items():
        reads, far = [], []
        for v in range(2):
            x, target = code[change][v], truth[change][v].reshape(n, count)
            target = (target - target.mean(0)) / target.std(0)
            k = np.stack([(lambda z: z @ z.T)((x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)) for fit, _ in p.folds])
            reads.append((1 - F.unread(w, target[p.held], predicted(p, k, np.full(5, 512.0), target)[p.held])).mean(1))
            a, b = code["clean"][v][p.held], x[p.held]
            # squared distance moved, over the mean squared distance between two people, every number of the code scaled alike
            sd2 = a.var(0) + 1e-12
            far.append(w @ ((b - a) ** 2 / sd2).mean(1) / w.sum(1) / 2)
        keep[f"{change}|read"], keep[f"{change}|moved"] = np.stack(reads), np.stack(far)
    for change in ("clean", *CHANGES):  # fitted on unchanged scans of the other people, read from these
        k, wide = np.zeros((5, 2 * n, 2 * n)), np.full(5, 1024.0)
        for v in range(2):
            both = np.vstack([code["clean"][v], code[change][v]])
            for f, (fit, _) in enumerate(p.folds):
                z = (both - both[fit].mean(0)) / (both[fit].std(0) + 1e-12)
                k[f] += z @ z.T
        import score260

        grid, pred = score260.GRIDS["wide"], np.zeros(m.shape)
        for f, (fit, out) in enumerate(p.folds):
            pred[out], *_ = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, n + out, grid), m[fit], grid["ridge"])
        keep[f"{change}|measures"] = F.unread(w, m[p.held], pred[p.held])
    put(path, **finite(path.stem, keep))
    print(f"STYLE {name}", flush=True)


# --- commands ------------------------------------------------------------------------------------------------------------


def go(a, jobs):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(f)(*args) for f, *args in jobs)


def after(s):
    return SEEDS[(SEEDS.index(s) + 1) % 3]


def first(a):
    O, A = a.o, a.adni
    codes(O, A, OLD)
    read(O, [f"m{SEEDS[0]}"], HOWS)
    far = max(float(np.abs(np.load(O / f"parts/m{SEEDS[0]}.npz")[h] - np.load(A / f"stage415/parts/me{SEEDS[0]}.npz")[h]).max()) for h in HOWS)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 415 of a measure in a resample": far, "passes": far <= KEEP}))
    if not far <= KEEP:
        raise SystemExit(f"R2 FAILS: stage 415's reading does not come out again: {far:.1e}")
    pairs = [[f"m{s}", f"s{s}"] for s in SEEDS] + [[f"{k}{s}", f"{k}{after(s)}"] for k in "ms" for s in SEEDS]
    go(a, [(read, O, [n], HOWS) for n in OLD if n != f"m{SEEDS[0]}"] + [(read, O, b) for b in pairs] + [(look, O, A, n) for n in OLD])
    print(f"FIRST {len(OLD)} codes, {len(pairs)} pairs, gate R2 {far:.1e}", flush=True)


def f3(v):
    return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"


def over(x):
    return X.ends(X.over_pairs(x))


def looks(O, kinds):
    """{kind|features: ratio, (3 seeds, 1 + 1000)}, and the means behind it."""
    ratio, parts = {}, {}
    for k in kinds:
        d = [np.load(O / f"parts/look_{k}{s}.npz") for s in SEEDS]
        for label in FEATURES:
            other, same = (np.stack([x[f"{label}|{w}"] for x in d]) for w in ("other", "same"))  # (3, 2 scans, 1001)
            ratio[f"{k}|{label}"] = other.mean(1) / same.mean(1)
            parts[f"{k}|{label}"] = {"T1's code from FLAIR": over(other[:, 0]), "from T1": over(same[:, 0]), "FLAIR's code from T1": over(other[:, 1]), "from FLAIR": over(same[:, 1]), "directions": int(min(x["count"].min() for x in d))}
    return ratio, parts


def cleaner(x):
    """x: (3 pairs, 1 + 1000), above 0: the first carries less of what is asked about."""
    v = over(x)
    return "LESS" if v[0] >= CLEAN and v[1] > 0 and x[:, 0].min() > 0 else "MORE" if v[0] <= -CLEAN and v[2] < 0 and x[:, 0].max() < 0 else "ABOUT THE SAME" if v[1] > -CLEAN and v[2] < CLEAN else "CAN'T TELL"


def ratios(O, kinds, out, lines, draws):
    ratio, parts = looks(O, kinds)
    out["prediction check"] = {"parts": parts, "ratio": {k: {"mean": over(x), "copies": x[:, 0].tolist()} for k, x in ratio.items()}, "differences": {}}
    lines += ["", "PREDICTION CHECK: how well the other scan predicts a code's 64 directions, over how well the same scan does (1: nothing the other scan doesn't show)"]
    lines += [f"  {WORDS[k.split('|')[0]]:36s} {k.split('|')[1]:16s} ratio {f3(over(x))} copies " + " ".join(f"{y:.3f}" for y in x[:, 0]) + "; other / same: " + ", ".join(f"{n} {v[0]:.3f}" for n, v in parts[k].items() if n != "directions") for k, x in ratio.items()]
    for label in FEATURES:
        for k in kinds:
            if k != "m":
                x = ratio[f"m|{label}"] - ratio[f"{k}|{label}"]
                out["prediction check"]["differences"][f"{label}; 415 minus {WORDS[k]}"] = {"ratio": over(x), "pairs": x[:, 0].tolist(), "of what the other scan doesn't show, stage 415's code carries": cleaner(x)}
                lines.append(f"  {label}: 415 minus {WORDS[k]}: {f3(over(x))}, pairs " + " ".join(f"{y:+.3f}" for y in x[:, 0]) + f": {cleaner(x)}")
    draws |= {f"ratio|{k}": x for k, x in ratio.items()}


def table(O, names, w, how="side"):
    return np.stack([(1 - np.load(O / f"parts/{n}.npz")[how]) @ w for n in names])  # (3, 1001, groups)


def firstresult(a):
    O, (names, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    one, two = {k: table(O, [f"{k}{s}" for s in SEEDS], w) for k in "msq"}, {k: table(O, [f"{k}{s}+{k}{after(s)}" for s in SEEDS], w) for k in "ms"}
    both = table(O, [f"m{s}+s{s}" for s in SEEDS], w)
    adds = {"both codes against stage 415's alone": both - one["m"], "both codes against the usual one alone": both - one["s"], "two copies of stage 415's against one": two["m"] - one["m"], "two copies of the usual against one": two["s"] - one["s"],
            "the usual code, more than a second copy of stage 415's adds to it": both - two["m"], "stage 415's code, more than a second copy of the usual adds to it": both - two["s"]}
    out, draws, at = {"gate": json.loads((O / "gate.json").read_text()), "what each adds": {}}, {}, names.index(MAIN)
    lines = ["WHAT EACH CODE ADDS (253 measures, both scans, step 20,000)"]
    for k, x in adds.items():
        out["what each adds"][k] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
        lines.append(f"  {k}: {f3(over(x[:, :, at]))}, pairs " + " ".join(f"{y:+.4f}" for y in x[:, 0, at]))
    out["readings"] = {n: over(x[:, :, at]) for n, x in [*one.items(), ("m+m", two["m"]), ("s+s", two["s"]), ("m+s", both)]}
    lines += ["  readings: " + "; ".join(f"{n} {v[0]:.4f}" for n, v in out["readings"].items())]
    draws |= {"m": one["m"], "s": one["s"], "q": one["q"], "mm": two["m"], "ss": two["s"], "ms": both}
    ratios(O, "msq", out, lines, draws)
    np.savez(O / "first_draws.npz", groups=np.array(names), **draws)
    (O / "first.json").write_text(json.dumps(out, indent=1))
    (O / "first.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nFIRST RESULT", flush=True)


def arms(a):
    O, A = a.o, a.adni
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    codes(O, A, OLD | NEW)
    go(a, [(read, O, [n], HOWS, True) for n in NEW] + [(look, O, A, n) for n in NEW] + [(style, O, f"{k}{s}") for k in WORDS for s in SEEDS])
    print(f"ARMS {len(NEW)}", flush=True)


def word_pairing(lead, pairs):
    """Question 1: does it matter for reading that the OTHER scan answers?"""
    if lead[0] >= SAME and lead[1] > 0 and min(pairs) > 0:
        return "THE PAIRING MATTERS"
    if -SAME < lead[1] and lead[2] < SAME:
        return "SMALL MATCHES HELP WHICHEVER SCAN ANSWERS"
    if lead[0] <= -SAME and lead[2] < 0 and max(pairs) < 0:
        return "THE OWN SCAN'S ANSWERS READ BETTER"
    return "CAN'T TELL"


def word_edge(lead, pairs):
    """Question 2: does the edge over the autoencoder stand when it gets small matches too?"""
    if lead[0] >= EDGE and lead[1] > 0 and min(pairs) > 0:
        return "THE EDGE STANDS"
    return "THE EDGE DOES NOT STAND" if lead[0] <= SAME else "CAN'T TELL"


def result(a):
    O, (names, w) = a.o, P.groups_of()
    at = names.index(MAIN)
    arrays = {f"{k}_{how}": table(O, [f"{k}{s}" for s in SEEDS], w, how) for k in "msqab" for how in HOWS}
    out, lines, draws = {"answers": {}, "gaps": {}, "arms": {}, "changed scans": {}}, [], dict(arrays)
    for q, k, word in (("1, the pairing: 415 minus own-scan answers", "a", word_pairing), ("2, the edge: 415 minus autoencoder with own-scan matches", "b", word_edge)):
        x = arrays["m_side"][:, :, at] - arrays[f"{k}_side"][:, :, at]
        v, pairs = over(x), x[:, 0].tolist()
        out["answers"][q] = {"word": word(v, pairs), "lead": v, "pairs": pairs}
        lines.append(f"QUESTION {q}: {word(v, pairs)}; {f3(v)}, pairs " + " ".join(f"{y:+.4f}" for y in pairs))
    for one, two in ("ma", "mb", "as", "aq", "bq", "ab", "bs"):
        for how in HOWS:
            x = arrays[f"{one}_{how}"] - arrays[f"{two}_{how}"]
            out["gaps"][f"{how}; {WORDS[one]} minus {WORDS[two]}"] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    shown = (MAIN, "volumes inside the brain", "cortical area", "cortical volume", "cortical thickness", P.OWN)
    lines += ["", "READINGS (" + "; ".join(shown) + ")"] + [f"  {k:8s} " + " ".join(f"{v[n][0]:.3f}" for n in shown) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in shown) for k, v in out["gaps"].items()]
    ratios(O, "msqab", out, lines, draws)
    lines += ["", "CHANGED SCANS: R2 of the change read from the code; squared distance the code moves, over that between two people; R2 of the 253 measures lost"]
    d = {k: [np.load(O / f"parts/style_{k}{s}.npz") for s in SEEDS] for k in WORDS}
    for change in CHANGES:
        got = {}
        for k in WORDS:
            read_, moved = (np.stack([x[f"{change}|{n}"] for x in d[k]]) for n in ("read", "moved"))  # (3, 2, 1001)
            lost = np.stack([(x[f"{change}|measures"] - x["clean|measures"]) @ w[:, at] for x in d[k]])
            got[k] = read_.mean(1)
            draws |= {f"{change}|{k}|read": read_, f"{change}|{k}|moved": moved, f"{change}|{k}|lost": lost}
            out["changed scans"][f"{change}; {WORDS[k]}"] = {"read": over(read_.mean(1)), "read, T1": over(read_[:, 0]), "read, FLAIR": over(read_[:, 1]), "moved": over(moved.mean(1)), "lost": over(lost), "copies": read_.mean(1)[:, 0].tolist()}
            v = out["changed scans"][f"{change}; {WORDS[k]}"]
            lines.append(f"  {change:6s} {WORDS[k]:36s} read {f3(v['read'])} (T1 {v['read, T1'][0]:.3f}, FLAIR {v['read, FLAIR'][0]:.3f}); moved {f3(v['moved'])}; lost {f3(v['lost'])}")
        for k in "abqs":
            x = got[k] - got["m"]
            out["changed scans"][f"{change}; {WORDS[k]} minus 415"] = {"read": over(x), "pairs": x[:, 0].tolist(), "of this change, stage 415's code carries": cleaner(x)}
            lines.append(f"    {change}: {WORDS[k]} minus 415: {f3(over(x))}, pairs " + " ".join(f"{y:+.3f}" for y in x[:, 0]) + f": 415 carries {cleaner(x)}")
    if not all(np.isfinite(x).all() for x in draws.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **draws)
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + " | ".join(v["word"] for v in out["answers"].values()), flush=True)


BOTH = {f"m{s}": f"both_m{s}" for s in SEEDS}  # stage 384's program reads a name that starts with "m" from one scan only


def two_scans(O, saved, name, how="side"):
    """The readings that the bias program saves beside a bias are the reader's own with both scans; else the wrong scans were adjusted for."""
    far = float(np.abs(saved["unread"] - np.load(O / f"parts/{name}.npz")[how][:, :253]).max())
    if not far <= 1e-9:
        raise SystemExit(f"B3 FAILS: the bias of {name} is not from both scans: its readings are {far:.1e} off")
    return saved


def grams(O, name, block):
    path = O / f"bias_run/local/gram_{block}.npz"
    if not path.exists():
        k, wide, _ = X.products(O, f"code_{name}")
        put(path, **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    for n, block in [(f"m{SEEDS[0]}", f"m{SEEDS[0]}"), *BOTH.items()]:
        grams(a.o, n, block)
    go(a, [(X.bias_one, a.o, n) for n in (f"m{SEEDS[0]}", *BOTH.values(), *NEW)])
    print("BIAS", 1 + len(BOTH) + len(NEW), flush=True)


def bias415(a):
    """Only what stage 415 got wrong, as soon as it can be had."""
    O, there = a.o, a.adni / "stage415/bias_run/bias"
    w = np.stack(list(Q.groups().values()), axis=1)
    names = list(Q.groups())
    (O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    for n, block in BOTH.items():
        grams(O, n, block)
    go(a, [(X.bias_one, O, n) for n in BOTH.values()])
    raw = {n: two_scans(O, np.load(O / f"bias_run/bias/{b}_0_side.npz"), n) for n, b in BOTH.items()} | {f"{k}{s}": two_scans(O, np.load(there / f"{k}e{s}_0_side.npz"), f"{k}{s}") for k in "sq" for s in SEEDS}
    if max(np.abs(x["price"] - raw["s42"]["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit("B1 FAILS: the studies differ")
    at, out, lines = names.index(MAIN), {}, []
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        x = {k: np.stack([raw[f"{k}{s}"][key] @ w for s in SEEDS]) for k in "msq"}
        for k in "msq":
            out[f"{label}; {WORDS[k]}"] = {n: over(x[k][:, :, i]) for i, n in enumerate(names)}
            lines.append(f"  {label}; {WORDS[k]}: {f3(over(x[k][:, :, at]))}")
        for k in "sq":
            d = x[k] - x["m"]
            out[f"{label}; stage 415's code leaves less than {WORDS[k]}"] = {n: over(d[:, :, i]) for i, n in enumerate(names)} | {"pairs": d[:, 0, at].tolist()}
            lines.append(f"  {label}; stage 415's code leaves less than {WORDS[k]}: {f3(over(d[:, :, at]))}; pairs " + " ".join(f"{y:+.4f}" for y in d[:, 0, at]) + "; by group: " + "; ".join(f"{n} {f3(over(d[:, :, i]))}" for i, n in enumerate(names)))
    (O / "bias415.json").write_text(json.dumps(out, indent=1))
    (O / "bias415.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS 415", flush=True)


def biasresult(a):
    O, g, there = a.o, Q.groups(), a.adni / "stage415/bias_run/bias"
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in NEW} | {f"{k}{s}": np.load(there / f"{k}e{s}_0_side.npz") for k in "msq" for s in SEEDS}
    once = {k: raw[f"m{SEEDS[0]}"][k] for k in ("bias", "usual")}  # stage 415's own numbers of seed 42 (T1 alone): gate B1 asks whether they come out again
    raw |= {n: np.load(O / f"bias_run/bias/{b}_0_side.npz") for n, b in BOTH.items()}
    raw = {n: two_scans(O, x, n) for n, x in raw.items()}
    again = np.load(O / f"bias_run/bias/m{SEEDS[0]}_0_side.npz")
    far = max(float(np.abs(again[k] - once[k]).max()) for k in ("bias", "usual"))
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - again["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 415's bias does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}{s}"][key] @ w for s in SEEDS]) for k in "msqab" for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    out = {"gate B1, largest distance to stage 415": far, "nothing adjusted": float(again["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} for k, x in arrays.items()}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: the first leaves less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for one, two in ("ma", "mb", "as", "bq"):
            x = arrays[f"{two}_{key}"] - arrays[f"{one}_{key}"]
            out["less bias"][f"{label}; {WORDS[one]} against {WORDS[two]}"] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
            lines.append(f"  {label}; {WORDS[one]} against {WORDS[two]}: {f3(over(x[:, :, at]))}; pairs " + " ".join(f"{y:+.4f}" for y in x[:, 0, at]))
    lines += [f"  {k}: {v[MAIN][0]:.3f}" for k, v in out["arms"].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read420 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("first", "firstresult", "arms", "result", "bias", "biasresult", "bias415"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
