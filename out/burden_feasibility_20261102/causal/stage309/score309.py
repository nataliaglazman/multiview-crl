"""Stage 309 (rules in causal/stage309/NOTES.md, written before this code or any result): does the contrastive loss alone give a
code something a rebuilding code lacks, and do both scans show it? Saved codes only, nothing is trained. Stage 287's gap (core287,
seed_stability) and stage 291's way of splitting off the extra (score291), both unchanged; new here: the pair E512 against P512, rule
2's reading, and the same cut. Group results only: no subject ID, no per-person value.

  python score309.py gap OUT.json --pair RA|EP|EP10 --adni DIR                 # cluster
  python score309.py cut OUT.json --pair RA|EP --how old|same --adni DIR       # cluster
  python score309.py aligned OUT.json                                          # check 3, made-up data
  python score309.py join OUT.json --parts DIR                                 # cluster
  python score309.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import core287 as C
import paired_inputs as inputs
import score281 as L
import score291 as D
import seed_stability as S

RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_{}_s{}"
KIND = {"E": "aeenc", "P": "aerecon"}  # stage 251's pair: the contrastive loss, the rebuilding loss
ARMS = {"R": L.LABS["R"], "A": L.LABS["A"], **{f"{x}{t}": [f"{x}512{t}_s{s}" for s in C.SEEDS] for x in KIND for t in ("", "10")}}
PAIRS = {"RA": ("R", "A"), "EP": ("E", "P"), "EP10": ("E10", "P10")}
NAMES = {"R": "R_stop", "A": "ae512", "E": "E512", "P": "P512", "E10": "E512 at 10,000 steps", "P10": "P512 at 10,000 steps"}
MARGIN, MIRROR, TOL = .03, .055, .002
G287 = {"R": .12865382240155476, "A": .17119065135132738}  # stage 287's score.json, G
X291 = {"R": {"S": .20388704822940515, "X": .01713632849637178}, "A": {"S": .341024933320921, "X": .031942427485649245}}  # stage 291's, residual
PEOPLE = (1121, 431)


def paths(root):
    root = Path(root)
    out = dict(L.code_paths(root)[0])
    for x, kind in KIND.items():
        for s, a, b in zip(C.SEEDS, ARMS[x], ARMS[x + "10"]):
            out[a] = root / "stage251/exports" / (RUN.format(kind, s) + ".npz")
            out[b] = root / "stage251/exports_10k" / (RUN.format(kind, s) + "_step10k.npz")
    return out


def steps(files):
    out = {}
    for lab, p in files.items():
        with np.load(p) as d:
            if "meta" in d.files:
                out[lab] = int(json.loads(str(d["meta"]))["step"])
    return out


def wanted_steps():
    return {**{f"Rstop_s{s}": k for s, k in L.STOPS.items()}, **{lab: 20000 for x in KIND for lab in ARMS[x]}, **{lab: 10000 for x in KIND for lab in ARMS[x + "10"]}}


def load(root):
    """Every code, (views, people, units): check 2 is that all hold the same people in the same order, at the right steps."""
    import adni_anchors as A

    files = paths(root)
    assert steps(files) == wanted_steps(), "a code is not at its step"
    reps, ids = A.representations({k: str(p) for k, p in files.items()}, {}, [], None)
    assert (len(ids[0]), len(ids[1])) == PEOPLE and len(np.unique(np.concatenate(ids))) == sum(PEOPLE)
    codes = {k: np.concatenate([r[3], r[4]], axis=1).astype(np.float64) for k, r in reps.items()}
    assert set(codes) == set(files) and all(x.shape == (2, sum(PEOPLE), 512) and np.isfinite(x).all() for x in codes.values())
    return codes, len(ids[0])


# --- rules 1 and 2: stage 287's gap ------------------------------------------------------------------------------------


def on_target(ys, preds, new, counts, target, first, second, k):
    """How well `first`'s runs predict `target`'s leading patterns, minus how well `second`'s do (medians over pairs, as the gap)."""
    point, boots = [], []
    for arm in (first, second):
        some = {(p, t): preds[p, t] for p in arm for t in target if p != t}
        point.append(float(np.median(list(C.view_mean(C.pair_a(ys, some, new, k)).values()))))
        boots.append(np.median([np.mean([S.boot_a(ys[t][v][new, :k], pv[v][C.MAIN][new, :k], counts) for v in range(2)], 0) for (_, t), pv in some.items()], 0))
    return {**C.g_summary(point[0] - point[1], boots[0] - boots[1]), "first": point[0], "second": point[1]}


def gap(codes, n_train, pair, boot=C.BOOT, wide=C.K_WIDE):
    x, y = PAIRS[pair]
    n = next(iter(codes.values())).shape[1]
    train, new = np.arange(n_train), np.arange(n_train, n)
    labs, extra = ARMS[x] + ARMS[y], ARMS["R"] if pair == "EP" else []
    tgts = C.targets({t: codes[t] for t in labs + extra}, train, wide)
    ys, preds = C.cross_fits({p: codes[p] for p in labs}, {p: [t for t in labs + extra if t != p] for p in labs}, tgts, S.fold_list(n), ("kernel",))
    counts, out = S.counts_of(len(new), boot, C.BOOT_SEED), {}
    for k in (C.K, wide):
        for arm, other in ((x, y), (y, x)):
            out[f"{arm}_k{k}"] = on_target(ys, preds, new, counts, ARMS[arm], ARMS[arm], ARMS[other], k)
        if extra:
            out[f"on_R_k{k}"] = on_target(ys, preds, new, counts, extra, ARMS[x], ARMS[y], k)
    return out


# --- rule 3: the extra, cut stage 291's way or the same way from both scans ------------------------------------------------


def same_cut(codes, train, width=20):
    """score291.decompose with one change: what is taken out of a T1 code and of a FLAIR code is what the other model's two
    codes, side by side, predict of it."""
    pcs = {k: inputs.components(x, train, width, whiten=True) for k, x in codes.items()}
    parts = {}
    for shift in range(3):
        for arm, other, step in (("R", "A", shift), ("A", "R", -shift)):
            for i, key in enumerate(L.LABS[arm]):
                x = np.concatenate(list(codes[L.LABS[other][(i + step) % 3]]), axis=1)
                taken = np.stack([D.ridge(x[:train], x[train:], t[:train]) for t in pcs[key]])
                parts.setdefault((arm, "residual", shift), []).append(pcs[key][:, train:] - taken)
    return parts


def cut(codes, n_train, pair, how, draws=1000):
    x, y = PAIRS[pair]
    named = {**dict(zip(L.LABS["R"], (codes[k] for k in ARMS[x]))), **dict(zip(L.LABS["A"], (codes[k] for k in ARMS[y])))}
    parts = D.decompose(named, n_train)[0] if how == "old" else same_cut(named, n_train)
    n = next(iter(named.values())).shape[1] - n_train
    idx = np.random.default_rng(290).integers(n, size=(draws, n))  # score291.analyse's resamples
    counts, out = np.stack([np.bincount(row, minlength=n) for row in idx]), {}
    for arm, name in (("R", x), ("A", y)):
        per = [D.transfer(parts[arm, "residual", s], counts) for s in range(3)]
        out[name] = {k: D.interval(np.mean([p[k] for p in per], 0)) for k in per[0]}
        out[name]["share"] = share([np.mean([p[k] for p in per], 0) for k in ("X", "S")])
    return out


def share(xs):
    """The other scan type's number as a share of the same scan type's, with its interval."""
    r = xs[0] / xs[1]
    return {"r2": float(r[0]), "ci": [float(v) for v in np.percentile(r[1:], [2.5, 97.5])]}


def made_up(seed, both, t1only, flonly, n=1552, train=1121, k=20, noise=.7):
    """prior/cut309.py's world: contrastive codes that are perfectly aligned (T1 and FLAIR hold the same 20 things, plus each
    run's own noise), rebuilding codes whose T1 holds some of them and whose FLAIR holds others."""
    r = np.random.default_rng([309, seed])
    c = r.standard_normal((n, k))
    see = lambda s: s @ np.linalg.qr(r.standard_normal((s.shape[1], s.shape[1])))[0] + noise * r.standard_normal(s.shape)
    pad = [r.standard_normal((n, 10)) for _ in range(2)]
    t1, fl = np.hstack((c[:, :both + t1only], pad[0])), np.hstack((c[:, :both], c[:, both + t1only:both + t1only + flonly], pad[1]))
    return {**{lab: np.stack([see(c), see(c)]) for lab in L.LABS["R"]}, **{lab: np.stack([see(t1), see(fl)]) for lab in L.LABS["A"]}}, train


def aligned(draws=3):
    """Check 3: with aligned codes the same cut must give the same number from the same and from the other scan type."""
    out = []
    for world in ((0, 10, 10), (8, 5, 5)):
        got = {how: [] for how in ("old", "same")}
        for seed in range(draws):
            codes, train = made_up(seed, *world)
            for how in got:
                r = cut(codes, train, "RA", how, draws=2)["R"]
                got[how].append((r["S"]["r2"], r["X"]["r2"]))
        out.append({"world": world, **{how: [float(v) for v in np.mean(g, 0)] for how, g in got.items()}})
    return out


# --- the rules -------------------------------------------------------------------------------------------------------------


def yes(g, margin=MARGIN):
    return "yes" if g["G"] >= margin and g["lo"] > 0 else "not shown"


def carries(r):
    s, x = r["S"]["r2"], r["X"]["r2"]
    if s < .05:
        return "nothing to test"
    if x >= .05 and r["X"]["ci"][0] > 0 and x >= s / 2:
        return "yes"
    return "tied to one scan type" if x < s / 4 else "partly"


def join(out, parts):
    read = lambda name: json.loads((Path(parts) / f"{name}.json").read_text())
    d = {"gap": {p: read(f"gap_{p}") for p in PAIRS}, "cut": {f"{p}_{h}": read(f"cut_{p}_{h}") for p in ("RA", "EP") for h in ("old", "same")}, "aligned": read("aligned")}
    d["checks"] = {"stage 287's two gaps": max(abs(d["gap"]["RA"][f"{x}_k{C.K}"]["G"] - v) for x, v in G287.items()),
                   "stage 291's four extras": max(abs(d["cut"]["RA_old"][x][k]["r2"] - v) for x, q in X291.items() for k, v in q.items())}
    d["aligned_miss"] = max(abs(w["same"][0] - w["same"][1]) for w in d["aligned"])
    Path(out).write_text(json.dumps(d))
    print("JOINED", d["checks"], d["aligned_miss"], flush=True)


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    good = max(d["checks"].values()) <= TOL and d["aligned_miss"] <= .02
    iv = lambda g: f"{g['G']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]"
    r2 = lambda q: f"{q['r2']:.3f} [{q['ci'][0]:.3f}, {q['ci'][1]:.3f}]"
    lines = [f"Check, {k}: largest miss {v:.6f}" for k, v in d["checks"].items()]
    lines += [f"Check, aligned made-up codes {w['world']}: same cut {w['same'][0]:.3f} same scan type, {w['same'][1]:.3f} other; old cut {w['old'][0]:.3f}, {w['old'][1]:.3f}" for w in d["aligned"]]
    lines.append("CHECKS " + ("PASS" if good else "FAIL, nothing is read"))
    if good:
        k, w, g = f"_k{C.K}", f"_k{C.K_WIDE}", d["gap"]
        ep = g["EP"]
        lines += [f"RULE 1, E512's gap against P512: {iv(ep['E' + k])}: {yes(ep['E' + k])} (own runs {ep['E' + k]['first']:.3f}, P512 {ep['E' + k]['second']:.3f})",
                  f"    mirror, P512's gap against E512 (needs {MIRROR}): {iv(ep['P' + k])}: {yes(ep['P' + k], MIRROR)} (own runs {ep['P' + k]['first']:.3f}, E512 {ep['P' + k]['second']:.3f})",
                  f"RULE 2, R_stop's leading patterns, E512 minus P512: {iv(ep['on_R' + k])}: {yes(ep['on_R' + k])} ({ep['on_R' + k]['first']:.3f}, {ep['on_R' + k]['second']:.3f})"]
        for title, pair, x in (("RULE 3, R_stop against ae512", "RA", "R"), ("RULE 3, E512 against P512", "EP", "E")):
            q = d["cut"][pair + "_same"][x]
            lines.append(f"{title}, the same cut: same scan type {r2(q['S'])}, other {r2(q['X'])}, share {r2(q['share'])}: {carries(q)}")
        for pair, ways in (("RA", ("R", "A")), ("EP", ("E", "P"))):
            for how in ("same", "old"):
                for x in ways:
                    q = d["cut"][f"{pair}_{how}"][x]
                    lines.append(f"Described, {NAMES[x]}'s extra, {how} cut: same scan type {r2(q['S'])} (T1 {q['S_T1']['r2']:.3f}, FLAIR {q['S_FLAIR']['r2']:.3f}); "
                                 f"other {r2(q['X'])} (T1 to FLAIR {q['X_T1']['r2']:.3f}, FLAIR to T1 {q['X_FLAIR']['r2']:.3f})")
        for pair in PAIRS:
            for x in PAIRS[pair]:
                lines.append(f"Described, {NAMES[x]}'s gap: 20 patterns {iv(g[pair][x + k])}; 64 patterns {iv(g[pair][x + w])}")
        lines.append(f"Described, R_stop's leading 64 patterns, E512 minus P512: {iv(ep['on_R' + w])}")
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return good


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("gap", "cut", "aligned", "join", "rule"))
    p.add_argument("file")
    p.add_argument("--pair", choices=list(PAIRS))
    p.add_argument("--how", choices=("old", "same"))
    p.add_argument("--adni")
    p.add_argument("--parts")
    p.add_argument("--out")
    a = p.parse_args()
    t0 = time.time()
    if a.cmd == "rule":
        return rule(a.file, a.out)
    if a.cmd == "join":
        return join(a.file, a.parts)
    if a.cmd == "aligned":
        res = aligned()
    else:
        codes, n_train = load(a.adni)
        res = gap(codes, n_train, a.pair) if a.cmd == "gap" else cut(codes, n_train, a.pair, a.how)
    Path(a.file).write_text(json.dumps(res))
    print(f"DONE {a.cmd} {a.pair or ''} {a.how or ''}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
