"""Stage 386 (rules: RULES.md, frozen before this code): does a smarter way of combining the 16 region codes give contrastive an edge over the 16 region autoencoders?
Saved codes, nothing trained. Every file written holds group numbers only: no subject ID, no per-person value.

  python combine386.py gate   GATE.json   INPUTS                       # G1, G2, G3: the code files, and stage 371's saved averages again
  python combine386.py choose CHOICE.json INPUTS                       # five folds inside the 710 only; G4
  python combine386.py score  SCORE.npz --choice CHOICE.json --gate GATE.json INPUTS     # the 272, once
  python combine386.py where  WHERE.json INPUTS --homes J --measure-names J --ref361 J --where-manifest CSV
  python combine386.py rule   GATE.json CHOICE.json SCORE.npz WHERE.json [--out TXT] [--json JSON]
INPUTS: --adni DIR --anchors CSV --freesurfer CSV --manifest CSV [--jobs 8]
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import ways386 as W

H = Path(__file__).resolve().parent
FILES = {("F16", 42): ("stage330/joined/F16_s42.npz", "8e14e1679c13"), ("F16", 1): ("stage330/joined/F16_s1.npz", "728fb4f9e34c"), ("F16", 2): ("stage330/joined/F16_s2.npz", "7fa6fdb5dec1"),
         ("Ap", 42): ("stage352/joined/Ap_s42.npz", "ce88f95a1a57")}
RUNS = list(FILES)
MODELS = {"contrastive": [0, 1, 2], "autoencoder": [3]}
TRAINED, NEW, UNITS = 710, 272, 512
LIST = json.loads((H / "measures371.json").read_text())["measures"]
KINDS = ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")
ALIKE = "253, families alike"
REPEAT, LINEAR, NOTHING, LINE, MORE = 1e-5, 1e-6, .02, .01, 8


def save(path, x):
    tmp = f"{path}.new"
    if str(path).endswith(".npz"):
        with open(tmp, "wb") as f:
            np.savez(f, **x)
    else:
        Path(tmp).write_text(json.dumps(x, indent=1, default=float) + "\n")
    os.replace(tmp, path)


def load(a):
    """Codes (runs, 2 scans, 982, 512), measures (982, 253) in LIST's order, who is new."""
    import adni_anchors as A
    import both304 as B

    for f, sha in FILES.values():
        got = hashlib.sha256((Path(a.adni) / f).read_bytes()).hexdigest()[:12]
        if got != sha:
            raise SystemExit(f"GATE G1 FAILS: {f} is {got}, not {sha}")
    reps, ids = A.representations({f"{k}_{s}": str(Path(a.adni) / f) for (k, s), (f, _) in FILES.items()}, {}, [], None)
    names, rows, y, _, seed = B.table("whole", ids, a)
    new = rows >= len(ids[0])
    x = np.array([[B.block(r, how)[rows] for how in ("T1", "FLAIR")] for r in reps.values()])
    y = y[:, [list(names).index(m["name"]) for m in LIST]]
    if x.shape != (4, 2, TRAINED + NEW, UNITS) or int(new.sum()) != NEW or len(np.unique(rows)) != len(rows) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise SystemExit(f"GATE G1 FAILS: other people or another width {x.shape} {int(new.sum())}")
    return x, y, new, seed


def kinds(r2):
    """(..., 253) -> the four kinds' means, and those alike."""
    of = np.array([m["family"] for m in LIST])
    out = {k: r2[..., of == k].mean(-1) for k in KINDS}
    return {ALIKE: np.mean([out[k] for k in KINDS], 0), **out, "253, plain mean": r2.mean(-1)}


def r2_of(y, p, w=None):
    w = np.ones((1, len(y))) if w is None else w
    return 1 - (w @ (y - p) ** 2) / (w @ y**2 - (w @ y) ** 2 / w.sum(1)[:, None])


def draws_of(n, seed):
    import adni_anchors as A

    return np.vstack([np.ones(n), [np.bincount(i, minlength=n) for i in A.boot_indices(n, seed=seed)]]).astype(float)


def check_folds(folds, n):
    if sorted(np.concatenate(folds).tolist()) != list(range(n)):
        raise SystemExit("GATE G3 FAILS: somebody is in two folds or in none")
    return folds


def study_folds(n):
    import code_to_code as T

    return check_folds(T.fold_list(n), n)


def pool(a, f, jobs):
    from joblib import Parallel, delayed

    return Parallel(n_jobs=a.jobs, backend="loky")(delayed(f)(*j) for j in jobs)


# --- the gate against stage 371 -----------------------------------------------------------------------------------------------


def curved(x, y, fit, held):
    """The study's reader: its straight line and its curved reading."""
    import code_to_code as T
    import core281 as C
    import score260

    score260.CURRENT["label"] = "386"
    p = C.predict_k("wide")(*T.standardize(x[fit], x[held]), y[fit])
    return p["linear"], p["kernel"]


def shape(x, how):
    return np.hstack(list(x)) if how == "side" else x[("T1", "FLAIR").index(how)]


def one(way, how, x, y, fit, held):
    return W.predict(way, how, x[0][fit], x[1][fit], x[0][held], x[1][held], y[fit])


def whole(n, folds, parts):
    out = np.zeros((n, parts[0].shape[1]))
    for h, p in zip(folds, parts):
        out[h] = p
    return out


def gate(a):
    t0 = time.time()
    x, y, new, _ = load(a)
    print(f"PEOPLE {len(y)}, {int(new.sum())} new, {y.shape[1]} measures", flush=True)
    folds, n = study_folds(len(y)), len(y)
    keys = [(i, how) for i in range(len(RUNS)) for how in ("T1", "FLAIR", "side")]
    got = pool(a, curved, [(shape(x[i], how), y, np.setdiff1d(np.arange(n), h), h) for i, how in keys for h in folds])
    each = {k: [whole(n, folds, [g[j] for g in got[5 * q : 5 * q + 5]])[new] for j in (0, 1)] for q, k in enumerate(keys)}
    r = {k: [r2_of(y[new], p)[0] for p in v] for k, v in each.items()}
    saved, far, table = json.loads((H / "saved386.json").read_text()), {}, {}
    for kind, runs in (("F16", (0, 1, 2)), ("Ap", (3,))):
        for scans in ("one scan", "both scans"):
            now = [kinds(r[i, "side"][1] if scans == "both scans" else (r[i, "T1"][1] + r[i, "FLAIR"][1]) / 2) for i in runs]
            for g in (ALIKE, *KINDS):
                key = f"{kind}; {scans}; {g}"
                table[key] = [float(v[g]) for v in now]
                far[key] = float(np.abs(np.array(table[key]) - saved[key]).max())
    mine = pool(a, one, [("W0", "side", x[i], y, np.setdiff1d(np.arange(n), h), h) for i in range(len(RUNS)) for h in folds])
    line = max(float(np.abs(r2_of(y[new], whole(n, folds, mine[5 * i : 5 * i + 5])[new])[0] - r[i, "side"][0]).max()) for i in range(len(RUNS)))
    ok = max(far.values()) <= REPEAT and line <= LINEAR
    save(a.path, {"passes": bool(ok), "largest distance to stage 371": max(far.values()), "my W0 against the study's straight line": line, "curved": table})
    print(f"G2 {'passes' if ok else 'FAILS'}: stage 371's averages again within {max(far.values()):.1e}, W0 against the study's straight line within {line:.1e} ({time.time() - t0:.0f} s)", flush=True)
    if not ok:
        raise SystemExit("GATE G2 FAILS")


# --- choosing, inside the 710 ------------------------------------------------------------------------------------------------


def pick(table):
    """table {candidate: [R2 of each run]}: the best way of each model."""
    return {m: max(table, key=lambda c: np.mean([table[c][i] for i in runs])) for m, runs in MODELS.items()}


def choose(a):
    t0 = time.time()
    x, y, new, _ = load(a)
    x, y = x[:, :, ~new], y[~new]  # the 272 leave here
    n = len(y)
    if n != TRAINED:
        raise SystemExit("GATE G3 FAILS: not the 710")
    folds = check_folds(np.array_split(np.random.default_rng(386).permutation(n), 5), n)
    cands = [f"{w} {how}" for w in W.WAYS for how in W.INPUTS]
    mixed = np.random.default_rng([386, 4]).permutation(n)
    jobs = [(c, i, False) for c in cands for i in range(len(RUNS))] + [(f"{w} side", i, True) for w in W.WAYS for i in (0, 3)]
    got = pool(a, one, [(*c.split(), x[i][:, mixed] if off else x[i], y, np.setdiff1d(np.arange(n), h), h) for c, i, off in jobs for h in folds])
    table, plain, by_kind, shuffled = {c: [] for c in cands}, {c: [] for c in cands}, {c: [] for c in cands}, {}
    for q, (c, i, off) in enumerate(jobs):
        k = kinds(r2_of(y, whole(n, folds, got[5 * q : 5 * q + 5]))[0])
        if off:
            shuffled[f"{c}; {RUNS[i][0]}"] = float(k[ALIKE])
        else:
            table[c].append(float(k[ALIKE])), plain[c].append(float(k["253, plain mean"])), by_kind[c].append({g: float(k[g]) for g in KINDS})
    ok = max(shuffled.values()) <= NOTHING
    save(a.path, {"passes": bool(ok), "choice": pick(table), "choice by the plain mean": pick(plain), "table": table, "plain": plain, "kinds": by_kind, "shuffled": shuffled, "people": n, "rules": hashlib.sha256((H / "RULES.md").read_bytes()).hexdigest()})
    print(f"G4 {'passes' if ok else 'FAILS'}: shuffled people read at most {max(shuffled.values()):.4f}\nCHOSEN {pick(table)} ({time.time() - t0:.0f} s)", flush=True)
    if not ok:
        raise SystemExit("GATE G4 FAILS")


# --- the 272 -----------------------------------------------------------------------------------------------------------------


def score(a):
    t0 = time.time()
    gate_, choice = (json.loads(Path(p).read_text()) for p in (a.gate, a.choice))
    if not (gate_["passes"] and choice["passes"]):
        raise SystemExit("a gate failed: the 272 are not scored")
    x, y, new, seed = load(a)
    n, folds = len(y), study_folds(len(y))
    w = draws_of(int(new.sum()), seed)
    old, held = np.flatnonzero(~new), np.flatnonzero(new)
    cells = []
    for m, runs in MODELS.items():
        best, how = choice["choice"][m].split()
        for way, inputs in {("W0", ("side", "T1", "FLAIR")), (best, (how, "T1", "FLAIR"))}:
            cells += [(way, h, i) for h in inputs for i in runs]
    cells = sorted(set(cells))
    folded = pool(a, one, [(way, h, x[i], y, np.setdiff1d(np.arange(n), f), f) for way, h, i in cells for f in folds])
    alone = pool(a, one, [(way, h, x[i], y, old, held) for way, h, i in cells])
    out = {}
    for q, (way, h, i) in enumerate(cells):
        out[f"{way} {h}; {i}"] = r2_of(y[new], whole(n, folds, folded[5 * q : 5 * q + 5])[new], w)
        out[f"{way} {h}; {i}; fitted on the 710"] = r2_of(y[new], alone[q])
    save(a.path, out)
    print(f"SCORED {len(cells)} readings of the 272 ({time.time() - t0:.0f} s)", flush=True)


# --- where -------------------------------------------------------------------------------------------------------------------


def where(a):
    """Stage 320's rule and stage 361's group rule, their own code, on each region code."""
    import graph320 as G
    import groups361 as Q
    import score263 as S263

    t0, adni, homes = time.time(), Path(a.adni), json.loads(Path(a.homes).read_text())
    a.manifest = a.where_manifest
    old = G.cohort(a)
    bank = adni / "bank_n4_96"
    n_train = len(np.load(bank / "train_ids.npy", allow_pickle=True))
    words, before = json.loads(Path(a.measure_names).read_text()), json.loads((adni / "stage317" / "score.json").read_text())
    asked = [before["names"][j] for j in before["tables"]["whole"]["readable"]]
    known = [(old.names.index(c), words[c].split(" ")[0], words[c]) for c in asked if c in old.names and words[c].split(" ")[0] in homes["structures"]]
    names = [w for _, _, w in known]
    share = np.array([homes["structures"][s]["share"] for _, s, _ in known])
    right = share >= G.RIGHT
    wrong = ~right & (np.array([homes["structures"][s]["within_10mm"] for _, s, _ in known]) < G.NEAR)
    y = G.residual(old.measures[:, [j for j, _, _ in known]], old.z)[0]
    paths = {**{f"F16_{s}": FILES["F16", s][0] for s in (42, 1, 2)}, "Ap_42": FILES["Ap", 42][0], **{f"ER_{s}": G.CODES["R"][0].format(s) for s in G.SEEDS}}
    code = {k: G.cut(S263.load_code(adni / p, bank), G.K, n_train)[0][:, old.rows] for k, p in paths.items()}
    sets = {f"{k} {v}": ([k], i) for k in ("F16_42", "F16_1", "F16_2", "Ap_42") for i, v in enumerate(("T1", "FLAIR"))}
    sets |= {f"F16 pooled {v}": (["F16_42", "F16_1", "F16_2"], i) for i, v in enumerate(("T1", "FLAIR"))} | {"ER pooled T1": ([f"ER_{s}" for s in G.SEEDS], 0)}
    draws = [np.sort(np.random.default_rng([320, 0, r]).choice(len(old.rows), round(G.PART * len(old.rows)), replace=False)) for r in range(G.DRAWS)]
    m = y.shape[1]
    keys, jobs = [], []
    for s, (runs, v) in sets.items():
        for test in Q.TESTS:
            for i in range(0, m, 20):
                keys.append((test, s)), jobs.append((Q.groups, ([code[r][v] for r in runs], y[:, i : i + 20], old.z, G.K, test)))
    for r, v in sorted({(r, v) for runs, v in sets.values() for r in runs}):
        for i in range(0, G.DRAWS, 5):
            keys.append(("links", r, v)), jobs.append((G.one, (code[r][v], y, old.z, draws[i : i + 5], G.K, False)))
    done = pool(a, call, jobs)
    groups, links = {}, {}
    for k, d in zip(keys, done):
        if k[0] == "links":
            links.setdefault(k[1:], []).extend(e[1] for e in d)
        else:
            groups.setdefault(k[0], {}).setdefault(k[1], []).extend(d[0])
    kept = {k: np.mean(v, 0).round(3) for k, v in links.items()}
    groups["current"] = {s: [np.flatnonzero(g).tolist() for g in G.linked([kept[r, v] for r in runs])] for s, (runs, v) in sets.items()}
    ref = json.loads(Path(a.ref361).read_text())
    same = {"measures": names == ref["measures"], "answer key": right.astype(int).tolist() == ref["right"] and wrong.astype(int).tolist() == ref["wrong"], "stage 320's rule": groups["current"]["ER pooled T1"] == ref["current"]["measures"],
            **{t: groups[t]["ER pooled T1"] == ref["groups"][t]["R"]["measures"] for t in Q.TESTS}}
    table = {t: {s: {k: float(v) for k, v in Q.quality(g, right, wrong, Q.SMALL["measures"]).items()} for s, g in by.items()} for t, by in groups.items()}
    save(a.path, {"passes": all(same.values()), "same as stage 361": same, "people": len(old.rows), "measures": names, "right": right.astype(int).tolist(), "wrong": wrong.astype(int).tolist(), "groups": groups, "table": table})
    print(f"G5 {'passes' if all(same.values()) else 'FAILS'}: {same}; {len(old.rows)} people ({time.time() - t0:.0f} s)", flush=True)
    if not all(same.values()):
        raise SystemExit("GATE G5 FAILS")


def call(f, args):
    return f(*args)


def named_well(groups, right, wrong, most=4):
    """Per measure: a right region in a small group; only wrong ones in a small group."""
    small = [0 < len(g) <= most for g in groups]
    return (np.array([s and any(r[i] for i in g) for g, r, s in zip(groups, right, small)], float), np.array([s and all(w[i] for i in g) for g, w, s in zip(groups, wrong, small)], float))


def place_gap(d, test, view="T1"):
    """Contrastive (mean of its single copies) minus the autoencoder: right, and completely wrong; left/right pairs drawn again."""
    got = {s: np.array(named_well(d["groups"][test][f"{s} {view}"], d["right"], d["wrong"])) for s in ("F16_42", "F16_1", "F16_2", "Ap_42")}
    gap = np.mean([got[s] for s in ("F16_42", "F16_1", "F16_2")], 0) - got["Ap_42"]
    pair = np.unique([n.removeprefix("Left").removeprefix("Right") for n in d["measures"]], return_inverse=True)[1]
    sums = np.array([np.bincount(pair, g) for g in gap])
    r = np.random.default_rng(386).integers(0, sums.shape[1], (1000, sums.shape[1]))
    ends = lambda v: [float(v.sum()), *(float(q) for q in np.percentile(v[r].sum(1), [2.5, 97.5]))]  # noqa: E731
    return {"right": ends(sums[0]), "wrong": ends(sums[1]), "copies": {s: [float(got[s][0].sum() - got["Ap_42"][0].sum()), float(got[s][1].sum() - got["Ap_42"][1].sum())] for s in got if s != "Ap_42"}}


# --- the rules ---------------------------------------------------------------------------------------------------------------


def ends(v):
    return [float(v[0]), *(float(q) for q in np.percentile(v[1:], [2.5, 97.5]))]


def word(gap, copies, line=LINE):
    if gap[0] >= line and gap[1] > 0 and min(copies) > 0:
        return "EDGE"
    return "NO EDGE THAT COUNTS" if gap[2] < line else "CANNOT TELL"


def place_word(g):
    if g["right"][0] >= MORE and g["wrong"][0] <= 0 and g["right"][1] > 0:
        return "EDGE"
    return "NO EDGE THAT COUNTS" if g["right"][2] < MORE else "CANNOT TELL"


def results(choice, r2):
    """Everything about reading: value[model, best or W0, scans] (copies, draws) per group of measures."""
    out = {"codes": {}, "gaps": {}}
    value = {}
    for m, runs in MODELS.items():
        way, how = choice["choice"][m].split()
        for what, w, h in (("W0", "W0", "side"), ("chosen", way, how)):
            both = [r2[f"{w} {h}; {i}"] for i in runs]
            one_ = [(r2[f"{w} T1; {i}"] + r2[f"{w} FLAIR; {i}"]) / 2 for i in runs]
            alone = [r2[f"{w} {h}; {i}; fitted on the 710"] for i in runs]
            for scans, v in (("both scans", both), ("one scan", one_), ("both scans, fitted on the 710", alone)):
                value[m, what, scans] = kinds(np.array(v))
    again = np.random.default_rng([386, 5]).integers(0, 3, (1000, 3))
    again = np.vstack([[0, 1, 2], again])
    for (m, what, scans), v in value.items():
        for g, e in v.items():
            out["codes"][f"{m}; {what}; {scans}; {g}"] = {"value": ends(e.mean(0)) if e.shape[1] > 1 else [float(e.mean())], "copies": e[:, 0].tolist()}
    for scans in ("both scans", "one scan", "both scans, fitted on the 710"):
        for g in (ALIKE, "253, plain mean", *KINDS):
            c = {w: value["contrastive", w, scans][g] for w in ("W0", "chosen")}
            p = {w: value["autoencoder", w, scans][g][0] for w in ("W0", "chosen")}
            if c["W0"].shape[1] == 1:
                out["gaps"][f"{scans}; {g}"] = {w: {"gap": [float(c[w].mean() - p[w][0])], "copies": (c[w][:, 0] - p[w][0]).tolist()} for w in c}
                continue
            gap = {w: c[w].mean(0) - p[w] for w in c}
            redrawn = {w: c[w][again, np.arange(1001)[:, None]].mean(1) - p[w] for w in c}
            out["gaps"][f"{scans}; {g}"] = {**{w: {"gap": ends(gap[w]), "copies": (c[w][:, 0] - p[w][0]).tolist(), "copies drawn again too": ends(redrawn[w])} for w in c},
                                             "change": ends(gap["chosen"] - gap["W0"]), "what it adds": {"contrastive": ends(c["chosen"].mean(0) - c["W0"].mean(0)), "autoencoder": ends(p["chosen"] - p["W0"])}}
    main = out["gaps"][f"both scans; {ALIKE}"]
    ch = main["change"]
    out["words"] = {**{w: word(main[w]["gap"], main[w]["copies"]) for w in ("W0", "chosen")}, "change": "COMBINING WIDENED THE GAP" if ch[1] > 0 else "COMBINING NARROWED THE GAP" if ch[2] < 0 else "NO CLEAR CHANGE"}
    return out


def rule(a):
    g, c, d = (json.loads(Path(p).read_text()) for p in (a.path, a.more[0], a.more[2]))
    with np.load(a.more[1]) as z:
        r2 = {k: z[k] for k in z.files}
    s = lambda v: f"{v[0]:+.3f}" + (f" [{v[1]:+.3f}, {v[2]:+.3f}]" if len(v) == 3 else "")  # noqa: E731
    f = lambda v: ", ".join(f"{x:.3f}" for x in v)  # noqa: E731
    lines = ["GATES", f"  G1, G2, G3: {g['passes']} (stage 371 again within {g['largest distance to stage 371']:.1e}; straight line within {g['my W0 against the study' + chr(39) + 's straight line']:.1e})",
             f"  G4: {c['passes']} (shuffled people, largest {max(c['shuffled'].values()):.4f})", f"  G5: {d['passes']}"]
    out = {}
    if g["passes"] and c["passes"]:
        out = results(c, r2)
        lines.append(f"\nCHOOSING, inside the 710 (R2, the four kinds alike): contrastive (its copies), autoencoder")
        for k, v in c["table"].items():
            mark = " ".join(f"<- {m}" for m, b in c["choice"].items() if b == k)
            lines.append(f"  {k:11s} {np.mean(v[:3]):.4f} ({f(v[:3])})  {v[3]:.4f}  {mark}")
        lines.append(f"  by the plain mean: {c['choice by the plain mean']}")
        main = out["gaps"][f"both scans; {ALIKE}"]
        lines.append("\nMAIN QUESTION, the 272, both scans, contrastive minus autoencoder")
        for w in ("W0", "chosen"):
            lines.append(f"  {w:7s} {s(main[w]['gap'])}, copies {f(main[w]['copies'])}, copies drawn again too {s(main[w]['copies drawn again too'])}: {out['words'][w]}")
        lines.append(f"  change  {s(main['change'])}: {out['words']['change']}\n  what the chosen way adds: contrastive {s(main['what it adds']['contrastive'])}, autoencoder {s(main['what it adds']['autoencoder'])}")
        k = g["curved"]
        lines.append(f"  today's curved reader: contrastive {f(k[f'F16; both scans; {ALIKE}'])}, autoencoder {f(k[f'Ap; both scans; {ALIKE}'])}, gap {np.mean(k[f'F16; both scans; {ALIKE}']) - k[f'Ap; both scans; {ALIKE}'][0]:+.3f}")
        lines.append("\nDESCRIBED: R2 of each code (copies)")
        lines += [f"  {x:75s} {s(v['value'])} ({f(v['copies'])})" for x, v in out["codes"].items()]
        lines.append("\nDESCRIBED: gaps")
        for x, v in out["gaps"].items():
            lines.append(f"  {x:60s} W0 {s(v['W0']['gap'])}; chosen {s(v['chosen']['gap'])}" + (f"; change {s(v['change'])}" if "change" in v else ""))
    if d["passes"]:
        out["where"] = {f"{t}; {v}": place_gap(d, t, v) for t in ("plain", "sensitive", "current") for v in ("T1", "FLAIR")}
        out["where word"] = place_word(out["where"]["plain; T1"])
        lines.append(f"\nWHERE, {len(d['measures'])} measures, {d['people']} people: right region found, small groups, completely wrong groups, share of named regions right")
        for t, by in d["table"].items():
            for x, q in by.items():
                lines.append(f"  {t:10s} {x:18s} {q['finds']:4.0f} {q['small']:4.0f} {q['only wrong'] * q['small'] if q['small'] else 0:4.0f}  {q['regions right']:.2f}")
        for x, v in out["where"].items():
            lines.append(f"  gap, {x:17s} right {v['right'][0]:+.1f} [{v['right'][1]:+.1f}, {v['right'][2]:+.1f}], completely wrong {v['wrong'][0]:+.1f} [{v['wrong'][1]:+.1f}, {v['wrong'][2]:+.1f}]: {place_word(v)}{'  <- THE VERDICT' if x == 'plain; T1' else ' (beside it)' if x.endswith('T1') else ' (no verdict)'}")
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    if a.json:
        save(a.json, out)
    print(text, end="")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("gate", "choose", "score", "where", "rule"))
    p.add_argument("path")
    p.add_argument("more", nargs="*")
    p.add_argument("--jobs", type=int, default=8)
    for f in ("--adni", "--anchors", "--freesurfer", "--manifest", "--where-manifest", "--homes", "--measure-names", "--ref361", "--choice", "--gate", "--out", "--json"):
        p.add_argument(f)
    a = p.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
