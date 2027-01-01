"""Stage 425 (rules in causal/stage425/NOTES.md): the saved 1 mm networks on people of AMIGO, the scoring. Nothing is trained.

  python score425.py people O --gif G --bank E --keep K      # the people and their GIF volumes -> O/people.npz (one row a person, stays on the cluster)
  python score425.py read O --jobs J                         # every code's readings; check C1 -> O/parts
  python score425.py bias O --jobs J                         # every code's bias left -> O/bias
  python score425.py result O                                # result.json, rule.txt: group results only

O/codes/{kind}{seed}.npz: code (2 scans, people, 512) and each person's row in the scans' file, written by export425.py; people.npz holds the same rows for the volumes, and `load` matches the two. Kinds: n many small matches, c one match, a autoencoder, r 16 regions.
Reader: stage 384's (score260.kprime_columns on products between people). Bias: stage 323's fold_fits on the same products, as stage 384's bias_part.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIST = json.loads((HERE / "measures425.json").read_text())
KINDS = {"n": "many small matches", "c": "one match", "a": "autoencoder", "r": "16 regions"}
SEEDS, STUDIES = (42, 1, 2), ("SABRE", "EPAD", "PREVENTAD", "POPPY")
CODES = [f"{k}{s}" for k in KINDS for s in SEEDS]
GROUPS = ("inside the brain", "cortex")
MORE = LIST["described only"]  # total grey matter, white-matter lesions: read and listed apart, in no rule
NAMES = [x for g in GROUPS for x in LIST[g]]
KIND = np.array([g for g in GROUPS for _ in LIST[g]])
DRAWS, FAR, EMPTY = 1000, 5.0, .01
LEAD_A, LEAD_C, WORSE, LESS, LOW = .03, .015, .02, .02, .10  # rules 1 to 4; check C2


def put(path, **x):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **x)
    os.replace(new, path)


# --- people and measures -------------------------------------------------------------------------------------------------


def treat(study, ml):
    """ml (people, 162 labels, in LIST's order) -> which people and measures stay, log(1 + mm3) of each measure, log head size, and what was left out. No code is seen."""
    at = {x: i for i, x in enumerate(LIST["labels"])}
    raw = np.stack([ml[:, [at[y] for y in v]].sum(1) for g in GROUPS for v in LIST[g].values()], axis=1)
    head = np.log(ml[:, [i for x, i in at.items() if x not in LIST["not part of the head size"]]].sum(1))
    use = (raw <= 0).mean(0) <= EMPTY  # a measure that is empty in more than 1 in 100 people is not used
    who = (raw[:, use] > 0).all(1)  # as in ADNI, a person needs every measure
    y, head, study = np.log1p(1000 * raw[who]), head[who], study[who]
    held_in = 0
    for k in np.unique(study):  # a failed outline: the value is held at five spreads from the middle of its study
        q = np.percentile(y[study == k], [25, 50, 75], axis=0)
        s = FAR * (q[2] - q[0]) / 1.349
        z = np.clip(y[study == k], q[1] - s, q[1] + s)
        held_in += int((z != y[study == k])[:, use].sum())
        y[study == k] = z
        q = np.percentile(head[study == k], [25, 50, 75])  # the head size too: one wild outline would bend everybody's line
        s = FAR * (q[2] - q[0]) / 1.349
        z = np.clip(head[study == k], q[1] - s, q[1] + s)
        held_in += int((z != head[study == k]).sum())
        head[study == k] = z
    lost = {"measures empty in more than 1 in 100": [n for n, u in zip(NAMES, use) if not u], "people with an empty measure": int((~who).sum()), "values held at five spreads": held_in}
    more = np.log1p(1000 * np.stack([ml[:, [at[y] for y in v]].sum(1) for v in MORE.values()], axis=1))[who]  # described only; nobody is left out for them
    return who, use, y, head, lost, more


def people(a):
    import new417 as G

    G.PARTS = {x: (x,) for x in LIST["labels"]}  # not used below; only G.volumes reads the files
    ids, rows, study, ml, no_file = np.load(a.bank / "train_ids.npy", allow_pickle=True).astype(str), [], [], [], 0
    for row in np.load(a.keep):
        name = ids[row].split("/")[0]
        if name not in STUDIES:
            continue
        v = G.volumes(a.gif, ids[row])
        if v is None:
            no_file += 1
            continue
        if sorted(v) != LIST["labels"]:
            raise SystemExit("C0 FAILS: a GIF file has other labels")
        rows.append(row), study.append(STUDIES.index(name)), ml.append([v[x] for x in LIST["labels"]])
    rows, study = np.array(rows), np.array(study)
    who, use, y, head, lost, more = treat(study, np.array(ml))
    lost["no GIF file"] = no_file
    lost["described only: people with none of it"] = {k: int(x) for k, x in zip(MORE, (more == 0).sum(0))}
    put(a.o / "people.npz", rows=rows[who], study=study[who], y=y, head=head, use=use, more=more, who_file=hashlib.sha256((a.bank / "train_ids.npy").read_bytes()).hexdigest())
    (a.o / "people.json").write_text(json.dumps({"people": int(who.sum()), "by study": {s: int((study[who] == k).sum()) for k, s in enumerate(STUDIES)}, "measures": {g: int((use & (KIND == g)).sum()) for g in GROUPS}, "left out": lost}))
    print("PEOPLE", (a.o / "people.json").read_text(), flush=True)


class People:
    def __init__(self, O):
        with np.load(O / "people.npz") as d:
            self.rows, self.who_file = d["rows"], str(d["who_file"])
            self.study, self.y, self.head, self.use = d["study"], d["y"][:, d["use"]], d["head"], d["use"]
            there = (d["more"] > 0).mean(0) >= 1 - EMPTY  # as with the measures: one that is empty in more than 1 in 100 people is not used (GIF drew no lesion in anybody)
            self.more, self.more_names = d["more"][:, there], [n for n, u in zip(MORE, there) if u]
        self.names, self.kind = [n for n, u in zip(NAMES, self.use) if u], KIND[self.use]
        self.where = np.eye(self.study.max() + 1)[self.study]
        self.where = self.where[:, self.where.any(0)]  # one column a study
        self.base = np.column_stack([self.where, self.head - self.head.mean()])
        self.folds = folds(self.study)
        self.weight = draws(self.study)


def folds(study):
    """Five folds; the people of each study are dealt out evenly."""
    r, fold, start = np.random.default_rng(425), np.zeros(len(study), int), 0
    for k in np.unique(study):
        i = r.permutation(np.flatnonzero(study == k))
        fold[i] = (np.arange(len(i)) + start) % 5
        start += len(i)
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(5)]


def draws(study):
    """(1 + 1,000, people): how often each person counts; row 0 everyone once, then drawn again inside each study."""
    r, w = np.random.default_rng([425, 1]), np.ones((1 + DRAWS, len(study)))
    for k in np.unique(study):
        i = np.flatnonzero(study == k)
        w[1:, i] = r.multinomial(len(i), np.full(len(i), 1 / len(i)), size=DRAWS)
    return w


def without(c, x, fit):
    """x with a straight line on c taken out, learned from the fitting people."""
    return x - c @ np.linalg.lstsq(c[fit], x[fit], rcond=None)[0]


def share(p, y, pred, study=None):
    """1 - R2 inside the studies: the spread of y is taken around each study's own mean. study: that one alone."""
    w = p.weight if study is None else p.weight * (p.study == study)
    total = 0
    for k in np.unique(p.study):
        v = w[:, p.study == k]
        n = v.sum(1)[:, None]
        total = total + v @ y[p.study == k] ** 2 - (v @ y[p.study == k]) ** 2 / np.maximum(n, 1)
    return (w @ (y - pred) ** 2) / total


# --- reading -------------------------------------------------------------------------------------------------------------


def kernels(p, code, parts=None):
    """Per fold: stage 384's kernels from the products of both scans side by side, each study's mean taken out of every number (from the fitting people).
    parts: other (fitting, judged) people, for whole studies judged; there each study's mean comes from its own people, because the judged study has nobody to fit on."""
    import read384 as Q
    import score260

    if code.shape != (2, len(p.study), 512) or not np.isfinite(code).all() or np.array_equal(code[0], code[1]):
        raise SystemExit(f"C0 FAILS: a code is {code.shape}, not finite, or the same for both scans")
    for fit, out in parts or p.folds:
        k, wide = 0.0, 0
        for x in code.astype(np.float64):
            z = without(p.where, x, fit if parts is None else np.arange(len(x)))
            z = z / (z[fit].std(0) + 1e-12)
            k, wide = k + z @ z.T, wide + z.shape[1]
        if wide != 1024:
            raise SystemExit(f"C0 FAILS: {wide} numbers are read, not 512 of each scan")
        yield fit, out, Q.kernel_of(k, wide, fit, out, score260.GRIDS["wide"])


def load(O, code):
    """The saved code of the people of people.npz, matched by their rows; mix: one match with its people exchanged inside each study (check C1)."""
    p = People(O)
    with np.load(O / f"codes/{'c42' if code == 'mix' else code}.npz") as d:
        at = np.searchsorted(d["rows"], p.rows, sorter=(order := np.argsort(d["rows"])))
        at = order[np.minimum(at, len(order) - 1)]
        if not np.array_equal(d["rows"][at], p.rows) or not np.array_equal(d["study"][at], p.study) or str(d["who_file"]) != p.who_file:
            raise SystemExit(f"C0 FAILS: {code} and the volumes are not of the same people")
        x = d["code"][:, at]
    if code == "mix":
        r, study, order = np.random.default_rng([425, 2]), p.study, np.arange(x.shape[1])
        for k in np.unique(study):
            i = np.flatnonzero(study == k)
            order[i] = r.permutation(i)
        x = x[:, order]
    return x


def read(O, code):
    import score260

    path = O / f"parts/{code}.npz"
    if path.exists():
        return
    t0, p, grid = time.time(), People(O), score260.GRIDS["wide"]
    q, both, x = p.y.shape[1], np.hstack([p.y, p.more]), load(O, code)
    y, pred, whole, guess = (np.zeros(both.shape) for _ in range(4))
    for fit, out, kern in kernels(p, x):
        t = without(p.base, both, fit)
        t = t / t[fit].std(0)
        pred[out] = score260.kprime_columns(kern, t[fit], grid["ridge"])[0]
        y[out] = t[out]
    for fit, out, kern in kernels(p, x, [(np.flatnonzero(p.study != k), np.flatnonzero(p.study == k)) for k in np.unique(p.study)]):  # described: three studies fit, the fourth is judged
        t = without(p.where, without(p.base, both, fit), np.arange(len(both)))
        t = t / t[fit].std(0)
        guess[out] = score260.kprime_columns(kern, t[fit], grid["ridge"])[0]
        whole[out] = t[out]
    r2 = lambda a, b, k=None: 1 - share(p, a[:, :q], b[:, :q], k)
    put(path, all=r2(y, pred), more=1 - share(p, y[:, q:], pred[:, q:]), **{f"study{k}": r2(y, pred, k) for k in np.unique(p.study)}, **{f"unseen{k}": r2(whole, guess, k) for k in np.unique(p.study)})
    print(f"READ {code}: {time.time() - t0:.0f} s", flush=True)


def bias(O, code):
    """Stage 384's bias_part inside AMIGO: every measure in turn is the confounder of 100 made-up studies; codes, treatment and outcome lose each study's mean (from the fitting people)."""
    import bias304 as F
    import panel_check
    import ways323 as M

    F.K = int(os.environ.get("S425_STUDIES", F.K))  # fewer in the tests only; the job refuses the setting
    path = O / f"bias/{code}.npz"
    if path.exists():
        return
    t0, p = time.time(), People(O)
    m = without(p.base, p.y, np.arange(len(p.y)))  # the confounder itself: one definition for everybody
    m, q = m / m.std(0), m.shape[1]
    made = [F.studies(m[:, j], p.names[j], F.K) for j in range(q)]
    ways, chunks = {"gentler": M.GENTLE, "usual": "as now"}, np.array_split(np.arange(q), max(q // 14, 1))
    left = {(w, i): np.zeros((len(m), q * F.K), np.float32) for w in ways for i in (0, 1)}
    seen = [np.zeros((len(m), q * F.K), np.float32) for _ in (0, 1)]
    for fit, out, kern in kernels(p, load(O, code)):
        panel_check.LooKernel = lambda *_a, **_k: kern  # fold_fits takes these kernels
        for c in chunks:
            t, y = (without(p.where, np.hstack([made[j][i] for j in c]), fit) for i in (0, 1))
            _, fits = M.fold_fits(None, None, without(p.where, m[:, c], fit)[fit], t[fit], y[fit])
            cols = slice(c[0] * F.K, (c[-1] + 1) * F.K)
            seen[0][out, cols], seen[1][out, cols] = t[out], y[out]
            for w, way in ways.items():
                left[w, 0][out, cols], left[w, 1][out, cols] = t[out] - fits[way][0], y[out] - fits[way][1]
    got = {k: np.zeros((len(p.weight), q)) for k in (*ways, "nothing")}
    for j in range(q):
        cols = slice(j * F.K, (j + 1) * F.K)
        got["nothing"][:, j] = F.left(p.weight, *(x[:, cols].astype(np.float64) for x in seen)).mean(1)
        for w in ways:
            got[w][:, j] = F.left(p.weight, *(left[w, i][:, cols].astype(np.float64) for i in (0, 1))).mean(1)
    put(path, studies=F.K, **got)
    print(f"BIAS {code}: {time.time() - t0:.0f} s", flush=True)


# --- the answers ---------------------------------------------------------------------------------------------------------


def over_pairs(x):
    """Stage 406's: (3 copies, draws) -> the mean of the copies; in each draw the copies are drawn again too, the same ones in every comparison."""
    n = len(x)
    pick = np.random.default_rng([406, n]).integers(0, n, (x.shape[1] - 1, n))
    return np.r_[x[:, 0].mean(), x[pick, np.arange(1, x.shape[1])[:, None]].mean(1)]


def ends(x):
    x = over_pairs(x)
    return [float(x[0]), *(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))]


def ahead(v, line, pairs=(1,)):
    if v[0] >= line and v[1] > 0 and min(pairs) > 0:
        return "HOLDS"
    return "DOES NOT HOLD" if v[2] < line else "CAN'T TELL"


def as_good(v):
    return "HOLDS" if v[1] > -WORSE else "DOES NOT HOLD" if v[2] < -WORSE else "CAN'T TELL"


def weights(p):
    """Groups of measures: the two kinds counted alike, each kind, each main structure."""
    flat = lambda on: on / on.sum()
    g = {k: flat((p.kind == k).astype(float)) for k in GROUPS}
    names = np.array(p.names)
    few = {k: np.isin(names, v).astype(float) for k, v in LIST["main structures"].items()}
    return {"both kinds": (g[GROUPS[0]] + g[GROUPS[1]]) / 2, **g, **{k: flat(v) for k, v in few.items() if v.any()}}


def result(O):
    p = People(O)
    g = weights(p)
    main = g["both kinds"]
    parts = {c: np.load(O / f"parts/{c}.npz") for c in (*CODES, "mix")}
    left = {c: np.load(O / f"bias/{c}.npz") for c in CODES}
    for x in (*parts.values(), *left.values()):
        if not all(np.isfinite(x[k]).all() for k in x.files):
            raise SystemExit("C3 FAILS: not finite")
    if max(np.abs(left[c]["nothing"] - left["n42"]["nothing"]).max() for c in CODES) > 1e-9:
        raise SystemExit("C3 FAILS: the codes met other studies")
    of = lambda store, key, kind, w: np.stack([store[f"{kind}{s}"][key] @ w for s in SEEDS])
    r = lambda kind, w=main, key="all": of(parts, key, kind, w)
    b = lambda kind, w=main, key="gentler": of(left, key, kind, w)
    mix, best = float(parts["mix"]["all"][0] @ main), max(r(k)[:, 0].mean() for k in KINDS)
    checks = {"C1, a code of other people reads (at most .01)": mix, "C2, the best kind reads (at least .10)": float(best)}
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    d = {k: r("n") - r(k) for k in "acr"} | {"bias c": b("c") - b("n")}
    v, pair = {k: ends(x) for k, x in d.items()}, {k: x[:, 0].tolist() for k, x in d.items()}
    word = {"rule 1, small matches ahead of the autoencoder": ahead(v["a"], LEAD_A, pair["a"]), "rule 2, ahead of one match": ahead(v["c"], LEAD_C, pair["c"]),
            "rule 3, as good as the 16 regions": as_good(v["r"]), "rule 4, less bias than one match": ahead(v["bias c"], LESS)}
    if mix > .01 or best < LOW:
        word = {k: "CAN'T TELL (a check failed)" for k in word}
    lines = [f"{k}: {word[k]}; {f3(v[x])}; pairs " + " ".join(f"{y:+.3f}" for y in pair[x]) for k, x in zip(word, v)] + [f"{k}: {x:.3f}" for k, x in checks.items()]
    out = {"people": json.loads((O / "people.json").read_text()), "measures": len(p.names), "answers": word, "checks": checks, "gaps": v, "pairs": pair}
    out["readings"] = {f"{k}; {n}": ends(r(k, w)) for k in KINDS for n, w in g.items()}
    out["leads"] = {f"n minus {k}; {n}": ends(r("n", w) - r(k, w)) for k in "acr" for n, w in g.items()}
    out["by study"] = {f"n minus {k}; {STUDIES[s]}": ends(r("n", main, f"study{s}") - r(k, main, f"study{s}")) for k in "acr" for s in np.unique(p.study)}
    out["reads by study"] = {f"{k}; {STUDIES[s]}": ends(r(k, main, f"study{s}")) for k in KINDS for s in np.unique(p.study)}
    out["leads, fitted on the other three studies"] = {f"n minus {k}; {STUDIES[s]}": ends(r("n", main, f"unseen{s}") - r(k, main, f"unseen{s}")) for k in "acr" for s in np.unique(p.study)}
    out["reads, fitted on the other three studies"] = {f"{k}; {STUDIES[s]}": ends(r(k, main, f"unseen{s}")) for k in KINDS for s in np.unique(p.study)}
    one = np.eye(len(p.more_names))
    out["readings"] |= {f"{k}; {n} (in no rule)": ends(r(k, w, "more")) for k in KINDS for n, w in zip(p.more_names, one)}
    out["leads"] |= {f"n minus {k}; {n} (in no rule)": ends(r("n", w, "more") - r(k, w, "more")) for k in "acr" for n, w in zip(p.more_names, one)}
    out["bias"] = {f"{k}; {how}; {n}": ends(b(k, g[n], how)) for k in KINDS for how in ("gentler", "usual") for n in ("both kinds", *GROUPS)}
    out["nothing adjusted"] = float(left["n42"]["nothing"][0] @ main)
    out["less bias"] = {f"n against {k}; {how}": ends(b(k, main, how) - b("n", main, how)) for k in "acr" for how in ("gentler", "usual")}
    half = lambda x: int((x <= left["n42"]["nothing"][0] / 2).sum())
    out["halved"] = {k: {"middle of the copies": half(np.median([left[f"{k}{s}"]["gentler"][0] for s in SEEDS], 0)), "each copy": [half(left[f"{k}{s}"]["gentler"][0]) for s in SEEDS]} for k in KINDS}
    lines += [f"read {k}: {f3(x)}" for k, x in out["readings"].items() if k.split("; ")[1] in ("both kinds", *GROUPS)]
    for part in ("leads", "by study", "leads, fitted on the other three studies", "less bias"):
        lines += [f"{part}, {k}: {f3(x)}" for k, x in out[part].items()]
    lines += [f"nothing adjusted {out['nothing adjusted']:.3f}"] + [f"halved of {len(p.names)}, {KINDS[k]}: {x['middle of the copies']} {x['each copy']}" for k, x in out["halved"].items()]
    copies = lambda store, key, k: np.round(np.mean([store[f"{k}{s}"][key][0] for s in SEEDS], 0), 5).tolist()  # one number a measure, for the figure
    out["each measure"] = {"names": p.names, "kind": p.kind.tolist(), "read": {k: copies(parts, "all", k) for k in KINDS}, "bias": {how: {k: copies(left, how, k) for k in KINDS} for how in ("gentler", "usual")},
                           "nothing adjusted": np.round(left["n42"]["nothing"][0], 5).tolist()}
    out["made-up studies a measure"] = int(left["n42"]["studies"])
    put(O / "draws.npz", **{f"read_{k}": r(k) for k in KINDS}, **{f"bias_{k}": b(k) for k in KINDS}, **{f"usual_{k}": b(k, main, "usual") for k in KINDS})  # means over the measures; no person
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)
    return out


def main():
    import score425 as me  # so that workers load these functions by name
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("people", "read", "bias", "result"))
    q.add_argument("o", type=Path)
    for k in ("gif", "bank", "keep"):
        q.add_argument(f"--{k}", type=Path)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    if a.cmd == "people":
        me.people(a)
    elif a.cmd == "result":
        me.result(a.o)
    else:
        Parallel(n_jobs=a.jobs)(delayed(getattr(me, a.cmd))(a.o, c) for c in (["mix"] if a.cmd == "read" else []) + CODES)


if __name__ == "__main__":
    main()
