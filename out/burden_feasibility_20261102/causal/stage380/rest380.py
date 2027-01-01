"""Stage 380 (rules in causal/stage380/NOTES.md, frozen before any result): how much bias is left after adjusting for the other FreeSurfer measures, with and without our code; and 512
main patterns against the contrastive code over all 253 measures. Stage 371's test (all371.py, ways323.estimate). Nothing is trained. Group results only: no subject ID, no per-person value.

  python rest380.py list first|rest                                         # parts: KIND HOW CHUNK; "first" is what checks 1 to 6 need
  python rest380.py files --adni DIR                                        # check 1
  python rest380.py score OUT.npz --kind K --how H --chunk I INPUT_FLAGS
  python rest380.py checks OUT.json --parts DIR --adni DIR --which first|all    # exit 1 if one fails
  python rest380.py join OUT.json --parts DIR --adni DIR --checks F
  python rest380.py rule OUT.json --checks F --again F [--out TXT]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import all371 as X
import bias304 as F
import both304 as B
import codes323 as Q
import fair344 as O
import one339 as N
import pairs328 as P
import ways323 as M

H = Path(__file__).resolve().parent
LIST = json.loads((H / "lists380.json").read_text())["measures"]
NAMES = [x["name"] for x in LIST]
FILES = {"F16": X.FILES["F16"], "W": [("stage317/codes/W512_s0.npz", "d9505d826a28")]}
WEIGHTS = (0.0, 0.1, 0.3, 0.6, 0.9)  # the code's share of the reader's input; 0 is the list alone
CHUNKS, SHUFFLES = 35, 5
WAYS = ("A", "B")
CODED = {"code": "F16", "patterns": "W", **{f"others{i}": "F16" for i in range(SHUFFLES)}}
FIRST = [("again", "side", 0)] + [("alone", h, i) for h in X.HOWS for i in range(X.CHUNKS)] + [("list", w, i) for w in WAYS for i in range(CHUNKS)] + [("whole", "-", i) for i in range(CHUNKS)]
REST = [(k, "A", i) for k in list(CODED)[2:] + ["code"] for i in range(CHUNKS)] + [(k, w, i) for k, w in (("code", "B"), ("patterns", "A"), ("patterns", "B")) for i in range(CHUNKS)]
SAVED84 = {"T1": "stage323c/parts/best_T1_W_{i}of6.npz", "FLAIR": "stage323c/parts/best_FLAIR_W_{i}of6.npz", "side": "stage323b/parts/best_both_W_{i}of6.npz"}
LINE, SAME, REPEAT, ROUND, NOISE, SUM = 0.02, 1e-9, 1e-6, 1e-5, 0.01, 0.995
SINGLE = {"hippocampus volume, left and right": ("ST29SV", "ST88SV"), "lesion load": (B.LESION,)}
SETS = ("families alike", "plain mean", *X.FAMILIES, "of the 84", "of the other 169", *SINGLE)
WHAT = ("bias", "usual", "reading", "spread")


# --- the reader ------------------------------------------------------------------------------------------------------


def loo(x, t):
    """Each target's smallest leave-one-out squared error of the reader's ridge stage, over its penalties. x and t of the fitting people."""
    import score260

    x, t = x - x.mean(0), t - t.mean(0)
    eig, u = np.linalg.eigh(x @ x.T)
    eig, turned, sq = np.maximum(eig, 0.0), u.T @ t, u**2
    errs = []
    for a in score260.GRIDS["wide"]["ridge"]:
        keep = eig / (eig + a)
        errs.append((((t - u @ (keep[:, None] * turned)) / (1 - 1 / len(x) - sq @ keep)[:, None]) ** 2).sum(0))
    return np.min(errs, axis=0)


class Kernel:
    """panel_check.LooKernel on columns that keep the sizes they come with; the kernel's width goes by `size` columns, not by their number."""

    def __init__(self, x_train, x_test, gammas, alphas, size):
        from panel_check import rbf

        self.design_train, self.design_test = (np.column_stack([np.ones(len(x)), x]) for x in (x_train, x_test))
        self.alphas, self.kernels = alphas, {}
        for g in gammas:
            lam, vec = np.linalg.eigh(rbf(x_train, x_train, g / size))
            self.kernels[g] = np.maximum(lam, 0.0), vec, rbf(x_test, x_train, g / size)


def fits(x, z, m, a, y, size):
    """ways323.fold_fits, with the columns' sizes kept."""
    import panel_check

    old = panel_check.LooKernel
    panel_check.LooKernel = lambda x_fit, x_held, gammas, alphas: Kernel(x_fit, x_held, gammas, alphas, size)
    try:
        return M.fold_fits(x, z, m, a, y)
    finally:
        panel_check.LooKernel = old


def fold(lists, codes, m, a, y, shares=WEIGHTS):
    """One fold for one measure. lists, codes: (fitting people, scored people), each standardized on the fitting people. Every target gets the share of the code with the smallest error in `loo`;
    ways323's "as now": each target its own share and settings; the other ways: both with the share and settings of the outcome. Also the shares chosen: measure, treatments, outcomes."""
    k, size, units = a.shape[1], lists[0].shape[1], codes[0].shape[1]
    both = [tuple(np.hstack([l * np.sqrt(1 - s), c * np.sqrt(s * size / units)]) if s else l for l, c in zip(lists, codes)) for s in shares]
    pick = np.argmin([loo(x, np.hstack([m, a, y])) for x, _ in both], axis=0)
    own, out = np.zeros((len(lists[1]), 1)), {way: (np.zeros((len(lists[1]), k)), np.zeros((len(lists[1]), k))) for way in M.WAYS}
    for i, (x, z) in enumerate(both):
        ja, jy = pick[1 : 1 + k] == i, pick[1 + k :] == i
        if not (pick[0] == i or ja.any() or jy.any()):
            continue
        j = np.flatnonzero(ja | jy) if (ja | jy).any() else np.array([0])
        p, got = fits(x, z, m, a[:, j], y[:, j], size)
        if pick[0] == i:
            own = p
        for way in M.WAYS:
            for t, mine in enumerate((ja, jy) if way == M.WAYS[0] else (jy, jy)):
                out[way][t][:, mine] = got[way][t][:, mine[j]]
    return own, out, pick


def estimate(lists, codes, m, name, held, seed, shares=WEIGHTS):
    """ways323.estimate for one measure m (people, 1), with fold() as the reader. Also how often each share was chosen: (shares, 3 for measure, treatments, outcomes)."""
    import code_to_code as T

    m = (m - m.mean(0)) / m.std(0)
    n, (a, y) = len(m), F.studies(m[:, 0], name, F.K)
    w = F.weights(int(held.sum()), seed)
    left, pm, count = {way: (a.copy(), y.copy()) for way in M.WAYS}, np.zeros(m.shape), np.zeros((len(shares), 3))
    for h in T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h)
        pm[h], got, pick = fold(T.standardize(lists[fit], lists[h]), T.standardize(codes[fit], codes[h]), m[fit], a[fit], y[fit], shares)
        for way in M.WAYS:
            for i in (0, 1):
                left[way][i][h] -= got[way][i]
        for t, group in enumerate(np.split(pick, [1, 1 + F.K])):
            count[:, t] += np.bincount(group, minlength=len(shares))
    mean = lambda v: v.mean(1, keepdims=True)
    slopes = {way: F.left(w, ra[held], ry[held]) for way, (ra, ry) in left.items()}
    return (mean(F.price(w, a[held], y[held])), F.unread(w, m[held], pm[held]), np.array([mean(slopes[way]) for way in M.WAYS]), np.array([[slopes[way][0].std(ddof=1)] for way in M.WAYS])), count


# --- the parts -------------------------------------------------------------------------------------------------------


def name_of(kind, how, chunk):
    return f"{kind}_{how}_{chunk}"


def files_cmd(a):
    ids = None
    for kind, runs in FILES.items():
        for f, sha in runs:
            got = hashlib.sha256((Path(a.adni) / f).read_bytes()).hexdigest()[:12]
            if got != sha:
                raise SystemExit(f"CHECK 1 FAILS: {f} is {got}, not {sha}")
            with np.load(Path(a.adni) / f) as d:
                here = [d[x].astype(str).tolist() for x in ("ids_train", "ids_val", "ids_test")]
                ids = ids or here
                if here != ids or d["code_train"].shape[2] != 512:
                    raise SystemExit(f"CHECK 1 FAILS: {f} holds other people, another order or another width")
    print("CHECK 1 passes:", sum(map(len, FILES.values())), "code files are the named ones, the same people in the same order", flush=True)


def load(adni, kind, how):
    """{run: (people of the bank, columns)} and the people's IDs. The patterns keep their natural sizes, as in stage 323."""
    import adni_anchors as A

    reps, ids = A.representations({f"{kind}_{i}": str(Path(adni) / f) for i, (f, _) in enumerate(FILES[kind])}, {}, [], None)
    assert all(r[1] == 512 for r in reps.values()), "another width"
    return {k: Q.natural(P.columns(r, how), 512 if kind == "W" else 0) for k, r in reps.items()}, ids


def score_cmd(a):
    t0 = time.time()
    codes, ids = load(a.adni, "W" if a.kind == "alone" else CODED.get(a.kind, "F16"), a.how if a.kind in ("alone", "again") else "side")
    names, rows, y, held, seed = X.table(ids, a)
    codes = {k: x[rows] for k, x in codes.items()}
    more = {}
    if a.kind in ("again", "alone"):
        want = X.chunk_of("again" if a.kind == "again" else "bias", a.chunk)
        y = y[:, [names.index(x) for x in want]]
        got, labels = [M.estimate(x, y, want, held, seed) for x in codes.values()], list(codes)
    else:
        table, mine = y[:, [names.index(x) for x in NAMES]], range(int(a.chunk), len(LIST), CHUNKS)
        want = [NAMES[j] for j in mine]
        if a.kind.startswith("others"):  # seed 42's code of other people, shuffled within the training people and within the scored people
            r, order = np.random.default_rng([380, int(a.kind[-1])]), np.arange(len(rows))
            for group in (np.flatnonzero(~held), np.flatnonzero(held)):
                order[group] = r.permutation(group)
            assert np.array_equal(held[order], held)
            codes = {a.kind: codes["F16_0"][order]}
        if a.kind == "whole":
            got, labels = [M.estimate(table, table[:, list(mine)], want, held, seed)], ["whole"]
        else:
            each, count, far = [], [], 0.0
            for j in mine:
                rest = table[:, [i for i, x in enumerate(NAMES) if x not in LIST[j][f"out {a.how}"]]]
                assert rest.shape[1] == len(LIST) - len(LIST[j][f"out {a.how}"])
                m, x = table[:, [j]], NAMES[j]
                if a.kind == "list":  # the old reader; and the new one with no code, which must agree
                    each.append([M.estimate(rest, m, [x], held, seed)])
                    new = estimate(rest, codes["F16_0"], m, x, held, seed, (0.0,))[0]
                    far = max(far, *(float(np.abs(p - q).max()) for p, q in zip(new, each[-1][0])))
                else:
                    one = [estimate(rest, c, m, x, held, seed) for c in codes.values()]
                    each.append([o[0] for o in one])
                    count.append([o[1] for o in one])
            got, labels = [tuple(np.concatenate([e[r][i] for e in each], axis=-1) for i in range(4)) for r in range(len(each[0]))], ["list"] if a.kind == "list" else list(codes)
            more = {"far": far} if a.kind == "list" else {"count": np.array(count)}
    np.savez(a.out, names=want, labels=labels, ways=M.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))}, **more)
    print(f"PART {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


# --- the numbers -----------------------------------------------------------------------------------------------------


def take(files, runs, order):
    """price (1001, measures); reading, bias (gentler), usual (runs, 1001, measures); spread (runs, measures); measures in the given order."""
    got = {}
    for f in files:
        with np.load(f) as d:
            at = [d["ways"].astype(str).tolist().index(w) for w in (M.GENTLE, "as now")]
            assert int(d["held"]) == X.NEW_PEOPLE and len(d["labels"]) == runs and np.isfinite(d["bias"]).all() and np.isfinite(d["unread"]).all(), f
            for j, x in enumerate(d["names"].astype(str)):
                assert x not in got, x
                got[x] = d["price"][:, j], 1 - d["unread"][:, :, j], *(d["bias"][:, i, :, j] for i in at), d["spread"][:, at[0], j]
    return dict(zip(("price", "reading", "bias", "usual", "spread"), (np.stack([got[x][k] for x in order], -1) for k in range(5))))


def value(parts, kind, how):
    return take([Path(parts) / f"{name_of(kind, how, i)}.npz" for i in range(CHUNKS)], 3 if kind == "code" else 1, NAMES)


def old(adni, kind, how, order):
    return take([Path(adni) / f"stage371/parts/bias_{kind}_{how}_{i}.npz" for i in range(X.CHUNKS)], 3, order)


def weights(group):
    if group == "families alike":
        w = sum(weights(f) for f in X.FAMILIES)
    elif group in SINGLE:
        w = np.array([float(x in SINGLE[group]) for x in NAMES])
    else:
        w = np.array([float({"plain mean": True, "of the 84": x["old"], "of the other 169": not x["old"]}.get(group, x["family"] == group)) for x in LIST])
    assert w.sum() > 0, group
    return w / w.sum()


def runs_of(x):
    """(runs, 1 + draws) -> (1 + draws,): the middle run. People are drawn again in every row; three runs are drawn again as well (fair344.drawn), one run cannot be."""
    return O.drawn(x) if len(x) == 3 else x[0]


def gap(first, second, w, what="bias"):
    """[value, low, high]: above 0, the first is better."""
    sign = 1 if what == "reading" else -1
    return O.ends(sign * (runs_of(first[what] @ w) - runs_of(second[what] @ w)))


def helped(v):
    return v[0] >= LINE and v[1] > 0


def checks_cmd(a):
    parts, adni, c = Path(a.parts), Path(a.adni), {"files": sum(map(len, FILES.values()))}  # the job ran files_cmd; it stops there if a file differs
    price = old(adni, "F16", "side", X.NAMES)["price"]
    at = [X.NAMES.index(x) for x in NAMES]
    c["nothing adjusted"] = max([N.far(value(parts, k, w)["price"], price[:, at]) for k, w in (("list", "A"), ("list", "B"), ("whole", "-"))]
                                + [N.far(take([parts / f"{name_of('alone', h, i)}.npz" for i in range(X.CHUNKS)], 1, X.NAMES)["price"], price) for h in X.HOWS])
    c["code again"] = 0.0
    with np.load(parts / f"{name_of('again', 'side', 0)}.npz") as d:
        assert len(d["names"]) == 14
        for j, x in enumerate(d["names"].astype(str)):
            with np.load(adni / f"stage371/parts/bias_F16_side_{X.LIST[X.NAMES.index(x)]['chunk']}.npz") as e:
                i = e["names"].astype(str).tolist().index(x)
                c["code again"] = max(c["code again"], *(N.far(d[k][..., j], e[k][..., i]) for k in X.KEYS))
    c["patterns again"] = {h: max(N.distance(parts / f"{name_of('alone', h, i)}.npz", adni / SAVED84[h].format(i=i), X.KEYS) for i in range(X.OLD_CHUNKS)) for h in X.HOWS}
    c["reader without a code"] = max(float(np.load(parts / f"{name_of('list', w, i)}.npz")["far"]) for w in WAYS for i in range(CHUNKS))
    reading = {w: value(parts, "list", w)["reading"][0, 0] for w in WAYS}
    c["best read from its list"] = {w: [float(r.max()), LIST[int(r.argmax())]["what"]] for w, r in reading.items()}
    if a.which == "all":
        c["nothing adjusted"] = max([c["nothing adjusted"]] + [N.far(value(parts, k, w)["price"], price[:, at]) for k, w, i in REST if i == 0])
        plain, w = value(parts, "list", "A"), weights("families alike")
        c["other people's code, gain"] = [gap(value(parts, f"others{i}", "A"), plain, w) for i in range(SHUFFLES)]
    Path(a.out).write_text(json.dumps(c, default=float))
    ok = passed(c)
    print("CHECKS", c, ok, flush=True)
    return all(v for k, v in ok.items() if a.which == "all" or not k.startswith("7"))


def passed(c):
    others = c.get("other people's code, gain", [])
    return {"1 the code files are the named ones": c["files"] == sum(map(len, FILES.values())),
            "2 the bias with nothing adjusted is stage 371's": c["nothing adjusted"] <= SAME,
            "3 our code repeats stage 371 on fourteen measures": c["code again"] <= ROUND,
            "4 the 512 patterns repeat stage 323 on the 84": len(c["patterns again"]) == 3 and all(v <= REPEAT for v in c["patterns again"].values()),
            "5 the new reader without a code is the old reader": c["reader without a code"] <= SAME,
            "6 no measure is a sum of its list": all(v[0] <= SUM for v in c["best read from its list"].values()),
            "7 other people's code does not help": len(others) == SHUFFLES and np.mean([v[0] for v in others]) < NOISE and sum(helped(v) for v in others) <= 1}


def join_cmd(a):
    assert all(passed(json.loads(Path(a.checks).read_text())).values()), "a check fails"
    v = {"our code": old(a.adni, "F16", "side", NAMES), "the whole list, the measure too": value(a.parts, "whole", "-")}
    for w in WAYS:
        v |= {f"list {w}": value(a.parts, "list", w), f"list {w} + our code": value(a.parts, "code", w), f"list {w} + 512 patterns": value(a.parts, "patterns", w)}
    price = v["our code"]["price"][0]
    out = {"nothing adjusted": {g: float(price @ weights(g)) for g in SETS}, "answers": {}, "values": {}, "runs": {}, "rule": {}, "wins": {}, "shares": {}}
    asks = [(f"list {w}", "our code") for w in WAYS] + [(f"list {w} + {x}", f"list {w}") for w in WAYS for x in ("our code", "512 patterns")] + [("list A", "list B")]
    for g in SETS:
        w = weights(g)
        for y in WHAT:
            for k, x in v.items():
                out["values"][f"{k}; {y}; {g}"] = O.ends(runs_of(x[y] @ w)) if y != "spread" else float(np.median(x[y] @ w))
                out["runs"][f"{k}; {y}; {g}"] = (x[y][:, 0] @ w if y != "spread" else x[y] @ w).tolist()
            if y != "spread":
                for p, q in asks:
                    out["answers"][f"{p} against {q}; {y}; {g}"] = gap(v[p], v[q], w, y)
    for k, x in v.items():
        out["rule"][k] = float(np.median(np.abs(x["usual"][:, 0] - price * (1 - x["reading"][:, 0])) @ weights("families alike")))
    middle = {k: np.median(x["bias"][:, 0], 0) for k, x in v.items()}
    out["wins"] = {f"{p} against {q}": int((middle[p] < middle[q]).sum()) for p, q in asks}
    for k in ("code", "patterns", *(f"others{i}" for i in range(SHUFFLES))):
        for w in WAYS if k in ("code", "patterns") else "A":
            n = np.concatenate([np.load(Path(a.parts) / f"{name_of(k, w, i)}.npz")["count"] for i in range(CHUNKS)]).sum((0, 1))
            out["shares"][f"{k} {w}"] = (n / n.sum(0)).T.tolist()  # measure, treatments, outcomes; each over WEIGHTS
    # question 3, all 253
    w = X.weights(X.COUNTS)
    se = {h: old(a.adni, "Se", h, X.NAMES) for h in X.HOWS}
    pattern = {h: take([Path(a.parts) / f"{name_of('alone', h, i)}.npz" for i in range(X.CHUNKS)], 1, X.NAMES) for h in X.HOWS}
    out["patterns"] = {}
    for scans, h in X.SCANS.items():
        p, q = ({y: s["side"][y] if h == "side" else (s["T1"][y] + s["FLAIR"][y]) / 2 for y in ("bias", "usual", "reading")} for s in (se, pattern))
        for y in ("bias", "usual", "reading"):
            for g in X.GROUPS:
                w = X.weights(g)
                out["patterns"][f"{scans}; {y}; {g}"] = {"gap": gap(p, q, w, y), "contrastive": O.ends(runs_of(p[y] @ w)), "patterns": O.ends(runs_of(q[y] @ w))}
    keys = [f"list {w}{x}; bias; families alike" for w in WAYS for x in (" against our code", f" + our code against list {w}")]
    out["words"] = {k: X.word(out["answers"][k], LINE) for k in keys} | {s: X.word(out["patterns"][f"{s}; bias; {X.COUNTS}"]["gap"], LINE) for s in X.SCANS}
    out["each"] = {k: x.tolist() for k, x in middle.items()} | {"nothing adjusted": price.tolist(), **{f"reading, {k}": np.median(x["reading"][:, 0], 0).tolist() for k, x in v.items()}}
    out["names"] = NAMES
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------

MAIN = (("QUESTION 1, way A: the list alone against our code alone", "list A against our code"), ("            way B", "list B against our code"),
        ("QUESTION 2, way A: the list with our code against the list alone", "list A + our code against list A"), ("            way B", "list B + our code against list B"))


def rule_cmd(a):
    c, again = (json.loads(Path(f).read_text()) for f in (a.checks, a.again))
    ok = {**passed(c), "8 the numbers counted again and fitted again by a second program": bool(again["agrees"])}
    f, g3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    lines = ["CHECKS"] + [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()] + [f"  {k}: {v}" for k, v in c.items()] + [f"  again: {again}"]
    if not all(ok.values()):
        lines.append("A CHECK FAILS: NO COMPARISON IS READ")
    else:
        d = json.loads(Path(a.result).read_text())
        lines.append("\nMAIN: bias left, gentler adjustment, mean of the four family means over 245 single measures; above 0: the first named leaves less")
        for title, ask in MAIN:
            v, u = (d["answers"][f"{ask}; {y}; families alike"] for y in ("bias", "usual"))
            lines += [f"  {title}", f"     {f(v)}: {X.word(v, LINE)}", f"     usual adjustment {f(u)}: {X.word(u, LINE)}"]
        lines.append("  QUESTION 3: the contrastive code against 512 main patterns, 2 mm, all 253 measures")
        for s in X.SCANS:
            v, u = (d["patterns"][f"{s}; {y}; {X.COUNTS}"] for y in ("bias", "usual"))
            lines += [f"     {s}: {f(v['gap'])}: {X.word(v['gap'], LINE)} (contrastive {g3(v['contrastive'])}, patterns {g3(v['patterns'])})", f"        usual adjustment {f(u['gap'])}: {X.word(u['gap'], LINE)}"]
        kinds = list(dict.fromkeys(k.split("; ")[0] for k in d["values"]))
        for y, title in (("bias", "BIAS LEFT, gentler adjustment"), ("usual", "BIAS LEFT, usual adjustment"), ("reading", "READING, R2"), ("spread", "HOW MUCH ONE STUDY'S ESTIMATE VARIES, gentler adjustment")):
            lines.append(f"\n{title}: " + "; ".join(SETS))
            if y in ("bias", "usual"):
                lines.append(f"  {'nothing adjusted':34s} " + " ".join(f"{d['nothing adjusted'][s]:.3f}" for s in SETS))
            lines += [f"  {k:34s} " + " ".join(f"{(v[0] if isinstance(v, list) else v):.3f}" for v in (d["values"][f"{k}; {y}; {s}"] for s in SETS)) for k in kinds]
        lines.append("\nWITH INTERVALS, families alike, bias left")
        lines += [f"  {k:34s} {g3(d['values'][f'{k}; bias; families alike'])}; runs {', '.join(f'{x:.4f}' for x in d['runs'][f'{k}; bias; families alike'])}" for k in kinds]
        lines.append("\nEVERY COMPARISON, bias left: gap by group; in how many of the 245 the first leaves less")
        for ask, n in d["wins"].items():
            lines += [f"  {ask}: {n} of {len(NAMES)}"] + [f"     {s:36s} {f(d['answers'][f'{ask}; bias; {s}'])}; reading {f(d['answers'][f'{ask}; reading; {s}'])}" for s in SETS]
        lines.append("\nTHE CONTRASTIVE CODE AGAINST 512 PATTERNS, every group: bias left; usual; reading")
        lines += [f"  {s}, {k:26s} " + "; ".join(f(d["patterns"][f"{s}; {y}; {k}"]["gap"]) for y in ("bias", "usual", "reading")) for s in X.SCANS for k in X.GROUPS]
        lines.append("\nBIAS RULE, usual adjustment: mean absolute error; " + "; ".join(f"{k} {v:.4f}" for k, v in d["rule"].items()))
        lines.append(f"\nSHARE OF THE CODE CHOSEN {WEIGHTS}: for the measure's reading; treatments; outcomes")
        lines += [f"  {k:12s} " + "; ".join(" ".join(f"{x:.2f}" for x in v) for v in s) for k, s in d["shares"].items()]
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="", flush=True)
    return all(ok.values())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("which", choices=("first", "rest"))
    sub.add_parser("files").add_argument("--adni", required=True)
    r = sub.add_parser("score")
    r.add_argument("out")
    for flag in ("--kind", "--how", "--chunk", *B.FLAGS):
        r.add_argument(flag, required=True)
    for cmd, flags in (("checks", ("--parts", "--adni", "--which")), ("join", ("--parts", "--adni", "--checks")), ("rule", ("--checks", "--again"))):
        q = sub.add_parser(cmd)
        q.add_argument("result" if cmd == "rule" else "out")
        for flag in flags:
            q.add_argument(flag, required=True)
        if cmd == "rule":
            q.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "list":
        print("\n".join(" ".join(map(str, x)) for x in (FIRST if a.which == "first" else REST)))
        return 0
    good = {"files": files_cmd, "score": score_cmd, "checks": checks_cmd, "join": join_cmd, "rule": rule_cmd}[a.cmd](a)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
