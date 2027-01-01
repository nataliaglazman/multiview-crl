"""Stage 323, part 4 (rules in NOTES.md, "Part 4", written before any of these results): do parts 1 to 3 hold in other kinds of study? Stage 304's
study with one thing changed at a time:

  several   five brain measures at once drive the treatment and the outcome, each with a size of its own for either
  cut-off   the measure only counts beyond a cut-off: a quarter of the people differ from the rest
  small     only the 272 people no code was trained on, with the very studies drawn before

Same people, measures, reader, folds, resamples and ways to adjust (ways323.fold_fits). Nothing is trained. Group results only: no subject ID, no
per-person value.

  python studies323.py list                                                                                                # the parts: HOW CODE CHUNK
  python studies323.py part OUT.npz --how both|T1|FLAIR --code E|R|A|X|W|Wraw|P|Praw|true --chunk I/N --measures F <input flags>            # cluster
  python studies323.py join OUT.json --parts DIR --parts1 DIR --parts2 DIR --parts3 DIR     # parts1 to 3: what parts 1 to 3 saved          # cluster
  python studies323.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import codes323 as Q
import core281 as C
import ways323 as M
import why318 as W
from check318 import ends, middle

KINDS, FEW = ("several", "cut-off", "small"), 50  # FEW: how many studies are drawn a measure; small has the 100 of parts 1 to 3
OLD, CHECKED = "old", (B.LESION, F.VENT)  # parts 1 to 3's study, made again for two measures
CODES, TRUE = ("E", "R", "A", "W", "Wraw", "P", "Praw", "X"), "true"
PARTS = [("both", TRUE, f"{i}/6") for i in range(6)] + [(h, c, f"{i}/6") for c in CODES for h in C.VIEWS + ("both",) for i in range(6)]
WAYS, GENTLE = M.WAYS, M.GENTLE
CLAIMS = (("1", "one scan"), ("2", "one scan"), ("3", "one scan"), ("3", "both scans"))  # pairs of codes323.PAIRS in which the trained code led
SETTINGS = {"one scan": C.VIEWS, "both scans": ("both",), "T1 alone": ("T1",), "FLAIR alone": ("FLAIR",)}
ALIKE = 0.5  # how far the sums of five that drive the treatment and the outcome must go together (their correlation)
KNOWN = 0.15  # the true measures may leave this share of the bias
LEAST = 0.02  # a lead counts from this share of the bias: the most that equal codes differed by in the made-up small studies (worlds323d.py)


def unit(x):
    return (x - x.mean(0)) / x.std(0)


def seed_of(kind, name):
    return [323, KINDS.index(kind), zlib.crc32(name.encode())]


def draw(u, v, seed, k):
    """bias304.studies with one number a person for the treatment (u) and another for the outcome (v): (treatments, outcomes), each (n, k)."""
    r = np.random.default_rng(seed)
    a = (r.random((len(u), k)) < 0.1 + 0.8 / (1 + np.exp(-u[:, None]))).astype(np.float64)
    return a, v[:, None] + a + r.standard_normal((len(u), k))


def several(z, j, name):
    """Measure j and four others, each raising or lowering both sums by random amounts: (the five, the treatment's sum, the outcome's sum). The
    amounts are drawn again until the two sums go together, because otherwise there is little bias to remove."""
    r = np.random.default_rng([*seed_of("several", name), 1])
    five = np.r_[j, r.choice(np.delete(np.arange(z.shape[1]), j), 4, replace=False)]
    while True:
        sign = r.choice([-1.0, 1.0], 5)
        u, v = (unit(z[:, five] @ (sign * r.random(5))) for _ in range(2))
        if (u * v).mean() >= ALIKE:
            return five, u, v


def beyond(m, name):
    """The highest quarter of a measure against the rest, or the lowest: a coin toss fixed by its name."""
    m = m * np.random.default_rng([*seed_of("cut-off", name), 1]).choice([-1.0, 1.0])
    return unit((m.argsort(kind="stable").argsort() >= 0.75 * len(m)).astype(np.float64))


def studies(z, names, j):
    """{kind: (what the treatment follows (n, 1), treatments (n, k), outcomes (n, k))} for measure j of all the measures z, each of spread 1. The
    draws depend on the measure's name alone, so every code meets the same studies."""
    _, u, v = several(z, j, names[j])
    t, few = beyond(z[:, j], names[j]), min(FEW, F.K)
    return {"several": (u[:, None], *draw(u, v, seed_of("several", names[j]), few)), "cut-off": (t[:, None], *draw(t, t, seed_of("cut-off", names[j]), few)),
            "small": (z[:, [j]], *F.studies(z[:, j], names[j], F.K))}


def together(drawn, kind):
    return tuple(np.hstack([d[kind][i] for d in drawn]) for i in range(3))


def adjust(x, kinds, held, seed):
    """One code (people, columns) and {kind: (u, treatments, outcomes)} over the same people. Returns {kind: price (1 + resamples, measures), unread, bias
    (ways, 1 + resamples, measures), spread (ways, measures)}, read in the held-out people. As ways323.estimate, for studies already drawn."""
    import code_to_code as T

    n, w = len(x), F.weights(int(held.sum()), seed)
    u, a, y = (np.hstack([v[i] for v in kinds.values()]) for i in range(3))
    left, pu = {way: (a.copy(), y.copy()) for way in WAYS}, np.zeros(u.shape)
    for h in T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h)
        pu[h], got = M.fold_fits(*T.standardize(x[fit], x[h]), u[fit], a[fit], y[fit])
        for way in WAYS:
            for i in (0, 1):
                left[way][i][h] -= got[way][i]
    out, at, first = {}, 0, 0
    for kind, (follows, treatments, _) in kinds.items():
        q = follows.shape[1]
        k = treatments.shape[1] // q
        c, d, mean = slice(at, at + q * k), slice(first, first + q), lambda v: v.reshape(len(w), q, k).mean(2)
        slopes = [F.left(w, left[way][0][held][:, c], left[way][1][held][:, c]) for way in WAYS]
        out[kind] = {"price": mean(F.price(w, a[held][:, c], y[held][:, c])), "unread": F.unread(w, u[held][:, d], pu[held][:, d]),
                     "bias": np.array([mean(s) for s in slopes]), "spread": np.array([s[0].reshape(q, k).std(1, ddof=1) for s in slopes])}
        at, first = at + q * k, first + q
    return out


def estimate(x, drawn, held, seed, old=()):
    """Every kind of study for one code. drawn: one measure's studies() each; old: parts 1 to 3's own studies, to check this script."""
    everyone = {kind: together(drawn, kind) for kind in KINDS if kind != "small"}
    if old:
        everyone[OLD] = together(old, OLD)
    few = {"small": tuple(v[held] for v in together(drawn, "small"))}
    return {**adjust(x, everyone, held, seed), **adjust(x[held], few, np.ones(int(held.sum()), bool), seed)}


def truth(z, names, j, d, held, seed):
    """The same for a code that is the very measures that drive measure j's studies d."""
    return {"several": adjust(z[:, several(z, j, names[j])[0]], {"several": d["several"]}, held, seed)["several"],
            "cut-off": adjust(z[:, [j]], {"cut-off": d["cut-off"]}, held, seed)["cut-off"],
            "small": adjust(z[held][:, [j]], {"small": tuple(v[held] for v in d["small"])}, np.ones(int(held.sum()), bool), seed)["small"]}


def side_by_side(parts):
    """Several measures' results as one: the measures are the last axis of every array."""
    return {kind: {k: np.concatenate([g[kind][k] for g in parts], axis=-1) for k in parts[0][kind]} for kind in parts[0]}


def load(a):
    """[one (people, columns) a copy] over the bank's people in order, and the people's IDs (training, held out)."""
    if a.code in "ER":
        reps, ids, labels = W.load(a)
        return [B.block(reps[x], a.how) for x in labels], ids
    codes, ids = Q.load(a)
    return list(codes.values())[: 1 if a.code == "X" else None], ids


def part_cmd(a):
    import adni_anchors as A

    t0 = time.time()
    if a.code == TRUE:
        ids = A.representations({"any": str(Path(a.adni) / "stage317" / "codes" / "W512_s0.npz")}, {}, [], None)[1]
    else:
        codes, ids = load(a)
    table, rows, y, _, seed = B.table("whole", ids, a)
    held, names = rows >= len(ids[0]), F.measures_of(a.measures)
    z = unit(y[:, [table.index(x) for x in names]])
    i, n = (int(x) for x in a.chunk.split("/"))
    pick = list(range(len(names)))[i::n]
    drawn, extra = [studies(z, names, j) for j in pick], {}
    if a.code == TRUE:
        copies = [side_by_side([truth(z, names, j, d, held, seed) for j, d in zip(pick, drawn)])]
    else:
        old = [{OLD: (z[:, [names.index(x)]], *F.studies(z[:, names.index(x)], x, F.K))} for x in CHECKED] if i == 0 else []
        order = np.random.default_rng(323).permutation(len(rows)) if a.code == "X" else np.arange(len(rows))
        copies = [estimate(x[rows][order], drawn, held, seed, old) for x in codes]
        extra = {"checked": CHECKED} if old else {}
    np.savez(a.out, names=[names[j] for j in pick], ways=WAYS, held=int(held.sum()), copies=len(copies), **extra,
             **{f"{kind} {k}": copies[0][kind][k] if k == "price" else np.array([c[kind][k] for c in copies]) for kind in copies[0] for k in ("price", "unread", "bias", "spread")})
    print(f"PART {a.how} {a.code} {a.chunk}: {len(pick)} measures, {len(copies)} copies, {int(held.sum())} held out, {time.time() - t0:.0f} s", flush=True)


def load_parts(folder, how, code):
    """{kind: {measure: {price (1001,), unread (copies, 1001), bias (copies, ways, 1001), spread (copies, ways)}}}"""
    out = {}
    for path in sorted(Path(folder).glob(f"{how}_{code}_*of*.npz")):
        with np.load(path) as d:
            assert tuple(d["ways"]) == WAYS
            for kind in (*KINDS, OLD):
                if f"{kind} bias" in d:
                    for j, x in enumerate(d["checked" if kind == OLD else "names"].astype(str)):
                        assert x not in out.setdefault(kind, {}) and d[f"{kind} bias"].shape[1:3] == (len(WAYS), 1001)
                        out[kind][x] = {"price": d[f"{kind} price"][:, j], **{k: d[f"{kind} {k}"][..., j] for k in ("unread", "bias", "spread")}}
    assert out, (how, code)
    return out


def join(a):
    got = {(h, c): load_parts(a.parts, h, c) for h, c in dict.fromkeys(p[:2] for p in PARTS)}
    measures = sorted(got["both", TRUE]["small"])
    gap, far = {"parts 1 to 3's numbers": 0.0, "nothing adjusted": 0.0}, lambda p, q: float(np.abs(p - q).max())
    for (h, c), kinds in got.items():
        assert all(sorted(kinds[kind]) == measures for kind in KINDS), (h, c)
        if c in (TRUE, "X"):
            continue
        folder = a.parts3 if h != "both" else a.parts1 if c in "ER" else a.parts2
        saved, again = Q.load_parts(folder, f"best_{h}_{c}" + ("_0" if c in "ER" else "")), kinds[OLD]
        assert sorted(saved) == measures and sorted(again) == sorted(CHECKED)
        for x, v in again.items():
            gap["parts 1 to 3's numbers"] = max(gap["parts 1 to 3's numbers"], *(far(v[k], saved[x][k]) for k in ("price", "unread", "bias")))
        gap["nothing adjusted"] = max(gap["nothing adjusted"], *(far(v["price"], saved[x]["price"]) for x, v in kinds["small"].items()))
        kinds[OLD] = saved
    out = {"gate": gap, "price": {}, "control": {}, "true": {}, "pairs": {}, "agree": {}, "ways": {}, "codes": {}, "measures": len(measures)}
    for kind in (OLD, *KINDS):
        price = out["price"][kind] = float(np.mean([v["price"][0] for v in got["both", "R"][kind].values()]))
        mean = {(h, c): np.mean([v["bias"] for v in k[kind].values()], axis=0) / price for (h, c), k in got.items() if kind in k}
        setting = lambda s, c: sum(mean[h, c] for h in SETTINGS[s]) / len(SETTINGS[s])
        if kind != OLD:
            out["control"][kind] = {h: {way: float(mean[h, "X"][0, j, 0]) for j, way in enumerate(WAYS)} for h in C.VIEWS + ("both",)}
            out["true"][kind] = {way: float(mean["both", TRUE][0, j, 0]) for j, way in enumerate(WAYS)}
        for n, versions, other in Q.PAIRS:
            for s, views in SETTINGS.items():
                for j, way in enumerate(WAYS):
                    v = out["pairs"][f"{kind}; {n}; {s}; {way}"] = Q.versus({c: setting(s, c)[:, j] for c in versions}, setting(s, other)[:, j])
                each = lambda c: np.array([middle(sum(got[h, c][kind][x]["bias"][:, WAYS.index(GENTLE)] for h in views))[0] for x in measures])
                out["agree"][f"{kind}; {n}; {s}"] = int((each(other) < each(out["pairs"][f"{kind}; {n}; {s}; {GENTLE}"]["code"])).sum())
        for c in CODES[:-1]:
            for s, views in SETTINGS.items():
                b, g = setting(s, c), WAYS.index(GENTLE)
                out["ways"][f"{kind}; {c}; {s}"] = {"gentler": ends(middle(b[:, g])), "as now": ends(middle(b[:, 0])), **M.change(b[:, g], b[:, 0])}
                rows = [got[h, c][kind][x] for h in views for x in measures]
                out["codes"][f"{kind}; {c}; {s}"] = {"read": float(np.median(np.mean([1 - v["unread"][:, 0] for v in rows], axis=0))), **{
                    way: {"spread": float(np.median(np.mean([v["spread"][:, j] for v in rows], axis=0))),
                          "typical": float(np.median(np.mean([np.sqrt(v["bias"][:, j, 0] ** 2 + v["spread"][:, j] ** 2) for v in rows], axis=0)))} for j, way in enumerate(WAYS)}}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", gap, flush=True)


def word(delta, pairs):
    """Is the lead seen again: LEAST or more, the 95% interval and every pair of copies on that side of 0."""
    if delta[0] >= LEAST and delta[1] > 0 and min(pairs) > 0:
        return "still ahead"
    return "behind" if delta[0] <= -LEAST and delta[2] < 0 and max(pairs) < 0 else "not shown"


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]", lambda x: f"{100 * x:.1f}"
    g, price = d["gate"], d["price"]
    ok = g["parts 1 to 3's numbers"] <= M.NEAR and g["nothing adjusted"] <= M.SAME
    fair = {kind: max(abs(v[GENTLE] - 1) for v in d["control"][kind].values()) * price[kind] <= M.CONTROL for kind in KINDS}
    known = {kind: abs(d["true"][kind][GENTLE]) <= KNOWN for kind in KINDS}
    use = [kind for kind in KINDS if fair[kind] and known[kind]]
    lines = ["Gate, against what parts 1 to 3 saved: " + ", ".join(f"{k} within {max(v, 1e-12):.1e}" for k, v in g.items()) + (": PASSES" if ok else ": FAILS, nothing is read"),
             "Everything below is the bias left as a percentage of the bias with nothing adjusted (" + ", ".join(f"{kind} {v:.3f}" for kind, v in price.items()) + f"), mean of {d['measures']}, gentler adjustment"]
    lines += [f"  {kind:8s} a code that knows nothing leaves " + ", ".join(f"{f(v[GENTLE])} ({h})" for h, v in d["control"][kind].items()) + f"; the true measures leave {f(d['true'][kind][GENTLE])}: "
              + ("read" if kind in use else "NOT READ") for kind in KINDS]
    if ok and use:
        show = lambda v: f"{f(v['rival'][0])}, {f(v['other'][0])}, {s(v['delta'])}, {100 * min(v['pairs']):+.1f} to {100 * max(v['pairs']):+.1f}"
        pairs, tell = {n: (versions, other) for n, versions, other in Q.PAIRS}, lambda v: word(v["delta"], v["pairs"])
        lines.append("\nRULE 1. Are the trained codes still ahead, by 2 points or more? The rival, the trained code, the rival minus the trained code, range over pairs of copies; in how many measures")
        for n, how in CLAIMS:
            lines.append(f"{how}: {' or '.join(Q.NAMES[x] for x in pairs[n][0])} against {Q.NAMES[pairs[n][1]]}")
            words = {}
            for kind in (OLD, *KINDS):
                v = d["pairs"][f"{kind}; {n}; {how}; {GENTLE}"]
                words[kind] = tell(v)
                said = "(parts 2 and 3)" if kind == OLD else words[kind].upper() if kind in use else "NOT READ"
                lines.append(f"  {kind:8s} {show(v)}; {d['agree'][f'{kind}; {n}; {how}']}: {said}")
            new = [words[kind] for kind in use]
            lines.append("  -> " + ("ahead in all three: said without naming the kind of study" if new == ["still ahead"] * len(KINDS) else
                                    "turns round in one: said for the old study only" if "behind" in new else f"ahead in {new.count('still ahead')} of {len(KINDS)}: said for those kinds only"))
        lines.append("\nRULE 2. Does the gentler adjustment still help? Both scans: as now, gentler, gentler minus as now, each copy")
        for c in "RE":
            for kind in (OLD, *KINDS):
                v = d["ways"][f"{kind}; {c}; both scans"]
                w = {"still ahead": "IT HURTS", "behind": "IT HELPS", "not shown": "NOT SHOWN"}[word(v["delta"], v["seeds"])]
                lines.append(f"  {Q.NAMES[c]:25s} {kind:8s} {f(v['as now'][0])}, {f(v['gentler'][0])}, {s(v['delta'])}, " + ", ".join(f"{100 * x:+.1f}" for x in v["seeds"])
                             + ": " + ("(part 1)" if kind == OLD else w if kind in use else "NOT READ"))
        lines.append("\nShown beside it, no verdict. The other pairs with both scans, and every pair by scan, as in rule 1")
        for n in pairs:
            for how in SETTINGS:
                if (n, how) not in CLAIMS:
                    lines += [f"  {how:11s} {Q.NAMES[v['code']]} against {Q.NAMES[pairs[n][1]]}, {kind}: {show(v)}: {tell(v)}" for kind in (OLD, *KINDS) for v in [d["pairs"][f"{kind}; {n}; {how}; {GENTLE}"]]]
        lines.append("\nEach code, one scan / both: R2 of what the treatment follows; how much one study's estimate varies, as now and gentler; its typical error, as now and gentler (both in units of the true effect)")
        for kind in (OLD, *KINDS):
            for c in CODES[:-1]:
                v = [d["codes"][f"{kind}; {c}; {how}"] for how in ("one scan", "both scans")]
                lines.append(f"  {kind:8s} {Q.NAMES[c]:26s} " + "; ".join(" / ".join(f"{pick(x):.3f}" for x in v) for pick in (
                    lambda x: x["read"], lambda x: x["as now"]["spread"], lambda x: x[GENTLE]["spread"], lambda x: x["as now"]["typical"], lambda x: x[GENTLE]["typical"])))
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return bool(ok and use)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("part")
    r.add_argument("out")
    r.add_argument("--how", choices=B.HOW, required=True)
    r.add_argument("--code", choices=(*CODES, TRUE), required=True)
    r.add_argument("--chunk", required=True)
    for flag in ("--measures", *B.FLAGS):
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts1", "--parts2", "--parts3"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    sub.add_parser("list")
    a = p.parse_args()
    {"part": part_cmd, "join": join, "rule": lambda a: rule(a.result, a.out), "list": lambda a: print("\n".join(" ".join(x) for x in PARTS))}[a.cmd](a)


if __name__ == "__main__":
    main()
