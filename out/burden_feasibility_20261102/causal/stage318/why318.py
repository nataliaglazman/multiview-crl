"""Stage 318, part 2 (rules in NOTES.md, written before this code): the regional code reads more, but its bias falls by less than the cost rule
says. Is it because the adjustment is learned from noisy data? The same people, codes, folds, reader and drawn studies; the reader learns from
the treatment's probability and the noise-free outcome. Nothing is trained. Group results only.

  python why318.py part OUT.npz --set best|two --how both|T1|FLAIR --code E|R --measures F <stage 304's input flags>      # cluster
  python why318.py join OUT.json --parts DIR --parts318 DIR --parts304 DIR                                              # cluster
  python why318.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import bias304 as F
import bias318 as M
import both304 as B
import core281 as C
import score281 as S
from check318 import ends, middle, read

SAME = 1e-9  # the bias with nothing adjusted involves no reading; re-read values may differ by stage 304's B.TOL (rounding ties)
SETTINGS = {"mean of the 84 measures, both scans": ("best", "both", None), "lesion load, one scan": ("two", "one", B.LESION)}
BESIDE = {"lesion load, both scans": ("two", "both", B.LESION), "lesion load, T1": ("two", "T1", B.LESION), "lesion load, FLAIR": ("two", "FLAIR", B.LESION),
          "right ventricle, both scans": ("two", "both", F.VENT), "right ventricle, one scan": ("two", "one", F.VENT)}
PARTS = [("best", "both", c) for c in "ER"] + [("two", h, c) for h in B.HOW for c in "ER"]


def clean(blocks, m, names, held, seed, k=None):
    """bias304.estimate with one change: the reader learns from the treatment's probability and the outcome without its noise. The bias is
    measured on the same drawn studies. {label: (bias, unread share), each (1 + resamples, measures)}, the price, and what was read of m."""
    import code_to_code as T

    k = k or F.K
    m = (m - m.mean(0)) / m.std(0)
    n, q = m.shape
    p_treated = 0.1 + 0.8 / (1 + np.exp(-m))  # bias304.studies'
    drawn = [F.studies(m[:, j], names[j], k) for j in range(q)]
    a, y = (np.hstack([d[i] for d in drawn]) for i in (0, 1))
    w, folds = F.weights(int(held.sum()), seed), T.fold_list(n)
    mean = lambda x: x.reshape(len(w), q, k).mean(2)
    out, seen = {}, {}
    for lab, x in blocks.items():
        p = C.cross_predict(x, np.hstack([m, p_treated, m + p_treated]), folds, F.reader)[1]["kernel"]
        left_a, left_y = (a - np.repeat(p[:, q : 2 * q], k, 1))[held], (y - np.repeat(p[:, 2 * q :], k, 1))[held]
        out[lab], seen[lab] = (mean(F.left(w, left_a, left_y)), F.unread(w, m[held], p[held, :q])), p[:, :q]
    return out, mean(F.price(w, a[held], y[held])), seen, m


def one_number(seen, m, names, held, seed, k=None):
    """The test as first described: adjust for one number a person, the measure predicted from the code. {label: bias (1 + resamples, measures)}."""
    every = [F.estimate({lab: p[:, [j]] for lab, p in seen.items()}, m[:, [j]], [names[j]], held, seed, k=k or F.K)["bias"] for j in range(m.shape[1])]
    return {lab: np.hstack([e[lab] for e in every]) for lab in seen}


def thirds(p, m, held):
    """(3, measures): the reading's mean squared error among the held-out people in each third of the measure, low to high."""
    order = np.argsort(np.argsort(m[held], axis=0), axis=0) * 3 // int(held.sum())
    miss = (m[held] - p[held]) ** 2
    return np.array([[miss[order[:, j] == t, j].mean() for j in range(m.shape[1])] for t in range(3)])


def load(a):
    """(representations, ids, labels) of the regional code, or of the whole-brain code's three files."""
    import adni_anchors as A

    if a.code == "E":
        return M.load(a)
    codes = {x: str(p) for x, p in S.code_paths(a.adni)[0].items() if x in B.CODES["R"]}
    return *A.representations(codes, {}, [], None), list(codes)


def part_cmd(a):
    t0 = time.time()
    reps, ids, labels = load(a)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held = rows >= len(ids[0])
    want = [B.LESION, F.VENT] if a.set == "two" else F.measures_of(a.measures)
    y = y[:, [names.index(x) for x in want]]
    blocks = {lab: B.block(reps[lab], a.how)[rows] for lab in labels}
    got, price, seen, m = clean(blocks, y, want, held, seed)
    more = {}
    if a.set == "two":
        number = one_number(seen, m, want, held, seed)
        more = {"number": np.array([number[x] for x in labels]), "thirds": np.array([thirds(seen[x], m, held) for x in labels])}
    np.savez(a.out, names=want, labels=labels, held=int(held.sum()), price=price, clean=np.array([got[x][0] for x in labels]),
             unread=np.array([got[x][1] for x in labels]), **more)
    print(f"PART {a.set} {a.how} {a.code}: {len(want)} measures, {int(held.sum())} held out, {time.time() - t0:.0f} s", flush=True)


def gather(a):
    """{(set, how, code): {measure: found, clean, rule (seeds, 1 + resamples), ...}} and the largest gaps to what stages 304 and 318 saved."""
    got, gap = {}, {"reads": 0.0, "nothing adjusted": 0.0}
    for s, h, c in PARTS:
        if (s, h) == ("two", "both"):  # stages 304 and 318 read these two measures with both scans among the 84
            old = read(a.parts318 if c == "E" else a.parts304, f"best_both_{c}")
        else:
            old = read(a.parts318 if c == "E" else a.parts304, f"{s}_{h}_{c}")
        with np.load(Path(a.parts) / f"{s}_{h}_{c}.npz") as d:
            new = {k: d[k] for k in d.files}
        rows = {}
        for j, x in enumerate(new["names"].astype(str)):
            found, unread, price = old[x]
            gap["reads"] = max(gap["reads"], float(np.abs(new["unread"][:, :, j] - unread).max()))
            gap["nothing adjusted"] = max(gap["nothing adjusted"], float(np.abs(new["price"][:, j] - price).max()))
            rows[x] = {"found": found, "clean": new["clean"][:, :, j], "rule": price * unread, "price": np.broadcast_to(price, unread.shape)}
            if "number" in new:
                rows[x].update(number=new["number"][:, :, j], thirds=new["thirds"][:, :, j])
        got[s, h, c] = rows
    return got, gap


def setting(got, s, how, x, c):
    """One code's found, clean and rule (seeds, 1 + resamples): one measure or the mean of all; "one" is the average of the two single scans."""
    if how == "one":
        t, f = (setting(got, s, v, x, c) for v in C.VIEWS)
        return {k: (t[k] + f[k]) / 2 for k in t if k in f}
    rows = got[s, how, c]
    if x:
        return rows[x]
    return {k: np.mean([r[k] for r in rows.values()], axis=0) for k in ("found", "clean", "rule", "price")}


def split(e, r):
    """The regional code minus the whole-brain code, and the shortfall split in two."""
    d = {k: middle(e[k]) - middle(r[k]) for k in ("found", "clean", "rule") + (("number",) if "number" in e and "number" in r else ())}
    noise, rest = d["found"] - d["clean"], d["clean"] - d["rule"]
    out = {**d, "shortfall": d["found"] - d["rule"], "noise": noise, "rest": rest, "noise minus rest": noise - rest}
    each = {c: {k: ends(middle(v[k])) for k in ("price", "found", "clean", "rule", "number") if k in v} for c, v in (("E", e), ("R", r))}
    return {"delta": {k: ends(v) for k, v in out.items()}, "each": each}


def word(lo, hi):
    return "mostly noisy learning" if lo > 0 else "mostly the rest" if hi < 0 else "both, or unclear"


def join(a):
    got, gap = gather(a)
    out = {"gate": gap, "settings": {n: split(*(setting(got, *w, c) for c in "ER")) for n, w in {**SETTINGS, **BESIDE}.items()},
           "thirds": {f"{h} {c}": np.median(got["two", h, c][B.LESION]["thirds"], 0).tolist() for h in B.HOW for c in "ER"}}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", gap, flush=True)


def passed(g):
    return g["reads"] <= B.TOL and g["nothing adjusted"] <= SAME


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    ok, s, f = passed(d["gate"]), lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    lines = [f"Gate, against the saved results: reads within {d['gate']['reads']:.1e}, bias with nothing adjusted within {d['gate']['nothing adjusted']:.1e}: " + ("PASSES" if ok else "FAILS, nothing is read")]
    if ok:
        for n, v in d["settings"].items():
            x = v["delta"]
            lines.append(f"\n{n}: regional minus whole-brain" + ("" if n in SETTINGS else " (described)"))
            lines.append(f"  the rule says {s(x['rule'])}; learned without noise {s(x['clean'])}; found {s(x['found'])}")
            lines.append(f"  shortfall {s(x['shortfall'])} = noise {s(x['noise'])} + rest {s(x['rest'])}; noise minus rest {s(x['noise minus rest'])}"
                         + (f": {word(*x['noise minus rest'][1:]).upper()}" if n in SETTINGS else ""))
            for c, name in (("E", "regional"), ("R", "whole-brain")):
                e = v["each"][c]
                lines.append(f"    {name:12s} found {f(e['found'])}; without noise {f(e['clean'])}; the rule {f(e['rule'])}"
                             + (f"; adjusting for one number {f(e['number'])}" if "number" in e else "") + f"; nothing adjusted {e['price'][0]:.3f}")
            if "number" in x:
                lines.append(f"    adjusting for one number, regional minus whole-brain {s(x['number'])}")
        lines.append("\nLesion load, mean squared reading error in the lightest, middle and heaviest third (the measure's variance is 1)")
        for h in B.HOW:
            e, r = (d["thirds"][f"{h} {c}"] for c in "ER")
            lines.append(f"  {h:5s} regional " + ", ".join(f"{q:.3f}" for q in e) + "; whole-brain " + ", ".join(f"{q:.3f}" for q in r)
                         + "; saved " + ", ".join(f"{q - p:+.3f}" for p, q in zip(e, r)))
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("part")
    r.add_argument("out")
    r.add_argument("--set", choices=("best", "two"), required=True)
    r.add_argument("--how", choices=B.HOW, required=True)
    r.add_argument("--code", choices=("E", "R"), required=True)
    for flag in ("--measures", *B.FLAGS):
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts318", "--parts304"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"part": part_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
