"""Parts U2 and U3: the rules read from U2_runs/*.npy and U2_graph*.json.   python result_U2.py U2   (or U3)"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
SCANS, SEEDS, DRAWS = ("T1", "FLAIR"), (6, 7, 8), 10000
PICK = np.random.default_rng(302).integers(200, size=(DRAWS, 200))
A = {f.stem.replace("_", " ").rsplit(" ", 1)[0] + "|" + f.stem.rsplit("_", 1)[1]: np.load(f) for f in sorted((S / "U2_runs").glob("*.npy"))}
R2, WIDE = {}, {}
for f in sorted(S.glob("U2_pack*.npz")):
    with np.load(f) as d:
        R2 |= json.loads(str(d["r2"]))
        WIDE |= json.loads(str(d["wide"]))
WAYS = {"usual": 0, "gentler": 2}
f3 = lambda d: (float(d.mean()), *(float(x) for x in np.percentile(d[PICK].mean(1), (2.5, 97.5))))
show = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
total = lambda n, t, w: A[f"{n}|{t}"][:, WAYS[w]]
miss = lambda n, t, w: A[f"{n}|{t}"][:, WAYS[w]] - A[f"{n}|{t}"][:, WAYS[w] + 1]
word = lambda ok: f"{'HOLDS' if all(ok) else 'FAILS'} ({sum(ok)} of {len(ok)})"


def table():
    out = ["code | scan | R2 of the spot | directions for 95% | usual: total bias, without the spot, missing-spot bias [95%], SD of one study's estimate | gentler: the same | usual, cut to 64, 128, 256 directions"]
    for k, x in A.items():
        part = lambda i: f"{x[:, i].mean():+.3f}, {x[:, i + 1].mean():+.3f}, {show(f3(x[:, i] - x[:, i + 1]))}, {x[:, i].std(ddof=1):.3f}"
        out.append(f"{k.replace('|', ' | ')} | {R2.get(k, np.nan):.2f} | {WIDE.get(k, '-')} | {part(0)} | {part(2)} | " + ", ".join("-" if np.isnan(c) else f"{c:+.3f}" for c in x[:, 4:].mean(0)))
    return out


def pairs(f):
    """f(seed, scan) -> True or False; a seed passes when both scans do."""
    return [all([f(s, t) for t in SCANS]) for s in SEEDS]


def u2():
    say = []

    def u5(s, t):
        m, b = f3(miss(f"random {s}", t, "usual") - miss(f"alike {s}", t, "usual")), f3(total(f"random {s}", t, "usual") - total(f"alike {s}", t, "usual"))
        part = m[0] / miss(f"random {s}", t, "usual").mean()
        say.append(f"  u5 {s} {t}: missing-spot bias less by {show(m)} ({part:.0%}); total less by {show(b)}")
        return part >= .30 and m[1] > 0 and b[1] > 0

    def u6(s, t):
        ok = []
        for w in WAYS:
            for kind in ("drawn", "up"):
                d = f3(total(f"loudest 512 {kind}", t, w) - total(f"alike {s}", t, w))
                say.append(f"  u6 {s} {t} {w}, against the loudest patterns ({'as drawn' if kind == 'drawn' else 'turned up'}): less by {show(d)}")
                ok.append(d[0] >= .03 and d[1] > 0)
        return all(ok)

    plain = lambda s, t, w: np.mean([total(f"none {q}", t, w) for q in ((6, 7) if s == 8 else (s,))], 0)

    def u7(s, t):
        d = f3(total(f"detail {s}", t, "usual") - plain(s, t, "usual"))
        say.append(f"  u7 {s} {t}: the task's total higher by {show(d)}")
        return d[1] > 0

    lines = [f"(u5) {word(pairs(u5))}", f"(u6) {word(pairs(u6))}", f"(u7) {word(pairs(u7))}"]
    more = [f3(np.mean([total(f"detail {s}", t, "gentler") - plain(s, t, "gentler") for t in SCANS], 0)) for s in SEEDS]
    say += [f"  u8 {s}: gentler, the task's total more by {show(d)}" for s, d in zip(SEEDS, more)]
    return lines + [f"(u8) {word([d[0] <= .005 for d in more])}"] + say


def u3():
    rows, lines = [r for f in sorted(S.glob("U2_graph*.json")) for r in json.loads(f.read_text())], []
    mean = {n: {k: float(np.mean([r[k] for r in rows if r["net"] == n])) for k in ("wrong at the spot", "wrong elsewhere", "true links", "f1")} for n in dict.fromkeys(r["net"] for r in rows)}
    groups = {512: ("alike {}", [n for n in mean if re.match(r"(auto|strong) .*\d$", n) and "128" not in n]), 128: ("contrastive128 {}", [n for n in mean if re.match(r"(auto|strong)128 ", n)])}
    for wide, (own, autos) in groups.items():
        if not autos:
            lines.append(f"{wide} numbers: no autoencoder yet")
            continue
        say, less = [], []

        def u9(s, t):
            ok = []
            for w in WAYS:
                best = min(autos, key=lambda n: total(n, t, w).mean())
                d = f3(total(best, t, w) - total(own.format(s), t, w))
                other = min(autos, key=lambda n: miss(n, t, w).mean())
                m = f3(miss(other, t, w) - miss(own.format(s), t, w))
                less.append((s, m[0] >= .30 * miss(other, t, w).mean() and m[1] > 0))
                say.append(f"  u9 {s} {t} {w}: {total(own.format(s), t, w).mean():+.3f} against {total(best, t, w).mean():+.3f} ({best}), less by {show(d)}; missing-spot bias {miss(own.format(s), t, w).mean():+.3f} against {miss(other, t, w).mean():+.3f} ({other}), less by {show(m)}")
                ok.append(d[0] >= .03 and d[1] > 0)
            return all(ok)

        nine = pairs(u9)
        lines.append(f"(u9) {wide} numbers, {len(autos)} autoencoders: {word(nine)}")
        if not all(nine):
            by = [all(q for r, q in less if r == s) for s in SEEDS]
            lines.append(f"      missing-spot bias at least 30% lower: {word(by)}")
        best = min(autos, key=lambda n: (mean[n]["wrong at the spot"], -mean[n]["true links"]))
        b = mean[best]
        ten = [mean[own.format(s)]["wrong at the spot"] <= b["wrong at the spot"] / 3 and mean[own.format(s)]["true links"] >= b["true links"] - .5 for s in SEEDS]
        lines.append(f"(u10) {wide} numbers, against {best}: " + ("CAN'T TELL (it has fewer than .3 wrong links at the spot)" if b["wrong at the spot"] < .3 else word(ten)))
        lines += say
    lines += ["", "graphs | wrong links at the spot | elsewhere | true links | F1 | most frequent wrong links"]
    lines += [f"{n} | {m['wrong at the spot']:.2f} | {m['wrong elsewhere']:.2f} | {m['true links']:.2f} | {m['f1']:.2f} | " + ", ".join(f"{k} {c}" for k, c in Counter(x for r in rows if r["net"] == n for x in r["links"]).most_common(4)) for n, m in mean.items()]
    return lines


if __name__ == "__main__":
    got = {"U2": u2, "U3": u3}[sys.argv[1]]() + ["", *table()]
    (S / f"{sys.argv[1]}_result.txt").write_text("\n".join(got) + "\n")
    print("\n".join(got))
