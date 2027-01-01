"""Stage 474: gates, tables and the rules' words (RULES.md).   python answer474.py [folder of the program's output]"""
import json
import sys
from pathlib import Path

import numpy as np

import align474 as M

SAVED = {  # stage 471: T1 to FLAIR on 710; 64 directions inside the 272; reading, both scans
    "one": (.6756, .547, .266), "plain": (.5158, .302, .247), "untrained": (.1263, .132, None), "big": (.5403, .443, .321), "small": (.4629, .339, .320), "auto": (.4572, .316, .298)}
CLUSTER = {("cross", None): .311, ("detail", 42): .323, ("otherdetail", 42): .293, ("shareddetail", 42): .319}
LABEL = {"one": "usual contrastive", "big": "small + big, own scan answers", "cross": "small + big, other scan answers", "detail": "usual + own fine detail", "otherdetail": "usual + other scan's detail (1 copy)",
         "shareddetail": "usual + shared detail (1 copy)", "small": "small only", "auto": "autoencoder + small", "plain": "ordinary autoencoder", "tunedcon": "tuned contrastive", "tunedauto": "tuned autoencoder", "untrained": "untrained"}
f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


class Numbers:
    def __init__(self, O, p):
        import read420 as A

        import bias304 as F

        self.O, self.w = O, F.weights(int(p.held.sum()), p.seed)
        self.groups, self.gw = A.P.groups_of()
        self.gw, self.main, self.over = self.gw[:253], self.groups.index(A.MAIN), A.over
        self.z = {n: dict(np.load(O / f"parts/{n[0]}_{n[1]}.npz")) for n in M.NETS}
        self.b = {n: dict(np.load(O / f"before/{n[0]}_{n[1]}.npz")) for n in M.NETS}

    def r2(self, x):
        return 1 - (self.w @ x[0]) / (self.w @ x[1])

    def agree(self, kind, name, which=0):
        """(copies, 1 + 1000): all numbers (0) or the 64 strongest directions (1), both ways averaged"""
        return np.stack([np.mean([self.r2(self.z[kind, s][f"{name}|agree"][which, v]) for v in range(2)], 0) for s in M.KINDS[kind]])

    def read(self, kind, name, how="side", group=None):
        i = self.main if group is None else self.groups.index(group)
        return np.stack([1 - self.z[kind, s][f"{name}|{how}"] @ self.gw[:, i] for s in M.KINDS[kind]])

    def path(self, kind, path):
        names = ["untouched|0", *(f"{path}|{x}" for x in M.PATHS[path])]
        return names, np.stack([self.agree(kind, n) for n in names]), np.stack([self.read(kind, n) for n in names])


def at(target, agree, read):
    """The reading where a path first gets to the target agreement; agree and read (points, copies, resamples), target (resamples)."""
    out = np.full(agree.shape[1:], np.nan)
    there = agree >= target
    first = np.where(there.any(0), there.argmax(0), -1)
    for s in range(out.shape[0]):
        for b in range(out.shape[1]):
            j = first[s, b]
            if j == 0:
                out[s, b] = read[0, s, b]
            elif j > 0:
                a0, a1 = agree[j - 1, s, b], agree[j, s, b]
                q = (target[b] - a0) / (a1 - a0)
                out[s, b] = (1 - q) * read[j - 1, s, b] + q * read[j, s, b]
    return out


def answer(O=M.O, results=None):
    import look471 as L

    n, lines, out, bad = Numbers(O, L.people()), [], {}, []
    say = lines.append
    mean = lambda x: float(np.mean(x))
    old = {k: {"A": np.stack([n.r2(n.b[k, s]["A|T1 to FLAIR"]) for s in M.KINDS[k]]), "A back": np.stack([n.r2(n.b[k, s]["A|FLAIR to T1"]) for s in M.KINDS[k]]), "B": np.stack([np.mean([n.r2(n.b[k, s][f"B|{v}"]) for v in range(2)], 0) for s in M.KINDS[k]])} for k in M.KINDS}
    for k, (a, b, r) in SAVED.items():
        for name, value, want in (("agreement on 710", old[k]["A"][:, 0].mean(), a), ("64 directions", old[k]["B"][:, 0].mean(), b), ("reading", n.read(k, "untouched|0")[:, 0].mean(), r)):
            if want is not None and abs(value - want) > .002:
                bad.append(f"{k} {name} {value:.4f}, saved {want}")
    for (k, s), want in CLUSTER.items():
        r = n.read(k, "untouched|0")[:, 0]
        value = r.mean() if s is None else r[M.KINDS[k].index(s)]
        if abs(value - want) > .005:
            bad.append(f"{k} reading {value:.4f}, cluster {want}")
    say("GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"))
    single = lambda x: x if len(x) > 1 else np.repeat(x, 3, 0)  # one copy: the interval covers people only
    say("\nPART 1. network | agreement, new people | 64 directions | reading both, T1, FLAIR | swap T1 to FLAIR, FLAIR to T1 | as quoted (710): T1 to FLAIR, FLAIR to T1 | 64 directions as quoted | found from T1 with a line, without | number by number")
    for k in sorted(M.KINDS, key=lambda k: -n.read(k, "untouched|0")[:, 0].mean()):
        u = "untouched|0"
        ag, dirs, rd = (n.over(single(x)) for x in (n.agree(k, u), n.agree(k, u, 1), n.read(k, u)))
        swap = [mean(n.read(k, u, h)[:, 0]) for h in ("T1 to FLAIR", "FLAIR to T1")] if k in M.TIED else [float("nan")] * 2
        bk = [n.b[k, s] for s in M.KINDS[k]]
        row = dict(agreement=ag, copies=n.agree(k, u)[:, 0].tolist(), directions=dirs, reading=rd, T1=mean(n.read(k, u, "T1")[:, 0]), FLAIR=mean(n.read(k, u, "FLAIR")[:, 0]), swap=swap, A=n.over(single(old[k]["A"])), A_copies=old[k]["A"][:, 0].tolist(), A_back=n.over(single(old[k]["A back"])),
                   B=n.over(single(old[k]["B"])), found=mean([x["found|T1 to FLAIR"].mean() for x in bk]), found_without=mean([x["found without a line|T1 to FLAIR"].mean() for x in bk]), number_by_number=mean([np.median(x["number by number"]) for x in bk]))
        out[k] = row
        say(f"  {LABEL[k]:38s} {f(ag)} | {f(dirs)} | {f(rd)}, {row['T1']:.3f}, {row['FLAIR']:.3f} | {swap[0]:.3f}, {swap[1]:.3f} | {f(row['A'])}, {row['A_back'][0]:.3f} | {row['B'][0]:.3f} | {row['found']:.3f}, {row['found_without']:.3f} | {row['number_by_number']:.2f}")
    for a, b in (("cross", "big"), ("big", "one"), ("big", "small"), ("one", "plain"), ("detail", "one"), ("tunedcon", "one"), ("tunedcon", "tunedauto"), ("tunedauto", "plain"), ("cross", "one")):
        d = {t: x(a) - x(b) for t, x in (("agreement", lambda k: n.agree(k, "untouched|0")), ("64 directions", lambda k: n.agree(k, "untouched|0", 1)), ("reading", lambda k: n.read(k, "untouched|0")), ("as quoted", lambda k: old[k]["A"]))}
        out[f"{a} - {b}"] = {t: dict(value=n.over(x), pairs=x[:, 0].tolist()) for t, x in d.items()}
        say(f"  {a} minus {b}: " + "; ".join(f"{t} {g(n.over(x))}" for t, x in d.items()) + "; agreement by copies " + " ".join(f"{x:+.3f}" for x in d["agreement"][:, 0]))
    d = out["cross - big"]
    a, r = d["agreement"], d["reading"]["value"]
    better = a["value"][0] >= .03 and a["value"][1] > 0 and min(a["pairs"]) > 0
    cost = "NO COST THAT COUNTS" if r[0] > -.010 and r[1] > -.015 else "COSTS READING" if r[0] <= -.015 and r[2] < 0 else "CAN'T TELL"
    out["rule 415"] = [bool(better), cost]
    say(f"RULE, 415 against 420: BETTER ALIGNED {'YES' if better else 'NO'}; {cost}")

    say("\nPART 2. every point of every path: agreement, 64 directions, reading (T1, FLAIR)")
    target, usual = n.agree("one", "untouched|0").mean(0), n.read("one", "untouched|0")
    say(f"target: the usual network's agreement {n.over(n.agree('one', 'untouched|0'))[0]:.3f}; it reads {usual[:, 0].mean():.3f}")
    for k in M.FULL:
        reached, paths = {}, [q for q in M.PATHS if f"{q}|{M.PATHS[q][0]}|side" in n.z[k, 42]]
        for q in paths:
            names, a, r = n.path(k, q)
            for i, name in enumerate(names):
                if i or q == paths[0]:
                    dirs = n.agree(k, name, 1)[:, 0].mean()
                    alone = f" ({n.read(k, name, 'T1')[:, 0].mean():.3f}, {n.read(k, name, 'FLAIR')[:, 0].mean():.3f})" if q == "trip" else ""
                    out[f"{k}|{name}"] = dict(agreement=n.over(a[i]), directions=float(dirs), reading=n.over(r[i]), minus_untouched=n.over(r[i] - r[0]))
                    say(f"  {k:6s} {name:14s} {f(n.over(a[i]))}  {dirs:.3f}  {f(n.over(r[i]))}{alone}  minus untouched {g(n.over(r[i] - r[0]))}")
            reached[q] = at(target, a, r)
        for q, x in reached.items():
            share = float(np.isfinite(x).mean())
            ok = np.isfinite(x[:, 0]).all() and share > .99
            say(f"  {k} at the target, {q}: " + (f(n.over(np.nan_to_num(x, nan=np.nanmin(x)))) + f" copies {' '.join(f'{y:.3f}' for y in x[:, 0])}" if ok else f"gets there in {share:.0%} of the resamples; point values {np.round(x[:, 0], 3).tolist()}"))
            out[f"{k} at target {q}"] = dict(share=share, value=n.over(np.nan_to_num(x, nan=np.nanmin(x))) if ok else None, copies=x[:, 0].tolist())
        x, u = reached["trip"], n.read(k, "untouched|0")
        if np.isfinite(x).mean() < .99:
            say(f"Q1 {k}: NO, the path never gets there")
            continue
        x = np.nan_to_num(x, nan=np.nanmin(x))
        d1, d2 = n.over(x - usual), n.over(x - u)
        pairs = (x - usual)[:, 0]
        q1 = "YES" if d1[0] >= M.LINE and d1[1] > 0 and pairs.min() > 0 else "NO" if d1[0] < M.LINE and d1[2] < .03 else "CAN'T TELL"
        q2 = "NO COST THAT COUNTS" if d2[0] > -.010 and d2[1] > -.015 else "COSTS READING" if d2[0] <= -.015 and d2[2] < 0 else "CAN'T TELL"
        say(f"Q1 {k}: {q1}: {g(d1)} against the usual network, copies {' '.join(f'{y:+.3f}' for y in pairs)}")
        say(f"Q2 {k}: {q2}: {g(d2)} against the untouched code")
        out[f"Q1 {k}"], out[f"Q2 {k}"] = [q1, d1, pairs.tolist()], [q2, d2]
        for q in reached:
            if q == "trip":
                continue
            y = reached[q]
            if np.isfinite(y).mean() < .99:
                d3, word = None, "YES, it never gets there"
            else:
                d3 = n.over(x - y)
                word = "YES" if d3[0] >= .010 and d3[1] > 0 else "NO DIFFERENCE" if d3[1] > -.010 and d3[2] < .010 else "CAN'T TELL"
            say(f"{'Q3' if q == 'loud' else '  described'} {k}, trips against {q} at the same agreement: {word if q == 'loud' else ''} {g(d3) if d3 else word}")
            out[f"Q3 {k} {q}"] = [word, d3]
    say("\nONE TRIP for every network: agreement, 64 directions, reading (T1, FLAIR); minus untouched; swap after (T1 to FLAIR, FLAIR to T1)")
    for k in M.KINDS:
        t, u = "trip|1", "untouched|0"
        x, r = n.agree(k, t), n.read(k, t)
        out[f"one trip {k}"] = dict(agreement=n.over(single(x)), directions=float(n.agree(k, t, 1)[:, 0].mean()), reading=n.over(single(r)), cost=n.over(single(r - n.read(k, u))), swap=[mean(n.read(k, t, h)[:, 0]) for h in ("T1 to FLAIR", "FLAIR to T1")])
        o = out[f"one trip {k}"]
        say(f"  {LABEL[k]:38s} {f(o['agreement'])}  {o['directions']:.3f}  {f(o['reading'])} ({mean(n.read(k, t, 'T1')[:, 0]):.3f}, {mean(n.read(k, t, 'FLAIR')[:, 0]):.3f})  {g(o['cost'])}  {o['swap'][0]:.3f}, {o['swap'][1]:.3f}  penalties {np.round(np.median([n.z[k, s]['step|lam'] for s in M.KINDS[k]], (0, 1)), 3).tolist()}")
    say("  naive (penalties chosen on training people), big: " + f"agreement {f(n.over(n.agree('big', 'naive|1')))}, reading {f(n.over(n.read('big', 'naive|1')))}, penalties {np.round(np.median([n.z['big', s]['naive|lam'] for s in M.SEEDS], (0, 1)), 4).tolist()}")
    say("\nSORTING INSTEAD OF DROPPING (big, cut after the best agreeing directions): the kept part, the rest, both beside each other")
    for x in M.SORTED:
        keep, rest, both = n.read("big", f"agree|{x}"), n.read("big", f"rest {x}"), n.read("big", f"both parts {x}")
        out[f"sorted {x}"] = dict(kept=n.over(keep), rest=n.over(rest), both=n.over(both), both_minus_untouched=n.over(both - n.read("big", "untouched|0")))
        say(f"  {x}: {f(n.over(keep))}; {f(n.over(rest))}; {f(n.over(both))}, minus untouched {g(out[f'sorted {x}']['both_minus_untouched'])}")
    say("\nBY KIND OF MEASURE, both scans: usual | big untouched | big, one trip | cross untouched")
    for name in n.groups[2:13]:
        say(f"  {name:36s} " + " | ".join(f"{n.read(k, t, group=name)[:, 0].mean():.3f}" for k, t in (("one", "untouched|0"), ("big", "untouched|0"), ("big", "trip|1"), ("cross", "untouched|0"))))
    say("\nPAIRS OF DIRECTIONS (correlation, sorted by the step; mean of ten each): training people / new people")
    for k in ("one", "big", "cross", "small", "plain"):
        t, v = (np.mean([n.z[k, s][f"pairs|{x}"] for s in M.KINDS[k]], 0) for x in ("training", "new"))
        out[f"pairs {k}"] = dict(training=t.tolist(), new=v.tolist())
        say(f"  {k:6s} " + "  ".join(f"{i + 1}-{i + 10}: {t[i:i + 10].mean():.2f}/{v[i:i + 10].mean():.2f}" for i in (0, 10, 20, 40, 60, 90, 120, 160, 200, 300)))
    results = results or M.HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "result.json").write_text(json.dumps(out, indent=1, default=float))
    (results / "answer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import answer474

    answer474.answer(*(Path(x) for x in sys.argv[1:]))
