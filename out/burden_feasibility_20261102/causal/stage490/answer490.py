"""Stage 490: gates, words and tables (RULES.md) from split/ and parts/, group numbers only.
  python answer490.py words   answer.json without showing it
  python answer490.py show    the gates; the answer only if all of them pass"""
import json
import sys

import numpy as np

import labels490 as B

O, KNOWN = B.O, json.loads((B.HERE / "known.json").read_text())
NAME = {"one": "usual contrastive", "detail": "LD", "agnostic": "agnostic fine detail", "aligned": "alignment built in"}
COPIES = {k: [s for q, s in B.NETS if q == k] for k in NAME}
CUTS = ("left .5", "agree .5", "left .3", "agree .3", "whole")


class Numbers:
    def __init__(self):
        B.setup()
        import read420 as A

        self.over, self.z = A.over, {}
        self.s = {n: dict(np.load(O / f"strength/{n[0]}_{n[1]}.npz")) for n in B.NETS + [q for q in B.WITNESSES if q[0] == "plain"]}
        for k, s in B.NETS:
            for q, hows in B.PARTS.items():
                for h in hows:
                    with np.load(O / f"parts/{k}_{s}_{q.replace(' ', '_')}_{h}.npz") as d:
                        self.z[k, s, q, h] = {x: d[x] for x in d.files}

    def get(self, kind, part, how, what):
        return np.stack([self.z[kind, s, part, how][what] for s in COPIES[kind]])


def full(x, over):
    """(copies, 1 + draws) -> [value, low, high, every copy]"""
    return [float(v) for v in over(x)] + [x[:, 0].tolist()]


def graph_ends(x):
    """Stage 344's interval of a graph score (answer489.ends); one copy: people only."""
    from scipy.stats import t

    people, runs = (2 * x[:, 1:].mean(0).std()) ** 2, x[:, 0].var(ddof=1) / len(x) if len(x) > 1 else 0.0
    df = (people + runs) ** 2 / (runs**2 / (len(x) - 1)) if runs > 0 else np.inf
    d, half = float(x[:, 0].mean()), float(t.ppf(0.975, df) * np.sqrt(people + runs))
    return [d, d - half, d + half, x[:, 0].tolist()]


def guesses(e):
    """Strengths (T1's or FLAIR's part, T1's or FLAIR's witnesses, draws) -> low and high guess, (draws)."""
    e = np.maximum(e, 0)
    low = np.sqrt(e[0, 1] * e[1, 0] / e[0, 0] / e[1, 1])
    return low, np.sqrt(low)


def word_1(v):
    if v[0] >= .01 and v[1] > 0 and min(v[3]) > 0:
        return "HOLDS SHARED BRAIN DETAIL"
    return "DOES NOT" if v[2] < .01 else "CAN'T TELL"


def word_2(low, high):
    return "MOSTLY SHARED" if low[1] > .5 else "MOSTLY SPECIFIC" if high[2] < .5 else "MIXED"


def one_line(first, second, low):
    if first == "HOLDS SHARED BRAIN DETAIL" and low[1] > .10:
        return "THE LABEL IS WRONG FOR A PART THAT COUNTS"
    return "THE LABEL HOLDS" if first == "DOES NOT" and second == "MOSTLY SPECIFIC" else "OPEN"


def shares(n, nets, part, of):
    got = [guesses(n.s[q][f"{of}|{part}"]) for q in nets]
    return {"low guess": graph_ends(np.stack([g[0] for g in got])), "high guess": graph_ends(np.stack([g[1] for g in got]))}


def answer(n):
    out = {"an ordinary autoencoder's whole code": shares(n, [q for q in B.WITNESSES if q[0] == "plain"], "whole", "witnesses")}
    for k in NAME:
        nets, r = [(k, s) for s in COPIES[k]], {"copies": len(COPIES[k])}
        for q in CUTS:
            r[q] = shares(n, nets, q, "witnesses") | {"as its own two codes see it": shares(n, nets, q, "itself")}
            for h in B.PARTS[q]:
                for x in ("own", "own, no scanner", "read"):
                    r[q][f"{x} {h}"] = full(n.get(k, q, h, x), n.over)
                if h in B.GRAPHS.get(q, ()):
                    r[q][f"F1 {h}"] = graph_ends(n.get(k, q, h, "score"))
        for c in ("5", "3"):
            v, z = r[f"left .{c}"], [np.load(O / f"split/{k}_{s}.npz") for s in COPIES[k]]
            v["uncorrected"] = shares(n, nets, f"left .{c}", "uncorrected")
            for x in ("own", "own, no scanner", "read"):
                for h in B.PARTS[f"agree .{c}"]:
                    a, b = n.get(k, "whole", h, x), n.get(k, f"agree .{c}", h, x)
                    v[f"loss, {x} {h}"], v[f"loss as a share, {x} {h}"] = full(a - b, n.over), full(1 - b / a, n.over)
            a, b = (n.get(k, f"{x} .{c}", "FLAIR", "variance").mean(1) for x in ("agree", "left"))
            v["share of the variance"] = float((b / (a + b)).mean())
            v["agreeing pairs"] = [float(np.mean([d[f"k .{c}|{f}"] for f in range(5)])) for d in z]
            v["plain correlation, agreeing and left-over"] = np.mean([d[f"plain .{c}|{f}"] for d in z for f in range(5)], (0, 2)).tolist()
        v = r["left .5"]
        v["loss, F1 FLAIR"] = graph_ends(n.get(k, "whole", "FLAIR", "score") - n.get(k, "agree .5", "FLAIR", "score"))
        r["words"] = {"1": word_1(v["loss, own FLAIR"]), "2": word_2(v["low guess"], v["high guess"])}
        r["words"]["in one line"] = one_line(r["words"]["1"], r["words"]["2"], v["low guess"])
        out[k] = r
    return out


def gates(n):
    p, bad, far = B.people(), [], {}
    import bias304 as F

    w = F.weights(int(p.held.sum()), p.seed)
    for k, saved in KNOWN.items():
        got = []
        for s in COPIES[k]:
            with np.load(O / f"split/{k}_{s}.npz") as d:
                a = np.concatenate([d[f"agreement|{f}"][0] for f in range(5)], -1)  # (scan type, miss and spread, people)
            got.append(np.mean([1 - a[v, 0].sum() / a[v, 1].sum() for v in range(2)]))
        far[f"agreement {k}"] = float(np.abs(np.subtract(got, saved["agreement"])).max())
        for h in B.HOWS:
            far[f"253 measures {k} {h}"] = float(np.abs(n.get(k, "whole", h, "read")[:, 0] - saved[h]).max())
        far[f"own parts {k}"] = float(abs(n.get(k, "whole", "both", "own")[0, 0] - saved["own, seed 42"]))
        far[f"F1 {k}"] = float(np.abs(n.get(k, "whole", "both", "score")[:, 0] - saved["F1"]).max())
        mixed = float(n.get(k, "left .5", "FLAIR", "own, people shuffled")[:, 0].max())
        far[f"people shuffled {k}"] = mixed
        bad += [x for x, most in [(f"agreement {k}", .003), *((f"253 measures {k} {h}", .003) for h in B.HOWS), (f"own parts {k}", .003), (f"F1 {k}", .01), (f"people shuffled {k}", .01)] if not far[x] <= most]
    return bad, far


f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def tables(a):
    L, auto = [], a["an ordinary autoencoder's whole code"]
    kinds, two = {k: a[k] for k in NAME}, lambda x: f"{x['low guess'][0]:.3f} to {x['high guess'][0]:.3f}"
    for k, r in kinds.items():
        q, w = r["left .5"], r["words"]
        L += ["", f"{NAME[k].upper()} ({r['copies']} cop{'y' if r['copies'] == 1 else 'ies'}): {w['in one line']}",
              f"  the left-over holds {q['share of the variance']:.0%} of the code's variance; agreeing pairs {', '.join(f'{x:.0f}' for x in q['agreeing pairs'])}",
              f" 1. {w['1']}: without it FLAIR's code loses {f(q['loss, own FLAIR'])} (copies {', '.join(f'{x:.3f}' for x in q['loss, own FLAIR'][3])}), {f(q['loss as a share, own FLAIR'])} of what it reads of the own parts",
              f"    no scanner {f(q['loss, own, no scanner FLAIR'])}; T1 {f(q['loss, own T1'])}; both scans {f(q['loss, own both'])}, a share of {f(q['loss as a share, own both'])}; the left-over alone, FLAIR {f(q['own FLAIR'])}",
              f" 2. {w['2']}: shared between {f(q['low guess'])} and {f(q['high guess'])}; uncorrected {two(q['uncorrected'])}; its own two codes say {two(q['as its own two codes see it'])}",
              f" 3. F1 from FLAIR: whole code {f(r['whole']['F1 FLAIR'])}, agreeing part {f(r['agree .5']['F1 FLAIR'])}, left-over alone {f(q['F1 FLAIR'])}; whole minus agreeing {f(q['loss, F1 FLAIR'])}"]
    L += ["", f"an ordinary autoencoder's whole code: shared between {f(auto['low guess'])} and {f(auto['high guess'])}"]
    for q in CUTS:
        L += ["", f"{q} | shared, low to high guess | own codes' view | own parts, {', '.join(B.PARTS[q])} | no scanner | 253 measures"]
        for k, r in kinds.items():
            v = r[q]
            L.append(f"  {NAME[k]}: {two(v)} | {two(v['as its own two codes see it'])} | " + " | ".join(", ".join(f"{v[f'{x} {h}'][0]:.3f}" for h in B.PARTS[q]) for x in ("own", "own, no scanner", "read")))
    L += ["", "cut at .3: pairs; left-over's share of the variance; FLAIR's loss of own parts, as a share; plain correlation of agreeing and left-over pairs at .3 and at .5"]
    for k, r in kinds.items():
        v, u = r["left .3"], r["left .5"]
        L.append(f"  {NAME[k]}: {', '.join(f'{x:.0f}' for x in v['agreeing pairs'])}; {v['share of the variance']:.0%}; {f(v['loss, own FLAIR'])}, {v['loss as a share, own FLAIR'][0]:.0%}; " + "; ".join(", ".join(f"{x:.2f}" for x in y["plain correlation, agreeing and left-over"]) for y in (v, u)))
    return L


def main(what):
    n = Numbers()
    if what == "words":
        (O / "answer.json").write_text(json.dumps(answer(n), indent=1) + "\n")
        print("ANSWER WRITTEN")
        return
    a, (bad, far) = json.loads((O / "answer.json").read_text()), gates(n)
    second = json.loads((O / "again/compare.json").read_text())
    bad += second["different"]
    (O / "gates.json").write_text(json.dumps({"failed": bad, "distances": far, "second program": second}, indent=1) + "\n")
    top = ["GATES PASS" if not bad else f"GATES FAIL: {'; '.join(bad)}", "largest distances: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(far.items(), key=lambda x: -x[1])[:6])]
    (O / "answer.txt").write_text("\n".join(top + ([] if bad else tables(a))) + "\n")
    print((O / "answer.txt").read_text())


if __name__ == "__main__":
    main(sys.argv[1])
