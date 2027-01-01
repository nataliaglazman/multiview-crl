"""Stage 489: gates, words and tables (RULES.md) from parts/, group numbers only.
  python answer489.py words   answer.json, no table shown (for the second program)
  python answer489.py show    the gates; the answer only if all of them pass"""
import json
import os
import sys

import numpy as np

import steps489 as F1

O, SEEDS, KNOWN = F1.O, F1.SEEDS, json.loads((F1.HERE / "known.json").read_text())
NODES = ("grey matter", "ventricle", "lesion load", "hippocampus", "entorhinal thickness", "thalamus", "frontal area")
LABEL = {"c": "usual contrastive", "cx1": "usual, NP, 1 trip", "q": "LD", "qx": "LD, NP", "qxa": "LD, NP, 1/4 trip", "qxb": "LD, NP, 1/2 trip", "qx1": "LD, NP, 1 trip (final)", "qx2": "LD, NP, 2 trips", "q1": "LD, 1 trip"}
HIPPOCAMPUS, LINE = NODES.index("hippocampus"), .05


# from stage 418's graph418.py, word for word (test489.py compares them); that file asks for modules this stage doesn't need
def ends(x):
    """Stage 344's ends_graph: (seeds, 1 + subsets) -> [mean, low, high]."""
    from scipy.stats import t

    people, runs = (2 * x[:, 1:].mean(0).std()) ** 2, x[:, 0].var(ddof=1) / len(x)
    df = (people + runs) ** 2 / (runs**2 / (len(x) - 1)) if runs > 0 else np.inf
    d, half = float(x[:, 0].mean()), float(t.ppf(0.975, df) * np.sqrt(people + runs))
    return [d, d - half, d + half]


class Numbers:
    def __init__(self):
        import look471  # noqa: F401  (adds the older stages' folders)
        import read420 as A

        self.z, self.graph_ends, self.ends = {}, ends, A.over
        for v in F1.VERSIONS:
            for s in SEEDS:
                for h in F1.HOWS:
                    with np.load(O / f"parts/{v}_{s}_{h}.npz") as d:
                        self.z[v, s, h] = {k: d[k] for k in d.files}

    def get(self, version, what, how="side"):
        """(3 copies, 1 + draws[, 7])"""
        if how == "one":
            return (self.get(version, what, "T1") + self.get(version, what, "FLAIR")) / 2
        return np.stack([self.z[version, s, how][what] for s in SEEDS])

    def lost(self, what, which=slice(None)):
        """Share of its R2 that the trip takes, mean of the measures `which`."""
        before, after = (self.get(v, what)[..., which].mean(-1) for v in ("qx", "qx1"))
        return 1 - after / before


def graph_word(v):
    return "BETTER GRAPH" if v[0] >= LINE and v[1] > 0 else "WORSE GRAPH" if v[0] <= -LINE and v[2] < 0 else "NO CLEAR DIFFERENCE"


def cost_word(v):
    if v[1] > 0:
        return "GAINS"
    if v[2] < 0:
        return "LOSES SOME" if v[0] <= -LINE else "LOSES A LITTLE"
    return "NO LOSS THAT COUNTS" if v[1] > -LINE else "CAN'T TELL"


def harder_word(v, copies):
    return "HIT HARDER" if v[0] >= LINE and v[1] > 0 and min(copies) > 0 else "NOT HIT HARDER" if v[2] < LINE else "CAN'T TELL"


def guess_word(links, link_copies, own, own_copies, more):
    if links[2] < 0 and max(link_copies) < 0 and own[2] < 0 and max(own_copies) < 0 and more[1] > 0:
        return "AS GUESSED"
    return "NOT AS GUESSED" if links[0] >= 0 or own[1] > -.02 else "CAN'T TELL"


def line_of(better, cost):
    if better != "BETTER GRAPH":
        return "better graphs are not shown for the draft's final representation"
    return {"NO LOSS THAT COUNTS": "the better graphs survive the draft's two steps", "GAINS": "the better graphs survive the draft's two steps", "CAN'T TELL": "still better graphs; what the two steps cost is open"}.get(cost, "still better graphs, but the two steps cost part of the gain")


def answer(n):
    out, full = {"words": {}}, lambda x, e: [float(v) for v in e(x)] + [x[:, 0].tolist()]
    out["graph gaps"] = {f"{a} - {b}": {h: full(n.get(a, "score", h) - n.get(b, "score", h), n.graph_ends) for h in ("side", "one", "T1", "FLAIR")}
                         for a, b in (("qx1", "c"), ("qx1", "q"), ("qx", "q"), ("qx1", "qx"), ("q", "c"), ("qx1", "cx1"), ("cx1", "c"), ("q1", "q"), ("q1", "c"), ("qxa", "qx"), ("qxb", "qx"), ("qx2", "qx"), ("qx2", "c"))}
    gap = lambda k: out["graph gaps"][k]["side"]
    out["words"] |= {"1": graph_word(gap("qx1 - c")), "2": cost_word(gap("qx1 - q")), "2, NP": cost_word(gap("qx - q")), "2, trip": cost_word(gap("qx1 - qx"))}
    whole, own = n.lost("whole"), n.lost("own")
    h = slice(HIPPOCAMPUS, HIPPOCAMPUS + 1)
    out["share lost with the trip"] = {"whole": full(whole, n.ends), "own": full(own, n.ends), "own minus whole": full(own - whole, n.ends)}
    out["words"]["3"] = harder_word(out["share lost with the trip"]["own minus whole"], (own - whole)[:, 0])
    links, part, size = (n.get("qx1", w)[..., HIPPOCAMPUS] - n.get("qx", w)[..., HIPPOCAMPUS] for w in ("found", "own", "whole"))
    more = n.lost("own", h) - n.lost("whole", h)
    out["hippocampus, with the trip"] = {"links found": full(links, n.graph_ends), "own part": full(part, n.ends), "whole": full(size, n.ends), "share lost, own minus whole": full(more, n.ends)}
    out["words"]["4"] = guess_word(n.graph_ends(links), links[:, 0], n.ends(part), part[:, 0], n.ends(more))
    out["in one line"] = line_of(out["words"]["1"], out["words"]["2"])
    out["versions"] = {}
    for v in F1.VERSIONS:
        r = {"name": LABEL[v], "F1": full(n.get(v, "score"), n.graph_ends), "one scan": full(n.get(v, "score", "one"), n.graph_ends), "agreement": full(n.get(v, "agreement"), n.ends), "253 measures": full(n.get(v, "measures"), n.ends),
             "found of 2": float(n.get(v, "hits")[:, 0].mean()), "false": float(n.get(v, "false")[:, 0].mean())}
        for w, k in (("whole", "whole"), ("own", "own part"), ("found", "links found")):
            r[k] = dict(zip(NODES, n.get(v, w)[:, 0].mean(0).tolist()))
        r["follows its measure"] = dict(zip(NODES, n.get(v, "follows").mean(0).tolist()))
        out["versions"][v] = r
    return out


def gates(n):
    """Gates 1 and 2: what fails, and the largest distances."""
    bad, far, taken = [], {}, json.loads((O / "results/taken_out.json").read_text())
    if {k: [x[0] for x in v] for k, v in taken.items()} != KNOWN["directions taken out"]:
        bad.append("NP takes out another number of directions")
    for v, saved in KNOWN["codes"].items():
        for what, key in (("agreement", "agreement"), ("253 measures", "side")):
            far[f"{what} {v}"] = float(np.abs(n.get(v, {"side": "measures"}.get(key, key))[:, 0] - saved[key][3]).max())
            if far[f"{what} {v}"] > .002:
                bad.append(f"{what} of {LABEL[v]}")
    for v, saved in KNOWN["graph"].items():
        far[f"F1 {v}"] = float(np.abs(n.get(v, "score")[:, 0] - saved["side"]["seeds"]).max())
        far[f"seven {v}"] = float(np.abs(n.get(v, "whole")[:, 0].mean(0) - list(saved["side"]["read"].values())).max())
        far[f"seven, one scan {v}"] = float(np.abs(n.get(v, "whole", "one")[:, 0].mean(0) - list(saved["one"]["read"].values())).max())
        far[f"F1, one scan {v}"] = float(np.abs(n.get(v, "score", "one")[:, 0] - saved["one"]["seeds"]).max())
        bad += [k for k, most in ((f"F1 {v}", .01), (f"F1, one scan {v}", .01), (f"seven {v}", .002), (f"seven, one scan {v}", .002)) if far[k] > most]
    with np.load(O / "parts/true_0_side.npz") as d, np.load(O / "parts/mixed_42_side.npz") as e:
        true, mixed = float(d["score"][0]), float(e["score"][0])
    far["measured values"] = abs(true - KNOWN["measured values"][0])
    if far["measured values"] > .001 or mixed > .10:
        bad.append("measured values or shuffled people")
    return bad, far, {"measured values": true, "shuffled people": mixed}


f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] ({', '.join(f'{x:.3f}' for x in v[3])})"
g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({', '.join(f'{x:+.3f}' for x in v[3])})"


def tables(a):
    w, gap = a["words"], a["graph gaps"]
    L = [f"IN ONE LINE: {a['in one line']}", "", f"1. final representation against the usual network: {w['1']}, {g(gap['qx1 - c']['side'])}; one scan (no word) {g(gap['qx1 - c']['one'])}",
         f"2. cost of both steps: {w['2']}, {g(gap['qx1 - q']['side'])}; one scan (no word) {g(gap['qx1 - q']['one'])}", f"   NP alone: {w['2, NP']}, {g(gap['qx - q']['side'])}", f"   the trip alone: {w['2, trip']}, {g(gap['qx1 - qx']['side'])}"]
    s, h = a["share lost with the trip"], a["hippocampus, with the trip"]
    L += [f"3. own parts against whole measures: {w['3']}: the trip takes {g(s['own'])} of the own parts' R2 and {g(s['whole'])} of the whole measures'; difference {g(s['own minus whole'])}",
          f"4. hippocampus: {w['4']}: links found {g(h['links found'])}; own part {g(h['own part'])}; whole {g(h['whole'])}; share lost, own minus whole {g(h['share lost, own minus whole'])}",
          "", "beside, no words"] + [f"   {k}: both scans {g(v['side'])}; one scan {g(v['one'])}" for k, v in gap.items() if k not in ("qx1 - c", "qx1 - q", "qx - q", "qx1 - qx")]
    L += ["", f"version | F1, both scans (copies); measured values {a['checks']['measured values']:.3f}, shuffled people {a['checks']['shuffled people']:.3f} | one scan | agreement | 253 measures | found of 2, false"]
    L += [f"  {r['name']}: {f(r['F1'])} | {f(r['one scan'])} | {r['agreement'][0]:.3f} | {r['253 measures'][0]:.3f} | {r['found of 2']:.2f}, {r['false']:.2f}" for r in a["versions"].values()]
    for k in ("whole", "own part", "links found", "follows its measure"):
        L += ["", f"{k}: " + ", ".join(NODES)] + [f"  {r['name']}: " + " ".join(f"{x:.2f}" for x in r[k].values()) for r in a["versions"].values()]
    return L


def main(what):
    n = Numbers()
    bad, far, checks = gates(n)
    a = answer(n) | {"checks": checks, "gates 1 and 2": {"fail": bad, "distances": far}}
    (O / "answer.json").write_text(json.dumps(a, indent=1))
    if what == "words":
        print("WORDS WRITTEN; gates 1 and 2", "FAIL: " + "; ".join(bad) if bad else "PASS", flush=True)
        return
    second = json.loads((O / "again.json").read_text())
    if not second["ok"]:
        bad = [*bad, "the second program differs"]
    big = max(far, key=far.get)
    L = ["GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"), f"  1 and 2, largest distance: {far[big]:.5f} ({big}); measured values {checks['measured values']:.4f}; shuffled people {checks['shuffled people']:.3f}", f"  3, second program: {json.dumps(second['largest distances'])}, same words: {second['same words']}", ""]
    if not bad or os.environ.get("S489_TRIAL"):
        L += tables(a)
    else:
        L += ["nothing is read until this is explained"] + [f"  {k}: {v:.5f}" for k, v in far.items()]
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
