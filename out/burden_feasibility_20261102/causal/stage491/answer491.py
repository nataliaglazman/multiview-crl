"""Stage 491: gates, words and tables (RULES.md) from parts/, group numbers only.
  python answer491.py words   answer.json, no table shown (for the second program)
  python answer491.py show    the gates; the answer only if all of them pass"""
import json
import os
import sys

import numpy as np

import new491 as N
import answer489 as A9

O, SEEDS, KNOWN = N.O, N.SEEDS, json.loads((N.HERE / "known.json").read_text())
LABEL = {"s": "new network, its answers", "n": "new network, its code", "c": "usual contrastive", "e": "autoencoder", "q": "LD, as it is", "f": "LD, projected and aligned (draft's final)", "g": "agnostic, no alignment (1 copy)"}
GAPS = (("s", "c"), ("n", "c"), ("s", "e"), ("n", "e"), ("s", "f"), ("n", "q"), ("s", "n"), ("s", "q"), ("n", "f"), ("q", "c"), ("f", "c"))


class Numbers:
    def __init__(self):
        self.z = {}
        for t in N.TASKS:
            with np.load(O / "parts/{}_{}_{}.npz".format(*t)) as d:
                self.z[t] = {k: d[k] for k in d.files}

    def has(self, version, how):
        return (version, 42, "T1" if how == "one" else how) in self.z

    def get(self, version, what, how="side"):
        """(copies, 1 + draws[, 7])"""
        if how == "one":
            return (self.get(version, what, "T1") + self.get(version, what, "FLAIR")) / 2
        return np.stack([self.z[version, s, how][what] for s in SEEDS if (version, s, how) in self.z])


def copies_word(gap):
    """gap: new minus usual, copies 42, 1, 2; the first copy's score was known before."""
    return "IN THE NEW COPIES TOO" if np.mean(gap[1:]) >= A9.LINE and min(gap[1:]) > 0 else "NOT IN THE NEW COPIES"


def line_of(w):
    if (w["1, answers"], w["1, answers, copies"]) == ("BETTER GRAPH", "IN THE NEW COPIES TOO"):
        return "better graphs, from its answers too"
    if (w["1, code"], w["1, code, copies"]) == ("BETTER GRAPH", "IN THE NEW COPIES TOO"):
        return "better graphs from its code, not shown for its answers"
    return "better graphs are not shown for the new network"


def answer(n):
    full = lambda x: [float(v) for v in A9.ends(x)] + [x[:, 0].tolist()]
    gaps = {f"{a} - {b}": {h: full(n.get(a, "score", h) - n.get(b, "score", h)) for h in ("side", "one") if n.has(a, h) and n.has(b, h)} for a, b in GAPS}
    g, w = {k: v["side"] for k, v in gaps.items()}, {}
    for v, name in (("s", "answers"), ("n", "code")):
        w |= {f"1, {name}": A9.graph_word(g[f"{v} - c"]), f"1, {name}, copies": copies_word(g[f"{v} - c"][3]), f"2, {name}": A9.graph_word(g[f"{v} - e"])}
    w |= {"3, answers": A9.cost_word(g["s - f"]), "3, code": A9.cost_word(g["n - q"]), "4": A9.cost_word(g["s - n"])}
    w["in one line"] = line_of(w)
    rows = {}
    for v in N.F1.VERSIONS:
        x, only = n.get(v, "score"), v == "g"
        r = {"name": LABEL[v], "F1": [float(x[0, 0]), None, None, [float(x[0, 0])]] if only else full(x), "agreement": n.get(v, "agreement")[:, 0].tolist(), "253 measures": n.get(v, "measures")[:, 0].tolist(),
             "found of 2": float(n.get(v, "hits")[:, 0].mean()), "false": float(n.get(v, "false")[:, 0].mean())}
        if n.has(v, "one"):
            r["one scan"] = full(n.get(v, "score", "one"))
        for what, k in (("whole", "seven measures read"), ("own", "their own parts read"), ("found", "true links found")):
            r[k] = dict(zip(A9.NODES, n.get(v, what)[:, 0].mean(0).tolist()))
        rows[v] = r
    return {"words": w, "graph gaps": gaps, "networks": rows}


def gates(n):
    bad, far = [], {}
    def near(name, got, want, most):
        far[name] = float(np.abs(np.array(got)[:len(want)] - want).max())
        if far[name] > most:
            bad.append(name)
    for v, want in KNOWN["F1"].items():
        near(f"F1 {v}", n.get(v, "score")[:, 0], want, .01)
    for v, want in KNOWN["one scan"].items():
        near(f"F1, one scan {v}", n.get(v, "score", "one")[:, 0], want, .01)
    for v, want in KNOWN["codes"].items():
        near(f"agreement {v}", n.get(v, "agreement")[:, 0], want["agreement"], .005)
        near(f"253 measures {v}", n.get(v, "measures")[:, 0], want["253 measures"], .005)
    true, mixed = float(n.z["true", 0, "side"]["score"][0]), float(n.z["mixed", 42, "side"]["score"][0])
    near("measured values", [true], [KNOWN["measured values"]], .001)
    if not mixed <= .10:
        bad.append("shuffled people")
    return bad, far, {"measured values": true, "shuffled people": mixed}


def tables(a):
    w, gap = a["words"], a["graph gaps"]
    say = lambda k: A9.g(gap[k]["side"]) + (f"; one scan (no word) {A9.g(gap[k]['one'])}" if "one" in gap[k] else "")
    L = [f"IN ONE LINE: {w['in one line']}", ""]
    for v, name in (("s", "answers"), ("n", "code")):
        L += [f"1. its {name} against the usual network: {w[f'1, {name}']}, {w[f'1, {name}, copies']}: {say(f'{v} - c')}", f"2. its {name} against the autoencoder: {w[f'2, {name}']}: {say(f'{v} - e')}"]
    L += [f"3. its answers against the draft's final version: {w['3, answers']}: {say('s - f')}", f"3. its code against LD as it is: {w['3, code']}: {say('n - q')}", f"4. its answers against its code: {w['4']}: {say('s - n')}", "", "beside, no words"]
    L += [f"   {k}: {say(k)}" for k in ("s - q", "n - f", "q - c", "f - c")]
    L += ["", f"network | F1, both scans (copies) | one scan | agreement | 253 measures | found of 2, false; measured values {a['checks']['measured values']:.3f}, shuffled people {a['checks']['shuffled people']:.3f}"]
    three = lambda x: f"{np.mean(x):.3f} ({', '.join(f'{y:.3f}' for y in x)})"
    for r in a["networks"].values():
        L.append(f"  {r['name']}: {A9.f(r['F1']) if r['F1'][1] is not None else format(r['F1'][0], '.3f')} | {A9.f(r['one scan']) if 'one scan' in r else '-'} | {three(r['agreement'])} | {three(r['253 measures'])} | {r['found of 2']:.2f}, {r['false']:.2f}")
    for k in ("true links found", "seven measures read", "their own parts read"):
        L += ["", f"{k}: " + ", ".join(A9.NODES)] + [f"  {r['name']}: " + " ".join(f"{x:.2f}" for x in r[k].values()) for r in a["networks"].values()]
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
    L = ["GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"), f"  1 and 2, largest distance: {far[big]:.5f} ({big}); measured values {checks['measured values']:.4f}; shuffled people {checks['shuffled people']:.3f}",
         f"  3, second program: {json.dumps(second['largest distances'])}, same words: {second['same words']}", ""]
    if not bad or os.environ.get("S489_TRIAL"):
        L += tables(a)
    else:
        L += ["nothing is read until this is explained"] + [f"  {k}: {v:.5f}" for k, v in far.items()]
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
