"""Stage 495: gates, words and tables (RULES.md) from parts/, group numbers only.
  python answer495.py words   answer.json, no table shown (for the second program)
  python answer495.py show    the gates; the answer only if all of them pass"""
import json
import os
import sys

import numpy as np

import new495 as N
import answer489 as A9

O, SEEDS, KNOWN = N.O, N.SEEDS, json.loads((N.HERE / "known.json").read_text())
LABEL = {"n": "new network, its code", "m": "formula, T1 and FLAIR agreeing as well as in that code", "s": "new network, its answers", "k": "formula, turned down as the network was asked to", "c": "usual contrastive network"}
GAPS = (("n", "m"), ("s", "k"), ("m", "c"), ("k", "c"), ("n", "c"), ("s", "c"), ("n", "k"), ("s", "m"), ("m", "k"))
LINE, NEAR = .05, {"agreement": .03, "253 measures": .010}


class Numbers:
    def __init__(self):
        self.z = {}
        for t in N.TASKS:
            with np.load(O / "parts/{}_{}_{}.npz".format(*t)) as d:
                self.z[t] = {k: d[k] for k in d.files}

    def get(self, version, what, how="side"):
        """(copies, 1 + draws[, 7])"""
        if how == "one":
            return (self.get(version, what, "T1") + self.get(version, what, "FLAIR")) / 2
        return np.stack([self.z[version, s, how][what] for s in SEEDS if (version, s, how) in self.z])


def full(x):
    """[mean, low, high, copies]; a single copy has no spread of copies."""
    return [float(v) for v in A9.ends(x if len(x) > 1 else np.repeat(x, 3, 0))] + [x[:, 0].tolist()]


def network_word(v, stand):
    if v[2] < LINE:
        return "FORMULA DOES AS WELL"
    if not stand:
        return "NOT READ"
    return "NEEDS THE NETWORK" if v[0] >= LINE and v[1] > 0 else "CAN'T TELL"


def words_of(gap, stand):
    """gap(a, b): [mean, low, high, copies] of a minus b."""
    w = {"stand-in": "GOOD ENOUGH" if stand else "TOO WEAK", "1": network_word(gap("n", "m"), stand), "2": network_word(gap("s", "k"), stand), "3, m": A9.graph_word(gap("m", "c")), "3, k": A9.graph_word(gap("k", "c"))}
    lines = {("FORMULA DOES AS WELL", True): "the better graph comes from what is asked for, not from the network", ("FORMULA DOES AS WELL", False): "the formula does as well as the network; its own lead over the usual network is not shown",
             ("NEEDS THE NETWORK", True): "the better graph takes the network", ("NEEDS THE NETWORK", False): "the better graph takes the network"}
    return w | {"in one line": lines.get((w["1"], w["3, m"] == "BETTER GRAPH"), "can't tell whether the better graph takes the network")}


def answer(n):
    gaps = {(a, b): {h: full(n.get(a, "score", h) - n.get(b, "score", h)) for h in ("side", "one")} for a, b in GAPS}
    rows = {}
    for v in LABEL:
        r = {"name": LABEL[v], "F1": full(n.get(v, "score")), "one scan": full(n.get(v, "score", "one")), "agreement": n.get(v, "agreement")[:, 0].tolist(), "253 measures": n.get(v, "measures")[:, 0].tolist(),
             "found of 2": float(n.get(v, "hits")[:, 0].mean()), "false": float(n.get(v, "false")[:, 0].mean())}
        for what, k in (("found", "true links found"), ("whole", "seven measures read"), ("own", "their own parts read")):
            r[k] = dict(zip(A9.NODES, n.get(v, what)[:, 0].mean(0).tolist()))
        rows[v] = r
    exact, k = KNOWN["exact formula"], rows["k"]
    stand = all(k[q][0] >= exact[q] - NEAR[q] for q in NEAR)
    return {"words": words_of(lambda a, b: gaps[a, b]["side"], stand), "graph gaps": {f"{a} - {b}": g for (a, b), g in gaps.items()}, "versions": rows, "exact formula": exact}


def gates(n):
    bad, far = [], {}

    def near(name, got, want, most):
        far[name] = float(np.abs(np.array(got) - want).max())
        if not far[name] <= most:
            bad.append(name)

    for v in KNOWN["F1"]:
        near(f"F1 {v}", n.get(v, "score")[:, 0], KNOWN["F1"][v], .005)
        near(f"F1, one scan {v}", n.get(v, "score", "one")[:, 0], KNOWN["one scan"][v], .005)
        near(f"agreement {v}", n.get(v, "agreement")[:, 0], KNOWN["codes"][v]["agreement"], .005)
        near(f"253 measures {v}", n.get(v, "measures")[:, 0], KNOWN["codes"][v]["253 measures"], .005)
    true, mixed = float(n.z["true", 0, "side"]["score"][0]), float(n.z["mixed", 42, "side"]["score"][0])
    near("measured values", [true], [KNOWN["measured values"]], .001)
    if not mixed <= .10:
        bad.append("shuffled people")
    return bad, far, {"measured values": true, "shuffled people": mixed}


def tables(a, note):
    w, gap = a["words"], a["graph gaps"]
    say = lambda k: f"{A9.g(gap[k]['side'])}; one scan (no word) {A9.g(gap[k]['one'])}"
    L = [f"IN ONE LINE: {w['in one line']}", "", f"the formula fitted here ({note['training people']} training people) against the exact one (1,121): {w['stand-in']}: agreement {a['versions']['k']['agreement'][0]:.3f} against {a['exact formula']['agreement']:.3f}, "
         f"253 measures {a['versions']['k']['253 measures'][0]:.3f} against {a['exact formula']['253 measures']:.3f}", "",
         f"1. the network's code minus the formula at the same agreement: {w['1']}: {say('n - m')}", f"2. the network's answers minus the formula: {w['2']}: {say('s - k')}",
         f"3. the formula minus the usual network, at the code's agreement: {w['3, m']}: {say('m - c')}", f"   turned down as asked: {w['3, k']}: {say('k - c')}", "", "beside, no words"]
    L += [f"   {k}: {say(k)}" for k in ("n - c", "s - c", "n - k", "s - m", "m - k")]
    three = lambda x: f"{np.mean(x):.3f}" + (f" ({', '.join(f'{y:.3f}' for y in x)})" if len(x) > 1 else "")
    L += ["", f"version | F1, both scans (copies) | one scan | agreement | 253 measures | found of 2, false; measured values {a['checks']['measured values']:.3f}, shuffled people {a['checks']['shuffled people']:.3f}"]
    L += [f"  {r['name']}: {A9.f(r['F1'])} | {A9.f(r['one scan'])} | {three(r['agreement'])} | {three(r['253 measures'])} | {r['found of 2']:.2f}, {r['false']:.2f}" for r in a["versions"].values()]
    for k in ("true links found", "seven measures read", "their own parts read"):
        L += ["", f"{k}: " + ", ".join(A9.NODES)] + [f"  {r['name']}: " + " ".join(f"{x:.2f}" for x in r[k].values()) for r in a["versions"].values()]
    L += ["", "the formula: " + json.dumps({k: v for k, v in note.items() if k != "agreement and numbers kept"}), "turned down by t: agreement, numbers kept: " + "; ".join(f"{t}: {x:.3f}, {q}" for t, (x, q) in note["agreement and numbers kept"].items())]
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
        L += tables(a, json.loads((O / "formula.json").read_text()))
    else:
        L += ["nothing is read until this is explained"] + [f"  {k}: {v:.5f}" for k, v in far.items()]
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
