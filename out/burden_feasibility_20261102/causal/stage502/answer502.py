"""Stage 502: gates, words and tables (RULES.md) from group numbers only.
  python answer502.py words   answer.json, no table shown (for the second program)
  python answer502.py show    the gates; the answer only if all of them pass"""
import json
import sys

import numpy as np

import free502 as F

O, KNOWN = F.O, json.loads((F.HERE / "known.json").read_text())
WEAK = ("0.9", "0.8", "0.7", "0.6", "0.5", "0.4", "0.3")
MATCH = {"weak": [.99, .98, .66, .28, .13, .11, .09], "own": .06}  # Figure 1, 30 strong factors, match alone (stage logs tl3_rand30)
load = lambda f: json.loads((O / f).read_text())


class Numbers:
    def __init__(self):
        import answer489 as A9

        n = F.F1.people()  # noqa: F841  (adds the older stages' folders)
        import read420 as A

        self.z, self.how = {}, {"score": A9.ends, "measures": A.over}
        for v, d in F.tasks():
            with np.load(O / f"parts/{v}_{d}_side.npz") as x:
                self.z.setdefault(v, []).append({k: x[k] for k in x.files})

    def get(self, v, what):
        return np.stack([x[what] for x in self.z[v]])

    def three(self, v, what):
        """One copy counts three times: it has no spread of copies."""
        x = self.get(v, what)
        return np.repeat(x, 3, 0) if len(x) == 1 else x

    def gap(self, a, b, what):
        x = self.three(a, what) - self.three(b, what)
        return [float(v) for v in self.how[what](x)[:3]] + [x[:, 0].tolist()]


def well(v):
    if v[0] >= -.005 and v[1] > -.015:
        return "DOES AS WELL"
    return "COSTS" if v[0] < -.005 and v[2] < 0 else "CAN'T TELL"


def graphs(v):
    if v[1] > -.05:
        return "DOES AS WELL"
    return "WORSE GRAPH" if v[0] <= -.05 and v[2] < 0 else "CAN'T TELL"


# --- part 2 ---------------------------------------------------------------------------------------------------------------


def place(name):
    return 6 if name.startswith("disc") else 7


def part2():
    """{mixture: {setting: {kept, of, what is read}}}; mixture: numbers, cut, t."""
    out = {}
    for kind in ("V", "P"):
        for cut in F.CUTS:
            for t in F.TS:
                k, r = f"{kind} {cut} {t}", {}
                if kind == "V":
                    d = [load(f"parts2/vectors_{q}.json")[k] for q in range(F.DRAWS)]
                    weak = np.array([x["weak"][0] for x in d])  # view 1, as in Figure 1
                    r["vectors"] = {"kept": int((weak.min(1) >= .4).sum()), "of": len(d), "weak factors kept of 7": (weak >= .4).sum(1).tolist(), "R2, middle of the draws": np.median(weak, 0).tolist(),
                                    "strong": float(np.mean([x["strong"][0] for x in d])), "own": float(np.median([x["own"][0] for x in d])), "numbers": [x["numbers"] for x in d]}
                for name, n in F.SETS.items():
                    d = [load(f"parts2/scenes_{name}_{q}.json")[k] for q in range(n)]
                    low = np.array([np.min(x["own parts"], 0) for x in d])
                    look = np.array([x["contrast, brightness"] for x in d])
                    j = place(name)
                    r[name] = {"kept": int((low[:, j] >= .4).sum()), "of": n, "R2, middle of the draws": float(np.median(low[:, j])), "other factors kept of 7": (np.delete(low, j, 1) >= .4).sum(1).tolist(),
                               "own contrast, brightness": np.median(look, (0, 1)).tolist(), "numbers": [x["numbers"] for x in d]}
                d = [load("parts2/simulated.json")[f"{q} {cut} {t}"] for q in (("V1",) if kind == "V" else ("P1", "P2", "P3"))]
                s = np.array([[x[v]["spot"] for v in ("T1", "FLAIR")] for x in d])
                r["simulated"] = {"kept": int((s.min(1) >= .4).sum()), "of": len(d), "T1, FLAIR": s.tolist(), "other factors kept of 7": [int(sum(min(x["T1"][q], x["FLAIR"][q]) >= .4 for q in x["T1"] if q != "spot")) for x in d], "numbers": [x["numbers"] for x in d]}
                out[k] = r
    return out


def networks():
    out = {}
    for name in F.SETS:
        r = np.array(load(f"parts2/networks_{name}.json"))  # 10 runs, 2 looks, 8 own parts and the picture's own two
        low, j = r[:, :, :8].min(1), place(name)
        out[name] = {"kept": int((low[:, j] >= .4).sum()), "of": len(r), "R2, middle of the runs": float(np.median(low[:, j])), "own contrast, brightness": np.median(r[:, :, 8:], (0, 1)).tolist()}
    return out


def keeps(x):
    return "KEEPS IT" if x["kept"] >= (9 if x["of"] == 10 else x["of"]) else "SOMETIMES" if x["kept"] else "LOSES IT"


# --- the answer -----------------------------------------------------------------------------------------------------------


def answer(n, p2):
    both = lambda a, b, h: {"253 measures": n.gap(a + h, b + h if b != "c" else "c", "measures"), "graph": n.gap(a + h, b + h if b != "c" else "c", "score")}
    gaps = {f"{a} - {b}, {F.LEVELS[h]}": both(a, b, h) for h in F.LEVELS for a, b in (("V", "P"), ("S", "P"), ("V", "c"), ("P", "c"), ("S", "c"))}
    w = {"1": well(gaps["V - P, 0.605"]["253 measures"]), "3": well(gaps["S - P, 0.605"]["253 measures"]), "4": graphs(gaps["V - P, 0.514"]["graph"])}
    v = gaps["V - c, 0.605"]["253 measures"]
    w["2"] = "STILL AHEAD" if v[0] >= .015 and v[1] > 0 else "NOT AHEAD"
    for name, vec, pic in (("F", "V chance 0.0", "V chance 0.0"), ("O", "V share 1.25", "P share 1.25")):
        for q in ("vectors", *F.SETS, "simulated"):
            w[f"{name}, {q}"] = keeps(p2[vec if q == "vectors" else pic][q])
    if w["2"] == "NOT AHEAD":
        w["in one line"] = "on real scans the lead hangs on the filters"
    elif w["1"] == "DOES AS WELL":
        w["in one line"] = "the filters can go: the scan's own voxels are enough"
    else:
        w["in one line"] = "the filters help on real scans, but the lead over the contrastive network doesn't hang on them"
    k = sum((w["F, vectors"] == "KEEPS IT", w["F, disc05"] == "KEEPS IT" and w["F, stripes05"] == "KEEPS IT", w["F, simulated"] == "KEEPS IT"))
    w["elsewhere"] = f"the formula with nothing set by hand keeps what the match leaves out in {k} of 3 other settings"
    made = {q: load(f"parts1/code_{q}.json") for q in F.REAL}
    rows = {}
    for v in dict.fromkeys(q for q, _ in F.tasks()):
        if v in ("true", "mixed"):
            continue
        r = {"253 measures": n.get(v, "measures")[:, 0].tolist(), "F1": n.get(v, "score")[:, 0].tolist(), "agreement": n.get(v, "agreement")[:, 0].tolist(), "links found": n.get(v, "found")[:, 0].mean(0).tolist()}
        if v != "c":
            r |= {"t": [made[q][v[1]]["t"] for q in F.REAL if q[0] == v[0] and v[1] in made[q]], "numbers": [made[q][v[1]]["numbers"] for q in F.REAL if q[0] == v[0] and v[1] in made[q]]}
        rows[v] = r
    return {"words": w, "gaps": gaps, "versions": rows, "part 2": p2, "contrastive codes on the landscapes": networks(), "fits": {q: load(f"parts1/fit_{q}.json") for q in F.REAL}}


def gates(n, a):
    bad, far = [], {}

    def near(name, got, want, most):
        far[name] = float(np.abs(np.array(got) - np.array(want)).max())
        if not far[name] <= most:
            bad.append(name)

    for v, q, most in (("Pk", "k", .003), ("c", "c", .005)):
        for x in ("F1", "agreement", "253 measures"):
            near(f"{v}, {x}", a["versions"][v][x], KNOWN[q][x], most)
    for h, aim in F.LEVELS.items():
        for v in "VPS":
            near(f"agreement of {v}{h}", a["versions"][v + h]["agreement"], [aim], .005)
    near("measured values", [n.z["true"][0]["score"][0]], [KNOWN["measured values"]], .001)
    shuffled = float(n.z["mixed"][0]["score"][0])
    if not shuffled <= .10:
        bad.append("codes of other people")
    mixed = load("parts2/vectors_mixed.json")
    top = max(max(x["weak"][0]) for k, x in mixed.items() if " chance " in k)   # amendment 1: only where patterns are cut at chance level
    every = {k: x["numbers"] for k, x in mixed.items() if k != "note"}
    if not top < .4:
        bad.append("vectors with shuffled partners")
    known = {"disc05": 4, "stripes05": 6, "disc02": 0, "stripes02": 0}
    got = {q: a["contrastive codes on the landscapes"][q]["kept"] for q in known}
    if got != known:
        bad.append("the contrastive codes on the landscapes")
    return bad, far, {"codes of other people, F1": shuffled, "vectors with shuffled partners, best weak factor": top, "numbers kept with shuffled partners": every, "contrastive codes, kept of 10": got}


def table(a):
    g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({', '.join(f'{x:+.3f}' for x in v[3])})"
    three = lambda x: f"{np.mean(x):.3f}" + (f" ({', '.join(f'{y:.3f}' for y in x)})" if len(x) > 1 else "")
    w, gap = a["words"], a["gaps"]
    L = ["IN ONE LINE: " + w["in one line"], w["elsewhere"], "", "PART 1, real scans, same agreement",
         f"1. voxels minus our filters, reading at .605: {w['1']}: {g(gap['V - P, 0.605']['253 measures'])}", f"2. voxels minus the usual network, reading at .605: {w['2']}: {g(gap['V - c, 0.605']['253 measures'])}",
         f"3. random sizes minus our filters, reading at .605: {w['3']}: {g(gap['S - P, 0.605']['253 measures'])}", f"4. voxels minus our filters, graphs at .514: {w['4']}: {g(gap['V - P, 0.514']['graph'])}", "", "beside, no words"]
    L += [f"   {k}: reading {g(v['253 measures'])}; graph {g(v['graph'])}" for k, v in gap.items()]
    name = {"P": "our filters", "V": "voxels", "S": "random sizes"}
    how = {"a": "agreement .605", "b": "agreement .514", "0": "not turned down", "k": "t 1.25", "f": "above chance, not turned down"}
    L += ["", "version | agreement | 253 measures | F1 | t | numbers"]
    for v, r in a["versions"].items():
        L.append(f"  {'usual contrastive network' if v == 'c' else name[v[0]] + ', ' + how[v[1]]} | {three(r['agreement'])} | {three(r['253 measures'])} | {three(r['F1'])} | " + (f"{', '.join(f'{x:.2f}' for x in r['t'])} | {', '.join(map(str, r['numbers']))}" if "t" in r else "|"))
    L += ["", "fits: " + "; ".join(f"{q}: held back {x['note']['held back']:.3g}{' (longer grid)' if x['note']['longer grid'] else ''}, shared {x['note']['shared']:.1f}, above chance {x['above chance']} (chance {max(x['note']['chance']):.3f})" for q, x in a["fits"].items())]
    L += ["", "PART 2, the same formula elsewhere", "F: own numbers, all above chance, not turned down; O: ours as on the real scans"]
    for q in ("vectors", *F.SETS, "simulated"):
        L.append(f"  {q}: F {w['F, ' + q]}; O {w['O, ' + q]}")
    for k, r in a["part 2"].items():
        mark = {"V chance 0.0": "  <- F", "P share 1.25": "  <- O", "V share 1.25": "  <- O for vectors"}.get(k, "")
        L += ["", f"{k}{mark}"]
        if "vectors" in r:
            x = r["vectors"]
            L.append(f"  vectors: all seven in {x['kept']} of {x['of']}; weak factors kept {x['weak factors kept of 7']}; R2 of " + ", ".join(f"{q} {y:.2f}" for q, y in zip(WEAK, x["R2, middle of the draws"])) + f"; strong {x['strong']:.2f}; the view's own {x['own']:.2f}; numbers {x['numbers']}")
        for q in F.SETS:
            x = r[q]
            L.append(f"  {q}: kept in {x['kept']} of {x['of']}, R2 {x['R2, middle of the draws']:.2f}; other factors kept of 7 {x['other factors kept of 7']}; the picture's own contrast, brightness " + ", ".join(f"{y:.2f}" for y in x["own contrast, brightness"]) + f"; numbers {x['numbers']}")
        x = r["simulated"]
        L.append(f"  simulated scans: kept in {x['kept']} of {x['of']}, T1 and FLAIR " + "; ".join(f"{y[0]:.2f}, {y[1]:.2f}" for y in x["T1, FLAIR"]) + f"; other factors kept of 7 {x['other factors kept of 7']}; numbers {x['numbers']}")
    L += ["", "contrastive networks", "  vectors: R2 of " + ", ".join(f"{q} {y:.2f}" for q, y in zip(WEAK, MATCH["weak"])) + f"; the view's own {MATCH['own']:.2f} (Figure 1)"]
    L += [f"  {q}: kept in {x['kept']} of {x['of']}, R2 {x['R2, middle of the runs']:.2f}; the picture's own contrast, brightness " + ", ".join(f"{y:.2f}" for y in x["own contrast, brightness"]) for q, x in a["contrastive codes on the landscapes"].items()]
    return L


def main(what):
    n, p2 = Numbers(), part2()
    a = answer(n, p2)
    bad, far, checks = gates(n, a)
    a |= {"checks": checks, "gates 1 to 4": {"fail": bad, "distances": far}}
    F.write(O / "answer.json", a)
    if what == "words":
        print("WORDS WRITTEN; gates 1 to 4", "FAIL: " + "; ".join(bad) if bad else "PASS", flush=True)
        return
    second, big = load("again.json"), max(far, key=far.get)
    if not second["ok"]:
        bad = [*bad, "the second program differs"]
    L = ["GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"), f"  1 to 4: largest distance {far[big]:.4f} ({big}); {json.dumps(checks)}",
         f"  5, second program: {json.dumps(second['largest distances'])}; kept or not, same in {second['kept or not, same in']}; same words: {second['same words']}", ""]
    L += table(a) if not bad else ["nothing is read until this is explained"] + [f"  {k}: {v:.5f}" for k, v in {**far, **second["every distance"]}.items()]
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
