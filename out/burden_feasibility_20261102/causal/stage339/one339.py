"""Stage 339 (rules in causal/stage339/NOTES.md, approved before this code): at 1 mm, does the regional code leave less bias than the whole-brain contrastive code
and the autoencoder, and which code gives the better causal graph? Stage 328's bias test (ways323.estimate) and stage 331's graph test (graph331.part_cmd) on saved
codes. Nothing is trained. Group results only: no subject ID, no per-person value.

  python one339.py list                                                              # the parts: TEST CODE HOW CHUNK
  python one339.py files --adni DIR                                                  # every code file is the named one
  python one339.py bias|graph OUT.npz --kind K --how H --chunk I/N <input flags>     # one part
  python one339.py join OUT.json --parts DIR --adni DIR --measures F
  python one339.py rule OUT.json [--out TXT]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import codes323 as Q
import graph331 as G
import pairs328 as P
import ways323 as M
from check318 import ends, middle

REGIONS = {"F16": {"42": ("stage330/joined/F16_s42.npz", "8e14e1679c13"), "1": ("stage330/joined/F16_s1.npz", "728fb4f9e34c"), "2": ("stage330/joined/F16_s2.npz", "7fa6fdb5dec1")},
           "B16": {"42": ("stage330/joined/B16_s42.npz", "08a3da110100")}}
SHUFFLED, UNITS, CHUNKS = "XF", 512, 6
REPEATS = [("bias", "R1", "side", f"0/{CHUNKS}"), ("bias", "P1t", "T1", f"0/{CHUNKS}"), ("graph", "true", "both", "0/1"), ("graph", "A", "both", "0/1")]
PARTS = (REPEATS + [("bias", k, h, f"{i}/{CHUNKS}") for k in ("F16", "B16") for h in ("T1", "FLAIR", "side") for i in range(CHUNKS)]
         + [("bias", SHUFFLED, h, f"{i}/{CHUNKS}") for h in ("side", "T1") for i in range(CHUNKS)]
         + [("graph", k, h, "0/1") for k in ("F16", "R1", "P1t", "P1", "B16") for h in G.HOWS] + [("graph", SHUFFLED, "both", "0/1")])
SAME, CONTROL, FLOOR, LINE = 1e-6, 0.02, 0.10, 0.02
NAMES = {"F16": "1 mm, 16 regions", "R1": "1 mm, contrastive", "P1t": "1 mm, autoencoder, trained as long", "P1": "1 mm, autoencoder, own best step", "B16": "1 mm blurred to 2 mm, 16 regions (one run)",
         "E": "2 mm, 16 regions", "true": "measured values", SHUFFLED: "1 mm regions, people shuffled", "A": "2 mm, autoencoder"}


def name_of(test, kind, how, chunk):
    return f"{test}_{kind}_{how}_{chunk.replace('/', 'of')}"


def files_cmd(a):
    P.files_cmd(a)
    for runs in REGIONS.values():
        for f, sha in runs.values():
            if hashlib.sha256((Path(a.adni) / f).read_bytes()).hexdigest()[:12] != sha:
                raise SystemExit(f"{f} is not the checked {sha}")
    print("FILES the regional codes are the named ones", flush=True)


def load(adni, kind):
    if kind not in REGIONS:
        return P.load(adni, kind)
    import adni_anchors as A

    reps, ids = A.representations({f"{kind}_s{s}": str(Path(adni) / f) for s, (f, _) in REGIONS[kind].items()}, {}, [], None)
    assert all(r[1] == UNITS for r in reps.values()), "another width"
    first = P.load(adni, "R1")[1]
    assert all(np.array_equal(x, y) for x, y in zip(ids, first)), "other people, or another order"
    return reps, ids


def bias_cmd(a):
    """pairs328.bias_cmd, with the regional codes added."""
    t0 = time.time()
    reps, ids = load(a.adni, "F16" if a.kind == SHUFFLED else a.kind)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held, (i, n) = rows >= len(ids[0]), (int(x) for x in a.chunk.split("/"))
    want = F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(339).permutation(len(rows)) if a.kind == SHUFFLED else np.arange(len(rows))
    got = [M.estimate(P.columns(r, a.how)[rows][order], y, want, held, seed) for r in reps.values()]
    np.savez(a.out, names=want, labels=list(reps), ways=M.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART bias {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


def graph_cmd(a):
    """graph331.part_cmd; only where the code comes from is new."""
    old = G.load

    def new(b):
        if a.kind in ("true", "A"):
            return old(b)
        reps, ids = load(b.adni, "F16" if a.kind == SHUFFLED else a.kind)
        return {k: B.block(r, b.how) for k, r in reps.items()}, ids

    G.load = new
    a.code = "X" if a.kind == SHUFFLED else a.kind
    G.part_cmd(a)


# --- the join --------------------------------------------------------------------------------------------------------


def far(p, q):
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    return float(np.abs(p - q).max()) if p.shape == q.shape else float("inf")


def distance(new, old, keys):
    with np.load(new) as x, np.load(old) as y:
        assert x["names"].astype(str).tolist() == y["names"].astype(str).tolist()
        return max(far(x[k], y[k]) for k in keys)


def compare(rival, other):
    """Positive: the other code leaves less bias than the rival."""
    return Q.versus({"rival": rival}, other)


def join(a):
    parts, adni = Path(a.parts), Path(a.adni)
    order = F.measures_of(a.measures)
    out = {"gate": {}, "measures": len(order)}
    for t, k, h, c in REPEATS:
        new = parts / f"{name_of(t, k, h, c)}.npz"
        old = adni / "stage328/parts" / new.name if t == "bias" else adni / "stage331/parts" / f"{h}_{k}.npz"
        out["gate"][f"{t} {k} {h}"] = distance(new, old, ("price", "unread", "bias", "spread") if t == "bias" else ("score", "r2", "hits", "picks"))
    # bias
    saved = adni / "stage328/parts"
    got = {(k, h): Q.load_parts(parts, f"bias_{k}_{h}") for k in ("F16", "B16") for h in ("T1", "FLAIR", "side")}
    got |= {(SHUFFLED, h): Q.load_parts(parts, f"bias_{SHUFFLED}_{h}") for h in ("side", "T1")}
    got |= {(k, h): Q.load_parts(saved, f"bias_{k}_{h}") for k in ("R1", "P1t", "P1") for h in ("T1", "FLAIR", "side")} | {("R1", "average"): Q.load_parts(saved, "bias_R1_average")}
    got |= {("E", h): Q.load_parts(adni / "stage323c/parts", f"best_{h}_E_0") for h in ("T1", "FLAIR")} | {("E", "side"): Q.load_parts(adni / "stage323/parts", "best_both_E_0")}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda v, key: np.stack([v[x][key] for x in order], -1)
    price = stack(got["R1", "T1"], "price")
    out["gate"]["nothing adjusted"] = max(far(stack(v, "price"), price) for v in got.values())
    bias, unread = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("bias", "unread"))
    j = M.WAYS.index(M.GENTLE)
    out["control"] = {"nothing adjusted": float(price[0].mean()), **{h: float(middle(bias[SHUFFLED, h][:, j].mean(-1))[0]) for h in ("side", "T1")}}
    scans, lesion = {"one scan": "one", "both scans": "side"}, [order.index(B.LESION)]
    out["bias"] = {}
    pairs = [("F16", k, s, h, h) for k in ("R1", "P1t", "P1", "B16", "E") for s, h in scans.items()] + [("R1", "P1t", s, h, h) for s, h in scans.items()] + [("F16", "R1", "both scans, contrastive averaged", "side", "average")]
    for k, r, s, h, hr in pairs:
        for way in ("as now", M.GENTLE):
            i = M.WAYS.index(way)
            for g, v in (("84 measures", list(range(len(order)))), ("lesion load", lesion)):
                x, y = bias[r, hr][:, i][..., v].mean(-1), bias[k, h][:, i][..., v].mean(-1)
                out["bias"][f"{k}; {r}; {s}; {g}; {way}"] = compare(x, y)
            out["bias"][f"{k}; {r}; {s}; 84 measures; {way}"]["lower in"] = int((middle(bias[k, h][:, i])[0] < middle(bias[r, hr][:, i])[0]).sum())
    read = lambda k, h: middle(1 - unread[k, h].mean(-1))
    out["codes"] = {f"{k}; {h}": {"bias": {w: ends(middle(bias[k, h][:, M.WAYS.index(w)].mean(-1))) for w in ("as now", M.GENTLE)}, "runs": bias[k, h][:, j, 0].mean(-1).tolist(), "read": ends(read(k, h))}
                    for k, h in bias if k != SHUFFLED and h in ("one", "side", "average")}
    out["read gap"] = {f"{r}; {s}": ends(read("F16", h) - read(r, h)) for r in ("R1", "P1t", "E") for s, h in scans.items()}
    # graph
    graph = {}
    for t, k, h, c in PARTS:
        if t == "graph":
            with np.load(parts / f"{name_of(t, k, h, c)}.npz") as d:
                graph[k, h] = {x: d[x] for x in d.files}
    first = graph["true", "both"]
    for v in graph.values():
        assert v["names"].tolist() == first["names"].tolist() and v["people"].tolist() == first["people"].tolist() and np.array_equal(v["drawn"], first["drawn"])
        assert v["score"].shape[1] == G.SUBSETS + 1 and np.isfinite(v["score"]).all()
    kinds, at = ("F16", "R1", "P1t", "P1", "B16"), [first["names"].astype(str).tolist().index(x) for x in G.NODES.values()]
    value = lambda k, h, x: (graph[k, "T1"][x] + graph[k, "FLAIR"][x]) / 2 if h == "one" else graph[k, h][x]
    out["graph"], out["graph codes"], out["rows"] = {}, {}, {}
    for s, h in {"both scans": "both", "one scan": "one"}.items():
        for k, r in (("R1", "P1t"), ("F16", "R1"), ("F16", "P1t"), ("R1", "P1"), ("F16", "B16")):
            d = value(k, h, "picks").mean(0) - value(r, h, "picks").mean(0)
            out["graph"][f"{k}; {r}; {s}"] = {**G.versus(value(k, h, "score"), value(r, h, "score")), "picks": [float(d.mean()), float((d > 0).mean())]}
        for k in kinds + (("true", SHUFFLED, "A") if h == "both" else ()):
            x = value(k, h, "score")
            linked = value(k, h, "linked").mean(0)
            out["graph codes"][f"{k}; {s}"] = {"score": G.ends(x.mean(0)), "runs": x[:, 0].tolist(), "found": float(value(k, h, "hits").mean()), "false": float(value(k, h, "false").mean()),
                                              "link found": {n: float(sum(linked[q][i][i] for q in (0, 1)) / first["drawn"][:, i].sum()) for i, n in enumerate(G.NODES)}, "read": dict(zip(G.NODES, value(k, h, "r2")[:, at].mean(0).tolist()))}
            out["rows"][f"{k}; {s}"] = x.tolist()
    out["people"] = first["people"].tolist()
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def word(v):
    """The approved bias rule: v is the rival's bias minus the first code's, with its interval."""
    d, lo, hi = v["delta"]
    if d >= LINE and lo > 0:
        return "real difference: less bias"
    if d <= -LINE and hi < 0:
        return "real difference: more bias"
    return "no difference that counts" if -LINE < lo and hi < LINE else "cannot tell"


def word_graph(v):
    return {"better graph": "real difference: better graph", "worse graph": "real difference: worse graph"}.get(v["word"], "no clear difference")


def gates(d):
    c = d["control"]
    return {"saved numbers repeat": all(v <= SAME for v in d["gate"].values()), "shuffled regions leave the bias": all(abs(c[h] - c["nothing adjusted"]) <= CONTROL for h in ("side", "T1")),
            "shuffled regions give no graph": d["graph codes"][f"{SHUFFLED}; both scans"]["score"][0] <= FLOOR}


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    ok = gates(d)
    lines = ["GATES", "  largest distance to the saved numbers: " + ", ".join(f"{k} {v:.1e}" for k, v in d["gate"].items()), "  control, bias: " + ", ".join(f"{k} {v:.3f}" for k, v in d["control"].items())]
    lines += [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    if not all(ok.values()):
        lines.append("A GATE FAILS: NOTHING IS READ")
    else:
        lines.append(f"\nBIAS, {d['measures']} measures, gentler: the rival, the regions, rival minus regions (above 0: the regions leave less), over the pairs of runs")
        for s1 in ("one scan", "both scans"):
            for r in ("R1", "P1t"):
                v = d["bias"][f"F16; {r}; {s1}; 84 measures; {M.GENTLE}"]
                lines.append(f"  {s1:10s} against {NAMES[r]:36s} {v['rival'][0]:.3f}, {v['other'][0]:.3f}, {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}, lower in {v['lower in']}: {word(v).upper()}")
        lines.append("\nCAUSAL GRAPH, both scans: the first minus the second, over the nine pairs of runs")
        for k, r in (("R1", "P1t"), ("F16", "R1")):
            v = d["graph"][f"{k}; {r}; both scans"]
            lines.append(f"  {NAMES[k]} minus {NAMES[r]}: {s(v['gap'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}: {word_graph(v).upper()}")
        lines.append("\nSHOWN BESIDE, NO WORD\nOther bias comparisons (the rival minus the first): the rival, the first, the gap, pairs")
        for key, v in d["bias"].items():
            lines.append(f"  {key:75s} {v['rival'][0]:.3f}, {v['other'][0]:.3f}, {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}" + (f", lower in {v['lower in']}" if "lower in" in v else ""))
        lines.append("Each code: bias as now, gentler, (runs, gentler); R2 of the 84 measures")
        for key, v in d["codes"].items():
            lines.append(f"  {key:15s} {f(v['bias']['as now'])}, {f(v['bias'][M.GENTLE])} ({', '.join(f'{x:.3f}' for x in v['runs'])}); {f(v['read'])}")
        lines += ["R2 of the 84 measures, regions minus: " + "; ".join(f"{k} {s(v)}" for k, v in d["read gap"].items()), "Graph gaps; on 200 other picks of measures: mean gap, share ahead"]
        lines += [f"  {k:25s} {s(v['gap'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}; {v['picks'][0]:+.3f}, {v['picks'][1]:.0%}" for k, v in d["graph"].items()]
        lines.append("Graph scores (runs) | links found of 2, false links | link found: " + ", ".join(G.NODES))
        lines += [f"  {k:18s} {f(v['score'])} ({', '.join(f'{x:.3f}' for x in v['runs'])}) | {v['found']:.2f}, {v['false']:.2f} | " + " ".join(f"{x:.2f}" for x in v["link found"].values()) for k, v in d["graph codes"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("files").add_argument("--adni", required=True)
    for cmd in ("bias", "graph"):
        r = sub.add_parser(cmd)
        r.add_argument("out")
        for flag in ("--kind", "--how", "--chunk", "--measures", *B.FLAGS):
            r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--measures", "--adni"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "files": files_cmd, "bias": bias_cmd, "graph": graph_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
