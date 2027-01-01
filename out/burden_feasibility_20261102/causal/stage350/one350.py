"""Stage 350's bias and graph scorer (rules: causal/stage350/NOTES.md, written before this code): ER, W16 and R_stop through stage 339's bias test and
stage 331's graph test, whose code is used unchanged. Nothing is trained. Group results only: no subject ID, no per-person value.

  python one350.py list                                                              # the parts: TEST CODE HOW CHUNK
  python one350.py bias|graph OUT.npz --kind K --how H --chunk I/N --w16 FILE <input flags>
  python one350.py join OUT.json --parts DIR --adni DIR --measures F
  python one350.py rule OUT.json [--out TXT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import codes323 as Q
import graph331 as G
import one339 as O
import pairs328 as P
import score305 as S
import ways323 as M
from check318 import ends, middle

CHUNKS, HOWS = 6, ("T1", "FLAIR", "side")
NAMES = {"E": "ER, 16 regions", "W16": "W16, 16 whole-brain networks", "R": "R_stop, one whole-brain network", "true": "measured values", O.SHUFFLED: "W16, people shuffled"}
PAIRS = (("E", "W16"), ("W16", "R"), ("E", "R"))  # the first against the second
PARTS = ([("bias", k, h, f"{i}/{CHUNKS}") for k in ("W16", "E", "R") for h in HOWS for i in range(CHUNKS)]
         + [("bias", O.SHUFFLED, h, f"{i}/{CHUNKS}") for h in ("side", "T1") for i in range(CHUNKS)]
         + [("graph", k, h, "0/1") for k in ("W16", "E", "R") for h in G.HOWS] + [("graph", "true", "both", "0/1"), ("graph", O.SHUFFLED, "both", "0/1")])
SCANS = {"one scan": "one", "both scans": "side"}


def files(adni, kind, w16):
    if kind in ("W16", "F16"):  # stage 339 asks for F16 where it shuffles its first code; here that is W16
        return {"W16_s0": str(w16)}
    return {f"{kind}_s{s}": str(Path(adni) / (f"stage305/joined/{S.ER}_s{s}.npz" if kind == "E" else S.R_STOP.format(s=s, k=S.R_STOPS[s] // 1000))) for s in S.SEEDS}


def part(a):
    import adni_anchors as A

    def load(adni, kind):
        reps, ids = A.representations(files(adni, kind, a.w16), {}, [], None)
        assert all(r[1] == 512 for r in reps.values()), "another width"
        first = A.representations(files(adni, "R", None), {}, [], None)[1]
        assert all(np.array_equal(x, y) for x, y in zip(ids, first)), "other people, or another order"
        return reps, ids

    O.load = load
    (O.bias_cmd if a.cmd == "bias" else O.graph_cmd)(a)


def saved_part(adni, t, k, h, c):
    """The same part as an earlier stage saved it."""
    if t == "graph":
        return Path(adni) / "stage331/parts" / f"{h}_{k}.npz"
    return Path(adni) / ("stage323/parts" if h == "side" else "stage323c/parts") / f"best_{'both' if h == 'side' else h}_{k}_0_{c.replace('/', 'of')}.npz"


def join(a):
    parts, order = Path(a.parts), F.measures_of(a.measures)
    out = {"gate": {}, "measures": len(order), "mock": a.mock}
    for t, k, h, c in PARTS:
        if k in ("E", "R", "true"):
            keys = ("price", "unread", "bias", "spread") if t == "bias" else ("score", "r2", "hits", "picks")
            x = O.distance(parts / f"{O.name_of(t, k, h, c)}.npz", saved_part(a.adni, t, k, h, c), keys)
            out["gate"][f"{t} {k} {h}"] = max(x, out["gate"].get(f"{t} {k} {h}", 0.0))
    got = {(k, h): Q.load_parts(parts, f"bias_{k}_{h}") for k in ("W16", "E", "R") for h in HOWS} | {(O.SHUFFLED, h): Q.load_parts(parts, f"bias_{O.SHUFFLED}_{h}") for h in ("side", "T1")}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda v, key: np.stack([v[x][key] for x in order], -1)
    price = stack(got["R", "T1"], "price")
    out["gate"]["nothing adjusted"] = max(O.far(stack(v, "price"), price) for v in got.values())
    bias, unread = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("bias", "unread"))
    j, lesion = M.WAYS.index(M.GENTLE), [order.index(B.LESION)]
    out["control"] = {"nothing adjusted": float(price[0].mean()), **{h: float(middle(bias[O.SHUFFLED, h][:, j].mean(-1))[0]) for h in ("side", "T1")}}
    out["bias"] = {}
    for k, r in PAIRS:
        for s, h in SCANS.items():
            for way in (M.GENTLE, "as now"):
                i = M.WAYS.index(way)
                for g, v in (("84 measures", list(range(len(order)))), ("lesion load", lesion)):
                    out["bias"][f"{k}; {r}; {s}; {g}; {way}"] = O.compare(bias[r, h][:, i][..., v].mean(-1), bias[k, h][:, i][..., v].mean(-1))
                out["bias"][f"{k}; {r}; {s}; 84 measures; {way}"]["lower in"] = int((middle(bias[k, h][:, i])[0] < middle(bias[r, h][:, i])[0]).sum())
    out["codes"] = {f"{k}; {s}": {"bias": ends(middle(bias[k, h][:, j].mean(-1))), "runs": bias[k, h][:, j, 0].mean(-1).tolist(), "read": ends(middle(1 - unread[k, h].mean(-1)))}
                    for k in ("E", "W16", "R") for s, h in SCANS.items()}
    graph = {}
    for t, k, h, c in PARTS:
        if t == "graph":
            with np.load(parts / f"{O.name_of(t, k, h, c)}.npz") as d:
                graph[k, h] = {x: d[x] for x in d.files}
    first = graph["true", "both"]
    for v in graph.values():
        assert v["names"].tolist() == first["names"].tolist() and v["people"].tolist() == first["people"].tolist() and np.array_equal(v["drawn"], first["drawn"])
        assert v["score"].shape[1] == G.SUBSETS + 1 and np.isfinite(v["score"]).all()
    value = lambda k, h, x: (graph[k, "T1"][x] + graph[k, "FLAIR"][x]) / 2 if h == "one" else graph[k, h][x]
    scans = {"both scans": "both", "one scan": "one"}
    out["graph"] = {f"{k}; {r}; {s}": G.versus(value(k, h, "score"), value(r, h, "score")) for s, h in scans.items() for k, r in PAIRS}
    out["graph codes"] = {f"{k}; {s}": {"score": G.ends(value(k, h, "score").mean(0)), "runs": value(k, h, "score")[:, 0].tolist(), "found": float(value(k, h, "hits").mean()), "false": float(value(k, h, "false").mean())}
                          for s, h in scans.items() for k in ("E", "W16", "R", *(("true", O.SHUFFLED) if h == "both" else ()))}
    out["people"] = first["people"].tolist()
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


def gates(d):
    c = d["control"]
    return {"ER, R_stop and the measured values repeat the saved numbers": all(v <= O.SAME for v in d["gate"].values()),
            "shuffled people leave the bias": all(abs(c[h] - c["nothing adjusted"]) <= O.CONTROL for h in ("side", "T1")),
            "shuffled people give no graph": d["graph codes"][f"{O.SHUFFLED}; both scans"]["score"][0] <= O.FLOOR}


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    ok = gates(d)
    lines = (["MOCK: a stand-in W16; nothing below says anything about the question"] if d["mock"] else []) + ["GATES, bias and graph; largest distance to the saved numbers " + f"{max(d['gate'].values()):.1e}"]
    lines += [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()] + ["  bias of shuffled people: " + ", ".join(f"{k} {v:.3f}" for k, v in d["control"].items())]
    if not all(ok.values()):
        lines.append("A GATE FAILS: NOTHING IS READ")
    else:
        lines.append(f"\nBIAS LEFT, {d['measures']} measures, gentler: the second minus the first (above 0: the first leaves less)")
        for k, r in PAIRS:
            for scans in SCANS:
                v = d["bias"][f"{k}; {r}; {scans}; 84 measures; {M.GENTLE}"]
                lines.append(f"  {NAMES[k]} against {NAMES[r]}, {scans}: {v['other'][0]:.3f}, {v['rival'][0]:.3f}, {s(v['delta'])}, pairs {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}, lower in {v['lower in']}: {O.word(v).upper()}")
        lines.append("\nCAUSAL GRAPH: the first minus the second")
        for key, v in d["graph"].items():
            k, r, scans = key.split("; ")
            lines.append(f"  {NAMES[k]} minus {NAMES[r]}, {scans}: {s(v['gap'])}, pairs {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}" + (f": {O.word_graph(v).upper()}" if scans == "both scans" else " (no word)"))
        lines.append("\nEach code: bias left, gentler (runs); R2 of the 84 measures")
        lines += [f"  {k}: {f(v['bias'])} ({', '.join(f'{x:.3f}' for x in v['runs'])}); {f(v['read'])}" for k, v in d["codes"].items()]
        lines.append("Each code: graph score (runs); links found of 2, false links")
        lines += [f"  {k}: {f(v['score'])} ({', '.join(f'{x:.3f}' for x in v['runs'])}); {v['found']:.2f}, {v['false']:.2f}" for k, v in d["graph codes"].items()]
        lines.append("No word: the usual adjustment, and lesion load")
        lines += [f"  {k}: {v['other'][0]:.3f}, {v['rival'][0]:.3f}, {s(v['delta'])}" for k, v in d["bias"].items() if not k.endswith(f"84 measures; {M.GENTLE}")]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)
    return int(not all(ok.values()))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for cmd in ("bias", "graph"):
        r = sub.add_parser(cmd)
        r.add_argument("out")
        for flag in ("--kind", "--how", "--chunk", "--measures", "--w16", *B.FLAGS):
            r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    j.add_argument("--mock", action="store_true")
    for flag in ("--parts", "--measures", "--adni"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "list":
        print("\n".join(" ".join(x) for x in PARTS))
        return 0
    if a.cmd == "rule":
        return rule(a.result, a.out)
    {"bias": part, "graph": part, "join": join}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
