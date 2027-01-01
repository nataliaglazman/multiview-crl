"""Stage 344 (rules in causal/stage344/NOTES.md, written before its training): with everything but the scans and the loss alike, is the contrastive model ahead of an equally
trained autoencoder at 2 mm, is its lead larger at 1 mm, and what do 1 mm scans add to each? Stage 328's bias test (ways323.estimate) and stage 331's graph test
(graph331.part_cmd), as stage 339 ran them (one339.py), on more codes. Group results only: no subject ID, no per-person value.

  python fair344.py list                                                              # the parts: TEST CODE HOW CHUNK
  python fair344.py files --adni DIR                                                  # every code file is the named one, at the named step
  python fair344.py bias|graph OUT.npz --kind K --how H --chunk I/N INPUT_FLAGS       # one part
  python fair344.py join OUT.json --parts DIR --adni DIR --measures F
  python fair344.py rule OUT.json [--out TXT]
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
import one339 as N
import pairs328 as P
import ways323 as M

SEEDS, END, UNITS, CHUNKS = ("42", "1", "2"), 20000, 512, 6
BEST = {"42": 14000, "1": 12000, "2": 6000}  # where S stops (stage 333)
TWO, ONE = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{loss}_scanonly_s{s}_step{t:05d}.npz", "adni_n4_192_codebatch_predict0_c512_20k_j3_{loss}5_scanonly_s{s}_step{t}.npz"
SHA = {"S": {"42": "194d3592feae", "1": "67232d4cec30", "2": "2115dd4f7b21"}, "Se": {"42": "8f8d0ba8fc6c", "1": "f0a165c58f89", "2": "e36dc258eb2e"}, "R1e": {"42": "e8bf61fdcb94", "1": "6f381b40e77e", "2": "b732de19d0fd"}}
NEW = ("S", "Se", "Q", "Qt", "Qe", "R1e", "P1e")
SHUFFLED, HOWS = "X", ("T1", "FLAIR", "side")
REPEATS = N.REPEATS
PARTS = (REPEATS + [("bias", k, h, f"{i}/{CHUNKS}") for k in NEW for h in HOWS for i in range(CHUNKS)] + [("bias", SHUFFLED, "side", f"{i}/{CHUNKS}") for i in range(CHUNKS)]
         + [("graph", k, h, "0/1") for k in NEW for h in G.HOWS] + [("graph", SHUFFLED, "both", "0/1")])
# contrastive and autoencoder at 2 mm, then at 1 mm
POINTS = {"end of training": ("Se", "Qe", "R1e", "P1e"), "contrastive's best step": ("S", "Qt", "R1", "P1t")}
MAIN = "end of training"
OWN = {"2 mm": ("Q", "Qt", "Qe"), "1 mm": ("P1", "P1t", "P1e")}  # the autoencoder at its own best step, as long as the contrastive model's best, to the end
LINE, SIGN = {"reading": 0.01, "bias": 0.02, "graph": 0.05}, {"reading": 1, "bias": -1, "graph": 1}
SCANS = {"one scan": "one", "both scans": "side"}
# each question: weights of (contrastive 2 mm, autoencoder 2 mm, contrastive 1 mm, autoencoder 1 mm); above 0 is better for the first named
ASK = {"contrastive's lead at 2 mm": (1, -1, 0, 0), "contrastive's lead at 1 mm": (0, 0, 1, -1), "how much larger its lead is at 1 mm": (-1, 1, 1, -1),
       "what 1 mm adds to contrastive": (-1, 0, 1, 0), "what 1 mm adds to the autoencoder": (0, -1, 0, 1)}
SAME, CONTROL, FLOOR, DRAWS = N.SAME, N.CONTROL, N.FLOOR, 1000


def name_of(test, kind, how, chunk):
    return f"{test}_{kind}_{how}_{chunk.replace('/', 'of')}"


# --- the codes -------------------------------------------------------------------------------------------------------


def files(adni, kind):
    """{run: (file, step)}"""
    adni, out = Path(adni), {}
    for s in SEEDS:
        if kind in ("S", "Se"):
            t = BEST[s] if kind == "S" else END
            out[s] = adni / "stage333/exports" / TWO.format(loss="aeenc", s=s, t=t), t
        elif kind in ("Q", "Qt", "Qe"):
            t = {"Q": json.loads((adni / f"stage344/curves/s{s}.json").read_text())["stop"], "Qt": BEST[s], "Qe": END}[kind]
            out[s] = adni / "stage344/exports" / TWO.format(loss="aerecon", s=s, t=t), t
        elif kind == "R1e":
            out[s] = adni / "stage276/exports" / ONE.format(loss="aeenc", s=s, t="20k"), END
        elif kind == "P1e":
            out[s] = adni / "stage344/exports" / ONE.format(loss="aerecon", s=s, t=END), END
        else:
            raise SystemExit(f"no such code: {kind}")
    return out


def files_cmd(a):
    P.files_cmd(a)
    for kind in NEW:
        for s, (f, step) in files(a.adni, kind).items():
            got = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
            if kind in SHA and got != SHA[kind][s]:
                raise SystemExit(f"{kind}, run {s}: {f.name} is not the checked {SHA[kind][s]}")
            with np.load(f) as d:
                meta = json.loads(str(d["meta"]))
                if int(meta["step"]) != step or d["code_train"].shape[2] != UNITS:
                    raise SystemExit(f"{kind}, run {s}: another step or width")
            print(f"FILE {kind} run {s} step {step} {got}", flush=True)


def load(adni, kind):
    import adni_anchors as A

    reps, ids = A.representations({f"{kind}_s{s}": str(f) for s, (f, _) in files(adni, kind).items()}, {}, [], None)
    assert len(reps) == len(SEEDS) and all(r[1] == UNITS for r in reps.values()), "another width"
    first = P.load(adni, "R1")[1]
    assert all(np.array_equal(x, y) for x, y in zip(ids, first)), "other people, or another order"
    return reps, ids


def codes(adni, kind):
    kind = "Qe" if kind == SHUFFLED else kind
    return load(adni, kind) if kind in NEW else P.load(adni, kind)


# --- the parts -------------------------------------------------------------------------------------------------------


def bias_cmd(a):
    """one339.bias_cmd with these codes."""
    t0 = time.time()
    reps, ids = codes(a.adni, a.kind)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held, (i, n) = rows >= len(ids[0]), (int(x) for x in a.chunk.split("/"))
    want = F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(344).permutation(len(rows)) if a.kind == SHUFFLED else np.arange(len(rows))
    got = [M.estimate(P.columns(r, a.how)[rows][order], y, want, held, seed) for r in reps.values()]
    np.savez(a.out, names=want, labels=list(reps), ways=M.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART bias {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


def graph_cmd(a):
    """graph331.part_cmd; only where the code comes from is new."""
    old = G.load

    def new(b):
        if a.kind in ("true", "A"):
            return old(b)
        reps, ids = codes(b.adni, a.kind)
        return {k: B.block(r, b.how) for k, r in reps.items()}, ids

    G.load = new
    a.code = "X" if a.kind == SHUFFLED else a.kind
    G.part_cmd(a)


# --- the join --------------------------------------------------------------------------------------------------------


AGAIN = np.random.default_rng(344).integers(0, len(SEEDS), (DRAWS, len(SEEDS)))  # the runs drawn again, the same in all four models


def drawn(x):
    """(runs, 1 + resamples of people) -> (1 + draws,): the middle of three runs; in each draw the people and the runs are drawn again."""
    assert x.shape == (len(SEEDS), DRAWS + 1), x.shape
    return np.concatenate([[np.median(x[:, 0])], np.median(x[AGAIN, np.arange(1, DRAWS + 1)[:, None]], axis=1)])


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def ends_graph(x):
    """(runs, 1 + subsets of 80% of the people): the mean of the runs; people as in stage 331 (twice the SD over subsets), runs by their own spread, t by Satterthwaite."""
    from scipy.stats import t

    people, runs = (2 * x[:, 1:].mean(0).std()) ** 2, x[:, 0].var(ddof=1) / len(x)
    df = (people + runs) ** 2 / (runs**2 / (len(x) - 1)) if runs > 0 else np.inf
    d, half = float(x[:, 0].mean()), float(t.ppf(0.975, df) * np.sqrt(people + runs))
    return [d, d - half, d + half]


def join(a):
    parts, adni = Path(a.parts), Path(a.adni)
    order = F.measures_of(a.measures)
    out = {"gate": {}, "measures": len(order)}
    for t, k, h, c in REPEATS:
        new = parts / f"{name_of(t, k, h, c)}.npz"
        old = adni / "stage328/parts" / new.name if t == "bias" else adni / "stage331/parts" / f"{h}_{k}.npz"
        out["gate"][f"{t} {k} {h}"] = N.distance(new, old, ("price", "unread", "bias", "spread") if t == "bias" else ("score", "r2", "hits", "picks"))
    # reading and bias
    got = {(k, h): Q.load_parts(parts, f"bias_{k}_{h}") for k in NEW for h in HOWS} | {(SHUFFLED, "side"): Q.load_parts(parts, f"bias_{SHUFFLED}_side")}
    got |= {(k, h): Q.load_parts(adni / "stage328/parts", f"bias_{k}_{h}") for k in ("R1", "P1", "P1t") for h in HOWS}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda v, key: np.stack([v[x][key] for x in order], -1)
    price = stack(got["R1", "T1"], "price")
    out["gate"]["nothing adjusted"] = max(N.far(stack(v, "price"), price) for v in got.values())
    j = {w: M.WAYS.index(w) for w in ("as now", M.GENTLE)}
    unread, bias = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("unread", "bias"))
    out["control"] = {"nothing adjusted": float(price[0].mean()), "shuffled": float(np.median(bias[SHUFFLED, "side"][:, j[M.GENTLE], 0].mean(-1)))}
    # value[measure of success][code, scans]: (runs, draws, brain measures); "bias" is the gentler adjustment
    value = {"reading": {k: 1 - v for k, v in unread.items()}, "bias": {k: v[:, j[M.GENTLE]] for k, v in bias.items()}, "bias, usual adjustment": {k: v[:, j["as now"]] for k, v in bias.items()}}
    graph = {}
    for k in NEW + (SHUFFLED,):
        for h in G.HOWS if k != SHUFFLED else ("both",):
            with np.load(parts / f"{name_of('graph', k, h, '0/1')}.npz") as d:
                graph[k, h] = {x: d[x] for x in d.files}
    for k in ("R1", "P1", "P1t"):
        for h in G.HOWS:
            with np.load(adni / "stage339/parts" / f"{name_of('graph', k, h, '0/1')}.npz") as d:
                graph[k, h] = {x: d[x] for x in d.files}
    with np.load(parts / f"{name_of('graph', 'true', 'both', '0/1')}.npz") as d:
        first = {x: d[x] for x in d.files}
    for v in graph.values():
        assert v["names"].tolist() == first["names"].tolist() and v["people"].tolist() == first["people"].tolist() and np.array_equal(v["drawn"], first["drawn"])
        assert v["score"].shape[1] == G.SUBSETS + 1 and np.isfinite(v["score"]).all()
    pair = lambda k, h, x: (graph[k, "T1"][x] + graph[k, "FLAIR"][x]) / 2 if h == "one" else graph[k, "both"][x]
    out["control"]["shuffled graph"] = float(graph[SHUFFLED, "both"]["score"][:, 0].mean())
    out["control"]["true graph"] = float(first["score"][:, 0].mean())
    # the questions
    out["answers"], out["codes"], out["picks"] = {}, {}, {}
    for point, kinds in POINTS.items():
        for scans, h in SCANS.items():
            for what, w in ASK.items():
                for y in ("reading", "bias", "bias, usual adjustment"):
                    s = SIGN[y.split(",")[0]]
                    gap = s * sum(c * drawn(value[y][k, h].mean(-1)) for c, k in zip(w, kinds) if c)
                    out["answers"][f"{point}; {scans}; {y}; {what}"] = ends(gap)
                x = sum(c * pair(k, h, "score") for c, k in zip(w, kinds) if c)
                out["answers"][f"{point}; {scans}; graph; {what}"] = ends_graph(x)
                p = sum(c * pair(k, h, "picks").mean(0) for c, k in zip(w, kinds) if c)
                out["picks"][f"{point}; {scans}; {what}"] = [float(p.mean()), float((p > 0).mean())]
    for k in NEW + ("R1", "P1", "P1t"):
        for scans, h in SCANS.items():
            r = {y: {"value": float(np.median(value[y][k, h][:, 0].mean(-1))), "runs": value[y][k, h][:, 0].mean(-1).tolist()} for y in value}
            r["graph"] = {"value": float(pair(k, h, "score")[:, 0].mean()), "runs": pair(k, h, "score")[:, 0].tolist(), "found": float(pair(k, h, "hits").mean()), "false": float(pair(k, h, "false").mean())}
            out["codes"][f"{k}; {scans}"] = r
    # each brain measure, at the end of training, for the described breakdown
    out["order"] = order
    out["each"] = {f"{k}; {s}; {y}": np.median(value[y][k, h][:, 0], 0).tolist() for k in POINTS[MAIN] for s, h in SCANS.items() for y in ("reading", "bias")}
    out["people"] = first["people"].tolist()
    out["curves"] = {s: json.loads((adni / f"stage344/curves/s{s}.json").read_text()) for s in SEEDS}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def word(v, line):
    d, lo, hi = v
    if abs(d) >= line and (lo > 0 or hi < 0):
        return "REAL, better" if d > 0 else "REAL, worse"
    return "NO DIFFERENCE THAT COUNTS" if -line < lo and hi < line else "CANNOT TELL"


def gates(d):
    c = d["control"]
    return {"saved numbers repeat": all(v <= SAME for v in d["gate"].values()), "shuffled people leave the bias": abs(c["shuffled"] - c["nothing adjusted"]) <= CONTROL,
            "shuffled people give no graph": c["shuffled graph"] <= FLOOR,
            "each new run learned": all(v["training"]["last"] <= v["training"]["first"] / 2 and v["lowest"] <= 0.364 for v in d["curves"].values())}


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    ok = gates(d)
    lines = ["GATES", "  largest distance to the saved numbers: " + ", ".join(f"{k} {v:.1e}" for k, v in d["gate"].items()), "  control: " + ", ".join(f"{k} {v:.3f}" for k, v in d["control"].items())]
    lines += [f"  new run {s}: rebuild loss in training {v['training']['first']:.3f} -> {v['training']['last']:.3f}, held out lowest {v['lowest']:.3f} at step {v['stop']}, held-out matching loss before training {v['start'][0]:.4f} (partner {v['start'][1]:.4f})"
              for s, v in d["curves"].items()]
    lines += [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    if not all(ok.values()):
        lines.append("A GATE FAILS: NOTHING IS READ")
    else:
        for point in POINTS:
            lines.append(f"\nAT THE {point.upper()}" + (" (the answer)" if point == MAIN else " (beside it)"))
            for what in ASK:
                lines.append(f" {what} (above 0: better)")
                for y in LINE:
                    for scans in SCANS:
                        v = d["answers"][f"{point}; {scans}; {y}; {what}"]
                        lines.append(f"    {y:8s} {scans:10s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]  {word(v, LINE[y])}")
        lines.append("\nSHOWN BESIDE, NO WORD\nEach code: reading, bias (gentler), bias (usual), graph; the three runs; links found of 2, false links")
        for k, v in d["codes"].items():
            lines.append(f"  {k:16s} " + "; ".join(f"{v[y]['value']:.3f} ({', '.join(f'{x:.3f}' for x in v[y]['runs'])})" for y in ("reading", "bias", "bias, usual adjustment", "graph")) + f"; {v['graph']['found']:.2f}, {v['graph']['false']:.2f}")
        lines.append("The autoencoder's training length (own best step, as long as the contrastive model's best, to the end): reading, bias, graph")
        for size, kinds in OWN.items():
            for scans in SCANS:
                lines.append(f"  {size}, {scans}: " + "; ".join(" ".join(f"{d['codes'][f'{k}; {scans}'][y]['value']:.3f}" for k in kinds) for y in ("reading", "bias", "graph")))
        lines.append("Usual adjustment, bias")
        lines += [f"  {k:85s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in d["answers"].items() if "usual" in k]
        lines.append("Graph on 200 other picks of measures: mean gap, share above 0")
        lines += [f"  {k:85s} {v[0]:+.3f}, {v[1]:.0%}" for k, v in d["picks"].items()]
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
