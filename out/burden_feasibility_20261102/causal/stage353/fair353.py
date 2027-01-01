"""Stage 353 (rules in causal/stage353/NOTES.md, written before its training): is the contrastive model still ahead of a tuned autoencoder trained up to twice as long? Stage 344's bias and
graph parts (fair344.bias_cmd, graph_cmd) on the new codes; the contrastive model (Se) and stage 344's autoencoder (Qe) come from stage 344's saved parts. Group results only.

  python fair353.py list                                                              # the parts: TEST CODE HOW CHUNK
  python fair353.py files --adni DIR                                                  # every code file holds the named step and people
  python fair353.py bias|graph OUT.npz --kind K --how H --chunk I/N INPUT_FLAGS       # one part
  python fair353.py join OUT.json --parts DIR --adni DIR --measures F
  python fair353.py rule OUT.json [--out TXT]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import codes323 as Q
import fair344 as O
import graph331 as G
import one339 as N
import pairs328 as P
import ways323 as M

SEEDS, HOWS, CHUNKS, SHUFFLED = O.SEEDS, O.HOWS, O.CHUNKS, O.SHUFFLED
STEPS = {"T40": 40000, "T30": 30000, "T20": 20000}
NEW, OLD = tuple(STEPS), ("Se", "Qe")
PARTS = (O.REPEATS + [("bias", k, h, f"{i}/{CHUNKS}") for k in NEW for h in HOWS for i in range(CHUNKS)] + [("bias", SHUFFLED, "side", f"{i}/{CHUNKS}") for i in range(CHUNKS)]
         + [("graph", k, h, "0/1") for k in NEW for h in G.HOWS] + [("graph", SHUFFLED, "both", "0/1")])
# each row: first named minus second; above 0 is better for the first
ASK = {"contrastive's lead over the tuned autoencoder": ("Se", "T40"), "what the tuning added": ("T40", "Qe"), "contrastive's lead, autoencoder at 30,000": ("Se", "T30"),
       "contrastive's lead, autoencoder at 20,000": ("Se", "T20"), "contrastive's lead over stage 344's autoencoder": ("Se", "Qe")}
MAIN, SECOND, BEFORE = list(ASK)[0], list(ASK)[1], list(ASK)[4]
AT = {40000: MAIN, 30000: list(ASK)[2], 20000: list(ASK)[3]}
SAME = 1e-9  # stage 344's own answer, counted again here
NAMES = {"Se": "contrastive, 20,000", "Qe": "autoencoder of stage 344, 20,000", "T40": "tuned autoencoder, 40,000", "T30": "tuned autoencoder, 30,000", "T20": "tuned autoencoder, 20,000"}


def files(adni, kind):
    """{run: (file, step)}"""
    if kind not in NEW:
        raise SystemExit(f"no such code: {kind}")
    return {s: (Path(adni) / f"stage353/exports/final_s{s}_{STEPS[kind]}.npz", STEPS[kind]) for s in SEEDS}


def codes(adni, kind):
    kind = "T40" if kind == SHUFFLED else kind
    return O.load(adni, kind) if kind in NEW else P.load(adni, kind)


O.files, O.codes = files, codes  # stage 344's part commands, on these codes


def files_cmd(a):
    P.files_cmd(a)
    for kind in NEW:
        for s, (f, step) in files(a.adni, kind).items():
            with np.load(f) as d:
                meta = json.loads(str(d["meta"]))
                if int(meta["step"]) != step or d["code_train"].shape[2] != O.UNITS or f"_40k_j1p5_aerecon_scanonly_s{s}_step" not in meta["run"]:
                    raise SystemExit(f"{kind}, run {s}: another step, width or run")
            print(f"FILE {kind} run {s} step {step} {hashlib.sha256(f.read_bytes()).hexdigest()[:12]}", flush=True)


# --- the join --------------------------------------------------------------------------------------------------------


def loaded(folder, name):
    with np.load(folder / f"{name}.npz") as d:
        return {x: d[x] for x in d.files}


def join(a):
    parts, adni = Path(a.parts), Path(a.adni)
    before = adni / "stage344/parts"
    order, out = F.measures_of(a.measures), {"gate": {}}
    out["measures"] = len(order)
    for t, k, h, c in O.REPEATS:
        new = parts / f"{O.name_of(t, k, h, c)}.npz"
        old = adni / "stage328/parts" / new.name if t == "bias" else adni / "stage331/parts" / f"{h}_{k}.npz"
        out["gate"][f"{t} {k} {h}"] = N.distance(new, old, ("price", "unread", "bias", "spread") if t == "bias" else ("score", "r2", "hits", "picks"))
    got = {(k, h): Q.load_parts(parts if k in NEW else before, f"bias_{k}_{h}") for k in NEW + OLD for h in HOWS} | {(SHUFFLED, "side"): Q.load_parts(parts, f"bias_{SHUFFLED}_side")}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda v, key: np.stack([v[x][key] for x in order], -1)
    price = stack(got["Se", "T1"], "price")
    out["gate"]["nothing adjusted"] = max(N.far(stack(v, "price"), price) for v in got.values())
    j = {w: M.WAYS.index(w) for w in ("as now", M.GENTLE)}
    unread, bias = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("unread", "bias"))
    out["control"] = {"nothing adjusted": float(price[0].mean()), "shuffled": float(np.median(bias[SHUFFLED, "side"][:, j[M.GENTLE], 0].mean(-1)))}
    value = {"reading": {k: 1 - v for k, v in unread.items()}, "bias": {k: v[:, j[M.GENTLE]] for k, v in bias.items()}, "bias, usual adjustment": {k: v[:, j["as now"]] for k, v in bias.items()}}
    graph = {(k, h): loaded(parts if k in NEW else before, O.name_of("graph", k, h, "0/1")) for k in NEW + OLD for h in G.HOWS}
    graph[SHUFFLED, "both"] = loaded(parts, O.name_of("graph", SHUFFLED, "both", "0/1"))
    first = loaded(parts, O.name_of("graph", "true", "both", "0/1"))
    for v in graph.values():
        assert v["names"].tolist() == first["names"].tolist() and v["people"].tolist() == first["people"].tolist() and np.array_equal(v["drawn"], first["drawn"])
        assert v["score"].shape[1] == G.SUBSETS + 1 and np.isfinite(v["score"]).all()
    pair = lambda k, h, x: (graph[k, "T1"][x] + graph[k, "FLAIR"][x]) / 2 if h == "one" else graph[k, "both"][x]
    out["control"]["shuffled graph"], out["control"]["true graph"] = float(graph[SHUFFLED, "both"]["score"][:, 0].mean()), float(first["score"][:, 0].mean())
    out["answers"], out["codes"], out["picks"] = {}, {}, {}
    for scans, h in O.SCANS.items():
        for what, (p, q) in ASK.items():
            for y in value:
                s = O.SIGN[y.split(",")[0]]
                out["answers"][f"{scans}; {y}; {what}"] = O.ends(s * (O.drawn(value[y][p, h].mean(-1)) - O.drawn(value[y][q, h].mean(-1))))
            out["answers"][f"{scans}; graph; {what}"] = O.ends_graph(pair(p, h, "score") - pair(q, h, "score"))
            d = pair(p, h, "picks").mean(0) - pair(q, h, "picks").mean(0)
            out["picks"][f"{scans}; {what}"] = [float(d.mean()), float((d > 0).mean())]
        for k in NEW + OLD:
            r = {y: {"value": float(np.median(value[y][k, h][:, 0].mean(-1))), "runs": value[y][k, h][:, 0].mean(-1).tolist()} for y in value}
            r["graph"] = {"value": float(pair(k, h, "score")[:, 0].mean()), "runs": pair(k, h, "score")[:, 0].tolist(), "found": float(pair(k, h, "hits").mean()), "false": float(pair(k, h, "false").mean())}
            out["codes"][f"{k}; {scans}"] = r
    # stage 344's own answer, counted here from the same saved parts
    old = json.loads((adni / "stage344/result.json").read_text())["answers"]
    out["gate"]["stage 344's answer"] = max(abs(x - z) for scans in O.SCANS for y in (*value, "graph")
                                           for x, z in zip(out["answers"][f"{scans}; {y}; {BEFORE}"], old[f"end of training; {scans}; {y}; contrastive's lead at 2 mm"]))
    out["order"], out["people"] = order, first["people"].tolist()
    out["each"] = {f"{k}; {s}; {y}": np.median(value[y][k, h][:, 0], 0).tolist() for k in NEW + OLD for s, h in O.SCANS.items() for y in ("reading", "bias")}
    out["curves"] = {s: json.loads((adni / f"stage353/curves/final_s{s}.json").read_text()) for s in SEEDS}
    choice = json.loads((adni / "stage353/choice.json").read_text())
    out["tuning"] = {k: choice[k] for k in ("choice", "score", "scans", "people")}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def gates(d):
    c, g = d["control"], dict(d["gate"])
    own = g.pop("stage 344's answer")
    return {"saved numbers repeat": all(v <= O.SAME for v in g.values()), "stage 344's answer repeats": own <= SAME,
            "shuffled people leave the bias": abs(c["shuffled"] - c["nothing adjusted"]) <= O.CONTROL, "shuffled people give no graph": c["shuffled graph"] <= O.FLOOR,
            "each run's training loss halves": all(v["training"]["last"] <= v["training"]["first"] / 2 for v in d["curves"].values()),
            "each run starts as stage 344's autoencoder": all(abs(v["start"][0] - v["start"][1]) <= 0.002 for v in d["curves"].values()),
            "each run is the chosen set-up": all(v["arm"] == d["tuning"]["choice"] for v in d["curves"].values())}


def kindest(d, scans, y):
    """The step at which the contrastive model leads the tuned autoencoder least, and that lead."""
    t = min(AT, key=lambda t: d["answers"][f"{scans}; {y}; {AT[t]}"][0])
    return t, d["answers"][f"{scans}; {y}; {AT[t]}"]


def verdict(d, scans, y):
    """(word at 40,000, step kindest to the autoencoder, its lead, its word, robust or not)"""
    w = O.word(d["answers"][f"{scans}; {y}; {MAIN}"], O.LINE[y])
    t, v = kindest(d, scans, y)
    u = O.word(v, O.LINE[y])
    note = "" if w != "REAL, better" else "ROBUST" if u == "REAL, better" else "NOT ROBUST"
    return w, t, v, u, note


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    ok, f = gates(d), lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    t = d["tuning"]
    lines = [f"TUNING ({t['people'][1]} left-out training people): " + "; ".join(f"{k} one scan {t['scans'][k]['one scan']:.4f}, both {t['scans'][k]['both scans']:.4f}, mean {t['score'][k]:.4f}" for k in sorted(t["score"])) + f". CHOSEN {t['choice']}",
             "GATES", "  distances: " + ", ".join(f"{k} {v:.1e}" for k, v in d["gate"].items()), "  control: " + ", ".join(f"{k} {v:.3f}" for k, v in d["control"].items())]
    lines += [f"  run {s}: rebuild loss in training {v['training']['first']:.3f} -> {v['training']['last']:.3f}; held out " + ", ".join(f"{int(k) // 1000}k {v['curve'][k]:.3f}" for k in sorted(v["curve"], key=int) if int(k) % 10000 == 0) for s, v in d["curves"].items()]
    lines += [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    if not all(ok.values()):
        lines.append("A GATE FAILS: NOTHING IS READ")
    else:
        lines.append("\nMAIN: the contrastive model (step 20,000) minus the tuned autoencoder at 40,000 (above 0: contrastive better); then the generous check")
        for y in O.LINE:
            for scans in O.SCANS:
                w, at, v, u, note = verdict(d, scans, y)
                lines.append(f"  {y:8s} {scans:10s} {f(d['answers'][f'{scans}; {y}; {MAIN}'])}  {w}; kindest step {at}: {f(v)}  {u}" + (f"; {note}" if note else ""))
        for what in list(ASK)[1:]:
            p, q = ASK[what]
            lines.append(f"\n{'SECOND' if what == SECOND else 'BESIDE'}: {what} ({NAMES[p]} minus {NAMES[q]})")
            for y in O.LINE:
                for scans in O.SCANS:
                    v = d["answers"][f"{scans}; {y}; {what}"]
                    lines.append(f"  {y:8s} {scans:10s} {f(v)}  {O.word(v, O.LINE[y])}")
        lines.append("\nSHOWN BESIDE, NO WORD\nEach code: reading, bias (gentler), bias (usual), graph; the three runs; links found of 2, false links")
        for k, v in d["codes"].items():
            lines.append(f"  {k:16s} " + "; ".join(f"{v[y]['value']:.3f} ({', '.join(f'{x:.3f}' for x in v[y]['runs'])})" for y in ("reading", "bias", "bias, usual adjustment", "graph")) + f"; {v['graph']['found']:.2f}, {v['graph']['false']:.2f}")
        lines.append("Usual adjustment, bias")
        lines += [f"  {k:85s} {f(v)}" for k, v in d["answers"].items() if "usual" in k]
        lines.append("Graph on 200 other picks of measures: mean gap, share above 0")
        lines += [f"  {k:75s} {v[0]:+.3f}, {v[1]:.0%}" for k, v in d["picks"].items()]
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
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "files": files_cmd, "bias": O.bias_cmd, "graph": O.graph_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
