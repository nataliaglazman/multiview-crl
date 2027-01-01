"""Stage 352, part 2 (rules in NOTES.md, written before this code): do regions help an autoencoder, and does the loss still matter on regions? One copy (seed 42) of four 1 mm
codes. Stage 339's tests, unchanged: stage 328's bias and reading of 84 measures (ways323.estimate) and stage 331's graph (graph331.part_cmd). Only the region autoencoder is
scored here; the other three codes' numbers are the saved ones. Group results only: no subject ID, no per-person value.

  python one352.py list                                                        # the parts: TEST CODE HOW CHUNK
  python one352.py regions --adni DIR                                          # cluster: the 16 regions' codes side by side, one file a reading step
  python one352.py bias|graph OUT.npz --kind K --how H --chunk I/N INPUT_FLAGS # cluster: one part
  python one352.py join OUT.json --parts DIR --adni DIR --measures F           # cluster
  python one352.py rule OUT.json [--out TXT]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import graph331 as G
import one339 as N
import pairs328 as P
import ways323 as M

SEED, UNITS, REGIONS, END, CHUNKS = "42", 32, tuple(f"g{i:02d}" for i in range(16)), 20000, 6
RUN = "adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aerecon_scanonly_s42"
NEW = {"Ap": "partner", "Ao": "own", "Ae": None}  # the region autoencoder at its partner's step, at its own best step, at step 20,000
SHUFFLED, HOWS = "XA", ("T1", "FLAIR", "side")
REPEATS = [("bias", "R1", "side", "0/6"), ("bias", "P1t", "T1", "0/6"), ("bias", "F16", "side", "0/6"), ("graph", "true", "both", "0/1"), ("graph", "F16", "both", "0/1")]
PARTS = (REPEATS + [("bias", k, h, f"{i}/{CHUNKS}") for k in NEW for h in HOWS for i in range(CHUNKS)] + [("bias", SHUFFLED, h, f"{i}/{CHUNKS}") for h in ("side", "T1") for i in range(CHUNKS)]
         + [("graph", k, h, "0/1") for k in NEW for h in G.HOWS] + [("graph", SHUFFLED, "both", "0/1")])
# reading step: (region autoencoder, whole-brain autoencoder); the contrastive codes stay at their own stops
STEPS = {"partner's step": ("Ap", "P1t"), "own best step": ("Ao", "P1"), "step 20,000": ("Ae", "P1e")}
MAIN = "partner's step"
SAVED = {"F16": "stage339", "R1": "stage328", "P1t": "stage328", "P1": "stage328", "P1e": "stage344"}  # who saved a code's bias parts
SAVED_GRAPH = {"F16": "stage339", "R1": "stage339", "P1t": "stage339", "P1": "stage339", "P1e": "stage344"}
SCANS = {"one scan": "one", "both scans": "side"}
SIGN, LINE = {"bias": -1, "reading": 1, "graph": 1}, {"bias": 0.02, "reading": 0.02, "graph": 0.05}
# weights of (region AE, whole AE, region contrastive, whole contrastive); above 0: better for what is asked
ASK = {"(a) regions help an autoencoder": (1, -1, 0, 0), "(b) contrastive is better on regions": (-1, 0, 1, 0), "(c) regions help contrastive more than an autoencoder": (-1, 1, 1, -1)}
BESIDE = {"regions help contrastive": (0, 0, 1, -1), "contrastive is better on the whole brain": (0, -1, 0, 1)}
SAME, CONTROL, FLOOR, LATE = 1e-6, 0.02, 0.10, 8
NAMES = {"Ap": "region autoencoder, partner's step", "Ao": "region autoencoder, own best step", "Ae": "region autoencoder, step 20,000", "F16": "region contrastive",
         "R1": "whole-brain contrastive", "P1t": "whole-brain autoencoder, partner's step", "P1": "whole-brain autoencoder, own best step", "P1e": "whole-brain autoencoder, step 20,000"}


def name_of(test, kind, how, chunk):
    return f"{test}_{kind}_{how}_{chunk.replace('/', 'of')}"


# --- the codes -------------------------------------------------------------------------------------------------------


def curves(adni):
    out = {g: json.loads((Path(adni) / f"stage352/curves/{g}_s{SEED}.json").read_text()) for g in REGIONS}
    assert all(c["region"] == g and c["seed"] == int(SEED) and set(c["curve"]) == {str(k) for k in range(0, END + 1, 2000)} for g, c in out.items()), "a run's curve is not whole"
    return out


def regions_cmd(a):
    """Stage 330's join (score330.joined): the regions side by side, each holding the reference's people in its order."""
    import score305 as R

    adni, stops = Path(a.adni), curves(a.adni)
    ids = R.export_of(adni / R.R_STOP.format(s=42, k=R.R_STOPS[42] // 1000))[1]
    folder = adni / "stage352/joined"
    folder.mkdir(parents=True, exist_ok=True)
    for kind, which in NEW.items():
        parts = []
        for g in REGIONS:
            step = stops[g][which] if which else END
            path = adni / "stage352/exports" / f"{RUN.format(g=g)}_step{step:05d}.npz"
            code, theirs, meta = R.export_of(path)
            if int(meta["step"]) != step or f"_F16_{g}_" not in meta["run"] or "aerecon" not in meta["run"] or code["train"].shape[2] != UNITS or not meta["bank"].endswith("bank_n4_192"):
                raise SystemExit(f"{path.name} records step {meta['step']}, run {meta['run']}, {code['train'].shape[2]} units, {meta['bank']}")
            parts.append((path.name, code, theirs))
        code = R.side_by_side(parts, ids)
        R.save(folder, f"{kind}_s{SEED}.new", code, ids, {"parts": [UNITS] * len(REGIONS), "steps": [stops[g][which] if which else END for g in REGIONS]})
        os.replace(folder / f"{kind}_s{SEED}.new.npz", folder / f"{kind}_s{SEED}.npz")
        print(f"REGIONS {kind}: 16 regions, {code['train'].shape[2]} numbers a scan", flush=True)


def codes(adni, kind):
    if kind not in NEW and kind != SHUFFLED:
        return N.load(adni, kind)
    import adni_anchors as A

    kind = "Ap" if kind == SHUFFLED else kind
    reps, ids = A.representations({f"{kind}_s{SEED}": str(Path(adni) / f"stage352/joined/{kind}_s{SEED}.npz")}, {}, [], None)
    assert all(r[1] == UNITS * len(REGIONS) for r in reps.values()), "another width"
    first = P.load(adni, "R1")[1]
    assert all(np.array_equal(x, y) for x, y in zip(ids, first)), "other people, or another order"
    return reps, ids


# --- the parts (one339's, with these codes) ----------------------------------------------------------------------------


def bias_cmd(a):
    t0 = time.time()
    reps, ids = codes(a.adni, a.kind)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held, (i, n) = rows >= len(ids[0]), (int(x) for x in a.chunk.split("/"))
    want = F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(352).permutation(len(rows)) if a.kind == SHUFFLED else np.arange(len(rows))
    got = [M.estimate(P.columns(r, a.how)[rows][order], y, want, held, seed) for r in reps.values()]
    np.savez(a.out, names=want, labels=list(reps), ways=M.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART bias {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


def graph_cmd(a):
    old = G.load

    def new(b):
        if a.kind == "true":
            return old(b)
        reps, ids = codes(b.adni, a.kind)
        return {k: B.block(r, b.how) for k, r in reps.items()}, ids

    G.load = new
    a.code = "X" if a.kind == SHUFFLED else a.kind
    G.part_cmd(a)


# --- the join --------------------------------------------------------------------------------------------------------


def row_of(d, kind):
    """The place of this kind's seed 42 in a part's list of runs."""
    labels = [str(x) for x in d["labels"]]
    hit = [i for i, x in enumerate(labels) if x == f"{kind}_s{SEED}"]
    assert len(hit) == 1, (kind, labels)
    return hit[0]


def load_bias(folder, kind, how, order):
    """price (1001,), bias (1001,), read (1001,): seed 42, gentler adjustment, averages over the measures; the measures' own rows too."""
    got = {}
    for i in range(CHUNKS):
        with np.load(Path(folder) / f"{name_of('bias', kind, how, f'{i}/{CHUNKS}')}.npz") as d:
            r, j = row_of(d, "Ap" if kind == SHUFFLED else kind), [str(x) for x in d["ways"]].index(M.GENTLE)
            for m, x in enumerate(d["names"].astype(str)):
                assert x not in got
                got[x] = d["price"][:, m], d["bias"][r, j, :, m], 1 - d["unread"][r, :, m]
    assert set(got) == set(order), (kind, how, "another set of measures")
    return tuple(np.stack([got[x][k] for x in order], -1) for k in range(3))


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def join(a):
    parts, adni, order = Path(a.parts), Path(a.adni), F.measures_of(a.measures)
    out = {"gate": {}, "measures": len(order), "curves": curves(adni)}
    for t, k, h, c in REPEATS:
        new = parts / f"{name_of(t, k, h, c)}.npz"
        old = adni / ("stage331/parts/both_true.npz" if k == "true" else f"{(SAVED if t == 'bias' else SAVED_GRAPH)[k]}/parts/{new.name}")
        out["gate"][f"{t} {k} {h}"] = N.distance(new, old, ("price", "unread", "bias", "spread") if t == "bias" else ("score", "r2", "hits", "picks"))
    value = {}  # (measure, scans, code) -> (1 + resamples,)
    price = None
    for k in (*NEW, *SAVED):
        rows = {h: load_bias(parts if k in NEW else adni / SAVED[k] / "parts", k, h, order) for h in HOWS}
        rows["one"] = tuple((rows["T1"][i] + rows["FLAIR"][i]) / 2 for i in range(3))
        price = rows["T1"][0] if price is None else price
        out["gate"]["nothing adjusted"] = max(out["gate"].get("nothing adjusted", 0.0), *(N.far(r[0], price) for r in rows.values()))
        for s, h in SCANS.items():
            value["bias", s, k], value["reading", s, k] = rows[h][1].mean(-1), rows[h][2].mean(-1)
    out["control"] = {"nothing adjusted": float(price[0].mean()), **{h: float(load_bias(parts, SHUFFLED, h, order)[1][0].mean()) for h in ("side", "T1")}}
    first = None
    for k in (*NEW, *SAVED_GRAPH, SHUFFLED):
        got = {}
        for h in ("both",) if k == SHUFFLED else G.HOWS:
            with np.load((parts if k in NEW or k == SHUFFLED else adni / SAVED_GRAPH[k] / "parts") / f"{name_of('graph', k, h, '0/1')}.npz") as d:
                first = first or (d["names"].tolist(), d["people"].tolist(), d["drawn"].tolist())
                assert first == (d["names"].tolist(), d["people"].tolist(), d["drawn"].tolist()) and d["score"].shape[1] == G.SUBSETS + 1, (k, "another table")
                got[h] = d["score"][row_of(d, "Ap" if k == SHUFFLED else k)]
        if k == SHUFFLED:
            out["control"]["graph"] = float(got["both"][0])
        else:
            value["graph", "both scans", k], value["graph", "one scan", k] = got["both"], (got["T1"] + got["FLAIR"]) / 2
    interval = lambda y, x: G.ends(x) if y == "graph" else ends(x)
    out["codes"] = {f"{y}; {s}; {k}": interval(y, x) for (y, s, k), x in value.items()}
    out["answers"] = {}
    for step, (region, whole) in STEPS.items():
        for y in SIGN:
            for s in SCANS:
                x = [value[y, s, k] for k in (region, whole, "F16", "R1")]
                for ask, w in {**ASK, **BESIDE}.items():
                    out["answers"][f"{step}; {y}; {s}; {ask}"] = interval(y, SIGN[y] * sum(c * v for c, v in zip(w, x)))
    out["people"] = first[1]
    Path(a.out).write_text(json.dumps(out))
    print("JOINED", out["gate"], flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def word(v, line):
    d, lo, hi = v
    if d >= line and lo > 0:
        return "COUNTS"
    if d <= -line and hi < 0:
        return "COUNTS, THE OTHER WAY"
    return "NO DIFFERENCE" if -line < lo and hi < line else "UNCLEAR"


def together(words):
    return words[0] if len(set(words)) == 1 else "THE STEPS DISAGREE: NO CLAIM (" + ", ".join(w.lower() for w in words) + ")"


def gates(d):
    c = d["control"]
    return {"saved numbers repeat": all(v <= SAME for v in d["gate"].values()), "shuffled code leaves the bias": all(abs(c[h] - c["nothing adjusted"]) <= CONTROL for h in ("side", "T1")),
            "shuffled code gives no graph": c["graph"] <= FLOOR,
            "every run is its partner but for the loss, from the same start": len(d["curves"]) == len(REGIONS) and all(abs(v["start"][0] - v["start"][1]) <= 0.002 for v in d["curves"].values())}


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    ok = gates(d)
    lines = ["GATES", "  largest distance to the saved numbers: " + ", ".join(f"{k} {v:.1e}" for k, v in d["gate"].items()), "  control: " + ", ".join(f"{k} {v:.3f}" for k, v in d["control"].items())]
    lines += [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    if not all(ok.values()):
        lines.append("A GATE FAILS: NOTHING IS READ")
    else:
        late = sum(c["own"] == END for c in d["curves"].values())
        lines.append(f"\nTRAINING of the 16 region autoencoders: still improving at step 20,000 in {late}" + (": MORE THAN HALF, ITS NUMBERS ARE A LOWER BOUND" if late > LATE else ""))
        lines += [f"  {g}: held-out rebuilding error {c['curve']['0']:.3f} at the start, {c['lowest']:.3f} at its best (step {c['own']}), {c['curve'][str(END)]:.3f} at 20,000; partner's step {c['partner']}" for g, c in d["curves"].items()]
        for title, scans in (("MAIN: BIAS LEFT, 84 measures, gentler adjustment", [("bias", x) for x in SCANS]), ("BESIDE IT: reading (R2 of the same measures) and causal graph", [("reading", x) for x in SCANS] + [("graph", "both scans")]),
                             ("Shown only: the graph with one scan", [("graph", "one scan")])):
            lines.append(f"\n{title}. Above 0: yes")
            for ask in ASK:
                lines.append(f"  {ask}")
                for y, x in scans:
                    v = [d["answers"][f"{step}; {y}; {x}; {ask}"] for step in STEPS]
                    lines.append(f"     {y}, {x}: {together([word(q, LINE[y]) for q in v])}")
                    lines.append("        " + "; ".join(f"{step} {s(q)}" for step, q in zip(STEPS, v)))
        lines.append("\nThe same for the saved codes, one copy")
        for ask in BESIDE:
            lines += [f"  {ask}, {y}, {x}: {s(d['answers'][f'{MAIN}; {y}; {x}; {ask}'])}" for y in SIGN for x in SCANS]
        lines.append("\nEach code, seed 42: bias one scan, both; reading one scan, both; graph both scans")
        lines += [f"  {NAMES[k]:42s} " + "; ".join(f(d["codes"][f"{y}; {x}; {k}"]) for y, x in (("bias", "one scan"), ("bias", "both scans"), ("reading", "one scan"), ("reading", "both scans"), ("graph", "both scans"))) for k in NAMES]
        lines.append("One copy of each code: the intervals cover the choice of people, not training luck.")
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("regions").add_argument("--adni", required=True)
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
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "regions": regions_cmd, "bias": bias_cmd, "graph": graph_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
