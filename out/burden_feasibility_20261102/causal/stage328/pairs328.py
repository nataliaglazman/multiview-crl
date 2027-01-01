"""Stage 328 (rules in causal/stage328/NOTES.md, written before this code or any result): at 1 mm, where only the loss differs, does adjusting for the contrastive
code leave less bias than adjusting for the autoencoder's, and in which measures does it read more? Stage 304's test with stage 323's estimator (ways323.estimate)
on the saved codes of stages 313 and 315. Nothing is trained. Group results only: no subject ID, no per-person value.

  python pairs328.py list                                                                               # the parts: COMMAND KIND HOW CHUNK
  python pairs328.py files --adni DIR                                                                   # every code file is the named one (cluster)
  python pairs328.py bias|own OUT.npz --kind K --how T1|FLAIR|side|average --chunk I/N --measures F <input flags>                        # cluster
  python pairs328.py join OUT.json --parts DIR --measures F --adni DIR                                                                   # cluster
  python pairs328.py rule OUT.json [--out TXT]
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
import core281 as C
import ways323 as M
from check318 import ends, middle

H = Path(__file__).resolve().parent
FILES, SETS = (json.loads((H / f"{n}328.json").read_text()) for n in ("codes", "sets"))
PAIR = {512: ("R1", "P1", "P1t"), 256: ("R256", "P256", "P256t"), 128: ("R128", "P128", "P128t"), 64: ("R64", "P64", "P64t")}
STEPS = {"own stop": 1, "partner's step": 2}  # the autoencoder's place in PAIR
SCANS = {"one scan": ("one", "one"), "both scans": ("average", "side")}  # how the contrastive code and the autoencoder's are read (stage 315)
BESIDE = {"both, side by side": ("side", "side"), "T1 alone": ("T1", "T1"), "FLAIR alone": ("FLAIR", "FLAIR")}
HOW, SHUFFLED, FINER, CHUNKS = ("T1", "FLAIR", "side", "average"), "X", "Rstop", 6
READ = [(k, h) for p in PAIR.values() for i, k in enumerate(p) for h in HOW[: 3 if i else 4]]
BIAS = READ + [(SHUFFLED, h) for h in HOW] + [(FINER, "average")]
PARTS = [("bias", k, h, f"{i}/{CHUNKS}") for k, h in BIAS for i in range(CHUNKS)] + [("bias", FINER, "T1", f"0/{CHUNKS}")] + [("own", k, h, "0/1") for k, h in READ]
WAYS, GENTLE = M.WAYS, M.GENTLE
LINE = {"84 measures": 0.02, "lesion load": 0.06}
READS, THIRDS = 0.01, ("faint third", "middle third", "strong third")
STAGE_313 = ("R1", "P1", "P1t", "R256", "R128", "R64")  # whose reads that stage saved; stage 315 saved the others


# --- the codes -------------------------------------------------------------------------------------------------------


def files_cmd(a):
    for kind, runs in FILES.items():
        for s, v in runs.items():
            got = hashlib.sha256((Path(a.adni) / v["file"]).read_bytes()).hexdigest()[:12]
            if got != v["sha"]:
                raise SystemExit(f"{kind}, run {s}: {v['file']} is not the checked {v['sha']}")
    print("FILES", sum(len(v) for v in FILES.values()), "code files are the named ones", flush=True)


def load(adni, kind):
    """{run: representation} of one kind of code and the people's IDs (trained on, new), kept in memory only."""
    import adni_anchors as A

    files = {f"{kind}_s{s}": Path(adni) / v["file"] for s, v in FILES[kind].items()}
    reps, ids = A.representations({k: str(f) for k, f in files.items()}, {}, [], None)
    for s, v in FILES[kind].items():
        with np.load(files[f"{kind}_s{s}"]) as d:
            assert (int(json.loads(str(d["meta"]))["step"]), reps[f"{kind}_s{s}"][1]) == (v["step"], v["units"]), (kind, s, "another step or width")
    return reps, ids


def averaged(rep):
    """Stage 314's averaged code: each unit standardized in each scan on the people the model was trained on, then the two scans averaged."""
    out = 0.0
    for v in (0, 1):
        x, fit = C.bank_rows(rep, v), np.asarray(rep[3][v], dtype=np.float64)
        out = out + (x - fit.mean(0)) / (fit.std(0) + 1e-12)
    return out / 2


def columns(rep, how):
    return averaged(rep) if how == "average" else B.block(rep, {"side": "both"}.get(how, how))


# --- the parts -------------------------------------------------------------------------------------------------------


def bias_cmd(a):
    """What is left of the bias after adjusting for one kind of code, for some of the 84 measures (codes323.py's file format)."""
    t0 = time.time()
    reps, ids = load(a.adni, "R1" if a.kind == SHUFFLED else a.kind)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held, (i, n) = rows >= len(ids[0]), (int(x) for x in a.chunk.split("/"))
    want = F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(328).permutation(len(rows)) if a.kind == SHUFFLED else np.arange(len(rows))
    got = [M.estimate(columns(r, a.how)[rows][order], y, want, held, seed) for r in reps.values()]
    np.savez(a.out, names=want, labels=list(reps), ways=WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART bias {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


def own_cmd(a):
    """How well one kind of code reads what is particular to each measure (stage 304's table of own parts and its reader)."""
    t0 = time.time()
    reps, ids = load(a.adni, a.kind)
    names, rows, y, cov, seed = B.table("own", ids, a)
    n = len(ids[0])
    if a.how == "average":  # put in both places, so that the reader takes it as if it were the T1 code
        reps = {k: (*r[:3], *(np.stack([part] * 2) for part in np.split(averaged(r), [n]))) for k, r in reps.items()}
    r2, boot, held = B.read(reps, rows, n, y, cov, seed, {"average": "T1", "side": "both"}.get(a.how, a.how), list(reps))
    np.savez(a.out, names=np.array(names, dtype=str), r2=r2, boot=boot, held=held)
    print(f"PART own {a.kind} {a.how}: {len(names)} own parts, {held} new people, {time.time() - t0:.0f} s", flush=True)


# --- the join --------------------------------------------------------------------------------------------------------


def saved_read(folder, name):
    with np.load(Path(folder) / f"{name}.npz") as d:
        return [str(x) for x in d["names"]], d["r2"].astype(np.float64), d["boot"].astype(np.float64)


def reads_of(get, kinds, want):
    """{(kind, how): (runs, 1 + resamples, measures)} R2 of the measures wanted; "one" averages the two scans within each run."""
    out = {}
    for k, h in kinds:
        names, r2, boot = get(k, h)
        j = [names.index(x) for x in want]
        out[k, h] = np.concatenate([r2[:, None][..., j], boot[..., j]], axis=1)
    return with_one(out)


def with_one(x):
    return {**x, **{(k, "one"): (x[k, "T1"] + x[k, "FLAIR"]) / 2 for k in {k for k, _ in x} if (k, "T1") in x and (k, "FLAIR") in x}}


def interval(x, level=95.0):
    """[value, low, high] of (1 + resamples,)."""
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [(100 - level) / 2, (100 + level) / 2]))]


def lead(reads, width, ways, step, j, level=95.0):
    """The contrastive code's R2 minus the autoencoder's over the measures j: each measure's R2 is the middle of the three runs (stage 315)."""
    kinds = PAIR[width]
    c, a = (np.median(reads[k, h], axis=0)[:, j].mean(1) for k, h in ((kinds[0], ways[0]), (kinds[STEPS[step]], ways[1])))
    return {"contrastive": float(c[0]), "autoencoder": float(a[0]), "lead": interval(c - a, level)}


def join(a):
    parts, adni = Path(a.parts), Path(a.adni)
    order, everything = F.measures_of(a.measures), list(SETS["average"])
    got = {(k, h): Q.load_parts(parts, f"bias_{k}_{h}") for k, h in BIAS}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda rows, key: np.stack([rows[x][key] for x in order], -1)
    bias, unread, spread = (with_one({k: stack(v, key) for k, v in got.items()}) for key in ("bias", "unread", "spread"))
    far = lambda p, q: float(np.abs(np.asarray(p) - np.asarray(q)).max())
    # gates
    older = lambda folder, stem: Q.load_parts(adni / folder / "parts", stem)
    two = {(c, h): older("stage323c", f"best_{h}_{c}_0") for c in "RE" for h in C.VIEWS} | {(c, "side"): older("stage323", f"best_both_{c}_0") for c in "RE"}
    price = np.stack([two["R", "T1"][x]["price"] for x in order], -1)
    get = lambda k, h: saved_read(adni / ("stage313" if k in STAGE_313 else "stage315") / "score/parts", f"read_{k}_{'both' if h == 'side' else h}")
    old = reads_of(get, READ, order)
    own = reads_of(lambda k, h: saved_read(parts, f"own_{k}_{h}_0of1"), READ, everything)
    again = Q.load_parts(parts, f"bias_{FINER}_T1")
    faint = [everything.index(x) for x in SETS["faint third"]]
    out = {"gate": {"reads of the 84 measures": max(far(1 - unread[k][:, 0], old[k][:, 0]) for k in READ),
                    "reads of the particular parts": max(abs(float(np.median(own["R1", h][:, 0], 0)[faint].mean()) - v) for h, v in SETS["stage 314, R1's particular parts, faint third"].items()),
                    "bias, best 2 mm code": max(max(far(v["bias"], two["R", "T1"][x]["bias"]), far(v["unread"], two["R", "T1"][x]["unread"])) for x, v in again.items()),
                    "nothing adjusted": max(far(stack(v, "price"), price) for v in got.values())}, "measures": len(order), "again": len(again)}
    whole = float(price[0].mean())
    out["control"] = {h: {"nothing adjusted": whole, **{w: float(middle(bias[SHUFFLED, h][:, j].mean(-1))[0]) for j, w in enumerate(WAYS)}} for h in HOW}
    # bias: the autoencoder minus the contrastive code
    kinds = {x: t for t, v in SETS["types"].items() for x in v}
    groups = {"84 measures": order, "lesion load": [B.LESION], "without lesion load": [x for x in order if x != B.LESION], **{t: [x for x in order if x in SETS[t]] for t in THIRDS},
              **{t: [x for x in order if kinds.get(x) == t] for t in SETS["types"]}}
    out["bias"], out["groups"] = {}, {g: len(v) for g, v in groups.items()}
    for w, p in PAIR.items():
        for scans, (hc, ha) in (SCANS | BESIDE).items():
            for step, place in STEPS.items():
                for way in ("as now", GENTLE):
                    c, r = bias[p[0], hc][:, WAYS.index(way)], bias[p[place], ha][:, WAYS.index(way)]
                    for g, v in groups.items():
                        if v and (g in LINE or (way == GENTLE and scans in SCANS)):
                            j = [order.index(x) for x in v]
                            out["bias"][f"{w}; {scans}; {step}; {g}; {way}"] = Q.versus({"autoencoder": r[..., j].mean(-1)}, c[..., j].mean(-1))
                    if way == GENTLE:
                        out["bias"][f"{w}; {scans}; {step}; 84 measures; {way}"]["lower in"] = int((middle(c)[0] < middle(r)[0]).sum())
    # reading: the contrastive code minus the autoencoder
    reads = reads_of(get, READ, everything)
    out["reads"], out["own"] = {}, {}
    for w in PAIR:
        for scans, ways in (SCANS | BESIDE).items():
            for step in STEPS:
                full = lead(reads, w, ways, step, list(range(len(everything))))
                for g, v in {"192 measures": everything, "without lesion load": [x for x in everything if x != B.LESION], **{t: SETS[t] for t in THIRDS}, **SETS["types"]}.items():
                    j, level = [everything.index(x) for x in v], 99.5 if g in SETS["types"] else 95.0
                    x = lead(reads, w, ways, step, j, level)
                    out["reads"][f"{w}; {scans}; {step}; {g}"] = {**x, "measures": len(j), "share": x["lead"][0] * len(j) / (full["lead"][0] * len(everything))}
                for t in THIRDS:
                    out["own"][f"{w}; {scans}; {step}; {t}"] = lead(own, w, ways, step, [everything.index(x) for x in SETS[t]])
    # 1 mm against 2 mm, no word: the 2 mm code minus the 512-unit contrastive code
    j, at = WAYS.index(GENTLE), lambda rows: np.stack([rows[x]["bias"] for x in order], -1)[:, WAYS.index(GENTLE)]
    fine = {h: bias["R1", h][:, j] for h in ("one", "side", "average")}
    coarse = {(c, "one"): (at(two[c, "T1"]) + at(two[c, "FLAIR"])) / 2 for c in "RE"} | {(c, "side"): at(two[c, "side"]) for c in "RE"} | {("R", "average"): bias[FINER, "average"][:, j]}
    lesion = [order.index(B.LESION)]
    out["finer"] = {f"{c}; {h}; {g}": Q.versus({c: x[..., v].mean(-1)}, fine[h][..., v].mean(-1)) for (c, h), x in coarse.items() for g, v in (("84 measures", list(range(len(order)))), ("lesion load", lesion))}
    # each code
    typical = lambda k, i: float(np.median(np.sqrt(bias[k][:, i, 0] ** 2 + spread[k][:, i] ** 2).mean(-1)))
    out["codes"] = {f"{k}; {h}": {"read": float(np.median(1 - unread[k, h][:, 0].mean(-1))), "bias": {w: ends(middle(bias[k, h][:, i].mean(-1))) for i, w in enumerate(WAYS)},
                                  "spread": float(np.median(spread[k, h][:, j].mean(-1))), "typical": typical((k, h), j)} for k, h in BIAS if k != SHUFFLED}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def word(v, line):
    """What the contrastive code leaves, against the autoencoder (v is the autoencoder minus the contrastive code)."""
    return {"more bias": "less bias", "less bias": "more bias"}.get(Q.word(v, line), "no clear difference")


def word_read(v):
    d, lo, hi = v["lead"]
    if d >= READS and lo > 0:
        return "yes"
    return "no, the autoencoder leads there" if d <= -READS and hi < 0 else "not clear"


def final(own, partner):
    return own if own == partner else f"depends on the step ({own} at its own stop, {partner} at its partner's step)"


def gates(d):
    g = d["gate"]
    ok = {"what the codes read of the 84 measures": g["reads of the 84 measures"] <= M.NEAR, "what R1 reads of the particular parts": g["reads of the particular parts"] <= M.NEAR,
          "the best 2 mm code's bias": g["bias, best 2 mm code"] <= M.NEAR, "the bias with nothing adjusted": g["nothing adjusted"] <= M.SAME}
    return ok, all(abs(c[GENTLE] - c["nothing adjusted"]) <= M.CONTROL for c in d["control"].values())


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f}"
    ok, fair = gates(d)
    lines = ["Gates, against the saved results (largest distance): " + ", ".join(f"{k} {max(v, 1e-12):.1e}" for k, v in d["gate"].items()) + (": PASS" if all(ok.values()) else ": FAIL, nothing is read"),
             "Control, a code that knows nothing: " + "; ".join(f"{h} {c[GENTLE]:.3f}" for h, c in d["control"].items()) + f"; with nothing adjusted {d['control']['T1']['nothing adjusted']:.3f}" + (": PASSES" if fair else ": FAILS, nothing is read")]
    done = all(ok.values()) and fair
    if done:
        pick = lambda w, scans, step, g, way=GENTLE: d["bias"][f"{w}; {scans}; {step}; {g}; {way}"]
        for n, g in ((1, "84 measures"), (2, "lesion load")):
            lines.append(f"\nRULE {n}. Bias left, {g}, gentler adjustment (line {LINE[g]}): the autoencoder, the contrastive code, the gap, its range over the nine pairs of runs")
            for scans in SCANS:
                words = {}
                for w in PAIR:
                    two = {step: word(pick(w, scans, step, g), LINE[g]) for step in STEPS}
                    words[w] = final(*two.values())
                    for step in STEPS:
                        v = pick(w, scans, step, g)
                        lines.append(f"  {scans:10s} {w:3d} units, {step:14s} {f(v['rival'])}, {f(v['other'])}, {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}: {two[step]}" + (f" ({v['lower in']} of {d['measures']} measures)" if n == 1 else ""))
                    lines.append(f"  {'':10s} {w:3d} units: {'THE CONTRASTIVE LOSS: ' if w == 512 else ''}{words[w].upper()}")
                lines.append(f"  {scans}, over the widths: " + ("STEADY" if len(set(words.values())) == 1 else "NOT STEADY"))
        lines.append("\nRULE 3. Does the lead in reading reach the faint measures? 512 units, both scans: the contrastive code, the autoencoder, the lead")
        for name, key in (("the faintest third (64 measures)", "reads"), ("what is particular to them", "own")):
            two = {step: d[key][f"512; both scans; {step}; faint third"] for step in STEPS}
            for step, v in two.items():
                lines.append(f"  {name:34s} {step:14s} {v['contrastive']:.3f}, {v['autoencoder']:.3f}, {s(v['lead'])}: {word_read(v)}")
            lines.append(f"  {name}: {final(*(word_read(v) for v in two.values())).upper()}")
        lines.append("\nShown beside, no word. The lead in reading (192 measures) by group: lead (types: 99.5% intervals), share of the whole lead; the gap in bias, gentler (the 84)")
        for w in PAIR:
            for scans in SCANS:
                for step in STEPS:
                    lines.append(f" {w} units, {scans}, {step}")
                    for g in ("192 measures", "without lesion load", *THIRDS, *SETS["types"]):
                        v, b = d["reads"][f"{w}; {scans}; {step}; {g}"], d["bias"].get(f"{w}; {scans}; {step}; {'84 measures' if g == '192 measures' else g}; {GENTLE}")
                        lines.append(f"   {g:22s} {v['measures']:3d}  {v['contrastive']:.3f} {v['autoencoder']:.3f} {s(v['lead'])} {100 * v['share']:4.0f}%" + (f"   bias ({d['groups']['84 measures' if g == '192 measures' else g]:2d}) {s(b['delta'])}" if b else ""))
                    lines.append("   particular parts:      " + "; ".join(f"{t} {s(d['own'][f'{w}; {scans}; {step}; {t}']['lead'])}" for t in THIRDS))
        lines.append("\nOther ways to compare the two losses: gap in bias, 84 measures; lesion load")
        for w in PAIR:
            for label, scans, way in (("one scan, as now", "one scan", "as now"), ("both scans, as now", "both scans", "as now"), *((x, x, GENTLE) for x in BESIDE)):
                lines += [f"  {w:3d} units, {label:20s} {step:14s} {s(pick(w, scans, step, '84 measures', way)['delta'])}; {s(pick(w, scans, step, 'lesion load', way)['delta'])}" for step in STEPS]
        lines.append("\n1 mm against 2 mm, gentler (the models differ in more than the detail): the 2 mm code, the 1 mm contrastive code of 512 units, 2 mm minus 1 mm")
        label = {"R": "whole brain", "E": "regions"}
        lines += [f"  2 mm {label[k.split('; ')[0]]:12s} {k.split('; ')[1]:8s} {k.split('; ')[2]:12s} {f(v['rival'])}, {f(v['other'])}, {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}" for k, v in d["finer"].items()]
        lines.append("\nEach code: R2 of the 84 measures; bias as now and gentler; how much one study's estimate varies and its typical error, gentler")
        lines += [f"  {k:16s} {v['read']:.3f}; {f(v['bias']['as now'])}, {f(v['bias'][GENTLE])}; {v['spread']:.3f}, {v['typical']:.3f}" for k, v in d["codes"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return done


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("files").add_argument("--adni", required=True)
    for cmd in ("bias", "own"):
        r = sub.add_parser(cmd)
        r.add_argument("out")
        r.add_argument("--kind", choices=(*FILES, SHUFFLED), required=True)
        r.add_argument("--how", choices=HOW, required=True)
        r.add_argument("--chunk", required=True)
        for flag in ("--measures", *B.FLAGS):
            r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--measures", "--adni"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "files": files_cmd, "bias": bias_cmd, "own": own_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
