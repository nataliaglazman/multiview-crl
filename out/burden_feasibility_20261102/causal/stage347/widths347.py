"""Stage 347 B (rules in causal/stage347/NOTES.md, written before this code or any result): on ADNI at 2 mm, how does the bias left after adjusting for a code change with the
code's width? Stage 323's estimator (ways323.estimate) as stage 328 used it, on stage 288's saved codes of 512 to 8 units. Nothing is trained. Group results only: no subject
ID, no per-person value.

  python widths347.py list                                                                      # the parts: KIND HOW CHUNK
  python widths347.py files --adni DIR                                                          # every code file is the named one (cluster)
  python widths347.py bias OUT.npz --kind K --how T1|FLAIR|side|average --chunk I/N --measures F <input flags>     # cluster
  python widths347.py join OUT.json --parts DIR --measures F --adni DIR                                            # cluster
  python widths347.py rule OUT.json [--out TXT]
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
import pairs328 as P
import ways323 as M
from check318 import ends, middle

FILES = json.loads((Path(__file__).resolve().parent / "codes347.json").read_text())
WIDTHS = (512, 256, 128, 64, 32, 16, 8)
RUNS, SHUFFLED, CHUNKS = ("42", "1", "2"), "X", 6
READ = [(f"{f}{w}", h) for w in WIDTHS for f in "CA" for h in (("T1", "FLAIR", "side", "average") if f == "C" else ("T1", "FLAIR", "side"))]
BIAS = READ + [(SHUFFLED, h) for h in ("T1", "FLAIR", "side", "average")]
PARTS = [(k, h, f"{i}/{CHUNKS}") for k, h in BIAS for i in range(CHUNKS)]
WAYS, GENTLE, LINE = M.WAYS, M.GENTLE, 0.02
BOTH = {"C": "average", "A": "side"}  # how each model's two scans are read (stage 315)
NAMES = {"C": "contrastive", "A": "autoencoder"}
# where the 512-unit codes' bias was saved: (folder, stem)
SAVED = {("C512", "T1"): ("stage323c", "best_T1_R_0"), ("C512", "FLAIR"): ("stage323c", "best_FLAIR_R_0"), ("C512", "side"): ("stage323", "best_both_R_0"),
         ("C512", "average"): ("stage328", "bias_Rstop_average"), ("A512", "T1"): ("stage323c", "best_T1_A"), ("A512", "FLAIR"): ("stage323c", "best_FLAIR_A"), ("A512", "side"): ("stage323b", "best_both_A")}


def files_cmd(a):
    for kind, runs in FILES.items():
        for s, v in runs.items():
            if hashlib.sha256((Path(a.adni) / v["file"]).read_bytes()).hexdigest()[:12] != v["sha"]:
                raise SystemExit(f"{kind}, run {s}: {v['file']} is not the checked {v['sha']}")
    print("FILES", sum(len(v) for v in FILES.values()), "code files are the named ones", flush=True)


def load(adni, kind):
    """{run: representation} of one kind of code and the people's IDs (trained on, new), in memory only."""
    import adni_anchors as A

    files = {f"{kind}_s{s}": str(Path(adni) / FILES[kind][s]["file"]) for s in RUNS}
    reps, ids = A.representations(files, {}, [], None)
    for s in RUNS:
        v = FILES[kind][s]
        assert reps[f"{kind}_s{s}"][1] == v["units"], (kind, s, "another width")
        if v["want_step"] is not None:
            with np.load(files[f"{kind}_s{s}"]) as d:
                assert int(json.loads(str(d["meta"]))["step"]) == v["want_step"], (kind, s, "another step")
    return reps, ids


def bias_cmd(a):
    t0 = time.time()
    reps, ids = load(a.adni, "C512" if a.kind == SHUFFLED else a.kind)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held, (i, n) = rows >= len(ids[0]), (int(x) for x in a.chunk.split("/"))
    want = F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(347).permutation(len(rows)) if a.kind == SHUFFLED else np.arange(len(rows))
    got = [M.estimate(P.columns(r, a.how)[rows][order], y, want, held, seed) for r in reps.values()]
    np.savez(a.out, names=want, labels=list(reps), ways=WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


def join(a):
    parts, adni, order = Path(a.parts), Path(a.adni), F.measures_of(a.measures)
    got = {(k, h): Q.load_parts(parts, f"{k}_{h}") for k, h in BIAS}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda rows, key: np.stack([rows[x][key] for x in order], -1)
    bias, unread, spread = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("bias", "unread", "spread"))
    old = {k: Q.load_parts(adni / f / "parts", stem) for k, (f, stem) in SAVED.items()}
    far = lambda p, q: float(np.abs(p - q).max())
    price = stack(old["C512", "T1"], "price")
    # the saved parts list the three runs in their own order, so each is compared after sorting over the runs
    gate = {"nothing adjusted": max(far(stack(v, "price"), price) for v in got.values()),
            **{f"512 units, {key}": max(far(np.sort(stack(old[k], key), 0), np.sort(stack(got[k], key), 0)) for k in SAVED) for key in ("bias", "unread")}}
    whole = float(price[0].mean())
    g = WAYS.index(GENTLE)
    out = {"measures": len(order), "new people": 272, "gate": gate, "nothing adjusted": ends(price.mean(-1)), "control": {h: {w: float(middle(bias[SHUFFLED, h][:, j].mean(-1))[0]) for j, w in enumerate(WAYS)} for h in ("T1", "FLAIR", "side", "average")},
           "codes": {}, "against 512": {}, "loss gap": {}}
    lesion = order.index(B.LESION)
    for f in "CA":
        for w in WIDTHS:
            for scans, h in (("one scan", "one"), ("both scans", BOTH[f]), ("both, side by side", "side"), ("T1 alone", "T1"), ("FLAIR alone", "FLAIR")):
                k = f"{f}{w}", h
                row = {"read": ends(1 - middle(unread[k].mean(-1))), "spread": float(np.median(spread[k][:, g].mean(-1)))}
                for way in ("as now", GENTLE):
                    x, r = bias[k][:, WAYS.index(way)], bias[f"{f}512", h][:, WAYS.index(way)]
                    row[way] = {"bias": ends(middle(x.mean(-1))), "runs": x[:, 0].mean(-1).tolist(), "lesion load": ends(middle(x[..., lesion]))}
                    if w != 512:
                        out["against 512"][f"{NAMES[f]}; {scans}; {w}; {way}"] = {"delta": ends(middle(x.mean(-1)) - middle(r.mean(-1))), "pairs": (x[:, None, 0].mean(-1) - r[None, :, 0].mean(-1)).ravel().tolist(),
                                                                                  "higher in": int((middle(x)[0] > middle(r)[0]).sum())}
                out["codes"][f"{NAMES[f]}; {scans}; {w}"] = row
    for w in WIDTHS:
        for scans, (hc, ha) in {"one scan": ("one", "one"), "both scans": ("average", "side")}.items():
            for way in ("as now", GENTLE):
                j = WAYS.index(way)
                out["loss gap"][f"{scans}; {w}; {way}"] = Q.versus({"autoencoder": bias[f"A{w}", ha][:, j].mean(-1)}, bias[f"C{w}", hc][:, j].mean(-1))
    out["whole"] = whole
    Path(a.out).write_text(json.dumps(out, default=float, indent=1))
    print("JOINED", gate, flush=True)


def word(v):
    d, lo, hi = v["delta"]
    if d >= LINE and lo > 0:
        return "costs"
    return "no cost" if d < LINE and hi < LINE else "unresolved"


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    g = d["gate"]
    ok = g["nothing adjusted"] <= M.SAME and g["512 units, bias"] <= M.NEAR and g["512 units, unread"] <= M.NEAR
    fair = all(abs(c[w] - d["whole"]) <= M.CONTROL for c in d["control"].values() for w in ("as now", GENTLE))
    lines = ["Gates, against the saved results (largest distance): " + ", ".join(f"{k} {max(v, 1e-12):.1e}" for k, v in g.items()) + (": PASS" if ok else ": FAIL, nothing is read"),
             "Control, a code that knows nothing (gentler; usual): " + "; ".join(f"{h} {c[GENTLE]:.3f}, {c['as now']:.3f}" for h, c in d["control"].items()) + f"; with nothing adjusted {f(d['nothing adjusted'])}" + (": PASSES" if fair else ": FAILS, nothing is read")]
    if ok and fair:
        lines.append(f"\nRULE B. Contrastive, gentler adjustment, mean of {d['measures']} measures: bias left; against 512 units; range over the nine pairs of runs; measures with more bias")
        for name, head in (("contrastive", None), ("autoencoder", "\nThe same for the autoencoder, described")):
            if head:
                lines.append(head)
            for scans in ("one scan", "both scans"):
                for w in WIDTHS:
                    x = d["codes"][f"{name}; {scans}; {w}"][GENTLE]["bias"]
                    line = f"  {scans:10s} {w:3d} units {f(x)}"
                    if w != 512:
                        v = d["against 512"][f"{name}; {scans}; {w}; {GENTLE}"]
                        line += f"; {s(v['delta'])}; {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}; {v['higher in']}: {word(v).upper()}"
                    lines.append(line)
        lines.append("\nShown beside. Each code: bias, usual adjustment; bias, gentler; lesion load alone, gentler; R2 of the measures; how much one study varies, gentler")
        for k, v in d["codes"].items():
            lines.append(f"  {k:40s} {f(v['as now']['bias'])}; {f(v[GENTLE]['bias'])}; {f(v[GENTLE]['lesion load'])}; {f(v['read'])}; {v['spread']:.3f}")
        lines.append("\nUsual adjustment, against 512 units (the rule's words, described)")
        lines += [f"  {k:46s} {s(v['delta'])}: {word(v)}" for k, v in d["against 512"].items() if k.endswith("as now") and ("one scan" in k or "both scans" in k)]
        lines.append("\nAutoencoder minus contrastive at each width, no word")
        lines += [f"  {k:32s} {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}" for k, v in d["loss gap"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok and fair


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("files").add_argument("--adni", required=True)
    r = sub.add_parser("bias")
    r.add_argument("out")
    r.add_argument("--kind", choices=(*FILES, SHUFFLED), required=True)
    r.add_argument("--how", choices=P.HOW, required=True)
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
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "files": files_cmd, "bias": bias_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
