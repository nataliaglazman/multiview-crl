"""Stage 337 (rules in causal/stage337/NOTES.md, written before this code or any result): is the autoencoder's catch-up with both scans due to the second scan, or to having
any second code? Stage 328's bias test on two codes side by side from two training runs: the same scan twice, or one of each scan. Saved codes, nothing is trained.
Group results only: no subject ID, no per-person value.

  python second337.py list                                                                  # the parts: KIND COMBO CHUNK
  python second337.py bias OUT.npz --kind K --combo C --chunk I/N --measures F <input flags>   # cluster
  python second337.py join OUT.json --parts DIR --parts328 DIR --result328 F --measures F      # cluster
  python second337.py rule OUT.json [--out TXT]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import codes323 as Q
import pairs328 as P
import ways323 as M
from check318 import ends, middle

RUNS = ("42", "1", "2")
PAIRS = ((0, 1), (1, 2), (2, 0))  # every run is used equally often
COMBOS = {"T1T1": ("T1", "T1"), "FLFL": ("FLAIR", "FLAIR"), "T1FL": ("T1", "FLAIR"), "FLT1": ("FLAIR", "T1")}
ARMS = {"twice": ("T1T1", "FLFL"), "two": ("T1FL", "FLT1")}
SAME_RUN = "same"  # the gate: T1 and FLAIR of one run, joined by this stage's code
KINDS = [k for p in P.PAIR.values() for k in p]
PARTS = [(k, c, f"{i}/{P.CHUNKS}") for k in KINDS for c in COMBOS for i in range(P.CHUNKS)] + [("R1", SAME_RUN, f"0/{P.CHUNKS}")]
LINE, NEAR = 0.01, 1e-9
GAINS = ("copy gain", "new-scan gain", "whole gain")


def joined(reps, combo):
    """[(label, columns)]: two codes side by side for each pair of runs."""
    names = list(reps)
    if combo == SAME_RUN:
        return [(k, np.hstack([B.block(reps[k], "T1"), B.block(reps[k], "FLAIR")])) for k in names]
    first, second = COMBOS[combo]
    return [(f"{names[i]}+{names[j]}", np.hstack([B.block(reps[names[i]], first), B.block(reps[names[j]], second)])) for i, j in PAIRS]


def bias_cmd(a):
    t0 = time.time()
    reps, ids = P.load(a.adni, a.kind)
    assert [k.split("_s")[1] for k in reps] == list(RUNS)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held, (i, n) = rows >= len(ids[0]), (int(x) for x in a.chunk.split("/"))
    want = F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    codes = joined(reps, a.combo)
    got = [M.estimate(x[rows], y, want, held, seed) for _, x in codes]
    np.savez(a.out, names=want, labels=[k for k, _ in codes], ways=P.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART {a.kind} {a.combo} {a.chunk}: {len(want)} measures, {len(got)} pairs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


def word(v):
    d, lo, hi = v["mean"]
    if d >= LINE and lo > 0 and min(v["each"]) > 0:
        return "yes"
    return "no" if hi < LINE else "unclear"


def summary(x):
    """(run pairs, 1 + resamples) -> the mean over run pairs with its interval, and each pair's own value."""
    return {"mean": ends(x.mean(0)), "each": x[:, 0].tolist()}


def difference(a, c):
    return {"mean": ends(a.mean(0) - c.mean(0)), "each": (a[:, None, 0] - c[None, :, 0]).ravel().tolist()}


def gains(one, twice, two):
    return {"copy gain": one - twice, "new-scan gain": twice - two, "whole gain": one - two}


def join(a):
    order, way = F.measures_of(a.measures), P.WAYS.index(P.GENTLE)
    stack = lambda rows, key: np.stack([rows[x][key] for x in order], -1)
    new = {(k, c): Q.load_parts(a.parts, f"bias_{k}_{c}") for k in KINDS for c in COMBOS}
    old = {(k, h): Q.load_parts(a.parts328, f"bias_{k}_{h}") for k in KINDS for h in ("T1", "FLAIR", "side")}
    assert all(set(v) == set(order) for v in (*new.values(), *old.values())), "a part is missing"
    again, said = Q.load_parts(a.parts, f"bias_R1_{SAME_RUN}"), json.loads(Path(a.result328).read_text())["codes"]
    far = lambda p, q: float(np.abs(np.asarray(p) - np.asarray(q)).max())
    first = stack(old["R1", "T1"], "price")
    out = {"gate": {"nothing adjusted": max(far(stack(v, "price"), first) for v in (*new.values(), *old.values())),
                    "two codes of one run": max(far(v[key], old["R1", "side"][x][key]) for x, v in again.items() for key in ("bias", "unread")),
                    "stage 328's summary": max(far(ends(middle(stack(old[k, h], "bias")[:, way].mean(-1))), said[f"{k}; {h}"]["bias"][P.GENTLE]) for k in KINDS for h in ("T1", "FLAIR", "side"))},
           "measures": len(order), "again": len(again), "nothing adjusted": float(first[0].mean()), "bias": {}, "reads": {}, "catch-up": {}, "by scan": {}}
    lesion = [order.index(B.LESION)]
    groups = {"84 measures": list(range(len(order))), "lesion load": lesion}
    for g, j in groups.items():
        for what in ("bias", "reads"):  # reads: the unread share, so that a gain is again positive
            pick = (lambda rows: stack(rows, "bias")[:, way][..., j].mean(-1)) if what == "bias" else (lambda rows: stack(rows, "unread")[..., j].mean(-1))
            each = {}
            for k in KINDS:
                runs = {h: pick(old[k, h]) for h in ("T1", "FLAIR", "side")}
                one = {h: np.stack([(runs[h][p] + runs[h][q]) / 2 for p, q in PAIRS]) for h in ("T1", "FLAIR")}
                got = {c: pick(new[k, c]) for c in COMBOS}
                arms = {"one": (one["T1"] + one["FLAIR"]) / 2, **{arm: (got[p] + got[q]) / 2 for arm, (p, q) in ARMS.items()}}
                each[k] = gains(arms["one"], arms["twice"], arms["two"])
                out[what][f"{k}; {g}"] = {**{f"{n} level": summary(v) for n, v in arms.items()}, "both scans, one run": summary(runs["side"]), **{n: summary(v) for n, v in each[k].items()}}
                out["by scan"][f"{what}; {k}; {g}"] = {"T1": float(one["T1"][:, 0].mean()), "FLAIR": float(one["FLAIR"][:, 0].mean()), **{c: float(got[c][:, 0].mean()) for c in COMBOS}}
            for w, (c, *autos) in P.PAIR.items():
                for step, k in zip(P.STEPS, autos):
                    out["catch-up"][f"{what}; {w}; {step}; {g}"] = {n: difference(each[k][n], each[c][n]) for n in GAINS}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


CONTENT = {("no", "yes"): "the second scan brings new content", ("yes", "no"): "any second code would do", ("yes", "yes"): "both"}
CATCH = {("no", "yes"): "from the second scan itself", ("yes", "no"): "from having any second code", ("yes", "yes"): "both"}


def two_words(v, table):
    return table.get((word(v["copy gain"]), word(v["new-scan gain"])), "not settled")


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda v: f"{v['mean'][0]:+.3f} [{v['mean'][1]:+.3f}, {v['mean'][2]:+.3f}] ({min(v['each']):+.3f} to {max(v['each']):+.3f})", lambda v: f"{v['mean'][0]:.3f}"
    ok = all(v <= NEAR for v in d["gate"].values())
    lines = ["Gates (largest distance): " + ", ".join(f"{k} {v:.1e}" for k, v in d["gate"].items()) + (": PASS" if ok else ": FAIL, nothing is read")]
    if ok:
        lines.append(f"Bias with nothing adjusted {d['nothing adjusted']:.3f}, {d['measures']} measures. Gain [95% interval] (range over run pairs): word")
        for g in ("84 measures", "lesion load"):
            for what in ("bias", "reads"):
                title = f"{'BIAS LEFT' if what == 'bias' else 'UNREAD SHARE, 1 minus R2 (no word is a rule)'}, {g}"
                lines.append(f"\n{title}{'' if g == '84 measures' and what == 'bias' else ' (beside)'}")
                for w, kinds in P.PAIR.items():
                    for k, label in zip(kinds, ("contrastive", "autoencoder, own stop", "autoencoder, partner's step")):
                        v = d[what][f"{k}; {g}"]
                        lines.append(f"  {w:3d} {label:28s} one {f(v['one level'])}, same scan twice {f(v['twice level'])}, two scans {f(v['two level'])}, both scans of one run {f(v['both scans, one run'])}")
                        lines += [f"        {n:14s} {s(v[n])}: {word(v[n])}" for n in GAINS]
                        if k == "P1t" and what == "bias" and g == "84 measures":
                            lines.append(f"      RULE 1: {two_words(v, CONTENT).upper()}")
                words = {}
                for w in P.PAIR:
                    for step in P.STEPS:
                        v = d["catch-up"][f"{what}; {w}; {step}; {g}"]
                        words[w, step] = two_words(v, CATCH)
                        main = (what, g, w, step) == ("bias", "84 measures", 512, "partner's step")
                        lines.append(f"  {w:3d} catch-up, {step}: " + "; ".join(f"{n} {s(v[n])}: {word(v[n])}" for n in GAINS) + f": {'RULE 2: ' if main else ''}{words[w, step].upper() if main else words[w, step]}")
                if what == "bias" and g == "84 measures":
                    lines.append("  RULE 2 over the widths, partner's step: " + ("STEADY" if len({words[w, "partner's step"] for w in P.PAIR}) == 1 else "NOT STEADY"))
        lines.append("\nBias, 84 measures, by scan")
        lines += [f"  {k:6s} " + ", ".join(f"{n} {v:.3f}" for n, v in d["by scan"][f"bias; {k}; 84 measures"].items()) for k in KINDS]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("bias")
    r.add_argument("out")
    r.add_argument("--kind", choices=KINDS, required=True)
    r.add_argument("--combo", choices=(*COMBOS, SAME_RUN), required=True)
    r.add_argument("--chunk", required=True)
    for flag in ("--measures", *B.FLAGS):
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts328", "--result328", "--measures"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "bias": bias_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
