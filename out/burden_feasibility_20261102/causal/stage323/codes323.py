"""Stage 323, part 2 (rules in NOTES.md, "Part 2", written before any of these results): stage 304's comparison again with the gentler adjustment.
The autoencoder against the contrastive whole-brain code, and plain principal components, as many numbers as the trained codes have, against
both trained codes. Same people, measures, drawn studies, folds, resamples and estimator (ways323.estimate) as part 1, whose parts hold the
trained codes' numbers. Nothing is trained. Group results only: no subject ID, no per-person value.

  python codes323.py part OUT.npz --set best|two --how both|T1|FLAIR --code A|X|W|P|Wraw|Praw|image --chunk I/N --measures F <input flags>  # cluster
  python codes323.py join OUT.json --parts DIR --parts1 DIR --parts304 DIR                                                                  # cluster
  python codes323.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard

import bias304 as F
import both304 as B
import core281 as C
import score281 as S
import ways323 as M
from check318 import ends, middle, read

# plain components: stage 317's file, and how many neighbouring columns are turned together (0: left as stored, so the reader scales each to one)
PLAIN = {"W": ("W512_s0", 512), "P": ("P32_s0", 32), "Wraw": ("W512_s0", 0), "Praw": ("P32_s0", 0), "image": ("image_s0", 0)}
CODES = ("A", "X", *PLAIN)  # A the autoencoder, X the same with its people shuffled
PARTS = ([("best", "both", c, f"{i}/6") for c in ("A", "X") for i in range(6)] + [("two", h, c, "0/1") for h in C.VIEWS for c in ("A", *PLAIN)]
         + [("best", "both", c, f"{i}/6") for c in PLAIN for i in range(6)])
NAMES = {"A": "autoencoder", "R": "contrastive, whole brain", "E": "contrastive, regions", "W": "plain, whole, natural", "Wraw": "plain, whole, equal sizes", "P": "plain, regions, natural",
         "Praw": "plain, regions, equal sizes", "image": "plain, 64 patterns", "X": "autoencoder, shuffled"}
PAIRS = (("1", ("A",), "R"), ("2", ("W", "Wraw"), "R"), ("3", ("P", "Praw"), "E"))  # the rival (plain components: whichever scaling leaves less bias), against
LINES = {"lesion load, one scan": 0.06, "lesion load, both scans": 0.06, "84 measures, both scans": 0.02}
WAYS, GENTLE = M.WAYS, M.GENTLE


def natural(x, b):
    """Principal components, b neighbouring columns at a time, turned by a fixed rotation: every column of a block then has the same size, so the
    reader's scaling of each column leaves the components' proportions alone. b = 0 leaves them as stored."""
    return x if not b else (x.reshape(len(x), -1, b) @ hadamard(b) / np.sqrt(b)).reshape(len(x), -1)


def load(a):
    """{label: (people, columns)} over the bank's people in order, and the people's IDs (training, held out)."""
    import adni_anchors as A

    name, turn = PLAIN.get(a.code, (None, 0))
    files = {name: Path(a.adni) / "stage317" / "codes" / f"{name}.npz"} if name else {x: q for x, q in S.code_paths(a.adni)[0].items() if x in B.CODES["A"]}
    reps, ids = A.representations({x: str(q) for x, q in files.items()}, {}, [], None)
    return {x: natural(B.block(reps[x], a.how), turn) for x in files}, ids


def part_cmd(a):
    t0 = time.time()
    codes, ids = load(a)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held = rows >= len(ids[0])
    i, n = (int(x) for x in a.chunk.split("/"))
    want = [B.LESION, F.VENT] if a.set == "two" else F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(323).permutation(len(rows)) if a.code == "X" else np.arange(len(rows))
    got = [M.estimate(x[rows][order], y, want, held, seed) for x in codes.values()]
    np.savez(a.out, names=want, labels=list(codes), ways=WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART {a.set} {a.how} {a.code} {a.chunk}: {len(want)} measures, {len(codes)} codes of {next(iter(codes.values())).shape[1]} columns, {int(held.sum())} held out, {time.time() - t0:.0f} s", flush=True)


def load_parts(folder, stem):
    """{measure: {price (1001,), unread (seeds, 1001), bias (seeds, ways, 1001), spread (seeds, ways)}}"""
    got = {}
    for path in sorted(Path(folder).glob(f"{stem}_*of*.npz")):
        with np.load(path) as d:
            assert tuple(d["ways"]) == WAYS and d["bias"].shape[1:3] == (len(WAYS), 1001)
            for j, x in enumerate(d["names"].astype(str)):
                assert x not in got
                got[x] = {"price": d["price"][:, j], "unread": d["unread"][:, :, j], "bias": d["bias"][..., j], "spread": d["spread"][..., j]}
    assert got, stem
    return got


def versus(versions, other):
    """{code: (seeds, 1 + resamples)} of the rival, of which the one with the least bias counts, and the other code's (seeds, 1 + resamples)."""
    code = min(versions, key=lambda c: middle(versions[c])[0])
    rival = versions[code]
    return {"code": code, "rival": ends(middle(rival)), "other": ends(middle(other)), "delta": ends(middle(rival) - middle(other)), "pairs": (rival[:, None, 0] - other[None, :, 0]).ravel().tolist()}


def join(a):
    got = {(s, h, c): load_parts(a.parts, f"{s}_{h}_{c}") for s, h, c in dict.fromkeys(p[:3] for p in PARTS)}
    got.update({(s, h, c): load_parts(a.parts1, f"{s}_{h}_{c}_0") for s, h in (("best", "both"), ("two", "T1"), ("two", "FLAIR")) for c in "RE"})
    gap, far = {"reads": 0.0, "bias as now": 0.0, "nothing adjusted": 0.0}, lambda p, q: float(np.abs(p - q).max())
    for (s, h, c), rows in got.items():
        old = read(a.parts304, f"{s}_{h}_A")
        assert set(old) == set(rows), (s, h, c)
        gap["nothing adjusted"] = max(gap["nothing adjusted"], *(far(v["price"], old[x][2]) for x, v in rows.items()))
        if c in ("A", "image"):
            old = read(a.parts304, f"{s}_{h}_{c}")
            for x, v in rows.items():
                gap["reads"], gap["bias as now"] = max(gap["reads"], far(v["unread"], old[x][1])), max(gap["bias as now"], far(v["bias"][:, 0], old[x][0]))
    mean = {c: np.mean([v["bias"] for v in got["best", "both", c].values()], axis=0) for c in NAMES}
    one = lambda x: lambda c: sum(got["two", h, c][x]["bias"] for h in C.VIEWS) / 2
    both = lambda x: lambda c: got["best", "both", c][x]["bias"]
    out = {"gate": gap, "pairs": {}, "ventricle": {}, "average": {}, "patterns": {}}
    out["control"] = {"nothing adjusted": float(np.mean([v["price"][0] for v in got["best", "both", "X"].values()])), **{way: float(middle(mean["X"][:, j])[0]) for j, way in enumerate(WAYS)}}
    for j, way in enumerate(WAYS):
        for n, c, d in PAIRS:
            for k, pick in (("lesion load, one scan", one(B.LESION)), ("lesion load, both scans", both(B.LESION)), ("84 measures, both scans", mean.get)):
                out["pairs"][f"{n}; {k}; {way}"] = versus({x: pick(x)[:, j] for x in c}, pick(d)[:, j])
            for k, pick in (("one scan", one(F.VENT)), ("both scans", both(F.VENT))):
                out["ventricle"][f"{n}; {k}; {way}"] = versus({x: pick(x)[:, j] for x in c}, pick(d)[:, j])
        out["patterns"][way] = {"lesion load, one scan": ends(middle(sum(got["two", h, "image"][B.LESION]["bias"][:, j] for h in C.VIEWS) / 2)), "lesion load, both scans": ends(middle(both(B.LESION)("image")[:, j]))}
        for c in NAMES:
            rows = got["best", "both", c]
            out["average"][f"{c}; {way}"] = {"bias": ends(middle(mean[c][:, j])), "read": float(np.median(np.mean([1 - v["unread"][:, 0] for v in rows.values()], axis=0))),
                                             "rule": float(np.median(np.mean([v["price"][0] * v["unread"][:, 0] for v in rows.values()], axis=0))),
                                             "spread": float(np.median(np.mean([v["spread"][:, j] for v in rows.values()], axis=0))),
                                             "typical": float(np.median(np.mean([np.sqrt(v["bias"][:, j, 0] ** 2 + v["spread"][:, j] ** 2) for v in rows.values()], axis=0)))}
    reads = lambda c: 1 - middle(np.mean([v["unread"] for v in got["best", "both", c].values()], axis=0))
    out["stage 317"] = {c: {"as stored": ends(reads(c + "raw")), "natural": ends(reads(c)), "gain": ends(reads(c) - reads(c + "raw"))} for c in "WP"}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", gap, flush=True)


def word(v, line):
    x, lo, hi = v["delta"]
    if x >= line and lo > 0 and min(v["pairs"]) > 0:
        return "more bias"
    return "less bias" if x <= -line and hi < 0 and max(v["pairs"]) < 0 else "no clear difference"


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f}"
    g, c, ok = d["gate"], d["control"], M.passed(d["gate"])
    fair = abs(c[GENTLE] - c["nothing adjusted"]) <= M.CONTROL
    lines = ["Gate, against stage 304's saved results: " + ", ".join(f"{k} within {max(v, 1e-12):.1e}" for k, v in g.items()) + (": PASSES" if ok else ": FAILS, nothing is read"),
             f"Control, a code that knows nothing: bias {c[GENTLE]:.3f} with the gentler adjustment, {c['nothing adjusted']:.3f} with nothing adjusted: " + ("PASSES" if fair else "FAILS, nothing is read")]
    if ok and fair:
        lines.append("\nTHE RULE. Both codes with the gentler adjustment: the rival, the other, rival minus other, range over seed pairs. In brackets the same as now")
        for n, versions, other in PAIRS:
            lines.append(f"Pair {n}: {' or '.join(NAMES[x] for x in versions)} against {NAMES[other]}")
            for k, line in LINES.items():
                v, w = d["pairs"][f"{n}; {k}; {GENTLE}"], d["pairs"][f"{n}; {k}; as now"]
                lines.append(f"  {k:24s} {f(v['rival'])}, {f(v['other'])}, {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}: {word(v, line).upper()}   ({f(w['rival'])}, {f(w['other'])}, {s(w['delta'])}: {word(w, line)})" + (f" [{NAMES[v['code']]}]" if len(versions) > 1 else ""))
        lines.append("\nShown beside it. Mean of the 84 measures, both scans: bias as now, same settings, a tenth, a hundredth; R2; the cost rule; how much one study varies and its typical error, gentler")
        for x, label in NAMES.items():
            v = [d["average"][f"{x}; {way}"] for way in WAYS]
            lines.append(f"  {label:26s} " + ", ".join(f"{w['bias'][0]:.3f}" for w in v) + f"; {v[0]['read']:.3f}; {v[0]['rule']:.3f}; {v[2]['spread']:.3f}; {v[2]['typical']:.3f}")
        lines.append("\nLesion load with the scan's 64 main patterns (one scan; both), as now and gentler: " + "; ".join(f"{d['patterns'][w]['lesion load, one scan'][0]:.3f}, {d['patterns'][w]['lesion load, both scans'][0]:.3f}" for w in ("as now", GENTLE)))
        lines.append("Right ventricle, gentler (rival, other, difference)")
        lines += [f"  pair {k.split('; ')[0]}, {k.split('; ')[1]:10s} {f(v['rival'])}, {f(v['other'])}, {s(v['delta'])}" for k, v in d["ventricle"].items() if k.endswith(GENTLE)]
        lines.append("\nStage 317's plain components, R2 of the 84 measures as now: as it read them; in natural proportions; the gain")
        lines += [f"  {NAMES[x]:20s} {f(v['as stored'])}; {f(v['natural'])}; {s(v['gain'])}: " + ("STAGE 317 HAS TO BE READ AGAIN" if v["gain"][0] >= 0.02 else "stage 317 stands") for x, v in d["stage 317"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok and fair


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("part")
    r.add_argument("out")
    r.add_argument("--set", choices=("best", "two"), required=True)
    r.add_argument("--how", choices=B.HOW, required=True)
    r.add_argument("--code", choices=CODES, required=True)
    r.add_argument("--chunk", required=True)
    for flag in ("--measures", *B.FLAGS):
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts1", "--parts304"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    sub.add_parser("list")
    a = p.parse_args()
    {"part": part_cmd, "join": join, "rule": lambda a: rule(a.result, a.out), "list": lambda a: print("\n".join(" ".join(x) for x in PARTS))}[a.cmd](a)


if __name__ == "__main__":
    main()
