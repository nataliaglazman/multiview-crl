"""Stage 480 (RULES.md): of what one region shows by itself in both scans, how much does each whole-brain code reach? Stage 388's program check2.py, unchanged, on more codes.
  python share480.py read ADNI O PAIR WAY           one pair of region runs (0, 1, 2), one way (0: T1's regions from FLAIR codes, 1: the reverse): errors a person (stay in O)
  python share480.py mixed ADNI O PART              people shuffled, pair 0, way 0; PART 0 or 1: half of the codes
  python share480.py result O SAVED.json            SAVED: stage 388's out.json. Group results only"""
import json
import sys
from pathlib import Path

import numpy as np

import check2 as C
import load480 as F
import words480 as W

DRAWS, FAR, NOTHING, ENOUGH = 1000, .001, .01, .05
NEW = np.arange(F.TRAIN, F.PEOPLE)
OLD = np.arange(F.TRAIN)
ASK = {"RC 1 mm": "usual 1 mm", "LD 2 mm": "usual 2 mm"}
ALSO = {"RC 2 mm": "usual 2 mm", "LD after NP": "usual 2 mm", "autoencoder + LD": "usual 2 mm", "LD's own numbers": "usual 2 mm"}
SAVED = {"usual 1 mm": "whole", "tuned autoencoder": "extra_tuned_autoencoder"}


def put(path, **x):
    new = path.with_name(f".{path.name}")
    np.savez(new, **x)
    new.rename(path)


def inputs(adni, i, way):
    """The other scan's codes: the next region run, the same in a mixed form, and every whole-brain code of run i."""
    j, o = (i + 1) % 3, 1 - way
    second = F.code(adni, "regions", j)[o]
    return {"second": second, "scrambled": C.scramble(second, OLD, i)} | {k: F.code(adni, k, i)[o] for k in F.KINDS}


def read(adni, O, i, way):
    path = O / f"parts/{i}{way}.npz"
    if path.exists():
        return print("READ before")
    got, own = C.score(F.code(adni, "regions", i)[way], inputs(adni, i, way), NEW)
    put(path, own=own, **{f"{k}|{n}": np.array(e) for k, v in got.items() for n, e in zip(("own", "all"), v)})
    print("READ", i, way, flush=True)


def mixed(adni, O, part):
    path = O / f"parts/mixed{part}.npz"
    if path.exists():
        return print("READ before")
    x = inputs(adni, 0, 0)
    got, _ = C.score(F.code(adni, "regions", 0)[0], {k: x[k] for k in list(x)[part::2]}, NEW, shuffle=1)
    put(path, **{k: C.r2(v[0]) for k, v in got.items()})
    print("READ mixed", part, flush=True)


def ends(x):
    """(3 pairs, 1 + draws) -> mean, low, high, [pairs]; the pairs are drawn again beside the people, as in stage 406."""
    pick = np.random.default_rng([406, 3]).integers(0, 3, (DRAWS, 3))
    again = x[pick, np.arange(1, DRAWS + 1)[:, None]].mean(1)
    return float(x[:, 0].mean()), *map(float, np.percentile(again, [2.5, 97.5])), x[:, 0].tolist()


def result(O, saved):
    parts = {(i, w): dict(np.load(O / f"parts/{i}{w}.npz")) for i in range(3) for w in range(2)}
    shuffled = {k: float(v) for p in range(2) for k, v in np.load(O / f"parts/mixed{p}.npz").items()}
    n = len(NEW)
    who = np.vstack([np.arange(n), np.random.default_rng(480).integers(0, n, (DRAWS, n))])
    kinds = ["second", "scrambled", *F.KINDS]
    r2 = {(k, part): np.stack([np.mean([1 - parts[i, w][f"{k}|{part}"][0][who].sum(1) / parts[i, w][f"{k}|{part}"][1][who].sum(1) for w in range(2)], 0) for i in range(3)]) for k in kinds for part in ("own", "all")}   # (3 pairs, 1 + draws)
    old, bad = json.loads(Path(saved).read_text())["rows"], []
    for k, name in SAVED.items():
        for i in range(3):
            for b, row in (("second", "second"), ("scrambled", "scrambled")):
                was, now = old[i]["own_part"][f"{name}_of_{row}"], r2[k, "own"][i, 0] / r2[b, "own"][i, 0]
                if not abs(was["share"] - now) <= FAR or not abs(was["r2"][1] - r2[b, "own"][i, 0]) <= FAR:
                    bad.append(f"{k}, pair {i}: {now:.4f} of the {b} run, saved {was['share']:.4f}")
    bad += [f"the second region run predicts only {x:.3f} in pair {i}" for i, x in enumerate(r2["second", "own"][:, 0]) if not x >= ENOUGH]
    bad += [f"people shuffled, {k} predicts {x:.3f}" for k, x in shuffled.items() if not x < NOTHING]
    if sorted(shuffled) != sorted(kinds) or not all(np.isfinite(x).all() for x in r2.values()):
        bad.append("a reading is missing or not finite")
    share = {(k, part): r2[k, part] / r2["second", part] for k in kinds for part in ("own", "all")}
    top = lambda x: [float(q) for q in np.percentile(x[1:], [2.5, 97.5])]
    runs = {k: [(float(share[k, "own"][i, 0]), top(share[k, "own"][i])[1], top(r2["scrambled", "own"][i] - r2[k, "own"][i])[0]) for i in range(3)] for k in F.KINDS}
    out = {"checks failed": bad, "shuffled, highest": max(shuffled.values()), "second run predicts": r2["second", "own"][:, 0].tolist(), "questions": {}, "described": {}, "codes": {}}
    for k in ("scrambled", *F.KINDS):
        out["codes"][k] = {"share": share[k, "own"][:, 0].tolist(), "interval": [top(share[k, "own"][i]) for i in range(3)], "mean": ends(share[k, "own"])[:3], "of the scrambled run": (r2[k, "own"][:, 0] / r2["scrambled", "own"][:, 0]).tolist(),
                           "scrambled minus this": [top(r2["scrambled", "own"][i] - r2[k, "own"][i]) for i in range(3)], "share of everything": share[k, "all"][:, 0].tolist()}
    for where, pairs in (("questions", ASK), ("described", ALSO)):
        for k, base in pairs.items():
            d = ends(share[k, "own"] - share[base, "own"])
            out[where][k] = {"rise": d, "word 1": W.rises(d), "word 2": W.lacks(runs[k])}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({' '.join(f'{x:+.3f}' for x in v[3])})"
    lines = [f"CHECK FAILS: {b}" for b in bad] or ["CHECKS PASS"]
    lines += [f"the second region run predicts {', '.join(f'{x:.3f}' for x in out['second run predicts'])} of the regions' own parts; people shuffled: at most {out['shuffled, highest']:.3f}", "", "code | share of it, three pairs | mean | of the scrambled run | share of everything"]
    lines += [f"  {k:20s} {', '.join(f'{x:.3f}' for x in v['share'])} | {f(v['mean'])} | {', '.join(f'{x:.3f}' for x in v['of the scrambled run'])} | {', '.join(f'{x:.3f}' for x in v['share of everything'])}" for k, v in out["codes"].items()]
    for where, title in (("questions", "QUESTIONS"), ("described", "described")):
        lines += ["", title] + [f"  {k} minus {(ASK | ALSO)[k]}: {g(v['rise'])} -> {v['word 1']}; {v['word 2']}" for k, v in out[where].items()]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    if bad:
        return print("\n".join(lines[:len(bad)]) + "\nNOTHING IS READ", flush=True)
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "result":
        result(Path(rest[0]), rest[1])
    else:
        a, O = Path(rest[0]), Path(rest[1])
        (O / "parts").mkdir(parents=True, exist_ok=True)
        {"read": read, "mixed": mixed}[what](a, O, *map(int, rest[2:]))
