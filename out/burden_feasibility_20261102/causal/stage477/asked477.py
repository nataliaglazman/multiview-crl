"""Stage 477 (RULES.md), step 1: what do the tasks ask for? The implanted amount read from the tasks' own numbers, no network: scans as they are, after one random training move, averaged over eight moves.
  python asked477.py moved O --adni A --view 0|1 --part I/N      the numbers of everybody's scans, unmoved and moved eight times
  python asked477.py read O --adni A                             the paper's reader on them
  python asked477.py result O --adni A                           asked.json, asked.txt: group results only
O holds targets_local.npz and targets_levels.npz (scans with spots) and targets_levels_clean.npz (without). Processor only; files with a row a person stay in O on the cluster."""
import argparse
import json
from pathlib import Path

import numpy as np

import layers409 as L

MOVES, FEW, SHIFT, TURN, NEED, NOTHING, SAME = 8, 16, 1.5, 3.0, .40, .05, .001
KNOWN = {"A as they are": (.017528202779569013, .6811433534914217), "C as they are": (.4687125277454245, .8338623293808556)}   # stage 418's target checks: set a, set d
SETS = ("A", "C")
WAYS = ("as they are", "one move", "eight moves")


def loaded(path):
    """[T1's numbers, FLAIR's] of everybody, as made by the program that learned the patterns; per scan type."""
    with np.load(path) as d:
        x = np.concatenate([d["train"], d["rest"]])
    return np.split(x, 2, axis=1)


def moved(a):
    import fly418
    import levelfly477 as F
    import torch
    import warm

    view, (part, of) = L.VIEWS[a.view], map(int, a.part.split("/"))
    out = a.o / f"numbers/{view}_{part}.npz"
    if out.exists():
        return print("MOVED before")
    flies = [F.of(a.o / f"targets_{k}.npz", c)[a.view] for k, c in (("local", fly418.Fly), ("levels", F.Levels))]
    bank = [np.load(a.adni / f"stage355/bank_spots32/{s}_{view}.npy", mmap_mode="r") for s in L.SPLITS]
    starts = np.cumsum([0, *map(len, bank)])
    blocks = np.array_split(np.arange(0, starts[-1], FEW), of)[part]
    rows, got = [], []
    for i in blocks:   # blocks of 16 people; the moves of a block depend on nothing but its first row
        here = np.arange(i, min(i + FEW, starts[-1]))
        x = torch.from_numpy(np.stack([bank[s][r - starts[s]] for r in here for s in [int(np.searchsorted(starts, r, "right")) - 1]]).astype(np.float32))[:, None]
        rng = np.random.default_rng([477, a.view, int(i)])
        got.append(np.stack([np.hstack([f(y).numpy() for f in flies]) for y in [x, *(warm.jitter(x, SHIFT, TURN, rng) for _ in range(MOVES))]]))
        rows.append(here)
        if len(rows) % 10 == 0:
            L.say(f"{view}, part {part}: {len(rows)} of {len(blocks)} blocks")
    got, rows = np.concatenate(got, 1), np.concatenate(rows)
    if not np.isfinite(got).all():
        L.stop("numbers that are not finite")
    far = float(np.abs(got[0] - np.hstack([loaded(a.o / f"targets_{k}.npz")[a.view] for k in ("local", "levels")])[rows]).max())
    if not far <= 1e-2:
        L.stop(f"unmoved scans get other numbers than when the patterns were learned: {far}")
    new = out.with_name(f".{out.name}")
    np.savez(new, rows=rows, numbers=got.astype(np.float32), far=far)
    new.rename(out)
    print("MOVED", view, part, len(rows), f"{far:.1e}", flush=True)


def numbers(O):
    """Per scan type (1 + 8 moves, everybody, 256 local + 384 of three levels)."""
    out = []
    for view in L.VIEWS:
        parts = [np.load(f) for f in sorted((O / "numbers").glob(f"{view}_*.npz"))]
        rows = np.concatenate([p["rows"] for p in parts])
        if not np.array_equal(np.sort(rows), np.arange(len(rows))):
            L.stop("a part is missing or doubled")
        out.append(np.concatenate([p["numbers"] for p in parts], 1)[:, np.argsort(rows)])
    return out


def read(a):
    import levelfly477 as F
    import look418 as K

    volume, own, _ = L.people(a.adni)
    K.N_FIT = L.N
    r, x = K.Reader(a.o, volume, own, L.N), numbers(a.o)
    if len(x[0][0]) != len(own):
        L.stop("numbers of other people")
    local, levels = (loaded(a.o / f"targets_{k}.npz") for k in ("local", "levels"))
    clean = loaded(a.adni / "stage418p/targets_local.npz"), loaded(a.o / "targets_levels_clean.npz")
    small = lambda p, q: [np.hstack([i[:, :F.LOCAL], j]) for i, j in zip(p, q)]
    take = {"A": lambda y: y[:, :local[0].shape[1]], "C": lambda y: np.hstack([y[:, :F.LOCAL], y[:, local[0].shape[1]:]])}
    r.add("A as they are", local)
    r.add("C as they are", small(local, levels))
    for s in SETS:
        r.add(f"{s} one move", [take[s](y[1]) for y in x])
        r.add(f"{s} eight moves", [take[s](y[1:].mean(0, dtype=np.float64)) for y in x])
    r.add("A no spots", clean[0])
    r.add("C no spots", small(*clean))
    r.wait("the tasks' numbers")
    print("READ DONE", flush=True)


def result(a):
    import levels418 as T

    _, own, _ = L.people(a.adni)
    y, pred, r2, fake = T.table(a.o, own)
    want = [f"{s} {w}" for s in SETS for w in (*WAYS, "no spots")]
    if sorted(r2) != sorted(want):
        L.stop(f"readings missing or too many: {sorted(r2)}")
    bad = [f"{k} reads {r2[k][v]:.4f} from {L.VIEWS[v]}, known {KNOWN[k][v]:.4f}" for k in KNOWN for v in range(2) if not abs(r2[k][v] - KNOWN[k][v]) <= SAME]
    bad += [f"{k}: shuffled amounts are read ({f:.3f})" for k, f in fake.items() if not f <= NOTHING]
    bad += [f"{s} no spots reads {max(r2[f'{s} no spots']):.3f}" for s in SETS if not max(r2[f"{s} no spots"]) <= NOTHING]
    ends = {k: [T.between(y, pred[k][v][:, 0], None) for v in L.VIEWS] for k in want}
    out = {"people": [L.N, len(y)], "reads": r2, "intervals": ends, "shuffled, highest": max(fake.values()), "checks failed": bad, "C is trained": not bad and min(r2["C as they are"]) >= NEED}
    (a.o / "asked.json").write_text(json.dumps(out, indent=1))
    lines = [f"people {L.N} + {len(y)}; shuffled amounts read at most {out['shuffled, highest']:.3f}", "R2 of the implanted amount's own part from the numbers that a task asks for (no network): T1; FLAIR"]
    lines += [f"  {k}: " + "; ".join(T.f3(e) for e in ends[k]) for k in want]
    lines += [f"CHECK FAILS: {b}" for b in bad] or ["CHECKS PASS"]
    lines += ["C IS TRAINED" if out["C is trained"] else "C IS NOT TRAINED"]
    (a.o / "asked.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("moved", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--view", type=int, choices=(0, 1), default=0)
    q.add_argument("--part", default="0/1")
    a = q.parse_args()
    for x in ("arms", "logs", "numbers"):
        (a.o / x).mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
