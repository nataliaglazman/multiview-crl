"""Add-on to stage 424 (rules: RULES.md, frozen before this script): the faintest third's own part, described only. Nothing is trained.

  python faint424.py read O --from FOLDER --own own.npz --function levels_real418.py --jobs J [--codes T S AE ...]    FOLDER: the reading job's (adni/stage404 or adni/stage424)
  python faint424.py result O --from FOLDER                                                                             result.json, result.txt

The reading function is stage 418's read_one, cut out of its file and run as it stands. Files with one row a person stay in O on the cluster."""
import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np

import fair344
import read384 as Q

H = Path(__file__).resolve().parent
KNOWN, HOWS, BOTH = ("T", "S", "AE", "T2", "AE2"), ("T1", "FLAIR", "side"), "side"
NEAR, SAME = .002, 1e-4
WHAT = {"T1": "T1", "FLAIR": "FLAIR", "side": "both scans"}


def stage418(path):
    """Stage 418's read_one, from the text of its file."""
    text = Path(path).read_text()
    (node,) = [x for x in ast.parse(text).body if isinstance(x, ast.FunctionDef) and x.name == "read_one"]
    space = {"Q": Q, "np": np, "os": os, "SETS": {}}
    exec(compile(ast.Module([node], []), str(path), "exec"), space)
    return space["read_one"], space["SETS"]


def one(O, function, name, how):
    read, sets = stage418(function)
    sets[name] = [name]
    read(O, name, how)


def codes_in(folder):
    return [k for k in KNOWN if all((folder / f"local/gram_{k}{i}.npz").exists() for i in range(3))]


def read(a):
    from joblib import Parallel, delayed

    O, have = a.o, codes_in(a.source)
    codes = a.codes or have
    if set(codes) - set(have) or not {"T", "S", "AE"} <= set(codes):
        raise SystemExit(f"asked for {codes}, the folder has {have}")
    for d in ("local", "reads"):
        (O / d).mkdir(parents=True, exist_ok=True)
    for name, f in {"people.npz": a.source / "local/people.npz", "own.npz": a.own, **{f"gram_{k}{i}.npz": a.source / f"local/gram_{k}{i}.npz" for k in codes for i in range(3)}}.items():
        link = O / "local" / name
        if link.is_symlink() and link.resolve() != f.resolve():
            raise SystemExit(f"{name} is another folder's")
        if not link.exists():
            link.symlink_to(f.resolve())
    with np.load(O / "local/people.npz") as d, np.load(O / "local/own.npz") as e:
        if d["y"].shape != e["own"].shape or int(d["held"].sum()) != a.new_people:
            raise SystemExit("the own parts and the measures are not of the same people")
    todo = [(f"{k}{i}", h) for k in codes for i in range(3) for h in HOWS]
    import faint424 as F  # so that workers load the function by name

    Parallel(n_jobs=a.jobs)(delayed(F.one)(O, a.function, *t) for t in todo)
    (O / "codes.json").write_text(json.dumps(codes))
    print("READINGS", len(todo), flush=True)


def result(a):
    import all371 as X

    O, codes = a.o, json.loads((a.o / "codes.json").read_text())
    faint, saved = json.loads((H / "groups419.json").read_text())["groups"]["faint"], json.loads((H / "saved418.json").read_text())
    if len(faint) != 64 or not set(faint) <= set(X.NAMES):
        raise SystemExit("not the list of 64 measures")
    zero, main = np.zeros(253), X.weights(X.COUNTS)
    columns = {"own, faintest third": np.r_[zero, np.isin(X.NAMES, faint) / 64, np.zeros(10)], "own, all 253": np.r_[zero, main, np.zeros(10)], "plain R2, all 253": np.r_[main, zero, np.zeros(10)]}
    x = {(k, h): 1 - np.stack([np.load(O / f"reads/{k}{i}_{h}.npy") for i in range(3)]) for k in codes for h in HOWS}  # (3, 1 + draws, 253 + 253 + 10)
    if not all(np.isfinite(v).all() for v in x.values()):
        raise SystemExit("a reading is not finite")
    # check 1: no other number is given if it fails
    again = {c: float((x["S", BOTH][:, 0] @ columns[c]).mean()) for c in ("own, faintest third", "own, all 253")}
    if not all(abs(v - saved[c]) <= NEAR for c, v in again.items()):
        raise SystemExit("CHECK 1 FAILS, no number is given: S, mean of three copies, reads " + ", ".join(f"{c} {v:.4f} (stage 418: {saved[c]:.4f})" for c, v in again.items()))
    line = {(k, h, c): fair344.drawn(v @ w) for (k, h), v in x.items() for c, w in columns.items()}
    before = json.loads((a.source / "result.json").read_text())["R2"]
    gap = max(abs(float(line[k, BOTH, "plain R2, all 253"][0]) - before[f"{k}; both scans"][0]) for k in codes)
    if not gap <= SAME:
        raise SystemExit(f"CHECK 2 FAILS, no number is given: a plain R2 lies {gap:.1e} from the reading job's")
    C, A = "T2" if "T2" in codes else "T", "AE2" if "AE2" in codes else "AE"
    pairs = {"T - S": ("T", "S"), "T - AE": ("T", "AE"), f"C* - A* ({C} - {A})": (C, A)} | ({"T2 - T": ("T2", "T")} if C == "T2" else {}) | ({"AE2 - AE": ("AE2", "AE")} if A == "AE2" else {})
    ends = lambda v: Q.ends(v, 95.0)
    out = {"check 1, S again, mean of three copies": {c: [v, saved[c]] for c, v in again.items()}, "check 2, largest distance of a plain R2": gap,
           "readings": {f"{k}; {WHAT[h]}; {c}": {"middle": ends(v), "copies": (x[k, h][:, 0] @ columns[c]).tolist()} for (k, h, c), v in line.items()},
           "differences": {f"{n}; {WHAT[h]}; {c}": ends(line[p, h, c] - line[q, h, c]) for n, (p, q) in pairs.items() for h in HOWS for c in columns}}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v, sign="": f"{v[0]:{sign}.4f} [{v[1]:{sign}.4f}, {v[2]:{sign}.4f}]"
    text = ["DESCRIBED ONLY (RULES.md); middle of three copies, 95% interval over people and copies", "check 1, S as in stage 418, mean of three copies: " + ", ".join(f"{c} {v:.4f} (saved {saved[c]:.4f})" for c, v in again.items()), f"check 2, plain R2 as in the reading job: largest distance {gap:.1e}"]
    text += [f"{k}: {f(v['middle'])}; copies {[round(z, 4) for z in v['copies']]}" for k, v in out["readings"].items()] + [f"{k}: {f(v, '+')}" for k, v in out["differences"].items()]
    (O / "result.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text) + f"\nRESULT {len(codes)} codes", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("read", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("--from", dest="source", type=Path, required=True)
    p.add_argument("--own", type=Path)
    p.add_argument("--function", type=Path)
    p.add_argument("--codes", nargs="+", choices=KNOWN)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--new-people", type=int, default=272)
    a = p.parse_args()
    {"read": read, "result": result}[a.what](a)


if __name__ == "__main__":
    main()
