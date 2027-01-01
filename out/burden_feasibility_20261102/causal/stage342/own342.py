"""Stage 342 on ADNI (rules in causal/stage342/NOTES.md): own_region.analyse on the saved 16-region codes, new people only. Nothing is trained. Group results only.

  python own342.py run OUT.json --adni DIR --measures F <bias304's input flags>
  python own342.py rule OUT.json [--out TXT]
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import own_region as R

SETS = [("F16", "side"), ("F16", "T1"), ("F16", "FLAIR"), ("E", "side")]
NAMES = {"F16": "1 mm", "E": "2 mm", "side": "both scans", "T1": "T1 alone", "FLAIR": "FLAIR alone"}
REGIONS, UNITS, SEED = 16, 32, 342
DATA = {}


def by_region(rep, how):
    """A joined code's new people as people x regions x units; the scans go side by side inside each region."""
    held = rep[4]
    assert held.shape[2] == REGIONS * UNITS, "another width"
    x = held.reshape(2, held.shape[1], REGIONS, UNITS).astype(float)
    return {"side": np.concatenate([x[0], x[1]], 2), "T1": x[0], "FLAIR": x[1]}[how]


def job(k):
    name, i = k
    if name == "shuffled":
        return k, R.shuffled([DATA["F16", "side"][i]], DATA["y"], SEED + i)
    return k, R.one_run(DATA[name][i], DATA["z"], SEED)


def cut(o, m):
    return {k: v[..., :m] for k, v in o.items()}


def run(a):
    import bias304 as F
    import both304 as B
    import one339 as O
    import score281 as S

    t0 = time.time()
    codes, ids = {}, None
    for kind in ("F16", "E"):
        codes[kind], got = O.load(a.adni, kind) if kind == "F16" else joined_2mm(a.adni)
        ids = ids or got
        assert all(np.array_equal(x, y) for x, y in zip(ids, got)), "other people, or another order"
    names, rows, y, _, _ = B.table("whole", ids, a)
    want, held = F.measures_of(a.measures), rows >= len(ids[0])
    y, new = y[held][:, [names.index(x) for x in want]], rows[held] - len(ids[0])
    people = np.concatenate(ids).astype(str)
    values, _, _, _ = S.clinical_labels(a, people, list(ids[0].astype(str)))
    age = np.array([values.get(s, {}).get("age", np.nan) for s in ids[1][new].astype(str)], float)
    missing = int(np.isnan(age).sum())
    age = np.where(np.isnan(age), np.nanmean(age), age)
    y = (y - y.mean(0)) / y.std(0)
    DATA["y"], DATA["z"] = y, np.c_[y, (age - age.mean()) / age.std()]
    for kind, how in SETS:
        DATA[kind, how] = [by_region(r, how)[new] for r in codes[kind].values()]
    jobs = [(s, i) for s in SETS for i in range(len(DATA[s]))] + [("shuffled", i) for i in range(3)]
    with Pool(a.workers) as pool:
        got = dict(pool.imap_unordered(job, jobs))
    m = len(want)
    out = {"people": len(y), "measures": want, "age missing": missing, "shuffled": [got["shuffled", i] for i in range(3)], "sets": {}}
    for s in SETS:
        runs = [got[s, i] for i in range(len(DATA[s]))]
        d = R.combine([cut(o, m) for o in runs], y, SEED)
        t = DATA["z"][:, m]
        r2 = lambda p: float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())
        d["age"] = {"all": float(np.mean([r2(o["all"][:, m]) for o in runs])), "leftover, mean region": float(np.mean([r2(o["left"][:, i, m]) for o in runs for i in range(REGIONS)]))}
        d["each run"] = [{k: v for k, v in R.combine([cut(o, m)], y, SEED, 2).items() if k in ("K", "L", "word")} for o in runs]
        out["sets"]["; ".join(s)] = d
    Path(a.out).write_text(json.dumps(out))
    print(f"RUN {len(y)} new people, {m} measures, {time.time() - t0:.0f} s", flush=True)


def joined_2mm(adni):
    import adni_anchors as A

    f = {f"E_s{s}": str(Path(adni) / f"stage305/joined/R512_s{s}.npz") for s in (42, 1, 2)}
    return A.representations(f, {}, [], None)


def rule(a):
    d = json.loads(Path(a.out_json).read_text())
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    lines = [f"{d['people']} new people. Shuffled people read {', '.join(f'{x:.3f}' for x in d['shuffled'])} (bar {R.NULL})"]
    if max(d["shuffled"]) > R.NULL:
        lines.append("THE CHECK FAILS: NOTHING IS READ")
    else:
        for k, v in d["sets"].items():
            kind, how = k.split("; ")
            if "K" not in v:
                lines.append(f"{NAMES[kind]}, {NAMES[how]}: {v['word']}")
                continue
            lines += [f"\n{NAMES[kind]}, {NAMES[how]}: {v['word'].upper() if k == 'F16; side' else 'no verdict (would be: ' + v['word'] + ')'}", f"  kept share K {f(v['K'])} (line {R.KEPT}); own loss L {f(v['L'])} (line {R.LOSS}); {v['measures']} measures"]
            lines += ["  mean R2: " + ", ".join(f"{a} {b:.3f}" for a, b in v["r2"].items()), "  runs: " + "; ".join(f"K {x['K'][0]:.3f} L {x['L'][0]:.3f}" for x in v["each run"]), f"  age: all regions {v['age']['all']:.3f}, one region's leftover {v['age']['leftover, mean region']:.3f}"]
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    for flag in ("--measures", "--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs"):
        r.add_argument(flag, required=True)
    r.add_argument("--workers", type=int, default=15)
    u = sub.add_parser("rule")
    u.add_argument("out_json")
    u.add_argument("--out")
    a = p.parse_args()
    {"run": run, "rule": rule}[a.cmd](a)
