"""Stage 438, the addition (rules: causal/stage438/RULES_ADD.md): the inner layer with 8 mm cells, described only. Stage 437's exporter (export437.py, which uses stage 432's) and the reading function that stage 437
used (read432.read), both unchanged and held to the checksums in inner438.txt. Files with one row a person stay on the cluster.

  python inner438.py export O ADNI T|AE a|b SEED STEPS RUN     at the end of a training job, no graphics card needed: O/inner/TAG/n{SEED}.npz: p8 (2 scans, people, 8,192), code (512)
  python inner438.py read O ADNI --jobs J                      at the end of the reading job: O/inner.json, O/inner.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np


def export(o, adni, model, split, seed, steps, run):
    import export437 as M

    out = o / "inner" / f"{model}_{split}_s{seed}"
    view = out / "view"  # what the exporter expects of a cluster folder, made of links to this run's own files
    name = f"{run}_step{steps:05d}.npz"
    for at, to in (("bank_n4_96", adni / f"stage418n2/{split}/bank_n4_96"), ("stage212", adni / "stage212"), (f"stage404/runs/{run}", o / "runs" / run), (f"stage404/exports/{name}", o / "exports" / name)):
        link = view / at
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(to.resolve())
    if not (out / "ids.npy").exists():
        np.save(out / "ids.npy", np.load(adni / f"stage418n2/{split}/ids.npy").astype(str))
    M.RUN = run  # stage 437's name has a place for the seed; this name is whole
    print(M.one(view, out, seed, steps))
    with np.load(out / f"n{seed}.npz") as d:
        print("INNER LAYER", d["p8"].shape, d["code"].shape)


def one(folder, block):
    import read432

    read432.read(folder, block)


def read(o, adni, jobs):
    import read438 as R
    from joblib import Parallel, delayed

    import inner438

    have, todo = {}, []
    for s in R.splits(o):
        folder = o / f"inner/read_{s}"
        for d in ("parts", "local", "bias_run/local"):
            (folder / d).mkdir(parents=True, exist_ok=True)
        everyone = np.load(adni / f"stage418n2/{s}/ids.npy").astype(str)
        links = {folder / "local/people.npz": o / s / "local/people.npz"}
        for m, seeds in R.copies_of(o, s).items():
            if m not in R.MAIN:
                continue
            have[s, m] = [i for i in seeds if (o / f"INNER_{m}_{s}_s{i}").exists()]
            for i in have[s, m]:
                f = o / f"inner/{m}_{s}_s{i}"
                if not np.array_equal(np.load(f / "ids.npy").astype(str), everyone):
                    raise SystemExit(f"{m}, split {s}, seed {i}: other people than the split's")
                links[folder / f"{m}{i}.npz"] = f / f"n{i}.npz"
                todo += [(folder, f"{form}_{m}{i}") for form in ("p8", "code")]
        for link, to in links.items():
            if not link.is_symlink():
                link.symlink_to(to.resolve())
    missing = [f"{m}, split {s}: {len(v)} of 2 copies" for (s, m), v in have.items() if len(v) < 2]
    whole = [s for s in R.splits(o) if have[s, "T"] and have[s, "AE"]]
    if not whole:
        raise SystemExit("no split has the inner layer of both models: " + "; ".join(missing))
    Parallel(n_jobs=jobs)(delayed(inner438.one)(*t) for t in todo)
    g, raw, far = R.Q.groups(), {}, 0.0
    main = next(iter(g))
    kinds = {k: g[k] for k in (main, *R.Q.groups()) if k == main or k in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")}
    for s in whole:
        for m in R.MAIN:
            seeds = R.copies_of(o, s)[m]
            for form in ("p8", "code"):
                d = [np.load(o / f"inner/read_{s}/parts/{form}_{m}{i}.npz") for i in have[s, m]]
                for scans, hows in R.SCANS.items():
                    raw |= {(s, m, form, scans, k): np.stack([np.mean([(1 - x[h]) @ w for h in hows], 0) for x in d]) for k, w in kinds.items()}
                if form == "code":  # this program's reading of the codes against the job's own
                    far = max(far, *(float(np.abs(x["side"] - np.load(R.Q.file_of(o / s, "all", m, seeds.index(i), "side"))).max()) for x, i in zip(d, have[s, m])))
    if not far <= R.SAME:
        raise SystemExit(f"the codes read otherwise here than in the job itself: {far:.1e}")
    line = {k: R.mean_of(v, k[0]) for k, v in raw.items()}
    pool = lambda f: {**{f"split {s}": R.Q.ends(f(s), 95.0) for s in whole}, "pooled": R.Q.ends(np.mean([f(s) for s in whole], 0), 95.0)}
    out = {"described only": True, "missing": missing, "splits": whole, "codes read as in the job within": far, "values": {}, "T against AE": {}, "lead inside minus lead of the codes": {}}
    name = {"p8": "8 mm layer", "code": "codes"}
    for scans in R.SCANS:
        for k in kinds:
            gap = lambda form, s: line[s, "T", form, scans, k] - line[s, "AE", form, scans, k]
            for form, words in name.items():
                out["values"] |= {f"{m}; {words}; {scans}; {k}": pool(lambda s: line[s, m, form, scans, k]) for m in R.MAIN}
                out["T against AE"][f"{words}; {scans}; {k}"] = pool(lambda s: gap(form, s))
            out["lead inside minus lead of the codes"][f"{scans}; {k}"] = pool(lambda s: gap("p8", s) - gap("code", s))
    (o / "inner.json").write_text(json.dumps(out, indent=1))
    show = lambda v, sign: "; ".join(f"{k} {x[0]:{sign}.4f} [{x[1]:{sign}.4f}, {x[2]:{sign}.4f}]" for k, x in reversed(list(v.items())))
    lines = ["THE INNER LAYER WITH 8 MM CELLS, DESCRIBED ONLY (RULES_ADD.md). R2; the mean of the copies, then of the splits", "missing: " + ("; ".join(missing) or "none"), f"the codes read as in the job itself within {far:.1e}"]
    for title, sign in (("T against AE", "+"), ("lead inside minus lead of the codes", "+"), ("values", "")):
        lines += [title] + [f"  {k}: {show(v, sign)}" for k, v in out[title].items()]
    (o / "inner.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\nINNER READ; {main}, both scans: 8 mm layer {show(out['T against AE'][f'8 mm layer; {R.Q.BOTH}; {main}'], '+')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("export", "read"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path)
    p.add_argument("run", nargs="*")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "export":
        model, split, seed, steps, run = a.run
        export(a.o, a.adni, model, split, int(seed), int(steps), run)
    else:
        read(a.o, a.adni, a.jobs)


if __name__ == "__main__":
    main()
