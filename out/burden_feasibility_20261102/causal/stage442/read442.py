"""Stage 442, the ADNI reading job: how well the new networks' codes read the 253 FreeSurfer measures, beside the networks they started from. Stage 384's reader (read384.py), its people, folds and measures, as
in stage 404 (read404.py). Everything here is described: no line, no word; the questions of RULES.md are answered on the public scans. Nothing is trained; group results only leave the cluster.

T = stage 404's tuned contrastive (before CF, CS), AE = stage 353's tuned autoencoder (before AF, AP). An arm is read with the copies whose job is DONE; with fewer than three its interval holds the people only.

  python read442.py join O ADNI          the people and steps of every code
  python read442.py prepare O ADNI       stage 384's people, and every code's products between people
  python read442.py arms O --jobs J
  python read442.py bias O --jobs J
  python read442.py result O ADNI        result.json, table.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import fair344
import read384 as Q

SEEDS = (42, 1, 2)
STEPS = {"CF": 6700, "AF": 13300, "AP": 13300, "CS": 6700}
OLD = {"T": "stage404/exports/final_s{}_20000.npz", "AE": "stage353/exports/final_s{}_40000.npz"}
PAIRS = (("CF", "T"), ("AF", "AE"), ("CF", "AF"), ("T", "AE"), ("CS", "T"), ("AP", "AE"), ("AF", "AP"), ("CF", "AP"))


def setup(o):
    """The codes and arms that join() found; every worker does this too."""
    copies = json.loads((o / "copies.json").read_text())
    Q.CODES = {"Rc0": Q.CODES["Rc0"]} | {f"{k}{i}": OLD[k].format(s) if k in OLD else f"stage442/exports/{k}_s{s}.npz" for k, seeds in copies.items() for i, s in enumerate(seeds)}
    Q.ARMS = {k: [[f"{k}{i}"] for i in range(len(seeds))] for k, seeds in copies.items()}
    return copies


def join(o, adni):
    import score305 as S

    copies = {k: list(SEEDS) for k in OLD} | {k: [s for s in SEEDS if (o / f"DONE_{k}_s{s}").exists()] for k in STEPS}
    copies = {k: v for k, v in copies.items() if v}
    if not set(copies) & set(STEPS):
        raise SystemExit("no new network is done")
    (o / "copies.json").write_text(json.dumps(copies))
    setup(o)
    ids = S.export_of(adni / Q.CODES["Rc0"])[1]
    for k, path in Q.CODES.items():
        code, who, meta = S.export_of(adni / path)
        if not all(np.array_equal(np.asarray(who[p]).astype(str), np.asarray(ids[p]).astype(str)) for p in ids) or (k != "Rc0" and code["train"].shape[2] != 512):
            raise SystemExit(f"{k} has other people than stage 384's, or not 512 numbers")
        if k[:-1] in STEPS and int(meta["step"]) != STEPS[k[:-1]]:
            raise SystemExit(f"the code {k} is not of its last step")
    print("JOINED", ", ".join(f"{k} {v}" for k, v in copies.items()), flush=True)


def prepare(o, adni):
    setup(o)
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in Q.CODES:
        if b != "Rc0":
            Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read442  # a worker starts with stage 384's own arms

    read442.setup(o)
    read442.Q.arm_part(o, "all", *t)


def bias_of(o, *t):
    import read442

    read442.setup(o)
    read442.Q.bias_part(o, *t)


def work(o, jobs, folder, do, hows):
    from joblib import Parallel, delayed

    copies = setup(o)
    (o / folder).mkdir(exist_ok=True)
    todo = [(k, r, h) for h in hows for k, seeds in copies.items() for r in range(len(seeds))]
    Parallel(n_jobs=jobs)(delayed(do)(o, *t) for t in todo)
    print(folder.upper(), len(todo), flush=True)


def middle(x):
    return fair344.drawn(x) if len(x) == 3 else x.mean(0)  # three copies: the middle one, people and copies drawn again; fewer: their mean, people only


def result(o, adni):
    copies, g = setup(o), Q.groups()
    main, w = next(iter(g.items()))
    out = {"copies": copies, "measures": main, "R2": {}, "each copy": {}, "difference": {}, "bias left, gentler": {}, "bias left, usual": {}, "bias difference, gentler": {}, "bias difference, usual": {}}
    pairs = [(a, b) for a, b in PAIRS if a in copies and b in copies]
    for s, hows in ((Q.BOTH, ("side",)), ("one scan", ("T1", "FLAIR"))):
        x = {k: Q.reading(o, k, s) @ w for k in copies}  # (copies, 1 + draws)
        y, z = ({k: np.mean([[np.load(o / "bias" / f"{k}_{r}_{h}.npz")[key] @ w for r in range(len(v))] for h in hows], axis=0) for k, v in copies.items()} for key in ("bias", "usual"))
        for title, v in (("R2", x), ("bias left, gentler", y), ("bias left, usual", z)):
            for k in copies:
                out[title][f"{k}; {s}"] = Q.ends(middle(v[k]), 95.0)
                if title == "R2":
                    out["each copy"][f"{k}; {s}"] = dict(zip(map(str, copies[k]), v[k][:, 0].tolist()))
            for a, b in pairs:
                out["difference" if title == "R2" else title.replace("left", "difference")][f"{a} - {b}; {s}"] = Q.ends(middle(v[a]) - middle(v[b]), 95.0)
    (o / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [f"DESCRIBED ONLY; {main}; copies {copies}"] + [f"  {t}, {k}: {f(v)}" for t in out if t not in ("copies", "measures", "each copy") for k, v in out[t].items()]
    lines += [f"  each copy, {k}: {({s: round(c, 4) for s, c in v.items()})}" for k, v in out["each copy"].items()]
    (o / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), "\nRESULT", len(out["R2"]), "readings", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "bias", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "arms":
        return work(a.o, a.jobs, "parts", part, Q.HOWS)
    if a.cmd == "bias":
        return work(a.o, a.jobs, "bias", bias_of, ("side", "T1", "FLAIR"))
    return {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)


if __name__ == "__main__":
    main()
