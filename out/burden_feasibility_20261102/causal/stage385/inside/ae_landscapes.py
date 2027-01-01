"""Stage 341's autoencoders on the drawn landscapes, scored by stage 387's own reader and bias program (both imported, unchanged).   python ae_landscapes.py   (needs no graphics card)"""
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage387"))
import score387 as P  # noqa: E402
import numpy as np  # noqa: E402

OLD = Path("/data/natalia/synthetic_banks/stage341")


def codes(folder, step=50000):
    d = np.load(folder / "run.npz")
    return d["codes"][d["steps"].tolist().index(step)]   # run x look x scene x unit


def main():
    import scenes332 as S
    import scenes387 as N
    import read332 as Rd

    for f in ("disc", "stripes"):   # the same pictures and scenes?
        for x in ("05", "10"):
            about = json.loads((OLD / f"rebuild_{f}{x}/run.json").read_text())
            a = N.held_out(f"{f}{x}", N.FACTORS)
            assert about["held_out"] == S.RECORDED[f"{f}{x}"] == a["sha"] and about["seeds"] == list(range(1, 11)) and about["steps"] == 50000 and about["goal"] == "rebuild", (f, x)
        all_, four, j = N.held_out(f"{f}05", N.FACTORS), N.held_out(f"{f}05", N.FOUR[f"{f}05"]), P.FACTORS.index(f)
        print(f, "ALL-11's scoring pictures are the autoencoders':", all_["sha"] == S.RECORDED[f"{f}05"], "| FOUR: first pictures equal", bool((all_["pictures"][:, 0] == four["pictures"][:, 0]).all()), ", second pictures equal", bool((all_["pictures"][:, 1] == four["pictures"][:, 1]).all()),
              "| the faint factor's own part equal in both pictures", bool(np.array_equal(all_["own"][:, j], four["own"][:, j]) and np.array_equal(all_["own2"][:, j], four["own2"][:, j])), flush=True)
    own = N.held_out("disc05", N.FACTORS)["own"]
    sets = {("check", "disc", s): codes(P.RUNS / "ALL-11_disc")[s - 1] for s in (1, 4)}
    sets |= {(x, f, s): codes(OLD / f"rebuild_{f}{x}")[s - 1] for x in ("05", "10") for f in ("disc", "stripes") for s in range(1, 11)}
    with mp.get_context("spawn").Pool(4) as pool:
        def go(keys):
            jobs = [((k, l), own[:, P.FACTORS.index(k[1])], sets[k][l].astype(float), P.STUDIES) for k in keys for l in range(2)]
            b = dict(pool.imap_unordered(P.bias, jobs))
            return {k: [float(Rd.read(sets[k][l], own)[P.FACTORS.index(k[1])]) for l in range(2)] + [b[k, l] for l in range(2)] for k in keys}

        got = go([k for k in sets if k[0] == "check"])
        with open(HERE.parents[1] / "stage387/out/runs.csv") as f:
            old = {int(r["seed"]): r for r in csv.DictReader(f) if r["factor"] == "disc" and r["setting"] == "ALL-11"}
        for (_, _, s), v in got.items():
            was = [float(old[s][c]) for c in ("r2_painted_50k", "r2_ink_50k", "bias_painted_50k", "bias_ink_50k")]
            print("CHECK disc ALL-11 seed", s, "now", [round(q, 4) for q in v], "runs.csv", was, flush=True)
            if max(abs(a - b) for a, b in zip(v, was)) > .0011:
                raise SystemExit("STOPPED: the check does not come back")
        for x, name in (("05", "ae_landscapes.csv"), ("10", "ae_landscapes_x10.csv")):
            got = go([k for k in sets if k[0] == x])
            with open(HERE / name, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["factor", "seed", "r2_painted", "r2_ink", "bias_painted", "bias_ink"])
                w.writerows([k[1], k[2], *(f"{q:.3f}" for q in v)] for k, v in got.items())
            for f in ("disc", "stripes"):
                v = np.array([q for k, q in got.items() if k[1] == f])
                before = np.load(OLD / f"rebuild_{f}{x}/reads.npz")
                r = before["r2"][before["steps"].tolist().index(50000)][:, :, P.FACTORS.index(f)]
                print(f"x 0.{x} {f}: kept by {int((v[:, :2].min(1) >= P.KEEP).sum())} of 10; mean {v.mean(0).round(3).tolist()}; median {np.median(v, 0).round(3).tolist()}; largest gap to stage 341's own reads {abs(v[:, :2] - r).max():.1e}", flush=True)
            print(f"WRITTEN {name}", flush=True)


if __name__ == "__main__":
    main()
