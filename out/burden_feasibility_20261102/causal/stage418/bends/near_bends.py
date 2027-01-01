"""bends/RULES.md, part K.   python near_bends.py OUT A | python near_bends.py sim      Group numbers only; saved codes only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def batches(code):
    """An anchor and its 31 nearest in both scans' codes, each number at spread 1 (data/cluster_batches.py)."""
    from data.cluster_batches import nearest_neighbours
    return np.c_[np.arange(len(code)), nearest_neighbours(code, 31)]


def share(x, rows):
    """Variance inside a batch over the variance of all, mean over batches; people without a value are left out, batches with fewer than 8 values too."""
    x = np.asarray(x, float).reshape(len(x), -1)
    y = x[rows]
    n = np.isfinite(y[:, :, 0]).sum(1) >= 8
    return np.nanvar(y[n], 1, ddof=1).mean(0) / np.nanvar(x, 0, ddof=1)


def codes_own(code, rows):
    z = (code - code.mean(0)) / code.std(0)
    lam, vec = np.linalg.eigh(np.cov(z.T))
    s = share(z @ vec[:, ::-1], rows)
    lam = np.maximum(lam[::-1], 0)
    return float(s[:10].mean()), float((s * lam)[lam > 1e-9 * lam[0]].sum() / lam.sum())


def random(n):
    return np.stack([np.random.default_rng(k).choice(n, 32, False) for k in range(n)])


def sim():
    C = Path(__file__).resolve().parents[2]
    for name, f in (("look-alikes", "alikeA_512_6"), ("random batches", "new_512_6")):
        with np.load(C / f"stage413/codes/{f}_course.npz") as d:
            x = np.concatenate(list(d["train_20000"]), 1).astype(float)
        a, b = codes_own(x, batches(x))
        print(f"simulated, trained with {name}, seed 6, step 20,000 ({len(x)} training people): ten loudest directions of the code {a:.2f}, all, weighted by variance {b:.2f}")


def main(out, A):
    import adni_bends as P
    import first_bends as F
    import read384 as Q

    A, out = Path(A), Path(out)
    who = np.load(A / "stage384/ids.npy").astype(str)
    ids = tuple(who[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    r, _, _, side, _ = F.sides(A)
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)[:1121]
    ten = np.argsort(-r)[:10]
    with np.load(A / "stage418three/local/people.npz") as d, np.load(A / "stage418three/local/own.npz") as e:
        rows, cov, at, own = d["rows"], d["cov"], d["at"], e["own"]
    import all371 as X
    faint = np.isin(X.NAMES, json.loads((Path(__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    parts = np.full((1552, 64), np.nan)
    parts[rows] = own[:, faint]
    age = np.full(1552, np.nan)
    age[rows[at]] = cov[:, -2]
    if len(np.unique(cov[:, -1])) != 2 or len(np.unique(cov[:, -2])) < 100 or faint.sum() != 64:
        raise SystemExit("A CHECK FAILS: columns")
    row = {q["subject"]: q for q in csv.DictReader(open(A / "stage105/anchors.csv"))}

    def column(k):
        def one(s):
            try:
                return float(row[s][k])
            except (KeyError, ValueError):
                return np.nan
        return np.array([one(s) for s in who])
    icv, vent, wmh = column("icv"), column("ventricle"), column("wmh")
    things = {"icv": icv, "ventricles": vent, "ventricles, log": np.log(vent), "age": age, "lesion load, log(1 + volume)": np.log1p(wmh)}
    things = {k: v[:1121] for k, v in things.items()}
    parts = parts[:1121]
    lines, line1, line4 = [", ".join(f"{k}: {np.isfinite(v).sum()} people" for k, v in things.items()) + f"; own parts: {np.isfinite(parts[:, 0]).sum()} people"], [], []
    stage, tag, loss, step = P.KIND["usual contrastive"]
    sets = {"random people": None} | {f"seed {s}": Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0][:, :1121] for s in (42, 1, 2)}
    for name, code in sets.items():
        w = random(1121) if code is None else batches(np.concatenate(list(code), 1).astype(float))
        a, d = share(value[:, ten], w), share(parts, w)
        text = f"{name}: (1) ten best shared directions {a.mean():.2f} (" + ", ".join(f"{x:.2f}" for x in a) + ")"
        if code is not None:
            text += "; (2) code's ten loudest {:.2f}, all weighted by variance {:.2f}".format(*codes_own(np.concatenate(list(code), 1).astype(float), w))
            line1.append(a.mean()), line4.append(d.mean())
        lines.append(text + "; (3) " + ", ".join(f"{k} {share(v, w)[0]:.2f}" for k, v in things.items()) + f"; (4) own parts of the faintest 64 {d.mean():.2f}")
    lines += [f"k1 {'HOLDS' if min(line1) >= .60 else 'FAILS'}", f"k2 {'HOLDS' if min(line4) >= .90 else 'FAILS'}"]
    (out / "near.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS K DONE", flush=True)


if __name__ == "__main__":
    sim() if sys.argv[1] == "sim" else main(sys.argv[1], sys.argv[2])
