"""Stage 400, the CPU job (rules in causal/stage400/NOTES.md): what is read from averages of our region networks' inner layers in small pieces. Nothing is trained.

  python read400.py prepare O --adni A FLAGS [--jobs J]    # gate R1 (people), the own parts, the cuts to 512
  python read400.py grams O --adni A --jobs J              # products between people, stage 384's arithmetic for very long sets
  python read400.py arms O --adni A --jobs J               # every arm: gate arms first, gate R2 (stage 384's four numbers again), then the rest
  python read400.py result O --adni A                      # draws.npz, report.json, rule.txt

The reader, folds, people, resamples and penalty grid are stage 384's (read384.py, imported). Files with one row a person stay in O on the cluster; draws.npz holds, for each arm and copy,
the mean R2 of groups of measures over the 272 people and 1,000 resamples of them: group results.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import read384 as Q

RUNS = ("c0", "c1", "c2", "a", "u0", "u1", "u2")
OLD = ("Wc0", "Wc1", "Wc2", "Wa", "Wu", "Sf", "Uf", "Rc0", "Rc1", "Rc2", "Ra", "S")  # stage 384's sets, its saved products
AGAIN = ("Wu", "Uf")  # their products made again here from the saved numbers
SETS = [*(f"{form}{r}" for r in RUNS for form in ("p8", "p4", "b4")), *(f"k4{r}" for r in ("c0", "c1", "c2", "a")), "Wu1", "Wu2", *(f"again{k}" for k in AGAIN)]
three = lambda form: [[p.replace("#", str(i)) for p in form.split("+")] for i in range(3)]
ARMS = {"last layer, contrastive": three("Wc#"), "last layer, autoencoder": [["Wa"]], "last layer, untrained": [["Wu"], ["Wu1"], ["Wu2"]],
        "4 mm, contrastive": three("p4c#"), "4 mm, autoencoder": [["p4a"]], "4 mm, untrained": three("p4u#"),
        "8 mm, contrastive": three("p8c#"), "8 mm, autoencoder": [["p8a"]], "8 mm, untrained": three("p8u#"),
        "4 mm largest, contrastive": three("b4c#"), "4 mm largest, autoencoder": [["b4a"]], "4 mm largest, untrained": three("b4u#"),
        "SimCLR": [["Sf"]], "SimCLR's random twin": [["Uf"]],
        "4 mm cut, contrastive": three("k4c#"), "4 mm cut, autoencoder": [["k4a"]], "codes, contrastive": three("Rc#"), "codes, autoencoder": [["Ra"]],
        "codes + 4 mm cut, contrastive": three("Rc#+k4c#"), "codes + 4 mm cut, autoencoder": [["Ra", "k4a"]],
        "two copies of the codes": [["Rc0", "Rc1"], ["Rc0", "Rc2"], ["Rc1", "Rc2"]], "codes + SimCLR": three("Rc#+S"),
        "again: last layer, untrained": [["againWu"]], "again: SimCLR's random twin": [["againUf"]]}
WAS = {"last layer, contrastive": "Wc", "last layer, untrained": "Wu", "SimCLR": "Sf", "SimCLR's random twin": "Uf", "again: last layer, untrained": "Wu", "again: SimCLR's random twin": "Uf"}
KEEP, LINE, HALF, MAIN = .002, .02, .5, "253, families alike"
OWN = "12 medial temporal measures, own parts"


def weights_of_groups():
    """{group: weight of each of the 253 + 12 columns}"""
    g = {k: np.r_[v, np.zeros(12)] for k, v in Q.groups().items()}
    return g | {OWN: np.r_[np.zeros(253), np.full(12, 1 / 12)]}


def prepare(a):
    import all371 as X
    import both304 as B
    import score305 as S
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    (O / "local").mkdir(parents=True, exist_ok=True)
    who = np.load(A / "stage384/ids.npy").astype(str)
    _, ids = Q.code_file(A / Q.CODES["Rc0"])
    if not (np.array_equal(np.load(O / "ids.npy").astype(str), who) and np.array_equal(np.concatenate(ids), who)):
        raise SystemExit("R1 FAILS: other people than stage 384's, or another order")
    with np.load(A / "stage384/local/people.npz") as d:
        old = dict(d)
    people = [ids[0], np.concatenate(ids[1:])]
    names, rows, y, held, seed = X.table(people, a)
    y = y[:, [names.index(x) for x in X.NAMES]]
    if not (np.array_equal(rows, old["rows"]) and np.array_equal(held, old["held"]) and np.abs(y - old["y"]).max() <= 1e-9 and seed == old["seed"]):
        raise SystemExit("R1 FAILS: the people or their measures are not stage 384's")
    named, rows2, own, _, _ = B.table("own", people, a)
    if not np.array_equal(rows2, rows):
        raise SystemExit("R1 FAILS: the own parts have other people")
    own = own[:, [list(named).index(n) for n in S.GROUPS["medial temporal"]]]
    if own.shape != (len(rows), 12) or not np.isfinite(own).all():
        raise SystemExit("R1 FAILS: the own parts")
    np.savez(O / "local/people.npz", **(old | {"y": np.hstack([old["y"], own])}))
    for k in OLD:
        link = O / f"local/gram_{k}.npz"
        if not link.exists():
            link.symlink_to((A / f"stage384/local/gram_{k}.npz").resolve())
    n_train = int(old["n_train"])

    def one(run, g):
        with np.load(O / f"avg/{run}_{g}.npz") as d:
            x = d["p4"]
        if not np.isfinite(x).all():
            raise SystemExit(f"R3 FAILS: the averages of {run} {g} are not finite")
        return Q.top(x.reshape(2, x.shape[1], -1), n_train)

    for k in ("c0", "c1", "c2", "a"):
        if not (O / f"local/k4{k}.npy").exists():
            np.save(O / f"local/k4{k}.npy", np.concatenate(Parallel(n_jobs=a.jobs)(delayed(one)(k, g) for g in Q.REGIONS), axis=2))
    print(f"PREPARED {len(rows)} people, {int(held.sum())} scored", flush=True)


def chunks_of(O, A, block):
    """The set's numbers in pieces (2, 1552, columns)."""
    form, run = block[:2], block[2:]
    if form in ("p4", "p8", "b4"):
        with np.load(O / "pieces.npz") as d:
            region, largest = d["pieces"][:, 0], d["largest"]
        for i, g in enumerate(Q.REGIONS):
            with np.load(O / f"avg/{run}_{g}.npz") as d:
                x = d["p8" if form == "p8" else "p4"]
            if form == "b4":
                x = x[:, :, largest[region == i]]
            yield x.reshape(2, x.shape[1], -1)
    elif form == "k4":
        yield np.load(O / f"local/{block}.npy")
    elif block in ("Wu1", "Wu2"):
        for g in Q.REGIONS:
            with np.load(O / f"layers/u{block[-1]}_{g}.npz") as d:
                yield d["x"]
    else:
        yield from Q.chunks_of(A / "stage384", A, block.removeprefix("again"))


def gram(O, A, block):
    """read384.gram for the 982 people, both scans: every column scaled on the fold's reading people and, in very long sets, held within 20."""
    out = O / f"local/gram_{block}.npz"
    if out.exists():
        return
    t0, p, very_long = time.time(), Q.people_of(O, "all"), block[:2] != "k4"
    n, k, wide = len(p.rows), np.zeros((2, 5, len(p.rows), len(p.rows))), np.zeros((2, 5))
    for piece in chunks_of(O, A, block):
        if not np.isfinite(piece).all():  # a column with a missing number would be dropped as flat, not seen
            raise SystemExit(f"R3 FAILS: {block} is not finite")
        for v in range(2):
            x = np.asarray(piece[v], dtype=np.float64)[p.rows]
            for f, (fit, _) in enumerate(p.folds):
                z = x
                if very_long:
                    sd = x[fit].std(0)
                    on = sd > Q.FLAT
                    z = Q.tidy((x[:, on] - x[fit][:, on].mean(0)) / sd[on])
                z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
                if very_long:
                    z = Q.tidy(z)
                k[v, f] += z @ z.T
                wide[v, f] += z.shape[1]
    real = wide.copy()
    for v, f in np.argwhere(wide > Q.LONG):
        k[v, f] *= Q.SHORT / wide[v, f]
        wide[v, f] = Q.SHORT
    if not np.isfinite(k).all():
        raise SystemExit(f"R3 FAILS: {block} is not finite")
    new = out.with_name(f".{block}.{os.getpid()}.npz")
    np.savez(new, **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)}, real=real)
    os.replace(new, out)
    print(f"GRAM {block}: {time.time() - t0:.0f} s, {real.mean():.0f} columns a scan", flush=True)


def grams(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(gram)(a.o, a.adni, b) for b in sorted(SETS, key=lambda b: b[0] not in "Wa"))
    print("GRAMS", len(SETS), flush=True)


def file_of(O, arm, run):
    return O / "parts" / f"{list(ARMS).index(arm):02d}_{run}.npz"


def part(O, arm, run):
    """read384.read_one with both scans side by side; also how often a penalty or a width sits at the end of its grid."""
    import bias304 as F
    import score260

    path = file_of(O, arm, run)
    if path.exists():
        return
    t0, p, grid = time.time(), Q.people_of(O, "all"), score260.GRIDS["wide"]
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    k, wide = Q.joined(O, ARMS[arm][run], "side", "all")
    pred, at_end = np.zeros(m.shape), np.zeros(5)
    for f, (fit, out) in enumerate(p.folds):
        pred[out], best, first = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])
        g, al = best // len(grid["alphas"]), best % len(grid["alphas"])
        ridge = np.array(grid["ridge"])
        at_end += [np.mean(x) / 5 for x in (np.isclose(first, ridge[0]), np.isclose(first, ridge[-1]), al == 0, al == len(grid["alphas"]) - 1, (g == 0) | (g == len(grid["gammas"]) - 1))]
    x = F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])
    if not np.isfinite(x).all() or x.shape[1] != 265:
        raise SystemExit(f"R3 FAILS: {arm} {run} is not finite")
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, unread=x, at_end=at_end)
    os.replace(new, path)
    print(f"ARM {arm} {run}: {time.time() - t0:.0f} s", flush=True)


def reading(O, arm):
    """R2, (copies, 1 + resamples, 265)."""
    return 1 - np.stack([np.load(file_of(O, arm, r))["unread"] for r in range(len(ARMS[arm]))])


def gate(O, A):
    """R2: stage 384's readings again, each copy, within .002; the middle of three copies as it was given there."""
    w, was, out = weights_of_groups()[MAIN], json.loads((A / "stage384/result.json").read_text())["codes"], {}
    for arm, k in WAS.items():
        there = was[f"{k}; both scans"]["copies"]
        here = (reading(O, arm)[: len(there), 0] @ w).tolist()  # stage 384 had one untrained copy, seed 42
        out[arm] = {"stage 384": there, "here": here, "largest distance": max(abs(p - q) for p, q in zip(there, here))}
    out["passes"] = all(v["largest distance"] <= KEEP for v in out.values())
    return out


def arms(a):
    from joblib import Parallel, delayed

    O = a.o
    (O / "parts").mkdir(exist_ok=True)
    todo = [(k, r) for k in ARMS for r in range(len(ARMS[k]))]
    first = [t for t in todo if t[0] in WAS]
    Parallel(n_jobs=a.jobs)(delayed(part)(O, *t) for t in first)
    got = gate(O, a.adni)
    (O / "gate.json").write_text(json.dumps(got, indent=1))
    if not got["passes"]:
        raise SystemExit(f"R2 FAILS: stage 384's readings do not come out again: {got}")
    Parallel(n_jobs=a.jobs)(delayed(part)(O, *t) for t in todo if t not in first)
    print("ARMS", len(todo), flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def copies(x):
    """(copies, 1 + 1000) -> (1 + 1000,): the mean over the copies; in each draw the people and the copies are drawn again, the same copies in every arm of three."""
    if len(x) == 1:
        return x[0]
    pick = np.random.default_rng(400).integers(0, 3, (x.shape[1] - 1, 3))
    return np.r_[x[:, 0].mean(), x[pick, np.arange(1, x.shape[1])[:, None]].mean(1)]


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def word1(gain, training):
    if gain[0] >= LINE and gain[1] > 0:
        return "GAINS" if training[1] > 0 else "A BETTER WAY OF READING, NOT SOMETHING THAT TRAINING ADDED"
    return "NO GAIN WORTH HAVING" if gain[2] < LINE else "CAN'T TELL"


def word2(share, least_gap):
    if least_gap <= 0:  # SimCLR's twin is not ahead of our last layer in every resample: a share has no meaning
        return "CAN'T TELL"
    return "MOSTLY THE WAY OF READING" if share[1] > HALF else "MOSTLY THE LARGER NETWORK" if share[2] < HALF else "CAN'T TELL"


def answers(line):
    """line(arm) -> (1 + 1000,) of the main score."""
    gain, training = ends(line("4 mm, contrastive") - line("last layer, contrastive")), ends(line("4 mm, contrastive") - line("4 mm, untrained"))
    gap = line("SimCLR's random twin") - line("last layer, untrained")
    share = ends((line("4 mm largest, untrained") - line("last layer, untrained")) / gap)
    return {"question 1": {"gain": gain, "trained minus untrained": training, "word": word1(gain, training)},
            "question 2": {"share": share, "gap": ends(gap), "smallest gap of a resample": float(gap.min()), "word": word2(share, float(gap.min()))}}


BESIDE = [("4 mm, untrained", "last layer, untrained"), ("last layer, contrastive", "last layer, untrained"), ("8 mm, contrastive", "8 mm, untrained"), ("8 mm, contrastive", "last layer, contrastive"), ("8 mm, contrastive", "4 mm, contrastive"),
          ("4 mm largest, contrastive", "4 mm, contrastive"), ("4 mm largest, contrastive", "4 mm largest, untrained"), ("SimCLR", "SimCLR's random twin"), ("SimCLR", "4 mm largest, contrastive"), ("SimCLR's random twin", "4 mm largest, untrained"),
          ("4 mm cut, contrastive", "codes, contrastive"), ("codes + 4 mm cut, contrastive", "codes, contrastive"), ("codes + 4 mm cut, contrastive", "two copies of the codes"), ("codes + SimCLR", "codes + 4 mm cut, contrastive"),
          *((f"{k}, autoencoder", f"{k}, contrastive") for k in ("last layer", "4 mm", "8 mm", "4 mm largest", "4 mm cut", "codes", "codes + 4 mm cut")), ("4 mm, autoencoder", "last layer, autoencoder"), ("4 mm, autoencoder", "4 mm, untrained"), ("8 mm, autoencoder", "8 mm, untrained")]


def result(a):
    O, g = a.o, weights_of_groups()
    got = gate(O, a.adni)
    if not got["passes"]:
        raise SystemExit("R2 FAILS")
    draws = {arm: np.stack([reading(O, arm) @ w for w in g.values()], axis=2) for arm in ARMS}  # (copies, 1 + 1000, groups)
    if not all(np.isfinite(x).all() for x in draws.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(list(g)), **{f"arm{i:02d}": x for i, x in enumerate(draws.values())}, arms=np.array(list(ARMS)))
    at = {n: i for i, n in enumerate(g)}
    line = lambda arm, group=MAIN: copies(draws[arm][:, :, at[group]])
    seed42 = lambda arm, group: draws[arm][0, :, at[group]]
    out = {"gates": got, **answers(line), "beside": {}, "arms": {}, "at the end of the grid": {}}
    for new, old in BESIDE:
        one = "autoencoder" in new  # one copy: against seed 42 alone
        out["beside"][f"{new} minus {old}" + (" (seed 42)" if one else "")] = {n: ends(seed42(new, n) - seed42(old, n) if one else line(new, n) - line(old, n)) for n in g}
    for n in g:
        out["question 1"].setdefault("groups", {})[n] = ends(line("4 mm, contrastive", n) - line("last layer, contrastive", n))
        out["question 1"].setdefault("trained minus untrained, groups", {})[n] = ends(line("4 mm, contrastive", n) - line("4 mm, untrained", n))
    for arm in ARMS:
        out["arms"][arm] = {n: ends(line(arm, n)) for n in g} | {"copies": draws[arm][:, 0, at[MAIN]].tolist()}
        out["at the end of the grid"][arm] = dict(zip(("ridge smallest", "ridge largest", "kernel penalty smallest", "kernel penalty largest", "kernel width either end"), np.mean([np.load(file_of(O, arm, r))["at_end"] for r in range(len(ARMS[arm]))], axis=0).round(4).tolist()))
    out["columns a scan"] = {b: float(np.load(O / f"local/gram_{b}.npz")["real"].mean()) for b in SETS}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    q1, q2 = out["question 1"], out["question 2"]
    lines = [f"GATE R2 passes; largest distance {max(v['largest distance'] for v in got.values() if isinstance(v, dict)):.1e}",
             f"QUESTION 1: {q1['word']}: 4 mm minus last layer {f(q1['gain'])}; trained minus untrained {f(q1['trained minus untrained'])}",
             f"QUESTION 2: {q2['word']}: share {q2['share'][0]:.3f} [{q2['share'][1]:.3f}, {q2['share'][2]:.3f}]; gap {f(q2['gap'])}", "", "ARMS: " + "; ".join(g)]
    lines += [f"  {arm:32s} " + " ".join(f"{v[n][0]:.3f}" for n in g) + "  copies " + " ".join(f"{x:.4f}" for x in v["copies"]) for arm, v in out["arms"].items()]
    lines += ["BESIDE (families alike; medial temporal; own parts)"] + [f"  {k}: {f(v[MAIN])}; {f(v['12 medial temporal measures'])}; {f(v[OWN])}" for k, v in out["beside"].items()]
    text = "\n".join(lines) + "\n"
    (O / "rule.txt").write_text(text)
    print(text + "RESULT", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("prepare", "grams", "arms", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    for flag in ("--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs"):
        p.add_argument(flag)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"prepare": prepare, "grams": grams, "arms": arms, "result": result}[a.cmd](a)


if __name__ == "__main__":
    import read400  # so that workers load these functions by name

    read400.main()
