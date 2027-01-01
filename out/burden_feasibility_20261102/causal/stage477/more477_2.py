"""Stage 477, two of the items that RULES.md lists under "Described"; no word hangs on them. (1) The 253 brain measures read from the same codes: does an arm cost anatomy? (2) The amounts and the measures after the appearance is taken out (NP, stage 418's step).
Processor only, nothing trained. Files with a row a person stay in O/more on the cluster.
Second version, 30 Dec, after the first one stopped at its check (a): the 253 measures are now averaged as the paper does (their four families alike, weights477.json); the first took the plain mean, which is .0125 lower. The readings are the same; the changed scans' codes in O/more are used again.
  python more477_2.py copies TAG V O --adni A     500 training people's scans, each three times with another brightness curve and place (stage 418's random numbers), through one network of scan type V (0: T1, 1: FLAIR)
  python more477_2.py read TAG O --adni A         from the last codes, as they are and after NP -> O/more2/TAG.npz, draws of group numbers only
  python more477_2.py table O --adni A            the checks, then O/more2.txt and O/more2.json
Checks: (a) the 253 measures from the fine-detail networks trained without spots come back as known (stages 418, 478) within .001; (b) NP of the one with seed 42 gives stage 418's cleaned codes within .001; (c) the plain means are the first version's."""
import argparse
import json
from pathlib import Path

import numpy as np

import read477 as R
import run477 as T
import styleout418 as P
import style420 as S

CLEAN, SPOTS = "bank_n4_96", "stage355/bank_spots32"
KNOWN = {"NA42": {"side": .32295, "T1": .31503, "FLAIR": .27444}, "NA1": {"side": .31947, "T1": .31385, "FLAIR": .27235}, "NA2": {"side": .31902, "T1": .31369, "FLAIR": .2705}}   # stage 478, results/answer.json
CLEANED = {"NA42": "stage418style/style_run/style/q42x.npz"}
HOWS = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}
GROUPS, WEIGHTS = (lambda d: (d["groups"], np.array(d["weights"])))(json.loads(Path(__file__).with_name("weights477.json").read_text()))
SHOWN = ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness", "hippocampus volume, left and right", "ventricles")


def run_of(tag):
    if tag[0] == "U":
        return T.partner(tag[1:])
    if tag == "NA42":
        return f"{R.HEAD}aimlocal418_small256w0_{R.TAIL}42"
    return T.name(tag[0], tag[1:])


def network(folder, v, edge):
    import torch
    import warm

    step = R.LAST if not folder.name.startswith(R.HEAD) else 20000
    s = torch.load(folder / f"model_{step:05d}.pt", map_location="cpu")
    assert s["step"] == step
    p = ("encoder.", "encoder_v1.")[v]
    net = warm.FlatEncoder(1, edge, R.UNITS)
    net.load_state_dict({k.removeprefix(p): x for k, x in s["model"].items() if k.startswith(p)})
    return net.eval()


def save(path, x):
    new = path.with_name(f".{path.name}")
    with open(new, "wb") as f:
        np.save(f, x) if path.suffix == ".npy" else np.savez(f, **x)
    new.rename(path)


def copies(tag, v, O, adni):
    import torch
    import warm

    bank = np.load(adni / (CLEAN if tag[0] == "N" else SPOTS) / f"train_{R.VIEWS[v]}.npy", mmap_mode="r")
    chosen = np.sort(np.random.default_rng(0).choice(len(bank), min(P.PEOPLE, len(bank)), replace=False))
    net, new, out = network(adni / "runs" / run_of(tag), v, bank.shape[-1]), np.random.default_rng([418, 31, v]), np.empty((len(chosen), P.COPIES, R.UNITS), np.float32)
    with torch.no_grad():
        for m in range(P.COPIES):
            for i in range(0, len(chosen), 32):   # stage 418's blocks: its random numbers depend on them
                x = torch.from_numpy(np.asarray(bank[chosen[i:i + 32]], np.float32))[:, None]
                x = warm.jitter(S.curve(x, np.exp(new.uniform(-P.POWER, P.POWER, len(x)))), P.SHIFT, P.TURN, new)
                out[i:i + len(x), m] = np.concatenate([net(y).flatten(1).numpy() for y in x.split(4)])
    save(O / f"more/copies_{tag}_{v}.npy", out)
    print(f"COPIED {tag} {v}", flush=True)


def np_of(both, n, O, tag):
    """The codes after NP, standardised as in stage 418, and how many directions were taken out."""
    out, taken = [], []
    for v in range(2):
        mean, sd = both[v][:n].mean(0), both[v][:n].std(0) + 1e-12
        z = (both[v] - mean) / sd
        d, e, _ = P.style_directions(z[:n], (np.load(O / f"more/copies_{tag}_{v}.npy") - mean) / sd)
        out.append(z - (z @ d) @ e)
        taken.append(d.shape[1])
    return np.stack(out), taken


def measures(both, p):
    """The paper's reader (score260, "wide"), as read384.read_one: (1,001 draws of people, groups of measures) mean R2, for both scans side by side, T1, FLAIR; group 0 is the paper's mean of all 253, its four families alike."""
    import bias304 as F
    import read384 as Q
    import score260

    grid, m, k = score260.GRIDS["wide"], (p.y - p.y.mean(0)) / p.y.std(0), np.zeros((2, len(p.folds), len(p.rows), len(p.rows)))
    for v in range(2):
        for f, (fit, _) in enumerate(p.folds):
            z = both[v][p.rows]
            z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
            k[v, f] = z @ z.T
    out = {}
    for how, vs in HOWS.items():
        pred = np.zeros(m.shape)
        for f, (fit, new) in enumerate(p.folds):
            pred[new] = score260.kprime_columns(Q.kernel_of(k[list(vs), f].sum(0), len(vs) * both.shape[2], fit, new, grid), m[fit], grid["ridge"])[0]
        out[how] = (1 - F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])) @ WEIGHTS
    return out


def read(tag, O, adni):
    import read384 as Q
    import score260

    score260.CURRENT["label"] = tag
    q, p = R.Reader(adni), Q.people_of(adni / "stage384", "all")
    file = R.files_of(adni, tag)
    both = q.codes(file[max(file)], max(file))
    got = {f"as it is, {k}": x for k, x in measures(both, p).items()}
    if (O / f"more/copies_{tag}_0.npy").exists():
        after, taken = np_of(both, q.n, O, tag)
        if tag in CLEANED:
            with np.load(adni / CLEANED[tag]) as d:
                got["distance to stage 418"] = np.abs(d["clean"] - after).max()
        got |= {f"NP, {k}": x for k, x in measures(after, p).items()} | {"taken": taken}
        if tag[0] != "N":
            got |= {f"NP, amount, {R.VIEWS[v]}": q.r2(after[v], q.own) for v in range(2)}
    save(O / f"more2/{tag}.npz", got)
    print(f"READ {tag}", flush=True)


def table(O, adni):
    got = {f.stem: dict(np.load(f)) for f in sorted((O / "more2").glob("*.npz"))}
    plain, first = GROUPS.index("253, plain mean"), {t: dict(np.load(O / f"more/{t}.npz")) for t in got}
    apart = max(float(np.abs(got[t][k][:, plain] - first[t][k]).max()) for t in got for k in got[t] if k.split(", ")[-1] in HOWS)
    whole = {t: {k: x for k, x in g.items() if k.split(", ")[-1] in HOWS} for t, g in got.items()}
    got = {t: {k: x[:, 0] if k in whole[t] else x for k, x in g.items()} for t, g in got.items()}
    missing = sorted(set(KNOWN) - set(got))
    if missing:
        (O / "more2.txt").write_text(f"CHECK FAILS: {', '.join(missing)} not read\n")
        return print("MORE FAILS")
    bad = [f"{t}, {k}: {got[t][f'as it is, {k}'][0]:.4f} instead of {x:.4f}" for t, y in KNOWN.items() for k, x in y.items() if not abs(got[t][f"as it is, {k}"][0] - x) <= .001]
    bad += [f"NP of {t} is {got[t]['distance to stage 418']:.1e} away from stage 418's" for t in CLEANED if not got[t]["distance to stage 418"] <= .001]
    bad += [f"the plain means are {apart:.1e} away from the first version's"] * (not apart <= 1e-9)
    main = {t: np.load(O / f"parts/{t}.npz")["r"][-1, :, 0] for t in got if t[0] != "N"}
    out = {"checks failed": bad, "plain means, distance to the first version": apart, "NP against stage 418": {t: float(got[t]["distance to stage 418"]) for t in CLEANED}, "runs": {}, "arms": {}}
    end = lambda x: [float(x[0]), *(float(y) for y in np.percentile(x[1:], [2.5, 97.5]))]
    for t in main:
        g = got[t]
        out["runs"][t] = {"amount as it is": main[t].tolist(), "amount after NP": [end(g[f"NP, amount, {v}"]) for v in R.VIEWS], "directions taken out": g["taken"].tolist(), **{f"253 measures {w}": {k: float(g[f"{w}, {k}"][0]) for k in HOWS} for w in ("as it is", "NP")}}
    for a in "ABCD":
        mine = [t for t in main if t[0] == a]
        if mine:
            out["arms"][a] = {"copies": len(mine)}
            for w in ("as it is", "NP"):
                x = np.stack([got[t][f"{w}, side"] - got[f"U{t[1]}"][f"{w}, side"] for t in mine])
                parts = np.stack([whole[t][f"{w}, side"] - whole[f"U{t[1]}"][f"{w}, side"] for t in mine]).mean(0)
                out["arms"][a][f"{w}, by group, minus the usual network"] = {g: end(parts[:, GROUPS.index(g)]) for g in SHOWN}
                out["arms"][a][f"{w}, by group"] = {g: float(np.mean([whole[t][f"{w}, side"][0, GROUPS.index(g)] for t in mine])) for g in SHOWN}
                out["arms"][a][w] = {"253 measures": float(np.mean([got[t][f"{w}, side"][0] for t in mine])), "minus the usual network": end(x.mean(0)), "copies apart": x[:, 0].tolist()}
    (O / "more2.json").write_text(json.dumps(out, indent=1))
    L = [f"CHECK FAILS: {b}" for b in bad] or [f"CHECKS PASS: the known readings come back within .001; NP gives stage 418's cleaned codes within {out['NP against stage 418']['NA42']:.1e}; the plain means are the first version's within {apart:.1e}"]
    L += ["described only, no word hangs on it", "", "run | amount as it is T1, FLAIR | after NP T1, FLAIR | directions taken out | 253 measures as they are: both, T1, FLAIR | after NP"]
    f3 = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    for t, x in out["runs"].items():
        L.append(f"{t} | {x['amount as it is'][0]:+.3f}, {x['amount as it is'][1]:+.3f} | {f3(x['amount after NP'][0])}, {f3(x['amount after NP'][1])} | {x['directions taken out']} | " + " | ".join(", ".join(f"{x[f'253 measures {w}'][k]:.3f}" for k in HOWS) for w in ("as it is", "NP")))
    L += ["", "arm | copies | 253 measures (both scans), minus the usual network of the same seed; as they are; after NP on both sides (interval: draws of people only)"]
    for a, x in out["arms"].items():
        L.append(f"{a} | {x['copies']} | " + " | ".join(f"{x[w]['253 measures']:.3f}, {f3(x[w]['minus the usual network'])} ({' '.join(f'{y:+.3f}' for y in x[w]['copies apart'])})" for w in ("as it is", "NP")))
    L += ["", "arm | as they are, both scans, by group of measures: reading, minus the usual network"]
    L += [f"{a} | " + "; ".join(f"{g} {x['as it is, by group'][g]:.3f}, {f3(x['as it is, by group, minus the usual network'][g])}" for g in SHOWN) for a, x in out["arms"].items()]
    (O / "more2.txt").write_text("\n".join(L) + "\n")
    print("MORE FAILS" if bad else "MORE DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("copies", "read", "table"))
    q.add_argument("rest", nargs="+")
    q.add_argument("--adni", type=Path, required=True)
    a = q.parse_args()
    if a.what == "copies":
        copies(a.rest[0], int(a.rest[1]), Path(a.rest[2]), a.adni)
    elif a.what == "read":
        read(a.rest[0], Path(a.rest[1]), a.adni)
    else:
        table(Path(a.rest[0]), a.adni)
