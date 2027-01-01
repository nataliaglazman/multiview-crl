"""Stage 468 (rules: NOTES.md): the scoring. Processor only, no training, group numbers only.   python score468.py ADNI OUT [--jobs J]
Reader, people, measures, resamples and bias are stage 462's modules (own418, levels_real418), the changed scans' test is stage 420's (read420.style), all imported as they stand.
Codes: S42, R42 content of S and R; T42 S's style; c42 plain contrastive (333); e42 autoencoder (344). The style's 32 numbers are repeated 16 times, so beside the content they weigh as much as its 512."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import all371 as groups
import levels_real418 as reader
import own418 as own
import read384 as Q
import read420 as X

RUN = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s42_step20000.npz"
FILES = {"c42": "stage333/exports/" + RUN.format("", "aeenc"), "e42": "stage344/exports/" + RUN.format("", "aerecon"), "S42": "stage468/exports/" + RUN.format("style468_", "aeenc"), "R42": "stage468/exports/" + RUN.format("own468_", "aeenc")}
SAID = {"S42": "content of S", "R42": "content of R", "T42": "style of S", "c42": "plain contrastive", "e42": "autoencoder", "S42+T42": "content and style of S", "S42+O42": "content of S, style of others"}
OLD, PAIRS = {"c42": "s42", "e42": "q42"}, (("S42", "c42"), ("R42", "c42"), ("S42", "R42"), ("S42", "e42"), ("R42", "e42"))
LINE, CLEAN, MATCH, USED = .015, .05, .03, .05
COUNT = tuple(map(int, os.environ.get("S468_COUNT", "982,272,5").split(",")))  # other numbers in a test only
SCANNER = ("site", "t1_protocol", "flair_protocol", "phase", "field_strength")


def ends(x):
    """(1 + 1,000,) -> value and 95% interval."""
    return [float(x[0]), *map(float, np.percentile(x[1:], [2.5, 97.5]))]


def word(v, line, up, down):
    return up if v[0] >= line and v[1] > 0 else down if v[0] <= -line and v[2] < 0 else "ABOUT THE SAME" if v[1] > -line and v[2] < line else "CAN'T TELL"


def adds(v):
    return "ANATOMY HIDES IN STYLE" if v[0] >= LINE and v[1] > 0 else "DOES NOT SHOW" if v[2] < LINE else "CAN'T TELL"


def verdict(r):
    """What one seed can decide."""
    out = r["match, S minus R"] == "CLOSER" and r["curve, S minus R"] in ("LESS", "ABOUT THE SAME")
    clean = r["match, S minus plain"] != "LOOSER" and r["curve, S minus plain"] != "MORE"
    go = r["decoder"] == "USES BOTH" and r["reading, S minus plain"] != "WORSE" and (r["reading, S minus plain"] == "BETTER" or (out and clean))
    return {"style out, against R": "STYLE IS OUT" if out else "NOT SHOWN", "against plain": "KEPT AS CLEAN AS PLAIN" if clean else "NOT AS CLEAN", "seeds": "WORTH TWO MORE SEEDS" if go else "NOT WORTH IT AS IT IS"}


def prepare(O, A):
    for f in ("local", "reads", "bias", "parts", "style"):
        (O / f).mkdir(parents=True, exist_ok=True)
    for f in ("people.npz", "own.npz"):
        if not (O / "local" / f).exists():
            (O / "local" / f).symlink_to((A / "stage418five/local" / f).resolve())
    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    if (len(p.y), int(p.held.sum()), len(p.folds)) != COUNT:
        raise SystemExit(f"A CHECK FAILS: other people: {len(p.y)}, {int(p.held.sum())}")
    code = {}
    for n, f in FILES.items():
        x, who = Q.code_file(A / f)
        meta = json.loads(str(np.load(A / f)["meta"]))
        if n in own.SHA and hashlib.sha256((A / f).read_bytes()).hexdigest()[:12] != own.SHA[n]:
            raise SystemExit(f"A CHECK FAILS: another file for {n}")
        if not np.array_equal(np.concatenate(who), ids) or x.shape != (2, len(ids), 512) or not np.isfinite(x).all() or meta["step"] != 20000 or not meta["run"].startswith(Path(f).stem):
            raise SystemExit(f"A CHECK FAILS: {n} is not the expected code")
        code[n] = x
    for n, f in {"S42": "stage468/style/S42", "T42": "stage468/style/S42s", "R42": "stage468/style/R42", "c42": "stage420/style/s42", "e42": "stage420/style/q42"}.items():
        with np.load(A / f"{f}.npz") as d:
            x = {k: np.tile(d[k], 512 // d[k].shape[2]) for k in ("clean", "moved", "curve")}
        if n == "T42":
            code[n] = x["clean"]
        elif not (np.abs(x["clean"] - code[n]) / code[n].std(1, keepdims=True)).max() <= 1e-3:
            raise SystemExit(f"A CHECK FAILS: the unchanged code of {n} is not the exported one")
        X.put(O / f"style/{n}.npz", **x)
    if not (O / "style/truth.npz").exists():
        (O / "style/truth.npz").symlink_to((A / "stage420/style/truth.npz").resolve())
    r, order = np.random.default_rng(468), np.arange(len(p.rows))  # other people's style: exchanged within the scored and within the other people
    for g in (np.flatnonzero(p.held), np.flatnonzero(~p.held)):
        order[g] = r.permutation(g)
    code["O42"], code["Z42"] = code["T42"].copy(), code["S42"].copy()
    code["O42"][:, p.rows], code["Z42"][:, p.rows] = code["T42"][:, p.rows[order]], code["S42"][:, p.rows[order]]
    for n, x in code.items():
        if not (O / f"local/gram_{n}.npz").exists():
            reader.save(O, n, list(x), p)
    return p, code


def read(O, name, how):
    reader.SETS[name] = name.split("+")
    reader.read_one(O, name, how)


def bias(O, name):
    reader.SETS[name] = [name]
    reader.bias_one(O, name)


def score(O, name, how, w, target="whole"):
    r = np.load(O / f"reads/{name}_{how}.npy")
    if r.shape != (1001, 516) or not np.isfinite(r).all():
        raise SystemExit(f"A CHECK FAILS: {name} {how} is not whole")
    return (1 - r[:, :253] if target == "whole" else 1 - r[:, 253:506]) @ w


def gate(O, A, jobs):
    """Plain contrastive and the autoencoder read again; nothing of S or R is read before."""
    from joblib import Parallel, delayed

    Parallel(n_jobs=jobs)(delayed(read)(O, n, h) for n in OLD for h in own.HOWS)
    far = max(float(np.abs(np.load(O / f"reads/{n}_{h}.npy") - np.load(A / f"stage418five/reads/{n}_{h}.npy"))[:, :506].max()) for n in OLD for h in own.HOWS)
    read(O, "Z42", "side")
    shuffled = float(score(O, "Z42", "side", own.measures()["all"])[0])
    if not (far <= 1e-4 and shuffled < .03):
        raise SystemExit(f"A CHECK FAILS: the saved readings come out {far:.1e} away, a shuffled code reads {shuffled:.3f}")
    print("GATE PASSES", far, shuffled, flush=True)
    return {"saved readings, largest distance": far, "shuffled code reads": shuffled}


def match(x, n_train):
    """Stage 188's agreement on new people: the share of one scan's code that ridge predicts from the other's, out of fold within the new people; (1,001,) over resamples of them."""
    new = x[:, n_train:].astype(np.float64)
    n = new.shape[1]
    new = (new - new.mean(1, keepdims=True)) / (new.std(1, keepdims=True) + 1e-12)
    folds, w, got = np.random.default_rng(188).permutation(n) % 5, np.random.default_rng(468).multinomial(n, np.full(n, 1 / n), 1000), []
    w = np.vstack([np.ones(n), w])
    for v in range(2):
        k, y, guess = new[1 - v] @ new[1 - v].T, new[v], np.empty_like(new[v])
        for f in range(5):
            guess[folds == f] = X.ridge(k, y, np.flatnonzero(folds != f), np.flatnonzero(folds == f))
        rest, size = ((y - guess) ** 2).sum(1), (y**2).sum(1)
        got.append(1 - w @ rest / (w @ size - ((w @ y) ** 2).sum(1) / w.sum(1)))
    return np.mean(got, 0)


def scanner(A, O, code):
    """How well site, protocols, phase and field strength are read from both scans of a code, by the paper's reader; R2 over all classes together, (1,001,)."""
    import adni_audit as AU
    import bias304 as F
    from types import SimpleNamespace

    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    info, _ = AU.subjects(A / "bank_n4_64/manifest.csv", A / "stage105/anchors.csv")
    at = np.array([i for i, r in enumerate(p.rows) if ids[r] in info])
    lab = AU.label_codes(info, [ids[r] for r in p.rows[at]])
    out, held = {}, p.held[at]
    w = np.vstack([np.ones(held.sum()), np.random.default_rng(469).multinomial(held.sum(), np.full(held.sum(), 1 / held.sum()), 1000)]).astype(float)
    back = np.full(len(p.rows), -1)
    back[at] = np.arange(len(at))
    q = SimpleNamespace(folds=[(back[a][back[a] >= 0], back[b][back[b] >= 0]) for a, b in p.folds])
    for name in SCANNER:
        y = AU.one_hot(*lab[name])
        y = y[:, (y[held].sum(0) >= 5) & (y[~held].sum(0) >= 5) & (y.sum(0) < len(y) - 9)]
        if y.shape[1] < 2:
            continue
        for n in ("S42", "T42", "R42", "c42", "e42"):
            k = np.zeros((5, len(at), len(at)))
            for v in range(2):
                x = code[n][v][p.rows[at]].astype(np.float64)
                for f, (fit, _) in enumerate(q.folds):
                    z = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)
                    k[f] += z @ z.T
            guess = X.predicted(q, k, np.full(5, 1024.0), y - y.mean(0))[held]
            t = (y - y.mean(0))[held]
            out[f"{name}|{n}"] = 1 - w @ ((t - guess) ** 2).sum(1) / (w @ (t**2).sum(1) - ((w @ t) ** 2).sum(1) / w.sum(1))
    if not all(np.isfinite(x).all() for x in out.values()):
        raise SystemExit("A CHECK FAILS: a scanner reading is not finite")
    return out, len(at)


def exchanged(A, arm):
    """Rise of the rebuilding error over the own-number error, for each scan type and exchange, (1,001,) over resamples of the new people."""
    with np.load(A / f"stage468/errors_{arm}.npz") as d:
        e = {k: d[k] for k in d.files if k != "new"}
    n = e["own"].shape[1]
    w = np.vstack([np.ones(n), np.random.default_rng(470).multinomial(n, np.full(n, 1 / n), 1000)])
    base = {v: w @ e["own"][v] / n for v in range(2)}
    return {f"{k}|{view}": w @ x[v] / n / base[v] - 1 for k, x in e.items() if k != "own" for v, view in enumerate(("T1", "FLAIR"))}, {k: x.mean(1).tolist() for k, x in e.items()}


def main():
    from joblib import Parallel, delayed

    a = argparse.ArgumentParser()
    a.add_argument("adni", type=Path)
    a.add_argument("o", type=Path)
    a.add_argument("--jobs", type=int, default=14)
    a = a.parse_args()
    O, A = a.o, a.adni
    p, code = prepare(O, A)
    checks = gate(O, A, a.jobs)
    names = ("S42", "R42", "T42", "S42+T42", "S42+O42")
    Parallel(n_jobs=a.jobs)(delayed(read)(O, n, h) for n in names for h in own.HOWS)
    Parallel(n_jobs=min(5, a.jobs))(delayed(X.style)(O, n) for n in ("S42", "R42", "T42", "c42", "e42"))
    Parallel(n_jobs=min(4, a.jobs))(delayed(bias)(O, n) for n in ("S42", "R42", "c42", "e42"))
    w = own.measures()
    whole = {"all 253": w["all"], "faintest third": w["faint"], **{g: groups.weights(g) for g in groups.FAMILIES}}
    d = {f"read|{n}|{h}|{g}": score(O, n, h, v) for n in (*names, *OLD) for h in own.HOWS for g, v in whole.items()}
    d |= {f"own part|{n}|{h}|{g}": score(O, n, h, w[k], "own") for n in (*names, *OLD) for h in own.HOWS for g, k in (("all 253", "all"), ("faintest third", "faint"))}
    n_train = int(np.load(O / "local/people.npz")["n_train"])
    for n in ("S42", "R42", "T42", "c42", "e42"):
        d[f"match|{n}"] = match(code[n][:, :, :32] if n == "T42" else code[n], n_train)
        with np.load(O / f"parts/style_{n}.npz") as z:
            for c in ("curve", "moved"):
                d[f"{c}|{n}"] = z[f"{c}|read"].mean(0)
                d[f"{c}, code moves|{n}"] = z[f"{c}|moved"].mean(0)
            for c in ("clean", "curve", "moved"):
                d[f"reading of {c} scans|{n}"] = (1 - z[f"{c}|measures"][:, :253]) @ w["all"]
    for n in ("S42", "R42", "c42", "e42"):
        with np.load(O / f"bias/{n}_0_side.npz") as z:
            for k in ("bias", "usual"):
                d[f"{k}|{n}"] = z[k] @ w["all"]
    scan, people = scanner(A, O, code)
    d |= {f"scanner|{k}": v for k, v in scan.items()}
    errors = {}
    for arm in "SR":
        rise, errors[arm] = exchanged(A, arm)
        d |= {f"rise|{arm}|{k}": v for k, v in rise.items()}
    if not all(x.shape == (1001,) and np.isfinite(x).all() for x in d.values()):
        raise SystemExit("A CHECK FAILS: a draw is missing or not finite")
    np.savez(O / "draws.npz", **d)
    out = answer(d) | {"checks": checks, "people with scanner facts": people, "rebuilding errors, T1 and FLAIR": errors}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines(out)) + "\n")
    print("\n".join(lines(out)) + "\nSCORE DONE", flush=True)


def answer(d):
    """All words from the draws alone; also used by the second look on the PC."""
    r, words = {}, {}
    short = {"c42": "plain", "e42": "autoencoder", "R42": "R", "S42": "S"}
    for x, y in PAIRS:
        t = f"{short[x]} minus {short[y]}"
        for g in ("all 253", "faintest third"):
            v = r[f"reading, {g}, {t}"] = ends(d[f"read|{x}|side|{g}"] - d[f"read|{y}|side|{g}"])
            words[("reading, " if g == "all 253" else "faintest third, ") + t] = word(v, LINE, "BETTER", "WORSE")
        for c, line, up, down in (("curve", CLEAN, "MORE", "LESS"), ("moved", CLEAN, "MORE", "LESS"), ("match", MATCH, "CLOSER", "LOOSER")):
            v = r[f"{c}, {t}"] = ends(d[f"{c}|{x}"] - d[f"{c}|{y}"])
            words[f"{c}, {t}"] = word(v, line, up, down)
        for k in ("bias", "usual"):
            r[f"{k}, {t} (above 0: more bias left)"] = ends(d[f"{k}|{x}"] - d[f"{k}|{y}"])
        for h in ("T1", "FLAIR"):
            r[f"reading, all 253, {h} alone, {t}"] = ends(d[f"read|{x}|{h}|all 253"] - d[f"read|{y}|{h}|all 253"])
        for g in ("all 253", "faintest third"):
            r[f"own parts, {g}, {t}"] = ends(d[f"own part|{x}|side|{g}"] - d[f"own part|{y}|side|{g}"])
    for g in ("all 253", "faintest third"):
        r[f"what S's style adds to its content, {g}"] = ends(d[f"read|S42+T42|side|{g}"] - d[f"read|S42|side|{g}"])
        r[f"the same with other people's style, {g}"] = ends(d[f"read|S42+O42|side|{g}"] - d[f"read|S42|side|{g}"])
    words["style"] = adds(r["what S's style adds to its content, all 253"])
    used = {k: ends(v) for k, v in d.items() if k.startswith("rise|")}
    both = [used[f"rise|S|{k}|{v}"] for k in ("content_of_another_person", "style_of_another_person") for v in ("T1", "FLAIR")]
    words["decoder"] = "USES BOTH" if all(v[0] >= USED and v[1] > 0 for v in both) else "DOES NOT USE BOTH"
    return {"words": words | verdict(words), "differences": r, "rise of the rebuilding error": used, "values": {k: ends(v) for k, v in d.items() if not k.startswith("rise|")}}


def lines(out):
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    return [f"{k}: {v}" for k, v in out["words"].items()] + [""] + [f"{k}: {f3(v)}" for part in ("differences", "rise of the rebuilding error", "values") for k, v in out[part].items()] + ["", json.dumps(out.get("checks", ""))]


if __name__ == "__main__":
    import score468  # so that workers load these functions by name

    score468.main()
