"""Stage 415, the comparison (rules: causal/stage415/NOTES.md). Nothing is trained.

  python read415.py arms O --adni A --jobs J       # gate R1 (people), the codes, gate R2 (a stage 406 code read again), all readings
  python read415.py result O --adni A              # draws.npz, result.json, rule.txt: the answer
  python read415.py bias O --adni A --jobs J       # described: bias left, gate B1 (a stage 406 code's bias again)
  python read415.py biasresult O --adni A          # bias_draws.npz, bias.json, bias.txt

Reader, folds, people, measures, resamples and own parts are stage 406's (read406.py, imported). Files with one row a person stay in O on the cluster.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import read384 as Q
import read400 as R
import read406 as X

SEEDS = (42, 1, 2)
STOP = {42: 14000, 1: 12000, 2: 6000}  # where stage 333's runs had their lowest held-out loss
END, HOWS = 20000, ("side", "T1", "FLAIR")
RUN = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}_step{:05d}.npz"
KINDS = {"m": ("many small matches", "stage415", "small256w4_", "aeenc"), "s": ("one match", "stage333", "", "aeenc"), "q": ("autoencoder", "stage344", "", "aerecon")}
FILES = {f"{k}{t}{s}": f"{d}/exports/" + RUN.format(name, loss, s, END if t == "e" else STOP[s]) for k, (_, d, name, loss) in KINDS.items() for t in "et" for s in SEEDS}
GATE = "c42"  # stage 406's 1 mm contrastive code of seed 42, read and tested for bias again
MAIN, OWN = X.MAIN, X.OWN
LINE_A, LINE_S = .03, .015
BIASED = [GATE, *(f"{k}e{s}" for k in KINDS for s in SEEDS)]


def codes(O, A):
    who = np.load(A / "stage384/ids.npy").astype(str)
    if not (O / "ids.npy").exists():
        np.save(O / "ids.npy", who)
    X.people(O, A)
    for name, f in FILES.items():
        x, ids = Q.code_file(A / f)
        meta = json.loads(str(np.load(A / f)["meta"]))
        if x.shape != (2, len(who), 512) or not np.array_equal(np.concatenate(ids), who) or not np.isfinite(x).all() or meta["step"] != int(f[-9:-4]) or not meta["run"].startswith(f.split("/")[-1][:-4]):
            raise SystemExit(f"R1 FAILS: {name} is not the expected code")
        np.savez(O / f"{name}.npz", code=x)
    with np.load(A / f"stage406/{GATE}.npz") as d:
        np.savez(O / f"{GATE}.npz", code=d["code"])


def part(O, name):
    """read406.part for a code: both scans side by side, and each scan alone."""
    import bias304 as F
    import score260

    path = O / f"parts/{name}.npz"
    if path.exists():
        return
    t0, p, grid = time.time(), Q.people_of(O, "all"), score260.GRIDS["wide"]
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    k, wide, _ = X.products(O, f"code_{name}")
    keep = {}
    for how in HOWS if name != GATE else HOWS[:1]:
        both, width = (k.sum(0), wide.sum(0)) if how == "side" else (k[HOWS.index(how) - 1], wide[HOWS.index(how) - 1])
        pred = np.zeros(m.shape)
        for f, (fit, out) in enumerate(p.folds):
            pred[out], *_ = score260.kprime_columns(Q.kernel_of(both[f], width[f], fit, out, grid), m[fit], grid["ridge"])
        keep[how] = F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])
    if not all(np.isfinite(x).all() and x.shape[1] == 265 for x in keep.values()):
        raise SystemExit(f"R3 FAILS: {name} is not finite")
    if name in BIASED:
        new = O / f"bias_run/local/.{name}.{os.getpid()}.npz"
        np.savez(new, **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
        os.replace(new, O / f"bias_run/local/gram_{name}.npz")
    new = path.with_name(f".{name}.{os.getpid()}.npz")
    np.savez(new, **keep)
    os.replace(new, path)
    print(f"ARM {name}: {time.time() - t0:.0f} s", flush=True)


def arms(a):
    from joblib import Parallel, delayed

    codes(a.o, a.adni)
    (a.o / "parts").mkdir(exist_ok=True)
    part(a.o, GATE)
    far = float(np.abs(np.load(a.o / f"parts/{GATE}.npz")["side"] - np.load(a.adni / f"stage406/parts/code_{GATE}.npz")["unread"]).max())
    (a.o / "gate.json").write_text(json.dumps({"R2, largest distance to stage 406 of a measure in a resample": far, "passes": far <= X.KEEP}))
    if not far <= X.KEEP:
        raise SystemExit(f"R2 FAILS: stage 406's reading does not come out again: {far:.1e}")
    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n) for n in FILES)
    print(f"ARMS {len(FILES)}, gate R2 {far:.1e}", flush=True)


def word(against_auto, pairs, against_usual):
    """The rule of NOTES.md."""
    if against_auto[0] < LINE_A or against_usual[0] < LINE_S:
        return "DOES NOT PASS"
    return "PASS" if against_auto[1] > 0 and min(pairs) > 0 and against_usual[1] > 0 else "CAN'T TELL"


def groups_of():
    g = R.weights_of_groups()
    return list(g), np.stack(list(g.values()), axis=1)


def result(a):
    O, (names, w) = a.o, groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    arrays = {f"{k}{t}_{how}": np.stack([(1 - np.load(O / f"parts/{k}{t}{s}.npz")[how]) @ w for s in SEEDS]) for k in KINDS for t in "et" for how in HOWS}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at, ends = names.index(MAIN), lambda x: X.ends(X.over_pairs(x))
    out = {"gate": json.loads((O / "gate.json").read_text()), "answer": {}, "gaps": {}, "arms": {}}
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = []
    for t, label in (("e", "step 20,000"), ("t", "stage 333's stopping step")):
        for how in HOWS:
            for b, versus in (("q", "autoencoder"), ("s", "one match")):
                x = arrays[f"m{t}_{how}"] - arrays[f"{b}{t}_{how}"]
                out["gaps"][f"{label}; {how}; many small matches minus {versus}"] = {n: ends(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
        g = [out["gaps"][f"{label}; side; many small matches minus {v}"] for v in ("autoencoder", "one match")]
        out["answer"][label] = word(g[0][MAIN], g[0]["pairs"], g[1][MAIN])
        lines.append(f"{label.upper()}{': THE ANSWER' if t == 'e' else ' (described)'}: {out['answer'][label]}; minus the autoencoder {f3(g[0][MAIN])}, pairs " + " ".join(f"{x:+.4f}" for x in g[0]["pairs"])
                     + f"; minus one match {f3(g[1][MAIN])}, pairs " + " ".join(f"{x:+.4f}" for x in g[1]["pairs"]))
    for key, x in arrays.items():
        out["arms"][key] = {n: ends(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()}
    lines += ["", "ARMS (m many small matches, s one match, q autoencoder; e step 20,000, t stopping step): " + "; ".join(names)]
    lines += [f"  {k:9s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in (MAIN, "volumes inside the brain", "cortical area", "cortical volume", "cortical thickness", OWN)) for k, v in out["gaps"].items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + out["answer"]["step 20,000"], flush=True)


def bias(a):
    from joblib import Parallel, delayed

    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(X.bias_one)(a.o, n) for n in BIASED)
    print("BIAS", len(BIASED), flush=True)


def biasresult(a):
    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in BIASED}
    far = float(np.abs(raw[GATE]["bias"] - np.load(a.adni / f"stage406/bias_run/bias/code_{GATE}_0_side.npz")["bias"]).max())
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - raw[GATE]["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 406's bias does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}e{s}"][key] @ w for s in SEEDS]) for k in KINDS for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at, ends = names.index(MAIN), lambda x: X.ends(X.over_pairs(x))
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    out = {"gate B1, largest distance to stage 406": far, "nothing adjusted": float(raw[GATE]["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: {n: ends(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}}
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for b, versus in (("q", "autoencoder"), ("s", "one match")):
            x = arrays[f"{b}_{key}"] - arrays[f"m_{key}"]
            out["less bias"][f"{label}; many small matches against {versus}"] = {n: ends(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: many small matches leave less"]
    lines += [f"  {k}: {f3(v[MAIN])}; pairs " + " ".join(f"{x:+.4f}" for x in v["pairs"]) for k, v in out["less bias"].items()] + [f"  {k}: {v[MAIN][0]:.3f}" for k, v in out["arms"].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read415 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
