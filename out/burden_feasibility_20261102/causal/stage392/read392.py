"""Stage 392, the reading job (rules in causal/stage392/NOTES.md, frozen before any leftover was made): does the second network's code P add more to the first code A than a plain second copy (C1, C2)?
Stage 384's reader (read384.py), its people, folds and measures. Nothing is trained; group results only leave the cluster.

  python read392.py join O ADNI                          P: the 16 regions' codes at their stopping points, side by side
  python read392.py prepare O ADNI                       stage 384's people, and every code's products between people
  python read392.py arms O --jobs J
  python read392.py bias O --jobs J                      described
  python read392.py own O ADNI --anchors CSV --freesurfer CSV --manifest CSV        described: the 37 own parts, by stage 375's reader
  python read392.py result O ADNI                        gates.json and result.json; exit 1 if a gate fails
  python read392.py rule O                               rule.txt, with the recount in it
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

import read384 as Q

RUN = "adni_n4_192_F16_{g}_left392_imix_codebatch_predict0_c32_16k_j3_aeenc_scanonly_s1"
Q.CODES = {k: Q.CODES[k] for k in ("Rc0", "Rc1", "Rc2")} | {"P": "stage392/joined/P_s1.npz"}
Q.ARMS = {"A": [["Rc0"]], "A+C": [["Rc0", "Rc1"], ["Rc0", "Rc2"]], "A+P": [["Rc0", "P"]], "P": [["P"]], "C": [["Rc1"], ["Rc2"]], "A+C+C": [["Rc0", "Rc1", "Rc2"]], "A+C1+P": [["Rc0", "Rc1", "P"]]}
SAME = (("A", 0, "Rc", 0), ("A+C", 0, "Rc+Rc", 0), ("A+C", 1, "Rc+Rc", 1), ("C", 0, "Rc", 1), ("C", 1, "Rc", 2))  # this stage's parts and stage 384's
LINE, KEEP, KEEP_BIAS = .010, 1e-4, 5e-4
BESIDE = (("A+P", "A"), ("A+C", "A"), ("P", "C"), ("A+C1+P", "A+C+C"))


def join(o, adni):
    import score305 as S

    ids, parts, stops = S.export_of(adni / Q.CODES["Rc0"])[1], [], {}
    for g in Q.REGIONS:
        stops[g] = json.loads((o / f"curves/F16_{g}_s1.json").read_text())["stop"]
        code, who, meta = S.export_of(o / f"exports/{RUN.format(g=g)}_step{stops[g]:05d}.npz")
        if meta["step"] != stops[g] or code["train"].shape[2] != 32:
            raise SystemExit(f"{g}: the export is of step {meta['step']}, not {stops[g]}")
        parts.append((g, code, who))
    (o / "joined").mkdir(exist_ok=True)
    S.save(o / "joined", "P_s1", S.side_by_side(parts, ids), ids, {"stops": stops})
    print("JOINED P, stops", list(stops.values()), flush=True)


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in Q.CODES:
        Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, r, h) for k in Q.ARMS for r in range(len(Q.ARMS[k])) for h in Q.HOWS]
    Parallel(n_jobs=jobs)(delayed(part)(o, *t) for t in todo)
    print("ARMS", len(todo), flush=True)


def part(o, *t):
    import read392  # a worker starts with stage 384's own arms: loading this file gives it this stage's

    read392.Q.arm_part(o, "all", *t)


def bias_of(o, *t):
    import read392

    read392.Q.bias_part(o, *t)


def bias(o, jobs):
    from joblib import Parallel, delayed

    (o / "bias").mkdir(exist_ok=True)
    todo = [(k, r, h) for h in ("side", "T1", "FLAIR") for k, r in (("A+P", 0), ("A+C", 0), ("A+C", 1))]
    Parallel(n_jobs=jobs)(delayed(bias_of)(o, *t) for t in todo)
    print("BIAS", len(todo), flush=True)


def own(o, adni, a):
    """Stage 375's reader on A + P; A + C1 and A + C2 as stage 375 read them, read again here."""
    import plain317
    import score305 as S
    import score375 as V

    ids = S.export_of(adni / Q.CODES["Rc0"])[1]
    code = lambda f: ("x", *S.export_of(adni / f)[:2])
    path = S.save(o / "joined", "AP_s1", S.side_by_side([code(Q.CODES["Rc0"]), code(Q.CODES["P"])], ids), ids, {})
    first = f"{plain317.RS}_s{plain317.SEEDS[0]}"
    codes = {first: V.codes_of(adni)[first], "AP": (path, None, [32] * 32)} | {k: (adni / f"stage375/joined/FF_{k}.npz", None, [32] * 32) for k in ("s421", "s422")}
    plain317.codes_of = lambda _adni: codes
    a.adni = str(adni)
    r = plain317.Reader(a)
    r.folder = o / "own"
    r.folder.mkdir(exist_ok=True)
    got = {k: r.read(k)[0] for k in ("AP", "s421", "s422")}
    import pickle

    far = max(V.gap(pickle.loads((adni / f"stage375/parts/FF_{k}.pkl").read_bytes())["result"], got[k]) for k in ("s421", "s422"))
    past, m, at = json.loads((adni / "stage330/score_r2.json").read_text()), len(r.names), {n: i for i, n in enumerate(r.names)}
    if r.names != past["names"] or far > V.TOL:
        raise SystemExit(f"own parts: other measures, or stage 375's reads do not come out again ({far:.1e})")
    sets = {"37 own parts": m + np.array(past["tables"]["own"]["readable"]), V.B_SET: np.array([m + at[n] for n in S.GROUPS["medial temporal"]]), V.A_SET: np.array([m + at[n] for n in V.HIPPO])}
    out = {"stage 375 again, largest distance": far}
    for name, columns in sets.items():
        x, y = V.mean_of([got["AP"]], columns), V.mean_of([got["s421"], got["s422"]], columns)
        d = S.interval(x[0] - y[0], x[1] - y[1])
        out[name] = {"A+P": x[0], "A+C": y[0], "gain": [d["point"], d["lo"], d["hi"]]}
    (o / "own.json").write_text(json.dumps(out, indent=1))
    print("OWN", out, flush=True)


def told(o, adni):
    """How much of P's and C1's numbers the first code predicts in the new people (ridge, both from the same scan; its strength by leaving one out), mean over the numbers."""
    from sklearn.linear_model import RidgeCV

    p, out = Q.people_of(o, "all"), {}
    a = Q.code_file(adni / Q.CODES["Rc0"])[0]
    for k in ("P", "Rc1"):
        x, r2 = Q.code_file(adni / Q.CODES[k])[0], []
        for v in range(2):
            s, y = a[v][p.rows].astype(np.float64), x[v][p.rows].astype(np.float64)
            pred, seen = np.zeros(y.shape), np.zeros(y.shape)
            for fit, new in p.folds:
                m, sd = s[fit].mean(0), s[fit].std(0) + 1e-12
                pred[new] = RidgeCV(alphas=np.logspace(-1, 6, 15), alpha_per_target=True).fit((s[fit] - m) / sd, y[fit]).predict((s[new] - m) / sd)
            seen, guess = y[p.held], pred[p.held]
            r2.append(float((1 - ((seen - guess) ** 2).sum(0) / ((seen - seen.mean(0)) ** 2).sum(0)).mean()))
        out[k.replace("Rc1", "C1")] = r2
    return out


def matches(o, adni):
    """The match between the scans at each network's stopping point, from its validation curve: 275 people it was not trained on, and training people; mean over the regions."""
    out = {}
    for name, form in (("P", o / "curves/F16_{g}_s1.json"), ("C1", adni / "stage330/curves/F16_{g}_s1.json")):
        rows = []
        for g in Q.REGIONS:
            d = json.loads(Path(str(form).format(g=g)).read_text())
            rows.append(next(r for r in d["curve"] if r["step"] == d["stop"]) | {"stop": d["stop"]})
        out[name] = {"new people": float(np.mean([r["top1"] for r in rows])), "training people": float(np.mean([r["train_top1"] for r in rows])), "held-out loss by region": [round(r["heldout_loss"], 3) for r in rows],
                     "stops": [r["stop"] for r in rows]}
    return out


def result(o, adni):
    g, gates = Q.groups(), {}
    main = next(iter(g))
    far = max(float(np.abs(np.load(Q.file_of(o, "all", k, r, h)) - np.load(Q.file_of(adni / "stage384", "all", k2, r2, h))).max()) for k, r, k2, r2 in SAME for h in Q.HOWS)
    gates["stage 384's readings of A, A + C1, A + C2 again"] = {"largest distance": far, "passes": far <= KEEP}
    line = lambda k, s, w: Q.reading(o, k, s)[..., :] @ w
    mean = lambda k, s, w: line(k, s, w).mean(0)  # over the copies
    out = {"D": {}, "beside": {}, "codes": {}}
    for s in (Q.BOTH, "one scan"):
        for n, w in g.items():
            out["D"][f"{s}; {n}"] = Q.ends(mean("A+P", s, w) - mean("A+C", s, w), 95.0)
            for new, old in BESIDE:
                out["beside"][f"{new} - {old}; {s}; {n}"] = Q.ends(mean(new, s, w) - mean(old, s, w), 95.0)
        for k in Q.ARMS:
            out["codes"][f"{k}; {s}"] = line(k, s, g[main])[:, 0].tolist()
    import all371

    each = [Q.reading(o, k, Q.BOTH)[:, 0].mean(0) for k in ("A+P", "A+C")]
    by = np.argsort(each[1] - each[0], kind="stable")
    row = lambda i: [all371.NAMES[i], float(each[0][i] - each[1][i]), float(each[0][i]), float(each[1][i])]
    out["chosen after looking"] = {"ten that gain most": [row(i) for i in by[:10]], "ten that lose most": [row(i) for i in by[::-1][:10]]}
    d = out["D"][f"{Q.BOTH}; {main}"]
    out["word"] = "HELPS" if d[0] >= LINE and d[1] > 0 else "HELPS A LITTLE" if d[1] > 0 else "NO BETTER THAN A SECOND COPY"
    out["the first code predicts"], out["match between the scans"] = told(o, adni), matches(o, adni)
    if (o / "bias/A+P_0_side.npz").exists():
        import all371 as X
        import ways323 as M

        get = lambda k, r, h, key: np.load(o / "bias" / f"{k}_{r}_{h}.npz")[key]
        far = 0.0
        for h in Q.HOWS:
            for i in range(X.CHUNKS):
                with np.load(adni / f"stage376/parts/bias_FF_{h}_{i}.npz") as z:
                    at = [X.NAMES.index(x) for x in z["names"].astype(str)]
                    for r in (0, 1):
                        far = max(far, float(np.abs(get("A+C", r, h, "bias")[0][at] - z["bias"][r, list(z["ways"].astype(str)).index(M.GENTLE), 0]).max()))
        out["bias"] = {"stage 376's A + C again, largest distance": far, "counts": far <= KEEP_BIAS}
        for s, hows in ((Q.BOTH, ("side",)), ("one scan", ("T1", "FLAIR"))):
            for key in ("bias", "usual"):
                x = {k: np.mean([get(k, r, h, key) @ g[main] for r in range(len(Q.ARMS[k])) for h in hows], axis=0) for k in ("A+P", "A+C")}
                out["bias"][f"less left by A + P; {s}; {key}"] = Q.ends(x["A+C"] - x["A+P"], 95.0)
    if (o / "own.json").exists():
        out["own parts"] = json.loads((o / "own.json").read_text())
    (o / "gates.json").write_text(json.dumps(gates, indent=1))
    (o / "result.json").write_text(json.dumps(out, indent=1))
    ok = all(v["passes"] for v in gates.values())
    print("RESULT", "gates pass" if ok else "A GATE FAILS", gates, flush=True)
    return ok


def rule(o):
    d, gates, again = (json.loads((o / f"{f}.json").read_text()) for f in ("result", "gates", "again"))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [f"  {k}: {'passes' if v['passes'] else 'FAILS'} ({v['largest distance']:.1e})" for k, v in gates.items()] + [f"  counted again: {'passes' if again['agrees'] else 'FAILS'} ({again['largest distance']:.1e})"]
    if not (all(v["passes"] for v in gates.values()) and again["agrees"]):
        lines.append("A GATE FAILS: NOTHING IS COMPARED")
    else:
        (k, v), *rest = d["D"].items()
        lines += [f"D = (A + P) - mean of (A + C1), (A + C2); {k}: {f(v)}: {d['word']}", "DESCRIBED ONLY"] + [f"  D; {k}: {f(v)}" for k, v in rest] + [f"  {k}: {f(v)}" for k, v in d["beside"].items() if k.endswith("alike")]
        lines += [f"  R2 {k}: " + " ".join(f"{x:.3f}" for x in v) for k, v in d["codes"].items()]
        lines += [f"  {k}: {json.dumps(d[k])}" for k in ("the first code predicts", "match between the scans", "bias", "own parts") if k in d]
        for k, v in d["chosen after looking"].items():
            lines += [f"  chosen after looking, {k} (measure, gain, R2 of A + P, mean R2 of A + C1 and A + C2):"] + [f"    {n:40s} {x:+.3f} {y:.3f} {z:.3f}" for n, x, y, z in v]
    text = "\n".join(lines) + "\n"
    (o / "rule.txt").write_text(text)
    print(text, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "bias", "own", "result", "rule"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    for x in ("--anchors", "--freesurfer", "--manifest"):
        p.add_argument(x)
    a = p.parse_args()
    if a.cmd == "own":
        return own(a.o, a.adni, a)
    if a.cmd in ("arms", "bias"):
        return {"arms": arms, "bias": bias}[a.cmd](a.o, a.jobs)
    if a.cmd == "rule":
        return rule(a.o)
    good = {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
