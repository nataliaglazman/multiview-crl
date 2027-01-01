"""Stage 418, yardstick 3, second version (rules: RULES_L7.md): the two networks that were trained with the 253 measures, read. Described only, processor only.
  python score7.py sets|reads|bias|result O --adni A --old FOLDER_OF_RULES_U [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
RUN = "adni_n4_96_codebatch_predict0_labels418_{}_c512_20k_j1p5_aeenc_scanonly_s42"
ARMS = {"a": "nomatch", "b": "match"}
WORDS = {"a": "labels only", "b": "match and labels", "q42": "L2, seed 42", "c42": "usual contrastive, seed 42", "t512N": "512 local detail alone"}
BASES, SHOW = ("q42", "c42", "t512N"), ("a", "b", "q42", "c42", "t512N")


def names_of(O):
    """Which networks count at which step; a last step that is another one has the name a_last."""
    return json.loads((O / "steps.json").read_text())


def sets(a):
    import levels_real418 as J
    import read384 as Q
    import torch

    O, there = a.o, a.adni / "stage418p7"
    if not list(a.old.glob("logs/bias_*.done")):
        raise SystemExit("the job of RULES_U.md has not read its sets")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(parents=True, exist_ok=True)
    for f in ("local/people.npz", "local/own.npz", "local/wmh.npy", *(f"local/gram_{n}.npz" for n in BASES), *(f"bias/{n}_0_side.npz" for n in BASES), *(f"reads/{w}{n}_{h}.npy" for w in ("", "wmh_") for n in BASES for h in ("T1", "FLAIR", "side"))):
        if not (O / f).exists():
            (O / f).symlink_to((a.old / f).resolve())
    p, ids = Q.people_of(O, "all"), np.load(a.adni / "stage384/ids.npy").astype(str)
    with np.load(there / "labels7.npz") as d:
        mean, sd, aside, fit = d["mean"], d["sd"], d["aside"], d["fit"]
    with np.load(O / "local/people.npz") as d:
        n, z = int(d["n_train"]), (d["y"].astype(float) - mean) / sd
    if p.held[aside].any() or p.held[fit].any() or set(aside) & set(fit):
        raise SystemExit("the people put aside are not training people of their own")
    history, says = {}, {}
    for arm, tag in ARMS.items():
        files, best = sorted((there / "exports").glob(RUN.format(tag) + "_step*.npz")), None
        if len(files) != a.steps:
            raise SystemExit(f"{len(files)} saved steps of {tag}, {a.steps} wanted")
        history[arm] = []
        for f in files:
            step, (code, who) = int(f.stem[-5:]), Q.code_file(f)
            if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512) or not np.isfinite(code).all():
                raise SystemExit("a code of other people, of another size, or not finite")
            state = torch.load(a.adni / "runs" / RUN.format(tag) / f"model_{step:05d}.pt", map_location="cpu", weights_only=False)["small"]
            told = []
            for v in range(2):
                x = (code[v] - code[v][:n].mean(0)) / (code[v][:n].std(0, ddof=1) + 1e-6)   # the trainer's standardisation, over all training people
                told.append((x @ state[f"say.{v}.weight"].numpy().astype(float).T + state[f"say.{v}.bias"].numpy())[p.rows])
            error = lambda who: [float(np.nanmean((t[who] - z[who]) ** 2)) for t in told]
            row = {"step": step, "put aside": error(aside), "trained on": error(fit)}
            history[arm].append(row)
            if best is None or sum(row["put aside"]) < sum(best[0]["put aside"]):
                best = (row, code, told)
        history[arm].append({"the step that counts": best[0]["step"]})
        J.save(O, arm, list(best[1]), p)
        says[arm] = np.mean(best[2], 0) * sd + mean
        if best[0]["step"] != step:
            J.save(O, f"{arm}_last", list(code), p)
            says[f"{arm}_last"] = np.mean(told, 0) * sd + mean
    np.savez(O / "says.npz", out=aside, **says)   # one row a person: stays on the cluster
    (O / "steps.json").write_text(json.dumps({"sets": sorted(says), "history": history}, indent=1))
    print("SETS", json.dumps(sorted(says)), flush=True)


def fresh_one(O, name, how):
    """The shared reader fitted only on the people whom the networks have not seen with labels, five folds of them, scored on the new: 1 - R2, (1,001, 253 + 253 + 10)."""
    import bias304 as F
    import read384 as Q
    import score260

    path = O / f"reads/fresh_{name}_{how}.npy"
    if path.exists():
        return
    p, grid = Q.people_of(O, "all"), score260.GRIDS["wide"]
    with np.load(O / "says.npz") as d, np.load(O / "local/own.npz") as e:
        use, y = np.sort(np.concatenate([d["out"], np.flatnonzero(p.held)])), np.hstack([p.y, e["own"], e["size"]])
    m = (y - y[use].mean(0)) / y[use].std(0)
    k, wide = Q.joined(O, [name], how, "all")
    k, wide, pred = k[0], wide[0], np.zeros(m.shape)   # the numbers' spreads from the first fold: the same for every set
    for part in np.array_split(np.random.default_rng(418).permutation(use), 5):
        fit = np.setdiff1d(use, part)
        centre = k - k[fit].mean(0)[None] - k[:, fit].mean(1)[:, None] + k[np.ix_(fit, fit)].mean()
        mean = m[fit].mean(0)
        pred[part] = mean + score260.kprime_columns(Q.kernel_of(centre, wide, fit, part, grid), m[fit] - mean, grid["ridge"])[0]
    np.save(path, F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held]))


def part(O, name, how):
    import local418 as D

    D.SETS[name] = [name]
    if how == "bias":
        D.bias_one(O, name)
    elif how.startswith("fresh "):
        fresh_one(O, name, how[6:])
    elif how.startswith("lesion "):
        D.lesion_one(O, name, how[7:])
    else:
        D.read_one(O, name, how)


def reads(a):
    from joblib import Parallel, delayed

    mine = names_of(a.o)["sets"]
    todo = [(n, f"{w}{h}") for h in ("T1", "FLAIR", "side") for w, names in (("", mine), ("lesion ", mine), ("fresh ", (*mine, *BASES))) for n in names]
    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n, h) for n, h in todo)
    print("READS", len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n, "bias") for n in names_of(a.o)["sets"])
    print("BIAS", flush=True)


def result(a):
    import all371 as X
    import bias304 as F
    import local418 as D
    import read384 as Q
    import read406 as V
    import real_k418 as R

    O, main, kinds, now = a.o, X.weights(X.COUNTS), R.tissue(), names_of(a.o)
    p, mine = Q.people_of(O, "all"), now["sets"]
    faint = np.isin(X.NAMES, json.loads((H / "groups419.json").read_text())["groups"]["faint"])
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, faint / faint.sum(), ten], "lesion load, T1": np.r_[lesion, zero, ten], **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}}
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    with np.load(O / "says.npz") as d:
        said = {n: 1 - F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], ((d[n] - p.y.mean(0)) / p.y.std(0))[p.held]) for n in mine}
    get = {(w, n, h): 1 - np.load(O / f"reads/{w}{n}_{h}.npy") for w in ("", "fresh_") for n in (*mine, *BASES) for h in D.HOWS}
    flair = {(n, h): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0] for n in (*mine, *BASES) for h in D.HOWS}
    left = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in (*mine, *BASES)}
    far = max(float(np.abs(x["price"] - left["c42"]["price"]).max()) for x in left.values())
    if far > 1e-9 or not all(np.isfinite(x).all() for x in (*said.values(), *get.values(), *flair.values())):
        raise SystemExit(f"A CHECK FAILS: the studies are {far} away, or a reading is not finite")
    f3, half = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]", lambda c: columns[c][:253]
    out = {"history": now["history"], "own lines": {n: {c: V.ends(x @ half(c)) for c, w in columns.items() if w[253:].sum() == 0} for n, x in said.items()}, "sets": {}, "against": {}, "yardstick": {}}
    for (w, n, h), r in get.items():
        out["sets"].setdefault(f"{w}{n}", {}).update({f"{c}, {h}": float(r[0] @ v) for c, v in columns.items()})
    for n in left:
        out["sets"][n] |= {k: float(left[n][k][0] @ main) for k in ("usual", "bias")} | {f"lesion volume, FLAIR, {h}": float(flair[n, h][0]) for h in D.HOWS}
    for w in ("", "fresh_"):
        for n in mine:
            for y in BASES:
                out["against"][f"{w}{n} against {y}"] = {c: V.ends((get[w, n, "side"] - get[w, y, "side"]) @ v) for c, v in columns.items()} | ({} if w else {"less bias by": V.ends((left[y]["usual"] - left[n]["usual"]) @ main), "gentler": V.ends((left[y]["bias"] - left[n]["bias"]) @ main)})
        out["against"][f"{w}t512N against c42"] = {c: V.ends((get[w, "t512N", "side"] - get[w, "c42", "side"]) @ v) for c, v in columns.items()}
    lines = ["Described only: networks trained with the 253 measures of 639 people as their second task; their labels go nowhere else"]
    for n in ARMS:
        *h, last = now["history"][n]
        r, own = get["", n, "side"] @ columns["whole"], said[n] @ half("whole")
        better = "the shared reader" if r[0] >= own[0] else "its own lines"
        best = r if r[0] >= own[0] else own
        out["yardstick"][n] = {"how": better, "R2": V.ends(best), "against L2": V.ends(best - get["", "q42", "side"] @ columns["whole"]), "against the usual": V.ends(best - get["", "c42", "side"] @ columns["whole"])}
        lines += ["", f"{n}, {WORDS[n]}: the step that counts {last['the step that counts']}; YARDSTICK ({better}) R2 {f3(out['yardstick'][n]['R2'])}; against L2 {f3(out['yardstick'][n]['against L2'])}; against the usual {f3(out['yardstick'][n]['against the usual'])}",
                  "  error of its lines, T1/FLAIR, 71 put aside (639 trained on): " + "; ".join(f"{x['step']}: {x['put aside'][0]:.2f}/{x['put aside'][1]:.2f} ({x['trained on'][0]:.2f}/{x['trained on'][1]:.2f})" for x in h)]
    lines += ["", "its own lines, both scans, new people"] + [f"  {n}: " + "; ".join(f"{c} {f3(v)}" for c, v in x.items()) for n, x in out["own lines"].items()]
    lines += ["", "a, b: the codes trained with labels; _last: their last step; fresh_: reader fitted only on people that no network saw with labels. R2 from T1, FLAIR, both"]
    lines += [f"{n} | " + (f"bias {v['usual']:.3f}, gentler {v['bias']:.3f} | " if "usual" in v else "") + " | ".join(f"{c} " + ", ".join(f"{v[f'{c}, {h}']:.3f}" for h in D.HOWS) for c in columns) for n, v in out["sets"].items()]
    lines += ["", "both scans, above 0: the first is better"] + [f"{k}: " + "; ".join(f"{c} {f3(x)}" for c, x in v.items()) for k, v in out["against"].items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path, required=True)
    q.add_argument("--steps", type=int, default=9)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import look418
    import score7   # so that workers load these functions by name

    look418.free()
    getattr(score7, a.what)(a)
