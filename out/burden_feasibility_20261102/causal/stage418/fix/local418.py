"""Stage 418, attempt J (rules: RULES_LOCAL.md): the amount of fine detail nearby, beside the codes, on the 253 real measures. Uses levels_real418.py and real_k418.py as they are. Processor only.
  python local418.py sets|reads|bias|scanner|result O --adni A --old FOLDER_OF_RULES_J [--jobs J]"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace

import layers409 as L
import levels418 as T
import levels_real418 as J
import look418 as K
import read384 as Q
import read406 as V
import real_k418 as R

H = Path(__file__).resolve().parent
SEEDS, HOWS, NEXT, ONE = J.SEEDS, J.HOWS, J.NEXT, R.E1
LABELS = ("site", "t1_protocol", "flair_protocol", "field_strength", "phase")
LESION, KS = "ST128SV", (128, 32)
CODE = {"contrastive": "c", "small matches": "w", "autoencoder": "e"}
ARMS = {"plain patterns, 512": [["asN"]], "contrastive": [[f"c{s}"] for s in SEEDS], "autoencoder": [[f"e{s}"] for s in SEEDS], "two contrastive": [[f"c{s}", f"c{NEXT[s]}"] for s in SEEDS]}
OLD = {"+".join(b) for runs in ARMS.values() for b in runs}
ARMS["small matches"] = [[f"w{s}"] for s in SEEDS]
ARMS |= {"local 512": [["t512N"]]}
for k in KS:
    ARMS |= {f"local {k}": [[f"t{k}N"]], f"plain {k}": [[f"as{k}N"]]}
    ARMS |= {f"{n} + {what} {k}": [[f"{c}{s}", f"{b}{k}N"] for s in SEEDS] for n, c in CODE.items() if k == 128 or c == "c" for what, b in (("local", "t"), ("plain", "as"))}
for n, b in (("local 128, own average", "t128nN"), ("simple 128", "j128N")):
    ARMS |= {n: [[b]], f"contrastive + {n}": [[f"c{s}", b] for s in SEEDS]}
ARMS |= {"contrastive + E1": [[f"c{s}", f"one{ONE[s]}"] for s in SEEDS], "contrastive + E1 + local 128": [[f"c{s}", f"one{ONE[s]}", "t128N"] for s in SEEDS]}
SETS = {"+".join(b): b for runs in ARMS.values() for b in runs}
NEW = [n for n in SETS if n not in OLD]
MAIN, PLAIN = "contrastive + local 128", "contrastive + plain 128"
BESIDE = ((MAIN, PLAIN), ("small matches + local 128", "small matches + plain 128"), ("autoencoder + local 128", "autoencoder + plain 128"), ("autoencoder + local 128", "autoencoder"), (MAIN, "autoencoder + local 128"), ("contrastive + local 32", "contrastive + plain 32"), (MAIN, "contrastive"), (MAIN, "two contrastive"),
          ("small matches + local 128", "small matches"), ("contrastive + E1 + local 128", "contrastive + E1"), ("contrastive + local 128, own average", PLAIN), ("contrastive + local 128, own average", MAIN), ("contrastive + simple 128", PLAIN), (MAIN, "contrastive + simple 128"),
          ("local 512", "contrastive"), ("local 512", "autoencoder"), ("local 512", "plain patterns, 512"), ("local 128", "contrastive"), ("local 128", "plain 128"), ("local 32", "plain 32"))
SIZES, NEAR = (.7, 1.4, 2.8), 2.5


def side(maps):
    """Each number at equal spread over the training people, cut; the maps side by side."""
    return np.concatenate([np.clip(T.scaled(m), -K.CUT, K.CUT) for m in maps], axis=1)


def seven(at, x, shape, own=True):
    """The seven maps of one scan type at every second voxel of the brain: how much gradient and blob of three sizes is nearby, whatever their sign and exact place, and the coarse picture.
    Twice: as they are, and with each detail map divided by the scan's own average of it."""
    brain, _, _ = K.spreads(x)
    mask, grid = np.zeros(shape, bool), np.zeros(shape, bool)
    mask.ravel()[at[brain]] = True
    grid[::2, ::2, ::2] = True
    norm = gaussian_filter(mask.astype(np.float32), NEAR, mode="constant")
    keep = mask & grid
    out, mean = np.zeros((7, len(x), int(keep.sum())), np.float32), np.zeros((6, len(x)))

    def one(i):
        v = np.zeros(shape, np.float32)
        v[mask] = x[i, brain]   # both in the order of the flat scan; 0 outside the brain, as in the scans
        maps = [f(v, s, mode="constant") for s in SIZES for f in (gaussian_gradient_magnitude, gaussian_laplace)]
        for m, y in enumerate([*maps, v]):
            y = np.where(mask, np.abs(y) if m < 6 else y, 0)
            out[m, i] = gaussian_filter(y, NEAR, mode="constant")[keep] / norm[keep]
            if m < 6:
                mean[m, i] = y[mask].mean()

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, range(len(x))))
    first = side(out)
    if not own:
        return first
    for m in range(6):
        out[m] /= mean[m][:, None]
    return first, side(out)


def simple(at, x, shape):
    """The three simple maps: how much fine and middle detail is nearby, and the coarse picture."""
    brain, _, _ = K.spreads(x)
    z, mask = x[:, brain], np.zeros(shape, bool)
    mask.ravel()[at[brain]] = True
    g1, g2 = (T.smooth(z, mask, s) for s in T.SIGMAS)
    return side([*(T.smooth(np.abs(d), mask, T.SIGMAS[1]) for d in (z - g1, g1 - g2)), g2])


def numbers(x, k=512):
    return K.patterns(x)["numbers"].double().numpy()[:, :k]


def lesions(O, A):
    """UC Davis's lesion volume of the 982 people, not a number where it is missing (stage 173's rules)."""
    import new_labels

    p = Q.people_of(O, "all")
    ids = np.load(A / "stage384/ids.npy").astype(str)
    got = new_labels.labels(A / "stage173/tables", A / "stage105/anchors.csv", list(ids), list(ids[:L.N]))
    got = got[0] if isinstance(got, tuple) else got
    return np.array([got[s].get("wmh_ucd", np.nan) for s in ids[p.rows]], float)


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "result.json").exists() or not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_J.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    p, everyone = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    K.N_FIT = L.N
    if int(np.load(O / "local/people.npz")["n_train"]) != L.N:
        raise SystemExit("another number of training people")
    np.save(O / "local/wmh.npy", lesions(O, A))
    for s in SEEDS:
        code, who = Q.code_file(A / R.SMALL.format(s))
        if not np.array_equal(np.concatenate(who), everyone):
            raise SystemExit("a code of other people")
        J.save(O, f"w{s}", list(code), p)
    x = J.scans(A, "bank_n4_96")
    shape, vox = x[0].shape[1:], K.flat(x)
    del x
    plain = [K.patterns(y)["numbers"].double().numpy() for _, y in vox]
    with np.load(O / "local/gram_asN.npz") as d:
        far = max(float(np.abs(J.product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(L.turned([y[:, :512] for y in plain])))
    (O / "gate.json").write_text(json.dumps({"set (a) again, largest gap": far}))
    if not far <= 1e-6:
        raise SystemExit(f"A CHECK FAILS: set (a) comes out {far:.1e} away")
    both = [[numbers(m) for m in seven(at, y, shape)] for at, y in vox]
    local, even = ([b[i] for b in both] for i in (0, 1))
    L.say("seven maps made")
    three = [numbers(simple(at, y, shape), 128) for at, y in vox]
    J.save(O, "t512N", L.turned(local), p)
    local, even = [y[:, :128] for y in local], [y[:, :128] for y in even]
    J.save(O, "t128nN", L.turned(even), p)
    J.save(O, "j128N", L.turned(three), p)
    d1 = [T.scores(np.concatenate(T.levels(at, y, shape), axis=1)).numpy()[:, :512] for at, y in vox]
    codes = {"local 128": L.turned(local), "local 128, own average": L.turned(even), "simple 128": L.turned(three), "D1": L.turned(d1), "D1, 128": L.turned([y[:, :128] for y in d1]), "plain 128": L.turned([y[:, :128] for y in plain])}
    for s in SEEDS:
        code, who = Q.code_file(A / J.CODES["c"][0] / "exports" / J.FILE.format(J.CODES["c"][1], s))
        if not np.array_equal(np.concatenate(who), everyone):
            raise SystemExit("a code of other people")
        codes[f"contrastive {s}"] = list(code)
    np.savez(O / "local/new_people.npz", **{f"{n}_{v}": np.asarray(y)[L.N:] for n, both in codes.items() for v, y in enumerate(both)})   # one row a person: stays on the cluster
    for k in KS:
        J.save(O, f"as{k}N", L.turned([y[:, :k] for y in plain]), p)
        J.save(O, f"t{k}N", L.turned([y[:, :k] for y in local]), p)
    print("SETS", len(NEW), flush=True)


def read_one(O, name, how):
    J.SETS[name] = SETS[name]
    J.read_one(O, name, how)


def bias_one(O, name):
    J.SETS[name] = SETS[name]
    J.bias_one(O, name)


def lesion_one(O, name, how):
    """J.read_one for the lesion volume from FLAIR: the same folds and people, those who have it."""
    import bias304 as F
    import score260

    path = O / f"reads/wmh_{name}_{how}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, grid, y = Q.people_of(O, "all"), score260.GRIDS["wide"], np.load(O / "local/wmh.npy")
    has = np.isfinite(y)
    k, wide = Q.joined(O, SETS[name], how, "all")
    pred = np.full((len(y), 1), np.nan)
    for f, (fit, out) in enumerate(p.folds):
        fit, out = fit[has[fit]], out[has[out]]
        m = y[fit].mean()
        pred[out] = m + score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), y[fit][:, None] - m, grid["ridge"])[0]
    held = p.held & has
    got = F.unread(F.weights(int(held.sum()), p.seed), y[held][:, None], pred[held])
    np.save(path.with_name(f".{path.name}"), got)
    os.replace(path.with_name(f".{path.name}"), path)
    print(f"READ lesions {name} {how}", flush=True)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)([delayed(read_one)(a.o, n, h) for n in NEW for h in HOWS] + [delayed(lesion_one)(a.o, n, h) for n in SETS for h in HOWS])
    print("READS", len(NEW) * 3, "and", len(SETS) * 3, "of the lesion volume", flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in NEW)
    print("BIAS", len(NEW), flush=True)


def tell(x, y, seed=0):
    """Balanced accuracy, 5 folds; the penalty chosen inside each training part."""
    import warnings

    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold

    warnings.simplefilter("ignore")
    x, y, pred = x[y >= 0], y[y >= 0], np.zeros((y >= 0).sum(), int)
    for fit, out in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        mean, sd = x[fit].mean(0), x[fit].std(0) + 1e-12
        z = (x - mean) / sd / x.shape[1] ** .5
        m = LogisticRegressionCV(Cs=np.logspace(-2, 4, 7), cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="balanced_accuracy", max_iter=2000, class_weight="balanced").fit(z[fit], y[fit])
        pred[out] = m.predict(z[out])
    return float(balanced_accuracy_score(y, pred))


def scanner(a):
    import adni_audit as AU
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    ids = np.load(A / "stage384/ids.npy").astype(str)[L.N:]
    info, _ = AU.subjects(A / "bank_n4_64/manifest.csv", A / "stage105/anchors.csv")
    there, lab = np.array([i in info for i in ids]), {}
    for k, (y, keep) in AU.label_codes(info, ids[there]).items():
        if k in LABELS and len(keep) >= 2:
            lab[k] = np.full(len(ids), -1), keep
            lab[k][0][there] = y
    with np.load(O / "local/new_people.npz") as d:
        names = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in d.files))
        x = {(n, h): np.hstack([d[f"{n}_{v}"] for v in on]) for n in names for h, on in zip(HOWS, ((0,), (1,), (0, 1)))}
    rng = np.random.default_rng(418)
    mixed = {k: [AU.shuffled(y, rng) for _ in range(20)] for k, (y, _) in lab.items()}
    jobs = [(n, h, k, i) for n, h in x for k in lab for i in range(-1, 20 if h == "side" else 0)]
    got = dict(zip(jobs, Parallel(n_jobs=a.jobs)(delayed(tell)(x[n, h], lab[k][0] if i < 0 else mixed[k][i]) for n, h, k, i in jobs)))
    out = {k: {"classes": len(keep), "people": int((y >= 0).sum()), "chance": 1 / len(keep), "sets": {n: {**{h: got[n, h, k, -1] for h in HOWS}, "highest of 20 shuffles, both": max(got[n, "side", k, i] for i in range(20))} for n in names}} for k, (y, keep) in lab.items()}
    (O / "scanner.json").write_text(json.dumps(out, indent=1))
    print("SCANNER", len(jobs), flush=True)


def helps(v, line):
    return "HELPS" if v[0] >= line and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < line else "CAN'T TELL"


def result(a):
    import all371 as X

    O, A = a.o, a.adni
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in SETS}
    read = {(n, h): 1 - np.load(O / f"reads/{n}_{h}.npy") for n in SETS for h in HOWS}
    flair = {(n, h): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0] for n in SETS for h in HOWS}
    far = {**json.loads((O / "gate.json").read_text()), "studies": max(float(np.abs(x["price"] - np.load(A / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values()), "stage 415, reading": 0.0, "stage 415, bias": 0.0}
    for s in SEEDS:
        with np.load(A / f"stage415/parts/me{s}.npz") as d:
            far["stage 415, reading"] = max(far["stage 415, reading"], *(float(np.abs(1 - d[h][:, :253] - read[f"w{s}", h][:, :253]).max()) for h in HOWS))
        with np.load(A / f"stage415/bias_run/bias/me{s}_0_side.npz") as d:
            far["stage 415, bias"] = max(far["stage 415, bias"], *(float(np.abs(d[k] - np.load(O / f"bias/w{s}_0_T1.npz")[k]).max()) for k in ("bias", "usual")))
    if not (far["studies"] <= 1e-9 and far["stage 415, reading"] <= 1e-4 and far["stage 415, bias"] <= Q.KEEP_BIAS and all(np.isfinite(x).all() for x in (*read.values(), *flair.values())) and all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual"))):
        raise SystemExit(f"A CHECK FAILS: {far}")
    groups, main, lesion = json.loads((H / "groups419.json").read_text())["groups"], X.weights(X.COUNTS), (np.array(X.NAMES) == LESION).astype(float)
    if lesion.sum() != 1:
        raise SystemExit("the lesion measure is not there once")
    zero, ten, kinds = np.zeros(253), np.zeros(10), R.tissue()
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten], "lesion load, T1": np.r_[lesion, zero, ten],
               **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    weigh = {"all": main, "lesion load, T1": lesion, **kinds}
    left = {(arm, how, g): np.stack([raw["+".join(b)][how] @ w for b in runs]) for arm, runs in ARMS.items() for how in ("usual", "bias") for g, w in weigh.items()}
    seen = {(arm, h, c): np.stack([read["+".join(b), h] @ w for b in runs]) for arm, runs in ARMS.items() for h in HOWS for c, w in columns.items()}
    seen |= {(arm, h, "lesion volume, FLAIR"): np.stack([flair["+".join(b), h] for b in runs]) for arm, runs in ARMS.items() for h in HOWS}
    names = [*columns, "lesion volume, FLAIR"]
    less = lambda b, c, how="usual", g="all": V.ends(J.drawn(left[c, how, g]) - J.drawn(left[b, how, g]))   # above 0: b leaves less
    more = lambda b, c, col, h="side": V.ends(J.drawn(seen[b, h, col]) - J.drawn(seen[c, h, col]))
    wmh, p = np.load(O / "local/wmh.npy"), Q.people_of(O, "all")
    out = {"checks": far, "nothing adjusted": float(raw["asN"]["price"][0] @ main), "people with the FLAIR volume": [int(np.isfinite(wmh).sum()), int(np.isfinite(wmh[p.held]).sum())], "questions": {}, "compared": {}, "arms": {}}
    bias_, whole, load = less(MAIN, PLAIN), more(MAIN, PLAIN, "whole"), more(MAIN, PLAIN, "lesion load, T1")
    out["questions"] = {"1, bias of the 253": {"by": bias_, "word": J.word(bias_), "line": .02}, "2, R2 of the 253": {"by": whole, "word": helps(whole, .015), "line": .015}, "3, lesion load": {"by": load, "word": helps(load, .05), "line": .05}}
    out["described"] = {"bias, gentler": less(MAIN, PLAIN, "bias"), "bias of the lesion load": less(MAIN, PLAIN, g="lesion load, T1"), "lesion volume, FLAIR": more(MAIN, PLAIN, "lesion volume, FLAIR")}
    for b, c in BESIDE:
        out["compared"][f"{b} against {c}"] = {"usual": less(b, c), "gentler": less(b, c, "bias"), **{f"usual, {g}": less(b, c, "usual", g) for g in weigh}, **{f"{col}, {h}": more(b, c, col, h) for col in names for h in HOWS}}
    for arm in ARMS:
        out["arms"][arm] = {"usual": V.ends(J.drawn(left[arm, "usual", "all"])), "gentler": V.ends(J.drawn(left[arm, "bias", "all"])), "copies, usual": left[arm, "usual", "all"][:, 0].tolist(), **{f"usual, {g}": V.ends(J.drawn(left[arm, "usual", g])) for g in weigh},
                            **{f"{col}, {h}": V.ends(J.drawn(seen[arm, h, col])) for col in names for h in HOWS}}
    out["scanner"] = json.loads((O / "scanner.json").read_text())
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [json.dumps(far), f"nothing adjusted {out['nothing adjusted']:.3f}; people with the FLAIR volume, scored: {out['people with the FLAIR volume']}", f"{MAIN} against {PLAIN}:"]
    lines += [f"QUESTION {k} (line {v['line']}): {v['word']}: {f3(v['by'])}" for k, v in out["questions"].items()] + ["described: " + "; ".join(f"{k} {f3(v)}" for k, v in out["described"].items())]
    five = ["whole", "own", "own, faint third", "lesion load, T1", "lesion volume, FLAIR"]
    lines += ["", "set | bias left, usual | gentler | bias, lesion load | " + " | ".join(five) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{arm} | {v['usual'][0]:.3f} | {v['gentler'][0]:.3f} | {v['usual, lesion load, T1'][0]:.3f} | " + " | ".join(", ".join(f"{v[f'{c}, {h}'][0]:.3f}" for h in HOWS) for c in five) for arm, v in out["arms"].items()]
    lines += ["", "above 0: the first is better. bias usual; gentler; whole; own; own, faint third; lesion load T1; lesion volume FLAIR (both scans)"]
    lines += [f"{k}: " + "; ".join(f3(v[c]) for c in ("usual", "gentler", *(f"{c}, side" for c in five))) for k, v in out["compared"].items()]
    lines += ["", "the same by tissue: whole / own variation / bias   " + " | ".join(kinds)]
    lines += [f"{k}: " + " | ".join(" / ".join(f3(v[c]) for c in (f"whole, {g}, side", f"own, {g}, side", f"usual, {g}")) for g in kinds) for k, v in out["compared"].items()]
    lines += ["", "how well the scanner can be told, new people, balanced accuracy: T1, FLAIR, both (highest of 20 shuffles, both)"]
    for k, v in out["scanner"].items():
        lines += [f"{k}, {v['classes']} classes, {v['people']} people, chance {v['chance']:.2f}: " + "; ".join(f"{n} " + ", ".join(f"{w[h]:.2f}" for h in HOWS) + f" ({w['highest of 20 shuffles, both']:.2f})" for n, w in v["sets"].items())]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "scanner", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)


if __name__ == "__main__":
    import local418  # so that workers load these functions by name

    local418.main()
