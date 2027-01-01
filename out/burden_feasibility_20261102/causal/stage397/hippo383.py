"""Stage 383 (rules: rules_frozen.md and NOTES.md, written before this code or any score): does contrastive's lead over the autoencoder in reading hippocampal volume come
from what that volume shares with its neighbours? Saved codes, nothing trained. Group results only: no subject ID, no per-person value.

  python hippo383.py score OUT.json --adni DIR --anchors CSV --freesurfer CSV --manifest CSV [--jobs 8]      # cluster
  python hippo383.py rule OUT.json [--out TXT]
"""
import argparse
import csv
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
LR = {"left": "ST29SV", "right": "ST88SV"}
TARGETS = ("sum", "left", "right")
NEAR = "ST30SV ST89SV ST12SV ST71SV ST24CV ST83CV ST24TA ST83TA ST44CV ST103CV ST44TA ST103TA".split()
FAR = "ST35CV ST94CV ST35TA ST94TA ST57CV ST116CV ST57TA ST116TA ST56CV ST115CV ST56TA ST115TA".split()
GENERAL = "ST154SV ST152SV ST37SV ST96SV".split()  # with age, sex and log ICV
SETS = ("Near", "Far", "General")
PAIR = {"512": ("R1", "P1t"), "256": ("R256", "P256t"), "128": ("R128", "P128t"), "64": ("R64", "P64t"), "regions": ("F16", "Ap")}
RUNS = {"Ap": ("42",)}
SEEDS, MAIN, INNER, DRAWS, BOOT = ("42", "1", "2"), "512", 5, 200, 1000
R2S = np.concatenate([np.linspace(.01, .9, 46), [.95, .99]])
REPEAT, FLAT, NOTHING = .01, .01, .02


# --- people --------------------------------------------------------------------------------------------------------------


def born_and_sex(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            s = out.setdefault(row["PTID"], {})
            if row["PTGENDER"] in ("1", "2"):
                s["male"] = float(row["PTGENDER"] == "1")
            my = row["PTDOB"].strip().split("/")
            if len(my) == 2 and all(x.isdigit() for x in my):
                s["dob"] = date(int(my[1]), int(my[0]), 15)
    return out


def files_of(kind):
    if kind == "F16":
        sha = {"42": "8e14e1679c13", "1": "728fb4f9e34c", "2": "7fa6fdb5dec1"}
        return {s: (f"stage330/joined/F16_s{s}.npz", sha[s]) for s in SEEDS}
    if kind == "Ap":
        return {"42": ("stage352/joined/Ap_s42.npz", "ce88f95a1a57")}
    return {s: (v["file"], v["sha"]) for s, v in json.loads((H / "codes328.json").read_text())[kind].items()}


def load(a):
    """Codes {(kind, run): (people, 2 x units)}, the three targets, the sets, who is new; kept in memory only."""
    import adni_anchors as A
    import both304 as B
    import own_parts as O
    import shared_measures as SM

    paths = {}
    for kind in (k for p in PAIR.values() for k in p):
        for s, (file, sha) in files_of(kind).items():
            if hashlib.sha256((Path(a.adni) / file).read_bytes()).hexdigest()[:12] != sha:
                raise SystemExit(f"{file} is not the checked {sha}")
            paths[f"{kind}_{s}"] = str(Path(a.adni) / file)
    reps, ids = A.representations(paths, {}, [], None)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, tr, he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], {s for s in values if s in near})
    y_tr, y_he, _, _ = O.own(x_tr, x_he, 0)
    rows, y = np.concatenate([tr, len(ids[0]) + he]), np.vstack([y_tr, y_he])
    new = rows >= len(ids[0])
    who = np.concatenate(ids).astype(str)[rows]
    icv = np.log(np.array([raw[s][0] for s in who]))

    def volume(*codes):
        v = np.log1p(sum(np.array([raw[s][1][c] for s in who]) for c in codes))
        d = np.column_stack([np.ones(len(v)), icv])
        v = v - d @ np.linalg.lstsq(d[~new], v[~new], rcond=None)[0]
        return (v - v[~new].mean()) / v[~new].std()

    at = lambda codes: y[:, [names.index(c) for c in codes]]
    t = np.column_stack([volume(*LR.values()), at(LR.values())])
    same = [float(np.corrcoef(volume(c), at([c])[:, 0])[0, 1]) for c in LR.values()]
    person = born_and_sex(Path(a.adni) / "stage112b/demographics.csv")
    with open(a.anchors, newline="") as f:
        scanned = {r["subject"]: r["t1_date"] for r in csv.DictReader(f)}
    info = np.full((len(who), 2), np.nan)
    for i, s in enumerate(who):
        p = person.get(s, {})
        if "male" in p:
            info[i, 1] = p["male"]
        if "dob" in p and scanned.get(s):
            info[i, 0] = (date.fromisoformat(scanned[s][:10]) - p["dob"]).days / 365.25
    gone = np.isnan(info).sum(0)
    info = np.where(np.isnan(info), np.nanmean(info, 0), info)
    general = np.column_stack([info, icv, at(GENERAL)])
    codes = {tuple(k.split("_")): B.block(reps[k], "both")[rows] for k in paths}
    counts = {"people": len(who), "trained on": int((~new).sum()), "new": int(new.sum()), "age missing": int(gone[0]), "sex missing": int(gone[1]), "sides repeat the table": min(same)}
    return codes, t, {"Near": at(NEAR), "Far": at(FAR), "General": general}, new, counts


# --- fits ----------------------------------------------------------------------------------------------------------------


def ols(x, y, z):
    """Least squares with an intercept fitted on (x, y), predicted at z."""
    m, s = x.mean(0), x.std(0) + 1e-12
    d = lambda v: np.column_stack([np.ones(len(v)), (v - m) / s])
    return d(z) @ np.linalg.lstsq(d(x), y, rcond=None)[0]


def folds_of(n):
    """[(fitting people, held people, [(inner fitting, inner held)])], the study's outer folds."""
    import code_to_code as T

    out, rng = [], np.random.default_rng(383)
    for h in T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h)
        parts = np.array_split(rng.permutation(fit), INNER)
        out.append((fit, h, [(np.setdiff1d(fit, p), p) for p in parts]))
    return out


def own_parts(t, near, folds):
    """Per outer fold, everyone's own part: H minus Near's out-of-sample prediction of it (held people: fitted on the fitting people; fitting people: inner folds)."""
    out = []
    for fit, h, inner in folds:
        u = np.full(t.shape, np.nan)
        u[h] = t[h] - ols(near[fit], t[fit], near[h])
        for f, p in inner:
            u[p] = t[p] - ols(near[f], t[f], near[p])
        out.append(u)
    return out


def reader(kind):
    import core281 as C
    import code_to_code as T
    import score260
    from sklearn.linear_model import RidgeCV

    score260.CURRENT["label"] = "hippo"
    curved = C.predict_k("wide")

    def read(x, y, z):
        """{reader: predictions at z}, x and y of the fitting people, y scaled inside."""
        x, z = T.standardize(x, z)
        m, s = y.mean(0), y.std(0) + 1e-12
        v = (y - m) / s
        if kind == "curved":
            p = curved(x, z, y)  # the study hands its table's columns over as they are
            return {"straight": p["linear"], "curved": p["kernel"]}
        ridge = RidgeCV(alphas=score260.GRIDS["wide"]["ridge"], alpha_per_target=True).fit(x, v)
        return {"straight": np.asarray(ridge.predict(z)).reshape(len(z), y.shape[1]) * s + m}

    return read


def one_code(job):
    """Readings of one code: per reader, the held people's (n, 3 targets + 3 own parts) and, per outer fold, everyone's (inner folds for the fitting people)."""
    x, t, own, folds, nested = job
    read_all, n = reader("curved"), len(t)
    names = ("straight", "curved")
    outer = {k: np.zeros((n, 6)) for k in names}
    each = {k: np.full((len(folds), n, 3), np.nan) for k in nested}
    inner_read = reader("curved" if "curved" in nested else "straight")
    for i, (fit, h, inner) in enumerate(folds):
        p = read_all(x[fit], np.column_stack([t[fit], own[i][fit]]), x[h])
        for k in names:
            outer[k][h] = p[k]
        for k in nested:
            each[k][i][h] = p[k][:, :3]
        for f, q in inner if nested else ():
            p = inner_read(x[f], t[f], x[q])
            for k in nested:
                each[k][i][q] = p[k]
    return outer, each


# --- scores --------------------------------------------------------------------------------------------------------------


class People:
    """R2 on the new people and on the resamples of them (row 0: as they are)."""

    def __init__(self, new, seed):
        import adni_anchors as A

        n = int(new.sum())
        self.new = new
        self.w = np.vstack([np.ones(n), [np.bincount(r, minlength=n) for r in A.boot_indices(n, seed=seed)]]).astype(float)

    def r2(self, y, e):
        """y (people,), errors e (people, ...) over everyone; (1 + resamples, ...)."""
        y, e = y[self.new], e[self.new]
        total = self.w @ y**2 - (self.w @ y) ** 2 / self.w.sum(1)
        sse = self.w @ (e**2).reshape(len(y), -1)
        return (1 - sse / total[:, None]).reshape(len(self.w), *e.shape[1:])


def alone(y, z, folds):
    out = np.zeros(len(y))
    for fit, h, _ in folds:
        out[h] = ols(z[fit], y[fit], z[h])
    return out


def with_reading(y, z, each, folds):
    out = np.zeros(len(y))
    for i, (fit, h, _) in enumerate(folds):
        d = np.column_stack([z, each[i]])
        out[h] = ols(d[fit], y[fit], d[h])
    return out


def copies(y, signal, z, noise, folds, people):
    """Blurred copies of a signal (per outer fold, everyone's value) joined with a set (None: alone): R2 averaged over the draws, (1 + resamples, levels)."""
    sizes = np.sqrt(np.var(y) * (1 / R2S - 1))
    if z is None:
        z = np.zeros((len(y), 0))
    err = np.zeros((len(y), noise.shape[1], len(sizes) + 1))
    for i, (fit, h, _) in enumerate(folds):
        m, s = z[fit].mean(0), z[fit].std(0) + 1e-12
        d = lambda r: np.column_stack([np.ones(len(r)), (z[r] - m) / s])
        q = np.column_stack([y, signal[i], noise])
        c = np.linalg.lstsq(d(fit), q[fit], rcond=None)[0]
        f, g = q[fit] - d(fit) @ c, q[h] - d(h) @ c  # what the set leaves
        for j, size in enumerate([*sizes, 0.0]):
            bf, bh = f[:, 1:2] + size * f[:, 2:], g[:, 1:2] + size * g[:, 2:]
            top, low = (bf * f[:, :1]).sum(0), (bf**2).sum(0)
            beta = np.where(low > 1e-9 * len(fit), top / np.maximum(low, 1e-300), 0.0)
            err[h, :, j] = g[:, :1] - bh * beta
    return np.stack([people.r2(y, err[:, k]) for k in range(noise.shape[1])]).mean(0)


def matched(r, own, gain):
    """The gain of the blurred copies whose own R2 is r, in each resample; and whether r is beyond the clearest copy."""
    out = np.array([np.interp(x, m[np.argsort(m)], g[np.argsort(m)]) for x, m, g in zip(r, own, gain)])
    return out, bool(r[0] > own[0].max())


def ends(x):
    return [float(x[0]), *(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))]


def analyse(codes, t, sets, new, saved=None, jobs=8, nested=lambda width: ("straight",), seed=181, widths=PAIR, draws=DRAWS, shuffle=True):
    from joblib import Parallel, delayed

    t0, n = time.time(), len(t)
    folds, people = folds_of(n), People(new, seed)
    own = own_parts(t, sets["Near"], folds)
    kinds = {k: w for w in widths for k in PAIR[w]}
    want = [k for k in codes if k[0] in kinds]
    work = [(codes[k], t, own, folds, nested(kinds[k[0]])) for k in want]
    rng = np.random.default_rng([383, 1])
    if shuffle:
        work += [(codes[k][rng.permutation(n)], t, own, folds, ()) for k in want]
    got = Parallel(n_jobs=jobs)(delayed(one_code)(j) for j in work)
    print(f"readings of {len(want)} codes, {time.time() - t0:.0f} s", flush=True)
    read = dict(zip(want, got))
    truth_own = np.zeros(t.shape)
    for i, (_, h, _) in enumerate(folds):
        truth_own[h] = own[i][h]
    truth = np.column_stack([t, truth_own])
    r2 = lambda outer: np.stack([people.r2(truth[:, j], truth[:, j] - outer[:, j]) for j in range(6)], -1)
    out = {"codes": {}, "widths": {}, "set alone": {}, "checks": {}}
    # what each code reads
    raw = {}
    for k in want:
        raw[k] = {m: r2(v) for m, v in read[k][0].items()}
        old = ~new
        out["codes"]["_".join(k)] = {m: {**dict(zip((*TARGETS, *(f"own {x}" for x in TARGETS)), v[0].tolist())),
                                         "sum, people trained on": float(1 - ((t[old, 0] - read[k][0][m][old, 0]) ** 2).sum() / ((t[old, 0] - t[old, 0].mean()) ** 2).sum())} for m, v in raw[k].items()}
    if saved:
        out["checks"]["repeat"] = {f"{k}, {side}": [saved[k][side], out["codes"][k]["curved"][side]] for k in saved for side in saved[k] if tuple(k.split("_")) in read}
    if shuffle:
        worst = [r2(g[0][m])[0] for g in got[len(want):] for m in ("straight", "curved")]
        out["checks"]["shuffled"] = {"largest": float(np.max(worst)), "median": float(np.median(worst))}
    # the sets, and blurred copies
    noise = np.random.default_rng([383, 2]).standard_normal((n, draws))
    base, curve = {}, {}
    for j, name in enumerate(TARGETS):
        whole = [t[:, j]] * len(folds)
        base[name] = {s: people.r2(t[:, j], t[:, j] - alone(t[:, j], z, folds)) for s, z in sets.items()}
        out["set alone"][name] = {s: ends(v) for s, v in base[name].items()}
        curve[name] = {"alone": copies(t[:, j], whole, None, noise, folds, people), **{s: copies(t[:, j], whole, z, noise, folds, people) - base[name][s][:, None] for s, z in sets.items()}}
    # what the set predicts, blurred (check 1 for Near; the other two beside)
    fake = {}
    for s, z in sets.items():
        mark = own_parts(t[:, :1], z, folds)
        signal = [t[:, 0] - u[:, 0] for u in mark]
        fake[s] = (copies(t[:, 0], signal, None, noise, folds, people), copies(t[:, 0], signal, z, noise, folds, people) - base["sum"][s][:, None])
    print(f"copies, {time.time() - t0:.0f} s", flush=True)
    picks = np.vstack([[0, 1, 2], np.random.default_rng(383).integers(0, 3, (BOOT, 3))])
    out["checks"]["what the set predicts, blurred"] = {}
    for w in widths:
        c, p = PAIR[w]
        runs = {k: [r for r in SEEDS if (k, r) in read] for k in (c, p)}

        def over(kind, f):
            v = np.stack([f((kind, r)) for r in runs[kind]])  # (runs, 1 + resamples)
            return v[picks, np.arange(BOOT + 1)[:, None]].mean(1) if len(v) == 3 else v[0]

        for how in nested(w):
            for j, name in enumerate(TARGETS):
                y, block = t[:, j], {"runs": {k: len(v) for k, v in runs.items()}}
                own_r2 = {k: over(k, lambda q: raw[q][how][:, 3 + j]) for k in (c, p)}
                full = {k: over(k, lambda q: raw[q][how][:, j]) for k in (c, p)}
                block |= {"contrastive": ends(full[c]), "autoencoder": ends(full[p]), "lead": ends(full[c] - full[p]), "own contrastive": ends(own_r2[c]), "own autoencoder": ends(own_r2[p]), "own lead": ends(own_r2[c] - own_r2[p]), "after": {}}
                left = {}
                for s, z in sets.items():
                    gain = {q: people.r2(y, y - with_reading(y, z, read[q][1][how][:, :, j], folds)) - base[name][s] for k in (c, p) for q in ((k, r) for r in runs[k])}
                    g = {k: over(k, lambda q: gain[q]) for k in (c, p)}
                    left[s] = g[c] - g[p]
                    yard = {k: over(k, lambda q: matched(raw[q][how][:, j], curve[name]["alone"], curve[name][s])[0]) for k in (c, p)}
                    ya = yard[c] - yard[p]
                    block["after"][s] = {"gain contrastive": ends(g[c]), "gain autoencoder": ends(g[p]), "left": ends(left[s]), "yardstick": ends(ya), "yardstick minus left": ends(ya - left[s]), "share of the yardstick": float(left[s][0] / ya[0]) if ya[0] else None,
                                         "runs left": [float(gain[c, r][0] - gain[p, r if (p, r) in gain else "42"][0]) for r in runs[c]]}
                    if name == "sum":
                        f = {k: over(k, lambda q: matched(raw[q][how][:, j], *fake[s])[0]) for k in (c, p)}
                        beyond = [f"{q[0]}_{q[1]}" for q in gain if matched(raw[q][how][:, j], *fake[s])[1]]
                        out["checks"]["what the set predicts, blurred"][f"{w}; {how}; {s}"] = {"lead left": ends(f[c] - f[p]), "beyond the set": beyond}
                block["Near minus Far"], block["Near minus General"] = ends(left["Near"] - left["Far"]), ends(left["Near"] - left["General"])
                out["widths"][f"{w}; {how}; {name}"] = block
    out["seconds"] = round(time.time() - t0)
    return out


# --- the rules -----------------------------------------------------------------------------------------------------------


def verdict(b):
    if b["lead"][1] <= 0:
        return "NOTHING TO EXPLAIN: the lead is not clearly above 0"
    n = b["after"]["Near"]
    left, yard, gap = n["left"], n["yardstick"], n["yardstick minus left"]
    if left[0] <= yard[0] / 4 and gap[1] > 0:
        nearby = b["Near minus Far"][2] < 0 and b["Near minus General"][2] < 0
        return "EXPLAINED BY THE NEIGHBOURS" + ("" if nearby else ", but 'nearby' may not be said: THE GENERAL PATTERN OF THE BRAIN")
    if left[1] > 0 and left[0] >= yard[0] / 2:
        return "NOT EXPLAINED by the neighbours"
    return "PARTLY / CAN'T TELL"


def checks(d):
    c = d["checks"]
    return {"the saved numbers repeat (.01)": bool(c.get("repeat")) and max(abs(a - b) for a, b in c["repeat"].values()) <= REPEAT,
            "blurred copies of what Near predicts leave no lead (.01)": all(abs(v["lead left"][0]) <= FLAT for k, v in c["what the set predicts, blurred"].items() if k.endswith("straight; Near") and not k.startswith("regions")),
            "shuffled people read nothing (.02)": c["shuffled"]["largest"] <= NOTHING}


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, u = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f}"
    ok, c = checks(d), d["checks"]
    lines = [f"PEOPLE {json.dumps(d.get('counts'))}", "CHECKS"] + [f"  {k}: {'PASS' if v else 'FAIL'}" for k, v in ok.items()]
    if c.get("repeat"):
        lines.append(f"  largest distance to a saved R2, curved reader: {max(abs(a - b) for a, b in c['repeat'].values()):.1e} ({len(c['repeat'])} numbers)")
    lines += [f"  shuffled: largest {c['shuffled']['largest']:.3f}, median {c['shuffled']['median']:.3f}"]
    lines += [f"  blurred prediction, {k}: lead left {s(v['lead left'])}" + (f"; reads H better than the set does: {', '.join(v['beyond the set'])}" if v["beyond the set"] else "") for k, v in c["what the set predicts, blurred"].items()]
    lines += ["SET ALONE, R2 of H: " + "; ".join(f"{k} {s(v)}" for k, v in d["set alone"]["sum"].items())]
    for k, b in d["widths"].items():
        lines += [f"\n{k}: contrastive {u(b['contrastive'])}, autoencoder {u(b['autoencoder'])}, lead {s(b['lead'])}",
                  f"  own part: contrastive {s(b['own contrastive'])}, autoencoder {s(b['own autoencoder'])}, difference {s(b['own lead'])}"]
        lines += [f"  after {x:8s} left {s(v['left'])}; yardstick {s(v['yardstick'])}; yardstick minus left {s(v['yardstick minus left'])}; share {v['share of the yardstick']:.2f}; runs {', '.join(f'{r:+.3f}' for r in v['runs left'])}" for x, v in b["after"].items()]
        lines.append(f"  Near minus Far {s(b['Near minus Far'])}; Near minus General {s(b['Near minus General'])}")
    b = d["widths"][f"{MAIN}; straight; sum"]
    lines.append("\nVERDICT (512 units, straight line, Near): " + (verdict(b) if all(ok.values()) else "NONE, a check fails"))
    if all(ok.values()):
        lines.append("OWN PART: " + ("CONTRASTIVE READS IT BETTER" if b["own lead"][1] > 0 else "no clear difference; 'contrastive reads the own part better' may not be said"))
        lines.append("Without a verdict, the same words: " + "; ".join(f"{k}: {verdict(v)}" for k, v in d["widths"].items() if not k.startswith(f"{MAIN}; straight; sum")))
    lines.append("\nEACH CODE, R2 of H straight / curved (people trained on, straight)")
    lines += [f"  {k:10s} {v['straight']['sum']:.3f} / {v['curved']['sum']:.3f} ({v['straight']['sum, people trained on']:.3f}); left {v['straight']['left']:.3f} / {v['curved']['left']:.3f}; right {v['straight']['right']:.3f} / {v['curved']['right']:.3f}" for k, v in d["codes"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("score", "rule"))
    p.add_argument("path")
    p.add_argument("--out")
    p.add_argument("--jobs", type=int, default=8)
    for f in ("--adni", "--anchors", "--freesurfer", "--manifest"):
        p.add_argument(f)
    a = p.parse_args()
    if a.cmd == "rule":
        return rule(a.path, a.out)
    codes, t, sets, new, counts = load(a)
    print("LOADED", json.dumps(counts), flush=True)
    saved = json.loads((H / "saved383.json").read_text())
    d = analyse(codes, t, sets, new, saved, a.jobs, lambda w: ("straight", "curved") if w in (MAIN, "regions") else ("straight",))
    d["counts"] = counts
    tmp = a.path + ".part"
    Path(tmp).write_text(json.dumps(d))
    os.replace(tmp, a.path)
    print("SCORED", flush=True)


if __name__ == "__main__":
    main()
