"""Stage 303: does a lost, linked factor cost what the cost rule says? The rules are in NOTES.md, fixed before this file.

    python cost303.py repeat N    this machine repeats 200 saved stage 298 estimates (run first)
    python cost303.py gates N     gates 1 to 4, then the unread shares   -> out/gates.txt, gates.json, controls.csv, unread.json
    python cost303.py codes N     the 36,000 estimates with codes        -> out/codes.csv (only if all four gates passed)
    python cost303.py read        R1, R2, R3 and the verdict             -> out/rules.txt, result.json

N is the number of workers. Simulated people only, no training. The studies and the estimator are stage 298's: the same steps, with
seven factors for its eight and sulcal width for its spot."""

import csv
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

HERE = Path(__file__).resolve().parent
CAUSAL, STUDY, ROOT, OUT = HERE.parent, HERE.parents[1], HERE.parents[3], HERE / "out"
sys.path[:0] = [str(ROOT), str(STUDY), str(CAUSAL / "stage96")]
import nonlinear_complete as NC  # noqa: E402  stage 96: the reader's grid
import own_directions as O  # noqa: E402  the reader's folds and scaling
from eval.causal.effect_estimation import estimate_ate, unadjusted_ate  # noqa: E402
from eval.causal.tabular_scm import simulate_tabular  # noqa: E402
from eval.metrics.bundle_identity import factor_digest  # noqa: E402

NAMES = ("brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal")
J = NAMES.index("sulcal")
SCANS, CONDITIONS, CONTROLS = ("T1", "FLAIR"), ("on", "off"), ("none", "tabular", "six", "seven")
FILE = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos{}_abl_codebatch_predict1_c{}_20k_a100_s{}"
TEN, FIFTEEN = tuple(range(6, 16)), (*range(36, 41), *range(66, 76))
GROUPS = {  # name: (tag in the file name, units, training seeds)
    "s1_c8": ("_s279s1", 8, TEN),
    "s1_c10": ("_s279s1", 10, TEN),
    "main_c8": ("_s279m", 8, TEN),
    "main_c10": ("", 10, FIFTEEN),
}
TASKS, MARGIN, HELD = range(100), 0.02, 0.40


def require(ok, message):
    if not ok:
        raise ValueError(message)


# ---------------------------------------------------------------- the studies and the estimate (stage 298's)


def studies(z, seed, j):
    """One simulated treatment study in two versions. On: every factor drives treatment and outcome. Off: factor j drives neither."""
    w = simulate_tabular(z, seed=seed).covariates
    streams = np.random.SeedSequence(seed).spawn(5)
    signs = np.random.default_rng(streams[0]).choice((-1.0, 1.0), size=z.shape[1])
    rng = np.random.default_rng(streams[2])
    uniform, noise = rng.random(len(z)), rng.standard_normal(len(z))
    terms = (z - z.mean(axis=0)) / z.std(axis=0) * signs
    q = terms.sum(axis=1)
    on = (q - q.mean()) / q.std()
    out = {}
    for key, image in (("on", on), ("off", on - terms[:, j] / q.std())):
        index = image + (w[:, 0] + w[:, 1]) / np.sqrt(3.2)
        p = 0.1 + 0.8 / (1 + np.exp(-np.clip(index, -700, 700)))
        a = (uniform < p).astype(int)
        y0 = index + 0.5 * w[:, 2] + noise
        y1 = y0 + 1.0
        out[key] = dict(w=w, a=a, y=y0 + a, index=index, p=p, y0=y0, y1=y1)
    return out


def folds_for(n):
    return tuple(KFold(5, shuffle=True, random_state=0).split(np.zeros(n)))


def fit(s, x, folds, own_scale):
    """Estimate minus the true effect, 1. The first `own_scale` columns of x are scaled one by one."""
    if x is None:
        r = unadjusted_ate(s["a"], s["y"])
    else:
        r = estimate_ate(s["a"], s["y"], x, folds, learner="rbf", clip=0.025, seed=0, tabular_width=own_scale)
    require(np.isfinite(list(r.values())).all(), "an estimate is not finite")
    return r["ate"] - 1.0, r.get("clipped_fraction", 0.0)


def control_rows(z, folds, seed, j):
    """No code: nothing, the three table columns, those and every factor but j, those and every factor."""
    rows = []
    for key, s in studies(z, seed, j).items():
        for arm, x in zip(CONTROLS, (None, s["w"], np.c_[s["w"], np.delete(z, j, axis=1)], np.c_[s["w"], z])):
            rows.append((key, arm, seed, *fit(s, x, folds, 0 if x is None else x.shape[1])))
    return rows


def code_rows(z, codes, folds, seed, j):
    """Each code beside the table columns, alone (given 0) and with the true factor j (given 1)."""
    rows = []
    for key, s in studies(z, seed, j).items():
        for given, base in enumerate((s["w"], np.c_[s["w"], z[:, j]])):
            for label, code in codes.items():
                rows.append((key, given, *label, seed, *fit(s, np.c_[base, code], folds, base.shape[1])))
    return rows


# ---------------------------------------------------------------- the reader (stage 96's)


def reader(x, y):
    """R2 of each column of y on held-out people. One penalty and one width for all columns, chosen inside the training part."""
    x, y = O.standardized(x), O.standardized(y)
    p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), x, y, cv=O.FOLDS)
    return 1 - ((y - p.reshape(y.shape)) ** 2).mean(axis=0) / y.var(axis=0)


# ---------------------------------------------------------------- the 45 files


def load():
    """(group, seed, scan) -> code, the seven true factors, their own parts. Any broken fact of gate 1 stops it."""
    codes, first = {}, None
    for group, (tag, units, seeds) in GROUPS.items():
        for seed in seeds:
            name = FILE.format(tag, units, seed)
            with np.load(CAUSAL / f"{name}.npz", allow_pickle=False) as d:
                m, people = json.loads(str(d["meta"])), (d["z_content"], d["z_own"], d["causal_adj"])
                first = first or people
                require(all(np.array_equal(a, b) for a, b in zip(people, first)), f"{name}: other people or another order")
                require(tuple(m["content_factor_names"]) == NAMES and people[0].shape == (1000, 7), f"{name}: factors")
                require(m["factor_digest"] == factor_digest(d) and m["views"] == ["1", "2"], f"{name}: identity")
                require(Path(m["source_run"]).name == name and m["step"] == 20000 and m["features"] == "code", f"{name}: run")
                require(m["n_rows"] == 1000 and m["evaluation_distribution"] == "match" and not m["untrained"], f"{name}: rows")
                for scan, key in zip(SCANS, ("emb_view1", "emb_view2")):
                    x = d[key].astype(float)
                    require(x.shape == (1000, units) and np.isfinite(x).all() and (x.std(axis=0) > 0).all(), f"{name}: code")
                    codes[group, seed, scan] = x
    require(len(codes) == 90, "not 45 codes")
    return codes, first[0].astype(float), first[1].astype(float)


# ---------------------------------------------------------------- workers


def start():
    global CODES, Z, OWN, FOLDS
    warnings.simplefilter("ignore")
    warnings.simplefilter("error", ConvergenceWarning)
    CODES, Z, OWN = load()
    FOLDS = folds_for(len(Z))


def job(what):
    kind, key = what
    if kind == "control":
        return control_rows(Z, FOLDS, key, J)
    if kind == "code":
        return code_rows(Z, CODES, FOLDS, key, J)
    x = CODES[key]
    return key, reader(x, OWN).tolist(), reader(x, Z).tolist(), float(reader(x, Z[:, [J]])[0])


def pool(workers):
    return mp.get_context("spawn").Pool(int(workers), initializer=start)


# ---------------------------------------------------------------- the draws and the rules


def draws():
    """10,000 draws: how often each of the seeds 6-15, the 15 main seeds of 10 units and the 100 studies is taken, as shares."""
    rng, sizes = np.random.default_rng(303), (10, 15, 100)
    picks = [[rng.integers(n, size=n) for n in sizes] for _ in range(10000)]
    return [np.array([np.bincount(p[i], minlength=n) for p in picks]) / n for i, n in enumerate(sizes)]


def ci(point, drawn):
    return [float(point), *map(float, np.percentile(drawn, [2.5, 97.5]))]


def inside(x):
    return x[1] > -MARGIN and x[2] < MARGIN


def sensitivity(e, w):
    """Gate 4. e[condition, arm]: the 100 errors without a code."""
    lines, ok, left_out = [], True, {}
    for key in CONDITIONS:
        x = e[key, "six"] - e[key, "seven"]
        left_out[key] = ci(x.mean(), w[2] @ x)
        bias = {arm: float(e[key, arm].mean()) for arm in CONTROLS}
        good = abs(bias["seven"]) <= 0.03 and (left_out[key][0] >= MARGIN and left_out[key][1] > 0 if key == "on" else inside(left_out[key]))
        ok &= bool(good)
        lines.append(f"  {key:3s} bias: " + ", ".join(f"{a} {bias[a]:+.4f}" for a in CONTROLS) + f"; leaving sulcal width out adds {show(left_out[key])}")
    return ok, lines, left_out


def contrasts(e, u, left_out, share):
    """Everything the rules read, per scan, as [mean, low, high]. e[condition, given, group, scan]: seeds x studies. u[group, scan]: the
    unread share per seed. left_out: the bias added by leaving the factor out, on - off, per study. share: its part the others miss."""
    ten, fifteen, tasks = draws()
    price, price_drawn, out = left_out.mean() / share, tasks @ left_out / share, {}

    def crossed(x, seeds):
        return ((seeds @ x) * tasks).sum(axis=1)

    for scan in SCANS:
        r = out[scan] = {"price": ci(price, price_drawn)}
        for units, seeds in ((8, ten), (10, fifteen)):
            lost, kept = f"s1_c{units}", f"main_c{units}"

            def gap(f):
                a, b = f(lost), f(kept)
                return ci(a.mean() - b.mean(), crossed(a, ten) - crossed(b, seeds))

            r[f"G_on_{units}"] = gap(lambda g: e["on", 0, g, scan])
            r[f"G_off_{units}"] = gap(lambda g: e["off", 0, g, scan])
            r[f"D_{units}"] = gap(lambda g: e["on", 0, g, scan] - e["off", 0, g, scan])
            r[f"D_given_{units}"] = gap(lambda g: e["on", 1, g, scan] - e["off", 1, g, scan])
            more = u[lost, scan].mean() - u[kept, scan].mean()
            rule = price_drawn * (ten @ u[lost, scan] - seeds @ u[kept, scan])
            r[f"rule_for_D_{units}"] = ci(price * more, rule)
            a, b = (e["on", 0, g, scan] - e["off", 0, g, scan] for g in (lost, kept))
            r[f"D_minus_rule_{units}"] = ci(a.mean() - b.mean() - price * more, crossed(a, ten) - crossed(b, seeds) - rule)

        def gone(g):
            return e["on", 0, g, scan] - e["on", 1, g, scan] - e["off", 0, g, scan] + e["off", 1, g, scan]

        for name, groups in (("", ("s1_c8", "s1_c10")), ("_8", ("s1_c8",)), ("_10", ("s1_c10",))):
            x, s = np.mean([gone(g) for g in groups], axis=0), np.mean([u[g, scan] for g in groups], axis=0)
            c, k = crossed(x, ten), price_drawn * (ten @ s)
            r[f"C{name}"], r[f"rule_for_C{name}"] = ci(x.mean(), c), ci(price * s.mean(), k)
            r[f"C_minus_rule{name}"], r[f"U{name}"] = ci(x.mean() - price * s.mean(), c - k), ci(s.mean(), ten @ s)
    return out


def judge(r):
    """The three rules and the verdict, in the words of the table in NOTES.md."""
    cells = [(scan, units) for scan in SCANS for units in (8, 10)]
    r1 = {f"{s} {n}": bool(r[s][f"D_{n}"][0] >= MARGIN and r[s][f"D_{n}"][1] > 0 and r[s][f"G_on_{n}"][1] > 0) for s, n in cells}

    def word(x):
        return "passes" if inside(x) else "costs more than the rule" if x[1] > MARGIN else "costs less than the rule" if x[2] < -MARGIN else "unresolved"

    r2 = {s: word(r[s]["C_minus_rule"]) for s in SCANS}
    r3 = {f"{s} {n}": bool(inside(r[s][f"D_given_{n}"])) for s, n in cells}
    one, two, three = all(r1.values()), all(v == "passes" for v in r2.values()), all(r3.values())
    verdict = "No clear cost" if not one else "Unresolved" if not three else "The cost rule holds" if two else "It costs, but not by the rule"
    return {"R1": one, "R2": two, "R3": three, "R1 cells": r1, "R2 words": r2, "R3 cells": r3, "verdict": verdict}


def show(x):
    return f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"


# ---------------------------------------------------------------- the steps


def table(path, keys):
    """A saved table as key -> study -> (error, clipped). Refuses a row that comes twice."""
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            cell = out.setdefault(tuple(row[k] for k in keys), {})
            require(int(row["task"]) not in cell, f"twice: {row}")
            cell[int(row["task"])] = float(row["error"]), float(row["clipped"])
    return out


def repeat_one(what):
    names = ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"]
    warnings.simplefilter("error", ConvergenceWarning)
    codes, z = {}, None
    for bank, units, seed in (("h", 9, 6), ("l", 9, 9), ("h", 11, 12), ("l", 11, 15)):
        with np.load(CAUSAL / f"{FILE.format('_s283' + bank, units, seed)}.npz", allow_pickle=False) as d:
            require(json.loads(str(d["meta"]))["content_factor_names"] == names, "stage 298's factors")
            z = d["z_content"].astype(float)
            for scan, key in zip(SCANS, ("emb_view1", "emb_view2")):
                codes[bank, units, seed, scan] = d[key].astype(float)
    return control_rows(z, folds_for(1000), what, 3) + code_rows(z, codes, folds_for(1000), what, 3)


def step_repeat(workers):
    """200 of stage 298's saved estimates again: 4 codes, 2 scans, with and without the spot, on and off, studies 0-4, and the controls."""
    s298, gap = CAUSAL / "stage298/results", []
    old = {**table(s298 / "codes.csv", ("condition", "given", "bank", "width", "seed", "view")), **table(s298 / "controls.csv", ("condition", "arm"))}
    arm = {"six": "seven", "seven": "eight"}  # stage 298 had one factor more
    with mp.get_context("spawn").Pool(int(workers)) as p:
        for rows in p.imap(repeat_one, range(5)):
            for *key, task, error, _ in rows:
                gap.append(abs(error - old[tuple(str(arm.get(k, k)) for k in key)][task][0]))
    ok = len(gap) == 200 and max(gap) <= 1e-4
    line = f"repeat: {len(gap)} saved stage 298 estimates, largest difference {max(gap):.1e}, mean {np.mean(gap):.1e} (bar .0001): {'repeats' if ok else 'DOES NOT REPEAT'}"
    OUT.mkdir(exist_ok=True)
    (OUT / "repeat.txt").write_text(f"{sys.platform}, numpy {np.__version__}\n{line}\n")
    print(line)


def check_studies(z):
    """Gate 3 for all 100 studies: the largest departure from each fact it states."""
    worst = {"on is the simulator's own study": 0.0, "the six other weights": 0.0, "sulcal width's weight when off": 0.0, "the true effect minus 1": 0.0}
    smallest, zs = np.inf, (z - z.mean(axis=0)) / z.std(axis=0)
    for seed in TASKS:
        s, ref = studies(z, seed, J), simulate_tabular(z, seed=seed)
        require(np.array_equal(s["on"]["a"], ref.treatment) and np.array_equal(s["on"]["w"], s["off"]["w"]), f"study {seed}")
        gap = [np.abs(s["on"][k] - getattr(ref, r)).max() for k, r in (("p", "propensity"), ("y0", "y0"), ("y1", "y1"), ("y", "outcome"))]
        worst["on is the simulator's own study"] = max(worst["on is the simulator's own study"], *gap)
        x = np.c_[np.ones(len(z)), zs, s["on"]["w"]]  # the weights, read back from the finished study by least squares
        on, off = (np.linalg.lstsq(x, s[k]["index"], rcond=None)[0] for k in CONDITIONS)
        same = np.delete(on - off, 1 + J)
        worst["the six other weights"] = max(worst["the six other weights"], np.abs(same).max())
        worst["sulcal width's weight when off"] = max(worst["sulcal width's weight when off"], abs(off[1 + J]))
        smallest = min(smallest, abs(on[1 + J]))
        noise = [s[k]["y0"] - s[k]["index"] for k in CONDITIONS]
        require(np.abs(noise[0] - noise[1]).max() < 1e-10, f"study {seed}: other noise")
        for k in CONDITIONS:
            worst["the true effect minus 1"] = max(worst["the true effect minus 1"], np.abs(s[k]["y1"] - s[k]["y0"] - 1).max())
            require(np.array_equal(s[k]["y"], np.where(s[k]["a"] == 1, s[k]["y1"], s[k]["y0"])), f"study {seed}: outcome")
            require(all(np.unique(s[k]["a"][train]).size == 2 for train, _ in folds_for(len(z))), f"study {seed}: one arm is empty")
    return max(worst.values()) < 1e-10 and smallest > 0.1, worst, smallest


def step_gates(workers):
    OUT.mkdir(exist_ok=True)
    t0, lines, passed = time.time(), [], {}

    def say(n, ok, text):
        passed[n] = bool(ok)
        lines.append(f"gate {n}: {'passes' if ok else 'FAILS'}. {text}")
        print(lines[-1], flush=True)

    codes, z, _ = load()
    say(1, True, f"{len(codes) // 2} files, the same {len(z)} people in the same order, sulcal width is factor {J + 1} of {len(NAMES)}")
    ok, worst, smallest = check_studies(z)
    say(3, ok, "100 studies; largest departures: " + ", ".join(f"{k} {v:.0e}" for k, v in worst.items()) + f"; sulcal width's weight when on is {smallest:.2f} or more")
    with pool(workers) as p:
        controls = [row for rows in p.imap(job, [("control", t) for t in TASKS]) for row in rows]
        with (OUT / "controls.csv").open("w", newline="") as f:
            csv.writer(f).writerows([("condition", "arm", "task", "error", "clipped"), *controls])
        e = {k: np.array([v[t][0] for t in TASKS]) for k, v in table(OUT / "controls.csv", ("condition", "arm")).items()}
        ok, more, left_out = sensitivity(e, draws())
        say(4, ok, "the true factors in place of a code\n" + "\n".join(more))
        read = {}
        for key, own, whole, alone in p.imap_unordered(job, [("read", k) for k in codes]):
            read["{} {} {}".format(*key)] = {"own": own, "unread": [1 - v for v in whole], "sulcal_unread_read_alone": 1 - alone}
    share = float(1 - reader(np.delete(z, J, axis=1), z[:, [J]])[0])
    (OUT / "unread.json").write_text(json.dumps({"names": NAMES, "not_predicted_by_the_six_others": share, "codes": read}, indent=1) + "\n")
    saved = json.loads((CAUSAL / "stage279/scores.json").read_text())["rows"]
    pairs = [(read[f"{g} {s} {v}"]["own"][J], saved[f"{g}_s{s}"][v]["r2"][J]) for g in ("s1_c8", "s1_c10") for s in TEN for v in SCANS]
    gap, top = max(abs(a - b) for a, b in pairs), max(a for a, _ in pairs)
    say(2, gap <= 1e-3 and top < HELD, f"sulcal width's own part in the 20 S1 codes: highest {top:+.3f} (bar below .40), largest gap to stage 279 {gap:.1e} over {len(pairs)} readings")
    for g in GROUPS:
        a = [np.mean([read[f"{g} {s} {v}"][k][J] for s in GROUPS[g][2]]) for k in ("own", "unread") for v in SCANS]
        lines.append(f"  {g:8s} sulcal width, T1 / FLAIR: own part {a[0]:+.3f} / {a[1]:+.3f}, unread share of the whole {a[2]:.3f} / {a[3]:.3f}")
    lines.append(f"  the six other true factors leave {share:.3f} of sulcal width unpredicted; all four gates pass: {all(passed.values())}")
    print("\n".join(lines[-5:]), f"\n{time.time() - t0:.0f} s")
    (OUT / "gates.txt").write_text("\n".join(lines) + "\n")
    (OUT / "gates.json").write_text(json.dumps({"passed": passed, "left_out": left_out}, indent=1) + "\n")


def step_codes(workers):
    require(list(json.loads((OUT / "gates.json").read_text())["passed"].values()) == [True] * 4, "a gate has not passed")
    t0 = time.time()
    with pool(workers) as p, (OUT / "codes.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(("condition", "given", "group", "seed", "scan", "task", "error", "clipped"))
        for n, rows in enumerate(p.imap(job, [("code", t) for t in TASKS]), 1):
            require(len(rows) == 360, "a fit is missing")
            w.writerows(rows)
            f.flush()
            if n % 10 == 0:
                print(f"{n} of 100 studies, {time.time() - t0:.0f} s", flush=True)
    print("DONE")


def step_read():
    raw = table(OUT / "codes.csv", ("condition", "given", "group", "seed", "scan"))
    require(len(raw) == 360 and all(sorted(v) == list(TASKS) for v in raw.values()), "the table is not complete")
    cell = {k: np.array([v[t] for t in TASKS]) for k, v in raw.items()}
    e = {(c, g, k, v): np.array([cell[c, str(g), k, str(s), v][:, 0] for s in GROUPS[k][2]]) for c in CONDITIONS for g in (0, 1) for k in GROUPS for v in SCANS}
    ctl = {k: np.array([v[t][0] for t in TASKS]) for k, v in table(OUT / "controls.csv", ("condition", "arm")).items()}
    un = json.loads((OUT / "unread.json").read_text())
    share, get = un["not_predicted_by_the_six_others"], un["codes"]
    u = {(g, v): np.array([get[f"{g} {s} {v}"]["unread"][J] for s in GROUPS[g][2]]) for g in GROUPS for v in SCANS}
    alone = {(g, v): np.array([get[f"{g} {s} {v}"]["sulcal_unread_read_alone"] for s in GROUPS[g][2]]) for g in GROUPS for v in SCANS}
    on_only, off_only = (ctl[c, "six"] - ctl[c, "seven"] for c in CONDITIONS)
    r = contrasts(e, u, on_only - off_only, share)
    v = judge(r)
    other = {"price from the on studies alone": contrasts(e, u, on_only, share), "sulcal width read alone": contrasts(e, alone, on_only - off_only, share)}
    price = r["T1"]["price"][0]

    rows = []
    for g, (_, units, seeds) in GROUPS.items():
        for i, s in enumerate(seeds):
            for scan in SCANS:
                b = {f"bias_{c}{'_given' if k else ''}": float(e[c, k, g, scan][i].mean()) for c in CONDITIONS for k in (0, 1)}
                own = get[f"{g} {s} {scan}"]["own"][J]
                rows.append({"code": f"{g}_s{s}", "dataset": "S1" if g[:2] == "s1" else "main", "units": units, "seed": s, "scan": scan, "sulcal_own_part": own,
                             "holds_sulcal": bool(own >= HELD), "sulcal_unread": float(u[g, scan][i]), **b,
                             "gone_when_given": b["bias_on"] - b["bias_on_given"] - b["bias_off"] + b["bias_off_given"], "rule_says": float(price * u[g, scan][i])})
    a, b = np.array([(x["gone_when_given"], x["rule_says"]) for x in rows]).T
    lost = np.array([x["dataset"] == "S1" for x in rows])
    scatter = {"readings": len(rows), "r": float(np.corrcoef(a, b)[0, 1]), "mean_miss": float((a - b).mean()), "largest_miss": float(np.abs(a - b).max()),
               "mean_miss_S1": float((a - b)[lost].mean()), "largest_miss_S1": float(np.abs(a - b)[lost].max())}

    L = [f"Stage 303. Verdict: {v['verdict']}", "", "Mean bias over 100 studies (the true effect is 1), T1 / FLAIR",
         "  codes                         sulcal width drives   it does not          drives, true value given   does not, given"]
    for g, label in zip(GROUPS, ("S1, 8 units, lost it", "S1, 10 units, lost it", "main, 8 units, kept it", "main, 10 units, kept it")):
        L.append(f"  {label:26s}" + "".join(f"   {e[c, k, g, 'T1'].mean():.4f} / {e[c, k, g, 'FLAIR'].mean():.4f}   " for k in (0, 1) for c in CONDITIONS))
    for arm in CONTROLS:
        L.append(f"  no code: {arm:17s}   {ctl['on', arm].mean():+.4f}               {ctl['off', arm].mean():+.4f}")
    L += ["", f"R1, the loss costs: {'passes' if v['R1'] else 'does not pass'}"]
    L += [f"  {s:5s} {n:2d} units: D {show(r[s][f'D_{n}'])}, G (on) {show(r[s][f'G_on_{n}'])}: {'yes' if v['R1 cells'][f'{s} {n}'] else 'no'}" for n in (8, 10) for s in SCANS]
    L += ["", f"R2, by the amount the rule says: {'passes' if v['R2'] else 'does not pass'}; price {show(r['T1']['price'])}, the six others leave {share:.3f} unpredicted"]
    L += [f"  {s:5s} C {show(r[s]['C'])}, rule {show(r[s]['rule_for_C'])}, U {r[s]['U'][0]:.3f}; C minus rule {show(r[s]['C_minus_rule'])}: {v['R2 words'][s]}" for s in SCANS]
    L += ["", f"R3, the missing factor explains it: {'passes' if v['R3'] else 'does not pass'}"]
    L += [f"  {s:5s} {n:2d} units: D with sulcal width given {show(r[s][f'D_given_{n}'])}: {'yes' if v['R3 cells'][f'{s} {n}'] else 'no'}" for n in (8, 10) for s in SCANS]
    L += ["", "Described, no rule"]
    L += [f"  {s:5s} {n:2d} units: D {r[s][f'D_{n}'][0]:+.4f}, the rule gives {show(r[s][f'rule_for_D_{n}'])}, D minus rule {show(r[s][f'D_minus_rule_{n}'])}; G (off) {show(r[s][f'G_off_{n}'])}" for n in (8, 10) for s in SCANS]
    L += [f"  {s:5s} {n:2d} units: C minus rule {show(r[s][f'C_minus_rule_{n}'])}" for n in (8, 10) for s in SCANS]
    L += [f"  R2 with the {k}: " + ", ".join(f"{s} {show(x[s]['C_minus_rule'])}" for s in SCANS) + f"; verdict {judge(x)['verdict']}" for k, x in other.items()]
    L += [f"  each code's own C against price x U, {scatter['readings']} readings: r {scatter['r']:.3f}, mean miss {scatter['mean_miss']:+.4f}, largest {scatter['largest_miss']:.4f}; the 40 S1 readings alone: mean miss {scatter['mean_miss_S1']:+.4f}, largest {scatter['largest_miss_S1']:.4f}"]
    clipped = max(x[:, 1].mean() for x in cell.values())
    L += [f"  treatment probabilities cut at .025: at most {clipped:.2%} of people in any code"]
    (OUT / "rules.txt").write_text("\n".join(L) + "\n")
    note = "bias = mean estimate over 100 simulated studies minus the true effect, 1. on: sulcal width drives treatment and outcome; off: it drives neither; given: its true value stands beside the code"
    (OUT / "result.json").write_text(json.dumps({"stage": 303, "note": note, "verdict": v, "price": r["T1"]["price"], "not_predicted_by_the_six_others": share, "rules": r,
                                                "controls": {f"{c} {k}": float(ctl[c, k].mean()) for c in CONDITIONS for k in CONTROLS}, "scatter": scatter, "codes": rows,
                                                "described": {k: {**{s: x[s]["C_minus_rule"] for s in SCANS}, "verdict": judge(x)["verdict"]} for k, x in other.items()}}, indent=1) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"repeat": step_repeat, "gates": step_gates, "codes": step_codes, "read": step_read}[sys.argv[1]](*sys.argv[2:])
