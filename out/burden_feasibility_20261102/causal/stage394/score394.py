"""Stage 394's reading (rules: rules_frozen.md), by stage 302's own functions: tally.one (the kernel readout of the own parts), test302.derived (codes side by side), effect302.run (the treatment task).

    python causal/stage394/score394.py bundles        P's codes, trained and untrained, and at the kept checkpoints       (repo root, env394.sh)
    python causal/stage394/score394.py read [--workers 6]
    python causal/stage394/score394.py read --stand-in       testing: stage 302's region codes (Rr) in P's place; writes smoke/, never a result
"""
import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D, ROOT, S302 = S.parents[1], S.parents[3], S.parent / "stage302"
sys.path[:0] = [str(S302), str(S.parent / "stage278")]
import test302 as R  # noqa: E402

S6, KEYS = R.S6, (("T1", "emb_view1"), ("FLAIR", "emb_view2"))
WR = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_nb1999_codebatch_predict0_c11_20k_s{}"
RR = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_cube_nb1999_codebatch_predict0_c8_20k_s{}"
P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_left394_a{}_nb1999_codebatch_predict0_c11_20k_s{}"
FIRST = {a: a + 5 for a in range(6, 11)}
SECOND = {a: a - 5 for a in range(11, 16)}
STEPS, LINE = range(2000, 20001, 2000), 0.02


def pairs():
    """first code's seed -> second network's; the second five only where they were trained."""
    log = lambda a, s: D / "logs" / f"{P.format(a, s)}.log"
    return FIRST | (SECOND if all(log(a, s).exists() for a, s in SECOND.items()) else {})


def word(held, n):
    if n == 5:
        return "finds the missed factor" if held >= 4 else "sometimes (five more runs follow)" if held >= 2 else "does not"
    return "finds the missed factor" if held >= 8 else "sometimes" if held >= 3 else "does not"


def bundles():
    """bundle302.py for each P, trained and at its own start; then the kept checkpoints' codes of the test subjects."""
    (S / "bundles").mkdir(exist_ok=True)
    for a, s in pairs().items():
        for kind in ("", ".floor"):
            out = S / "bundles" / f"{P.format(a, s)}{kind}.npz"
            if not out.exists():
                subprocess.run([sys.executable, str(S302 / "bundle302.py"), str((D / "runs" / P.format(a, s)).relative_to(ROOT)), str(out), *(["--untrained"] if kind else [])], check=True, cwd=ROOT)
        course(a, s)


def course(a, s):
    out = S / "bundles" / f"course_a{a}.npz"
    if out.exists():
        return
    import torch
    import warm

    device, run = torch.device("cuda"), D / "runs" / P.format(a, s)
    report, model, pool, residual, _ = warm.load_ae_run(run, device, trained=True)
    bank, codes = warm.Bank(report["args"]["bank"], "test", report["args"]["t1key"], 1000, residual), {}
    for step in STEPS:
        state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
        model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
        codes[f"s{step}"] = np.stack(warm.features(model, bank, device, pool=pool)["code"]).astype(np.float32)
    with np.load(S / "bundles" / f"{P.format(a, s)}.npz", allow_pickle=True) as b:
        kept = np.stack([b["emb_view1"], b["emb_view2"]])
    if np.abs(codes["s20000"] - kept).max() > 1e-3 * kept.std():
        raise SystemExit(f"P a{a}: the last checkpoint is not the bundle's")
    np.savez(out, **codes)


def ridge_r2(job):
    """The own part from a code by audit302.py's kernel reader, as stage 302 read its checkpoints."""
    label, x, y = job
    import audit302 as A

    return label, A.ridge(x.astype(float), y.astype(float))


def predicted(job):
    """How much of a second code's numbers the first code predicts, new people, straight line, mean over the numbers."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from threadpoolctl import threadpool_limits

    label, x, y = job
    x, guess = (x - x.mean(0)) / x.std(0), np.empty(y.shape)
    with threadpool_limits(limits=1):
        for tr, te in KFold(5, shuffle=True, random_state=0).split(x):
            guess[te] = RidgeCV(alphas=np.logspace(-3, 4, 15), alpha_per_target=True).fit(x[tr], y[tr]).predict(x[te])
    return label, float((1 - ((y - guess) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean())


def of(path):
    with np.load(path, allow_pickle=True) as b:
        return {k: b[k] for k in b.files}


def gain(folder, tasks, seeds):
    """Bias of A + C minus bias of A + P with the spot a confounder, paired by first code and task; and with it out of the task."""
    import effect302 as E
    import wr302 as Z

    p, c, boot, out = Z.fits(folder / "p" / "effect_fits.csv"), Z.fits(folder / "c" / "effect_fits.csv"), E.weights(len(seeds), tasks), {}
    grid = lambda f, key, kind, view: np.array([[f[key, kind, view][s, t] for t in range(tasks)] for s in seeds])
    for view, _ in KEYS:
        apart = float(np.abs(grid(p, "on", "alone", view) - grid(c, "on", "alone", view)).max())
        if apart > 1e-9:
            raise SystemExit(f"the readings of A alone differ by {apart:.1e}: not the same tasks or codes")
        out[view] = {"bias": {"A alone": float(grid(p, "on", "alone", view).mean()), "A + P": float(grid(p, "on", "joined", view).mean()), "A + C": float(grid(c, "on", "joined", view).mean()),
                              "A + the true spot": float(grid(p, "on", "given", view).mean()), "A + P, people shuffled": float(grid(p, "on", "shuffled", view).mean())},
                     "A + C minus A + P": E.interval(grid(c, "on", "joined", view) - grid(p, "on", "joined", view), boot),
                     "the same, the spot out of the task": E.interval(grid(c, "off", "joined", view) - grid(p, "off", "joined", view), boot)}
    out["word"] = "repairs the estimate" if all(out[v]["A + C minus A + P"][0] >= LINE and out[v]["A + C minus A + P"][1] > 0 for v, _ in KEYS) else "does not repair the estimate"
    return out


def read(workers, stand_in, tasks):
    import effect302 as E
    import tally as T

    stage = S / "smoke" if stand_in else S
    second = (lambda a: RR.format(FIRST[a])) if stand_in else (lambda a: P.format(a, who[a]))
    who = FIRST if stand_in else pairs()
    (stage / "bundles").mkdir(parents=True, exist_ok=True), (stage / "run").mkdir(exist_ok=True)
    for name in [WR.format(s) for s in range(6, 16)] + ([RR.format(s) for s in FIRST.values()] if stand_in else []):
        for kind in ("", ".floor"):
            if not (stage / "bundles" / f"{name}{kind}.npz").exists():
                (stage / "bundles" / f"{name}{kind}.npz").symlink_to(S302 / "bundles" / f"{name}{kind}.npz")
    if (stage / "joined").exists():
        shutil.rmtree(stage / "joined")
    file, jobs = lambda name: stage / "bundles" / f"{name}.npz", []
    add = lambda label, path: jobs.append((label, label.split("_")[0], str(Path(path).relative_to(ROOT))))
    for a, s in who.items():
        add(f"P_{a}", file(second(a))), add(f"floor_{a}", file(second(a) + ".floor")), add(f"A+P_{a}", R.derived(stage, WR.format(a), "join", second(a)))
        add(f"A+C_{a}", side(stage, a, s))
        if not stand_in:
            add(f"list_{a}", listed(stage, a))
    for s in range(6, 16):
        add(f"wr_{s}", file(WR.format(s)))
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows["wr_6"]["names"]
    group = lambda k: [rows[f"{k}_{a}"] for a in who]
    past = json.loads((S302 / "run" / "scores_wr.json").read_text())["rows"]
    again = max(abs(x - y) for s in range(6, 16) for v, _ in KEYS for x, y in zip(rows[f"wr_{s}"][v]["r2"], past[f"wr_s{s}"][v]["r2"]))
    held = {k: S6.held_count(group(k), names, "spot") for k in ("P", "floor", "A+P", "A+C") + (() if stand_in else ("list",))}
    gates = {"stage 302's readings of the ten Wr codes again": [bool(again <= 1e-6), again], "untrained P hold the spot": [held["floor"] == 0, held["floor"]]}
    if not stand_in:
        logs = {a: (D / "logs" / f"{P.format(a, s)}.log").read_text() for a, s in who.items()}
        loss = [S6.losses(t) for t in logs.values()]
        gates["every run ends in DONE after step 20,000"] = [all(map(S6.finished, logs.values())), len(logs)]
        gates["loss at least halved from step 50"] = [all(x and y is not None and y <= 0.5 * x for x, y in loss), loss]
        gates["arguments"] = [all(arguments(a, s) for a, s in who.items()), "Wr's but for bank and seed"]
        gates["leftovers built and checked"] = [all((D / f"bank_causal_nofield_fixedpos_s302a_left394_a{a}" / "DONE").exists() for a in who), len(who)]
    from scipy.stats import fisher_exact

    n = len(who)
    out = {"gates": gates, "codes": n, "held": held, "word": word(held["P"], n), "Fisher against Wr's 0 of 10": float(fisher_exact([[held["P"], n - held["P"]], [0, 10]], alternative="greater")[1]),
           "own parts": {k: S6.describe(group(k), names) for k in held}}
    for key, other in (("p", second), ("c", lambda a: WR.format(who[a]))):
        E.run({a: file(WR.format(a)) for a in who}, {a: file(other(a)) for a in who}, stage / "run" / key, workers, tasks)
    out["treatment task"] = gain(stage / "run", tasks, sorted(who))
    todo, line = [], []
    for a, s in who.items():
        x, codes = of(file(WR.format(a))), {"P": of(file(second(a))), "C": of(file(WR.format(s)))}
        todo += [((k, a, v), x[key].astype(float), c[key].astype(float)) for k, c in codes.items() for v, key in KEYS]
        if not stand_in:
            with np.load(S / "bundles" / f"course_a{a}.npz") as z:
                line += [((a, step, v), z[f"s{step}"][v], x["z_own"][:, 3]) for step in STEPS for v in (0, 1)]
    with ProcessPoolExecutor(workers) as pool:
        told, curve = dict(pool.map(predicted, todo)), dict(pool.map(ridge_r2, line))
    out["the first code predicts"] = {k: float(np.mean([v for q, v in told.items() if q[0] == k])) for k in ("P", "C")}
    if line:
        out["the spot over training (lower view)"] = {a: [round(min(curve[a, step, 0], curve[a, step, 1]), 3) for step in STEPS] for a in who}
    out["graph"] = graphs(who, file, second, workers)
    (stage / "run" / "scores.json").write_text(json.dumps({"rows": rows, "report": out}, indent=1) + "\n")
    show(out, names, stage / "run" / "read.txt", stand_in)


def side(stage, a, s):
    """A + C, with a name that says which copy."""
    path = R.derived(stage, WR.format(a), "join", WR.format(s))
    new = path.with_name(f"join_wr_a{a}_c{s}.npz")
    path.rename(new)
    return new


def listed(stage, a):
    """The straight-line list of 11 pairs of patterns, as a bundle."""
    x = of(stage / "bundles" / f"{WR.format(a)}.npz")
    with np.load(D / f"bank_causal_nofield_fixedpos_s302a_left394_a{a}" / "list11.npz") as z:
        x["emb_view1"], x["emb_view2"] = z["t1"].astype(np.float32), z["flair"].astype(np.float32)
    path = stage / "joined" / f"list_a{a}.npz"
    np.savez_compressed(path, **x)
    return path


def arguments(a, s):
    mine, wr = (json.loads((D / "runs" / n / "report.json").read_text())["args"] for n in (P.format(a, s), WR.format(s)))
    differ = {k for k in mine | wr if mine.get(k) != wr.get(k)}
    return differ <= {"bank", "out"} and mine["bank"].endswith(f"_left394_a{a}")


def graphs(who, file, second, workers):
    import describe302 as G
    import effect302 as E

    jobs = []
    for a, s in who.items():
        x, codes = of(file(WR.format(a))), {"A + P": of(file(second(a))), "A + C": of(file(WR.format(s)))}
        names = json.loads(str(x["meta"]))["content_factor_names"]
        jobs += [(k, a, v, np.c_[E.block(x[key]), E.block(c[key])], x["z_content"].astype(float), x["causal_adj"], names) for k, c in codes.items() for v, key in KEYS]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(G._graph, jobs))
    return {k: {q: float(np.mean([r[q] for r in rows if r["arm"] == k])) for q in ("true edges", "wrong edges", "f1", "wrong at the spot")} for k in ("A + P", "A + C")}


def show(o, names, path, stand_in):
    good = all(v[0] for v in o["gates"].values())
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = (["STAND-IN: stage 302's region codes in P's place; nothing here is a result"] if stand_in else []) + [f"check, {k}: {'passes' if v[0] else 'FAILS'} ({v[1]})" for k, v in o["gates"].items()]
    n, t = o["codes"], o["treatment task"]
    lines += [f"THE ANSWER: P holds the spot in {o['held']['P']} of {n}: {o['word']}; Fisher against 0 of 10: p = {o['Fisher against Wr' + chr(39) + 's 0 of 10']:.4f}" if good else "A CHECK FAILS: NOTHING IS READ",
              f"held from A + P: {o['held']['A+P']} of {n}; from A + a plain copy: {o['held']['A+C']} of {n}; untrained P: {o['held']['floor']}" + (f"; the straight-line list: {o['held']['list']}" if "list" in o["held"] else "")]
    lines += [f"{k:6s} median (codes holding): " + " ".join(f"{x[:5]} {v[x]['median']:.2f} ({v[x]['held']})" for x in names) + "; the spot, each: " + " ".join(f"{r:.2f}" for r in v["spot"]["reads"]) for k, v in o["own parts"].items()]
    lines += [f"treatment task: {t['word']}"] + [f"  {v}: bias " + ", ".join(f"{k} {x:+.4f}" for k, x in t[v]["bias"].items()) + f"; A + C minus A + P {f(t[v]['A + C minus A + P'])}; the spot out of the task {f(t[v]['the same, the spot out of the task'])}" for v, _ in KEYS]
    lines += [f"{k}: {json.dumps(o[k])}" for k in ("the first code predicts", "the spot over training (lower view)", "graph") if k in o]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("bundles", "read"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--stand-in", action="store_true")
    p.add_argument("--tasks", type=int, default=100)
    a = p.parse_args()
    bundles() if a.cmd == "bundles" else read(a.workers, a.stand_in, a.tasks)
