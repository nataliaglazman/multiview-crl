"""Stage 370's scores (rules in causal/stage370/NOTES.md). From the repo root:
    python score370.py bundle RUN OUT [--untrained]   (PYTHONPATH: stage 267 first) the maps of one run on the 1,000 test people, beside its code bundle (stage 302's bundle302.py)
    python score370.py read                           the tables, the rule and the recount -> run/read.txt, run/scores.json"""
import json
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
OLD = S.parent / "stage302" / "bundles"
SEEDS = (6, 7, 8, 9, 10)
PLAIN = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_cube_codebatch_predict0_c8_20k_s{}"
NEW = "s370_place1_cube_c8_20k_s{}"
MAPS = {"last": 7, "patch": 5}  # encoder.net[7]: the last map (4 x 4 x 4 x 64); [5]: the map the patch term reads (8 x 8 x 8 x 64)
HOLD = 0.40


def bundle(run, out, untrained):
    import torch
    import bundle277
    import warm

    bundle277.check_trainer()
    device = warm.pick_device()
    with tempfile.TemporaryDirectory() as t:  # stage 302's cut scans were deleted: its runs are pointed at the copy, which has the same checksums
        text = (Path(run) / "report.json").read_text()
        (Path(t) / "report.json").write_text(text.replace("s302a_cube", "s370_cube"))
        (Path(t) / "model.pt").symlink_to((Path(run) / "model.pt").resolve())
        report, model, _, residual, step = bundle277.load(Path(t), device, trained=not untrained)
    a, got = report["args"], {}
    for view, net in enumerate((model.encoder.net, model.encoder_v1.net)):
        for name, at in MAPS.items():
            net[at].register_forward_hook(lambda _m, _i, o, k=(name, view): got.setdefault(k, []).append(o.flatten(1).float().cpu().numpy()))
    test = warm.Bank(a["bank"], "test", a["t1key"], 1000, residual)
    with torch.no_grad():
        for i in range(0, len(test), 32):
            model._encode(test.images(np.arange(i, min(i + 32, len(test))), device), 2, None)
    arrays = {}
    for (name, view), x in got.items():
        x = np.concatenate(x)
        arrays[f"{name}{view + 1}"] = x[:, x.std(0) > 1e-6]
    np.savez(out, step=step, **arrays)
    print("MAPS", out, step, {k: v.shape for k, v in arrays.items()})


def wide(x, own):
    """Stage 96's readout (as stage 278's tally) with its bandwidths divided by the number of columns over 8, so that on an 8-number code it is that readout; and a linear ridge, its strength chosen per factor. R2 per own part."""
    import own_directions as O
    from nonlinear_complete import GRID
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, cross_val_predict

    x, own = O.standardized(x), O.standardized(own)
    grid = {**GRID, "gamma": [g * 8 / x.shape[1] for g in GRID["gamma"]]}
    curved = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), grid, cv=3), x, own, cv=O.FOLDS)
    k = x @ x.T / x.shape[1]
    flat = np.column_stack([cross_val_predict(GridSearchCV(KernelRidge(kernel="precomputed"), {"alpha": np.logspace(-4, 3, 15)}, cv=3), k, own[:, j], cv=O.FOLDS) for j in range(own.shape[1])])
    return [[float(v) for v in 1 - ((own - p) ** 2).mean(0) / own.var(0)] for p in (curved, flat)]


def wide_job(job):
    from threadpoolctl import threadpool_limits

    label, path, key, own = job
    with threadpool_limits(limits=1):
        return label, wide(np.load(path)[key].astype(np.float64), own)


def log_losses(name):
    text = (D / "logs" / f"{name}.log").read_text()
    rows = [(int(m[1]), float(m[2]), float(m[4]) if m[4] else None) for m in re.finditer(r"^step +(\d+) global (\S+) (place (\S+) )?[0-9.]+s/step$", text, re.M)]
    return rows, text.rstrip().endswith("DONE")


def read():
    sys.path[:0] = [str(D), str(S.parent / "stage96"), str(S.parent / "stage278"), str(S.parent / "stage302")]
    import audit302 as second
    import tally as T

    (S / "run").mkdir(exist_ok=True)
    code = {}
    for s in SEEDS:
        code["plain", s], code["patch", s] = OLD / f"{PLAIN.format(s)}.npz", S / "bundles" / f"{NEW.format(s)}.npz"
        code["untrained", s] = S / "bundles" / f"{NEW.format(s)}.floor.npz"
    first = np.load(code["plain", 6], allow_pickle=True)
    own, names = np.asarray(first["z_own"], np.float64), json.loads(str(first["meta"]))["content_factor_names"]
    spot, problems = names.index("spot"), []
    jobs, others = [], []
    for (arm, s), path in code.items():
        b = np.load(path, allow_pickle=True)
        if not np.array_equal(b["z_own"], first["z_own"]):
            problems.append(f"{path.name}: other test people")
        jobs.append((f"{arm}_s{s}", arm, str(path.relative_to(ROOT))))
        beside = S / "run" / f"brain_{arm}_s{s}.npz"  # the true brain value beside the code, as stage 302
        np.savez(beside, **{k: (np.hstack([b[k], b["z_content"][:, :1]]) if k.startswith("emb") else b[k]) for k in b.files})
        jobs.append((f"brain_{arm}_s{s}", "b", str(beside.relative_to(ROOT))))
        others += [((arm, s, v), np.asarray(b[f"emb_view{v}"], float), own[:, spot]) for v in (1, 2)]
        if arm == "untrained":  # the new runs start where the plain ones did
            old = np.load(OLD / f"{PLAIN.format(s)}.floor.npz", allow_pickle=True)
            if any(np.abs(old[k] - b[k]).max() > 1e-4 for k in ("emb_view1", "emb_view2")):
                problems.append(f"seed {s}: another untrained start")
    wides = [((arm, s, m, v), str(S / "maps" / f"{arm}_s{s}.npz"), f"{m}{v}", own) for arm, s in code for m in MAPS for v in (1, 2)]
    with ProcessPoolExecutor(6, initializer=second.free) as pool:
        rows = dict(pool.map(T.one, jobs))
        again = dict(pool.map(second._read, others))
        maps = dict(pool.map(wide_job, wides))
    low = lambda label: [min(rows[label][v]["r2"][i] for v in ("T1", "FLAIR")) for i in range(len(names))]
    lowmap = lambda arm, s, m, r: [min(maps[arm, s, m, v][r][i] for v in (1, 2)) for i in range(len(names))]
    stored = json.loads((S.parent / "stage302" / "run" / "scores.json").read_text())["rows"]
    gap = max(abs(a - b) for s in SEEDS for v in ("T1", "FLAIR") for a, b in zip(rows[f"plain_s{s}"][v]["r2"], stored[f"rn_s{s}"][v]["r2"]))
    if gap > 1e-6:
        problems.append(f"the plain codes read {gap:.4f} off stage 302's stored values")
    out, lines = {"names": names, "codes": {}, "maps": {}, "second": {}, "loss": {}}, []
    say = lines.append
    say(f"Stage 370. A read is the lower of T1 and FLAIR, 1,000 test people, own parts; kept = {HOLD} or more. Plain codes against stage 302's stored values: largest gap {gap:.1e}")
    say("the spot, seed by seed (6 7 8 9 10)")
    f = lambda v: " ".join(f"{x:5.2f}" for x in v)
    count = {}
    for arm in ("plain", "patch", "untrained"):
        r, t = [low(f"{arm}_s{s}") for s in SEEDS], [min(again[arm, s, v] for v in (1, 2)) for s in SEEDS]
        out["codes"][arm], out["second"][arm] = r, t
        out["codes"][arm + " with brain"] = [low(f"brain_{arm}_s{s}") for s in SEEDS]
        count[arm] = [sum(x[spot] >= HOLD for x in r), sum(x >= HOLD for x in t)]
        say(f"  {arm:9s} code        {f([x[spot] for x in r])}   kept {count[arm][0]} of 5 | second reader {f(t)}   {count[arm][1]} of 5 | with true brain {f([x[spot] for x in out['codes'][arm + ' with brain']])}")
        for m in MAPS:
            for i, kind in enumerate(("curved", "linear")):
                v = [lowmap(arm, s, m, i) for s in SEEDS]
                out["maps"][f"{arm} {m} {kind}"] = v
                say(f"  {arm:9s} {m:5s} map, {kind} {f([x[spot] for x in v])}   {sum(x[spot] >= HOLD for x in v)} of 5")
    say("median read of every own part: " + " ".join(names))
    for k, v in [*out["codes"].items(), *out["maps"].items()]:
        say(f"  {k:26s} {f(np.median(v, 0))}")
    for arm, stem in (("plain", PLAIN), ("patch", NEW)):
        for s in SEEDS:
            r, done = log_losses(stem.format(s))
            if not done or r[-1][0] != 20000 or len(r) != 400:
                problems.append(f"{stem.format(s)}: not finished")
            out["loss"][f"{arm}_s{s}"] = r
            pick = [x for x in r if x[0] in (50, 500, 1000, 2000, 5000, 10000, 15000, 20000)]
            say(f"  loss {arm} s{s}: whole region {f([x[1] for x in pick])}" + ("" if arm == "plain" else f" | patch {f([x[2] for x in pick])} (guessing {2 * np.log(32):.2f})"))
    n = count["patch"][0]
    if n != count["patch"][1]:
        say(f"NOTE: the second reader counts {count['patch'][1]}")
    out["problems"], out["kept"] = problems, count
    out["verdict"] = "not read: " + "; ".join(problems) if problems else ("go on" if n >= 3 else "stop")
    say(f"RULE: the spot is kept in {n} of 5 runs with patch matching (paired plain runs {count['plain'][0]} of 5): {out['verdict']}")
    (S / "run" / "scores.json").write_text(json.dumps(out, indent=1, default=float))
    (S / "run" / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    read() if sys.argv[1] == "read" else bundle(sys.argv[2], sys.argv[3], "--untrained" in sys.argv)
