"""Stage 265's copy check (rules in causal/stage265/NOTES.md), on the PC, CPU only, on stage 251's synthetic stand-in
bank (64^3; 64 training and 32 validation subjects; no ADNI data). The job's flags are read from job_train265.sh (only
--t1key changed to the stand-in's t1_04), at 512 units.
  1. Unchanged where unused: stage 228's copy (9a37181e57fe, the one E512 ran) and this copy run E512's flags and P512's
     (--recon-only) from the same seed and leave the same model, pool, decoders and report.
  2. The split network alone changes nothing: E512's flags with ae_arm swapped for ae_map_arm (no tails, no prediction;
     a wrapper) leave the same model and pool state, key for key and bit for bit, and the same report except the GAP
     top-1 diagnostic (the top-1 of the encoder output's GAP: E512's output is its 512-unit code, the split encoder's is
     E's map, so that readout changes by design and trains nothing). The pool registers no parameter of its own.
  3. Each arm (T, Tr, P, TP; 50 steps, evaluations at 25 and 50) logs its change, starts from E512's untrained code
     exactly, draws the same subjects as E512 (every Bank.images call of the training loop, a wrapper), moves its
     encoders (and the tail maps, which start at zero), keeps the linear maps in the encoders (the pool's parameters
     are the tail maps alone, none of them the model's), stores the feature scale recomputed here (each view's
     untrained map's mean |activation| over the first 32 training subjects; amendment of 18 Dec), and reloads through export265.load with finite 512-unit codes
     equal to an independent computation (the encoder's first eight layers, its net.9, tail map of the gauged TailCode
     features). The export's recomputed gauge equals the
     features' mean and variance over the clean training images. T and TP gauge with BatchNorm, Tr with the running
     gauge. The prediction target is the GAP of E's map (target_gap against the encoders' own map). P moves the
     network away from the split E (the term acts).
  4. Refusals: --ae-tails without --backbone ae or with --recon-only; --gauge running with --backbone ae and no
     --ae-tails; the prediction term with an MLP, another target or uniform batches; --ae-tails where E's map has no
     interior cell (the stand-in's 4^3 map at occupancy .9).
The stand-in's 4^3 map has no cell at the rule's occupancy .9 (its eight central cells sit at .84-.86), so the arm runs
here go through a wrapper that lowers ae_interior_cells' occupancy to .8 (8 cells); ADNI's 6^3 map has 23 cells at .9.

  ~/miniconda3/envs/monai_env/bin/python causal/stage265/check_copy265.py BANK WORKDIR

Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102/causal/stage265:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
STAGE228 = HERE.parent / "stage228"
WARM228, EXPORT228 = "9a37181e57fe", "e39d2e2c8bc3"
UNITS, EDGE, STEPS, LONG = 512, 64, 6, 50
ARMS = ("T", "Tr", "P", "TP")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def job_flags():
    """job_train265.sh's COMMON flags and each arm's EXTRA, as the job passes them."""
    job = (HERE / "job_train265.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    extra = {arm: flags.split() for arm, flags in re.findall(r"^\s+(E|T|Tr|P|TP)\) EXTRA=\((.*?)\);", job, flags=re.M)}
    i = common.index("--t1key")
    common[i + 1] = "t1_04"
    return common, extra


def run(script, bank, out, steps, flags, env_extra=None, expect_fail=False):
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(steps), str(max(steps // 2, 1)), *flags,
           "--seed", "42", "--device", "cpu"]
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONWARNINGS="ignore", **(env_extra or {}))
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    text = log.read_text()
    if expect_fail:
        return done.returncode != 0 and "DONE" not in text, text
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{script} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return text


def tensors(path, parts):
    state = torch.load(path / "model.pt", map_location="cpu")
    out = {}
    for p in parts:
        for k, v in state.get(p, {}).items() if p in state and isinstance(state[p], dict) else []:
            if torch.is_tensor(v):
                out[f"{p}.{k}"] = v
    if "predict" in parts and "predict" in state:
        out.update({f"predict.{k}": v for k, v in state["predict"]["decoders"].items()})
    if "recon" in parts and "recon" in state:
        out.update({f"recon.{k}": v for k, v in state["recon"]["decoders"].items()})
    return out


def largest_gap(x, y):
    """The largest difference over two dicts of tensors (inf if their keys or shapes differ)."""
    if set(x) != set(y):
        return float("inf")
    worst = 0.0
    for k in x:
        if x[k].shape != y[k].shape:
            return float("inf")
        if not torch.equal(x[k], y[k]):
            worst = max(worst, float((x[k].double() - y[k].double()).abs().max()))
    return worst


def e_map(encoder, x):
    """E's map from an encoder's state: FlatEncoder's first eight layers (four convolutions, each with its GELU)."""
    for layer in list(encoder.net)[:8]:
        x = layer(x)
    return x


def without_gap_top1(history):
    """A report's history without the GAP top-1 diagnostic (each evaluation row's heldout.gap_top1; check 2)."""
    out = []
    for row in history:
        row = json.loads(json.dumps(row))
        row.get("heldout", {}).pop("gap_top1", None)
        out.append(row)
    return out


def tail_features(pool, part, view):
    """TailCode's ungauged features of a (B, 64, c, c, c) map, computed here from the definition (NOTES.md, Terms):
    per channel the GAP over all cells, then the log-compressed mean over interior cells of ReLU(z - t) and ReLU(-z - t)
    at t = 2, 3, 4, z standardized by that cell's and view's running statistics."""
    rows = part.flatten(2)[:, :, pool.keep]
    z = (rows - pool.mean[view]) / (pool.var[view].sqrt() + 1e-6)
    parts = [part.mean((2, 3, 4))]
    for t in (2.0, 3.0, 4.0):
        parts += [torch.log1p(100 * F.relu(z - t).mean(2)), torch.log1p(100 * F.relu(-z - t).mean(2))]
    return torch.cat(parts, 1)


def gauge_apply(gauge, x):
    if isinstance(gauge, nn.BatchNorm1d):
        return (x - gauge.running_mean) / (gauge.running_var + gauge.eps).sqrt()
    return (x - gauge.mean) / (gauge.var + 1e-5).sqrt()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    copy = HERE / "warm.py"
    old = STAGE228 / "warm.py"
    if sha(old) != WARM228 or sha(STAGE228 / "export228.py") != EXPORT228:
        raise SystemExit("stage 228's warm.py or export228.py is not the expected one")
    if a.work.exists():
        shutil.rmtree(a.work)
    a.work.mkdir(parents=True)
    common, extra = job_flags()
    print(f"copy {sha(copy)} stage228 {sha(old)} export265 {sha(HERE / 'export265.py')} job_train265.sh "
          f"{sha(HERE / 'job_train265.sh')}", flush=True)
    print("job flags:", " ".join(common), "|", " | ".join(f"{k} {' '.join(v)}" for k, v in extra.items()), flush=True)
    ok = "--content-units" in common and common[common.index("--content-units") + 1] == str(UNITS)
    ok &= "--predict-weight" not in common and "--backbone" in common and "--residual" in common
    ok &= extra == {"E": ["--predict-weight", "0"], "T": ["--predict-weight", "0", "--ae-tails"],
                    "Tr": ["--predict-weight", "0", "--ae-tails", "--gauge", "running"],
                    "P": ["--predict-weight", "1"], "TP": ["--predict-weight", "1", "--ae-tails"]}
    print("flags as the rules name them", ok, flush=True)

    def history(name):
        return json.loads((a.work / name / "report.json").read_text())["history"]

    def same_history(x, y, drop_gap=False):
        hx, hy = (without_gap_top1(history(x)), without_gap_top1(history(y))) if drop_gap else (history(x), history(y))
        return json.dumps(hx, sort_keys=True) == json.dumps(hy, sort_keys=True)

    # 1. unchanged where unused
    parts = ("model", "pool", "predict", "recon")
    for name, flags in (("E512", common + extra["E"]), ("P512", common + extra["E"] + ["--recon-only"])):
        run(old, a.bank, a.work / f"{name}_228", STEPS, flags)
        run(copy, a.bank, a.work / f"{name}_265", STEPS, flags)
        gap = largest_gap(tensors(a.work / f"{name}_228", parts), tensors(a.work / f"{name}_265", parts))
        same = same_history(f"{name}_228", f"{name}_265")
        ok &= gap == 0.0 and same
        print(f"1. {name}'s flags: largest difference from stage 228's copy {gap:.3g}; reports "
              f"{'equal' if same else 'DIFFER'}", flush=True)

    # wrappers: the split network alone (2.), and the arms' runs with the stand-in's occupancy and Bank.images recorded
    split = a.work / "split_only.py"
    split.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "import warm\n"
        f"assert warm.__file__ == {str(copy)!r}, warm.__file__\n"
        "warm.ae_arm = lambda model, seed, channels, edge, units: warm.ae_map_arm(model, seed, channels, edge, units)\n"
        "sys.argv = [warm.__file__] + sys.argv[1:]\n"
        "warm.main()\n"
    )
    standin = a.work / "standin.py"
    standin.write_text(
        "import json, os, sys\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "import numpy as np\n"
        "import warm\n"
        f"assert warm.__file__ == {str(copy)!r}, warm.__file__\n"
        "warm.ae_interior_cells.__defaults__ = (0.8,)\n"
        "calls, original = [], warm.Bank.images\n"
        "def images(self, indices, device):\n"
        "    if sys._getframe(1).f_code.co_name == 'main':  # the training loop's draws (and the whitening's sample)\n"
        "        calls.append([os.path.basename(str(self.t1.filename)), [int(i) for i in np.asarray(indices)]])\n"
        "    return original(self, indices, device)\n"
        "warm.Bank.images = images\n"
        "sys.argv = [warm.__file__] + sys.argv[1:]\n"
        "try:\n"
        "    warm.main()\n"
        "finally:\n"
        "    json.dump(calls, open(os.environ['STANDIN_CALLS'], 'w'))\n"
    )

    # 2. the split network alone trains exactly as E512
    run(split, a.bank, a.work / "split_265", STEPS, common + extra["E"])
    s_split = tensors(a.work / "split_265", ("model", "pool"))
    s_e = tensors(a.work / "E512_265", ("model", "pool"))
    gap = largest_gap(s_split, s_e)
    same = same_history("split_265", "E512_265", drop_gap=True)
    gap_diag = [(r["heldout"]["gap_top1"], q["heldout"]["gap_top1"])
                for r, q in zip(history("E512_265"), history("split_265"))]
    ok &= gap == 0.0 and same
    print(f"2. split network, no branch: largest difference from E512 {gap:.3g} (keys matched: "
          f"{set(s_split) == set(s_e)}); reports {'equal' if same else 'DIFFER'} apart from the GAP top-1 diagnostic "
          f"(E512 | split: {', '.join(f'{x:.3f} | {y:.3f}' for x, y in gap_diag)})", flush=True)

    # 3. the arms
    sys.path.insert(0, str(HERE))
    import code_audit
    import export265  # imports warm: the copy, first on the path, as in the export job

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    assert code_audit.warm is export265.warm
    warm = export265.warm
    warm.ae_interior_cells.__defaults__ = (0.8,)  # the stand-in's occupancy, as in the wrapper
    names = {"E": "E512_long", **{arm: f"{arm}_long" for arm in ARMS}}
    calls = {}
    for arm, name in names.items():
        env = {"STANDIN_CALLS": str(a.work / f"{name}_calls.json")}
        run(standin, a.bank, a.work / name, LONG, common + extra[arm], env)
        calls[arm] = json.loads((a.work / f"{name}_calls.json").read_text())
    bank_val = warm.Bank(str(a.bank), "val", "t1_04", 8, True, real=True)
    bank_train = warm.Bank(str(a.bank), "train", "t1_04", None, True, real=True)
    x = bank_val.images(np.arange(4), "cpu")
    _, e_model0, e_pool0, _, _ = export265.load(a.work / names["E"], "cpu", trained=False)
    with torch.no_grad():
        e_code0 = e_pool0(e_model0._encode(x, 2, None))
    split_long = None
    for arm in ARMS:
        name = names[arm]
        log = (a.work / name).with_suffix(".log").read_text()
        tails, predict = "--ae-tails" in extra[arm], extra[arm][1] == "1"
        gauge = "running" if "running" in extra[arm] else "batch"
        logs = "stage 265: E's network split at its map" in log
        if tails:
            logs &= f"stage 265: TailCode branch beside the linear map: interior cells 8 " in log and f"gauge {gauge}" in log
            logs &= "stage 265: TailCode features scaled to E's untrained map, mean |activation| over the first 32" in log
        logs &= ("cross-view prediction weight 1.0 maps linear target gap momentum 0.996 whitening ridge 0.1" in log) == predict
        lines = [ln for ln in log.splitlines() if re.match(r"^step +50 .*s/step$", ln)]  # the training terms
        logs &= len(lines) == 1 and ((" predict " in lines[0]) == predict) and " global " in lines[0]
        # the start: E512's untrained code exactly, and the same subjects drawn
        _, m0, p0, _, _ = export265.load(a.work / name, "cpu", trained=False)
        with torch.no_grad():
            code0 = p0(m0._encode(x, 2, None))
        start = bool(torch.equal(code0, e_code0))
        mine = calls[arm]
        # before the training draws: the feature scale's read of the first 32 training subjects (tails), then the
        # whitening's sample, the first 256 training subjects (here 64) in batches of 32 (prediction)
        sample = [["train_t1_04.npy", list(range(32))]] if tails else []
        if predict:
            sample += [["train_t1_04.npy", list(range(s, min(s + 32, 64)))] for s in range(0, 64, 32)]
        drawn = mine[: len(sample)] == sample and mine[len(sample) :] == calls["E"]
        # the feature scale: the mean |activation| of each view's untrained map over the first 32 training subjects
        if tails:
            with torch.no_grad():
                xs = bank_train.images(np.arange(32), "cpu")
                want = torch.stack([e_map(m0.encoder, xs[:32]).abs().mean(), e_map(m0.encoder_v1, xs[32:]).abs().mean()])
            stored = torch.load(a.work / name / "model.pt", map_location="cpu")["pool"]["feature_scale"]
            scale_ok = bool(torch.allclose(stored, want, rtol=1e-5, atol=0)) and bool(torch.equal(p0.feature_scale,
                                                                                                torch.ones(2)))
            scale_text = f"{float(stored[0]):.4g} / {float(stored[1]):.4g} (recomputed {float(want[0]):.4g} / {float(want[1]):.4g})"
        else:
            scale_ok, scale_text = True, "-"
        # it trained
        state = torch.load(a.work / name / "model.pt", map_location="cpu")
        s0 = m0.state_dict()
        moved = max(float((state["model"][k].double() - s0[k].double()).abs().max()) for k in state["model"]
                    if k.startswith(("encoder.net.", "encoder_v1.net.")))
        trains = moved > 0
        if tails:
            tail_norm = max(float(state["pool"][f"tail_maps.{v}.weight"].abs().max()) for v in (0, 1))
            trains &= tail_norm > 0 and float(p0.tail_maps[0].weight.abs().max()) == 0.0
        else:
            tail_norm = None
        trains &= ("predict" in state) == predict
        # the linear maps stay in the encoders: the pool's parameters are the tail maps alone, none of them the model's
        _, mt, pt, _, _ = export265.load(a.work / name, "cpu", trained=False)
        own = {id(q) for q in pt.parameters()}
        apart = not own & {id(q) for q in mt.parameters()}
        apart &= sorted(k for k, _ in pt.named_parameters()) == (
            ["tail_maps.0.weight", "tail_maps.1.weight"] if tails else [])
        apart &= not any(k.startswith(("encoders", "linears")) for k in state["pool"])
        apart &= pt.encoders[0] is mt.encoder and pt.encoders[1] is mt.encoder_v1
        trains &= apart
        # export: reload, recompute the gauge as adni_width does, and compare with an independent computation
        report, model, pool, residual, step = export265.load(a.work / name, "cpu")
        kind = type(pool.gauges[0]).__name__
        gauge_ok = kind == ("RunningGauge" if gauge == "running" else "BatchNorm1d") if tails else kind == "IdentityGauge"
        fresh = warm.recalibrated_pool(model, pool, bank_train, "cpu")
        codes = warm.features(model, bank_val, "cpu", pool=fresh)["code"]
        loads = step == LONG and all(np.isfinite(c).all() and c.shape == (8, UNITS) for c in codes)
        with torch.no_grad():
            xv = bank_val.images(np.arange(8), "cpu")
            maps = [e_map(model.encoder, xv[:8]), e_map(model.encoder_v1, xv[8:])]
            direct = []
            recal = True
            for v, part in enumerate(maps):
                linear = (model.encoder if v == 0 else model.encoder_v1).net[9]
                code = part.flatten(1) @ linear.weight.T + linear.bias
                if tails:
                    feats = tail_features(fresh, part, v)
                    code = code + fresh.feature_scale[v] * gauge_apply(fresh.gauges[v], feats) @ fresh.tail_maps[v].weight.T
                    xt = bank_train.images(np.arange(len(bank_train)), "cpu")
                    train_map = e_map(model.encoder if v == 0 else model.encoder_v1,
                                      xt[: len(bank_train)] if v == 0 else xt[len(bank_train) :])
                    ft = tail_features(fresh, train_map, v).double()
                    mean, var = ft.mean(0), ft.var(0, unbiased=False)
                    g = fresh.gauges[v]
                    kept = (g.running_mean, g.running_var) if isinstance(g, nn.BatchNorm1d) else (g.mean, g.var)
                    recal &= bool(torch.allclose(kept[0].double(), mean, atol=1e-5, rtol=1e-4))
                    recal &= bool(torch.allclose(kept[1].double(), var, atol=1e-5, rtol=1e-4))
                direct.append(code.numpy())
            equal = all(np.allclose(c, d, atol=1e-5, rtol=1e-4) for c, d in zip(codes, direct))
            target = warm.target_gap(model, xv)
            gap_ok = bool(torch.allclose(target, torch.stack([m.mean((2, 3, 4)) for m in maps]), atol=1e-6))
        arm_ok = logs and start and drawn and scale_ok and trains and gauge_ok and loads and equal and recal and gap_ok
        if arm == "P":
            split_long = name
        ok &= arm_ok
        print(f"3. arm {arm}: logs its change {logs}; starts from E512's untrained code {start}; draws E512's subjects "
              f"{drawn} ({len(calls[arm])} calls); feature scale {scale_text} {scale_ok}; encoders move ({moved:.3g}); tail maps "
              f"{'-' if tail_norm is None else f'{tail_norm:.3g} (from 0)'}; linear maps in the encoders {apart}; "
              f"trains {trains}; gauge {kind} {gauge_ok}; "
              f"reloads with finite {UNITS}-unit codes {loads}; codes equal the direct computation {equal}; gauge "
              f"recomputed over the training images {recal}; target = GAP of E's map {gap_ok}; checks {arm_ok}",
              flush=True)

    # P moves the network away from the split E without the term (same start, same subjects)
    run(split, a.bank, a.work / "split_long", LONG, common + extra["E"])
    acts = largest_gap(tensors(a.work / "split_long", ("model",)), tensors(a.work / split_long, ("model",)))
    ok &= 0 < acts < float("inf")
    print(f"3. the prediction term acts: P's network differs from the split E's after {LONG} steps by {acts:.3g}",
          flush=True)

    # 4. refusals
    no_ae = [f for f in common if f not in ("--backbone", "ae")]
    refusals = {
        "--ae-tails without --backbone ae": (copy, no_ae + ["--predict-weight", "0", "--ae-tails"], "--ae-tails needs"),
        "--ae-tails with --recon-only": (copy, common + ["--predict-weight", "0", "--ae-tails", "--recon-only"],
                                         "--ae-tails needs"),
        "--gauge running without --ae-tails": (copy, common + ["--predict-weight", "0", "--gauge", "running"],
                                               "--backbone ae needs"),
        "prediction with an MLP": (copy, common + ["--predict-weight", "1", "--predict-hidden", "8"], "takes the recipe's"),
        "prediction with the grid target": (copy, common + ["--predict-weight", "1", "--predict-target", "grid"],
                                            "takes the recipe's"),
        "prediction with uniform batches": (copy, common + ["--predict-weight", "1", "--predict-batches", "uniform"],
                                            "takes the recipe's"),
        "--ae-tails with no interior cell (occupancy .9)": (copy, common + ["--predict-weight", "0", "--ae-tails"],
                                                            "no cell of E's map is interior"),
    }
    for i, (label, (script, flags, words)) in enumerate(refusals.items()):
        failed, text = run(script, a.bank, a.work / f"refuse_{i}", 2, flags, expect_fail=True)
        refused = failed and words in text
        ok &= refused
        print(f"4. refuses {label}: {refused}", flush=True)
    print("CHECK COPY 265", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
