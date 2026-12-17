"""Stage 248's stand-in test (rules in causal/stage248/NOTES.md), on the PC, CPU only, synthetic data only. It shows:
  1. the one-pass computation equals features() with the stored pool and with recalibrated_pool (largest difference
     <= 1e-5), and its recomputed gauge equals recalibrated_pool's;
  2. on a tiny --real run (stage 220's trainer copy, a rebuild every 2 steps, a checkpoint every 4, --keep-checkpoints),
     the stored-gauge neighbours computed from the checkpoint at step t equal exactly the neighbours training built at
     step t + 1 (recorded by record_rebuilds.py's wrapper);
  3. G1 and G2 pass on that run's own log and CPU export, and G1 fails on a log value off by .02; the run's GPU export
     (cuDNN TF32 on) fails the strict G2 and passes its TF32 form (amendment A1); a recomputed variance off by 1% fails
     the strict form, stored statistics off by 1% and training codes of other subjects (rows shuffled) fail both; a
     gate failure in a described group withholds only that group, one in group cv stops the reading;
  4. a code against itself reads O = 1 and K = 16; a planted gauge change lowers O;
  5. the rules read made-up overlaps as written;
  6. no planted subject ID (ADNI's format) reaches score.json or rules.txt.

  python causal/stage248/test_overlap248.py WORKDIR [--keep]

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102/causal/stage248:
out/burden_feasibility_20261102/causal/stage220:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # out/burden_feasibility_20261102
SOURCE = ROOT / "bank_causal_nofield_fixedpos"
SIZES = {"train": 64, "val": 32, "test": 16}  # stage 205's train and val sizes
THREADS = 6  # training and this test use the same thread count
STEPS, EVERY, REBUILD = 12, 4, 2
CHECKPOINTS = (4, 8, 12)
RUN_NAME = "standin_codebatch_c20_s42"
FLAGS = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3",
         "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units", "20",
         "--code-batches", str(REBUILD), "--code-neighbours", "31", "--keep-checkpoints", "--seed", "42",
         "--device", "cpu"]

import overlap248 as O  # noqa: E402
import warm  # noqa: E402

import data.cluster_batches as cb  # noqa: E402


def planted_id(split, i):
    return f"{900 + {'train': 0, 'val': 1, 'test': 2}[split] * 30 + i // 100:03d}_S_{4000 + i:04d}"


def stand_in(out):
    """The first subjects of the synthetic main bank in --real layout, with stand-in IDs in ADNI's format."""
    out.mkdir(parents=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(SOURCE / f"{split}_{key}.npy", mmap_mode="r")[:n]))
        np.save(out / f"{split}_ids.npy", np.array([planted_id(split, i) for i in range(n)]))
    return out


def check(ok, text, results):
    results.append((bool(ok), text))
    print(("PASS " if ok else "FAIL ") + text, flush=True)


def measure(work, bank, logs, exports, out, tf32=False):
    cmd = [sys.executable, str(HERE / "overlap248.py"), "measure", str(out), "--bank", str(bank), "--logs", str(logs),
           "--threads", str(THREADS), "--group", "standin", str(exports), ",".join(map(str, CHECKPOINTS)),
           str(work / "runs" / RUN_NAME)] + (["--tf32-groups", "standin"] if tf32 else [])
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"measure failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return json.loads(Path(out).read_text())


def rules_of(score_path, summary):
    done = subprocess.run([sys.executable, str(HERE / "overlap248.py"), "rules", str(score_path), "--summary",
                           str(summary)], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"rules failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return json.loads(Path(score_path).read_text())["rules"], Path(summary).read_text()


def fake_score(o, n_b, k, k_b, steps=O.RULE_STEPS):
    """A made-up score with group cv: three seeds, each step's O, N_b, K and K_b from the given (seed, step) arrays."""
    runs = {}
    for s in range(3):
        rows = {}
        for j, step in enumerate(steps):
            rows[str(step)] = {
                "overlap": {"median": float(o[s][j])},
                "gauge_noise": {"overlap_lowest": float(n_b[s][j]), "rank_highest": float(k_b[s][j])},
                "rank": {"median": float(k[s][j])},
            }
        runs[f"seed{s}"] = {"checkpoints": rows}
    return {"groups": {"cv": {"runs": runs}}}


def test_rules(results):
    ones = np.ones((3, 9))
    r = O.read_rules(fake_score(0.9 * ones, 0.9 * ones, 16 * ones, 18 * ones))
    check(r["R248a"] == "same" and r["R248b"] == "near", f"rules: O = N_b, K 16 -> {r['R248a']}, {r['R248b']}", results)
    o = 0.9 * ones
    o[0, :5] = o[1, :5] = 0.4
    k = 16 * ones
    k[0, :5] = k[1, :5] = 120
    r = O.read_rules(fake_score(o, 0.9 * ones, k, 18 * ones))
    check(r["R248a"] == "mostly different" and r["R248b"] == "far",
          f"rules: O .4 and K 120 at 5 of 9 in 2 seeds -> {r['R248a']}, {r['R248b']}", results)
    o2, k2 = o.copy(), k.copy()
    o2[1, 4], k2[1, 4] = 0.51, 111
    r = O.read_rules(fake_score(o2, 0.9 * ones, k2, 18 * ones))
    check(r["R248a"] == "partly different" and r["R248b"] == "in between",
          f"rules: one seed short of the majority (O .51, K 111) -> {r['R248a']}, {r['R248b']}", results)
    o3 = 0.9 * ones
    o3[2, 8] = 0.84
    r = O.read_rules(fake_score(o3, 0.9 * ones, 16 * ones, 18 * ones))
    check(r["R248a"] == "partly different", f"rules: one O .06 below N_b -> {r['R248a']}", results)
    o4 = 0.9 * ones
    o4[2, 8] = 0.8505  # just above N_b - .05 (.85 itself is not exact in floating point)
    k4 = 16 * ones
    k4[2, 8] = 32
    r = O.read_rules(fake_score(o4, 0.9 * ones, k4, 18 * ones))
    check(r["R248a"] == "same" and r["R248b"] == "in between",
          f"rules: O just above N_b - .05 and one K 32 -> {r['R248a']}, {r['R248b']}", results)
    short = fake_score(0.9 * ones[:, :8], 0.9 * ones[:, :8], 16 * ones[:, :8], 18 * ones[:, :8], O.RULE_STEPS[:8])
    r = O.read_rules(short)
    check("incomplete" in r, "rules: a seed without step 18,000 -> incomplete", results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--keep", action="store_true", help="reuse an existing trained stand-in run")
    a = p.parse_args()
    torch.set_num_threads(THREADS)
    results = []
    work = a.work
    run = work / "runs" / RUN_NAME
    bank = work / "bank"
    logs = work / "logs"
    recorded = work / "rebuilds.npz"
    if not (a.keep and (run / f"model_{STEPS:05d}.pt").exists()):
        if work.exists():
            shutil.rmtree(work)
        stand_in(bank)
        logs.mkdir(parents=True)
        (work / "runs").mkdir()
        env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS), PYTHONWARNINGS="ignore")
        cmd = [sys.executable, str(HERE / "record_rebuilds.py"), str(recorded), str(bank), str(run), "cold",
               str(STEPS), str(EVERY), *FLAGS]
        with open(logs / f"{RUN_NAME}.log", "w") as f:
            done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        text = (logs / f"{RUN_NAME}.log").read_text()
        if done.returncode != 0 or "DONE" not in text:
            raise SystemExit("stand-in training failed:\n" + text[-3000:])
    import adni_width  # the export, with this stage's warm (stage 220's copy) imported

    if not (work / "exports_cpu" / f"{RUN_NAME}.npz").exists():
        pick = warm.pick_device
        warm.pick_device = lambda: "cpu"  # as stage 220's V100 exports: no TF32
        try:
            adni_width.export(work / "exports_cpu", [run])
        finally:
            warm.pick_device = pick
    if torch.cuda.is_available() and not (work / "exports_gpu" / f"{RUN_NAME}.npz").exists():
        assert torch.backends.cudnn.allow_tf32, "PyTorch's default: TF32 convolutions on Ampere GPUs"
        adni_width.export(work / "exports_gpu", [run])  # as stage 131's A100 exports: TF32 on
    print("warm", warm.__file__, flush=True)
    check(Path(warm.__file__).parent.name == "stage220", "warm is stage 220's trainer copy", results)

    # 1. one pass against features() and recalibrated_pool
    report, residual, checkpoints = O.load_checkpoints(run, list(CHECKPOINTS), "cpu")
    train = warm.Bank(str(bank), "train", "t1_04", None, residual, real=True)
    coded = O.one_pass(train, checkpoints, "cpu")
    rec = np.load(recorded)
    calls = [rec[f"call{i}"] for i in range(len(rec.files) - 1)]
    check(len(calls) == STEPS // REBUILD and all(tuple(s) == (SIZES["train"], 40) for s in rec["shapes"]),
          f"training rebuilt {len(calls)} times (steps 1, 3, ..., {STEPS - 1}) on 64 x 40 codes", results)
    for (step, model, pool), c in zip(checkpoints, coded):
        stored = [np.concatenate(c.stored[v]) for v in range(2)]
        fresh = O.recomputed_pool(pool, c)
        recomputed = O.gauged_codes(fresh, c.ungauged)
        original_stored = warm.features(model, train, "cpu", pool=pool)["code"]
        original_pool = warm.recalibrated_pool(model, pool, train, "cpu")
        original_recomputed = warm.features(model, train, "cpu", pool=original_pool)["code"]
        d_stored = max(float(np.abs(x - y).max()) for x, y in zip(stored, original_stored))
        d_rec = max(float(np.abs(x - y).max()) for x, y in zip(recomputed, original_recomputed))
        d_gauge = max(float(np.abs(x - y).max()) for x, y in zip(O.gauge_statistics(fresh),
                                                                 O.gauge_statistics(original_pool)))
        check(d_stored <= 1e-5 and d_rec <= 1e-5 and d_gauge <= 1e-6,
              f"step {step}: one pass = features() (stored {d_stored:.2g}, recomputed {d_rec:.2g}; gauge {d_gauge:.2g})",
              results)
        d_off = max(float(np.abs(x - y).max()) for x, y in zip(stored, recomputed))
        check(d_off > 1e-3, f"step {step}: the two gauges give different codes (largest difference {d_off:.3g})",
              results)
        # 2. the checkpoint at step t is the state of the rebuild at step t + 1
        if step < STEPS:
            mine = cb.nearest_neighbours(np.concatenate(stored, 1), O.NEIGHBOURS)
            theirs = calls[step // REBUILD]  # call c ran at step 1 + REBUILD * c
            check(np.array_equal(mine, theirs),
                  f"step {step}: stored-gauge neighbours = those training built at step {step + 1} "
                  f"(rows equal {int((mine == theirs).all(1).sum())} of {len(mine)})", results)
        # 4. identity and a planted gauge change
        nn_r = cb.nearest_neighbours(np.concatenate(recomputed, 1), O.NEIGHBOURS)
        ranks = O.rank_matrix(np.concatenate(recomputed, 1))
        same_o = O.overlap_per_subject(nn_r, nn_r)
        same_k = np.median(O.median_rank_per_subject(ranks, nn_r))
        check(np.all(same_o == 1) and same_k == 16, f"step {step}: a code against itself reads O = 1, K = {same_k}",
              results)
        bent = copy.deepcopy(fresh)
        rng = np.random.default_rng(step)
        for g in bent.gauges:
            sd = (g.running_var + g.eps).sqrt()
            scale = torch.as_tensor(rng.uniform(0.3, 3.0, sd.shape), dtype=sd.dtype)
            g.running_mean += sd * torch.as_tensor(rng.normal(0, 1, sd.shape), dtype=sd.dtype)
            g.running_var.copy_(((scale * sd).square() - g.eps).clamp_min(0))
        planted = O.gauged_codes(bent, c.ungauged)
        nn_p = cb.nearest_neighbours(np.concatenate(planted, 1), O.NEIGHBOURS)
        o_p = float(np.median(O.overlap_per_subject(nn_p, nn_r)))
        check(o_p < 0.9, f"step {step}: a planted gauge change lowers O to {o_p:.3f}", results)

    # 3. gates G1 and G2 on the run's own log and exports, then on a bad log and bad exports
    score = measure(work, bank, logs, work / "exports_cpu", work / "score.json")
    rows = score["groups"]["standin"]["runs"][RUN_NAME]["checkpoints"]
    check(all(rows[str(s)]["G1"]["passes"] for s in CHECKPOINTS),
          "G1 passes on the run's own log: " + ", ".join(f"{s}: {rows[str(s)]['G1']['largest_difference']:.4f}"
                                                         for s in CHECKPOINTS), results)
    check(rows[str(STEPS)]["G2"]["passes"] and all("G2" not in rows[str(s)] for s in CHECKPOINTS[:-1]),
          f"strict G2 passes on the CPU export, at the exported step only: {rows[str(STEPS)]['G2']}", results)
    reading, summary = rules_of(work / "score.json", work / "rules.txt")
    check(reading["gates"] == "pass" and reading["reading"] is None and "described only" in summary,
          "rules: gates pass, no cv group -> described only", results)
    for f in (work / "score.json", work / "rules.txt"):
        text = f.read_text()
        leaks = [i for split, n in SIZES.items() for i in (planted_id(split, j) for j in range(n)) if i in text]
        check(not leaks and not O.ID_PATTERN.search(text), f"no planted subject ID in {f.name}", results)

    if (work / "exports_gpu" / f"{RUN_NAME}.npz").exists():
        strict = measure(work, bank, logs, work / "exports_gpu", work / "score_gpu.json")
        g_strict = strict["groups"]["standin"]["runs"][RUN_NAME]["checkpoints"][str(STEPS)]["G2"]
        loose = measure(work, bank, logs, work / "exports_gpu", work / "score_gpu_tf32.json", tf32=True)
        g_loose = loose["groups"]["standin"]["runs"][RUN_NAME]["checkpoints"][str(STEPS)]["G2"]
        check(not g_strict["passes"] and g_loose["passes"] and g_strict["recomputed_var"] > O.G2_VAR,
              f"the GPU export (TF32 on) fails the strict G2 and passes its TF32 form: {g_strict}", results)
    else:
        check(False, "no GPU export: the TF32 check needs a CUDA GPU", results)

    bad_logs = work / "logs_bad"
    bad_logs.mkdir(exist_ok=True)
    lines = (logs / f"{RUN_NAME}.log").read_text().splitlines()
    for i, line in enumerate(lines):
        m = O.VAL_LINE.match(line)
        if m and int(m.group(1)) == 8:
            lines[i] = line.replace(f"val top-1 {m.group(2)}", f"val top-1 {float(m.group(2)) + 0.02:.3f}", 1)
    (bad_logs / f"{RUN_NAME}.log").write_text("\n".join(lines) + "\n")
    score = measure(work, bank, bad_logs, work / "exports_cpu", work / "score_badlog.json")
    rows = score["groups"]["standin"]["runs"][RUN_NAME]["checkpoints"]
    check(not rows["8"]["G1"]["passes"] and rows["4"]["G1"]["passes"],
          "G1 fails on a log value off by .02 (step 8 only)", results)

    with np.load(work / "exports_cpu" / f"{RUN_NAME}.npz") as d:
        clean = {k: d[k] for k in d.files}
    rng = np.random.default_rng(0)
    bad = {
        "recomputed_var": (dict(clean, gauge_recomputed_var=clean["gauge_recomputed_var"] * 1.01), (False,)),
        "stored_var": (dict(clean, gauge_stored_var=clean["gauge_stored_var"] * 1.01), (False, True)),
        "shuffled": (dict(clean, code_train=clean["code_train"][:, rng.permutation(SIZES["train"])]), (False, True)),
    }
    for name, (arrays, forms) in bad.items():
        folder = work / f"exports_bad_{name}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{RUN_NAME}.npz", **arrays)
        for tf32 in forms:
            score = measure(work, bank, logs, folder, work / f"score_bad_{name}_{int(tf32)}.json", tf32=tf32)
            g2 = score["groups"]["standin"]["runs"][RUN_NAME]["checkpoints"][str(STEPS)]["G2"]
            check(not g2["passes"], f"G2 ({'TF32' if tf32 else 'strict'} form) fails on a bad export ({name}): {g2}",
                  results)

    # gate scope (A1): a failure in a described group withholds it; a failure in cv stops the reading
    base = json.loads((work / "score.json").read_text())
    row = base["groups"]["standin"]["runs"][RUN_NAME]["checkpoints"][str(STEPS)]
    cv = {f"seed{s}": {"checkpoints": {str(t): copy.deepcopy(row) for t in O.RULE_STEPS}} for s in range(3)}
    for label, broken in (("described", "c131"), ("cv", "cv")):
        fake = dict(base, groups={"cv": {"runs": copy.deepcopy(cv)},
                                  "c131": {"runs": {"final": {"checkpoints": {"20000": copy.deepcopy(row)}}}}})
        target = fake["groups"][broken]["runs"]
        first = next(iter(target.values()))["checkpoints"]
        first[next(iter(first))]["G1"]["passes"] = False
        path = work / f"score_scope_{label}.json"
        path.write_text(json.dumps(fake))
        r, text = rules_of(path, work / f"rules_scope_{label}.txt")
        if broken == "c131":
            check(r["gates"] == "pass" and r["withheld"] == ["c131"] and "R248a" in (r["reading"] or {})
                  and "[c131] withheld" in text, "a G1 failure in a described group withholds only that group",
                  results)
        else:
            check(r["gates"] == "fail" and r["reading"] is None and "STOPPED" in text,
                  "a G1 failure in group cv stops the reading", results)

    # 5. the rules on made-up overlaps
    test_rules(results)

    failed = [t for ok, t in results if not ok]
    print(f"{len(results) - len(failed)} of {len(results)} checks pass", flush=True)
    print("TEST OVERLAP248", "PASSES" if not failed else "FAILS", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
