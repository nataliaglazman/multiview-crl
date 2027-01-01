"""Stage 321, longer runs (rules: NOTES.md, "Longer runs"): the five far-visit runs of 40,000 steps, read at the half and at
the end with the paper's reader. On the PC.

  python long321.py read [--runs DIR --logs DIR --out DIR --steps 40000]   -> OUT/long/ (codes), OUT/long.json, OUT/long.txt
  python long321.py test                                                   the rule on planted reads

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

import score321 as R
from why321 import burden_trace, learnt_at

S, D, ROOT = R.S, R.D, R.ROOT
NAME = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_visits_F_r00_codebatch_predict1_c10_40k_3090_s{}"
MAY_DIFFER = {"out", "steps", "keep_checkpoints"}
BURDEN = R.NAMES.index("burden")
STEADY = [f for f in R.LASTING if f != "burden"]


# --- the rule --------------------------------------------------------------------------------------------------------


def held(r2, factor):
    return r2[:, R.NAMES.index(factor)] >= R.HOLD


def verdict(half, end):
    """half, end: own-part R2, seeds x factors, of the same five runs at the half and at the end."""
    before, after = held(half, "burden"), held(end, "burden")
    back = [f for f in R.CHANGED if held(end, f).sum() > R.DROPPED_IN]
    if back:
        return "void: " + " and ".join(back) + " came back, and nothing of it is shared between these visits"
    if before.sum() >= R.KEPT_IN:
        return "cannot be read: at least 4 of 5 already hold burden at the half"
    if after.sum() >= R.KEPT_IN:
        return "late, not dropped"
    return "partly late" if (after & ~before).any() else "not by the end"


# --- the gates -------------------------------------------------------------------------------------------------------


def run_faults(seed, log, args, short_args, steps):
    """Gate L1 for one run: finished, on the 3090, and trained with the 20,000-step run's options."""
    R.STEPS = steps
    faults, gpus = R.log_faults("F_r00", seed, log)
    if gpus != {"NVIDIA GeForce RTX 3090"}:
        faults.append(f"GPU {sorted(gpus)}")
    keys = {k for k in set(args) | set(short_args) if args.get(k) != short_args.get(k)}
    if keys - MAY_DIFFER:
        faults.append("other options: " + ", ".join(f"{k} {args.get(k)} not {short_args.get(k)}" for k in sorted(keys - MAY_DIFFER)))
    if args.get("steps") != str(steps) or args.get("keep_checkpoints") != "True":
        faults.append(f"steps {args.get('steps')}, saved copies {args.get('keep_checkpoints')}")
    return [f"s{seed}: {f}" for f in faults]


# --- the reading -----------------------------------------------------------------------------------------------------


def bundle(run, step, out):
    """The run's code of the 1,000 test people as its network was at `step` (causal_bundle.py, unchanged)."""
    at = out.parent / f"{run.name}_at{step}"
    at.mkdir(parents=True, exist_ok=True)
    for name, target in (("model.pt", f"model_{step:05d}.pt"), ("report.json", "report.json")):
        link = at / name
        link.unlink(missing_ok=True)
        link.symlink_to((run / target).resolve(strict=True))
    env = {**os.environ, **{f"{k}_NUM_THREADS": "3" for k in ("OMP", "OPENBLAS", "MKL")}}
    done = subprocess.run([sys.executable, str(D / "causal_bundle.py"), str(at), str(out)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"no codes for {run.name} at step {step}: {done.stderr[-2000:]}")
    got = json.loads(str(np.load(out, allow_pickle=True)["meta"]))["step"]
    if got != step:
        raise SystemExit(f"{out} is the network of step {got}, not {step}")


def report(rows, stored, faults, traces, steps):
    """(lines of long.txt, whether both gates pass)."""
    half = steps // 2
    lines = ["Gate L1 (five finished runs on the 3090 with the 20,000-step runs' options): "
             + ("FAILS: " + "; ".join(faults) if faults else "passes")]
    short = [f"F_r00_s{s}" for s in R.SEEDS]
    gap = max(np.abs(np.subtract(rows[k][v]["r2"], stored[k][v]["r2"])).max() for k in short for v in ("T1", "FLAIR"))
    lines.append(f"Gate L2 (the 20,000-step codes read as stored): largest difference {gap:.1e}, " + ("passes" if gap < 1e-6 else "FAILS"))
    r2 = {"S": np.stack([R.lower(stored[f"S_r00_s{s}"]) for s in R.SEEDS]), "short": np.stack([R.lower(rows[k]) for k in short]),
          **{at: np.stack([R.lower(rows[f"s{s}_at{at}"]) for s in R.SEEDS]) for at in (half, steps)}}
    lines += ["", "Own-part R2, lower of T1 and FLAIR, mean over five seeds (seeds that hold it, of 5)",
              " " * 38 + "".join(f"{n:>13s}" for n in R.NAMES)]
    titles = {"S": "same visit, 20,000 steps, A100", "short": "far visits, 20,000 steps, A100", half: f"far visits, step {half:,}, 3090",
              steps: f"far visits, step {steps:,}, 3090"}
    for k, title in titles.items():
        lines.append(f"{title:38s}" + "".join(f"{m:9.2f} ({h})" for m, h in zip(r2[k].mean(0), (r2[k] >= R.HOLD).sum(0))))
    lines += ["", "Burden, run by run (seeds " + ", ".join(map(str, R.SEEDS)) + ")"]
    for k, title in titles.items():
        lines.append(f"  {title:38s}" + "".join(f"{x:8.2f}" for x in r2[k][:, BURDEN]))
    at = [learnt_at(t) for t in traces]
    lines.append(f"  {'step at which it is found (the log)':38s}" + "".join(f"{'none' if a is None else f'{a:,.0f}':>8s}" for a in at))
    lines.append("  the log's burden read every 4,000 steps")
    for s, t in zip(R.SEEDS, traces):
        lines.append(f"    s{s}: " + " ".join(f"{r:.2f}" for step, r in t if step % 4000 == 0))
    if faults or gap >= 1e-6:
        return lines + ["", "A gate fails: the rule is not read"], False
    lost = [f"{f} (in {held(r2[steps], f).sum()} of 5)" for f in STEADY if held(r2[steps], f).sum() < R.KEPT_IN]
    dropped = [s for s, b, a in zip(R.SEEDS, held(r2[half], "burden"), held(r2[steps], "burden")) if b and not a]
    lines += ["", "Verdict: " + verdict(r2[half], r2[steps]).replace("the end", f"{steps:,}"),
              f"  burden is held in {held(r2[half], 'burden').sum()} of 5 at step {half:,} and in {held(r2[steps], 'burden').sum()} of 5 at step {steps:,}",
              "  the four other lasting factors: " + ("not held in at least 4 of 5: " + ", ".join(lost) if lost else "all held")]
    if dropped:
        lines.append("  runs that lost burden again after the half: " + ", ".join(f"s{s}" for s in dropped))
    return lines, True


def read(a):
    if any(os.environ.get(f"{k}_NUM_THREADS") != "1" for k in ("OMP", "OPENBLAS", "MKL")):
        raise SystemExit("set OMP_, OPENBLAS_ and MKL_NUM_THREADS to 1: each reader starts 16 threads otherwise")
    sys.path.insert(0, str(D / "causal" / "stage278"))
    import tally

    half, codes = a.steps // 2, a.out / "long"
    codes.mkdir(parents=True, exist_ok=True)
    faults, traces, jobs, todo = [], [], [], []
    for s in R.SEEDS:
        run, log = a.runs / NAME.format(s), (a.logs / f"{NAME.format(s)}.log").read_text(errors="replace")
        args, short = (json.loads((r / "report.json").read_text())["args"] for r in (run, D / "runs" / R.run_name("F_r00", s)))
        faults += run_faults(s, log, args, short, a.steps)
        traces.append(burden_trace(log))
        for step in (half, a.steps):
            out = codes / f"s{s}_at{step}.npz"
            todo.append((run, step, out))
            jobs.append((f"s{s}_at{step}", "long", str(out)))
    with ThreadPoolExecutor(5) as pool:  # five side by side: each is a process of its own
        list(pool.map(lambda job: bundle(*job), todo))
    jobs += [(f"F_r00_s{s}", "s321", str(S / "bundles" / f"F_r00_s{s}.npz")) for s in R.SEEDS]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = dict(pool.map(tally.one, jobs))
    (a.out / "long.json").write_text(json.dumps(rows, indent=1) + "\n")
    lines, ok = report(rows, json.loads((S / "scores.json").read_text()), faults, traces, a.steps)
    (a.out / "long.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


# --- the test --------------------------------------------------------------------------------------------------------


def test():
    def reads(burden, lr=0, sulcal=0):
        """Five runs of which the first `burden`, `lr` and `sulcal` hold that factor; the other four factors are all held."""
        r2 = np.full((5, 7), 0.9)
        for f, n in (("burden", burden), ("lr", lr), ("sulcal", sulcal)):
            r2[:, R.NAMES.index(f)] = np.where(np.arange(5) < n, 0.40, 0.399)
        return r2

    for half, end, want in (
        (reads(1), reads(5), "late, not dropped"), (reads(1), reads(4), "late, not dropped"), (reads(3), reads(4), "late, not dropped"),
        (reads(1), reads(3), "partly late"), (reads(0), reads(1), "partly late"), (reads(1), reads(1), "not by the end"),
        (reads(0), reads(0), "not by the end"), (reads(3), reads(2), "not by the end"), (reads(4), reads(5), "cannot be read"),
        (reads(4), reads(1), "cannot be read"), (reads(1), reads(5, lr=1, sulcal=1), "late, not dropped"),
        (reads(1), reads(5, lr=2), "void: lr"), (reads(1), reads(1, sulcal=5), "void: sulcal"), (reads(1), reads(5, 2, 2), "void: lr and sulcal"),
    ):
        assert verdict(half, end).startswith(want), (want, verdict(half, end))
    swapped = reads(1), reads(1)[::-1]  # one run lost it, another found it: it was found after the half
    assert verdict(*swapped) == "partly late"

    short = json.loads((D / "runs" / R.run_name("F_r00", 69) / "report.json").read_text())["args"]
    log = (D / "logs" / f"{R.run_name('F_r00', 69)}.log").read_text()
    good_log = log.replace("NVIDIA A100-SXM4-40GB", "NVIDIA GeForce RTX 3090").replace("step 20000 ", "step 40000 ")
    good = {**short, "steps": "40000", "out": "elsewhere", "keep_checkpoints": "True"}
    assert run_faults(69, good_log, good, short, 40000) == []
    for bad_log, bad, part in (
        (log, good, "GPU"), (good_log.replace("\nDONE\n", "\n"), good, "not finished"), (good_log, {**good, "jitter": "0.0"}, "jitter"),
        (good_log, {**good, "steps": "20000"}, "steps 20000"), (good_log.replace("arm F, size r00", "arm S, size r00"), good, "gate 2"),
        (good_log.replace("--seed 69 ", "--seed 68 "), good, "another seed"), (good_log, short, "saved copies"),
    ):
        found = run_faults(69, bad_log, bad, short, 40000)
        assert found and part in " ".join(found), (part, found)
    print("long321.py: 15 planted reads and 8 planted runs, all judged as the rule says")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("read", "test"))
    p.add_argument("--runs", type=Path, default=D / "runs")
    p.add_argument("--logs", type=Path, default=D / "logs")
    p.add_argument("--out", type=Path, default=S)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    return test() if a.what == "test" else read(a)


if __name__ == "__main__":
    sys.exit(main())
