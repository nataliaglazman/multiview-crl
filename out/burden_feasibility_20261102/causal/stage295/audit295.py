"""Stage 295: is the training itself in order? The check the user asked for on 22 Dec, from the raw files; no rule reads it.

    python causal/stage295/audit295.py a10 a20 a40        (from anywhere; monai_env; read-only on both clusters)

For the named banks: (1) every run's recorded command is the recipe's with the bank, width and seed its name says;
(2) its log holds 400 loss lines and 11 evaluations in order, all finite, and DONE; (3) its model on the PC equals a
finished copy on a cluster that trained it, and the two copies are equal where both finished; (4) every other start of
the same run, finished or cut short, prints the same lines at every step both hold; (5) its bundle comes from that run
at step 20,000 with the main bank's test subjects, factors and graph. Prints one line per check; exits 1 on a fault.
"""

import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(S))
import copy295 as C  # noqa: E402  (its log parser)
import score295 as X  # noqa: E402  (names, seeds, widths)

FLAGS = ("--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0 "
         "--content-units {u} --contrastive-loss-type infonce --predict-weight 1 --seed {s}")
CM = f"/run/user/{subprocess.run(['id', '-u'], capture_output=True, text=True).stdout.strip()}/cm-create"
CLUSTERS = {
    "Run:ai": (["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "aicheadnode"],
               "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102"),
    "CREATE": (["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", f"ControlPath={CM}", "create"],
               "/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102"),
}
LOSS = re.compile(r"step +(\d+) global (\S+) predict (\S+) [0-9.]+s/step$")


def commands(names):
    faults = []
    for name, (letter, units, seed) in names.items():
        first = X.log_text(name).split("\n", 1)[0]
        got = re.search(r": (?:stage301/)?warm\.py (\S+) (.*)$", first)
        want = f"cold 20000 2000 {FLAGS.format(u=units, s=seed)}"
        bank = f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_s295{letter}"
        if not got or got.group(1) != bank or got.group(2).replace(" --resume-every 1000", "") != want:
            faults.append(name)
    return faults


def curves(names):
    faults, ends = [], {}
    for name, (letter, units, _) in names.items():
        lines = X.log_text(name).splitlines()
        loss = [(int(m[1]), float(m[2]), float(m[3])) for m in map(LOSS.match, lines) if m]
        evals = [int(m[1]) for m in (re.match(r"step +(\d+) code volume ", line) for line in lines) if m]
        good = ([s for s, _, _ in loss] == list(range(50, 20001, 50)) and evals == list(range(0, 20001, 2000))
                and all(math.isfinite(v) for row in loss for v in row[1:]) and X.finished(X.log_text(name)))
        if not good:
            faults.append(name)
        else:
            ends.setdefault((letter, units), []).append(loss[-1][1])
    return faults, ends


def clusters(names, folder):
    """Each cluster's model checksums and logs of the named runs, and Run:ai's starts set aside."""
    out = {}
    for where, (ssh, root) in CLUSTERS.items():
        script = (f"cd {root} && for n in {' '.join(names)}; do [ -f runs/$n/model.pt ] && "
                  "echo \"$n $(sha256sum runs/$n/model.pt | cut -c1-64) $(tail -c 300 logs/$n.log | tr -d '\\0' | tail -1)\"; done; echo OK")
        text = subprocess.run([*ssh, script], capture_output=True, text=True, check=True).stdout.split("\n")
        if "OK" not in text:
            raise SystemExit(f"{where} did not answer")
        out[where] = {p[0]: (p[1], p[2] == "DONE") for p in (line.split(" ", 2) for line in text) if len(p) == 3}
        target = Path(folder) / where.replace(":", "")
        target.mkdir()
        pattern = "|".join(sorted({f"s295{l}_" for l, _, _ in names.values()}))
        listing = f"cd {root} && find logs stage295/aside -name '*.log' 2> /dev/null | grep -E '{pattern}' | tar cf - -T -"
        packed = subprocess.run([*ssh, listing], capture_output=True, check=True).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(target)], input=packed, check=True)
    return out


def models(names, there):
    faults, twins = [], 0
    for name in names:
        path = D / "runs" / name / "model.pt"
        here = subprocess.run(["sha256sum", str(path)], capture_output=True, text=True).stdout[:64]
        copies = [sha for sha, done in (c[name] for c in there.values() if name in c) if done]
        twins += len(copies) == 2
        if not here or not copies or any(sha != here for sha in copies):
            faults.append(name)
    return faults, twins


def starts(names, folder):
    faults, others, lines = [], 0, 0
    for name in names:
        mine = (D / "logs" / f"{name}.log").read_bytes()
        final = C.parse(C.read(D / "logs" / f"{name}.log"))
        for path in sorted(Path(folder).rglob(f"{name}.log")):
            if path.read_bytes() == mine:
                continue
            pair = C.compare(final, C.parse(C.read(path)))
            others, lines = others + 1, lines + pair["lines"]
            if pair["differ"]:
                faults.append(f"{name} ({path.relative_to(folder).parts[0]}: {pair['differ'][0]})")
    return faults, others, lines


def bundles(names):
    main = np.load(next(iter(sorted((D / "causal").glob("*_fixedpos_abl_codebatch_predict1_c10_20k_a100_s36.npz")))), allow_pickle=True)
    faults = []
    for name, (_, units, _) in names.items():
        path = D / "causal" / f"{name}.npz"
        if not path.exists():
            faults.append(f"{name} (none)")
            continue
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        good = (Path(meta["source_run"]).name == name and meta["step"] == 20000 and not meta["untrained"] and meta["features"] == "code"
                and all(np.array_equal(d[k], main[k]) for k in ("z_own", "z_content", "causal_adj"))
                and all(d[k].shape == (1000, units) and np.isfinite(d[k]).all() and d[k].std(0).min() > 1e-4 for k in ("emb_view1", "emb_view2")))
        if not good:
            faults.append(name)
    return faults


def main():
    letters = sys.argv[1:] or ["a10", "a20", "a40"]
    names = {X.run_name(l, u, s): (l, u, s) for l in letters for u in X.WIDTHS for s in X.SEEDS}
    n, bad = len(names), Counter()

    def say(what, faults, note=""):
        bad[what] = len(faults)
        print(f"{'ok   ' if not faults else 'FAULT'} {what}{note}" + ("" if not faults else ": " + ", ".join(faults[:4])), flush=True)

    say(f"commands: {n} runs, each the recipe's with its own bank, width and seed", commands(names))
    faults, ends = curves(names)
    say("training logs: 400 loss lines, 11 evaluations, in order, finite, DONE", faults)
    print("      contrastive loss at step 20,000: " + "; ".join(f"{l} {u} units {np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})" for (l, u), v in ends.items()))
    with tempfile.TemporaryDirectory(prefix="audit295_") as folder:
        there = clusters(names, folder)
        faults, twins = models(names, there)
        say("models: each equals a finished copy on its cluster", faults, f"; finished on both and equal: {twins}")
        faults, others, lines = starts(names, folder)
        say("other starts of the same runs print the same lines", faults, f": {others} starts, {lines} shared lines")
    say("bundles: own run, step 20,000, the main bank's subjects, no dead unit", bundles(names))
    return 1 if sum(bad.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
