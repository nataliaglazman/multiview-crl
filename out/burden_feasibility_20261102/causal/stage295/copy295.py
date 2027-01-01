"""Stage 295, gate G3 (the fourth amendment in NOTES.md, 22 Dec): stage 301's copy of the trainer on the A100.

After the switch a Run:ai job that starts again trains its unfinished runs under stage 301's copy (stage301/warm.py)
and moves each run's earlier, unfinished folder and log into stage295/aside/. This script compares every run finished
under the copy with each of its earlier logs written by the cluster's own trainer, at every step both logs hold: the
loss lines' values, the evaluation lines and the neighbourhood lines, as printed (the seconds per step are left out).

  python copy295.py                 fetch Run:ai's run logs and aside logs into copycheck/, compare, write
                                    run/copy_check.json and run/copy_check.txt
  python copy295.py --local DIR     compare logs already under DIR (DIR/logs/NAME.log, DIR/stage295/aside/*/NAME.log)
  python copy295.py --early --out copycheck/early   the same comparison while runs still train: unfinished runs
                                    under the copy are compared too. A first look at the copy on the A100, not the gate.

The gate passes if no pair differs and at least one run is compared up to step SPAN (1,000) or beyond, or if no run
was finished under the copy. A copy-trained run with no earlier log to compare is named. Standard library only.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
REMOTE = "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102"
LETTERS, WIDTHS, SEEDS = ("a10", "a20", "a40", "a63"), (8, 10), tuple(range(6, 16))
COPY_MARK = "stage301/warm.py"
STEP = re.compile(r"step +(\d+) (.*)$")
TIMING = re.compile(r" [0-9.]+s/step$")


def run_name(letter, units, seed):
    return (f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295{letter}_abl_codebatch_predict1"
            f"_c{units}_20k_a100_s{seed}")


def read(path):
    return Path(path).read_bytes().replace(b"\0", b"").decode(errors="replace")


def parse(text):
    """{(kind, step): what the line says} for the complete loss, evaluation and neighbourhood lines of a log."""
    out = {}
    for line in text.splitlines():
        match = STEP.match(line.rstrip())
        if not match:
            continue
        step, rest = int(match.group(1)), match.group(2)
        if TIMING.search(rest):
            out[("loss", step)] = TIMING.sub("", rest)
        elif rest.startswith("code volume") and rest.endswith("}"):
            out[("evaluation", step)] = rest
        elif rest.startswith("code neighbourhoods") and rest.endswith("}"):
            out[("neighbourhoods", step)] = rest
    return out


def trainer(text):
    first = text.split("\n", 1)[0]
    return "copy" if COPY_MARK in first else "recipe" if ": warm.py " in first else "unknown"


def finished(text, steps):
    lines = text.strip().splitlines()
    return bool(lines) and lines[-1].strip() == "DONE" and any(l.startswith(f"step {steps:>5} ") for l in lines)


def compare(final, earlier):
    """Steps both logs hold: how many lines, the last such step, and the lines that differ."""
    shared = sorted(set(final) & set(earlier), key=lambda k: (k[1], k[0]))
    differ = [f"{kind} line at step {step}" for kind, step in shared if final[(kind, step)] != earlier[(kind, step)]]
    return {"lines": len(shared), "last_step": max((step for _, step in shared), default=-1), "differ": differ}


def check(root, names, steps=20000, span=1000, early=False):
    root = Path(root)
    runs, differ, uncompared, continued = {}, [], [], {}
    for name in names:
        path = root / "logs" / f"{name}.log"
        if not path.exists():
            continue
        text = read(path)
        if trainer(text) != "copy" or not (early or finished(text, steps)):
            continue
        final = parse(text)
        saves = sum(1 for line in text.splitlines() if "run_resumable.sh" in line and "continued on" in line)
        if saves:
            continued[name] = saves
        pairs = {}
        for folder in sorted((root / "stage295" / "aside").glob(f"{name}_*")):
            log = folder / f"{name}.log"
            if not log.exists():
                continue
            old = read(log)
            if trainer(old) != "recipe":
                continue
            pairs[folder.name] = compare(final, parse(old))
            if pairs[folder.name]["differ"]:
                differ.append(f"{name} against {folder.name}: {pairs[folder.name]['differ'][0]}")
        runs[name] = {"continued": saves, "pairs": pairs}
        if not any(pair["lines"] for pair in pairs.values()):
            uncompared.append(name)
    reach = max((pair["last_step"] for run in runs.values() for pair in run["pairs"].values()), default=-1)
    compared = len(runs) - len(uncompared)
    passes = not runs or (not differ and reach >= span)
    if not runs:
        note = "no run was finished under stage 301's copy"
    else:
        note = (f"{len(runs)} runs {'under the copy so far' if early else 'finished under the copy'}; {compared} compared with an earlier log by the cluster's "
                f"trainer, up to step {reach}; pairs that differ: {len(differ)}; {len(continued)} continued from a save")
        if uncompared:
            note += f"; no earlier log for {len(uncompared)}"
    return {"passes": passes, "note": note, "copy_runs": sorted(runs), "differ": differ, "uncompared": uncompared,
            "continued": continued, "runs": runs}


def fetch(target):
    """Run:ai's logs for this stage's runs and every aside log, into TARGET (replaced)."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    listing = (f"cd {REMOTE} && mkdir -p stage295/aside && find logs stage295/aside -name '*fixedpos_s295*_s*.log' "
               "-print0 | tar cf - --null -T -")
    packed = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "aicheadnode", listing],
                            capture_output=True, check=True).stdout
    subprocess.run(["tar", "xf", "-", "-C", str(target)], input=packed, check=True)


def show(result):
    lines = [f"Gate G3, the copy on the A100: {'passes' if result['passes'] else 'FAILS'} ({result['note']})"]
    for line in result["differ"]:
        lines.append(f"   DIFFERS: {line}")
    for name in result["uncompared"]:
        lines.append(f"   no earlier log to compare: {name}")
    for name, run in result["runs"].items():
        short = name.split("_s295")[1].replace("_abl_codebatch_predict1", "").replace("_20k_a100", "")
        pairs = "; ".join(f"{pair['lines']} lines up to step {pair['last_step']}"
                          + (", DIFFERS" if pair["differ"] else ", the same") for pair in run["pairs"].values())
        lines.append(f"   {short}: continued {run['continued']} times; earlier logs: {pairs or 'none'}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--local", type=Path)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--span", type=int, default=1000)
    p.add_argument("--out", type=Path, default=S / "run")
    p.add_argument("--early", action="store_true")
    a = p.parse_args()
    root = a.local
    if root is None:
        root = S / "copycheck"
        fetch(root)
    names = [run_name(letter, units, seed) for letter in LETTERS for units in WIDTHS for seed in SEEDS]
    if a.early and a.out == S / "run":
        raise SystemExit("--early needs its own --out: run/ holds the gate's reading only")
    result = check(root, names, a.steps, a.span, a.early)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "copy_check.json").write_text(json.dumps(result, indent=1) + "\n")
    text = show(result)
    (a.out / "copy_check.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
