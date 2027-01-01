#!/bin/bash
# Stage 321: the real job and scoring scripts in a mock checkout on the PC, before anything is copied or submitted.
#   bash mock321.sh names FOLDER   job_train.sh for all five seeds with a stand-in for the trainer: the 25 runs the scorer and
#                                  the watcher look for, and the paper's own command but for the wrapper and the saves
#   bash mock321.sh job FOLDER     job_train.sh on the real scans, 40 steps, for S at r00 and F at r60 (GPU, two runs at a
#                                  time); beside it F at r60 again, its trainer killed after its first save (step 15,
#                                  between two rebuilds of the neighbour lists): the job must continue it to the same weights
#   bash mock321.sh score FOLDER   score321.sh with stage 97's five codes standing in for S and for every F: nothing is
#                                  lost, so every word must be "kept" (it builds the checkout if `job` has not)
set -euo pipefail
WHAT=${1:?usage: mock321.sh names|job|score FOLDER} M=$(realpath "${2:?usage: mock321.sh names|job|score FOLDER}")
SRC=$(cd "$(dirname "$0")/../../../.." && pwd)
D=out/burden_feasibility_20261102
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
PATH=$(dirname "$PY"):$PATH
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos
name() { echo "${P}_visits_$1_codebatch_predict1_c10_20k_a100_s$2"; }

checkout() {  # FOLDER: links to the repo, with its own runs/, logs/ and stage321/
    mkdir -p "$1/$D/causal/stage321" "$1/$D/stage321" "$1/$D/runs" "$1/$D/logs"
    for f in "$SRC"/*; do [ "$(basename "$f")" = out ] || ln -s "$f" "$1/"; done
    ln -s "$SRC/out/regional_pilot_20261028" "$1/out/"
    for f in "$SRC/$D"/*; do case "$(basename "$f")" in causal | runs | logs | stage321) ;; *) ln -s "$f" "$1/$D/" ;; esac; done
    for f in "$SRC/$D"/causal/*; do [ "$(basename "$f")" = stage321 ] || ln -s "$f" "$1/$D/causal/"; done
    ln -s "$SRC/$D/causal/stage301" "$1/$D/stage301"
    cp "$SRC/$D/causal/stage321/"{pair321.py,job_train.sh} "$1/$D/stage321/"
    cp "$SRC/$D/causal/stage321/"{score321.py,score321.sh} "$1/$D/causal/stage321/"
}

if [ "$WHAT" = names ]; then
    checkout "$M/names"
    mkdir "$M/bin" "$M/visits"; echo "{}" > "$M/visits/READY321.json"
    # the stand-in: leaves its command and a finished run (the wrapper's checks are test_pair321.py's)
    cat > "$M/bin/python" <<'STUB'
#!/bin/bash
[[ "$1" == *pair321.py ]] || exit 1
mkdir -p "$6" && echo "$*" > "$6/command.txt" && echo "{}" > "$6/report.json" && echo DONE
STUB
    printf '%s\n' '#!/bin/bash' 'echo NVIDIA A100-SXM4-40GB' > "$M/bin/nvidia-smi"
    chmod +x "$M"/bin/*
    for s in 66 67 68 69 70; do
        PATH=$M/bin:$PATH S321_VISITS=$M/visits bash "$M/names/$D/stage321/job_train.sh" $s | tail -n 1
    done
    "$PY" - "$M/names/$D" "$SRC/$D" <<'PYTHON'
import json
import re
import sys
from pathlib import Path

mock, real = map(Path, sys.argv[1:])
sys.path.insert(0, str(real / "causal/stage321"))
import score321 as R

wanted = {R.run_name(c, s): (c, s) for c in R.CELLS for s in R.SEEDS}
faults = [] if {p.name for p in (mock / "runs").iterdir()} == set(wanted) else ["other runs than the scorer's"]
watcher = (real / "causal/stage321/wait321.sh").read_text()
cells, seeds = re.search(r"for cell in ([^;]+); do for s in ([^;]+);", watcher).groups()
if set(cells.split()) != set(R.CELLS) or tuple(map(int, seeds.split())) != R.SEEDS or "visits_${cell}_codebatch_predict1_c10_20k_a100_s$s" not in watcher:
    faults.append("the watcher looks for other runs")


def options(words):
    """The trainer's arguments after the run folder, as {flag: value}; the first three are init, steps, every."""
    out, k = {"init": words[0], "steps": words[1], "every": words[2]}, 3
    while k < len(words):
        value = words[k + 1] if k + 1 < len(words) and not words[k + 1].startswith("--") else "True"
        out[words[k][2:].replace("-", "_")] = value
        k += 1 if value == "True" else 2
    return out


for name, (cell, seed) in wanted.items():
    words = (mock / "runs" / name / "command.txt").read_text().split()
    arm, size = cell.split("_")
    if words[1:3] != [arm, size] or words[4] != "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos":
        faults.append(f"{name}: started as {words[1:5]}")
    ours = options(words[6:])
    if ours.pop("resume_every") != "1000":
        faults.append(f"{name}: saves")
    paper = json.loads((real / "runs" / R.PAPER.format(seed) / "report.json").read_text())["args"]
    faults += [f"{name}: {k} is {v}, the paper's {paper.get(k)}" for k, v in ours.items() if paper.get(k) != v
               and not (re.fullmatch(r"[\d.]+", v) and float(paper.get(k, "nan")) == float(v))]
    unset = [k for k, v in paper.items() if k not in ours and k not in ("bank", "out", "device") and v not in ("None", "False", "0", "0.0")]
    left = sorted(set(unset))
print("what the paper's run also names, all defaults of the trainer:", ", ".join(left))
print("\n".join(faults) or f"{len(wanted)} runs with the scorer's names and the paper's options")
print("MOCK NAMES " + ("FAILS" if faults else "passes"))
sys.exit(bool(faults))
PYTHON
elif [ "$WHAT" = job ]; then
    export S321_VISITS=${S321_VISITS:-/data/natalia/synthetic_banks/stage321} S321_STEPS=40 S321_EVERY=40
    export S321_REBUILD=20 S321_PAUSE=1 S321_GPU=3090 S321_FLAGS="--test-subjects 100" S321_ONE_AT_A_TIME=1
    checkout "$M/whole"; checkout "$M/broken"
    n=$(name F_r60 66)
    S321_CELLS="F_r60 S_r00" bash "$M/whole/$D/stage321/job_train.sh" 66 &  # it never saves in 40 steps
    (   # the killer: once the first save is there, end this trainer, once
        until [ -e "$M/broken/$D/runs/$n/resume.pt" ]; do sleep 0.2; done
        pkill -9 -s "$(ps -o sid= $$ | tr -d ' ')" -f '^python [^ ]*stage321/pair321.py F r60 .*--resume-every 15$'
        echo "the trainer was killed at its first save"
    ) &
    S321_SAVE=15 S321_CELLS=F_r60 bash "$M/broken/$D/stage321/job_train.sh" 66
    wait
    "$PY" - "$M" "$D" "$n" <<'PYTHON'
import sys

import torch

m, d, n = sys.argv[1:]
a, b = (torch.load(f"{m}/{k}/{d}/runs/{n}/model.pt", map_location="cpu") for k in ("whole", "broken"))
log = open(f"{m}/broken/{d}/logs/{n}.log").read()
same = all(torch.equal(a[k][w], b[k][w]) for k in ("model", "pool") for w in a[k])
arms = [torch.load(f"{m}/whole/{d}/runs/{n.replace('F_r60', c)}/model.pt", map_location="cpu")["model"] for c in ("F_r60", "S_r00")]
differ = any(not torch.equal(arms[0][w], arms[1][w]) for w in arms[0])
ok = same and differ and "resumed at step 15" in log
print(f"the two arms' weights {'differ' if differ else 'are EQUAL'}")
print(f"killed and continued ({'resumed at step 15' in log}): the weights are {'equal' if same else 'DIFFERENT'}")
print("MOCK JOB " + ("passes" if ok else "FAILS"))
sys.exit(not ok)
PYTHON
elif [ "$WHAT" = score ]; then
    C=$M/whole T=$M/whole/$D/causal/stage321
    [ -d "$C" ] || checkout "$C"
    mkdir -p "$T/bundles"
    for s in 66 67 68 69 70; do
        for cell in S_r00 F_r90 F_r60 F_r30 F_r00; do
            n=$(name $cell $s)
            rm -rf "$C/$D/runs/$n"
            [ $cell = S_r00 ] && ln -s "$SRC/$D/runs/${P}_abl_codebatch_predict1_c10_20k_a100_s$s" "$C/$D/runs/$n"
            printf '%s\n' "x $n on pod (NVIDIA A100): --seed $s --resume-every 1000" "arm ${cell%_*}, size ${cell#*_}: gate 2 passes" \
                "step 20000 global" DONE > "$C/$D/logs/$n.log"
        done
    done
    export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore
    (cd "$C" && "$PY" "$T/score321.py" bundle)
    for s in 66 67 68 69 70; do for cell in F_r90 F_r60 F_r30 F_r00; do ln "$T/bundles/S_r00_s$s.npz" "$T/bundles/${cell}_s$s.npz"; done; done
    export S321_NOWAIT=1 S321_WORKERS=${S321_WORKERS:-4}  # it does not wait for other sessions' scoring
    bash "$T/score321.sh" || true
    cat "$T/read.txt"
    [ "$(grep -c ' kept .* kept .* kept .* kept .* kept .* kept .* kept' "$T/read.txt")" = 4 ] \
        && grep -q 'Rule 1, at a correlation of 0: no' "$T/read.txt" && echo "MOCK SCORE passes" || { echo "MOCK SCORE FAILS"; exit 1; }
fi
