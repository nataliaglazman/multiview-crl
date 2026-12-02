#!/bin/bash
# Stage 90 (rules in HANDOFF section 6, written 30 Nov before this script and any result): the label-free width on ADNI.
#   a   part A on the PC: the fixed bank's five 10-unit parents at ADNI's sample sizes, draws 0, 1 and 2 side by side
#       on the GPU (charts at 5-8 units, 5 restarts), then rule A (part_a.txt).
# B and C run on the cluster and wait for the user's OK; their job scripts are added here when they are approved.
# No training. THREADS (default 2) caps each of the three processes.
#   bash out/burden_feasibility_20261102/causal/stage90/run_stage90.sh a
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage90
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
T=${THREADS:-2}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export THREADS=$T
mkdir -p "$S/logs"

for phase in "$@"; do
    echo "$(date +%H:%M) phase $phase"
    case $phase in
    a)
        for draw in 0 1 2; do
            if [ -f "$S/part_a_draw$draw.json" ]; then echo "skip draw $draw"; continue; fi
            nice -n 5 "$PY" "$D/adni_width.py" part-a "$S/part_a_draw$draw.json" --draw "$draw" \
                > "$S/logs/part_a_draw$draw.log" 2>&1 &
        done
        wait
        for draw in 0 1 2; do
            [ -f "$S/part_a_draw$draw.json" ] || { echo "draw $draw failed: see $S/logs/part_a_draw$draw.log"; exit 1; }
        done
        "$PY" "$D/adni_width.py" report-a "$S"/part_a_draw{0,1,2}.json > "$S/part_a.txt" 2>&1
        echo "$(date +%H:%M) part A: $S/part_a.txt"
        ;;
    *)
        echo "unknown phase $phase" >&2
        exit 1
        ;;
    esac
done
