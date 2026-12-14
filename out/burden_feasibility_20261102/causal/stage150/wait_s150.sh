#!/bin/bash
# Wait for Stage 150's 18 aggregate TwoNN reports, copy aggregates only, and make the matched-width report.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage150
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
WIDTHS="16 32 64 128 512 1024"
SEEDS="42 1 2"
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }

for _ in $(seq 1 432); do
    scored=0
    terminal=0
    for units in $WIDTHS; do
        for seed in $SEEDS; do
            path="$A/stage150/c$units/twonn_s$seed.json"
            if remote "test -f $path"; then
                scored=$((scored + 1))
                continue
            fi
            # A workload Run:ai no longer knows (deleted) counts as finished (added 11 Dec: the 16-unit jobs).
            phase=$(remote "runai training standard describe burden-s150-c${units}-s${seed} --project nglazman \
                2>&1 | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'")
            case "$phase" in Succeeded|Failed|Completed|Error|NotFound) terminal=$((terminal + 1)) ;; esac
        done
    done
    if [ "$scored" -eq 18 ] || [ $((scored + terminal)) -eq 18 ]; then break; fi
    echo "$(date +%H:%M) stage 150: $scored/18 scored, $terminal/18 terminal"
    sleep 600
done

mkdir -p "$S/out"
scored=0
for units in $WIDTHS; do
    for seed in $SEEDS; do
        remote_path="$A/stage150/c$units/twonn_s$seed.json"
        local_path="$S/out/2mm_c${units}_s${seed}.json"
        if remote "test -f $remote_path"; then
            if remote "grep -qE '[0-9]{3}_S_[0-9]{4}' $remote_path"; then
                echo "$remote_path contains a subject ID; refusing to copy"
                exit 1
            fi
            scp -q -o BatchMode=yes "$HOST:$remote_path" "$local_path"
            scored=$((scored + 1))
        else
            echo "no aggregate for c$units seed $seed"
        fi
    done
done
[ "$scored" -gt 0 ] || { echo "no TwoNN results to analyze"; exit 1; }
"$PY" "$S/analyze_s150.py" "$S/out" --calibrate --summary "$S/out/summary.txt"
echo "$(date +%H:%M) stage 150 read complete: $scored aggregate reports"
