#!/bin/bash
# Stage 131: waits (every 15 minutes, up to 36 hours) until a stage 131 job writes DONE on the cluster, then checks
# score.json and the logs for subject IDs, copies them into out/, and writes out/summary.txt (rules T and K). Stops
# early if all three seeds have ended (exported or failed) without DONE, or on a traceback in the scoring.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage131
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
A=$R/adni
O=$A/stage131
P2=adni_n4_96_codebatch_predict1_c20_20k_j3
SEEDS="42 1 2"
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
clean() { grep -vE '[0-9]{3}_S_[0-9]{4}'; }
for _ in $(seq 1 144); do
    remote "test -f $O/DONE" && break
    ended=$(remote "ls $O/EXPORTED_s* $O/FAILED_s* 2> /dev/null | wc -l")
    if [ "${ended:-0}" -ge 3 ] && ! remote "test -f $O/DONE"; then
        sleep 120
        remote "test -f $O/DONE" && break
        echo "$(date +%H:%M) every seed ended but nothing was scored:"
        for seed in $SEEDS; do remote "tail -4 $A/logs/stage131_s$seed.log 2> /dev/null" | clean; done
        exit 1
    fi
    if remote "grep -q Traceback $O/logs/score.log 2> /dev/null"; then
        echo "$(date +%H:%M) the scoring failed:"
        remote "tail -15 $O/logs/score.log" | clean
        exit 1
    fi
    status=""
    for seed in $SEEDS; do
        phase=$(remote "runai training standard describe burden-s131-s$seed --project nglazman 2> /dev/null \
            | awk '/^Phase:/{print \$2}'")
        step=$(remote "grep -hE '^step +[0-9]+ ' $A/logs/${P2}_s$seed.log 2> /dev/null | tail -1 | cut -c1-60" | clean)
        status+=" | s$seed ${phase:-?} ${step:-no step yet}"
    done
    echo "$(date +%H:%M) waiting$status"
    sleep 900
done
remote "test -f $O/DONE" || { echo "$(date +%H:%M) not done after 36 hours"; exit 1; }
files="$O/score.json $O/logs/score.log"
for seed in $SEEDS; do files+=" $A/logs/${P2}_s$seed.log $A/logs/stage131_s$seed.log"; done
for f in $files; do
    if remote "test -f $f && grep -qE '[0-9]{3}_S_[0-9]{4}' $f"; then echo "$f holds a subject ID; nothing copied"; exit 1; fi
done
mkdir -p "$S/out/logs"
scp -q -o BatchMode=yes "$HOST:$O/score.json" "$S/out/" || { echo "the copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$O/logs/score.log" "$S/out/logs/" 2> /dev/null
logs=()
for seed in $SEEDS; do
    scp -q -o BatchMode=yes "$HOST:$A/logs/stage131_s$seed.log" "$S/out/logs/" 2> /dev/null
    scp -q -o BatchMode=yes "$HOST:$A/logs/${P2}_s$seed.log" "$S/out/logs/" 2> /dev/null \
        && logs+=("$S/out/logs/${P2}_s$seed.log")
done
"$PY" "$S/summary.py" "$S/out/score.json" "$D/causal/stage105/score.json" "${logs[@]}" | tee "$S/out/summary.txt"
echo "$(date +%H:%M) done"
