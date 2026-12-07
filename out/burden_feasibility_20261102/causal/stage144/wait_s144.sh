#!/bin/bash
# Stage 144: waits for burden-s144 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# or nothing changes for QUIET minutes (default 30); then copies back score.json and the two logs, each first checked
# on the cluster for anything shaped like an ADNI subject ID, and reads the rules. Stage 143's wait_s143.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage144
LOG=adni/logs/stage144.log
QUIET=${QUIET:-120}  # part B's training writes nothing until a view ends
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage144/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $R/$LOG $R/adni/stage144 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done
mkdir -p "$OUT/logs"
for f in "adni/stage144/score.json" "adni/stage144/flair.json" "adni/stage144/training.json" "$LOG" \
    "adni/stage144/logs/score.log" "adni/stage144/logs/train.log" "adni/stage144/logs/flair.log"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/
    case "${f##*/}" in score.log|train.log|flair.log) dest=$OUT/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
# maps.npz is binary: it comes back only if the job's own check (keys, dtype and shape) passed
if remote "grep -q '^ok: ' $R/adni/stage144/maps_check.txt"; then
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage144/maps.npz" "$HOST:$R/adni/stage144/maps_check.txt" "$OUT/" \
        && echo "copied adni/stage144/maps.npz ($(cat "$OUT/maps_check.txt" | cut -c1-60))"
else echo "maps.npz not copied: the job did not check it"; fi
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
[ -f "$OUT/score.json" ] && PYTHONPATH=$D:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python "$OUT/high_res.py" rules "$OUT/score.json" \
    --training "$OUT/training.json" --flair "$OUT/flair.json" --stage140 "$D/causal/stage140/score.json" \
    --stage142 "$D/causal/stage142/score.json" --stage143 "$D/causal/stage143/score.json" --maps "$OUT/maps.npz" \
    --summary "$OUT/rules.txt" --figures "$OUT/figures"
