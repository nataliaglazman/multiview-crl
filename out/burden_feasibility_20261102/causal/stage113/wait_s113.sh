#!/bin/bash
# Stage 113: waits for burden-s113-c96 and burden-s113-c128 (polls every 10 minutes), then copies back their aggregate
# reports only: the TwoNN JSONs and logs, the two job logs and the six training logs, each first checked on the
# cluster for anything shaped like an ADNI subject ID. Runs and exports stay on the cluster. A width stops on its
# "stage 113 cU DONE" line, on its "fewer than 2 of 3" line, on a traceback in its job or TwoNN log, or when none of
# its output has changed for QUIET minutes (default 90). It never stops on Run:ai's phase, which can say Failed for a
# running job (2 Dec, burden-s106); the phase is only printed. Then it reads rule V into causal/stage113/summary.txt.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage113
QUIET=${QUIET:-90}
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
mkdir -p "$OUT/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
fetch() { # REMOTE_FILE LOCAL_DIR: copied only when nothing in it is shaped like a subject ID; 1 when not copied
    local n
    n=$(remote "test -f $1 && grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $1")
    if [ "$n" = 0 ]; then
        scp -q -o BatchMode=yes "$HOST:$1" "$2"
        return
    fi
    [ -n "$n" ] && echo "not copied, $n lines shaped like a subject ID: $1"
    return 1
}
pending="96 128"
while [ -n "$pending" ]; do
    still=""
    for u in $pending; do
        log=$R/adni/logs/stage113_c$u.log
        runs="$R/adni/logs/adni_codebatch_predict1_c${u}_20k_s*.log"
        last=$(remote "tail -1 $log 2> /dev/null")
        phase=$(remote "runai training standard describe burden-s113-c$u --project nglazman 2> /dev/null \
            | awk '/^Phase:/{print \$2}'")
        errors=$(remote "cat $log $R/adni/stage113/c$u/logs/*.log 2> /dev/null | grep -c Traceback")
        fresh=$(remote "find $log $runs $R/adni/stage113/c$u -type f -mmin -$QUIET 2> /dev/null | head -1")
        state=$([ -n "$fresh" ] && echo "changing" || echo "no change for $QUIET min")
        step=$(remote "tail -qn 1 $runs 2> /dev/null | cut -c1-60 | tr '\n' '|'")
        echo "$(date +%H:%M) c$u: phase ${phase:-?}, ${errors:-0} tracebacks, $state: ${last:-no log yet} [${step}]"
        case "$last" in *"stage 113 c$u DONE"* | *"fewer than 2 of 3"*) continue ;; esac
        [ "${errors:-0}" -gt 0 ] && continue
        [ -n "$last" ] && [ -z "$fresh" ] && continue
        still="$still $u"
    done
    pending=${still# }
    [ -n "$pending" ] && sleep 600
done
for u in 96 128; do
    fetch "$R/adni/logs/stage113_c$u.log" "$OUT/logs/"
    for seed in 42 1 2; do fetch "$R/adni/logs/adni_codebatch_predict1_c${u}_20k_s$seed.log" "$OUT/logs/"; done
    fetch "$R/adni/stage113/c$u/twonn_c$u.json" "$OUT/"
    fetch "$R/adni/stage113/c$u/logs/twonn.log" "$OUT/logs/" && mv -f "$OUT/logs/twonn.log" "$OUT/logs/twonn_c$u.log"
done
echo "copied: $(ls "$OUT" "$OUT/logs" | tr '\n' ' ')"
for u in 96 128; do tail -2 "$OUT/logs/stage113_c$u.log" 2> /dev/null; done
twonn=$(ls "$OUT"/twonn_c96.json "$OUT"/twonn_c128.json 2> /dev/null | tr '\n' ' ')
[ -n "$twonn" ] && "$PY" "$OUT/calibration.py" read "$OUT/calibration.json" --twonn $twonn --summary "$OUT/summary.txt"
