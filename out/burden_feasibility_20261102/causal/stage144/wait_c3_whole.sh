#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage144
LOG=adni/logs/stage144_c3_whole.log
QUIET=${QUIET:-360}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }

while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "grep -c -E 'Traceback|^missing|holds a subject ID' $R/$LOG 2> /dev/null")
    fresh=$(remote "find $R/$LOG $R/adni/stage144/c3_whole.json -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: ${last:0:100}"
    case "$last" in *" C3 WHOLE DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done

mkdir -p "$OUT/logs"
for f in "adni/stage144/c3_whole.json" "$LOG"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f 2> /dev/null")
    dest=$OUT/
    [ "${f##*/}" = "${LOG##*/}" ] && dest=$OUT/logs/
    if [ "$n" = 0 ] && remote "test -f $R/$f"; then
        scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f"
    else
        echo "not copied ($n subject-ID-like lines or missing): $f"
    fi
done
remote "tail -n 8 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
