#!/bin/bash
# Stage 157 step 4's three-seed rerun: wait_s157d.sh (0148bceffa69) for burden-s157-step4r and -step4rd, with the
# folders step4_3seeds and the logs stage157e_*.log.
# Stage 157 step 4: waits for the core and described jobs, polling every two minutes.
# When a part's log ends with DONE, shows a traceback, a missing input or an ID refusal, or nothing new for QUIET
# minutes (default 120), its watch ends and its files come back to causal/stage157/out/step4_3seeds/, each first checked on
# the cluster for anything shaped like an ADNI subject ID; maps.npz only if the job's own check passed. The rules are
# read once the core part is DONE, and again with the described part's files once that part ends.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
S=$D/causal/stage157
OUT=$S/out/step4_3seeds
W=adni/stage157/step4_3seeds
QUIET=${QUIET:-120}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
fetch() { # CLUSTER-PATH (under $R) PC-DIR
    local n
    n=$(remote "if [ -f $R/$1 ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$1; else echo missing; fi")
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$1" "$2" && echo "copied $1";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): $1"; fi
}
rules() {
    local extra=()
    [ -f "$OUT/described.json" ] && extra+=(--described "$OUT/described.json")
    [ -f "$OUT/twonn.json" ] && extra+=(--twonn "$OUT/twonn.json")
    [ -f "$OUT/maps.npz" ] && extra+=(--maps "$OUT/maps.npz" --figures "$OUT/figures")
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" \
        "$S/compare157.py" rules "$OUT/score.json" "$OUT/anchors.json" --stage131 "$D/causal/stage131/out/score.json" \
        --stage144 "$D/causal/stage144/score.json" "${extra[@]}" --summary "$OUT/rules.txt" \
        --logs1 "$S"/out/logs/run_s*.log --logs2 "$D"/causal/stage131/out/logs/adni_n4_96_codebatch_predict1_c20_20k_j3_s*.log
}
mkdir -p "$OUT/logs"
declare -A state=([core]=watching [described]=watching)
core_done=0
while [ "${state[core]}" = watching ] || [ "${state[described]}" = watching ]; do
    for part in core described; do
        [ "${state[$part]}" = watching ] || continue
        log=$R/adni/logs/stage157e_$part.log
        if [ "$part" = core ]; then files="$R/$W/anchors.json $R/$W/score.json $R/$W/maps.npz"; logs="$log $R/$W/logs/anchors.log $R/$W/logs/score.log";
        else files="$R/$W/described.json $R/$W/twonn.json"; logs="$log $R/$W/logs/described.log $R/$W/logs/twonn.log"; fi
        last=$(remote "tail -n 1 $log 2> /dev/null")
        errors=$(remote "cat $logs 2> /dev/null | grep -c -E 'Traceback|^missing|holds a subject ID|holds something other'")
        fresh=$(remote "find $logs $files -type f -mmin -$QUIET 2> /dev/null | head -1")
        echo "$(date '+%F %H:%M') $part: ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:110}")"
        ended=""
        case "$last" in *" DONE"*) ended=done ;; esac
        [ -z "$ended" ] && [ "${errors:-0}" -gt 0 ] && ended=error
        [ -z "$ended" ] && [ -n "$last" ] && [ -z "$fresh" ] && ended=quiet
        [ -n "$ended" ] || continue
        state[$part]=$ended
        echo "$(date '+%F %H:%M') $part ended: $ended"
        if [ "$part" = core ]; then
            for f in anchors.json score.json; do fetch "$W/$f" "$OUT/"; done
            for f in anchors.log score.log; do fetch "$W/logs/$f" "$OUT/logs/"; done
            fetch "adni/logs/stage157e_core.log" "$OUT/logs/"
            if remote "grep -q '^ok: ' $R/$W/maps_check.txt 2> /dev/null"; then
                scp -q -o BatchMode=yes "$HOST:$R/$W/maps.npz" "$HOST:$R/$W/maps_check.txt" "$OUT/" \
                    && echo "copied $W/maps.npz ($(cut -c1-60 "$OUT/maps_check.txt"))"
            else echo "maps.npz not copied: the job did not check it"; fi
            [ "$ended" = done ] && core_done=1
        else
            for f in described.json twonn.json; do fetch "$W/$f" "$OUT/"; done
            for f in described.log twonn.log; do fetch "$W/logs/$f" "$OUT/logs/"; done
            fetch "adni/logs/stage157e_described.log" "$OUT/logs/"
        fi
        remote "tail -n 4 $log" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
        if [ "$core_done" = 1 ] && [ -f "$OUT/score.json" ] && [ -f "$OUT/anchors.json" ]; then
            echo "== the rules after $part"
            rules
        fi
    done
    { [ "${state[core]}" = watching ] || [ "${state[described]}" = watching ]; } && sleep 120
done
echo "step 4: core ${state[core]}, described ${state[described]}"
