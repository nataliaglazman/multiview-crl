#!/bin/bash
# Stage 260 part L watcher, started by submit_s260.sh l: polls burden-s260-l (the layers) until it is done, fails or is
# gone (three "not found" in a row). If the layers are done, submits burden-s260-l-score (CPU, h1-h3 excluded; retrying
# for up to 12 hours if Run:ai refuses, e.g. a lapsed login; amendment A2: the user's OK for part L covers both) and
# polls it the same way. Copies back the aggregates (each checked for subject IDs) and reads the rules into
# causal/stage260/rules_l.txt. Stage 251's wait_s251.sh and part S's wait_s260_s.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage260
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HNODES="--exclude-node h1 --exclude-node h2 --exclude-node h3"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
watch() { # JOB LOG DONE_TEXT OTHER_LOGS: 0 once LOG's last line holds DONE_TEXT; 1 on an error, a finished job or a lost one
    local job=$1 log=$2 done_text=$3 others=$4 lost=0 last errors phase
    while true; do
        sleep 120
        last=$(remote "tail -n 1 $R/$log 2> /dev/null") || { echo "$(date '+%F %H:%M') no connection; retrying"; continue; }
        errors=$(remote "cat $R/$log $others 2> /dev/null \
            | grep -c -E 'Traceback|holds a subject ID|did not finish|refused|REFUSED'")
        echo "$(date '+%F %H:%M') $job: ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
        case "$last" in *"$done_text"*) return 0 ;; esac
        [ "${errors:-0}" -gt 0 ] 2> /dev/null && return 1
        phase=$(phase_of "$job")
        case "$phase" in
            Succeeded|Failed|Completed|Error)
                sleep 60
                echo "$(date '+%F %H:%M') $job: Run:ai $phase"
                last=$(remote "tail -n 1 $R/$log 2> /dev/null")
                case "$last" in *"$done_text"*) return 0 ;; esac
                return 1 ;;
            NotFound) lost=$((lost + 1)); [ "$lost" -ge 3 ] && { echo "$(date '+%F %H:%M') $job: not found 3 times"; return 1; } ;;
            *) lost=0 ;;
        esac
    done
}
copy_back() {
    mkdir -p "$OUT/logs" "$OUT/layers"
    local f n dest
    for f in adni/stage260/score_l.json adni/logs/stage260_l.log adni/logs/stage260_l_score.log adni/stage260/logs/score_l.log \
        adni/stage260/logs/layers_{C,E}_s{42,1,2}.log adni/stage260/layers/{C,E}_s{42,1,2}.json; do
        n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
        case "$f" in *score_l.json) dest=$OUT/ ;; *layers/*.json) dest=$OUT/layers/ ;; *) dest=$OUT/logs/ ;; esac
        if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
        else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
    done
}
if watch burden-s260-l adni/logs/stage260_l.log "part L layers DONE" "$R/adni/stage260/logs/layers_*.log"; then
    echo "$(date '+%F %H:%M') the layers are done"
else
    echo "$(date '+%F %H:%M') the layers job did not finish: not scoring"
    copy_back
    exit 1
fi
cmd="cd $REPO && bash $D/stage260/job_s260_l_score.sh > $D/adni/logs/stage260_l_score.log 2>&1"
tries=0
while true; do
    jobs=$(remote "runai training standard list --project nglazman 2>&1") || jobs=""
    if grep -qE "burden-s260-l-score( |$)" <<< "$jobs"; then echo "$(date '+%F %H:%M') burden-s260-l-score is listed"; break; fi
    remote "runai training standard submit burden-s260-l-score --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $HNODES \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" && {
        echo "$(date '+%F %H:%M') submitted burden-s260-l-score"; break; }
    tries=$((tries + 1))
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s260-l-score in 12 hours"; copy_back; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s260-l-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
watch burden-s260-l-score adni/logs/stage260_l_score.log "scoring DONE" "$R/adni/stage260/logs/score_l.log" \
    || echo "$(date '+%F %H:%M') the scoring job did not finish"
copy_back
if [ -f "$OUT/score_l.json" ] && grep -q '"anatomy"' "$OUT/score_l.json"; then
    PYTHONPATH=$OUT:$D/causal/stage251:$D/causal/stage187:$D/causal/stage90:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score260.py" rules "$OUT/score_l.json" --summary "$OUT/rules_l.txt" --json "$OUT/rules_l.json"
else
    echo "score_l.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s260_l.sh done"
