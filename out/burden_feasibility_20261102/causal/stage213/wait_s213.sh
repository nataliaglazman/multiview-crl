#!/bin/bash
# Watches stage 213 from the PC every 5 minutes: the three training jobs (burden-s213-s42, -s1, -s2), then, once all
# three logs say DONE, submits the CPU scoring job (burden-s213-score; part of the stage the user approved) and watches
# it. When the scoring log says DONE, copies back only score.json, rules.txt and the four job logs, each checked for a
# subject ID. Stops on FAILED, a traceback, a failed job or a job gone three polls in a row. The jobs always exit 0, so
# a crash shows as FAILED in its log, not as a Run:ai retry. Writes its PID to wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage213/run
mkdir -p "$S/logs"
echo $$ > "$S/wait.pid"
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
state_of() {
    local d s
    d=$(remote "runai training standard describe $1 --project nglazman 2>&1")
    s=$(grep -m1 -E "^Phase:" <<< "$d" | awk '{print $2}')
    [ -z "$s" ] && grep -qi "not found" <<< "$d" && s="not found"
    echo "${s:-?}"
}
declare -A gone
scored=0
while true; do
    line="$(date +%H:%M)"
    all_done=1
    for seed in 42 1 2; do
        job=burden-s213-s$seed
        log=$(remote "tail -2 $R/logs/stage213_s$seed.log 2> /dev/null; grep -c Traceback $R/logs/stage213_s$seed.log 2> /dev/null")
        st=$(state_of "$job")
        line="$line | s$seed $st: $(echo "$log" | head -n -1 | tail -1 | cut -c1-70)"
        grep -q "stage 213 s$seed DONE" <<< "$log" || all_done=0
        if grep -q "stage 213 s$seed FAILED" <<< "$log"; then echo "$line"; echo "s$seed failed: $(grep FAILED <<< "$log")"; exit 1; fi
        if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "$line"; echo "traceback in s$seed's log"; exit 1; fi
        [ "${st,,}" = failed ] && { echo "$line"; echo "$job failed"; exit 1; }
        if [ "${st,,}" = "not found" ] && ! grep -q "DONE" <<< "$log"; then
            gone[$seed]=$(( ${gone[$seed]:-0} + 1 ))
            [ "${gone[$seed]}" -ge 3 ] && { echo "$line"; echo "$job gone"; exit 1; }
        else
            gone[$seed]=0
        fi
    done
    if [ "$all_done" = 1 ] && [ "$scored" = 0 ]; then
        jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1")
        if ! grep -qw "burden-s213-score" <<< "$jobs"; then
            cmd="cd $REPO && bash $D/stage213/job_score213.sh >> $D/logs/stage213_score.log 2>&1"
            remote "runai training standard submit burden-s213-score --project nglazman \
                --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
                --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
                --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" \
                || { echo "$line"; echo "could not submit burden-s213-score"; exit 1; }
            echo "$(date +%H:%M) all three seeds DONE; submitted burden-s213-score"
        fi
        scored=1
    fi
    if [ "$scored" = 1 ]; then
        log=$(remote "tail -3 $R/logs/stage213_score.log 2> /dev/null; grep -c Traceback $R/logs/stage213_score.log 2> /dev/null")
        st=$(state_of burden-s213-score)
        line="$line | score $st: $(echo "$log" | tail -2 | head -1 | cut -c1-90)"
        if grep -q "stage 213 DONE" <<< "$log"; then
            echo "$line"
            for f in score.json rules.txt; do
                scp -q -o BatchMode=yes "$HOST:$R/adni/stage213/$f" "${S:?}/$f.part" || { echo "copy of $f failed"; exit 1; }
                if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "${S:?}/$f.part"; echo "$f holds a subject ID"; exit 1; fi
                mv "$S/$f.part" "$S/$f"
            done
            for f in stage213_s42.log stage213_s1.log stage213_s2.log stage213_score.log; do
                scp -q -o BatchMode=yes "$HOST:$R/logs/$f" "$S/logs/$f.part" || { echo "copy of $f failed"; continue; }
                if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/$f.part"; then
                    rm -f "${S:?}/logs/$f.part"; echo "$f holds a subject ID; not kept"
                else
                    mv "$S/logs/$f.part" "$S/logs/$f"
                fi
            done
            echo "$(date +%H:%M) copied back score.json, rules.txt and the logs"; exit 0
        fi
        grep -q "stage 213 FAILED" <<< "$log" && { echo "$line"; echo "scoring failed: $(grep FAILED <<< "$log")"; exit 1; }
        if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "$line"; echo "traceback in the scoring log"; exit 1; fi
        [ "${st,,}" = failed ] && { echo "$line"; echo "burden-s213-score failed"; exit 1; }
        if [ "${st,,}" = "not found" ]; then
            gone[score]=$(( ${gone[score]:-0} + 1 ))
            [ "${gone[score]}" -ge 3 ] && { echo "$line"; echo "burden-s213-score gone"; exit 1; }
        else
            gone[score]=0
        fi
    fi
    echo "$line"
    sleep 300
done
