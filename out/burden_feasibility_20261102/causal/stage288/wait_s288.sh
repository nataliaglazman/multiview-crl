#!/bin/bash
# Stage 288 watcher, started by submit_s288.sh: waits for the eighteen training jobs and the autoencoder job (each done,
# failed or gone), submits the CPU scoring job (burden-s288-score; retrying for up to 12 hours if Run:ai refuses, e.g. a
# lapsed login), copies back the aggregates (checked for subject IDs: score.json, finals.txt, the curves,
# ae_losses.json, the autoencoders' training records, the job, export and training logs) and reads the rules into
# causal/stage288/rules.txt. Stage 267's wait_s267.sh, adapted: a job runs while a pod of it runs (Run:ai's describe
# has reported "Failed" for running jobs), and a terminal phase must hold three polls in a row.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage288
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
WIDTHS="256 128 64 32 16 8"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Restarted 21 Dec 14:56: describe said "workload not found" three polls in a row (13:25-13:43) for six jobs the list
# showed Running 1/1, logs still stepping. Status now comes from the list (Unknown if the list did not come back), and
# a job whose training log grew since the last poll is never counted as gone.
listing() { remote "runai training standard list --project nglazman 2>&1"; }
phase_of() {
    local list="${2-}" row
    [ -n "$list" ] || list=$(listing)
    grep -q 'Workload' <<< "$list" || { echo Unknown; return; }
    row=$(awk -v n="$1" '$1 == n {print $4, $7}' <<< "$list")
    [ -n "$row" ] || { echo NotFound; return; }
    case "${row#* }" in [1-9]*) echo Running; return ;; esac
    echo "${row%% *}"
}
log_of() {
    case "$1" in
        ae) echo "$R/adni/logs/stage288_ae.log" ;;
        *) echo "$R/adni/logs/adni_n4_96_codebatch_predict0_${1%_s*}_20k_j3_aeenc_scanonly_s${1#*_s}.log" ;;
    esac
}
declare -A size
JOBS="ae"
for w in $WIDTHS; do for s in 42 1 2; do JOBS="$JOBS c${w}_s$s"; done; done
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
job_name() { echo "burden-s288-${1/_/-}"; }
BAD='Traceback|did not finish|missing export|REFUSED|no scan-only line|failed:|missing stage'
while true; do
    pending=0
    list=$(listing)
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        if remote "test -f $R/adni/stage288/DONE_$j"; then state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue; fi
        bad=$(remote "grep -a -c -E '$BAD' $R/adni/logs/stage288_$j.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') $j failed"; continue; fi
        phase=$(phase_of "$(job_name $j)" "$list")
        now=$(remote "stat -c %s $(log_of $j) 2> /dev/null")
        grew=0
        [ "${now:-0}" != "${size[$j]:-}" ] && grew=1
        size[$j]=${now:-0}
        case "$phase" in
            Succeeded|Completed|Failed|Error|NotFound)
                if [ "$grew" = 1 ]; then
                    gone[$j]=0
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase but its log grew: still running"
                    pending=$((pending + 1))
                    continue
                fi
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then
                    sleep 60
                    if remote "test -f $R/adni/stage288/DONE_$j"; then state[$j]=done; else state[$j]=failed; fi
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase with no pod running, 3 polls in a row: ${state[$j]}"
                else
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase with no pod running (poll ${gone[$j]} of 3)"
                fi ;;
            Unknown) ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    steps=$(remote "for w in $WIDTHS; do echo -n \"c\$w:\"; for s in 42 1 2; do \
        f=$R/adni/logs/adni_n4_96_codebatch_predict0_c\${w}_20k_j3_aeenc_scanonly_s\$s.log; \
        if [ -f \$f ]; then echo -n \" \$(grep -aE '^step +[0-9]+ ' \$f | grep -av rebuilt | tail -n 1 | awk '{print \$2}')\"; \
        else echo -n ' -'; fi; done; echo -n ' | '; done; echo -n \"ae: \$(ls $R/adni/stage288/training_ae96_u*.json 2> /dev/null | wc -l) of 15\"")
    echo "$(date '+%F %H:%M') $pending running; last steps (s42 s1 s2) $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
ndone=0
for j in $JOBS; do [ "${state[$j]}" = done ] && ndone=$((ndone + 1)); done
echo "$(date '+%F %H:%M') $ndone of 19 jobs done: $(for j in $JOBS; do echo -n "$j ${state[$j]}; "; done)"
cmd="cd $REPO && bash $D/stage288/job_s288_score.sh > $D/adni/logs/stage288_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s288-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    listed=$(remote "runai training standard list --project nglazman 2>&1")
    if grep -q 'burden-s288-score' <<< "$listed"; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s288-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s288-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s288-score"
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage288_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage288_score.log $R/adni/stage288/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|did not finish|REFUSED'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s288-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs" "$OUT/curves" "$OUT/training"
files=$(remote "cd $R && ls adni/stage288/score.json adni/stage288/finals.txt adni/stage288/ae_losses.json \
    adni/stage288/curves/c*_s*.json adni/stage288/training_ae96_u*_s*.json adni/logs/stage288_*.log \
    adni/stage288/logs/*.log adni/logs/adni_n4_96_codebatch_predict0_c{256,128,64,32,16,8}_20k_j3_aeenc_scanonly_s*.log \
    2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt|*ae_losses.json) dest=$OUT/ ;; */curves/*) dest=$OUT/curves/ ;;
        */training_ae96_*) dest=$OUT/training/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score288.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" \
        --summary "$OUT/rules.txt" --json "$OUT/rules.json"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s288.sh done"
