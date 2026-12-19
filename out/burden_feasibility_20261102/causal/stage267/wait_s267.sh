#!/bin/bash
# Stage 267 watcher, started by submit_s267.sh: waits for the twelve training jobs (each done, failed or gone), submits
# the CPU scoring job (burden-s267-score; retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login) if any
# arm has two seeds done, copies back the aggregates (checked for subject IDs: score.json, finals.txt, K's validation
# curves, the job, export and training logs) and reads the rules into causal/stage267/rules.txt. Stage 266's
# wait_s266.sh, adapted. A Run:ai pod retry or a bin-packing move restarts a run from step 0 (job_train.sh moves the
# partial run aside); the watcher only reads DONE files, error lines and the Run:ai phase.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage267
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
ARMS="V K W R"
declare -A TAG=([V]=vicreg [K]=ckpt1k [W]=shared [R]=scanonly)
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs: on 19 Dec it reported "Failed" for 11 of these 12 jobs
# 6 to 17 minutes after submission while each one's single pod trained on (Running Pods 1/1, no failure event), and
# the first watcher (PID 3265704) took them as failed. The loops also want a terminal phase three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
JOBS=""
for arm in $ARMS; do for s in 42 1 2; do JOBS="$JOBS ${arm}_$s"; done; done
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
done_file() { echo "$R/adni/stage267/DONE_${1%_*}_s${1#*_}"; }
job_name() { local arm=${1%_*}; echo "burden-s267-${arm,,}-s${1#*_}"; }
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        arm=${j%_*}; seed=${j#*_}
        if remote "test -f $(done_file $j)"; then state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue; fi
        bad=$(remote "grep -a -c -E 'Traceback|did not finish|missing export|REFUSED|no line for arm' \
            $R/adni/logs/stage267_${arm}_s$seed.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') $j failed"; continue; fi
        phase=$(phase_of "$(job_name $j)")
        case "$phase" in
            Succeeded|Completed|Failed|Error|NotFound)
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then
                    sleep 60
                    if remote "test -f $(done_file $j)"; then state[$j]=done; else state[$j]=failed; fi
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase with no pod running, 3 polls in a row: ${state[$j]}"
                else
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase with no pod running (poll ${gone[$j]} of 3)"
                fi ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    steps=""
    for arm in $ARMS; do
        last=$(remote "for s in 42 1 2; do f=$R/adni/logs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_${TAG[$arm]}_s\$s.log; \
            [ -f \$f ] && grep -aE '^step +[0-9]+ ' \$f | grep -av rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
            | tr '\n' ' ')
        steps="$steps $arm: $last|"
    done
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2) $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
readable=0
for arm in $ARMS; do
    n=0
    for s in 42 1 2; do [ "${state[${arm}_$s]}" = done ] && n=$((n + 1)); done
    echo "$(date '+%F %H:%M') arm $arm: $n seeds done$([ "$n" -ge 2 ] || echo ' (gate T fails for this arm)')"
    [ "$n" -ge 2 ] && readable=1
done
if [ "$readable" -eq 0 ]; then echo "$(date '+%F %H:%M') no arm has two seeds: gate T fails everywhere; not scoring"; exit 1; fi
cmd="cd $REPO && bash $D/stage267/job_s267_score.sh > $D/adni/logs/stage267_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s267-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    listed=$(remote "runai training standard list --project nglazman 2>&1")
    if grep -q 'burden-s267-score' <<< "$listed"; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s267-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s267-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s267-score"
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage267_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage267_score.log $R/adni/stage267/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|^missing|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s267-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs" "$OUT/curves"
files=$(remote "cd $R && ls adni/stage267/score.json adni/stage267/finals.txt adni/stage267/curves/K_s*.json \
    adni/logs/stage267_*.log adni/stage267/logs/*.log \
    adni/logs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_{vicreg,ckpt1k,shared,scanonly}_s*.log 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; */curves/*) dest=$OUT/curves/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score267.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" --curves "$OUT/curves" \
        --summary "$OUT/rules.txt" --json "$OUT/rules.json"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s267.sh done"
