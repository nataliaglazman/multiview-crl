#!/bin/bash
# Stage 273 watcher, started by submit_s273.sh: waits for the three training jobs (each done, failed or gone), submits
# the CPU scoring job (burden-s273-score; retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login) if two
# seeds are done, copies back the aggregates (checked for subject IDs: score.json, finals.txt, the validation curves,
# the job, export and training logs) and reads the rules into causal/stage273/rules.txt. Stage 267's wait_s267.sh,
# adapted. A Run:ai pod retry or a bin-packing move restarts a run from step 0 (job_train.sh moves the partial run
# aside); the watcher only reads DONE files, error lines and the Run:ai phase.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage273
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
H_RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs (on 19 Dec it reported "Failed" for 11 of stage 267's
# 12 jobs while each one's single pod trained on); the loops also want a terminal phase three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
SEEDS="42 1 2"
declare -A gone state
for s in $SEEDS; do gone[$s]=0; state[$s]=running; done
while true; do
    pending=0
    for s in $SEEDS; do
        [ "${state[$s]}" = running ] || continue
        if remote "test -f $R/adni/stage273/DONE_H_s$s"; then state[$s]=done; echo "$(date '+%F %H:%M') H_$s done"; continue; fi
        bad=$(remote "grep -a -c -E 'Traceback|did not finish|missing export|REFUSED|no hybrid line' \
            $R/adni/logs/stage273_H_s$s.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$s]=failed; echo "$(date '+%F %H:%M') H_$s failed"; continue; fi
        phase=$(phase_of "burden-s273-h-s$s")
        case "$phase" in
            Succeeded|Completed|Failed|Error|NotFound)
                gone[$s]=$((gone[$s] + 1))
                if [ "${gone[$s]}" -ge 3 ]; then
                    sleep 60
                    if remote "test -f $R/adni/stage273/DONE_H_s$s"; then state[$s]=done; else state[$s]=failed; fi
                    echo "$(date '+%F %H:%M') H_$s: Run:ai $phase with no pod running, 3 polls in a row: ${state[$s]}"
                else
                    echo "$(date '+%F %H:%M') H_$s: Run:ai $phase with no pod running (poll ${gone[$s]} of 3)"
                fi ;;
            *) gone[$s]=0 ;;
        esac
        [ "${state[$s]}" = running ] && pending=$((pending + 1))
    done
    last=$(remote "for s in $SEEDS; do f=$R/adni/logs/$H_RUN\$s.log; \
        [ -f \$f ] && grep -aE '^step +[0-9]+ ' \$f | grep -av rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
        | tr '\n' ' ')
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2) $last"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
n=0
for s in $SEEDS; do [ "${state[$s]}" = done ] && n=$((n + 1)); done
echo "$(date '+%F %H:%M') arm H: $n seeds done"
if [ "$n" -lt 2 ]; then echo "$(date '+%F %H:%M') fewer than two seeds: gate T fails; not scoring"; exit 1; fi
cmd="cd $REPO && bash $D/stage273/job_s273_score.sh > $D/adni/logs/stage273_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s273-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    listed=$(remote "runai training standard list --project nglazman 2>&1")
    if grep -q 'burden-s273-score' <<< "$listed"; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s273-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s273-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s273-score"
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage273_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage273_score.log $R/adni/stage273/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|^missing|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s273-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs" "$OUT/curves"
files=$(remote "cd $R && ls adni/stage273/score.json adni/stage273/finals.txt adni/stage273/curves/H_s*.json \
    adni/logs/stage273_*.log adni/stage273/logs/*.log adni/logs/${H_RUN}*.log 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; */curves/*) dest=$OUT/curves/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score273.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" \
        --summary "$OUT/rules.txt" --json "$OUT/rules.json"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s273.sh done"
