#!/bin/bash
# Stage 220 watcher, started by submit_s220.sh: waits for the six training jobs, submits the CPU scoring job
# (burden-s220-score) once every job has ended (retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login),
# copies back the aggregates (checked for subject IDs) and reads the rules into causal/stage220/rules.txt. Stage 205's
# wait_s205.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage220
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
declare -A TAG=([X]=xrecon [CV]=v100)
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
JOBS="X_42 X_1 X_2 CV_42 CV_1 CV_2"
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
done_file() { echo "$R/adni/stage220/DONE_${1%_*}_s${1#*_}"; }
job_name() { local arm=${1%_*}; echo "burden-s220-${arm,,}-s${1#*_}"; }
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        arm=${j%_*}; seed=${j#*_}
        if remote "test -f $(done_file $j)"; then state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue; fi
        bad=$(remote "grep -c -E 'Traceback|did not finish|missing export|unsupported' \
            $R/adni/logs/stage220_${arm}_s$seed.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') $j failed"; continue; fi
        phase=$(phase_of "$(job_name $j)")
        case "$phase" in
            Succeeded|Completed|Failed|Error)
                sleep 60
                if remote "test -f $(done_file $j)"; then state[$j]=done; else state[$j]=failed; fi
                echo "$(date '+%F %H:%M') $j: Run:ai $phase, ${state[$j]}" ;;
            NotFound)
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then state[$j]=failed; echo "$(date '+%F %H:%M') $j: not found 3 times"; fi ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    steps=""
    for arm in X CV; do
        last=$(remote "for s in 42 1 2; do f=$R/adni/logs/adni_n4_96_codebatch_predict1_c20_20k_j3_${TAG[$arm]}_s\$s.log; \
            [ -f \$f ] && grep -E '^step +[0-9]+ ' \$f | grep -v rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
            | tr '\n' ' ')
        steps="$steps $arm: $last|"
    done
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2) $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
readable=0
for arm in X CV; do
    n=0
    for s in 42 1 2; do [ "${state[${arm}_$s]}" = done ] && n=$((n + 1)); done
    echo "$(date '+%F %H:%M') arm $arm: $n seeds done"
    [ "$n" -ge 2 ] && readable=$((readable + 1))
done
if [ "$readable" -eq 0 ]; then echo "$(date '+%F %H:%M') no arm has two seeds: gate T fails everywhere; not scoring"; exit 1; fi
cmd="cd $REPO && bash $D/stage220/job_s220_score.sh > $D/adni/logs/stage220_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s220-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s220-score'; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s220-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s220-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s220-score"
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage220_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage220_score.log $R/adni/stage220/logs/score.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|^missing|no export found|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s220-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage220/score.json adni/stage220/finals.txt adni/logs/stage220_*.log \
    adni/stage220/logs/*.log 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/remedies220.py" rules \
        "$OUT/score.json" --sim188 "$D/causal/stage188/sim.json" --sim184 "$D/causal/stage184/sim.json" \
        --score188 "$D/causal/stage188/score.json" --s187 "$D/causal/stage187/score.json" --finals "$OUT/finals.txt" \
        --summary "$OUT/rules.txt"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s220.sh done"
