#!/bin/bash
# Stage 222 watcher, started by submit_s222.sh: waits for the six training jobs, then for stage 220's CV seeds to end
# (each done, failed or gone; at most 12 hours, so the reference is CV whenever CV can be had), submits the CPU scoring
# job (burden-s222-score; retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login), copies back the
# aggregates (checked for subject IDs) and reads the rules into causal/stage222/rules.txt. Stage 220's wait_s220.sh,
# adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage222
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
declare -A TAG=([A]=recononly [E]=aeenc)
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
JOBS="A_42 A_1 A_2 E_42 E_1 E_2"
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
done_file() { echo "$R/adni/stage222/DONE_${1%_*}_s${1#*_}"; }
job_name() { local arm=${1%_*}; echo "burden-s222-${arm,,}-s${1#*_}"; }
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        arm=${j%_*}; seed=${j#*_}
        if remote "test -f $(done_file $j)"; then state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue; fi
        bad=$(remote "grep -c -E 'Traceback|did not finish|missing export|unsupported' \
            $R/adni/logs/stage222_${arm}_s$seed.log 2> /dev/null")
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
    for arm in A E; do
        last=$(remote "for s in 42 1 2; do f=$R/adni/logs/adni_n4_96_codebatch_predict0_c20_20k_j3_${TAG[$arm]}_s\$s.log; \
            [ -f \$f ] && grep -E '^step +[0-9]+ ' \$f | grep -v rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
            | tr '\n' ' ')
        steps="$steps $arm: $last|"
    done
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2) $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
readable=1
for arm in A E; do
    n=0
    for s in 42 1 2; do [ "${state[${arm}_$s]}" = done ] && n=$((n + 1)); done
    echo "$(date '+%F %H:%M') arm $arm: $n seeds done"
    [ "$n" -ge 2 ] || readable=0
done
if [ "$readable" -eq 0 ]; then echo "$(date '+%F %H:%M') an arm has fewer than two seeds: gate T fails; not scoring"; exit 1; fi
# Stage 220's CV: wait until no CV job is pending or running (at most 12 hours), so the reference is CV when it can be.
declare -A cv_gone
for s in 42 1 2; do cv_gone[$s]=0; done
waited=0
while true; do
    active=0
    for s in 42 1 2; do
        remote "test -f $R/adni/stage220/DONE_CV_s$s" && continue
        phase=$(phase_of "burden-s220-cv-s$s")
        case "$phase" in
            Succeeded|Completed|Failed|Error) ;;
            NotFound) cv_gone[$s]=$((cv_gone[$s] + 1)); [ "${cv_gone[$s]}" -ge 3 ] || active=$((active + 1)) ;;
            *) cv_gone[$s]=0; active=$((active + 1)) ;;
        esac
    done
    done_cv=$(remote "ls $R/adni/stage220/DONE_CV_s* 2> /dev/null | wc -l")
    echo "$(date '+%F %H:%M') stage 220's CV: $done_cv seeds done, $active still running"
    [ "$active" -eq 0 ] && break
    [ "$waited" -ge 72 ] && { echo "$(date '+%F %H:%M') stopped waiting for CV after 12 hours"; break; }
    waited=$((waited + 1))
    sleep 600
done
cmd="cd $REPO && bash $D/stage222/job_s222_score.sh > $D/adni/logs/stage222_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s222-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s222-score'; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s222-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s222-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s222-score"
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage222_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage222_score.log $R/adni/stage222/logs/score.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|^missing|no export found|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s222-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage222/score.json adni/stage222/finals.txt adni/logs/stage222_*.log \
    adni/stage222/logs/*.log 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/remedies222.py" rules \
        "$OUT/score.json" --sim184 "$D/causal/stage184/sim.json" --finals "$OUT/finals.txt" --summary "$OUT/rules.txt"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s222.sh done"
