#!/bin/bash
# Stage 202: waits for the three training jobs (polls every 5 minutes). A job is done when it leaves
# adni/stage202/DONE_sSEED; failed when its wrapper log shows a traceback or a refusal, or Run:ai says it ended
# without the marker, or answers "not found" three times in a row (a new job says it too at first). Once all three have
# ended, with at least two seeds done, it submits the CPU scoring job, burden-s202-score (covered by the
# user's OK for the stage), waits for its DONE line, copies back score.json, finals.txt and the logs, each first checked
# on the cluster for anything shaped like an ADNI subject ID, and reads the rules on the PC. Stage 201's watcher.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage202
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
JOBS="s42 s1 s2"
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        seed=${j#s}
        if remote "test -f $R/adni/stage202/DONE_s$seed"; then
            state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue
        fi
        bad=$(remote "grep -c -E 'Traceback|did not finish|missing export|refusing|unsupported' \
            $R/adni/logs/stage202_s$seed.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') $j failed"; continue; fi
        phase=$(phase_of "burden-s202-$j")
        case "$phase" in
            Succeeded|Completed|Failed|Error)
                sleep 60
                if remote "test -f $R/adni/stage202/DONE_s$seed"; then state[$j]=done; else state[$j]=failed; fi
                echo "$(date '+%F %H:%M') $j: Run:ai $phase, ${state[$j]}" ;;
            NotFound)
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then state[$j]=failed; echo "$(date '+%F %H:%M') $j: not found 3 times"; fi ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    steps=$(remote "for f in $R/adni/logs/adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s{42,1,2}.log; do \
        [ -f \$f ] && grep -E '^step +[0-9]+ ' \$f | grep -v rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
        | tr '\n' ' ')
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2): $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
n=0
for s in 42 1 2; do [ "${state[s$s]}" = done ] && n=$((n + 1)); done
echo "$(date '+%F %H:%M') $n seeds done"
if [ "$n" -lt 2 ]; then echo "$(date '+%F %H:%M') fewer than two seeds: gate T fails; not scoring"; exit 1; fi
cmd="cd $REPO && bash $D/stage202/job_s202_score.sh > $D/adni/logs/stage202_score.log 2>&1"
remote "runai training standard submit burden-s202-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" \
    || { echo "$(date '+%F %H:%M') could not submit burden-s202-score"; exit 1; }
echo "$(date '+%F %H:%M') submitted burden-s202-score"
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage202_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage202_score.log $R/adni/stage202/logs/score.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|^missing|no export found'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s202-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage202/score.json adni/stage202/finals.txt adni/logs/stage202_*.log \
    adni/stage202/logs/*.log 2> /dev/null")
for f in $files; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/remedies.py" rules \
        "$OUT/score.json" --sim188 "$D/causal/stage188/sim.json" --sim184 "$D/causal/stage184/sim.json" \
        --score188 "$D/causal/stage188/score.json" --s187 "$D/causal/stage187/score.json" --finals "$OUT/finals.txt" \
        --summary "$OUT/rules.txt"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s202.sh done"
